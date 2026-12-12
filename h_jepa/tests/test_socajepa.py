"""Unit test suite for socaJEPA Level-1 modules, H-JEPA integration, and Hydra configs."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

HJEPA_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = HJEPA_DIR.parent
for p in (str(REPO_ROOT), str(HJEPA_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from hjepa_utils import create_world_model, hjepa_forward
from models.socajepa import (
    CoarseAttentionIDM,
    GeomPosMLP,
    QuadTreeTokenizer,
    SocaViT,
    apply_2d_rope,
    build_quadtree_grid_geometry,
    classify_representation_status,
    compute_2d_rope,
    compute_representation_health,
    make_rope_periods,
)


def _register_eval_resolver():
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval)


def test_grid_geometry_and_quadrant_child_alignment():
    coarse_geom, fine_geom = build_quadtree_grid_geometry(8)
    assert coarse_geom.shape == (64, 3)
    assert fine_geom.shape == (64, 4, 3)
    # Every coarse cell center must be the exact mean of its 4 quadrant children.
    assert torch.allclose(fine_geom[..., :2].mean(dim=1), coarse_geom[..., :2], atol=1e-6)
    assert torch.all(coarse_geom[..., 2] == 1.0)
    assert torch.all(fine_geom[..., 2] == 0.0)

    # Verify pixel-to-token spatial alignment on a 64x64 (P=4) image.
    tok = QuadTreeTokenizer(image_size=64, patch_size=4, embed_dim=16, mode="quadtree_b", num_splits=64, num_rand_splits=0)
    with torch.no_grad():
        tok.patch_proj.weight.fill_(1.0)
        tok.patch_proj.bias.zero_()
    # Activate a single fine patch at coarse cell (r=3, c=5), child (dr=1, dc=0) -> fine (7, 10)
    img = torch.zeros(1, 3, 64, 64)
    img[:, :, 7 * 4 : 8 * 4, 10 * 4 : 11 * 4] = 1.0
    out = tok(img)
    # Fine tokens start at index 64, grouped by split_idx order.
    fine_tokens = out.tokens[0, 64:]  # (256, 16)
    fine_geoms = out.geom[0, 64:]  # (256, 3)
    active = fine_tokens.abs().sum(dim=-1) > 0
    assert active.sum().item() == 1
    active_geom = fine_geoms[active][0]
    expected_cx = (2.0 * 10 + 1.0) / 16.0 - 1.0
    expected_cy = (2.0 * 7 + 1.0) / 16.0 - 1.0
    assert torch.allclose(active_geom[:2], torch.tensor([expected_cx, expected_cy]), atol=1e-6)


def test_rope_cls_unrotated_and_autocast_safe():
    periods = make_rope_periods(head_dim=64, base=100.0)
    coarse_geom, _ = build_quadtree_grid_geometry(8)
    pos = coarse_geom[None, :, :2]
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        rope = compute_2d_rope(positions=pos, periods=periods, rope_scale=8.0)
        assert rope.sin.dtype == torch.float32
        assert rope.cos.dtype == torch.float32
        x = torch.randn(1, 3, 65, 64, dtype=torch.bfloat16)
        y = apply_2d_rope(x, rope)
        assert y.dtype == torch.bfloat16
        assert torch.allclose(x[:, :, :1], y[:, :, :1])
        assert not torch.allclose(x[:, :, 1:], y[:, :, 1:])

    mlp = GeomPosMLP(embed_dim=192)
    assert torch.allclose(mlp(coarse_geom[None]), torch.zeros(1, 64, 192))


@pytest.mark.parametrize(
    "img_size,patch_size",
    [(224, 14), (64, 4)],
)
@pytest.mark.parametrize(
    "mode,expected_tokens",
    [
        ("quadtree_b", 97),
        ("quadtree_a", 89),
        ("random_split", 97),
        ("uniform_64", 65),
    ],
)
def test_socavit_shapes_across_resolutions_and_modes(img_size, patch_size, mode, expected_tokens):
    model = SocaViT(size="tiny", image_size=img_size, patch_size=patch_size, mode=mode)
    x = torch.randn(2, 3, img_size, img_size)
    out = model(x)
    assert out.last_hidden_state.shape == (2, expected_tokens, 192)
    assert model.num_tokens == expected_tokens
    if mode in ("quadtree_b", "quadtree_a"):
        assert out.scout_feats.shape == (2, 64, 96)
        assert out.gaze_logits.shape == (2, 64)
        assert out.split_indices.shape == (2, 8)
    elif mode == "random_split":
        assert out.scout_feats is None and out.gaze_logits is None
        assert out.split_indices.shape == (2, 8)
    else:
        assert out.scout_feats is None and out.gaze_logits is None and out.split_indices is None


def test_stateless_eval_determinism_and_train_exploration():
    torch.manual_seed(7)
    model = SocaViT(size="tiny", image_size=64, patch_size=4, mode="quadtree_b", num_splits=8, num_rand_splits=2)
    x = torch.randn(3, 3, 64, 64)

    # Train mode must select 8 distinct cell indices per frame (6 exploit + 2 random).
    model.train()
    out_tr = model(x)
    for b in range(3):
        assert out_tr.split_indices[b].unique().numel() == 8

    # Eval mode must be deterministic (m_rand=0) and identical for single-frame o_goal.
    model.eval()
    out_e1 = model(x)
    out_e2 = model(x)
    assert torch.equal(out_e1.split_indices, out_e2.split_indices)
    assert torch.allclose(out_e1.last_hidden_state, out_e2.last_hidden_state, atol=1e-6)
    out_single = model(x[1:2])
    assert torch.equal(out_single.split_indices[0], out_e1.split_indices[1])
    assert torch.allclose(out_single.last_hidden_state[0], out_e1.last_hidden_state[1], atol=1e-5)


def test_dual_gradient_flow_gate2():
    """Stage-0 Gate #2: verify both H3 STE and H1/H2 IDM deliver finite non-zero gradients to g_phi."""
    torch.manual_seed(42)
    x = torch.randn(2, 3, 64, 64)

    # 1. H3 STE alone (no IDM/KL): must produce finite non-zero grad on gaze_head and scout.
    m_ste = SocaViT(size="tiny", image_size=64, patch_size=4, mode="quadtree_b", ste_enabled=True)
    out = m_ste(x)
    out.last_hidden_state[:, 0].pow(2).mean().backward()
    gaze_grad = sum(p.grad.pow(2).sum() for p in m_ste.tokenizer.gaze_head.parameters() if p.grad is not None).sqrt()
    scout_grad = sum(p.grad.pow(2).sum() for p in m_ste.tokenizer.scout.parameters() if p.grad is not None).sqrt()
    assert torch.isfinite(gaze_grad) and gaze_grad.item() > 0.0
    assert torch.isfinite(scout_grad) and scout_grad.item() > 0.0

    # 2. IDM-Only (ste_enabled=False): world-model loss must deliver ZERO grad to gaze_head & scout.
    m_idm = SocaViT(size="tiny", image_size=64, patch_size=4, mode="quadtree_b", ste_enabled=False)
    out_idm = m_idm(x)
    out_idm.last_hidden_state[:, 0].pow(2).mean().backward()
    assert all(p.grad is None for p in m_idm.tokenizer.gaze_head.parameters())
    assert all(p.grad is None for p in m_idm.tokenizer.scout.parameters())

    # 3. H1/H2 CoarseAttentionIDM delivers non-zero grads to scout, score_mlp, and gaze_head
    #    while strictly blocking H2 KL gradients from flowing back into score_mlp.
    m_idm.zero_grad()
    cidm = CoarseAttentionIDM(scout_dim=96, action_dim=10)
    seq = torch.randn(2, 4, 3, 64, 64)
    out_seq = m_idm(seq.reshape(8, 3, 64, 64))
    f_seq = out_seq.scout_feats.reshape(2, 4, 64, 96)
    l_seq = out_seq.gaze_logits.reshape(2, 4, 64)
    acts = torch.randn(2, 4, 10)
    res = cidm(f_seq, l_seq, acts)
    res["gaze_kl_loss"].backward(retain_graph=True)
    h2_gaze_grad = sum(p.grad.pow(2).sum() for p in m_idm.tokenizer.gaze_head.parameters() if p.grad is not None).sqrt()
    assert torch.isfinite(h2_gaze_grad) and h2_gaze_grad.item() > 0.0
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in cidm.score_mlp.parameters())
    res["idm_loss"].backward()
    h1_score_grad = sum(p.grad.pow(2).sum() for p in cidm.score_mlp.parameters() if p.grad is not None).sqrt()
    assert torch.isfinite(h1_score_grad) and h1_score_grad.item() > 0.0


def test_sparse_level1_encode_temporal_alignment():
    """Verify H1/H2 receive strictly consecutive Level-1 cropped scout maps under sparse encoding."""
    _register_eval_resolver()
    cfg = OmegaConf.create({
        "num_levels": 2, "img_size": 64, "patch_size": 4,
        "data": {"dataset": {"level1": {"frameskip": 5}}},
        "level1": {
            "wm": {"history_size": 3, "rollout_n": 1, "embed_dim": 192, "use_proprio": False, "action_dim": 2},
            "encoder": {"type": "socajepa", "scale": "tiny", "mode": "quadtree_b", "num_rand_splits": 0, "projector": {"type": "mlp"}},
            "coarse_idm": {"enabled": True, "lambda_idm": 0.1, "lambda_gaze": 0.02},
            "predictor": {"depth": 2, "heads": 3, "mlp_dim": 256, "dim_head": 64, "dropout": 0.0, "emb_dropout": 0.0, "hidden_dim": 192, "projector": {"type": "mlp"}},
            "loss": {"embed": {"sigreg": {"enabled": True, "weight": 0.18}}},
        },
        "level2": {
            "stride": 2, "window_size": 1,
            "wm": {"history_size": 3, "rollout_n": 1, "embed_dim": 192, "use_proprio": False},
            "encoder": {"type": "latent_mlp", "input_dim": 192, "hidden_dim": 384, "final_ln": False, "output_dim": 192, "projector": {"type": "identity"}},
            "action_encoder": {"output_dim": 4, "input_dim": 192, "max_chunk": 3, "queue_size": 100},
            "action_embed": {"patch_embed": False, "input_dim": 4},
            "predictor": {"depth": 2, "heads": 3, "mlp_dim": 256, "dim_head": 64, "dropout": 0.0, "emb_dropout": 0.0, "hidden_dim": 192, "projector": {"type": "mlp"}},
            "loss": {"embed": {"sigreg": {"enabled": True, "weight": 0.18}}},
        },
    })
    wm, _ = create_world_model(cfg)
    wm.eval()
    batch = {"pixels_level1": torch.randn(2, 7, 3, 64, 64), "action_level1": torch.randn(2, 7, 10)}
    out = wm.encode_hierarchical(batch, sparse_level1_encode=True)
    assert out["scout_feats_1"].shape == (2, 4, 64, 96)
    assert out["gaze_logits_1"].shape == (2, 4, 64)
    assert out["action_level1"].shape == (2, 4, 10)
    direct = wm.get_level(1).encoder.encoder(out["pixels_level1"].reshape(-1, 3, 64, 64))
    assert torch.allclose(out["scout_feats_1"].reshape(-1, 64, 96), direct.scout_feats, atol=1e-5)
    assert torch.allclose(out["gaze_logits_1"].reshape(-1, 64), direct.gaze_logits, atol=1e-5)


def test_antmaze_fusion_encoder_end_to_end():
    """Verify AntMaze L2 config (64x64, P=4, use_proprio=True) trains end-to-end with H1/H2/H3."""
    _register_eval_resolver()
    cfg_dir = str((HJEPA_DIR / "config" / "train").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name="ant_hjepa_l2_soca96")
    wm, losses = create_world_model(cfg)
    logged = {}
    mod = SimpleNamespace(model=wm, global_step=0, log_dict=lambda d, **kw: logged.update(d), **losses)
    batch = {
        "pixels_level1": torch.randn(2, 7, 3, 64, 64),
        "proprio_level1": torch.randn(2, 7, 27),
        "action_level1": torch.randn(2, 7, 40),
    }
    out = hjepa_forward(mod, batch, "train", cfg, normalize_batch=lambda b: None)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    soca = wm.get_level(1).encoder.pixel_encoder.encoder
    assert sum(p.grad.abs().sum() for p in soca.tokenizer.gaze_head.parameters()) > 0
    assert sum(p.grad.abs().sum() for p in wm.get_level(1).coarse_idm.parameters()) > 0
    assert "train/coarse_idm_loss_level1" in logged and "train/health/erank_h" in logged


def test_gradient_checkpointing_parity():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 64, 64)
    m1 = SocaViT(size="tiny", image_size=64, patch_size=4, mode="quadtree_b", num_rand_splits=0, gradient_checkpointing=False)
    m2 = SocaViT(size="tiny", image_size=64, patch_size=4, mode="quadtree_b", num_rand_splits=0, gradient_checkpointing=True)
    m2.load_state_dict(m1.state_dict())
    o1, o2 = m1(x), m2(x)
    assert torch.allclose(o1.last_hidden_state, o2.last_hidden_state, atol=1e-5)
    o1.last_hidden_state[:, 0].pow(2).mean().backward()
    o2.last_hidden_state[:, 0].pow(2).mean().backward()
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        if p1.grad is not None:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5)


def test_representation_health_diagnostics():
    torch.manual_seed(0)
    h_norm = torch.randn(256, 64)
    z_norm = torch.randn(256, 64)
    res_n = compute_representation_health(h_norm, z_norm)
    assert res_n["status"] == "N" and res_n["f_h"] > 0.9 and res_n["erank_h"] > 30

    # Offset / mean-dominated pre-projector H with full-rank Z -> 'O'
    h_offset = torch.randn(256, 64) * 0.05 + 5.0
    res_o = compute_representation_health(h_offset, z_norm)
    assert res_o["status"] == "O" and res_o["f_h"] < 0.5

    # Complete collapse -> 'C'
    res_c = compute_representation_health(torch.zeros(64, 32), torch.zeros(64, 32))
    assert res_c["status"] == "C"
    assert classify_representation_status(10.0, 40.0, 0.9) == "D"


def test_all_hydra_configs_compose_without_hjepa_home():
    _register_eval_resolver()
    old = os.environ.pop("HJEPA_HOME", None)
    try:
        root = HJEPA_DIR / "config"
        for sub in ("train", "eval", "probing"):
            cfg_dir = str((root / sub).resolve())
            names = sorted(p.stem for p in (root / sub).glob("*.yaml"))
            assert len(names) > 0
            with initialize_config_dir(version_base=None, config_dir=cfg_dir):
                for name in names:
                    cfg = compose(config_name=name)
                    OmegaConf.to_container(cfg, resolve=True)
    finally:
        if old is not None:
            os.environ["HJEPA_HOME"] = old


def test_vram_and_throughput_callback_writes_summary(tmp_path):
    import json
    from models.socajepa.callbacks import GpuVramAndThroughputCallback

    cb = GpuVramAndThroughputCallback(run_dir=tmp_path, log_every_n_steps=1)
    logged = {}
    trainer = SimpleNamespace(is_global_zero=True, current_epoch=0)
    pl_module = SimpleNamespace(
        device=torch.device("cpu"),
        log_dict=lambda d, **kw: logged.update(d),
    )
    cb.on_train_epoch_start(trainer, pl_module)
    cb.on_train_batch_start(trainer, pl_module, None, 0)
    cb.on_train_batch_end(trainer, pl_module, None, None, 0)
    cb.on_train_epoch_end(trainer, pl_module)

    assert "train/sys/step_ms" in logged
    assert "train/sys/epoch_sec" in logged
    out_file = tmp_path / "train_efficiency.json"
    assert out_file.is_file()
    data = json.loads(out_file.read_text())
    assert data["epochs"][0]["num_steps"] == 1


def test_probe_latents_helpers_and_h3_grad_inside_no_grad():
    import numpy as np
    from scripts.probe_latents import _encode_pixel_batch, _xy_to_coarse_cell, check_h3_ste_grad

    _register_eval_resolver()
    cfg_dir = str((HJEPA_DIR / "config" / "train").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg_ant = compose(config_name="ant_hjepa_l2_soca96")
    wm_ant, _ = create_world_model(cfg_ant)
    wm_ant.eval()

    # Works on FusionEncoder (AntMaze) without requiring proprio stream, even when frozen
    for p in wm_ant.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        out = _encode_pixel_batch(wm_ant.get_level(1), torch.randn(2, 3, 64, 64))
        assert out["embed"].shape[0] == 2
        assert out["split_indices"].shape == (2, 8)
        # Must succeed even when called inside torch.no_grad() on a frozen model!
        h3_grad = check_h3_ste_grad(wm_ant, 64, torch.device("cpu"))
        assert h3_grad is not None and h3_grad > 0.0
    assert all(not p.requires_grad for p in wm_ant.parameters())

    # FourRoom [0, 224] pixel coords & Push-T [0, 512] coords map to exact coarse cells
    c_fr = _xy_to_coarse_cell(np.array([[10.0, 10.0], [210.0, 210.0]]), "fourroom")
    assert list(c_fr) == [0, 63]
    c_pt = _xy_to_coarse_cell(np.array([[20.0, 20.0], [490.0, 490.0]]), "pusht")
    assert list(c_pt) == [0, 63]


@pytest.mark.parametrize(
    "config_name",
    [
        "fourroom_hjepa_l2_soca96",
        "fourroom_hjepa_l2_uniform64",
        "fourroom_hjepa_l2_rand96",
        "fourroom_hjepa_l2_qta88",
        "fourroom_hjepa_l2_ste_only",
        "pusht_hjepa_l2_soca96",
        "pusht_hjepa_l2_uniform64",
        "pusht_hjepa_l2_rand96",
        "pusht_hjepa_l2_idm_only",
        "cube_hjepa_l2_soca96",
        "ant_hjepa_l2_soca96",
    ],
)
def test_all_soca_configs_ddp_zero_unused_params(config_name):
    """Every socaJEPA/ablation config must give every trainable param a finite grad (DDP-safe)."""
    from scripts.bench_vram_speed import _make_synthetic_batch

    _register_eval_resolver()
    cfg_dir = str((HJEPA_DIR / "config" / "train").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name=config_name)
    wm, losses = create_world_model(cfg)
    wm.train()
    mod = SimpleNamespace(model=wm, global_step=1, log_dict=lambda *a, **kw: None, **losses)
    batch = _make_synthetic_batch(cfg, batch_size=2, device=torch.device("cpu"))
    out = hjepa_forward(mod, batch, "train", cfg, normalize_batch=lambda b: None)
    loss = out["loss"]
    assert torch.isfinite(loss)
    loss.backward()

    unused = [name for name, p in wm.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused, f"{config_name} has unused params (would crash DDP): {unused[:10]}"
    non_finite = [
        name for name, p in wm.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()
    ]
    assert not non_finite, f"{config_name} has non-finite grads: {non_finite[:10]}"


def test_plot_notebook_summary_renders_all_dashboards(tmp_path):
    pytest.importorskip("matplotlib")
    import json
    from scripts.plot_notebook_summary import (
        plot_diagnostics_detail,
        plot_ood_distractor_curve,
        plot_planning_breakdown,
        plot_profile_bar,
        plot_train_dashboard,
        plot_xray_and_eval,
    )

    # 1. Profile bar chart
    prof_path = tmp_path / "profile.json"
    prof_path.write_text(
        json.dumps(
            [
                {
                    "config": "fourroom_hjepa_l2",
                    "device": "Tesla T4",
                    "amp": "fp16",
                    "batch_size": 64,
                    "l1_encoder_gflops": 3.4,
                    "median_ms": 620.0,
                    "p10_ms": 600.0,
                    "p90_ms": 650.0,
                    "peak_alloc_gb": 11.2,
                    "peak_reserved_gb": 13.4,
                },
                {
                    "config": "fourroom_hjepa_l2_soca96",
                    "device": "Tesla T4",
                    "amp": "fp16",
                    "batch_size": 64,
                    "l1_encoder_gflops": 1.23,
                    "median_ms": 280.0,
                    "p10_ms": 270.0,
                    "p90_ms": 295.0,
                    "peak_alloc_gb": 5.4,
                    "peak_reserved_gb": 6.8,
                },
            ]
        )
    )
    out_prof = plot_profile_bar(prof_path, tmp_path / "out_prof.png")
    assert out_prof is not None and out_prof.stat().st_size > 1000

    # 2. Training dashboard (CSVLogger metrics.csv + train_efficiency.json)
    run_dir = tmp_path / "fourroom_hjepa_l2_soca96" / "seed42"
    csv_dir = run_dir / "lightning_logs" / "version_0"
    csv_dir.mkdir(parents=True)
    (csv_dir / "metrics.csv").write_text(
        "step,epoch,model_opt/level1,model_opt/level2,model_opt/level1_soca_gaze,"
        "train/loss,train/loss_level1,train/loss_level2,train/pred_loss_level1,train/pred_loss_level2,"
        "train/sigreg_loss_level1,train/sigreg_loss_level2,train/coarse_idm_loss_level1,"
        "train/gaze_kl_loss_level1,train/gaze_entropy_level1,train/idm_entropy_level1,train/idm_max_weight_level1,"
        "train/soca/gaze_head_grad_norm,train/soca/scout_grad_norm,train/soca/coarse_idm_grad_norm,"
        "train/health/erank_h,train/health/erank_z,train/health/f_h,train/health/cos_h,train/health/cos_z,"
        "train/dim_std_loss_level1,train/dim_std_loss_level2,"
        "train/sys/vram_alloc_gb,train/sys/vram_peak_alloc_gb,train/sys/vram_peak_reserved_gb,train/sys/step_ms\n"
        "0,0,5e-5,1e-5,1e-3,1.2,0.8,0.4,0.3,0.2,2.5,1.0,0.3,0.1,3.9,2.1,0.45,0.02,0.01,0.03,45.0,42.0,0.82,0.2,0.05,0.9,0.8,4.1,5.2,6.4,280.0\n"
        "50,0,4.9e-5,9.8e-6,9.8e-4,0.9,0.6,0.3,0.2,0.15,1.8,0.7,0.2,0.08,3.1,1.4,0.68,0.03,0.02,0.04,52.0,49.0,0.88,0.15,0.02,0.95,0.9,4.2,5.3,6.5,275.0\n"
    )
    (run_dir / "train_efficiency.json").write_text(
        json.dumps({"device": "Tesla T4", "max_peak_alloc_gb": 5.3, "max_peak_reserved_gb": 6.5, "epochs": []})
    )
    out_dash = plot_train_dashboard(run_dir, tmp_path / "out_dash.png")
    assert out_dash is not None and out_dash.stat().st_size > 1000
    out_det = plot_diagnostics_detail(run_dir, tmp_path / "out_det.png")
    assert out_det is not None and out_det.stat().st_size > 1000

    # 3. X-Ray & eval chart
    xray_path = tmp_path / "xray.json"
    xray_path.write_text(
        json.dumps(
            {
                "health": {"erank_h": 55.2, "erank_z": 51.0, "f_h": 0.91, "status": "Normal"},
                "probe_r2": {"xy_pre": 0.92, "xy_post": 0.89, "distractor0_xy_pre": 0.45, "distractor0_xy_post": 0.40},
                "gaze": {
                    "agent_recall_live_exact": 0.72,
                    "agent_recall_live_r1": 0.94,
                    "agent_recall_goal_exact": 0.68,
                    "agent_recall_goal_r1": 0.91,
                    "distractor_split_rate": 0.08,
                },
                "h3_ste_grad_norm": 1.23e-2,
            }
        )
    )
    eval_dir = run_dir / "eval_l2"
    eval_dir.mkdir(parents=True)
    (eval_dir / "metrics.yaml").write_text(
        "success_rate: 80.0\n"
        "evaluation_time: 120.5\n"
        "episode_successes:\n- true\n- false\n"
        "steps_to_success:\n- 24\n- .nan\n"
        "loaded_eval_original_lengths:\n- 76\n- 76\n"
    )
    (eval_dir / "planning_compute.json").write_text(
        json.dumps([
            {"level": 1, "horizon": 2, "wall_clock": 0.9},
            {"level": 2, "horizon": 6, "wall_clock": 2.7},
        ])
    )
    out_xray = plot_xray_and_eval(xray_path, eval_dir, tmp_path / "out_xray.png")
    assert out_xray is not None and out_xray.stat().st_size > 1000
    out_plan = plot_planning_breakdown(eval_dir, tmp_path / "out_plan.png")
    assert out_plan is not None and out_plan.stat().st_size > 1000

    # 5. 3-tier QuadTree overlay & heatmap helpers
    import numpy as np
    import matplotlib.pyplot as plt
    from scripts.viz_socajepa import _default_heatmap_path, _draw_prob_heatmap, _draw_quadtree_overlay, _softmax_np

    assert _default_heatmap_path(tmp_path / "stage0_splits.png").name == "stage0_gaze_heatmap.png"
    assert _default_heatmap_path(tmp_path / "splits_s42.png").name == "splits_s42_gaze_heatmap.png"
    fig, ax = plt.subplots(1, 2, figsize=(6, 3))
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    logits = np.linspace(-1.0, 2.0, 64)
    splits = np.argsort(-logits)[:8]
    _draw_quadtree_overlay(ax[0], img, splits, "3-tier", gaze_logits=logits)
    _draw_prob_heatmap(ax[1], img, _softmax_np(logits), "heatmap")
    viz_out = tmp_path / "viz_check.png"
    fig.savefig(viz_out)
    plt.close(fig)
    assert viz_out.stat().st_size > 1000

    # 4. OOD distractor curve
    for d, sr in ((1, 82.0), (3, 76.0), (5, 70.0)):
        d_dir = run_dir / f"eval_ood_d{d}"
        d_dir.mkdir(parents=True)
        (d_dir / "metrics.yaml").write_text(f"success_rate: {sr}\n")
    out_ood = plot_ood_distractor_curve(run_dir, tmp_path / "out_ood.png")
    assert out_ood is not None and out_ood.stat().st_size > 1000


def test_coarse_idm_breaks_static_wall_symmetry():
    """H1 temporal-change IDM must prefer a moving cell over high-contrast static walls at step 0."""
    torch.manual_seed(0)
    idm = CoarseAttentionIDM(scout_dim=32, action_dim=4, score_hidden_dim=64, act_hidden_dim=64)
    B, T, C, D = 4, 3, 64, 32

    # High-contrast static wall cells (norm ~10) vs quiet background, identical across t and t+1.
    f = torch.zeros(B, T, C, D)
    wall_cells = [3, 11, 19, 27, 35, 43, 51, 59]
    f[:, :, wall_cells, :] = 10.0

    # Moving agent cell changes between t and t+1.
    agent_cell = 10
    f[:, 0, agent_cell, :] = 0.0
    f[:, 1, agent_cell, :] = 2.0
    f[:, 2, agent_cell, :] = -2.0

    gaze_logits = torch.zeros(B, T, C, requires_grad=True)
    actions = torch.randn(B, T, 4)
    out = idm(f, gaze_logits, actions)

    # Moving agent cell must strictly beat every static wall cell from initialization
    # and break the 64-way softmax dilution barrier (ln 64 = 4.16).
    w_mean = out["w_idm"].mean(dim=(0, 1))  # (64,)
    assert float(w_mean[agent_cell]) > float(w_mean[wall_cells].max()) * 10.0
    assert float(out["idm_max_weight"]) > 0.30
    assert float(out["idm_entropy"]) < 2.5

    # Verify all trainable IDM params (including motion_scale) and gaze_logits get finite grads.
    total = out["idm_loss"] + 0.2 * out["gaze_kl_loss"]
    total.backward()
    assert idm.motion_scale.grad is not None and torch.isfinite(idm.motion_scale.grad)
    assert gaze_logits.grad is not None and float(gaze_logits.grad.abs().max()) > 0.0
    for name, p in idm.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"


class _TinyTransformedDataset(torch.utils.data.Dataset):
    def __init__(self, transform):
        self.transform = transform

    def __len__(self):
        return 8

    def __getitem__(self, idx):
        sample = {"action": torch.tensor([float(idx), float(idx) * 2.0])}
        return self.transform(sample)


def test_spawn_dataloader_pickles_column_normalizers():
    """Column normalizers must pickle cleanly for multiprocessing_context='spawn' DataLoader."""
    import pickle
    from torch.utils.data import DataLoader
    from data import Compose, get_column_normalizer, get_column_normalizer_from_artifact

    class _DummyDS:
        def get_col_stats(self, col):
            return [1.0, 2.0], [2.0, 4.0]

    t1 = get_column_normalizer(_DummyDS(), "action", "action")
    t2 = get_column_normalizer_from_artifact(
        {"stats": {"action": {"mean": [0.0, 0.0], "std": [1.0, 1.0]}}},
        "action",
        "action",
        fill_nan=True,
    )
    comp = Compose(t1, t2)
    restored = pickle.loads(pickle.dumps(comp))
    out = restored({"action": torch.tensor([3.0, 6.0])})
    assert torch.allclose(out["action"], torch.tensor([1.0, 1.0]))

    ds = _TinyTransformedDataset(comp)
    loader = DataLoader(ds, batch_size=4, num_workers=2, multiprocessing_context="spawn")
    batches = list(loader)
    assert len(batches) == 2
    assert batches[0]["action"].shape == (4, 2)


def test_hjepa_forward_drops_raw_pixels_after_encoding():
    """hjepa_forward must drop raw pixel tensors from batch & output to avoid step VRAM retention."""
    from scripts.bench_vram_speed import _make_synthetic_batch

    _register_eval_resolver()
    cfg_dir = str((HJEPA_DIR / "config" / "train").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name="ant_hjepa_l2_soca96")
    wm, losses = create_world_model(cfg)
    mod = SimpleNamespace(model=wm, global_step=1, log_dict=lambda *a, **kw: None, **losses)
    batch = _make_synthetic_batch(cfg, batch_size=2, device=torch.device("cpu"))
    assert "pixels_level1" in batch
    out = hjepa_forward(mod, batch, "train", cfg, normalize_batch=lambda b: None)
    assert "pixels_level1" not in batch
    assert "pixels_level1" not in out
    assert torch.isfinite(out["loss"])
    out["loss"].backward()


def test_split_level1_soca_gaze_params_disjoint_and_complete():
    """Level-1 param split must isolate scout/gaze_head/coarse_idm without dropping params."""
    from hjepa_utils import split_level1_soca_gaze_params

    _register_eval_resolver()
    cfg_dir = str((HJEPA_DIR / "config" / "train").resolve())
    for cfg_name, expect_gaze in (
        ("fourroom_hjepa_l2_soca96", True),
        ("ant_hjepa_l2_soca96", True),
        ("fourroom_hjepa_l2_ste_only", True),
        ("pusht_hjepa_l2_idm_only", True),
        ("fourroom_hjepa_l2_uniform64", False),
    ):
        with initialize_config_dir(version_base=None, config_dir=cfg_dir):
            cfg = compose(config_name=cfg_name)
        wm, _ = create_world_model(cfg)
        l1 = wm.get_level(1)
        wm_params, gaze_params = split_level1_soca_gaze_params(l1)
        all_req = [p for p in l1.parameters() if p.requires_grad]
        wm_ids = {id(p) for p in wm_params}
        gaze_ids = {id(p) for p in gaze_params}
        assert wm_ids.isdisjoint(gaze_ids)
        assert len(wm_params) + len(gaze_params) == len(all_req)
        assert (len(gaze_params) > 0) == expect_gaze






