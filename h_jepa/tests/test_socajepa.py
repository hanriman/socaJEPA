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

from hjepa_utils import create_world_model, hjepa_forward, split_level1_soca_gaze_params
from models.socajepa import (
    CoarseAttentionIDM,
    GeomPosMLP,
    QuadTreeTokenizer,
    SocaAttnPoolReadout,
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


def test_h3_ste_shift_invariant_and_fp32_safe():
    """H3 STE must remain non-zero and shift-invariant under large gaze logit offsets and AMP."""
    torch.manual_seed(11)
    x = torch.randn(2, 3, 64, 64)
    m_base = SocaViT(size="tiny", image_size=64, patch_size=4, mode="quadtree_b", num_rand_splits=0, ste_enabled=True)
    m_pos = SocaViT(size="tiny", image_size=64, patch_size=4, mode="quadtree_b", num_rand_splits=0, ste_enabled=True)
    m_neg = SocaViT(size="tiny", image_size=64, patch_size=4, mode="quadtree_b", num_rand_splits=0, ste_enabled=True)
    m_pos.load_state_dict(m_base.state_dict())
    m_neg.load_state_dict(m_base.state_dict())
    with torch.no_grad():
        m_pos.tokenizer.gaze_head.net[-1].bias.add_(50.0)
        m_neg.tokenizer.gaze_head.net[-1].bias.sub_(50.0)

    out_b = m_base(x)
    out_p = m_pos(x)
    out_n = m_neg(x)
    assert torch.equal(out_b.split_indices, out_p.split_indices)
    assert torch.allclose(out_b.last_hidden_state, out_p.last_hidden_state, atol=1e-6)
    assert torch.allclose(out_b.last_hidden_state, out_n.last_hidden_state, atol=1e-6)

    out_b.last_hidden_state[:, 0].pow(2).mean().backward()
    out_p.last_hidden_state[:, 0].pow(2).mean().backward()
    out_n.last_hidden_state[:, 0].pow(2).mean().backward()

    g_b = m_base.tokenizer.gaze_head.net[-1].weight.grad
    g_p = m_pos.tokenizer.gaze_head.net[-1].weight.grad
    g_n = m_neg.tokenizer.gaze_head.net[-1].weight.grad
    assert g_b is not None and torch.isfinite(g_b).all() and float(g_b.abs().sum()) > 0.0
    assert torch.allclose(g_b, g_p, rtol=1e-4, atol=1e-6)
    assert torch.allclose(g_b, g_n, rtol=1e-4, atol=1e-6)

    m_base.zero_grad()
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_amp = m_base(x)
        loss_amp = out_amp.last_hidden_state[:, 0].pow(2).mean()
    loss_amp.backward()
    g_amp = m_base.tokenizer.gaze_head.net[-1].weight.grad
    assert g_amp is not None and torch.isfinite(g_amp).all() and float(g_amp.abs().sum()) > 0.0


def test_random_split_eval_determinism_and_frame_diversity():
    """Random-Split-96 must be deterministic in eval() while varying across distinct frames."""
    torch.manual_seed(3)
    model = SocaViT(size="tiny", image_size=64, patch_size=4, mode="random_split", num_splits=8)
    model.eval()
    x = torch.randn(4, 3, 64, 64)
    out1 = model(x)
    out2 = model(x)
    assert torch.equal(out1.split_indices, out2.split_indices)
    assert torch.allclose(out1.last_hidden_state, out2.last_hidden_state, atol=1e-6)

    out_single = model(x[1:2])
    assert torch.equal(out_single.split_indices[0], out1.split_indices[1])
    assert torch.allclose(out_single.last_hidden_state[0], out1.last_hidden_state[1], atol=1e-5)
    assert not torch.equal(out1.split_indices[0], out1.split_indices[1])


def test_rope_all_frequency_bands_non_aliased():
    """Every SR-RoPE frequency band must vary spatially on both coarse and fine grids (no period=1 alias)."""
    periods = make_rope_periods(head_dim=64, base=100.0)
    assert float(periods.min()) > 1.01
    assert torch.isclose(periods[-1], torch.tensor(100.0), atol=1e-5)

    coarse_geom, fine_geom = build_quadtree_grid_geometry(8)
    for pos in (coarse_geom[None, :, :2], fine_geom.reshape(1, 256, 3)[..., :2]):
        rope = compute_2d_rope(positions=pos, periods=periods, rope_scale=8.0)
        assert (rope.sin[0, 0].std(dim=0) > 1e-3).all()
        assert (rope.cos[0, 0].std(dim=0) > 1e-3).all()


def test_socavit_conv2d_init_and_antmaze_zero_motion_prior():
    """Verify Conv2d std=0.02 init, AntMaze init_motion_scale=0.0, and lambda_idm=0 DDP guard."""
    m = SocaViT(size="tiny", image_size=64, patch_size=4, mode="quadtree_b")
    for conv in (m.tokenizer.patch_proj, m.tokenizer.scout.patch_embed):
        assert float(conv.weight.std()) < 0.05
        assert float(conv.bias.abs().max()) == 0.0

    _register_eval_resolver()
    cfg_dir = str((HJEPA_DIR / "config" / "train").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name="ant_hjepa_l2_soca96")
    wm, _ = create_world_model(cfg)
    assert float(wm.get_level(1).coarse_idm.motion_scale.item()) == 0.0

    bad_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    bad_cfg.level1.coarse_idm.lambda_idm = 0.0
    bad_cfg.level1.coarse_idm.lambda_gaze = 0.02
    with pytest.raises(ValueError, match="lambda_idm > 0"):
        create_world_model(bad_cfg)


def test_revert_sync_batchnorm_portable():
    """_revert_sync_batchnorm must convert SyncBatchNorm to BatchNorm1d with preserved stats."""
    from utils import _revert_sync_batchnorm

    mod = torch.nn.Sequential(
        torch.nn.Linear(8, 16),
        torch.nn.SyncBatchNorm(16),
        torch.nn.GELU(),
    )
    with torch.no_grad():
        mod[1].weight.fill_(1.7)
        mod[1].bias.fill_(-0.3)
        mod[1].running_mean.fill_(0.25)
        mod[1].running_var.fill_(2.5)
    portable = _revert_sync_batchnorm(mod)
    assert not any(isinstance(sub, torch.nn.SyncBatchNorm) for sub in portable.modules())
    assert isinstance(portable[1], torch.nn.BatchNorm1d)
    assert torch.allclose(portable[1].weight, mod[1].weight)
    assert torch.allclose(portable[1].running_var, mod[1].running_var)
    portable.train()
    y = portable(torch.randn(4, 8))
    assert y.shape == (4, 16) and torch.isfinite(y).all()


def test_probe_latents_standardized_ridge_nan_and_multi_distractor():
    """Ridge R^2 must be feature-scale invariant & NaN-safe; distractor metrics must handle d=0..5."""
    import numpy as np
    from scripts.probe_latents import (
        _compute_distractor_gaze_metrics,
        _compute_gaze_distribution_stats,
        _ridge_groupkfold_r2,
    )

    rng = np.random.default_rng(0)
    x = rng.normal(size=(100, 16))
    w_true = rng.normal(size=(16, 2))
    y = x @ w_true + 0.05 * rng.normal(size=(100, 2))
    groups = np.repeat(np.arange(10), 10)

    r2_base = _ridge_groupkfold_r2(x, y, groups)
    r2_scaled = _ridge_groupkfold_r2(x * 100.0, y, groups)
    assert r2_base > 0.9
    assert abs(r2_base - r2_scaled) < 1e-5

    y_nan = y.copy()
    y_nan[:10] = np.nan
    r2_nan = _ridge_groupkfold_r2(x, y_nan, groups)
    assert np.isfinite(r2_nan) and r2_nan > 0.9

    # Multi-distractor gaze metrics: d=0 empty, d=1 chance=1/64, d=3 multi-slot with NaNs.
    splits = np.tile(np.arange(8), (4, 1))
    d0 = np.full((4, 5, 2), np.nan)
    assert _compute_distractor_gaze_metrics(splits, d0) == {}

    d3 = np.full((4, 5, 2), np.nan)
    d3[:, 0] = [10.0, 10.0]   # cell 0 (hit)
    d3[:, 1] = [40.0, 10.0]   # cell 1 (hit)
    d3[:, 2] = [200.0, 200.0] # cell 63 (miss)
    m3 = _compute_distractor_gaze_metrics(splits, d3)
    assert abs(m3["distractor_split_rate"] - (2.0 / 8.0)) < 1e-4
    assert abs(m3["distractor_split_chance"] - (3.0 / 64.0)) < 1e-4
    assert m3["distractor_recall_any"] == 1.0

    ent, mass = _compute_gaze_distribution_stats(np.zeros((4, 64)))
    assert abs(ent - float(np.log(64))) < 1e-3
    assert abs(mass - (8.0 / 64.0)) < 1e-4


def test_fourroom_ood_config_and_dual_curve_plot(tmp_path):
    """fourroom_l2 accepts world.distractor_colors and plot_ood_distractor_curve plots blue vs multicolor."""
    pytest.importorskip("matplotlib")
    from scripts.plot_notebook_summary import plot_ood_distractor_curve, plot_xray_and_eval

    _register_eval_resolver()
    eval_dir = str((HJEPA_DIR / "config" / "eval").resolve())
    with initialize_config_dir(version_base=None, config_dir=eval_dir):
        cfg = compose(config_name="fourroom_l2", overrides=["world.distractor_colors=[[0,114,178]]"])
    assert OmegaConf.to_container(cfg.world.distractor_colors) == [[0, 114, 178]]

    for mode, vals in (("blue", ((0, 88.0), (1, 82.0), (3, 78.0))), ("multicolor", ((1, 82.0), (3, 72.0)))):
        for d, sr in vals:
            d_dir = tmp_path / f"eval_ood_{mode}_d{d}"
            d_dir.mkdir(parents=True)
            (d_dir / "metrics.yaml").write_text(f"success_rate: {sr}\n")
    out_ood = plot_ood_distractor_curve(tmp_path, tmp_path / "ood_dual.png")
    assert out_ood is not None and out_ood.stat().st_size > 1000

    import json
    xray_p = tmp_path / "xray.json"
    xray_p.write_text(json.dumps({
        "health": {"erank_h": 40.0, "erank_z": 45.0, "f_h": 0.8, "status": "N"},
        "probe_r2": {"xy_pre": 0.9, "xy_post": 0.88},
        "gaze": {
            "gaze_entropy_live": 1.3,
            "top8_mass_live": 0.92,
            "agent_recall_live_exact": 0.95,
            "distractor_split_rate": 0.01,
            "distractor_split_chance": 0.0156,
            "distractor_recall_any": 0.08,
        },
        "h3_ste_grad_norm": 1e-4,
    }))
    out_xray = plot_xray_and_eval(xray_p, None, tmp_path / "xray_dual.png")
    assert out_xray is not None and out_xray.stat().st_size > 1000


def test_clip_and_unscale_optimizer_gradients_no_double_unscale_with_lightning_wrapper():
    """Unscaling a LightningOptimizer wrapper must unscale the underlying raw optimizer once."""
    from lightning.pytorch.core.optimizer import LightningOptimizer
    from hjepa_utils import clip_and_unscale_optimizer_gradients

    p_wm = torch.nn.Parameter(torch.tensor([1.0]))
    p_gaze = torch.nn.Parameter(torch.tensor([1.0]))
    raw_opt = torch.optim.SGD(
        [
            {"params": [p_wm], "name": "level1"},
            {"params": [p_gaze], "name": "level1_soca_gaze"},
        ],
        lr=1e-3,
    )
    lo = LightningOptimizer.__new__(LightningOptimizer)
    lo._optimizer = raw_opt
    lo._strategy = None
    lo._on_after_step = lambda: None
    lo._on_before_step = lambda: None

    scaler = torch.amp.GradScaler("cpu", init_scale=65536.0, enabled=True)
    scaler.scale((p_wm + p_gaze).sum()).backward()

    clip_and_unscale_optimizer_gradients(lo, clip_val=10.0, scaler=scaler, per_level=False)
    assert abs(float(p_wm.grad.item()) - 1.0) < 1e-5
    assert abs(float(p_gaze.grad.item()) - 1.0) < 1e-5

    # Simulates Lightning MixedPrecision.optimizer_step calling scaler.unscale_(lo._optimizer).
    with pytest.raises(RuntimeError, match="already been called"):
        scaler.unscale_(lo._optimizer)
    assert abs(float(p_wm.grad.item()) - 1.0) < 1e-5


def test_grad_clip_mixin_defers_to_on_before_optimizer_step_with_amp_scaler():
    """GradClipMixin must let MixedPrecision.optimizer_step unscale once, then clip unscaled grads."""
    from types import SimpleNamespace
    import lightning as pl
    from lightning.pytorch.core.optimizer import LightningOptimizer
    from hjepa_utils import GradClipMixin

    class DummyModule(GradClipMixin, pl.LightningModule):
        def __init__(self, p_wm, p_gaze):
            super().__init__()
            self.p_wm = p_wm
            self.p_gaze = p_gaze
            self._train_cfg = {"grad_clip_per_level": False}

    p_wm = torch.nn.Parameter(torch.tensor([1.0, 0.0]))
    p_gaze = torch.nn.Parameter(torch.tensor([1.0, 0.0]))
    mod = DummyModule(p_wm, p_gaze)

    raw_opt = torch.optim.SGD(
        [
            {"params": [p_wm], "name": "level1"},
            {"params": [p_gaze], "name": "level1_soca_gaze"},
        ],
        lr=0.1,
    )
    lo = LightningOptimizer.__new__(LightningOptimizer)
    lo._optimizer = raw_opt
    lo._strategy = None
    lo._on_after_step = lambda: None
    lo._on_before_step = lambda: None

    scaler = torch.amp.GradScaler("cpu", init_scale=65536.0, enabled=True)
    mod._trainer = SimpleNamespace(
        gradient_clip_val=1.0,
        precision_plugin=SimpleNamespace(scaler=scaler),
        strategy=None,
    )

    # Exact spt manual_optimization + Lightning MixedPrecision.optimizer_step sequence:
    # 1. scaled backward (true unscaled grads: p_wm = [100, 0], p_gaze = [0.5, 0])
    scaler.scale((100.0 * p_wm[0] + 0.5 * p_gaze[0])).backward()
    # 2. spt calls clip_gradients(LightningOptimizer) BEFORE opt.step() -> must defer, not unscale!
    mod.clip_gradients(lo, gradient_clip_val=1.0, gradient_clip_algorithm="norm")
    assert abs(float(p_gaze.grad[0].item()) - 0.5 * 65536.0) < 1e-1

    # 3. Lightning MixedPrecision.optimizer_step calls scaler.unscale_(raw_opt), then on_before_optimizer_step.
    scaler.unscale_(raw_opt)  # Must NOT raise "already been called"
    mod.on_before_optimizer_step(raw_opt)
    # p_wm clipped from 100.0 -> 1.0, while p_gaze remains untouched at true unscaled 0.5!
    assert abs(float(p_wm.grad[0].item()) - 1.0) < 1e-5
    assert abs(float(p_gaze.grad[0].item()) - 0.5) < 1e-5

    # 4. scaler.step(raw_opt) + scaler.update() completes cleanly.
    scaler.step(raw_opt)
    scaler.update()
    assert abs(float(p_wm.data[0].item()) - 0.9) < 1e-5
    assert abs(float(p_gaze.data[0].item()) - 0.95) < 1e-5

    # 5. Without an active GradScaler (bf16-mixed / 32-true), clip_gradients clips immediately.
    raw_opt.zero_grad()
    mod._trainer.precision_plugin.scaler = None
    (50.0 * p_wm[0] + 0.25 * p_gaze[0]).backward()
    mod.clip_gradients(lo, gradient_clip_val=1.0, gradient_clip_algorithm="norm")
    assert abs(float(p_wm.grad[0].item()) - 1.0) < 1e-5
    assert abs(float(p_gaze.grad[0].item()) - 0.25) < 1e-5


def test_coarse_idm_confidence_weighting_downweights_high_error_steps():
    """Boltzmann IDM confidence must downweight high-MSE transitions in H2 gaze_kl_loss."""
    torch.manual_seed(7)
    cidm = CoarseAttentionIDM(scout_dim=16, action_dim=4, score_hidden_dim=16, act_hidden_dim=16, confidence_beta=1.0)
    cidm_unweighted = CoarseAttentionIDM(scout_dim=16, action_dim=4, score_hidden_dim=16, act_hidden_dim=16, confidence_beta=0.0)
    cidm_unweighted.load_state_dict(cidm.state_dict())

    B, T, C, D, A = 2, 2, 64, 16, 4
    scout = torch.randn(B, T, C, D)
    gaze_logits = torch.zeros(B, T, C)
    gaze_logits[0, 0, 5] = 4.0  # low KL when matching sample 0; high KL on sample 1 if peaked differently
    # Make sample 0 have near-zero IDM error and sample 1 have large IDM error.
    with torch.no_grad():
        base_out = cidm(scout, gaze_logits, torch.zeros(B, T, A))
        # Use target matching sample 0 accurately, wrong for sample 1:
        f_t = scout[:, :-1].float()
        delta = scout[:, 1:].float() - f_t
        pooled = (base_out["w_idm"].unsqueeze(-1) * torch.cat([f_t, delta], dim=-1)).sum(dim=-2)
        pred_act = cidm.act_mlp(pooled)
    target_act = pred_act.clone().detach()
    target_act[1] = target_act[1] + 20.0  # large MSE on transition b=1 -> low confidence
    # Make sample 0 and sample 1 have asymmetric KL values so weighting changes gaze_kl_loss.
    gaze_logits[1, 0, 0] = -4.0

    out_w = cidm(scout, gaze_logits, target_act)
    out_u = cidm_unweighted(scout, gaze_logits, target_act)
    assert torch.allclose(out_w["idm_loss"], out_u["idm_loss"], atol=1e-6)
    assert 0.0 < float(out_w["gaze_conf_eff_frac"].item()) < 0.99
    assert float(out_u["gaze_conf_eff_frac"].item()) == pytest.approx(1.0, abs=1e-5)
    assert not torch.allclose(out_w["gaze_kl_loss"], out_u["gaze_kl_loss"], atol=1e-4)


def test_hf_vit_freezes_mask_token_when_enabled():
    """HF ViTModel keeps mask_token for Uniform-256 checkpoint compatibility with requires_grad=False."""
    from models.encoders.hf_vit import create_hf_vit

    model = create_hf_vit(
        size="tiny",
        image_size=64,
        patch_size=8,
        use_mask_token=True,
    )
    assert model.embeddings.mask_token is not None
    assert model.embeddings.mask_token.requires_grad is False


def test_resume_checkpoint_and_model_object_callback_mirroring(tmp_path):
    """ModelObjectCallBack and ResumeCheckpoint must mirror saved artifacts atomically."""
    from utils import ModelObjectCallBack, ResumeCheckpoint

    primary_dir = tmp_path / "primary"
    mirror_dir = tmp_path / "mirror"
    primary_dir.mkdir()

    dummy_model = torch.nn.Linear(4, 2)
    pl_mod = SimpleNamespace(model=dummy_model)

    def _save_ckpt(path_str: str) -> None:
        torch.save({"step": 100}, path_str)

    trainer = SimpleNamespace(
        is_global_zero=True,
        current_epoch=0,
        max_epochs=1,
        save_checkpoint=_save_ckpt,
        fit_loop=SimpleNamespace(epoch_loop=SimpleNamespace(batch_progress=SimpleNamespace(total=SimpleNamespace(processed=20)))),
    )

    obj_cb = ModelObjectCallBack(
        dirpath=primary_dir,
        filename="test_model",
        epoch_interval=1,
        mirror_dirpath=mirror_dir,
    )
    obj_cb.on_train_epoch_end(trainer, pl_mod)

    ep_primary = primary_dir / "test_model_epoch_1_object.ckpt"
    ep_mirror = mirror_dir / "test_model_epoch_1_object.ckpt"
    final_primary = primary_dir / "test_model_object.ckpt"
    final_mirror = mirror_dir / "test_model_object.ckpt"
    assert ep_primary.is_file() and ep_mirror.is_file()
    assert final_primary.is_file() and final_mirror.is_file()
    assert ep_primary.read_bytes() == ep_mirror.read_bytes()
    assert final_primary.read_bytes() == final_mirror.read_bytes()

    resume_primary = primary_dir / "lightning_resume" / "last.ckpt"
    resume_mirror = mirror_dir / "lightning_resume" / "last.ckpt"
    res_cb = ResumeCheckpoint(resume_primary, every_n=20, mirror_path=resume_mirror)
    res_cb.on_train_batch_end(trainer, pl_mod, None, None, 0)
    assert resume_primary.is_file() and resume_mirror.is_file()
    assert resume_primary.read_bytes() == resume_mirror.read_bytes()


def test_probe_latents_loads_pt_trajectories_and_distractor_mean_xy(tmp_path):
    """evaluate_checkpoint must read OOD .pt trajectories and compute distractor_mean_xy leakage."""
    import numpy as np
    from scripts.probe_latents import evaluate_checkpoint

    _register_eval_resolver()
    cfg_dir = str((HJEPA_DIR / "config" / "train").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name="fourroom_hjepa_l2_soca96")
    wm, _ = create_world_model(cfg)
    ckpt_path = tmp_path / "dummy_object.ckpt"
    torch.save(wm, ckpt_path)

    rng = np.random.default_rng(123)
    episodes = []
    for _ in range(6):
        T = 10
        xy = rng.uniform(10.0, 210.0, size=(T, 2)).astype(np.float32)
        d_xy = np.full((T, 5, 2), np.nan, dtype=np.float32)
        d_xy[:, 0] = rng.uniform(10.0, 210.0, size=(T, 2)).astype(np.float32)
        d_xy[:, 1] = rng.uniform(10.0, 210.0, size=(T, 2)).astype(np.float32)
        episodes.append({
            "pixels": torch.randint(0, 255, (T, 3, 224, 224), dtype=torch.uint8),
            "xy": torch.from_numpy(xy),
            "distractor_xy": torch.from_numpy(d_xy),
            "distractor0_xy": torch.from_numpy(d_xy[:, 0]),
            "distractor1_xy": torch.from_numpy(d_xy[:, 1]),
        })
    pt_path = tmp_path / "ood_d2.pt"
    torch.save({"format": "fourroom_expert_eval_trajs_v1", "data": episodes}, pt_path)

    res = evaluate_checkpoint(
        ckpt_path,
        pt_path,
        env="fourroom",
        max_episodes=6,
        batch_size=4,
        frameskip=2,
        device=torch.device("cpu"),
    )
    assert res["num_frames"] == 30
    assert "distractor_mean_xy_post" in res["probe_r2"]
    assert "distractor_split_rate" in res["gaze"]
    assert "distractor_recall_any" in res["gaze"]


def test_plot_ood_distractor_curve_renders_3panel_with_xray_json(tmp_path):
    """plot_ood_distractor_curve upgrades cleanly to a 3-panel RQ4 figure when xray_ood_* JSONs exist."""
    import json
    pytest.importorskip("matplotlib")
    from scripts.plot_notebook_summary import plot_ood_distractor_curve

    for mode, ds in (("blue", (0, 1, 3)), ("multicolor", (3,))):
        for d in ds:
            d_dir = tmp_path / f"eval_ood_{mode}_d{d}"
            d_dir.mkdir(parents=True)
            (d_dir / "metrics.yaml").write_text(f"success_rate: {90.0 - d * 5.0}\n")
            xjson = {
                "probe_r2": {"xy_post": 0.9, **({"distractor_mean_xy_post": 0.05 * d} if d > 0 else {})},
                "gaze": {
                    "distractor_split_rate": 0.01 * d,
                    "distractor_split_chance": min(d, 64) / 64.0,
                    "distractor_recall_any": min(1.0, 0.08 * d),
                },
            }
            (tmp_path / f"xray_ood_{mode}_d{d}.json").write_text(json.dumps(xjson))

    out_png = plot_ood_distractor_curve(tmp_path, tmp_path / "ood_3panel.png")
    assert out_png is not None and out_png.stat().st_size > 1000


def test_resume_guardrail_strict_fresh_and_resume_validation(tmp_path):
    """Fail-loud resume guardrail must reject 'auto', prevent clobbering, and validate resume state."""
    from utils import validate_run_resume_state, write_resume_metadata

    _register_eval_resolver()
    cfg_dir = str((HJEPA_DIR / "config" / "train").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name="fourroom_hjepa_l2_soca96", overrides=["seed=42", "loader.batch_size=128", "trainer.precision=bf16-mixed"])

    drive_ckpts = tmp_path / "drive_ckpts"
    drive_ckpts.mkdir()
    local_ckpts = tmp_path / "local_ckpts"

    # 1. Non-symlink ckpts directory fails loud when symlink target required.
    local_ckpts.mkdir()
    with pytest.raises(RuntimeError, match="symlink"):
        validate_run_resume_state(
            local_ckpts / "run", cfg, resume_mode="fresh", ckpt_root=local_ckpts, require_ckpt_root_target=drive_ckpts
        )
    local_ckpts.rmdir()
    local_ckpts.symlink_to(drive_ckpts)

    # 2. 'auto' or invalid mode must fail loud.
    run_dir = local_ckpts / "fourroom" / "fourroom_hjepa_l2_soca96" / "seed42"
    with pytest.raises(ValueError, match="no 'auto' mode"):
        validate_run_resume_state(run_dir, cfg, resume_mode="auto", ckpt_root=local_ckpts, require_ckpt_root_target=drive_ckpts)

    # 3. 'fresh' passes on clean dir and ignores hydra/ subdir.
    (run_dir / "hydra").mkdir(parents=True)
    res_fresh = validate_run_resume_state(
        run_dir, cfg, resume_mode="fresh", ckpt_root=local_ckpts, require_ckpt_root_target=drive_ckpts
    )
    assert res_fresh["mode"] == "fresh"

    # 4. 'resume' fails loud when last.ckpt is missing.
    with pytest.raises(FileNotFoundError, match="last.ckpt"):
        validate_run_resume_state(run_dir, cfg, resume_mode="resume")

    # 5. 'fresh' fails loud once prior run artifacts exist.
    write_resume_metadata(run_dir, cfg)
    torch.save({"stats": {}}, run_dir / "normalizer.pt")
    resume_file = run_dir / "lightning_resume" / "last.ckpt"
    resume_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {"w": torch.tensor(1.0)}, "optimizer_states": [{}], "epoch": 2, "global_step": 4000}, resume_file)
    with pytest.raises(FileExistsError, match="refused to overwrite"):
        validate_run_resume_state(run_dir, cfg, resume_mode="fresh")

    # 6. 'resume' passes with valid matching artifacts.
    res_ok = validate_run_resume_state(
        run_dir, cfg, resume_mode="resume", ckpt_root=local_ckpts, require_ckpt_root_target=drive_ckpts
    )
    assert res_ok["mode"] == "resume" and res_ok["epoch"] == 2 and res_ok["global_step"] == 4000

    # 7. 'resume' fails loud on fingerprint mismatch (seed/precision/batch_size).
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg_bad_seed = compose(config_name="fourroom_hjepa_l2_soca96", overrides=["seed=43", "loader.batch_size=128", "trainer.precision=bf16-mixed"])
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        validate_run_resume_state(run_dir, cfg_bad_seed, resume_mode="resume")

    # 8. 'resume' fails loud on already completed run (epoch >= max_epochs or final object ckpt).
    torch.save({"state_dict": {"w": torch.tensor(1.0)}, "optimizer_states": [{}], "epoch": 7, "global_step": 14000}, resume_file)
    with pytest.raises(RuntimeError, match="already completed"):
        validate_run_resume_state(run_dir, cfg, resume_mode="resume")

    # 9. 'resume' fails loud on corrupt checkpoint file.
    resume_file.write_bytes(b"corrupt-bytes")
    with pytest.raises(RuntimeError, match="Corrupt or unreadable"):
        validate_run_resume_state(run_dir, cfg, resume_mode="resume")


def test_resume_guardrail_pos_and_readout_mode_fingerprint(tmp_path):
    """Resume fingerprint must reject pos_mode/readout_mode mismatches while supporting legacy meta."""
    import json
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from utils import RESUME_META_FILENAME, validate_run_resume_state, write_resume_metadata

    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval)

    cfg_dir = str((HJEPA_DIR / "config" / "train").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg_sr = compose(
            config_name="pusht_hjepa_l2_soca96",
            overrides=["seed=42", "loader.batch_size=128", "trainer.precision=bf16-mixed", "level1.encoder.pos_mode=sr_rope", "level1.encoder.readout_mode=cls"],
        )
        cfg_lq = compose(
            config_name="pusht_hjepa_l2_soca96",
            overrides=["seed=42", "loader.batch_size=128", "trainer.precision=bf16-mixed", "level1.encoder.pos_mode=learned_quadtree", "level1.encoder.readout_mode=cls"],
        )
        cfg_ap = compose(
            config_name="pusht_hjepa_l2_soca96",
            overrides=["seed=42", "loader.batch_size=128", "trainer.precision=bf16-mixed", "level1.encoder.pos_mode=sr_rope", "level1.encoder.readout_mode=attn_pool"],
        )

    run_dir = tmp_path / "pusht_soca96" / "seed42"
    write_resume_metadata(run_dir, cfg_sr)
    torch.save({"stats": {}}, run_dir / "normalizer.pt")
    resume_file = run_dir / "lightning_resume" / "last.ckpt"
    resume_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {"w": torch.tensor(1.0)}, "optimizer_states": [{}], "epoch": 1, "global_step": 1000}, resume_file)

    with pytest.raises(ValueError, match="pos_mode"):
        validate_run_resume_state(run_dir, cfg_lq, resume_mode="resume")
    with pytest.raises(ValueError, match="readout_mode"):
        validate_run_resume_state(run_dir, cfg_ap, resume_mode="resume")

    # Legacy resume_meta.json without pos_mode/readout_mode must backfill to sr_rope/cls.
    meta_path = run_dir / RESUME_META_FILENAME
    meta = json.loads(meta_path.read_text())
    meta["fingerprint"].pop("pos_mode")
    meta["fingerprint"].pop("readout_mode")
    meta_path.write_text(json.dumps(meta))
    assert validate_run_resume_state(run_dir, cfg_sr, resume_mode="resume")["fingerprint"]["pos_mode"] == "sr_rope"
    with pytest.raises(ValueError, match="pos_mode"):
        validate_run_resume_state(run_dir, cfg_lq, resume_mode="resume")


def test_resume_guardrail_ddp_worker_rank_does_not_trip_fresh(tmp_path, monkeypatch):
    """Spawned DDP worker ranks (> 0) must not fail fresh check on rank 0's metadata."""
    from utils import is_global_zero_process, validate_run_resume_state, write_resume_metadata

    for k in ("GLOBAL_RANK", "RANK", "LOCAL_RANK"):
        monkeypatch.delenv(k, raising=False)
    assert is_global_zero_process() is True

    monkeypatch.setenv("LOCAL_RANK", "0")
    assert is_global_zero_process() is True
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert is_global_zero_process() is False
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("RANK", "1")
    assert is_global_zero_process() is False

    _register_eval_resolver()
    cfg_dir = str((HJEPA_DIR / "config" / "train").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name="fourroom_hjepa_l2_soca96", overrides=["seed=42", "loader.batch_size=64", "trainer.devices=2", "trainer.precision=16-mixed"])

    run_dir = tmp_path / "ckpts" / "fourroom" / "fourroom_hjepa_l2_soca96_mini_test" / "seed42"
    write_resume_metadata(run_dir, cfg)
    # Rank 0 must fail loud, while DDP worker rank (> 0) proceeds cleanly.
    with pytest.raises(FileExistsError, match="refused to overwrite"):
        validate_run_resume_state(run_dir, cfg, resume_mode="fresh", is_global_zero=True)
    res_worker = validate_run_resume_state(run_dir, cfg, resume_mode="fresh", is_global_zero=False)
    assert res_worker["mode"] == "fresh"










def _make_tiny_pusht_dataset(tmp_path):
    """Create a tiny 2-episode synthetic Push-T trajectory payload + ckpt for probe_deep tests."""
    import numpy as np

    _register_eval_resolver()
    cfg_dir = str((HJEPA_DIR / "config" / "train").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(
            config_name="pusht_hjepa_l2_soca96",
            overrides=["img_size=64", "patch_size=4"],
        )
    wm, _ = create_world_model(cfg)
    wm.eval()
    ckpt_path = tmp_path / "tiny_soca96_object.ckpt"
    torch.save(wm, ckpt_path)

    rng = np.random.default_rng(7)
    episodes = []
    for _ in range(2):
        T = 6
        state = np.zeros((T, 5), dtype=np.float32)
        state[:, 0:2] = rng.uniform(40.0, 470.0, size=(T, 2)).astype(np.float32)
        state[:, 2:4] = rng.uniform(40.0, 470.0, size=(T, 2)).astype(np.float32)
        state[:, 4] = rng.uniform(-3.0, 3.0, size=(T,)).astype(np.float32)
        episodes.append(
            {
                "pixels": torch.randint(0, 255, (T, 64, 64, 3), dtype=torch.uint8),
                "state": torch.from_numpy(state),
            }
        )
    pt_path = tmp_path / "tiny_pusht_val.pt"
    torch.save({"format": "pusht_expert_eval_trajs_v1", "data": episodes}, pt_path)
    return wm, ckpt_path, pt_path


def test_probe_deep_post_projector_pooled_l2_alignment_and_cls_attn(tmp_path):
    """probe_deep must emit pooled-post/L2/aligned features and final-4 [CLS] attention + split recall."""
    import numpy as np
    from scripts import probe_deep

    wm, ckpt_path, pt_path = _make_tiny_pusht_dataset(tmp_path)
    device = torch.device("cpu")

    dataset = probe_deep.load_dataset(pt_path, max_episodes=2, frameskip=1)
    wm.eval()
    captured, meta = probe_deep._capture_features(
        wm,
        dataset,
        env="pusht",
        batch_size=4,
        block_radius=2.0,
        device=device,
    )
    assert meta["projector_found"] is True
    for key in (
        "cls_pre",
        "cls_post",
        "token_mean_all",
        "token_max_all",
        "token_mean_coarse",
        "token_max_coarse",
        "token_mean_fine",
        "token_max_fine",
        "block_coarse_mean",
        "block_coarse_max",
        "block_fine_mean",
        "block_fine_max",
        "l2_embed",
        "l2_pre_proj",
        "token_mean_all_post",
        "token_mean_coarse_post",
        "block_coarse_mean_post",
        "block_fine_mean_post",
        "token_mean_all_post_aligned",
        "token_mean_coarse_post_aligned",
        "block_coarse_mean_post_aligned",
        "block_fine_mean_post_aligned",
        "l2_from_token_mean_all",
        "l2_from_block_coarse_mean",
    ):
        assert key in captured, f"missing feature {key}"
        assert captured[key].shape == (12, 192)
        assert np.isfinite(captured[key]).all()

    projector = probe_deep._find_level1_projector(wm.get_level(1))
    assert projector is not None
    proj_in = torch.from_numpy(captured["token_mean_all"].astype(np.float32))
    with torch.no_grad():
        expected_post = projector(proj_in).numpy()
    assert np.allclose(captured["token_mean_all_post"], expected_post, atol=1e-5)

    cls_pre = captured["cls_pre"].astype(np.float64)
    src = captured["token_mean_all"].astype(np.float64)
    cls_mu, cls_sd = cls_pre.mean(0, keepdims=True), np.maximum(cls_pre.std(0, keepdims=True), 1e-6)
    src_mu, src_sd = src.mean(0, keepdims=True), np.maximum(src.std(0, keepdims=True), 1e-6)
    aligned_pre = (src - src_mu) / src_sd * cls_sd + cls_mu
    with torch.no_grad():
        expected_aligned = projector(torch.from_numpy(aligned_pre.astype(np.float32))).numpy()
    assert np.allclose(captured["token_mean_all_post_aligned"], expected_aligned, atol=1e-5)
    assert not np.allclose(captured["token_mean_all_post_aligned"], captured["token_mean_all_post"])

    l2 = wm.get_level(2)
    with torch.no_grad():
        expected_l2_from_token = probe_deep._l2_encode_tensor(
            l2, torch.from_numpy(captured["token_mean_all_post"])
        ).numpy()
    assert np.allclose(captured["l2_from_token_mean_all"], expected_l2_from_token, atol=1e-5)

    attn = probe_deep._capture_cls_attention(wm, dataset, env="pusht", batch_size=4, device=device, radius=2.0)
    assert attn["layers"] == [8, 9, 10, 11]
    assert attn["num_frames"] == 12
    mf = attn["mean_final4"]
    assert abs(mf["cls_self"] + mf["spatial_total"] - 1.0) < 1e-4
    assert abs((mf["agent"] + mf["block"] - mf["overlap"] + mf["background"]) - mf["spatial_total"]) < 1e-4
    assert abs(mf["coarse"] + mf["fine"] - mf["spatial_total"]) < 1e-4
    assert len(attn["per_layer"]) == 4

    torch.manual_seed(123)
    rng_before = torch.get_rng_state().clone()
    modes_before = [m.training for m in wm.modules()]
    split = probe_deep._capture_split_recall(wm, dataset, env="pusht", batch_size=4, device=device)
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert [m.training for m in wm.modules()] == modes_before
    assert split is not None and split["enabled"] is True
    assert split["tokenizer"]["mode"] == "quadtree_b"
    assert split["eval_mode"]["m_exploit"] == 8 and split["eval_mode"]["m_rand"] == 0
    assert split["train_mode"]["m_exploit"] == 6 and split["train_mode"]["m_rand"] == 2
    for section in (split["eval_mode"], split["train_mode"]["exploit_only_top6"], split["train_mode"]["full_top8"]):
        for key in ("agent_recall_exact", "agent_recall_r1", "block_recall_exact", "block_recall_r1"):
            assert 0.0 <= section[key] <= 1.0

    # End-to-end JSON contract preservation + new fields.
    res = probe_deep.evaluate_deep_checkpoint(
        ckpt_path,
        pt_path,
        env="pusht",
        max_episodes=2,
        batch_size=4,
        frameskip=1,
        alphas=[1.0],
        skip_nonlinear=True,
        block_radius=2.0,
        n_splits=2,
        cls_attn=True,
        device=device,
    )
    for key in (
        "ckpt",
        "h5",
        "env",
        "num_frames",
        "num_episodes",
        "frameskip",
        "max_episodes",
        "config",
        "feature_meta",
        "targets",
        "legacy_probe_r2",
        "deep",
        "nonlinear",
        "cls_attention",
        "split_recall",
    ):
        assert key in res
    assert res["num_frames"] == 12
    assert res["config"]["cls_attn"] is True
    for key in ("cls_pre", "cls_post", "token_mean_all", "block_fine_mean", "l2_embed", "l2_pre_proj",
                "token_mean_all_post", "block_coarse_mean_post", "token_mean_all_post_aligned",
                "l2_from_token_mean_all", "l2_from_block_coarse_mean"):
        assert key in res["deep"], key
    assert res["cls_attention"]["layers"] == [8, 9, 10, 11]
    assert res["split_recall"]["enabled"] is True


def test_probe_deep_uniform64_split_recall_none(tmp_path):
    """Uniform-64 has no gaze/split tokenizer, so split_recall must be null and attention only coarse."""
    from scripts import probe_deep

    _register_eval_resolver()
    cfg_dir = str((HJEPA_DIR / "config" / "train").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name="pusht_hjepa_l2_uniform64", overrides=["img_size=64", "patch_size=4"])
    wm, _ = create_world_model(cfg)
    wm.eval()
    xs = torch.randint(0, 255, (4, 64, 64, 3), dtype=torch.uint8).numpy()
    dataset = {
        "pixels": xs,
        "groups": __import__("numpy").array([0, 0, 1, 1], dtype="int64"),
        "targets": {
            "agent_xy": __import__("numpy").tile(__import__("numpy").array([[256.0, 256.0]], dtype="float32"), (4, 1)),
            "block_xy": __import__("numpy").tile(__import__("numpy").array([[256.0, 256.0]], dtype="float32"), (4, 1)),
        },
    }
    assert probe_deep._capture_split_recall(wm, dataset, env="pusht", batch_size=2, device=torch.device("cpu")) is None
    attn = probe_deep._capture_cls_attention(wm, dataset, env="pusht", batch_size=2, device=torch.device("cpu"), radius=0.25)
    assert attn["layers"] == [8, 9, 10, 11]
    assert attn["mean_final4"]["fine"] == 0.0
    assert abs(attn["mean_final4"]["coarse"] - attn["mean_final4"]["spatial_total"]) < 1e-4


def test_analyze_pusht_failures_eval_subdir_resolve_by_policy_and_cli(tmp_path, monkeypatch):
    """Failure analysis must honor swapped eval dirs via eval_config.yaml policy stems + --eval-subdir CLI."""
    import json
    import yaml
    from scripts import analyze_pusht_failures as apf

    arms = ["pusht_hjepa_l2", "pusht_hjepa_l2_soca96", "pusht_hjepa_l2_uniform64"]
    # 6 synthetic tasks with varying rotation/translation geometry and finite state columns.
    rng = __import__("numpy").random.default_rng(42)
    data = []
    for i in range(6):
        init = __import__("numpy").array(
            [
                rng.uniform(50, 450),
                rng.uniform(50, 450),
                rng.uniform(50, 450),
                rng.uniform(50, 450),
                rng.uniform(-1.5, 1.0),
            ],
            dtype="float32",
        )
        delta = rng.uniform(0.1, 2.5)
        goal = init.copy()
        goal[0:2] = rng.uniform(50, 450, size=2)
        goal[2:4] = init[2:4] + rng.uniform(-40, 40, size=2)
        goal[4] = init[4] + delta
        data.append({"state": torch.from_numpy(__import__("numpy").stack([init, goal], axis=0))})
    eval_pt = tmp_path / "eval.pt"
    torch.save({"data": data, "episodes_idx": list(range(6)), "start_steps": [0] * 6}, eval_pt)

    root = tmp_path / "metrics_root"
    subdir = "eval_l2_pymunk730"
    spec = {
        # directory arm -> (policy checkpoint stem actually evaluated, episode_successes)
        "pusht_hjepa_l2": ("pusht_hjepa_l2_soca96_object", [True, True, True, False, False, False]),
        "pusht_hjepa_l2_soca96": ("pusht_hjepa_l2_object", [True, True, False, False, False, False]),
        "pusht_hjepa_l2_uniform64": ("pusht_hjepa_l2_uniform64_object", [True, False, False, False, False, False]),
    }
    for dir_arm, (policy_stem, successes) in spec.items():
        d = root / dir_arm / "seed42" / subdir
        d.mkdir(parents=True)
        (d / "eval_config.yaml").write_text(
            yaml.safe_dump({"policy": f"/drive/ckpts/{policy_stem}.ckpt"}),
            encoding="utf-8",
        )
        (d / "metrics.yaml").write_text(
            yaml.safe_dump({"episode_successes": successes, "success_rate": 100.0 * sum(successes) / len(successes)}),
            encoding="utf-8",
        )

    res = apf.analyse_pusht_failures(
        eval_pt,
        root,
        arms,
        seed=42,
        num_tasks=6,
        eval_subdir=subdir,
        resolve_by_policy=True,
    )
    assert res["eval_subdir"] == subdir
    assert res["resolve_by_policy"] is True
    # l2 arm must be resolved from the dir named soca96 (and vice versa).
    by_arm = {m: res["models"][m] for m in arms}
    assert by_arm["pusht_hjepa_l2"]["success_rate"] == 33.33
    assert by_arm["pusht_hjepa_l2"]["policy_stem"] == "pusht_hjepa_l2_object"
    assert by_arm["pusht_hjepa_l2"]["resolved_by_policy"] is True
    assert "pusht_hjepa_l2_soca96/seed42/eval_l2_pymunk730" in by_arm["pusht_hjepa_l2"]["metrics_path"]
    assert by_arm["pusht_hjepa_l2_soca96"]["success_rate"] == 50.0
    assert by_arm["pusht_hjepa_l2_soca96"]["policy_stem"] == "pusht_hjepa_l2_soca96_object"
    assert "pusht_hjepa_l2/seed42/eval_l2_pymunk730" in by_arm["pusht_hjepa_l2_soca96"]["metrics_path"]
    assert by_arm["pusht_hjepa_l2_uniform64"]["success_rate"] == 16.67
    assert res["missing_models"] == []

    # Default eval_l2 subdir should not see pinned eval_l2_pymunk730 artifacts.
    with pytest.raises(FileNotFoundError):
        apf.analyse_pusht_failures(eval_pt, root, arms, seed=42, num_tasks=6)

    # Requesting an extra arm while policy resolution succeeds must not silently fall back to a swapped dir.
    extra = "pusht_hjepa_l2_extra"
    d_extra = root / extra / "seed42" / subdir
    d_extra.mkdir(parents=True)
    (d_extra / "eval_config.yaml").write_text(yaml.safe_dump({"policy": "/x/pusht_hjepa_l2_object.ckpt"}))
    (d_extra / "metrics.yaml").write_text(yaml.safe_dump({"episode_successes": [True] * 6}))
    res2 = apf.analyse_pusht_failures(
        eval_pt, root, arms + [extra], seed=42, num_tasks=6, eval_subdir=subdir, resolve_by_policy=True
    )
    assert extra in res2["missing_models"]
    assert extra not in res2["models_loaded"]

    # CLI flags must be accepted and written into the JSON output.
    out_json = tmp_path / "failures.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "analyze_pusht_failures.py",
            "--eval-trajs", str(eval_pt),
            "--metrics-root", str(root),
            "--models", *arms,
            "--seed", "42",
            "--num-tasks", "6",
            "--eval-subdir", subdir,
            "--resolve-by-policy",
            "--out", str(out_json),
        ],
    )
    apf.main()
    cli = json.loads(out_json.read_text())
    assert cli["eval_subdir"] == subdir and cli["resolve_by_policy"] is True
    assert cli["models"]["pusht_hjepa_l2"]["policy_stem"] == "pusht_hjepa_l2_object"
    assert cli["models"]["pusht_hjepa_l2_soca96"]["success_rate"] == 50.0


def test_pos_mode_sr_rope_bit_for_bit_and_legacy_compat():
    """Default SocaViT and explicit pos_mode='sr_rope' must match bit-for-bit, including legacy ckpts."""
    torch.manual_seed(123)
    m_default = SocaViT(size="tiny", image_size=64, patch_size=4, mode="quadtree_b", num_rand_splits=0)
    torch.manual_seed(123)
    m_explicit = SocaViT(
        size="tiny", image_size=64, patch_size=4, mode="quadtree_b", num_rand_splits=0, pos_mode="sr_rope"
    )

    sd_def = m_default.state_dict()
    sd_exp = m_explicit.state_dict()
    assert list(sd_def.keys()) == list(sd_exp.keys())
    for k in sd_def:
        assert torch.equal(sd_def[k], sd_exp[k]), k
    for forbidden in ("cls_pos", "coarse_pos", "quadrant_pos", "scale_embed"):
        assert forbidden not in sd_def
        assert getattr(m_default, forbidden) is None

    x = torch.randn(2, 3, 64, 64)
    m_default.eval()
    m_explicit.eval()
    assert torch.equal(m_default(x).last_hidden_state, m_explicit(x).last_hidden_state)

    m_default.train()
    m_explicit.train()
    m_default(x).last_hidden_state.pow(2).mean().backward()
    m_explicit(x).last_hidden_state.pow(2).mean().backward()
    for (n1, p1), (n2, p2) in zip(m_default.named_parameters(), m_explicit.named_parameters()):
        assert n1 == n2
        if p1.grad is not None or p2.grad is not None:
            assert p1.grad is not None and p2.grad is not None
            assert torch.equal(p1.grad, p2.grad), n1

    # Simulate unpickling a saved checkpoint from before pos_mode existed.
    delattr(m_explicit, "pos_mode")
    m_default.eval()
    m_explicit.eval()
    assert torch.equal(m_default(x).last_hidden_state, m_explicit(x).last_hidden_state)


@pytest.mark.parametrize(
    "mode,expected_tokens",
    [
        ("quadtree_b", 97),
        ("quadtree_a", 89),
        ("random_split", 97),
        ("uniform_64", 65),
    ],
)
def test_learned_quadtree_modes_shapes_grad_flow_and_ddp_safety(mode, expected_tokens):
    """pos_mode='learned_quadtree' must work across all modes with zero unused params and full grad flow."""
    for img_size, patch_size in [(224, 14), (64, 4)]:
        m = SocaViT(size="tiny", image_size=img_size, patch_size=patch_size, mode=mode, pos_mode="learned_quadtree")
        assert m.pos_mode == "learned_quadtree"
        assert m.geom_pos_mlp is None and m.rope_periods is None
        assert m.cls_pos.shape == (1, 1, 192)
        assert m.coarse_pos.shape == (1, 64, 192)
        if mode == "uniform_64":
            assert m.quadrant_pos is None
            assert m.scale_embed.shape == (1, 192)
        else:
            assert m.quadrant_pos.shape == (1, 1, 4, 192)
            assert m.scale_embed.shape == (2, 192)
        out_s = m(torch.randn(2, 3, img_size, img_size))
        assert out_s.last_hidden_state.shape == (2, expected_tokens, 192)

    torch.manual_seed(7)
    m_tr = SocaViT(
        size="tiny",
        image_size=64,
        patch_size=4,
        mode=mode,
        num_splits=8,
        num_rand_splits=2 if mode != "uniform_64" else 0,
        ste_enabled=True,
        pos_mode="learned_quadtree",
    )
    m_tr.train()
    x = torch.randn(2, 3, 64, 64)
    out = m_tr(x)
    out.last_hidden_state[:, 0].pow(2).mean().backward()

    # DDP safety: every trainable parameter must receive a finite gradient.
    for name, p in m_tr.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Unused parameter in DDP under mode={mode}: {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"

    assert m_tr.cls_pos.grad.norm().item() > 0.0
    assert m_tr.coarse_pos.grad.norm().item() > 0.0
    assert m_tr.scale_embed.grad[0].norm().item() > 0.0
    if mode != "uniform_64":
        assert m_tr.scale_embed.grad[1].norm().item() > 0.0
        for q in range(4):
            assert m_tr.quadrant_pos.grad[0, 0, q].norm().item() > 0.0, f"Missing grad for quadrant {q}"


def test_learned_quadtree_quadrant_child_corner_alignment():
    """quadrant_pos offsets (0..3) must match QuadTreeTokenizer's TL, TR, BL, BR child order."""
    # 1. Cross-check tokenizer fine patch corner order against pixel impulses for all 4 children.
    cell_r, cell_c = 3, 5
    cell_id = cell_r * 8 + cell_c
    m_qtb = SocaViT(
        size="tiny",
        image_size=64,
        patch_size=4,
        mode="quadtree_b",
        num_splits=64,
        num_rand_splits=0,
        pos_mode="learned_quadtree",
    )
    m_qtb.eval()
    with torch.no_grad():
        m_qtb.tokenizer.patch_proj.weight.fill_(1.0)
        m_qtb.tokenizer.patch_proj.bias.zero_()
    for dr in range(2):
        for dc in range(2):
            q_expected = 2 * dr + dc
            fy, fx = 2 * cell_r + dr, 2 * cell_c + dc
            img = torch.zeros(1, 3, 64, 64)
            img[:, :, fy * 4 : (fy + 1) * 4, fx * 4 : (fx + 1) * 4] = 1.0
            tok = m_qtb.tokenizer(img)
            active = tok.tokens[0, 64:].abs().sum(dim=-1) > 0
            assert active.sum().item() == 1
            k = int(torch.nonzero(active, as_tuple=False).item())
            split_slot, q_tok = k // 4, k % 4
            assert q_tok == q_expected
            assert int(tok.split_indices[0, split_slot].item()) == cell_id
            exp_cx = (2.0 * fx + 1.0) / 16.0 - 1.0
            exp_cy = (2.0 * fy + 1.0) / 16.0 - 1.0
            assert torch.allclose(tok.geom[0, 64 + k, :2], torch.tensor([exp_cx, exp_cy]), atol=1e-6)

    # 2. Verify exact additive positional vectors entering block 0 for quadtree_b and quadtree_a.
    for mode, n_splits in [("quadtree_b", 64), ("quadtree_a", 8)]:
        m = SocaViT(
            size="tiny",
            image_size=64,
            patch_size=4,
            mode=mode,
            num_splits=n_splits,
            num_rand_splits=0,
            pos_mode="learned_quadtree",
        )
        m.eval()
        with torch.no_grad():
            m.tokenizer.patch_proj.weight.zero_()
            m.tokenizer.patch_proj.bias.zero_()
            m.cls_token.fill_(1.0)
            m.cls_pos.fill_(10.0)
            for cid in range(64):
                m.coarse_pos[0, cid].fill_(100.0 + cid)
            for q in range(4):
                m.quadrant_pos[0, 0, q].fill_(1000.0 * (q + 1))
            m.scale_embed[0].fill_(10000.0)
            m.scale_embed[1].fill_(20000.0)

        captured = {}
        handle = m.blocks[0].register_forward_pre_hook(lambda _mod, args: captured.setdefault("x", args[0].detach()))
        try:
            x = torch.randn(2, 3, 64, 64)
            tok = m.tokenizer(x)
            m(x)
        finally:
            handle.remove()

        blk_in = captured["x"]
        assert torch.allclose(blk_in[:, 0], m.cls_token.expand(2, -1, -1).squeeze(1) + m.cls_pos[0, 0])

        split_idx = tok.split_indices
        if mode == "quadtree_a":
            n_kept = 64 - n_splits
            for b in range(2):
                split_set = set(split_idx[b].tolist())
                kept_cids = [c for c in range(64) if c not in split_set]
                for i, cid in enumerate(kept_cids):
                    exp = m.coarse_pos[0, cid] + m.scale_embed[0]
                    assert torch.allclose(blk_in[b, 1 + i], exp, atol=1e-5)
                    r, c = cid // 8, cid % 8
                    exp_geom = torch.tensor([(2.0 * c + 1.0) / 8.0 - 1.0, (2.0 * r + 1.0) / 8.0 - 1.0])
                    assert torch.allclose(tok.geom[b, i, :2], exp_geom, atol=1e-6)
        else:
            n_kept = 64
            for b in range(2):
                for cid in range(64):
                    assert torch.allclose(blk_in[b, 1 + cid], m.coarse_pos[0, cid] + m.scale_embed[0], atol=1e-5)

        for b in range(2):
            for s in range(n_splits):
                cid = int(split_idx[b, s].item())
                cr, cc = cid // 8, cid % 8
                for q in range(4):
                    tok_pos = 1 + n_kept + 4 * s + q
                    exp = m.coarse_pos[0, cid] + m.quadrant_pos[0, 0, q] + m.scale_embed[1]
                    assert torch.allclose(blk_in[b, tok_pos], exp, atol=1e-5)
                    dr, dc = q // 2, q % 2
                    fy, fx = 2 * cr + dr, 2 * cc + dc
                    exp_geom = torch.tensor([(2.0 * fx + 1.0) / 16.0 - 1.0, (2.0 * fy + 1.0) / 16.0 - 1.0])
                    assert torch.allclose(tok.geom[b, tok_pos - 1, :2], exp_geom, atol=1e-6)


def test_learned_quadtree_grad_ckpt_hjepa_e2e_and_cls_attn():
    """Verify gradient checkpointing, Hydra composition, H-JEPA E2E backward, and probe_deep --cls-attn."""
    from scripts import probe_deep

    torch.manual_seed(0)
    x = torch.randn(2, 3, 64, 64)
    m1 = SocaViT(
        size="tiny",
        image_size=64,
        patch_size=4,
        mode="quadtree_b",
        num_rand_splits=0,
        gradient_checkpointing=False,
        pos_mode="learned_quadtree",
    )
    m2 = SocaViT(
        size="tiny",
        image_size=64,
        patch_size=4,
        mode="quadtree_b",
        num_rand_splits=0,
        gradient_checkpointing=True,
        pos_mode="learned_quadtree",
    )
    m2.load_state_dict(m1.state_dict())
    o1, o2 = m1(x), m2(x)
    assert torch.allclose(o1.last_hidden_state, o2.last_hidden_state, atol=1e-5)
    o1.last_hidden_state[:, 0].pow(2).mean().backward()
    o2.last_hidden_state[:, 0].pow(2).mean().backward()
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        if p1.grad is not None:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5)

    # Hydra composition + param-group routing + E2E forward/backward.
    _register_eval_resolver()
    cfg_dir = str((HJEPA_DIR / "config" / "train").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(
            config_name="pusht_hjepa_l2_soca96",
            overrides=["level1.encoder.pos_mode=learned_quadtree", "img_size=64", "patch_size=4"],
        )
    wm, losses = create_world_model(cfg)
    soca = wm.get_level(1).encoder.encoder
    assert soca.pos_mode == "learned_quadtree"

    wm_params, soca_gaze_params = split_level1_soca_gaze_params(wm.get_level(1))
    wm_ids = {id(p) for p in wm_params}
    gaze_ids = {id(p) for p in soca_gaze_params}
    for p in (soca.cls_pos, soca.coarse_pos, soca.quadrant_pos, soca.scale_embed):
        assert id(p) in wm_ids and id(p) not in gaze_ids

    logged = {}
    mod = SimpleNamespace(model=wm, global_step=0, log_dict=lambda d, **kw: logged.update(d), **losses)
    batch = {
        "pixels_level1": torch.randn(2, 7, 3, 64, 64),
        "action_level1": torch.randn(2, 7, 10),
    }
    out = hjepa_forward(mod, batch, "train", cfg, normalize_batch=lambda b: None)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    for name, p in soca.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
    for name, p in wm.get_level(1).coarse_idm.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name

    # probe_deep --cls-attn hook must run cleanly with rope=None.
    wm.eval()
    xs = torch.randint(0, 255, (4, 64, 64, 3), dtype=torch.uint8).numpy()
    dataset = {
        "pixels": xs,
        "groups": __import__("numpy").array([0, 0, 1, 1], dtype="int64"),
        "targets": {
            "agent_xy": __import__("numpy").tile(__import__("numpy").array([[256.0, 256.0]], dtype="float32"), (4, 1)),
            "block_xy": __import__("numpy").tile(__import__("numpy").array([[256.0, 256.0]], dtype="float32"), (4, 1)),
        },
    }
    attn = probe_deep._capture_cls_attention(wm, dataset, env="pusht", batch_size=2, device=torch.device("cpu"), radius=0.25)
    assert attn["layers"] == [8, 9, 10, 11]
    assert abs(attn["mean_final4"]["coarse"] + attn["mean_final4"]["fine"] - attn["mean_final4"]["spatial_total"]) < 1e-4


def test_readout_mode_cls_bit_for_bit_and_legacy_compat():
    """Default SocaViT and explicit readout_mode='cls' must match bit-for-bit, including legacy ckpts."""
    torch.manual_seed(321)
    m_default = SocaViT(size="tiny", image_size=64, patch_size=4, mode="quadtree_b", num_rand_splits=0)
    torch.manual_seed(321)
    m_explicit = SocaViT(
        size="tiny",
        image_size=64,
        patch_size=4,
        mode="quadtree_b",
        num_rand_splits=0,
        readout_mode="cls",
    )

    sd_def = m_default.state_dict()
    sd_exp = m_explicit.state_dict()
    assert list(sd_def.keys()) == list(sd_exp.keys())
    for k in sd_def:
        assert torch.equal(sd_def[k], sd_exp[k]), k
    assert m_default.attn_pool is None and m_explicit.attn_pool is None

    x = torch.randn(2, 3, 64, 64)
    m_default.eval()
    m_explicit.eval()
    assert torch.equal(m_default(x).last_hidden_state, m_explicit(x).last_hidden_state)

    m_default.train()
    m_explicit.train()
    m_default(x).last_hidden_state.pow(2).mean().backward()
    m_explicit(x).last_hidden_state.pow(2).mean().backward()
    for (n1, p1), (n2, p2) in zip(m_default.named_parameters(), m_explicit.named_parameters()):
        assert n1 == n2
        if p1.grad is not None or p2.grad is not None:
            assert p1.grad is not None and p2.grad is not None
            assert torch.equal(p1.grad, p2.grad), n1

    delattr(m_explicit, "readout_mode")
    m_default.eval()
    m_explicit.eval()
    assert torch.equal(m_default(x).last_hidden_state, m_explicit(x).last_hidden_state)


@pytest.mark.parametrize(
    "mode,expected_tokens",
    [
        ("quadtree_b", 97),
        ("quadtree_a", 89),
        ("random_split", 97),
        ("uniform_64", 65),
    ],
)
def test_attn_pool_step0_meanpool_modes_and_ddp_safety(mode, expected_tokens):
    """attn_pool starts as exact MeanPool, strips [CLS] from blocks, and is DDP-safe across modes."""
    torch.manual_seed(11)
    pool = SocaAttnPoolReadout(embed_dim=192, heads=6)
    spatial_sample = torch.randn(2, expected_tokens - 1, 192)
    w = pool.compute_attn_weights(spatial_sample)
    expected_w = torch.full_like(w, 1.0 / (expected_tokens - 1))
    assert torch.allclose(w, expected_w, atol=1e-6)

    # Confirm SDPA output before proj equals exact mean(V) at step 0.
    captured_proj_in = {}
    hook = pool.proj.register_forward_pre_hook(lambda _mod, args: captured_proj_in.setdefault("x", args[0].detach()))
    try:
        pool(spatial_sample)
    finally:
        hook.remove()
    v_all = pool.kv(spatial_sample)[:, :, 192:]
    assert torch.allclose(captured_proj_in["x"].squeeze(1), v_all.mean(dim=1), atol=1e-5)

    # Shapes & pure-spatial block input at both resolutions.
    for img_size, patch_size in [(224, 14), (64, 4)]:
        m = SocaViT(size="tiny", image_size=img_size, patch_size=patch_size, mode=mode, readout_mode="attn_pool")
        assert m.cls_token is None and m.attn_pool is not None
        assert m.attn_pool.heads == 6
        seen_len = {}

        def _capture_len(_mod, args):
            seen_len["n"] = args[0].size(1)

        h_blk = m.blocks[0].register_forward_pre_hook(_capture_len)
        try:
            out_s = m(torch.randn(2, 3, img_size, img_size))
        finally:
            h_blk.remove()
        assert seen_len["n"] == expected_tokens - 1
        assert out_s.last_hidden_state.shape == (2, expected_tokens, 192)

    # Step-0 backward pass: zero unused params + query grad > 0 + H3 STE grads.
    torch.manual_seed(7)
    m_tr = SocaViT(
        size="tiny",
        image_size=64,
        patch_size=4,
        mode=mode,
        num_splits=8,
        num_rand_splits=2 if mode != "uniform_64" else 0,
        ste_enabled=True,
        readout_mode="attn_pool",
    )
    m_tr.train()
    x = torch.randn(2, 3, 64, 64)
    out = m_tr(x)
    out.last_hidden_state[:, 0].pow(2).mean().backward()
    for name, p in m_tr.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Unused parameter in DDP under attn_pool mode={mode}: {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"
    assert m_tr.attn_pool.query.grad.norm().item() > 0.0
    if mode in ("quadtree_b", "quadtree_a"):
        gaze_g = sum(p.grad.pow(2).sum() for p in m_tr.tokenizer.gaze_head.parameters() if p.grad is not None).sqrt()
        scout_g = sum(p.grad.pow(2).sum() for p in m_tr.tokenizer.scout.parameters() if p.grad is not None).sqrt()
        assert gaze_g.item() > 0.0 and scout_g.item() > 0.0

    # Step 1: once query becomes non-zero, BOTH K and V halves of kv.weight receive non-zero grads.
    with torch.no_grad():
        m_tr.attn_pool.query.data -= 0.05 * m_tr.attn_pool.query.grad
    m_tr.zero_grad(set_to_none=True)
    m_tr(x).last_hidden_state[:, 0].pow(2).mean().backward()
    assert m_tr.attn_pool.kv.weight.grad[:192].norm().item() > 0.0
    assert m_tr.attn_pool.kv.weight.grad[192:].norm().item() > 0.0

    # Orthogonality: learned_quadtree + attn_pool has no cls_token / cls_pos and zero unused params.
    if mode == "quadtree_b":
        m_ortho = SocaViT(
            size="tiny",
            image_size=64,
            patch_size=4,
            mode=mode,
            pos_mode="learned_quadtree",
            readout_mode="attn_pool",
        )
        assert m_ortho.cls_token is None and m_ortho.cls_pos is None and m_ortho.attn_pool is not None
        m_ortho.train()
        m_ortho(x).last_hidden_state[:, 0].pow(2).mean().backward()
        for name, p in m_ortho.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_attn_pool_grad_ckpt_hjepa_e2e_and_probe_deep():
    """Verify grad checkpointing, H-JEPA E2E backward, H3 STE check, and probe_deep hooks for attn_pool."""
    from scripts import probe_deep, probe_latents

    torch.manual_seed(0)
    x = torch.randn(2, 3, 64, 64)
    m1 = SocaViT(
        size="tiny",
        image_size=64,
        patch_size=4,
        mode="quadtree_b",
        num_rand_splits=0,
        gradient_checkpointing=False,
        readout_mode="attn_pool",
    )
    m2 = SocaViT(
        size="tiny",
        image_size=64,
        patch_size=4,
        mode="quadtree_b",
        num_rand_splits=0,
        gradient_checkpointing=True,
        readout_mode="attn_pool",
    )
    m2.load_state_dict(m1.state_dict())
    o1, o2 = m1(x), m2(x)
    assert torch.allclose(o1.last_hidden_state, o2.last_hidden_state, atol=1e-5)
    o1.last_hidden_state[:, 0].pow(2).mean().backward()
    o2.last_hidden_state[:, 0].pow(2).mean().backward()
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        if p1.grad is not None:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5)

    _register_eval_resolver()
    cfg_dir = str((HJEPA_DIR / "config" / "train").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(
            config_name="pusht_hjepa_l2_soca96",
            overrides=["level1.encoder.readout_mode=attn_pool", "img_size=64", "patch_size=4"],
        )
    wm, losses = create_world_model(cfg)
    soca = wm.get_level(1).encoder.encoder
    assert soca.readout_mode == "attn_pool" and soca.pos_mode == "sr_rope"

    wm_params, soca_gaze_params = split_level1_soca_gaze_params(wm.get_level(1))
    wm_ids = {id(p) for p in wm_params}
    gaze_ids = {id(p) for p in soca_gaze_params}
    for p in soca.attn_pool.parameters():
        assert id(p) in wm_ids and id(p) not in gaze_ids

    logged = {}
    mod = SimpleNamespace(model=wm, global_step=0, log_dict=lambda d, **kw: logged.update(d), **losses)
    batch = {
        "pixels_level1": torch.randn(2, 7, 3, 64, 64),
        "action_level1": torch.randn(2, 7, 10),
    }
    out = hjepa_forward(mod, batch, "train", cfg, normalize_batch=lambda b: None)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    for name, p in soca.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
    for name, p in wm.get_level(1).coarse_idm.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name

    h3_norm = probe_latents.check_h3_ste_grad(wm, 64, torch.device("cpu"))
    assert h3_norm is not None and h3_norm > 0.0

    # probe_deep feature capture + --cls-attn hook must run cleanly with attn_pool.
    wm.eval()
    xs = torch.randint(0, 255, (4, 64, 64, 3), dtype=torch.uint8).numpy()
    dataset = {
        "pixels": xs,
        "groups": __import__("numpy").array([0, 0, 1, 1], dtype="int64"),
        "targets": {
            "agent_xy": __import__("numpy").tile(__import__("numpy").array([[256.0, 256.0]], dtype="float32"), (4, 1)),
            "block_xy": __import__("numpy").tile(__import__("numpy").array([[256.0, 256.0]], dtype="float32"), (4, 1)),
        },
    }
    feats, meta = probe_deep._capture_features(
        wm, dataset, env="pusht", batch_size=2, block_radius=0.25, device=torch.device("cpu")
    )
    assert meta["num_spatial_tokens"] == 96
    for key in ("cls_pre", "cls_post", "token_mean_all", "block_coarse_mean", "l2_embed"):
        assert key in feats and feats[key].shape == (4, 192)

    attn = probe_deep._capture_cls_attention(
        wm, dataset, env="pusht", batch_size=2, device=torch.device("cpu"), radius=0.25
    )
    assert attn["layers"] == [12]
    assert attn["mean_final4"]["cls_self"] == 0.0
    assert abs(attn["mean_final4"]["spatial_total"] - 1.0) < 1e-4
    assert abs(attn["mean_final4"]["coarse"] + attn["mean_final4"]["fine"] - 1.0) < 1e-4
