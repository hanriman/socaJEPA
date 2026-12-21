"""Core training tests: H1/H2/H3 gradients, sparse alignment, DDP safety, AMP clipping, and DataLoader."""

from __future__ import annotations

import os
import pickle
from types import SimpleNamespace

import lightning as pl
import pytest
import torch
from hydra import compose, initialize_config_dir
from lightning.pytorch.core.optimizer import LightningOptimizer
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from conftest import HJEPA_DIR, compose_eval_cfg, compose_train_cfg
from data import Compose, get_column_normalizer, get_column_normalizer_from_artifact
from hjepa_utils import (
    GradClipMixin,
    clip_and_unscale_optimizer_gradients,
    create_world_model,
    hjepa_forward,
    split_level1_soca_gaze_params,
)
from models.socajepa import CoarseAttentionIDM, SocaViT
from scripts.bench_vram_speed import _make_synthetic_batch
from utils import _revert_sync_batchnorm


class _TinyTransformedDataset(torch.utils.data.Dataset):
    """Module-top-level dataset so multiprocessing_context='spawn' can pickle it."""

    def __init__(self, transform):
        self.transform = transform

    def __len__(self):
        return 8

    def __getitem__(self, idx):
        return self.transform({"action": torch.tensor([float(idx), float(idx) * 2.0])})


def test_dual_gradient_flow_and_lambda_idm_guard():
    """Verify H3 STE, IDM-Only isolation, H1/H2 stop-grad into score_mlp, and lambda_idm=0 guard."""
    torch.manual_seed(42)
    x = torch.randn(2, 3, 64, 64)

    # 1. H3 STE alone delivers non-zero grads to gaze_head and scout.
    m_ste = SocaViT(size="tiny", image_size=64, patch_size=4, mode="quadtree_b", ste_enabled=True)
    m_ste(x).last_hidden_state[:, 0].pow(2).mean().backward()
    gaze_g = sum(p.grad.pow(2).sum() for p in m_ste.tokenizer.gaze_head.parameters() if p.grad is not None).sqrt()
    scout_g = sum(p.grad.pow(2).sum() for p in m_ste.tokenizer.scout.parameters() if p.grad is not None).sqrt()
    assert torch.isfinite(gaze_g) and gaze_g.item() > 0.0
    assert torch.isfinite(scout_g) and scout_g.item() > 0.0

    # 2. IDM-Only (ste_enabled=False): WM loss sends ZERO grad to gaze_head & scout.
    m_idm = SocaViT(size="tiny", image_size=64, patch_size=4, mode="quadtree_b", ste_enabled=False)
    m_idm(x).last_hidden_state[:, 0].pow(2).mean().backward()
    assert all(p.grad is None for p in m_idm.tokenizer.gaze_head.parameters())
    assert all(p.grad is None for p in m_idm.tokenizer.scout.parameters())

    # 3. H2 KL updates gaze_head while blocking grads into score_mlp; H1 IDM updates score_mlp.
    m_idm.zero_grad()
    cidm = CoarseAttentionIDM(scout_dim=96, action_dim=10)
    out_seq = m_idm(torch.randn(8, 3, 64, 64))
    res = cidm(out_seq.scout_feats.reshape(2, 4, 64, 96), out_seq.gaze_logits.reshape(2, 4, 64), torch.randn(2, 4, 10))
    res["gaze_kl_loss"].backward(retain_graph=True)
    h2_g = sum(p.grad.pow(2).sum() for p in m_idm.tokenizer.gaze_head.parameters() if p.grad is not None).sqrt()
    assert torch.isfinite(h2_g) and h2_g.item() > 0.0
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in cidm.score_mlp.parameters())
    res["idm_loss"].backward()
    h1_g = sum(p.grad.pow(2).sum() for p in cidm.score_mlp.parameters() if p.grad is not None).sqrt()
    assert torch.isfinite(h1_g) and h1_g.item() > 0.0

    # 4. Guard against lambda_idm=0 with lambda_gaze>0.
    bad_cfg = compose_train_cfg("ant_hjepa_l2_soca96")
    bad_cfg.level1.coarse_idm.lambda_idm = 0.0
    bad_cfg.level1.coarse_idm.lambda_gaze = 0.02
    with pytest.raises(ValueError, match="lambda_idm"):
        create_world_model(bad_cfg)


def test_h3_ste_shift_invariant_and_fp32_safe():
    """H3 STE stays shift-invariant under +-50 logit bias offsets and finite under bfloat16 autocast."""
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

    out_b, out_p, out_n = m_base(x), m_pos(x), m_neg(x)
    assert torch.equal(out_b.split_indices, out_p.split_indices)
    assert torch.allclose(out_b.last_hidden_state, out_p.last_hidden_state, atol=1e-6)
    assert torch.allclose(out_b.last_hidden_state, out_n.last_hidden_state, atol=1e-6)

    out_b.last_hidden_state[:, 0].pow(2).mean().backward()
    out_p.last_hidden_state[:, 0].pow(2).mean().backward()
    out_n.last_hidden_state[:, 0].pow(2).mean().backward()
    g_b = m_base.tokenizer.gaze_head.net[-1].weight.grad
    assert g_b is not None and torch.isfinite(g_b).all() and float(g_b.abs().sum()) > 0.0
    assert torch.allclose(g_b, m_pos.tokenizer.gaze_head.net[-1].weight.grad, rtol=1e-4, atol=1e-6)
    assert torch.allclose(g_b, m_neg.tokenizer.gaze_head.net[-1].weight.grad, rtol=1e-4, atol=1e-6)

    m_base.zero_grad()
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss_amp = m_base(x).last_hidden_state[:, 0].pow(2).mean()
    loss_amp.backward()
    g_amp = m_base.tokenizer.gaze_head.net[-1].weight.grad
    assert g_amp is not None and torch.isfinite(g_amp).all() and float(g_amp.abs().sum()) > 0.0


def test_coarse_idm_motion_prior_and_confidence_weighting():
    """H1 prefers moving cells over static walls at step 0, AntMaze starts at 0.0, and H2 downweights high-MSE."""
    torch.manual_seed(0)
    idm = CoarseAttentionIDM(scout_dim=32, action_dim=4, score_hidden_dim=64, act_hidden_dim=64)
    f = torch.zeros(4, 3, 64, 32)
    wall_cells = [3, 11, 19, 27, 35, 43, 51, 59]
    f[:, :, wall_cells, :] = 10.0
    agent_cell = 10
    f[:, 1, agent_cell, :] = 2.0
    f[:, 2, agent_cell, :] = -2.0
    gaze_logits = torch.zeros(4, 3, 64, requires_grad=True)
    out = idm(f, gaze_logits, torch.randn(4, 3, 4))
    w_mean = out["w_idm"].mean(dim=(0, 1))
    assert float(w_mean[agent_cell]) > float(w_mean[wall_cells].max()) * 10.0
    assert float(out["idm_max_weight"]) > 0.30 and float(out["idm_entropy"]) < 2.5
    (out["idm_loss"] + 0.2 * out["gaze_kl_loss"]).backward()
    assert idm.motion_scale.grad is not None and torch.isfinite(idm.motion_scale.grad)
    assert gaze_logits.grad is not None and float(gaze_logits.grad.abs().max()) > 0.0

    # Moving-camera AntMaze must initialize motion_scale=0.0.
    wm_ant, _ = create_world_model(compose_train_cfg("ant_hjepa_l2_soca96"))
    assert float(wm_ant.get_level(1).coarse_idm.motion_scale.item()) == 0.0

    # Boltzmann confidence weighting downweights high-MSE transitions in H2 KL without altering H1 IDM loss.
    torch.manual_seed(7)
    cidm_w = CoarseAttentionIDM(scout_dim=16, action_dim=4, score_hidden_dim=16, act_hidden_dim=16, confidence_beta=1.0)
    cidm_u = CoarseAttentionIDM(scout_dim=16, action_dim=4, score_hidden_dim=16, act_hidden_dim=16, confidence_beta=0.0)
    cidm_u.load_state_dict(cidm_w.state_dict())
    scout = torch.randn(2, 2, 64, 16)
    gl = torch.zeros(2, 2, 64)
    gl[0, 0, 5] = 4.0
    with torch.no_grad():
        base_out = cidm_w(scout, gl, torch.zeros(2, 2, 4))
        f_t = scout[:, :-1].float()
        delta = scout[:, 1:].float() - f_t
        pooled = (base_out["w_idm"].unsqueeze(-1) * torch.cat([f_t, delta], dim=-1)).sum(dim=-2)
        target_act = cidm_w.act_mlp(pooled).clone()
    target_act[1] = target_act[1] + 20.0
    gl[1, 0, 0] = -4.0
    out_w, out_u = cidm_w(scout, gl, target_act), cidm_u(scout, gl, target_act)
    assert torch.allclose(out_w["idm_loss"], out_u["idm_loss"], atol=1e-6)
    assert 0.0 < float(out_w["gaze_conf_eff_frac"].item()) < 0.99
    assert float(out_u["gaze_conf_eff_frac"].item()) == pytest.approx(1.0, abs=1e-5)
    assert not torch.allclose(out_w["gaze_kl_loss"], out_u["gaze_kl_loss"], atol=1e-4)


def test_sparse_level1_encode_temporal_alignment():
    """H1/H2 scout maps and gaze logits stay aligned to strictly consecutive Level-1 cropped frames."""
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


def test_all_hydra_configs_compose_without_hjepa_home():
    """Every train/eval/probing YAML resolves without HJEPA_HOME and fourroom_l2 accepts distractor_colors."""
    old = os.environ.pop("HJEPA_HOME", None)
    try:
        root = HJEPA_DIR / "config"
        for sub in ("train", "eval", "probing"):
            cfg_dir = str((root / sub).resolve())
            names = sorted(p.stem for p in (root / sub).glob("*.yaml"))
            assert names
            with initialize_config_dir(version_base=None, config_dir=cfg_dir):
                for name in names:
                    OmegaConf.to_container(compose(config_name=name), resolve=True)
        ood_cfg = compose_eval_cfg("fourroom_l2", overrides=["world.distractor_colors=[[0,114,178]]"])
        assert OmegaConf.to_container(ood_cfg.world.distractor_colors) == [[0, 114, 178]]
    finally:
        if old is not None:
            os.environ["HJEPA_HOME"] = old


@pytest.mark.parametrize(
    "config_name,overrides",
    [
        ("fourroom_hjepa_l2_soca96", ["img_size=64", "patch_size=4"]),
        ("fourroom_hjepa_l2_uniform64", ["img_size=64", "patch_size=4"]),
        ("fourroom_hjepa_l2_rand96", ["img_size=64", "patch_size=4"]),
        ("fourroom_hjepa_l2_qta88", ["img_size=64", "patch_size=4"]),
        ("fourroom_hjepa_l2_ste_only", ["img_size=64", "patch_size=4"]),
        ("pusht_hjepa_l2_soca96", ["img_size=64", "patch_size=4", "level1.encoder.pos_mode=learned_quadtree"]),
        ("pusht_hjepa_l2_uniform64", ["img_size=64", "patch_size=4", "level1.encoder.pos_mode=learned_quadtree"]),
        ("pusht_hjepa_l2_rand96", ["img_size=64", "patch_size=4", "level1.encoder.pos_mode=learned_quadtree"]),
        ("pusht_hjepa_l2_idm_only", ["img_size=64", "patch_size=4"]),
        ("cube_hjepa_l2_soca96", ["img_size=64", "patch_size=4"]),
        ("ant_hjepa_l2_soca96", ["level1.encoder.pixel_encoder.encoder.pos_mode=learned_quadtree"]),
    ],
)
def test_all_soca_configs_ddp_zero_unused_params_and_drops_pixels(config_name, overrides):
    """Every socaJEPA config drops raw pixels after encoding and gives every trainable param a finite grad."""
    cfg = compose_train_cfg(config_name, overrides=overrides)
    wm, losses = create_world_model(cfg)
    wm.train()
    logged = {}
    mod = SimpleNamespace(model=wm, global_step=0, log_dict=lambda d, **kw: logged.update(d), **losses)
    batch = _make_synthetic_batch(cfg, batch_size=2, device=torch.device("cpu"))
    out = hjepa_forward(mod, batch, "train", cfg, normalize_batch=lambda b: None)
    assert "pixels_level1" not in batch and "pixels_level1" not in out
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    unused = [name for name, p in wm.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused, f"{config_name} unused params: {unused[:10]}"
    non_finite = [name for name, p in wm.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not non_finite, f"{config_name} non-finite grads: {non_finite[:10]}"

    if config_name == "ant_hjepa_l2_soca96":
        assert "train/coarse_idm_loss_level1" in logged and "train/health/erank_h" in logged


def test_param_group_split_and_grad_clip_amp_unscale():
    """Verify disjoint param split (pos/attn_pool stay in WM group) and single-pass GradScaler unscaling."""
    for cfg_name, overrides, expect_gaze in (
        ("fourroom_hjepa_l2_soca96", ["img_size=64", "patch_size=4"], True),
        ("pusht_hjepa_l2_soca96", ["img_size=64", "patch_size=4", "level1.encoder.pos_mode=learned_quadtree", "level1.encoder.readout_mode=attn_pool"], True),
        ("ant_hjepa_l2_soca96", [], True),
        ("fourroom_hjepa_l2_ste_only", ["img_size=64", "patch_size=4"], True),
        ("pusht_hjepa_l2_idm_only", ["img_size=64", "patch_size=4"], True),
        ("fourroom_hjepa_l2_uniform64", ["img_size=64", "patch_size=4"], False),
    ):
        wm, _ = create_world_model(compose_train_cfg(cfg_name, overrides=overrides))
        l1 = wm.get_level(1)
        wm_p, gaze_p = split_level1_soca_gaze_params(l1)
        wm_ids, gaze_ids = {id(p) for p in wm_p}, {id(p) for p in gaze_p}
        assert wm_ids.isdisjoint(gaze_ids)
        assert len(wm_p) + len(gaze_p) == sum(1 for p in l1.parameters() if p.requires_grad)
        assert (len(gaze_p) > 0) == expect_gaze
        if hasattr(l1.encoder, "encoder") and getattr(l1.encoder.encoder, "attn_pool", None) is not None:
            for p in l1.encoder.encoder.attn_pool.parameters():
                assert id(p) in wm_ids and id(p) not in gaze_ids
            assert id(l1.encoder.encoder.coarse_pos) in wm_ids

    class _DummyMod(GradClipMixin, pl.LightningModule):
        def __init__(self, p_wm, p_gaze):
            super().__init__()
            self.p_wm, self.p_gaze = p_wm, p_gaze
            self._train_cfg = {"grad_clip_per_level": False}

    def _wrap_lo(raw_opt):
        lo = LightningOptimizer.__new__(LightningOptimizer)
        lo._optimizer = raw_opt
        lo._strategy = None
        lo._on_after_step = lambda: None
        lo._on_before_step = lambda: None
        return lo

    p_wm = torch.nn.Parameter(torch.tensor([1.0, 0.0]))
    p_gaze = torch.nn.Parameter(torch.tensor([1.0, 0.0]))
    raw_opt = torch.optim.SGD([{"params": [p_wm], "name": "level1"}, {"params": [p_gaze], "name": "level1_soca_gaze"}], lr=0.1)
    lo = _wrap_lo(raw_opt)
    scaler = torch.amp.GradScaler("cpu", init_scale=65536.0, enabled=True)
    mod = _DummyMod(p_wm, p_gaze)
    mod._trainer = SimpleNamespace(gradient_clip_val=1.0, precision_plugin=SimpleNamespace(scaler=scaler), strategy=None)

    # Under active FP16 GradScaler, clip_gradients must defer until after MixedPrecision unscales once.
    scaler.scale((100.0 * p_wm[0] + 0.5 * p_gaze[0])).backward()
    mod.clip_gradients(lo, gradient_clip_val=1.0, gradient_clip_algorithm="norm")
    assert abs(float(p_gaze.grad[0].item()) - 0.5 * 65536.0) < 1e-1
    scaler.unscale_(raw_opt)
    mod.on_before_optimizer_step(raw_opt)
    assert abs(float(p_wm.grad[0].item()) - 1.0) < 1e-5
    assert abs(float(p_gaze.grad[0].item()) - 0.5) < 1e-5
    scaler.step(raw_opt)
    scaler.update()

    # Direct helper unscales raw_opt once (prevents double unscaling).
    raw_opt.zero_grad()
    scaler2 = torch.amp.GradScaler("cpu", init_scale=65536.0, enabled=True)
    scaler2.scale((p_wm[0] + p_gaze[0])).backward()
    clip_and_unscale_optimizer_gradients(lo, clip_val=10.0, scaler=scaler2, per_level=False)
    assert abs(float(p_wm.grad[0].item()) - 1.0) < 1e-5
    with pytest.raises(RuntimeError, match="already been called"):
        scaler2.unscale_(lo._optimizer)

    # Without GradScaler (bf16-mixed / 32-true), clip_gradients clips immediately.
    raw_opt.zero_grad()
    mod._trainer.precision_plugin.scaler = None
    (50.0 * p_wm[0] + 0.25 * p_gaze[0]).backward()
    mod.clip_gradients(lo, gradient_clip_val=1.0, gradient_clip_algorithm="norm")
    assert abs(float(p_wm.grad[0].item()) - 1.0) < 1e-5
    assert abs(float(p_gaze.grad[0].item()) - 0.25) < 1e-5


def test_spawn_dataloader_pickling_and_sync_bn_portability():
    """Column normalizers pickle across spawn DataLoader workers; _revert_sync_batchnorm preserves stats."""
    class _DummyDS:
        def get_col_stats(self, col):
            return [1.0, 2.0], [2.0, 4.0]

    comp = Compose(
        get_column_normalizer(_DummyDS(), "action", "action"),
        get_column_normalizer_from_artifact(
            {"stats": {"action": {"mean": [0.0, 0.0], "std": [1.0, 1.0]}}},
            "action",
            "action",
            fill_nan=True,
        ),
    )
    restored = pickle.loads(pickle.dumps(comp))
    assert torch.allclose(restored({"action": torch.tensor([3.0, 6.0])})["action"], torch.tensor([1.0, 1.0]))
    batches = list(DataLoader(_TinyTransformedDataset(comp), batch_size=4, num_workers=2, multiprocessing_context="spawn"))
    assert len(batches) == 2 and batches[0]["action"].shape == (4, 2)

    mod = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.SyncBatchNorm(16), torch.nn.GELU())
    with torch.no_grad():
        mod[1].weight.fill_(1.7)
        mod[1].running_var.fill_(2.5)
    portable = _revert_sync_batchnorm(mod)
    assert not any(isinstance(sub, torch.nn.SyncBatchNorm) for sub in portable.modules())
    assert isinstance(portable[1], torch.nn.BatchNorm1d)
    assert torch.allclose(portable[1].weight, mod[1].weight)
    assert torch.allclose(portable[1].running_var, mod[1].running_var)
