"""Tests for offline health diagnostics, probing scripts, failure analysis, and profiler CLI helpers."""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest
import torch
import yaml

from conftest import compose_train_cfg, make_tiny_pusht_dataset
from hjepa_utils import create_world_model
from models.socajepa import classify_representation_status, compute_representation_health
from scripts import analyze_pusht_failures as apf
from scripts import probe_deep, probe_latents
from scripts.bench_vram_speed import benchmark_config


def test_representation_health_sadl_status_cases():
    """SADL status classifies Normal (N), Offset (O), Complete (C), and Dimensional (D) regimes."""
    torch.manual_seed(0)
    z_norm = torch.randn(256, 64)
    res_n = compute_representation_health(torch.randn(256, 64), z_norm)
    assert res_n["status"] == "N" and res_n["f_h"] > 0.9 and res_n["erank_h"] > 30
    res_o = compute_representation_health(torch.randn(256, 64) * 0.05 + 5.0, z_norm)
    assert res_o["status"] == "O" and res_o["f_h"] < 0.5
    assert compute_representation_health(torch.zeros(64, 32), torch.zeros(64, 32))["status"] == "C"
    assert classify_representation_status(10.0, 40.0, 0.9) == "D"


def test_probe_latents_ridge_distractors_pt_and_h3_no_grad(tmp_path):
    """Ridge R^2 is scale-invariant & NaN-safe; distractors/OOD .pt & frozen H3 STE check inside no_grad work."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(100, 16))
    y = x @ rng.normal(size=(16, 2)) + 0.05 * rng.normal(size=(100, 2))
    groups = np.repeat(np.arange(10), 10)
    r2_base = probe_latents._ridge_groupkfold_r2(x, y, groups)
    assert r2_base > 0.9
    assert abs(r2_base - probe_latents._ridge_groupkfold_r2(x * 100.0, y, groups)) < 1e-5
    y_nan = y.copy()
    y_nan[:10] = np.nan
    assert probe_latents._ridge_groupkfold_r2(x, y_nan, groups) > 0.9

    assert list(probe_latents._xy_to_coarse_cell(np.array([[10.0, 10.0], [210.0, 210.0]]), "fourroom")) == [0, 63]
    assert list(probe_latents._xy_to_coarse_cell(np.array([[20.0, 20.0], [490.0, 490.0]]), "pusht")) == [0, 63]

    splits = np.tile(np.arange(8), (4, 1))
    assert probe_latents._compute_distractor_gaze_metrics(splits, np.full((4, 5, 2), np.nan)) == {}
    d3 = np.full((4, 5, 2), np.nan)
    d3[:, 0], d3[:, 1], d3[:, 2] = [10.0, 10.0], [40.0, 10.0], [200.0, 200.0]
    m3 = probe_latents._compute_distractor_gaze_metrics(splits, d3)
    assert abs(m3["distractor_split_rate"] - 0.25) < 1e-4
    assert abs(m3["distractor_split_chance"] - (3.0 / 64.0)) < 1e-4
    assert m3["distractor_recall_any"] == 1.0
    ent, mass = probe_latents._compute_gaze_distribution_stats(np.zeros((4, 64)))
    assert abs(ent - float(np.log(64))) < 1e-3 and abs(mass - 0.125) < 1e-4

    # Frozen AntMaze FusionEncoder inside no_grad(): encode works without proprio and H3 check restores requires_grad.
    wm_ant, _ = create_world_model(compose_train_cfg("ant_hjepa_l2_soca96"))
    wm_ant.eval()
    for p in wm_ant.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        out = probe_latents._encode_pixel_batch(wm_ant.get_level(1), torch.randn(2, 3, 64, 64))
        assert out["embed"].shape[0] == 2 and out["split_indices"].shape == (2, 8)
        h3 = probe_latents.check_h3_ste_grad(wm_ant, 64, torch.device("cpu"))
        assert h3 is not None and h3 > 0.0
    assert all(not p.requires_grad for p in wm_ant.parameters())

    # OOD .pt trajectory loading and distractor_mean_xy leakage.
    wm_fr, _ = create_world_model(compose_train_cfg("fourroom_hjepa_l2_soca96"))
    ckpt_fr = tmp_path / "fr_object.ckpt"
    torch.save(wm_fr, ckpt_fr)
    episodes = []
    for _ in range(6):
        d_xy = np.full((10, 5, 2), np.nan, dtype=np.float32)
        d_xy[:, :2] = rng.uniform(10.0, 210.0, size=(10, 2, 2)).astype(np.float32)
        episodes.append({
            "pixels": torch.randint(0, 255, (10, 3, 224, 224), dtype=torch.uint8),
            "xy": torch.from_numpy(rng.uniform(10.0, 210.0, size=(10, 2)).astype(np.float32)),
            "distractor_xy": torch.from_numpy(d_xy),
            "distractor0_xy": torch.from_numpy(d_xy[:, 0]),
            "distractor1_xy": torch.from_numpy(d_xy[:, 1]),
        })
    pt_path = tmp_path / "ood_d2.pt"
    torch.save({"format": "fourroom_expert_eval_trajs_v1", "data": episodes}, pt_path)
    res = probe_latents.evaluate_checkpoint(ckpt_fr, pt_path, env="fourroom", max_episodes=6, batch_size=4, frameskip=2, device=torch.device("cpu"))
    assert res["num_frames"] == 30
    assert "distractor_mean_xy_post" in res["probe_r2"] and "distractor_split_rate" in res["gaze"]


def test_probe_deep_features_alignment_and_attention_hooks(tmp_path):
    """probe_deep emits pooled-post/aligned/L2 features and handles sr_rope, learned_quadtree, attn_pool, uniform_64."""
    wm, ckpt_path, pt_path = make_tiny_pusht_dataset(tmp_path)
    dataset = probe_deep.load_dataset(pt_path, max_episodes=2, frameskip=1)
    captured, meta = probe_deep._capture_features(wm, dataset, env="pusht", batch_size=4, block_radius=2.0, device=torch.device("cpu"))
    assert meta["projector_found"] is True
    for key in ("cls_pre", "cls_post", "token_mean_all_post", "block_coarse_mean_post", "token_mean_all_post_aligned",
                "gaze_coarse_t1", "gaze_coarse_topk", "l2_from_token_mean_all", "l2_from_block_coarse_mean"):
        assert key in captured and captured[key].shape == (12, 192) and np.isfinite(captured[key]).all()

    proj = probe_deep._find_level1_projector(wm.get_level(1))
    with torch.no_grad():
        exp_post = proj(torch.from_numpy(captured["token_mean_all"].astype(np.float32))).numpy()
        exp_l2 = probe_deep._l2_encode_tensor(wm.get_level(2), torch.from_numpy(captured["token_mean_all_post"])).numpy()
    assert np.allclose(captured["token_mean_all_post"], exp_post, atol=1e-5)
    assert np.allclose(captured["l2_from_token_mean_all"], exp_l2, atol=1e-5)

    res = probe_deep.evaluate_deep_checkpoint(
        ckpt_path, pt_path, env="pusht", max_episodes=2, batch_size=4, frameskip=1,
        alphas=[1.0], skip_nonlinear=True, cls_attn=True, device=torch.device("cpu"),
    )
    assert res["cls_attention"]["layers"] == [8, 9, 10, 11]
    assert res["split_recall"]["enabled"] is True

    # learned_quadtree + attn_pool hook contract.
    wm_ap, _ = create_world_model(
        compose_train_cfg("pusht_hjepa_l2_soca96", overrides=["img_size=64", "patch_size=4",
                                                              "level1.encoder.pos_mode=learned_quadtree",
                                                              "level1.encoder.readout_mode=attn_pool"])
    )
    wm_ap.eval()
    attn_ap = probe_deep._capture_cls_attention(wm_ap, dataset, env="pusht", batch_size=4, device=torch.device("cpu"), radius=0.25)
    assert attn_ap["layers"] == [12] and attn_ap["mean_final4"]["cls_self"] == 0.0
    assert abs(attn_ap["mean_final4"]["coarse"] + attn_ap["mean_final4"]["fine"] - 1.0) < 1e-4

    # uniform_64 has no split tokenizer -> split_recall is None and fine attention is 0.0.
    wm_u64, _ = create_world_model(compose_train_cfg("pusht_hjepa_l2_uniform64", overrides=["img_size=64", "patch_size=4"]))
    wm_u64.eval()
    assert probe_deep._capture_split_recall(wm_u64, dataset, env="pusht", batch_size=4, device=torch.device("cpu")) is None
    attn_u64 = probe_deep._capture_cls_attention(wm_u64, dataset, env="pusht", batch_size=4, device=torch.device("cpu"), radius=0.25)
    assert attn_u64["mean_final4"]["fine"] == 0.0


def test_analyze_pusht_failures_policy_resolution_and_exact_stem_matching(tmp_path, monkeypatch):
    """Exact stem matching prevents learned_quadtree colliding with soca96 while honoring swapped eval dirs."""
    base = ["pusht_hjepa_l2", "pusht_hjepa_l2_soca96", "pusht_hjepa_l2_uniform64"]
    assert apf._policy_stem_to_model("pusht_hjepa_l2_soca96_epoch_5_object", base) == "pusht_hjepa_l2_soca96"
    assert apf._policy_stem_to_model("pusht_hjepa_l2_soca96_learned_quadtree_object", base) is None
    assert apf._policy_stem_to_model("pusht_hjepa_l2_rand96_object", base) is None
    with_lq = base + ["pusht_hjepa_l2_soca96_learned_quadtree"]
    assert apf._policy_stem_to_model("pusht_hjepa_l2_soca96_learned_quadtree_object", with_lq) == "pusht_hjepa_l2_soca96_learned_quadtree"

    rng = np.random.default_rng(42)
    data = []
    for _ in range(6):
        init = np.array([*rng.uniform(50, 450, 4), rng.uniform(-1.5, 1.0)], dtype="float32")
        goal = init.copy()
        goal[0:2] = rng.uniform(50, 450, 2)
        goal[2:4] = init[2:4] + rng.uniform(-40, 40, 2)
        goal[4] = init[4] + rng.uniform(0.1, 2.5)
        data.append({"state": torch.from_numpy(np.stack([init, goal], axis=0))})
    eval_pt = tmp_path / "eval.pt"
    torch.save({"data": data, "episodes_idx": list(range(6)), "start_steps": [0] * 6}, eval_pt)

    root = tmp_path / "metrics_root"
    subdir = "eval_l2_pymunk730"
    spec = {
        "pusht_hjepa_l2": ("pusht_hjepa_l2_soca96_object", [True, True, True, False, False, False]),
        "pusht_hjepa_l2_soca96": ("pusht_hjepa_l2_object", [True, True, False, False, False, False]),
        "pusht_hjepa_l2_uniform64": ("pusht_hjepa_l2_uniform64_object", [True, False, False, False, False, False]),
        "pusht_hjepa_l2_soca96_learned_quadtree": ("pusht_hjepa_l2_soca96_learned_quadtree_object", [True] * 6),
    }
    for dir_arm, (policy_stem, successes) in spec.items():
        d = root / dir_arm / "seed42" / subdir
        d.mkdir(parents=True)
        (d / "eval_config.yaml").write_text(yaml.safe_dump({"policy": f"/drive/ckpts/{policy_stem}.ckpt"}))
        (d / "metrics.yaml").write_text(yaml.safe_dump({"episode_successes": successes, "success_rate": 100.0 * sum(successes) / 6}))

    res = apf.analyse_pusht_failures(eval_pt, root, base, seed=42, num_tasks=6, eval_subdir=subdir, resolve_by_policy=True)
    assert res["models"]["pusht_hjepa_l2"]["success_rate"] == 33.33
    assert res["models"]["pusht_hjepa_l2_soca96"]["success_rate"] == 50.0  # must NOT be overwritten by learned_quadtree!
    assert res["models"]["pusht_hjepa_l2_uniform64"]["success_rate"] == 16.67

    out_json = tmp_path / "failures.json"
    monkeypatch.setattr(sys, "argv", ["analyze_pusht_failures.py", "--eval-trajs", str(eval_pt), "--metrics-root", str(root),
                                      "--models", *with_lq, "--seed", "42", "--num-tasks", "6",
                                      "--eval-subdir", subdir, "--resolve-by-policy", "--out", str(out_json)])
    apf.main()
    loaded = json.loads(out_json.read_text())
    assert loaded["models"]["pusht_hjepa_l2_soca96_learned_quadtree"]["success_rate"] == 100.0


def test_bench_vram_speed_pos_and_readout_modes():
    """benchmark_config applies pos_mode/readout_mode only to socajepa configs (including AntMaze)."""
    r_vit = benchmark_config(
        "fourroom_hjepa_l2", batch_size=1, amp="none", warmup=0, steps=1, grad_ckpt=False,
        device=torch.device("cpu"), pos_mode="learned_quadtree", readout_mode="cls",
    )
    assert r_vit["pos_mode"] is None and r_vit["readout_mode"] is None

    r_ant = benchmark_config(
        "ant_hjepa_l2_soca96", batch_size=1, amp="none", warmup=0, steps=1, grad_ckpt=False,
        device=torch.device("cpu"), pos_mode="learned_quadtree", readout_mode="cls",
    )
    assert r_ant["pos_mode"] == "learned_quadtree" and r_ant["readout_mode"] == "cls"
