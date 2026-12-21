"""Tests for resume guardrails, AntMaze fingerprints, atomic mirroring, and efficiency logging."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
import torch

from conftest import HJEPA_DIR, compose_train_cfg
from models.socajepa.callbacks import GpuVramAndThroughputCallback
from utils import (
    RESUME_META_FILENAME,
    ModelObjectCallBack,
    ResumeCheckpoint,
    _find_existing_run_artifacts,
    build_run_fingerprint,
    is_global_zero_process,
    validate_run_resume_state,
    write_resume_metadata,
)


def test_fingerprint_all_configs_and_antmaze_guardrail_cli(tmp_path):
    """build_run_fingerprint covers every train YAML (incl. AntMaze) and CLI routes FusionEncoder overrides."""
    yaml_names = sorted(p.stem for p in (HJEPA_DIR / "config" / "train").glob("*.yaml"))
    assert "ant_hjepa_l2" in yaml_names and "ant_hjepa_l2_soca96" in yaml_names
    for name in yaml_names:
        fp = build_run_fingerprint(compose_train_cfg(name))
        assert fp["encoder_type"] in ("vit", "socajepa"), (name, fp["encoder_type"])
        for key in ("ste_enabled", "num_splits", "num_rand_splits", "rand_split_seed", "coarse_idm_enabled"):
            assert key in fp, (name, key)

    env = dict(os.environ, HJEPA_HOME=str(tmp_path / "hjepa_home"))
    proc = subprocess.run(
        [
            sys.executable,
            str(HJEPA_DIR / "scripts" / "check_resume_guardrail.py"),
            "--config-name", "ant_hjepa_l2_soca96",
            "--output-model-name", "ant_hjepa_l2_soca96_learned_quadtree",
            "--pos-mode", "learned_quadtree",
            "--readout-mode", "cls",
            "--resume-mode", "fresh",
            "--seed", "42",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "[GUARDRAIL OK]" in proc.stdout
    assert '"pos_mode": "learned_quadtree"' in proc.stdout


def test_resume_guardrail_fresh_resume_mismatch_legacy_and_ddp_ranks(tmp_path, monkeypatch):
    """Verify symlink check, no 'auto', nested metrics.csv block, mismatch errors, legacy backfill, and DDP ranks."""
    cfg_sr = compose_train_cfg(
        "pusht_hjepa_l2_soca96",
        overrides=["seed=42", "loader.batch_size=128", "trainer.precision=bf16-mixed",
                   "level1.encoder.pos_mode=sr_rope", "level1.encoder.readout_mode=cls"],
    )
    cfg_lq = compose_train_cfg(
        "pusht_hjepa_l2_soca96",
        overrides=["seed=42", "loader.batch_size=128", "trainer.precision=bf16-mixed",
                   "level1.encoder.pos_mode=learned_quadtree", "level1.encoder.readout_mode=cls"],
    )
    cfg_ap = compose_train_cfg(
        "pusht_hjepa_l2_soca96",
        overrides=["seed=42", "loader.batch_size=128", "trainer.precision=bf16-mixed",
                   "level1.encoder.pos_mode=sr_rope", "level1.encoder.readout_mode=attn_pool"],
    )
    cfg_no_ste = compose_train_cfg(
        "pusht_hjepa_l2_soca96",
        overrides=["seed=42", "loader.batch_size=128", "trainer.precision=bf16-mixed",
                   "level1.encoder.ste_enabled=false"],
    )

    drive_ckpts = tmp_path / "drive_ckpts"
    drive_ckpts.mkdir()
    local_ckpts = tmp_path / "local_ckpts"
    local_ckpts.mkdir()
    run_dir = local_ckpts / "pusht" / "pusht_hjepa_l2_soca96" / "seed42"

    with pytest.raises(RuntimeError, match="symlink"):
        validate_run_resume_state(run_dir, cfg_sr, resume_mode="fresh", ckpt_root=local_ckpts, require_ckpt_root_target=drive_ckpts)
    local_ckpts.rmdir()
    local_ckpts.symlink_to(drive_ckpts)

    with pytest.raises(ValueError, match="no 'auto' mode"):
        validate_run_resume_state(run_dir, cfg_sr, resume_mode="auto", ckpt_root=local_ckpts, require_ckpt_root_target=drive_ckpts)

    # Fresh passes on clean dir (ignoring hydra/).
    (run_dir / "hydra").mkdir(parents=True)
    assert validate_run_resume_state(run_dir, cfg_sr, resume_mode="fresh", ckpt_root=local_ckpts, require_ckpt_root_target=drive_ckpts)["mode"] == "fresh"

    # Nested spt/runs/.../metrics.csv must block fresh.
    nested_csv = run_dir / "spt" / "runs" / "20261221" / "010203" / "abcd" / "metrics.csv"
    nested_csv.parent.mkdir(parents=True)
    nested_csv.write_text("step,epoch\n0,0\n")
    assert nested_csv in _find_existing_run_artifacts(run_dir)
    with pytest.raises(FileExistsError, match="refused to overwrite"):
        validate_run_resume_state(run_dir, cfg_sr, resume_mode="fresh")

    # Resume fails without last.ckpt, succeeds once valid artifacts exist.
    with pytest.raises(FileNotFoundError, match="last.ckpt"):
        validate_run_resume_state(run_dir, cfg_sr, resume_mode="resume")

    write_resume_metadata(run_dir, cfg_sr)
    torch.save({"stats": {}}, run_dir / "normalizer.pt")
    resume_file = run_dir / "lightning_resume" / "last.ckpt"
    resume_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {"w": torch.tensor(1.0)}, "optimizer_states": [{}], "epoch": 1, "global_step": 1000}, resume_file)

    assert validate_run_resume_state(run_dir, cfg_sr, resume_mode="resume")["epoch"] == 1
    for bad_cfg, key in [(cfg_lq, "pos_mode"), (cfg_ap, "readout_mode"), (cfg_no_ste, "ste_enabled")]:
        with pytest.raises(ValueError, match=key):
            validate_run_resume_state(run_dir, bad_cfg, resume_mode="resume")

    # Legacy resume_meta.json missing newer keys must backfill safely to defaults.
    meta_path = run_dir / RESUME_META_FILENAME
    meta = json.loads(meta_path.read_text())
    for k in ("pos_mode", "readout_mode", "ste_enabled", "num_splits", "num_rand_splits", "rand_split_seed",
              "coarse_idm_enabled", "coarse_idm_lambda_idm", "coarse_idm_lambda_gaze"):
        meta["fingerprint"].pop(k, None)
    meta_path.write_text(json.dumps(meta))
    assert validate_run_resume_state(run_dir, cfg_sr, resume_mode="resume")["fingerprint"]["pos_mode"] == "sr_rope"
    with pytest.raises(ValueError, match="pos_mode"):
        validate_run_resume_state(run_dir, cfg_lq, resume_mode="resume")

    # Completed and corrupt checkpoints must fail loud.
    torch.save({"state_dict": {"w": torch.tensor(1.0)}, "optimizer_states": [{}], "epoch": 9, "global_step": 120000}, resume_file)
    with pytest.raises(RuntimeError, match="already completed"):
        validate_run_resume_state(run_dir, cfg_sr, resume_mode="resume")
    resume_file.write_bytes(b"not-a-checkpoint")
    with pytest.raises(RuntimeError, match="Corrupt or unreadable"):
        validate_run_resume_state(run_dir, cfg_sr, resume_mode="resume")

    # DDP worker ranks (> 0) must not fail fresh check on rank 0's metadata.
    for k in ("GLOBAL_RANK", "RANK", "LOCAL_RANK"):
        monkeypatch.delenv(k, raising=False)
    assert is_global_zero_process() is True
    monkeypatch.setenv("LOCAL_RANK", "1")
    assert is_global_zero_process() is False
    assert validate_run_resume_state(run_dir, cfg_sr, resume_mode="fresh", is_global_zero=False)["mode"] == "fresh"


def test_checkpoint_mirroring_and_vram_callback_resume_merge(tmp_path):
    """Artifacts mirror atomically, and GpuVramAndThroughputCallback preserves prior epochs on mid-epoch resume."""
    primary, mirror = tmp_path / "primary", tmp_path / "mirror"
    primary.mkdir()
    pl_mod = SimpleNamespace(model=torch.nn.Linear(4, 2), device=torch.device("cpu"), log_dict=lambda *a, **kw: None)
    trainer = SimpleNamespace(
        is_global_zero=True,
        current_epoch=0,
        max_epochs=1,
        save_checkpoint=lambda path_str: torch.save({"step": 100}, path_str),
        fit_loop=SimpleNamespace(epoch_loop=SimpleNamespace(batch_progress=SimpleNamespace(total=SimpleNamespace(processed=20)))),
    )

    ModelObjectCallBack(dirpath=primary, filename="m", epoch_interval=1, mirror_dirpath=mirror).on_train_epoch_end(trainer, pl_mod)
    assert (primary / "m_object.ckpt").read_bytes() == (mirror / "m_object.ckpt").read_bytes()
    assert (primary / "m_epoch_1_object.ckpt").read_bytes() == (mirror / "m_epoch_1_object.ckpt").read_bytes()

    res_p, res_m = primary / "lightning_resume" / "last.ckpt", mirror / "lightning_resume" / "last.ckpt"
    ResumeCheckpoint(res_p, every_n=20, mirror_path=res_m).on_train_batch_end(trainer, pl_mod, None, None, 0)
    assert res_p.read_bytes() == res_m.read_bytes()

    # Efficiency callback: epoch 0 fresh write, then simulated mid-epoch resume at epoch 2 (skip epoch_start).
    eff_dir = tmp_path / "eff"
    cb0 = GpuVramAndThroughputCallback(run_dir=eff_dir, log_every_n_steps=1)
    cb0.on_train_epoch_start(SimpleNamespace(is_global_zero=True, current_epoch=0), pl_mod)
    cb0.on_train_batch_start(SimpleNamespace(is_global_zero=True, current_epoch=0), pl_mod, None, 0)
    cb0.on_train_batch_end(SimpleNamespace(is_global_zero=True, current_epoch=0), pl_mod, None, None, 0)
    cb0.on_train_epoch_end(SimpleNamespace(is_global_zero=True, current_epoch=0), pl_mod)

    cb2 = GpuVramAndThroughputCallback(run_dir=eff_dir, log_every_n_steps=1)
    tr2 = SimpleNamespace(is_global_zero=True, current_epoch=2)
    cb2.on_train_batch_start(tr2, pl_mod, None, 0)
    time.sleep(0.01)
    cb2.on_train_batch_end(tr2, pl_mod, None, None, 0)
    cb2.on_train_epoch_end(tr2, pl_mod)

    data = json.loads((eff_dir / "train_efficiency.json").read_text())
    assert [e["epoch"] for e in data["epochs"]] == [0, 2]
    assert data["epochs"][1]["epoch_sec"] > 0.0


def test_run_paths_layout_and_resume_guardrail_isolation(tmp_path):
    """Per-run outputs (including profiles & diagnostics) stay self-contained and never trip fresh guardrail."""
    from scripts import run_paths

    run_dir = run_paths.get_run_dir(tmp_path, "pusht", "pusht_hjepa_l2_soca96_learned_quadtree", 42)
    assert run_dir == tmp_path / "ckpts" / "pusht" / "pusht_hjepa_l2_soca96_learned_quadtree" / "seed42"
    run_out = run_paths.get_run_outputs_dir(tmp_path, "pusht", "pusht_hjepa_l2_soca96_learned_quadtree", 42, create=True)
    assert run_out == run_dir / "outputs" and run_out.is_dir()
    ood_dir = run_paths.get_run_ood_dir(tmp_path, "fourroom", "fourroom_hjepa_l2_soca96", 42, create=True)
    assert ood_dir == tmp_path / "ckpts" / "fourroom" / "fourroom_hjepa_l2_soca96" / "seed42" / "outputs" / "ood"
    diag_dir = run_paths.get_run_diagnostics_dir(tmp_path, "pusht", "pusht_hjepa_l2_soca96_learned_quadtree", 42, create=True)
    assert diag_dir == run_out / "diagnostics" and diag_dir.is_dir()
    env_diag = run_paths.get_env_diagnostics_dir(tmp_path, "pusht", create=True)
    assert env_diag == tmp_path / "ckpts" / "pusht" / "_diagnostics" and env_diag.is_dir()

    # Profile prefixes must not collide across pos_mode / readout_mode combinations.
    prefixes = {
        run_paths.get_profile_prefix("pusht", pos_mode=pm, readout_mode=rm)
        for pm in (None, "sr_rope", "learned_quadtree")
        for rm in (None, "cls", "attn_pool")
    }
    assert len(prefixes) == 4  # base (sr_rope+cls), learned_quadtree, attn_pool, learned_quadtree_attn_pool

    # resolve_existing_artifact prefers primary over legacy fallback, falls back when primary is absent.
    legacy = tmp_path / "outputs" / "xray.json"
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_text("{}")
    primary = run_out / "xray.json"
    assert run_paths.resolve_existing_artifact(primary, legacy) == legacy
    primary.write_text('{"ok": true}')
    assert run_paths.resolve_existing_artifact(primary, legacy) == primary

    # Writing plots, profiles, and diagnostics under run_dir/outputs/ must NOT trigger resume guardrail in fresh mode.
    (run_out / "train_dashboard.png").write_bytes(b"png")
    (run_out / "profile_pusht_l4_learned_quadtree.json").write_text("[]")
    (run_out / "xray_pusht_s42.json").write_text("{}")
    (diag_dir / "deep_pusht_hjepa_l2_soca96_learned_quadtree_s42.json").write_text("{}")
    cfg = compose_train_cfg("pusht_hjepa_l2_soca96", overrides=["level1.encoder.pos_mode=learned_quadtree"])
    assert _find_existing_run_artifacts(run_dir) == []
    assert validate_run_resume_state(run_dir, cfg, resume_mode="fresh")["mode"] == "fresh"
