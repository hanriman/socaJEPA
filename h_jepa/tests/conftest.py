"""Shared fixtures and config helpers for the socaJEPA test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

HJEPA_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = HJEPA_DIR.parent
for _p in (str(REPO_ROOT), str(HJEPA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hjepa_utils import create_world_model


@pytest.fixture(autouse=True, scope="session")
def _register_eval_resolver() -> None:
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval)


def compose_train_cfg(config_name: str, overrides: list[str] | None = None):
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval)
    cfg_dir = str((HJEPA_DIR / "config" / "train").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        return compose(config_name=config_name, overrides=overrides or [])


def compose_eval_cfg(config_name: str, overrides: list[str] | None = None):
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval)
    cfg_dir = str((HJEPA_DIR / "config" / "eval").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        return compose(config_name=config_name, overrides=overrides or [])


def make_tiny_pusht_dataset(tmp_path: Path, overrides: list[str] | None = None):
    """Create a tiny 2-episode synthetic Push-T trajectory payload + checkpoint."""
    extra = ["img_size=64", "patch_size=4"] + list(overrides or [])
    cfg = compose_train_cfg("pusht_hjepa_l2_soca96", overrides=extra)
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
