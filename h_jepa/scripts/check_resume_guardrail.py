"""Pre-flight fail-loud resume & artifact guardrail for Colab/CLI training runs.

Composes the Hydra training config, verifies the Drive checkpoint symlink target (when
requested), and validates ``RESUME_MODE`` (``'fresh'`` vs. ``'resume'``, rejecting
``'auto'``) before downloading multi-GB datasets or launching training.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

HJEPA_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = HJEPA_DIR.parent
for p in (str(REPO_ROOT), str(HJEPA_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils import validate_run_resume_state


def main() -> None:
    parser = argparse.ArgumentParser(description="Fail-loud pre-flight resume & artifact guardrail.")
    parser.add_argument("--config-name", required=True, help="Hydra train config name (e.g. fourroom_hjepa_l2_soca96)")
    parser.add_argument("--output-model-name", default=None, help="Optional output_model_name override")
    parser.add_argument("--pos-mode", default=None, help="Optional level1.encoder.pos_mode override")
    parser.add_argument("--readout-mode", default=None, help="Optional level1.encoder.readout_mode override")
    parser.add_argument("--resume-mode", required=True, help="Explicit mode: 'fresh' or 'resume'")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--devices", default=None)
    parser.add_argument("--precision", default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--require-symlink-target", type=Path, default=None)
    args = parser.parse_args()

    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval)

    base_overrides = [
        f"seed={int(args.seed)}",
        f"resume_mode={args.resume_mode}",
    ]
    if args.output_model_name is not None:
        base_overrides.append(f"output_model_name={args.output_model_name}")
    if args.batch_size is not None:
        base_overrides.append(f"loader.batch_size={int(args.batch_size)}")
    if args.devices is not None:
        base_overrides.append(f"trainer.devices={args.devices}")
    if args.precision is not None:
        base_overrides.append(f"trainer.precision={args.precision}")
    if args.max_epochs is not None:
        base_overrides.append(f"trainer.max_epochs={int(args.max_epochs)}")

    cfg_dir = str((HJEPA_DIR / "config" / "train").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        base_cfg = compose(config_name=args.config_name, overrides=base_overrides)
        enc = base_cfg.level1.encoder
        is_fusion = "pixel_encoder" in enc and "encoder" in enc.pixel_encoder
        vis_enc = enc.pixel_encoder.encoder if is_fusion else enc
        enc_prefix = "level1.encoder.pixel_encoder.encoder" if is_fusion else "level1.encoder"
        overrides = list(base_overrides)
        if str(vis_enc.type).lower() == "socajepa":
            if args.pos_mode is not None:
                overrides.append(f"{enc_prefix}.pos_mode={args.pos_mode}")
            if args.readout_mode is not None:
                overrides.append(f"{enc_prefix}.readout_mode={args.readout_mode}")
        cfg = compose(config_name=args.config_name, overrides=overrides) if overrides != base_overrides else base_cfg

    hjepa_home = Path(os.environ.get("HJEPA_HOME", str(Path.home() / ".stable_worldmodel"))).expanduser()
    ckpt_root = hjepa_home / "ckpts"
    run_dir = ckpt_root / str(cfg.subdir)

    try:
        summary = validate_run_resume_state(
            run_dir,
            cfg,
            resume_mode=args.resume_mode,
            ckpt_root=ckpt_root,
            require_ckpt_root_target=args.require_symlink_target,
        )
    except Exception as exc:
        print(f"[GUARDRAIL FAILED] {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)

    print("[GUARDRAIL OK]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
