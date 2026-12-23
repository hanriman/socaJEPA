#!/usr/bin/env python3
"""Upload clean, eval-ready socaJEPA checkpoints and an auto-generated model card to Hugging Face.

Skips ``lightning_resume/`` and intermediate ``*_epoch_*.ckpt`` files, as well as
any explicitly excluded arms (e.g. legacy ``fourroom_hjepa_l2_rand96`` or official
``Uniform-256`` checkpoints already hosted at ``jepa-world-models/h-jepa``).

Example:
    python scripts/upload_ckpts_hf.py --repo-id Hanifanrn/socaJEPA --dry-run
    python scripts/upload_ckpts_hf.py --repo-id Hanifanrn/socaJEPA
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import yaml

DEFAULT_SKIP_MODELS = {
    "fourroom_hjepa_l2",
    "pusht_hjepa_l2",
    "cube_hjepa_l2",
    "ant_hjepa_l2",
    "fourroom_hjepa_l2_rand96",
}

KEEP_FILES = (
    "normalizer.pt",
    "config.yaml",
    "resume_meta.json",
    "train_efficiency.json",
    "hydra/.hydra/overrides.yaml",
)

MODEL_NOTES = {
    ("fourroom", "fourroom_hjepa_l2_soca96", 42): "Stage-0 main arm (Colab L4, 7 ep, bf16-mixed, sr_rope + cls)",
    ("fourroom", "fourroom_hjepa_l2_uniform64", 42): "Coarse floor baseline (Colab L4, 7 ep, bf16-mixed, sr_rope + cls, no IDM)",
    ("pusht", "pusht_hjepa_l2_soca96_learned_quadtree", 42): "Default main arm (Colab L4, 9 ep, bf16-mixed, learned_quadtree + cls, cu128)",
    ("pusht", "pusht_hjepa_l2_soca96", 42): "Legacy positional ablation (Colab L4, 9 ep, bf16-mixed, sr_rope + cls)",
    ("pusht", "pusht_hjepa_l2_uniform64", 42): "Coarse floor baseline (Colab L4, 9 ep, bf16-mixed, sr_rope + cls, no IDM)",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_runs(root: Path, skip_models: set[str], only_models: set[str] | None = None) -> list[dict]:
    runs: list[dict] = []
    if not root.is_dir():
        raise FileNotFoundError(f"Checkpoint root not found: {root}")

    for env_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        env = env_dir.name
        if env.startswith("_") or env.startswith("diagnostics"):
            continue
        for model_dir in sorted(p for p in env_dir.iterdir() if p.is_dir()):
            model = model_dir.name
            if model in skip_models:
                continue
            if only_models is not None and model not in only_models:
                continue
            for seed_dir in sorted(p for p in model_dir.iterdir() if p.is_dir() and p.name.startswith("seed")):
                seed_str = seed_dir.name[len("seed") :]
                if not seed_str.isdigit():
                    continue
                seed = int(seed_str)
                ckpt = seed_dir / f"{model}_object.ckpt"
                if not ckpt.is_file():
                    continue

                rel_files: list[tuple[Path, str]] = [(ckpt, f"ckpts/{env}/{model}/seed{seed}/{ckpt.name}")]
                for rel in KEEP_FILES:
                    fp = seed_dir / rel
                    if fp.is_file():
                        rel_files.append((fp, f"ckpts/{env}/{model}/seed{seed}/{rel}"))

                # Include eval metrics / provenance metadata if present (tiny YAML/JSON files).
                eval_sub = "eval_l2_pymunk730" if (seed_dir / "eval_l2_pymunk730" / "metrics.yaml").is_file() else "eval_l2"
                eval_dir = seed_dir / eval_sub
                sr = None
                torch_ver = None
                pymunk_ver = None
                if (eval_dir / "metrics.yaml").is_file():
                    m = yaml.safe_load((eval_dir / "metrics.yaml").read_text()) or {}
                    if "success_rate" in m:
                        sr = float(m["success_rate"])
                    for meta_name in ("metrics.yaml", "eval_config.yaml", "eval_environment.json"):
                        mp = eval_dir / meta_name
                        if mp.is_file():
                            rel_files.append((mp, f"ckpts/{env}/{model}/seed{seed}/{eval_sub}/{meta_name}"))
                if (eval_dir / "eval_environment.json").is_file():
                    ee = json.loads((eval_dir / "eval_environment.json").read_text())
                    torch_ver = ee.get("torch")
                    pymunk_ver = (ee.get("packages") or {}).get("pymunk")

                cfg = yaml.safe_load((seed_dir / "config.yaml").read_text()) if (seed_dir / "config.yaml").is_file() else {}
                cfg = cfg or {}
                enc = ((cfg.get("level1") or {}).get("encoder")) or {}
                if "pixel_encoder" in enc and "encoder" in enc["pixel_encoder"]:
                    enc = enc["pixel_encoder"]["encoder"]
                cidm_cfg = (cfg.get("level1") or {}).get("coarse_idm") or {}
                rm_fp = {}
                rm_max_ep = None
                if (seed_dir / "resume_meta.json").is_file():
                    rm = json.loads((seed_dir / "resume_meta.json").read_text())
                    rm_fp = rm.get("fingerprint") or {}
                    rm_max_ep = rm.get("max_epochs")

                pos_mode = str(rm_fp.get("pos_mode", enc.get("pos_mode", "sr_rope")))
                readout_mode = str(rm_fp.get("readout_mode", enc.get("readout_mode", "cls")))
                if "num_splits" in rm_fp:
                    num_splits = str(rm_fp["num_splits"])
                elif enc.get("mode") == "uniform_64":
                    num_splits = "0"
                elif "num_splits" in enc:
                    num_splits = str(enc["num_splits"])
                else:
                    num_splits = "—"
                precision = str(rm_fp.get("precision", (cfg.get("trainer") or {}).get("precision", "—")))
                max_epochs = str(rm_max_ep if rm_max_ep is not None else (cfg.get("trainer") or {}).get("max_epochs", "—"))
                if "coarse_idm_enabled" in rm_fp:
                    idm_enabled = bool(rm_fp["coarse_idm_enabled"])
                else:
                    idm_enabled = bool(cidm_cfg.get("enabled", False))

                runs.append(
                    {
                        "env": env,
                        "model": model,
                        "seed": seed,
                        "ckpt": ckpt,
                        "ckpt_bytes": ckpt.stat().st_size,
                        "sha256": sha256_file(ckpt),
                        "files": rel_files,
                        "total_bytes": sum(src.stat().st_size for src, _ in rel_files),
                        "eval_sub": eval_sub,
                        "sr": sr,
                        "torch_ver": torch_ver,
                        "pymunk_ver": pymunk_ver,
                        "pos_mode": pos_mode,
                        "readout_mode": readout_mode,
                        "num_splits": num_splits,
                        "precision": precision,
                        "max_epochs": max_epochs,
                        "idm_enabled": idm_enabled,
                        "note": MODEL_NOTES.get((env, model, seed), ""),
                    }
                )
    return runs


def build_model_card(repo_id: str, runs: list[dict]) -> str:
    rows = []
    sha_rows = []
    for r in runs:
        sr_str = f"`{r['sr']:.1f}%` (`{r['eval_sub']}`)" if r["sr"] is not None else "—"
        env_info = []
        if r["torch_ver"]:
            env_info.append(f"torch `{r['torch_ver']}`")
        if r["pymunk_ver"]:
            env_info.append(f"pymunk `{r['pymunk_ver']}`")
        env_str = ", ".join(env_info) if env_info else "Colab L4 `bf16-mixed`"
        rows.append(
            f"| `{r['env']}` | `{r['model']}` | `{r['seed']}` | `{r['pos_mode']}` | `{r['readout_mode']}` | "
            f"`{r['num_splits']}` | `{str(r['idm_enabled']).lower()}` | `{r['max_epochs']}` | {sr_str} | {env_str} | {r['note']} |"
        )
        sha_rows.append(
            f"| `ckpts/{r['env']}/{r['model']}/seed{r['seed']}/{r['ckpt'].name}` | `{r['ckpt_bytes'] / 1e6:.1f} MB` | `{r['sha256']}` |"
        )

    return "\n".join(
        [
            "---",
            "license: mit",
            "tags:",
            "  - world-model",
            "  - jepa",
            "  - hjepa",
            "  - robotics",
            "  - planning",
            "  - active-vision",
            "---",
            "",
            "# socaJEPA Checkpoints",
            "",
            "Self-supervised **socaJEPA** (`H-JEPA L2` + QuadTree-B tokenizer) checkpoints trained on Colab `NVIDIA L4` (`bf16-mixed`, `batch_size = 128`).",
            "",
            "- **Code & docs:** https://github.com/hanriman/socaJEPA",
            "- **Official `Uniform-256` baselines:** NOT duplicated here — download directly from [`jepa-world-models/h-jepa`](https://huggingface.co/jepa-world-models/h-jepa).",
            "- **Omitted legacy runs:** `fourroom_hjepa_l2_rand96` (legacy per-frame random split `0.0%` run) is intentionally excluded pending fixed-seed re-run.",
            "- **Contents per run:** `<model>_object.ckpt`, `normalizer.pt` (kept alongside checkpoint for `eval.py` / `probe_latents.py`), `config.yaml`, `resume_meta.json`, `train_efficiency.json`, `hydra/.hydra/overrides.yaml`, and eval metadata (`metrics.yaml`, `eval_config.yaml`, `eval_environment.json`). Heavy `lightning_resume/` and intermediate `*_epoch_*.ckpt` files are excluded.",
            "",
            "## Available Checkpoints",
            "",
            "| Env | Model Arm | Seed | `pos_mode` | `readout_mode` | `num_splits` | `coarse_idm` | Epochs | 50-Task SR% | Eval Env | Notes |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |",
            *rows,
            "",
            "## Checksums (SHA-256)",
            "",
            "| File Path | Size | SHA-256 |",
            "| :--- | :---: | :--- |",
            *sha_rows,
            "",
            "## Quick Download (No Token Required)",
            "",
            "```python",
            "from huggingface_hub import snapshot_download",
            "",
            "# Download a single run (keeps normalizer.pt right beside *_object.ckpt)",
            "snapshot_download(",
            f'    repo_id="{repo_id}",',
            '    allow_patterns=["ckpts/fourroom/fourroom_hjepa_l2_soca96/seed42/**"],',
            '    local_dir="/path/to/hjepa_data",',
            ")",
            "```",
            "",
            "## Note on Evaluation Provenance",
            "",
            "- **Push-T:** All reported `eval_l2_pymunk730` scores use pinned `pymunk==7.3.0` and `torch==2.7.1+cu128` on the 50 fixed MPC planning tasks (`planner seed = model seed`).",
            "- **FourRoom:** Official `val`/`probing` splits are prefixes of the upstream collection seed (`3072`); all arms share identical official files and 50 planning tasks.",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload eval-ready socaJEPA checkpoints to Hugging Face.")
    parser.add_argument("--repo-id", required=True, help="Target HF model repo, e.g. Hanifanrn/socaJEPA")
    parser.add_argument("--ckpts-root", type=Path, default=Path("outputs/colab"))
    parser.add_argument("--only", nargs="+", default=None, help="Optional subset of model names to upload")
    parser.add_argument("--skip", nargs="+", default=sorted(DEFAULT_SKIP_MODELS))
    parser.add_argument("--private", action="store_true", help="Create repo as private (default: public)")
    parser.add_argument("--dry-run", action="store_true", help="List files and print README without uploading")
    args = parser.parse_args()

    only_set = set(args.only) if args.only else None
    skip_set = set(args.skip)
    runs = discover_runs(args.ckpts_root, skip_models=skip_set, only_models=only_set)
    if not runs:
        print("No matching checkpoints found.", file=sys.stderr)
        return 1

    total_mb = sum(r["total_bytes"] for r in runs) / 1e6
    total_files = sum(len(r["files"]) for r in runs)
    print(f"Found {len(runs)} run(s) ({total_files} files, {total_mb:.1f} MB) for {args.repo_id}:")
    for r in runs:
        print(f"  - {r['env']}/{r['model']}/seed{r['seed']} ({r['total_bytes'] / 1e6:.1f} MB, {len(r['files'])} files, SR={r['sr']})")

    card = build_model_card(args.repo_id, runs)
    if args.dry_run:
        print("\n--- Generated README.md preview ---\n")
        print(card)
        return 0

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        readme_path = Path(td) / "README.md"
        readme_path.write_text(card)
        ops = [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme_path))]
        for r in runs:
            for src, dst in r["files"]:
                ops.append(CommitOperationAdd(path_in_repo=dst, path_or_fileobj=str(src)))
        print(f"\nUploading {len(ops)} files ({total_mb:.1f} MB) in a single commit to {args.repo_id} ...")
        api.create_commit(
            repo_id=args.repo_id,
            repo_type="model",
            operations=ops,
            commit_message=f"Upload {len(runs)} socaJEPA checkpoints and update model card",
        )

    print(f"\nDone! Published at https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
