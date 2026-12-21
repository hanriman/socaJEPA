"""Single source of truth for strictly self-contained per-run Google Drive output paths.

Zero third-party dependencies (stdlib only) so both Colab notebook kernels
(Python 3.12+) and isolated venv scripts (Python 3.11) can import it directly.

Layout under ``drive_root`` (e.g. ``/content/drive/MyDrive/Document/research/socaJEPA``)::

    ckpts/<env>/<model_name>/seed<seed>/
        *_object.ckpt, lightning_resume/, resume_meta.json, spt/, hydra/, eval_l2*/
        outputs/                      # All per-run plots, profiles, X-ray JSONs, split overlays
            ood/                      # Per-run FourRoom RQ4 OOD evals, X-ray & curve
            diagnostics/              # Per-run deep probes, epoch sweeps (& single-arm summary)
    ckpts/<env>/_diagnostics/         # Only when pusht_diagnostics.ipynb aggregates multiple arms
"""

from __future__ import annotations

from pathlib import Path


def arch_suffix(pos_mode: str | None = None, readout_mode: str | None = None) -> str:
    """Return canonical non-colliding suffix for non-default ``pos_mode`` / ``readout_mode``."""
    parts: list[str] = []
    if pos_mode and str(pos_mode) != "sr_rope":
        parts.append(f"_{pos_mode}")
    if readout_mode and str(readout_mode) != "cls":
        parts.append(f"_{readout_mode}")
    return "".join(parts)


def get_run_dir(
    drive_root: str | Path,
    env: str,
    model_name: str,
    seed: int,
) -> Path:
    """Return ``<drive_root>/ckpts/<env>/<model_name>/seed<seed>``."""
    return Path(drive_root) / "ckpts" / str(env) / str(model_name) / f"seed{int(seed)}"


def get_run_outputs_dir(
    drive_root: str | Path,
    env: str,
    model_name: str,
    seed: int,
    *,
    create: bool = False,
) -> Path:
    """Return per-run outputs dir ``<run_dir>/outputs`` (ignored by resume guardrail)."""
    out = get_run_dir(drive_root, env, model_name, seed) / "outputs"
    if create:
        out.mkdir(parents=True, exist_ok=True)
    return out


def get_run_ood_dir(
    drive_root: str | Path,
    env: str,
    model_name: str,
    seed: int,
    *,
    create: bool = False,
) -> Path:
    """Return per-run OOD outputs dir ``<run_dir>/outputs/ood``."""
    out = get_run_outputs_dir(drive_root, env, model_name, seed, create=create) / "ood"
    if create:
        out.mkdir(parents=True, exist_ok=True)
    return out


def get_run_diagnostics_dir(
    drive_root: str | Path,
    env: str,
    model_name: str,
    seed: int,
    *,
    create: bool = False,
) -> Path:
    """Return per-run diagnostics dir ``<run_dir>/outputs/diagnostics``."""
    out = get_run_outputs_dir(drive_root, env, model_name, seed, create=create) / "diagnostics"
    if create:
        out.mkdir(parents=True, exist_ok=True)
    return out


def get_env_diagnostics_dir(
    drive_root: str | Path,
    env: str,
    *,
    create: bool = False,
) -> Path:
    """Return multi-arm diagnostics dir ``<drive_root>/ckpts/<env>/_diagnostics``."""
    out = Path(drive_root) / "ckpts" / str(env) / "_diagnostics"
    if create:
        out.mkdir(parents=True, exist_ok=True)
    return out


def get_profile_prefix(
    env: str,
    *,
    pos_mode: str | None = None,
    readout_mode: str | None = None,
    device_tag: str = "l4",
) -> str:
    """Return mode-scoped profile filename prefix (e.g. ``profile_pusht_l4_learned_quadtree``)."""
    return f"profile_{env}_{device_tag}{arch_suffix(pos_mode, readout_mode)}"


def resolve_existing_artifact(primary: str | Path, *legacy_fallbacks: str | Path) -> Path:
    """Return ``primary`` if present, else first existing legacy fallback, else ``primary``."""
    p = Path(primary)
    if p.is_file():
        return p
    for fb in legacy_fallbacks:
        fb_p = Path(fb)
        if fb_p.is_file():
            return fb_p
    return p
