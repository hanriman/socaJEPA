import copy
import json
import logging
import os
import shutil
import threading
import torch
from pathlib import Path
from lightning.pytorch.callbacks import Callback
from omegaconf import OmegaConf


def resolve_model_checkpoint_path(run_name: str, cache_dir: str | None):
    """Resolve a run name/path to an on-disk *_object.ckpt path."""
    run_path = Path(run_name).expanduser()
    if run_path.suffix == '.ckpt':
        if run_path.exists():
            return run_path

        if not run_path.is_absolute():
            import stable_worldmodel as swm

            cached_path = Path(cache_dir or swm.data.utils.get_cache_dir(), run_name)
            if cached_path.exists():
                return cached_path

        raise FileNotFoundError(
            f'Checkpoint path does not exist: {run_path}. Launch pretraining first.'
        )

    if not run_path.exists():
        import stable_worldmodel as swm

        run_path = Path(cache_dir or swm.data.utils.get_cache_dir(), run_name)

    if run_path.is_dir():
        ckpt_files = list(run_path.glob('*_object.ckpt'))
        ckpt_files.sort(key=lambda x: x.stat().st_ctime, reverse=True)
        if not ckpt_files:
            raise FileNotFoundError(
                f'No *_object.ckpt found in directory: {run_path}'
            )
        return ckpt_files[0]

    path = Path(f'{run_path}_object.ckpt')
    if not path.exists():
        raise FileNotFoundError(
            f'Checkpoint path does not exist: {path}. Launch pretraining first.'
        )
    return path


def resolve_checkpoint_config_path(
    ckpt_path: str | Path,
    config_path: str | Path | None = None,
) -> Path:
    """Resolve the training config associated with a model checkpoint."""
    path = (
        Path(config_path).expanduser()
        if config_path is not None
        else Path(ckpt_path).expanduser().parent / "config.yaml"
    )
    if not path.exists():
        raise FileNotFoundError(f"Training config not found: {path}")
    return path


def load_training_config_for_checkpoint(
    ckpt_path: str | Path,
    config_path: str | Path | None = None,
):
    return OmegaConf.load(resolve_checkpoint_config_path(ckpt_path, config_path))


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------


class DebugArtifactCleanupCallback(Callback):
    """Delete environment dump artifacts as soon as they appear."""

    def __init__(self, enabled, run_dir, poll_interval=0.1):
        super().__init__()
        self.enabled = enabled
        self.run_dir = Path(run_dir)
        self.poll_interval = poll_interval
        self._stop_event = threading.Event()
        self._thread = None

    def _cleanup_once(self):
        if not self.enabled:
            return

        candidate_dirs = {
            Path.cwd(),
            Path(__file__).resolve().parent,
            self.run_dir,
        }

        patterns = (
            "environment.json",
            "environment_v*.json",
            "requirements_frozen.txt",
            "requirements_frozen_v*.txt",
        )

        for directory in candidate_dirs:
            if not directory.exists():
                continue
            for pattern in patterns:
                for artifact_path in directory.glob(pattern):
                    if artifact_path.exists():
                        artifact_path.unlink()
                        logging.info(f"Removed debug artifact: {artifact_path}")

    def _watch_loop(self):
        while not self._stop_event.is_set():
            self._cleanup_once()
            self._stop_event.wait(self.poll_interval)

    def setup(self, trainer, pl_module, stage):
        if not self.enabled or stage != "fit":
            return
        self._cleanup_once()
        self._thread = threading.Thread(
            target=self._watch_loop,
            name="debug-artifact-cleaner",
            daemon=True,
        )
        self._thread.start()

    def teardown(self, trainer, pl_module, stage):
        if self._thread is None:
            return
        self._stop_event.set()
        self._thread.join(timeout=2)
        self._cleanup_once()

    def on_exception(self, trainer, pl_module, exception):
        self._cleanup_once()


def _revert_sync_batchnorm(module: torch.nn.Module) -> torch.nn.Module:
    """Return a CPU copy with any ``SyncBatchNorm`` converted to portable ``BatchNorm1d``."""
    has_sync = any(isinstance(m, torch.nn.SyncBatchNorm) for m in module.modules())
    if not has_sync:
        return module

    cloned = copy.deepcopy(module).cpu()

    def _replace(parent: torch.nn.Module) -> None:
        for name, child in list(parent.named_children()):
            if isinstance(child, torch.nn.SyncBatchNorm):
                bn = torch.nn.BatchNorm1d(
                    num_features=child.num_features,
                    eps=child.eps,
                    momentum=child.momentum,
                    affine=child.affine,
                    track_running_stats=child.track_running_stats,
                )
                with torch.no_grad():
                    if child.affine:
                        bn.weight.copy_(child.weight.detach().cpu())
                        bn.bias.copy_(child.bias.detach().cpu())
                    if child.track_running_stats:
                        bn.running_mean.copy_(child.running_mean.detach().cpu())
                        bn.running_var.copy_(child.running_var.detach().cpu())
                        bn.num_batches_tracked.copy_(child.num_batches_tracked.detach().cpu())
                bn.train(child.training)
                setattr(parent, name, bn)
            else:
                _replace(child)

    _replace(cloned)
    return cloned


def _atomic_copy_file(src: Path, dst: Path) -> None:
    """Copy ``src`` to ``dst`` atomically via a temporary sibling file."""
    dst = Path(dst)
    if src.resolve() == dst.resolve():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


class ModelObjectCallBack(Callback):
    """Save the model object periodically and when training finishes."""

    def __init__(self, dirpath, filename='model_object', epoch_interval=1, mirror_dirpath=None):
        super().__init__()
        self.dirpath, self.filename, self.epoch_interval = (
            Path(dirpath),
            filename,
            epoch_interval,
        )
        self.mirror_dirpath = Path(mirror_dirpath) if mirror_dirpath else None
        self._saved_final = False

    def _save_final(self, trainer, pl_module):
        if self._saved_final or not trainer.is_global_zero:
            return
        path = self.dirpath / f'{self.filename}_object.ckpt'
        torch.save(_revert_sync_batchnorm(pl_module.model), path)
        if self.mirror_dirpath is not None:
            _atomic_copy_file(path, self.mirror_dirpath / path.name)
        self._saved_final = True
        logging.info(f'Saved final world model to {path}')

    def on_train_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        epoch = trainer.current_epoch + 1
        if epoch % self.epoch_interval == 0:
            path = self.dirpath / f'{self.filename}_epoch_{epoch}_object.ckpt'
            torch.save(_revert_sync_batchnorm(pl_module.model), path)
            if self.mirror_dirpath is not None:
                _atomic_copy_file(path, self.mirror_dirpath / path.name)
            logging.info(f'Saved world model to {path}')
        if epoch == trainer.max_epochs:
            self._save_final(trainer, pl_module)

    def on_train_end(self, trainer, pl_module):
        self._save_final(trainer, pl_module)


def _batches_done(trainer) -> int:
    """Train batches processed so far in this run, restored from a resume checkpoint."""
    return int(trainer.fit_loop.epoch_loop.batch_progress.total.processed)


class ResumeCheckpoint(Callback):
    """Full training state (weights, optimizer, scheduler, loop counters) to `path`.

    Written atomically every `every_n` train batches and at every epoch end, so a preempted
    run resumes mid-epoch (`ResumableManager` in main_hjepa.py loads it). The dataloader is
    not fast-forwarded: the resumed epoch restarts its sample order.
    """

    def __init__(self, path: Path, every_n: int, mirror_path: Path | str | None = None):
        super().__init__()
        self.path, self.every_n = Path(path), int(every_n)
        self.mirror_path = Path(mirror_path) if mirror_path else None

    def _save(self, trainer) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        trainer.save_checkpoint(str(tmp))
        if trainer.is_global_zero:
            tmp.replace(self.path)
            if self.mirror_path is not None:
                _atomic_copy_file(self.path, self.mirror_path)
            logging.info(f"Resume checkpoint after train batch {_batches_done(trainer)} -> {self.path}")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if _batches_done(trainer) % self.every_n == 0:
            self._save(trainer)

    def on_train_epoch_end(self, trainer, pl_module):
        self._save(trainer)


class PlanningEvalCallback(Callback):
    """Run the planning eval at the end of training and, if `every_n_epochs` > 0, every
    `every_n_epochs` epochs; planner seed = model seed."""

    def __init__(
        self,
        *,
        enabled,
        eval_cfg,
        run_dir,
        seed,
        output_subdir="planning_eval",
        run_on_train_end=True,
        every_n_epochs=0,
    ):
        super().__init__()
        self.enabled = enabled
        self.eval_cfg = eval_cfg
        self.run_dir = Path(run_dir)
        self.seed = int(seed)
        self.output_subdir = output_subdir
        self.run_on_train_end = run_on_train_end
        self.every_n_epochs = int(every_n_epochs)
        self._last_eval_step = None

    @staticmethod
    def _set_planning_seed(cfg, seed):
        solver_cfg = cfg.solver
        if solver_cfg.get("solvers", None) is not None:
            for level_solver in solver_cfg.solvers.values():
                level_solver.seed = int(seed)
            return

        solver_cfg.seed = int(seed)

    def _log_metrics(self, trainer, metrics, step):
        logger = trainer.logger
        if logger is None:
            return

        prefix = f"planning_eval/{self.eval_cfg.config_name}"
        scalar_metrics = {}
        for key, value in metrics.items():
            if isinstance(value, bool):
                scalar_metrics[f"{prefix}/{key}"] = float(value)
            elif isinstance(value, (int, float)):
                scalar_metrics[f"{prefix}/{key}"] = value

        if scalar_metrics:
            logger.log_metrics(scalar_metrics, step=step)

    def _run_eval(self, trainer, pl_module, epoch):
        from planning_eval import load_eval_config, run_planning_eval

        cfg = load_eval_config(config_name=self.eval_cfg.config_name)
        cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
        overrides = self.eval_cfg.get("overrides", None)
        if overrides is not None:
            cfg = OmegaConf.merge(cfg, overrides)
        self._set_planning_seed(cfg, self.seed)

        module_states = [
            (module, module.training) for module in pl_module.model.modules()
        ]
        try:
            pl_module.model.eval()
            metrics = run_planning_eval(
                cfg,
                model=pl_module.model,
                results_dir=self.run_dir / self.output_subdir / f"epoch_{epoch:04d}",
            )
        finally:
            for module, was_training in module_states:
                module.train(was_training)

        self._log_metrics(trainer, metrics, trainer.global_step)

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        if not self.enabled or not self.every_n_epochs or epoch % self.every_n_epochs:
            return

        trainer.strategy.barrier("planning_eval_epoch_start")
        if trainer.is_global_zero:
            self._run_eval(trainer, pl_module, epoch)
        trainer.strategy.barrier("planning_eval_epoch_end")
        self._last_eval_step = trainer.global_step

    def on_train_end(self, trainer, pl_module):
        if not self.enabled or not self.run_on_train_end or trainer.global_step <= 0:
            return
        if self._last_eval_step == trainer.global_step:
            return

        trainer.strategy.barrier("planning_eval_final_start")
        if trainer.is_global_zero:
            self._run_eval(trainer, pl_module, trainer.current_epoch + 1)
        trainer.strategy.barrier("planning_eval_final_end")


RESUME_META_FILENAME = "resume_meta.json"
VALID_RESUME_MODES = ("fresh", "resume")


def is_global_zero_process() -> bool:
    """Return True iff the current process is rank 0 (single-GPU, Lightning DDP, or torchrun)."""
    for env_key in ("GLOBAL_RANK", "RANK", "LOCAL_RANK"):
        val = os.environ.get(env_key)
        if val is not None:
            return int(val) == 0
    return True


def _resolve_visual_encoder_cfg(cfg):
    """Return the visual encoder config node for both plain and FusionEncoder (AntMaze) configs."""
    enc = cfg.level1.encoder
    if "pixel_encoder" in enc and "encoder" in enc.pixel_encoder:
        return enc.pixel_encoder.encoder
    return enc


def build_run_fingerprint(cfg) -> dict:
    """Return canonical identity fields that must match when resuming a run."""
    vis_enc = _resolve_visual_encoder_cfg(cfg)
    coarse_idm = cfg.level1.get("coarse_idm", None)
    return {
        "env": str(cfg.env),
        "output_model_name": str(cfg.output_model_name),
        "seed": int(cfg.seed),
        "img_size": int(cfg.img_size),
        "patch_size": int(cfg.patch_size),
        "encoder_type": str(vis_enc.type),
        "encoder_mode": str(vis_enc.get("mode", "uniform")),
        "pos_mode": str(vis_enc.get("pos_mode", "sr_rope")),
        "readout_mode": str(vis_enc.get("readout_mode", "cls")),
        "ste_enabled": bool(vis_enc.get("ste_enabled", True)),
        "num_splits": int(vis_enc.get("num_splits", 0)),
        "num_rand_splits": int(vis_enc.get("num_rand_splits", 0)),
        "rand_split_seed": int(vis_enc.get("rand_split_seed", 0)),
        "coarse_idm_enabled": bool(coarse_idm.get("enabled", False)) if coarse_idm is not None else False,
        "coarse_idm_lambda_idm": float(coarse_idm.get("lambda_idm", 0.0)) if coarse_idm is not None else 0.0,
        "coarse_idm_lambda_gaze": float(coarse_idm.get("lambda_gaze", 0.0)) if coarse_idm is not None else 0.0,
        "batch_size": int(cfg.loader.batch_size),
        "devices": str(cfg.trainer.devices),
        "precision": str(cfg.trainer.precision),
        "use_proprio": bool(cfg.level1.wm.get("use_proprio", False)),
    }


def write_resume_metadata(run_dir: Path, cfg) -> Path:
    """Atomically persist run fingerprint & target max_epochs to ``resume_meta.json``."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    meta_path = run_dir / RESUME_META_FILENAME
    payload = {
        "fingerprint": build_run_fingerprint(cfg),
        "max_epochs": int(cfg.trainer.max_epochs),
    }
    tmp = meta_path.with_name(meta_path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(meta_path)
    return meta_path


def _find_existing_run_artifacts(run_dir: Path) -> list[Path]:
    """Return existing training/resume artifacts under ``run_dir`` (ignoring ``hydra/``)."""
    run_dir = Path(run_dir)
    if not run_dir.exists():
        return []
    found: list[Path] = []
    for candidate in (
        run_dir / "lightning_resume" / "last.ckpt",
        run_dir / RESUME_META_FILENAME,
    ):
        if candidate.is_file():
            found.append(candidate)
    spt_dir = run_dir / "spt"
    if spt_dir.is_dir():
        found.extend(sorted(p for p in spt_dir.rglob("metrics.csv") if p.is_file()))
    found.extend(sorted(p for p in run_dir.glob("*_object.ckpt") if p.is_file()))
    return found


def validate_run_resume_state(
    run_dir: Path,
    cfg,
    *,
    resume_mode: str,
    resume_file: Path | None = None,
    ckpt_root: Path | None = None,
    require_ckpt_root_target: Path | None = None,
    is_global_zero: bool = True,
) -> dict:
    """Fail-loud guardrail validating ``fresh`` vs. ``resume`` state before training or data download."""
    mode = str(resume_mode).strip().lower()
    if mode not in VALID_RESUME_MODES:
        raise ValueError(
            f"Invalid resume_mode={resume_mode!r}. Expected strictly one of {VALID_RESUME_MODES} (no 'auto' mode)."
        )

    if require_ckpt_root_target is not None:
        if ckpt_root is None:
            raise RuntimeError("ckpt_root must be provided when require_ckpt_root_target is set.")
        ckpt_root_p = Path(ckpt_root)
        target_p = Path(require_ckpt_root_target)
        if not ckpt_root_p.is_symlink() or ckpt_root_p.resolve() != target_p.resolve():
            raise RuntimeError(
                f"{ckpt_root_p} must be a symlink resolving to {target_p} so checkpoints persist to Google Drive."
            )

    run_dir = Path(run_dir)
    resume_path = Path(resume_file) if resume_file is not None else run_dir / "lightning_resume" / "last.ckpt"
    current_fp = build_run_fingerprint(cfg)
    max_epochs = int(cfg.trainer.max_epochs)

    if mode == "fresh":
        # In multi-GPU DDP (e.g. Kaggle T4 x2), rank 0 validates fresh state and writes
        # resume_meta.json / config.yaml before Lightning spawns worker ranks (> 0), which
        # re-enter main() and must not trip over the metadata rank 0 just wrote.
        existing = _find_existing_run_artifacts(run_dir) if is_global_zero else []
        if existing:
            listed = "\n  - ".join(str(p) for p in existing)
            raise FileExistsError(
                f"RESUME_MODE='fresh' refused to overwrite existing run artifacts in {run_dir}:\n"
                f"  - {listed}\n"
                "Set RESUME_MODE='resume' to continue this run, or archive/delete the prior run directory."
            )
        return {
            "mode": "fresh",
            "run_dir": str(run_dir),
            "fingerprint": current_fp,
            "max_epochs": max_epochs,
        }

    # mode == "resume"
    if not resume_path.is_file() or resume_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"RESUME_MODE='resume' requires an existing non-empty checkpoint at {resume_path}."
        )

    norm_path = run_dir / "normalizer.pt"
    if not norm_path.is_file():
        raise FileNotFoundError(
            f"Missing required normalizer artifact {norm_path} for RESUME_MODE='resume'."
        )

    meta_path = run_dir / RESUME_META_FILENAME
    cfg_path = run_dir / "config.yaml"
    saved_max_epochs = None
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        saved_fp = dict(meta["fingerprint"])
        saved_max_epochs = meta.get("max_epochs")
        # Backfill pos_mode/readout_mode and newer ablation keys for legacy resume_meta.json files.
        missing_keys = [k for k in current_fp if k not in saved_fp]
        if missing_keys:
            saved_cfg_fp = build_run_fingerprint(OmegaConf.load(cfg_path)) if cfg_path.is_file() else None
            for k in missing_keys:
                if saved_cfg_fp is not None:
                    saved_fp.setdefault(k, saved_cfg_fp[k])
                elif k == "pos_mode":
                    saved_fp.setdefault(k, "sr_rope")
                elif k == "readout_mode":
                    saved_fp.setdefault(k, "cls")
                else:
                    saved_fp.setdefault(k, current_fp[k])
    elif cfg_path.is_file():
        saved_cfg = OmegaConf.load(cfg_path)
        saved_fp = build_run_fingerprint(saved_cfg)
        saved_max_epochs = int(saved_cfg.trainer.max_epochs)
    else:
        raise FileNotFoundError(
            f"Missing {meta_path} (and fallback {cfg_path}) in {run_dir}; cannot verify resume provenance."
        )

    mismatches = [
        f"{k}: saved={saved_fp.get(k)!r} != current={current_fp.get(k)!r}"
        for k in current_fp
        if saved_fp.get(k) != current_fp.get(k)
    ]
    if mismatches:
        raise ValueError(
            f"Resume config fingerprint mismatch for {run_dir}:\n  " + "\n  ".join(mismatches)
        )

    try:
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise RuntimeError(f"Corrupt or unreadable resume checkpoint {resume_path}: {exc}") from exc

    required_keys = {"state_dict", "optimizer_states", "epoch", "global_step"}
    if not isinstance(ckpt, dict) or not required_keys.issubset(ckpt.keys()):
        raise RuntimeError(
            f"Invalid resume checkpoint {resume_path}: missing required keys {sorted(required_keys)}."
        )
    if not ckpt["state_dict"] or not ckpt["optimizer_states"]:
        raise RuntimeError(
            f"Invalid resume checkpoint {resume_path}: empty state_dict or optimizer_states."
        )

    ckpt_epoch = int(ckpt["epoch"])
    ckpt_step = int(ckpt["global_step"])
    final_obj = run_dir / f"{cfg.output_model_name}_object.ckpt"
    extending_epochs = saved_max_epochs is not None and max_epochs > int(saved_max_epochs)
    if ckpt_epoch >= max_epochs or (final_obj.is_file() and not extending_epochs):
        raise RuntimeError(
            f"Run already completed (epoch={ckpt_epoch}/{max_epochs}, final_obj_exists={final_obj.is_file()}). "
            "Run <env>_eval.ipynb instead (or increase MAX_EPOCHS)."
        )

    return {
        "mode": "resume",
        "run_dir": str(run_dir),
        "resume_file": str(resume_path),
        "ckpt_mb": round(resume_path.stat().st_size / (1024 * 1024), 2),
        "epoch": ckpt_epoch,
        "global_step": ckpt_step,
        "max_epochs": max_epochs,
        "fingerprint": current_fp,
    }
