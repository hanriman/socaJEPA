import os

os.environ['MUJOCO_GL'] = 'egl'

from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from loguru import logger as logging
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from hjepa_utils import (
    clip_and_unscale_optimizer_gradients,
    create_world_model,
    hjepa_forward,
    split_level1_soca_gaze_params,
)
from models.socajepa.callbacks import GpuVramAndThroughputCallback, SocaGazeGradNormCallback
from utils import (
    ModelObjectCallBack,
    DebugArtifactCleanupCallback,
    PlanningEvalCallback,
    ResumeCheckpoint,
    is_global_zero_process,
    validate_run_resume_state,
    write_resume_metadata,
)
from final_probing_decoding_eval import FinalProbingDecodingEvalCallback
from data import (
    Compose,
    build_normalizer_artifact,
    build_hdf5_dataset,
    get_column_normalizer,
    save_normalizer_artifact,
)

# uuid
import uuid
from datetime import datetime


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class GradClipModule(spt.Module):
    def clip_gradients(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        has_soca_gaze = any(g.get("name") == "level1_soca_gaze" for g in optimizer.param_groups)
        per_level = bool(self._train_cfg.get("grad_clip_per_level", False))
        if not per_level and not has_soca_gaze:
            return super().clip_gradients(optimizer, gradient_clip_val, gradient_clip_algorithm)
        if gradient_clip_val is None or float(gradient_clip_val) <= 0:
            return
        trainer = getattr(self, "_trainer", None)
        if trainer is None:
            try:
                trainer = getattr(self, "trainer", None)
            except RuntimeError:
                trainer = None
        scaler = getattr(trainer, "scaler", None)
        if scaler is None:
            scaler = getattr(getattr(trainer, "precision_plugin", None), "scaler", None)
        if scaler is None:
            scaler = getattr(
                getattr(getattr(trainer, "strategy", None), "precision_plugin", None),
                "scaler",
                None,
            )
        clip_and_unscale_optimizer_gradients(
            optimizer,
            clip_val=gradient_clip_val,
            scaler=scaler,
            per_level=per_level,
        )


class ResumableManager(spt.Manager):
    """spt.Manager enforcing explicit ``fresh`` vs. ``resume`` checkpoint loading."""

    def __init__(self, *args, resume_file: Path | None, resume_mode: str = "fresh", **kwargs):
        super().__init__(*args, **kwargs)
        self.resume_file = None if resume_file is None else Path(resume_file)
        self.resume_mode = str(resume_mode).strip().lower()

    def _resolve_load_path(self, run_dir):
        if self.resume_mode == "resume":
            if self.resume_file is None or not self.resume_file.is_file():
                raise FileNotFoundError(
                    f"RESUME_MODE='resume' requires checkpoint at {self.resume_file}."
                )
            logging.info(f"Resuming full training state from {self.resume_file}")
            return str(self.resume_file), False
        return (str(self.ckpt_path), self.weights_only) if self.ckpt_path else (None, None)


def _build_hjepa_optimizer_factory(model, cfg):
    optimizer_cfg = OmegaConf.to_container(cfg.optimizer, resolve=True)
    optimizer_cfg.pop("warmup_ratio", None)

    def optimizer_factory(params):
        param_groups = []
        for level in range(1, int(cfg.num_levels) + 1):
            level_mod = model.get_level(level)
            if level == 1:
                wm_params, soca_gaze_params = split_level1_soca_gaze_params(level_mod)
                param_groups.append(
                    {
                        "params": wm_params,
                        "lr": cfg.level1.lr,
                        "name": "level1",
                    }
                )
                if soca_gaze_params:
                    param_groups.append(
                        {
                            "params": soca_gaze_params,
                            "lr": float(cfg.level1.get("soca_gaze_lr", 1.0e-3)),
                            "name": "level1_soca_gaze",
                        }
                    )
            else:
                level_params = [
                    param for param in level_mod.parameters() if param.requires_grad
                ]
                param_groups.append(
                    {
                        "params": level_params,
                        "lr": cfg[f"level{level}"].lr,
                        "name": f"level{level}",
                    }
                )

        rows = [
            (group["name"], group["lr"], len(group["params"]))
            for group in param_groups
        ]
        logging.info(f"HJEPA optimizer parameter groups: {rows}")
        return spt.optim.create_optimizer(param_groups, optimizer_cfg)

    return optimizer_factory


def _configure_runtime_performance():
    torch.set_float32_matmul_precision("high")

    if not torch.cuda.is_available():
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def _normalize_uint8_images_on_device(batch):
    for key, value in list(batch.items()):
        if not key.startswith("pixels"):
            continue
        if not torch.is_tensor(value) or value.dtype != torch.uint8:
            continue
        if value.ndim < 4 or value.size(-3) != 3:
            raise ValueError(
                f"Expected uint8 pixel tensor '{key}' to have channel-first RGB "
                f"shape (..., 3, H, W), got {tuple(value.shape)}"
            )

        view_shape = [1] * value.ndim
        view_shape[-3] = 3
        mean = value.new_tensor(IMAGENET_MEAN, dtype=torch.float32).view(*view_shape)
        std = value.new_tensor(IMAGENET_STD, dtype=torch.float32).view(*view_shape)
        batch[key] = value.float().div_(255.0).sub_(mean).div_(std)


def _hjepa_training_forward(self, batch, stage, cfg):
    out = hjepa_forward(
        self,
        batch,
        stage,
        cfg,
        normalize_batch=_normalize_uint8_images_on_device,
    )
    # Return only the scalar loss so stable_pretraining/Lightning never retain
    # intermediate feature maps or step tensors across iterations.
    return {"loss": out["loss"]}


@hydra.main(version_base=None, config_path="config/train", config_name=None)
def run(cfg):
    #########################
    ##       dataset       ##
    #########################

    _configure_runtime_performance()

    cache_dir = os.environ.get("HJEPA_HOME", None)

    dataset_cfg = {k: v for k, v in cfg.data.dataset.items() if k != "val_name"}
    val_total_transitions = dataset_cfg.pop("val_total_transitions", None)
    val_name = cfg.data.dataset.get("val_name", None)
    train_dataset = build_hdf5_dataset(dataset_cfg, cache_dir=cache_dir)

    val_dataset_cfg = {
        k: v for k, v in dataset_cfg.items()
        if k not in ("total_transitions", "data_path")
    }
    val_dataset_cfg["name"] = val_name
    if val_total_transitions is not None:
        val_dataset_cfg["total_transitions"] = int(val_total_transitions)
    val_dataset = build_hdf5_dataset(val_dataset_cfg, cache_dir=cache_dir)

    # Stored images already match img_size; uint8 pixels are normalized on device.
    extra_transforms = [
        get_column_normalizer(train_dataset, col, col)
        for col in cfg.data.dataset.keys_to_load
        if not col.startswith("pixels")
    ]
    transform = Compose(*extra_transforms)
    train_dataset.transform = transform
    val_dataset.transform = transform

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_cfg = OmegaConf.to_container(cfg.loader, resolve=True)
    if int(train_cfg.get("num_workers", 0)) > 0:
        # Use spawn (never fork) so DataLoader workers never inherit a live CUDA
        # context or uncollected CUDA TensorImpls (which trigger SIGABRT in GC).
        train_cfg.setdefault("multiprocessing_context", "spawn")
    else:
        train_cfg.pop("persistent_workers", None)
        train_cfg.pop("prefetch_factor", None)
        train_cfg.pop("multiprocessing_context", None)
    train = DataLoader(
        train_dataset,
        **train_cfg,
        generator=rnd_gen,
    )
    val_cfg = OmegaConf.to_container(cfg.loader, resolve=True)
    val_cfg["shuffle"] = True
    val_cfg["drop_last"] = False
    # Never keep validation DataLoader workers alive during training.
    val_cfg["persistent_workers"] = False
    val_workers = min(int(val_cfg.get("num_workers", 0)), 2)
    val_cfg["num_workers"] = val_workers
    if val_workers > 0:
        val_cfg["multiprocessing_context"] = "spawn"
    else:
        val_cfg.pop("prefetch_factor", None)
        val_cfg.pop("multiprocessing_context", None)
    val = DataLoader(val_dataset, **val_cfg)

    ##############################
    ##       model / optim      ##
    ##############################

    normalizer_artifact = build_normalizer_artifact(cfg, train_dataset)
    world_model, losses = create_world_model(cfg)
    world_model.normalizer_artifact = normalizer_artifact
    models = {
        "model": world_model,
    }

    optimizers = {}
    hjepa_optimizer = _build_hjepa_optimizer_factory(world_model, cfg)
    scheduler = {"type": "LinearWarmupCosineAnnealingLR"}
    warmup_ratio = cfg.optimizer.get("warmup_ratio", None)
    if warmup_ratio is not None:
        def scheduler(optimizer, module):
            total_steps = int(module.trainer.estimated_stepping_batches)
            return spt.optim.create_scheduler(
                optimizer,
                {
                    "type": "LinearWarmupCosineAnnealingLR",
                    "warmup_steps": max(1, round(float(warmup_ratio) * total_steps)),
                    "max_steps": total_steps,
                },
                module,
            )

    for model_name in models.keys():
        optimizers[f"{model_name}_opt"] = {
            "modules": str(model_name),
            "optimizer": hjepa_optimizer,
            "scheduler": scheduler,
            "interval": "epoch",
        }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = GradClipModule(
        **models,
        **losses,
        forward=partial(_hjepa_training_forward, cfg=cfg),
        optim=optimizers,
    )
    world_model._train_cfg = cfg
    world_model._output_model_name = cfg.output_model_name

    ##########################
    ##       training       ##
    ##########################

    # run_id = cfg.get("subdir") or ""

    # use rand_str to ensure unique run_dir for each run if subdir is not specified in cfg.
    rand_str = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
    run_id = cfg.get("subdir") or rand_str

    ckpt_root = Path(os.getenv("HJEPA_HOME", str(swm.data.utils.get_cache_dir()))) / "ckpts"
    run_dir = ckpt_root / run_id
    spt.set(cache_dir=str(run_dir / "spt"))
    logging.info(f"🫆🫆🫆 Run ID: {run_id} 🫆🫆🫆")

    logger = None
    if cfg.wandb.enabled and not cfg.get("quick_debug", False):
        from lightning.pytorch.loggers import WandbLogger
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))
    else:
        # Without an explicit logger, Lightning defaults the CSVLogger to the cwd,
        # so concurrent jobs sharing one snapshot dir all write the same
        # lightning_logs/version_0/metrics.csv and corrupt each other's header
        # rewrites. Root it at the per-run run_dir instead.
        from lightning.pytorch.loggers import CSVLogger
        logger = CSVLogger(save_dir=str(run_dir), name="lightning_logs")

    resume_file = run_dir / "lightning_resume" / "last.ckpt"
    resume_mode = str(cfg.get("resume_mode", "fresh"))
    is_rank_zero = is_global_zero_process()
    guard_info = validate_run_resume_state(
        run_dir,
        cfg,
        resume_mode=resume_mode,
        resume_file=resume_file,
        is_global_zero=is_rank_zero,
    )
    if is_rank_zero:
        if guard_info["mode"] == "resume":
            logging.info(
                f"RESUMING {cfg.output_model_name} (seed={cfg.seed}) from epoch={guard_info['epoch']}, "
                f"global_step={guard_info['global_step']} -> {resume_file}"
            )
        else:
            logging.info(f"STARTING FRESH {cfg.output_model_name} (seed={cfg.seed}) -> {run_dir}")

        run_dir.mkdir(parents=True, exist_ok=True)
        with open(run_dir / "config.yaml", "w") as f:
            OmegaConf.save(cfg, f)
        write_resume_metadata(run_dir, cfg)
        norm_file = run_dir / "normalizer.pt"
        if guard_info["mode"] == "fresh" or not norm_file.is_file():
            normalizer_path = save_normalizer_artifact(normalizer_artifact, run_dir)
            logging.info(f"Saved training normalizer artifact to {normalizer_path}")
        else:
            logging.info(f"Preserving existing training normalizer artifact at {norm_file}")

    lr_callback = pl.pytorch.callbacks.LearningRateMonitor(logging_interval="step")
    raw_mirror_dir = cfg.get("resume_mirror_dir", None)
    mirror_dir = Path(str(raw_mirror_dir)).expanduser() if raw_mirror_dir else None
    object_dump_callback = ModelObjectCallBack(
        dirpath=run_dir,
        filename=cfg.output_model_name,
        epoch_interval=int(cfg.save_every_n_epochs),
        mirror_dirpath=mirror_dir,
    )
    debug_cleanup_callback = DebugArtifactCleanupCallback(
        enabled=bool(cfg.get("quick_debug", False)),
        run_dir=run_dir,
    )
    _pe = cfg.planning_eval
    planning_eval_callback = PlanningEvalCallback(
        enabled=bool(_pe.enabled),
        eval_cfg=_pe,
        run_dir=run_dir,
        seed=cfg.seed,
        output_subdir=_pe.output_subdir,
        run_on_train_end=bool(_pe.run_on_train_end),
        every_n_epochs=int(_pe.every_n_epochs),
    )
    final_probing_decoding_eval_cfg = cfg.final_probing_decoding_eval
    final_probing_decoding_eval_callback = FinalProbingDecodingEvalCallback(
        eval_cfg=final_probing_decoding_eval_cfg,
        run_dir=run_dir,
        output_subdir=final_probing_decoding_eval_cfg.get(
            "output_subdir",
            "final_probing_decoding_eval",
        ),
    )

    resume_mirror_file = mirror_dir / "lightning_resume" / "last.ckpt" if mirror_dir else None
    resume_every = cfg.get("resume_every_n_steps", 2000)
    resume_callbacks = (
        [ResumeCheckpoint(resume_file, resume_every, mirror_path=resume_mirror_file)]
        if resume_every
        else []
    )
    spt.set(requeue_checkpoint=not resume_every)  # lightning_resume/ already holds the full state

    trainer_kwargs = OmegaConf.to_container(cfg.trainer, resolve=True)
    # Default sync_batchnorm=True on multi-GPU DDP so BatchNorm1d projectors match single-GPU stats.
    if trainer_kwargs.get("sync_batchnorm") is None:
        n_devs = trainer_kwargs.get("devices", "auto")
        multi_gpu = (
            (isinstance(n_devs, int) and n_devs > 1)
            or (isinstance(n_devs, list) and len(n_devs) > 1)
            or (n_devs == "auto" and torch.cuda.device_count() > 1)
        )
        trainer_kwargs["sync_batchnorm"] = bool(multi_gpu)
    # Drop null optional Trainer kwargs (e.g. limit_train_batches/limit_val_batches) so Lightning uses defaults.
    trainer_kwargs = {k: v for k, v in trainer_kwargs.items() if v is not None}

    trainer = pl.Trainer(
        **trainer_kwargs,
        callbacks=[
        *resume_callbacks,
        debug_cleanup_callback,
        object_dump_callback,
        planning_eval_callback,
        final_probing_decoding_eval_callback,
        lr_callback,
        SocaGazeGradNormCallback(),
        GpuVramAndThroughputCallback(run_dir=run_dir, log_every_n_steps=50),
        ],
        logger=logger,
        enable_checkpointing=False,
    )

    manager_ckpt_path = run_dir / f"{cfg.output_model_name}_weights.ckpt"
    if cfg.get("quick_debug", False) or not manager_ckpt_path.exists():
        manager_ckpt_path = None

    manager = ResumableManager(
        resume_file=resume_file if (resume_every and resume_mode == "resume") else None,
        resume_mode=resume_mode,
        trainer=trainer,
        module=world_model,
        data=data_module,
        seed=cfg.seed,
        ckpt_path=manager_ckpt_path,
    )

    manager()
    return


if __name__ == "__main__":
    run()
