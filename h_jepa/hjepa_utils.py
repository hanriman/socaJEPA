import torch
from torch.nn import functional as F


def _loss_components(loss_cfg):
    components = {name: loss_cfg[name] for name in ("embed", "pixel", "proprio") if name in loss_cfg}
    return components or {"embed": loss_cfg}


def _loss_term_enabled(component_cfg, name):
    if name == "pred" and name not in component_cfg:
        return True
    if name not in component_cfg:
        return False
    return bool(component_cfg[name].get("enabled", False))


def _loss_term_weight(component_cfg, name):
    if name == "pred" and name not in component_cfg:
        return 1.0
    return float(component_cfg[name].get("weight", 1.0))


def _component_key(component, level):
    if component == "embed":
        return f"embed_{level}"
    return f"{component}_embed_{level}"


def _component_loss_key(loss_name, component, level_suffix):
    if component == "embed":
        return f"{loss_name}_loss{level_suffix}"
    return f"{loss_name}_loss_{component}{level_suffix}"


def _sigreg_module_name(component, level):
    if component == "embed":
        return f"sigreg_level{level}"
    return f"sigreg_{component}_level{level}"


def _pred_component(pred, output, level, component):
    # Fusion-level predictions are [pixel | proprio] along the channel dim (2 for patch
    # tokens, last otherwise).
    if component == "embed":
        return pred
    pixel_embed = output[f"pixel_embed_{level}"]
    dim = 2 if pixel_embed.ndim >= 5 else -1
    pixel_size = pixel_embed.size(dim)
    if component == "pixel":
        return pred.narrow(dim, 0, pixel_size)
    return pred.narrow(dim, pixel_size, pred.size(dim) - pixel_size)


def hjepa_forward(self, batch, stage, cfg, *, normalize_batch):
    """Encode HJEPA inputs, predict next states, and compute per-level losses."""
    normalize_batch(batch)

    output = self.model.encode_hierarchical(batch)

    # Free raw pixel tensors immediately after encoding so they cannot linger on GPU
    # through Level-2 prediction, backward(), or Trainer step outputs.
    for container in (batch, output):
        for k in list(container.keys()):
            if k == "pixels" or k.startswith("pixels_level"):
                container.pop(k, None)

    total_loss = None
    for level in range(1, int(cfg.num_levels) + 1):
        level_suffix = f"_level{level}"
        level_cfg = cfg[f"level{level}"]
        history_size = int(level_cfg.wm.history_size)
        rollout_n = int(level_cfg.wm.get("rollout_n", 1))
        rollout_loss_weight = float(level_cfg.wm.get("rollout_loss_weight", 1.0))
        jepa = self.model.get_level(level)
        emb = output[f"embed_{level}"]
        act_emb = output[f"action_{level}"]

        nsteps = level_cfg.wm.get("nsteps", None)
        if nsteps is not None:
            pred_passes = jepa.parallel_unroll(emb, act_emb, int(nsteps))
            pred_emb = pred_passes.mean(dim=0)[:, 1:]
            tgt_emb = emb[:, 1:]
        elif rollout_n == 1:
            teacher_pred = jepa.predict(emb[:, :history_size], act_emb[:, :history_size])
            pred_emb = teacher_pred
            tgt_emb = emb[:, 1 : history_size + 1]
        else:
            teacher_pred = jepa.predict(emb[:, :history_size], act_emb[:, :history_size])
            rollout = emb[:, :history_size]
            for step in range(rollout_n):
                pred_step = jepa.predict(
                    rollout[:, -history_size:], act_emb[:, step : step + history_size]
                )[:, -1:]
                rollout = torch.cat([rollout, pred_step], dim=1)
            pred_emb = rollout[:, history_size:]
            tgt_emb = emb[:, history_size : history_size + rollout_n]

        with torch.no_grad():
            output[f"mse_loss{level_suffix}"] = F.mse_loss(pred_emb, tgt_emb)
            output[f"l1_loss{level_suffix}"] = F.smooth_l1_loss(pred_emb, tgt_emb)
            output[f"dim_mean_loss{level_suffix}"] = tgt_emb.mean()
            output[f"dim_std_loss{level_suffix}"] = tgt_emb.std()
            output[f"dim_min_loss{level_suffix}"] = tgt_emb.min()
            output[f"dim_max_loss{level_suffix}"] = tgt_emb.max()

        level_loss = None
        for component, component_cfg in _loss_components(level_cfg.loss).items():
            component_emb = output[_component_key(component, level)]
            component_loss = None
            tgt_component = (
                component_emb.detach() if level_cfg.wm.get("detach_pred_target") else component_emb
            )

            if _loss_term_enabled(component_cfg, "pred") and nsteps is not None:
                # Position 0 is the re-injected ground truth: score frames 1..T only, as teacher forcing.
                pred_component = _pred_component(pred_passes, output, level, component)[:, :, 1:]
                pred_loss = F.mse_loss(pred_component, tgt_component[:, 1:].unsqueeze(0).expand_as(pred_component))
                output[_component_loss_key("pred", component, level_suffix)] = pred_loss
                component_loss = _loss_term_weight(component_cfg, "pred") * pred_loss
            elif _loss_term_enabled(component_cfg, "pred"):
                teacher_forcing_loss = F.mse_loss(
                    _pred_component(teacher_pred, output, level, component),
                    tgt_component[:, 1 : history_size + 1],
                )
                output[_component_loss_key("teacher_forcing", component, level_suffix)] = (
                    teacher_forcing_loss
                )
                if rollout_n == 1:
                    pred_loss = teacher_forcing_loss
                else:
                    rollout_loss = F.mse_loss(
                        _pred_component(pred_emb, output, level, component),
                        tgt_component[:, history_size : history_size + rollout_n],
                    )
                    output[_component_loss_key("rollout", component, level_suffix)] = rollout_loss
                    if history_size > 1:
                        pred_loss = teacher_forcing_loss + rollout_loss_weight * rollout_loss
                    else:
                        pred_loss = rollout_loss_weight * rollout_loss
                output[_component_loss_key("pred", component, level_suffix)] = pred_loss
                component_loss = _loss_term_weight(component_cfg, "pred") * pred_loss

            if _loss_term_enabled(component_cfg, "sigreg"):
                sigreg = getattr(self, _sigreg_module_name(component, level))
                sigreg_loss = sigreg(component_emb.flatten(2).transpose(0, 1))
                output[_component_loss_key("sigreg", component, level_suffix)] = sigreg_loss
                weighted_sigreg_loss = _loss_term_weight(component_cfg, "sigreg") * sigreg_loss
                component_loss = (
                    weighted_sigreg_loss
                    if component_loss is None
                    else component_loss + weighted_sigreg_loss
                )

            if component_loss is None:
                continue
            output[f"{component}_loss{level_suffix}"] = component_loss
            level_loss = component_loss if level_loss is None else level_loss + component_loss

        raw_action_sigreg = level_cfg.get("action_sigreg_coeff", 0.0)
        action_sigreg_coeff = 0.0 if raw_action_sigreg is None else float(raw_action_sigreg)
        if action_sigreg_coeff > 0:
            action_sigreg_loss = getattr(self, _sigreg_module_name("action", level))(
                act_emb[:, : emb.size(1) - 1].transpose(0, 1)
            )
            output[_component_loss_key("sigreg", "action", level_suffix)] = action_sigreg_loss
            level_loss = level_loss + action_sigreg_coeff * action_sigreg_loss

        raw_idm_coeff = level_cfg.get("idm_coeff", 0.0)
        idm_coeff = 0.0 if raw_idm_coeff is None else float(raw_idm_coeff)
        if idm_coeff > 0:
            idm_loss = jepa.idm_loss_fn(emb, act_emb)
            output[f"idm_loss{level_suffix}"] = idm_loss
            level_loss = level_loss + idm_coeff * idm_loss

        if level == 1 and getattr(jepa, "coarse_idm", None) is not None:
            cidm_cfg = level_cfg.get("coarse_idm", {})
            lambda_idm = float(cidm_cfg.get("lambda_idm", 0.0))
            lambda_gaze = float(cidm_cfg.get("lambda_gaze", 0.0))
            if "scout_feats_1" in output and "gaze_logits_1" in output and "action_level1" in output:
                cidm_out = jepa.coarse_idm(
                    output["scout_feats_1"],
                    output["gaze_logits_1"],
                    output["action_level1"],
                )
                output["coarse_idm_loss_level1"] = cidm_out["idm_loss"]
                output["gaze_kl_loss_level1"] = cidm_out["gaze_kl_loss"]
                output["idm_entropy_level1"] = cidm_out["idm_entropy"]
                output["gaze_entropy_level1"] = cidm_out["gaze_entropy"]
                output["idm_max_weight_level1"] = cidm_out["idm_max_weight"]
                if "motion_scale" in cidm_out:
                    output["idm_motion_scale_level1"] = cidm_out["motion_scale"]
                if "gaze_conf_eff_frac" in cidm_out:
                    output["gaze_conf_eff_frac_level1"] = cidm_out["gaze_conf_eff_frac"]
                if lambda_idm > 0:
                    level_loss = level_loss + lambda_idm * cidm_out["idm_loss"]
                if lambda_gaze > 0:
                    level_loss = level_loss + lambda_gaze * cidm_out["gaze_kl_loss"]

        if level_loss is None:
            continue
        output[f"loss{level_suffix}"] = level_loss
        is_non_finite = int(not torch.isfinite(level_loss).item())
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            flag = torch.tensor(is_non_finite, device=level_loss.device, dtype=torch.int32)
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
            is_non_finite = int(flag.item())
        if is_non_finite:
            raise ValueError(f"Non-finite loss encountered at level {level}!")
        total_loss = level_loss if total_loss is None else total_loss + level_loss

    output["loss"] = total_loss

    losses_dict = {
        f"{stage}/{k}": v.detach()
        for k, v in output.items()
        if "loss" in k
        or "entropy" in k
        or "idm_max_weight" in k
        or "idm_motion_scale" in k
        or "gaze_conf_eff_frac" in k
    }
    # Periodic read-only SADL representation health diagnostics (zero training cost).
    health_every = int(cfg.get("health_log_every", 200))
    step_idx = int(getattr(self, "global_step", 0))
    if (
        "pre_proj_1" in output
        and "embed_1" in output
        and (stage in ("val", "validate") or (health_every > 0 and step_idx % health_every == 0))
    ):
        from models.socajepa.diagnostics import (
            compute_effective_rank,
            compute_representation_health,
        )

        z_pixel = output.get("pixel_embed_1", output["embed_1"])
        health = compute_representation_health(output["pre_proj_1"], z_pixel)
        for hk in ("erank_h", "erank_z", "f_h", "cos_h", "cos_z"):
            losses_dict[f"{stage}/health/{hk}"] = torch.tensor(
                health[hk], device=z_pixel.device, dtype=torch.float32
            )
        if "pixel_embed_1" in output:
            losses_dict[f"{stage}/health/erank_z_fused"] = torch.tensor(
                compute_effective_rank(output["embed_1"]),
                device=output["embed_1"].device,
                dtype=torch.float32,
            )

    self.log_dict(losses_dict, on_step=True, sync_dist=True)

    return output


def create_world_model(cfg):
    from loss import InverseDynamicsLoss, InverseDynamicsModel, SIGReg
    from models.encoders.build_encoder import build_encoder
    from models.encoders.seq_encoder import SequenceEncoder, SequenceMLPEncoder
    from models.hjepa import HJEPA
    from models.jepa import FusionEncoder, JEPA, ProjectedEncoder, ProjectedPredictor
    from models.module import Embedder, build_projector
    from models.predictors.predictors import ARPredictor, CausalTransformerPredictor

    jepas = []
    embed_dims = {}
    pixel_embed_dims = {}
    proprio_embed_dims = {}

    for level in range(1, int(cfg.num_levels) + 1):
        level_cfg = cfg[f"level{level}"]
        target_length = int(level_cfg.wm.history_size) + int(level_cfg.wm.get("rollout_n", 1))
        encoder_cfg = dict(level_cfg.encoder)
        encoder_projector_cfg = encoder_cfg.pop("projector")

        if level_cfg.wm.get("use_proprio", False):
            pixel_spec = encoder_cfg.pop("pixel_encoder")
            proprio_spec = encoder_cfg.pop("proprio_encoder")

            pixel_base_encoder, hidden_dim = build_encoder(
                dict(pixel_spec["encoder"]),
                default_patch_size=cfg.patch_size,
                default_image_size=cfg.img_size,
            )
            pixel_output_dim = int(pixel_spec["projector"].get("output_dim", hidden_dim))
            pixel_encoder = ProjectedEncoder(
                pixel_base_encoder,
                build_projector(
                    pixel_spec["projector"],
                    input_dim=hidden_dim,
                    output_dim=pixel_output_dim,
                ),
            )

            proprio_encoder_cfg = dict(proprio_spec["encoder"])
            proprio_encoder_cfg.setdefault("input_dim", int(level_cfg.wm.proprio_dim))
            proprio_encoder_cfg.setdefault("output_dim", int(level_cfg.wm.proprio_emb_dim))
            proprio_base_encoder, proprio_hidden_dim = build_encoder(
                proprio_encoder_cfg,
                default_patch_size=cfg.patch_size,
                default_image_size=cfg.img_size,
            )
            proprio_output_dim = int(
                proprio_spec["projector"].get("output_dim", proprio_encoder_cfg["output_dim"])
            )
            proprio_encoder = ProjectedEncoder(
                proprio_base_encoder,
                build_projector(
                    proprio_spec["projector"],
                    input_dim=proprio_hidden_dim,
                    output_dim=proprio_output_dim,
                ),
            )

            hidden_dim = int(hidden_dim)
            embed_dim = int(level_cfg.wm.get("embed_dim", hidden_dim))
            pixel_embed_dims[level] = pixel_output_dim
            proprio_embed_dims[level] = proprio_output_dim
            encoder = FusionEncoder(
                pixel_encoder=pixel_encoder,
                proprio_encoder=proprio_encoder,
                projector=build_projector(
                    encoder_projector_cfg,
                    input_dim=pixel_output_dim + proprio_output_dim,
                    output_dim=embed_dim,
                ),
                proprio_key="proprio" if level == 1 else "proprio_input",
            )
        else:
            base_encoder, hidden_dim = build_encoder(
                encoder_cfg,
                default_patch_size=cfg.patch_size,
                default_image_size=cfg.img_size,
            )
            embed_dim = int(level_cfg.wm.get("embed_dim", hidden_dim))
            encoder = ProjectedEncoder(
                base_encoder,
                build_projector(
                    encoder_projector_cfg,
                    input_dim=hidden_dim,
                    output_dim=embed_dim,
                ),
            )
        embed_dims[level] = embed_dim

        predictor_cfg = dict(level_cfg.predictor)
        if predictor_cfg.pop("type", None) == "causal_transformer":
            predictor = CausalTransformerPredictor(input_dim=embed_dim, **predictor_cfg)
        else:
            predictor_projector_cfg = predictor_cfg.pop("projector")
            predictor = ProjectedPredictor(
                ARPredictor(
                    num_frames=level_cfg.wm.history_size,
                    input_dim=embed_dim,
                    output_dim=hidden_dim,
                    **predictor_cfg,
                ),
                build_projector(
                    predictor_projector_cfg,
                    input_dim=hidden_dim,
                    output_dim=embed_dim,
                ),
            )

        action_encoder = None
        queue_size = 0
        if "action_encoder" in level_cfg:
            action_encoder_kwargs = dict(level_cfg.action_encoder)
            queue_size = int(action_encoder_kwargs.pop("queue_size", 0))
            if action_encoder_kwargs.pop("type", "sequence") == "mlp":
                action_encoder = SequenceMLPEncoder(
                    temporal_stride=int(level_cfg.get("stride", 1)), **action_encoder_kwargs
                )
            else:
                action_encoder = SequenceEncoder(**action_encoder_kwargs)

        action_embed_kwargs = dict(level_cfg.get("action_embed", {}))
        if action_embed_kwargs.pop("type", None) == "identity":
            action_embed = torch.nn.Identity()
        else:
            if level == 1:
                action_embed_kwargs["input_dim"] = (
                    cfg.data.dataset.level1.frameskip * cfg.level1.wm.action_dim
                )
            action_embed_kwargs["emb_dim"] = embed_dim
            action_embed = Embedder(**action_embed_kwargs)

        jepa = JEPA(
            encoder=encoder,
            predictor=predictor,
            action_embed=action_embed,
            action_encoder=action_encoder,
            level=level,
            action_queue_size=queue_size,
            temporal_stride=int(level_cfg.get("stride", 1)),
            temporal_window_size=int(level_cfg.get("window_size", 1)),
            target_length=target_length,
        )

        if float(level_cfg.get("idm_coeff", 0.0)) > 0:
            jepa.idm_loss_fn = InverseDynamicsLoss(
                InverseDynamicsModel(
                    state_dim=embed_dim,
                    hidden_dim=int(level_cfg.idm.hidden_dim),
                    action_dim=int(level_cfg.predictor.action_dim),
                )
            )

        if level == 1:
            cidm_cfg = level_cfg.get("coarse_idm", None)
            if cidm_cfg is not None and bool(cidm_cfg.get("enabled", False)):
                lambda_idm = float(cidm_cfg.get("lambda_idm", 0.0))
                lambda_gaze = float(cidm_cfg.get("lambda_gaze", 0.0))
                if lambda_gaze > 0 and lambda_idm <= 0:
                    raise ValueError(
                        "level1.coarse_idm requires lambda_idm > 0 when lambda_gaze > 0 "
                        "(H2 distills from H1 IDM; lambda_idm=0 leaves coarse_idm unused in DDP)."
                    )
                if lambda_idm > 0:
                    from models.socajepa import CoarseAttentionIDM

                    # Locate SocaViT scout_dim (handles both ProjectedEncoder and FusionEncoder).
                    enc_root = (
                        encoder.pixel_encoder.encoder
                        if hasattr(encoder, "pixel_encoder")
                        else encoder.encoder
                    )
                    scout_dim = int(getattr(getattr(enc_root, "config", None), "scout_dim", 96))
                    l1_action_dim = int(cfg.data.dataset.level1.frameskip) * int(cfg.level1.wm.action_dim)
                    jepa.coarse_idm = CoarseAttentionIDM(
                        scout_dim=scout_dim,
                        action_dim=l1_action_dim,
                        score_hidden_dim=int(cidm_cfg.get("score_hidden_dim", 128)),
                        act_hidden_dim=int(cidm_cfg.get("act_hidden_dim", 192)),
                        init_motion_scale=float(cidm_cfg.get("init_motion_scale", 1.0)),
                        confidence_beta=float(cidm_cfg.get("confidence_beta", 1.0)),
                    )

        jepas.append(jepa)

    world_model = HJEPA(jepas=jepas)
    world_model.embed_dims = embed_dims
    world_model.pixel_embed_dims = pixel_embed_dims
    world_model.proprio_embed_dims = proprio_embed_dims

    losses = {}
    for level in range(1, int(cfg.num_levels) + 1):
        level_cfg = cfg[f"level{level}"]
        for component, component_cfg in _loss_components(level_cfg.loss).items():
            if not _loss_term_enabled(component_cfg, "sigreg"):
                continue
            sigreg_cfg = component_cfg.sigreg
            sigreg_kwargs = {
                k: v for k, v in sigreg_cfg.items() if k not in {"enabled", "weight"}
            }
            losses[_sigreg_module_name(component, level)] = SIGReg(**sigreg_kwargs)
        if float(level_cfg.get("action_sigreg_coeff", 0.0)) > 0:
            losses[_sigreg_module_name("action", level)] = SIGReg()

    return world_model, losses


def split_level1_soca_gaze_params(level1_module):
    """Split Level-1 trainable parameters into (world_model_params, soca_gaze_params).

    Isolating decoupled socaJEPA localization modules (``scout``, ``gaze_head``,
    ``coarse_idm``) into their own optimizer param group prevents large ``SIGReg``
    / ``L2`` world-model global gradient clipping from crushing H1/H2/H3 gradients
    and allows a dedicated ``soca_gaze_lr``.
    """
    from models.socajepa import SocaViT

    gaze_ids: set[int] = set()
    for mod in level1_module.modules():
        if isinstance(mod, SocaViT):
            for sub in (mod.tokenizer.scout, mod.tokenizer.gaze_head):
                if sub is not None:
                    for p in sub.parameters():
                        if p.requires_grad:
                            gaze_ids.add(id(p))
            break
    coarse_idm = getattr(level1_module, "coarse_idm", None)
    if coarse_idm is not None:
        for p in coarse_idm.parameters():
            if p.requires_grad:
                gaze_ids.add(id(p))

    wm_params = []
    soca_gaze_params = []
    for p in level1_module.parameters():
        if not p.requires_grad:
            continue
        if id(p) in gaze_ids:
            soca_gaze_params.append(p)
        else:
            wm_params.append(p)
    return wm_params, soca_gaze_params


def clip_and_unscale_optimizer_gradients(
    optimizer,
    *,
    clip_val: float | None,
    scaler=None,
    per_level: bool = False,
) -> None:
    """Unscale raw optimizer grads at most once, then clip named param groups cleanly."""
    if clip_val is None or float(clip_val) <= 0:
        return
    if scaler is not None:
        raw_optimizer = getattr(
            optimizer, "optimizer", getattr(optimizer, "_optimizer", optimizer)
        )
        try:
            scaler.unscale_(raw_optimizer)
        except RuntimeError as exc:
            if "already been called" not in str(exc):
                raise
    max_norm = float(clip_val)
    if per_level:
        for group in optimizer.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if params:
                torch.nn.utils.clip_grad_norm_(params, max_norm)
    else:
        wm_params = [
            p
            for g in optimizer.param_groups
            if g.get("name") != "level1_soca_gaze"
            for p in g["params"]
            if p.grad is not None
        ]
        if wm_params:
            torch.nn.utils.clip_grad_norm_(wm_params, max_norm)
        gaze_params = [
            p
            for g in optimizer.param_groups
            if g.get("name") == "level1_soca_gaze"
            for p in g["params"]
            if p.grad is not None
        ]
        if gaze_params:
            torch.nn.utils.clip_grad_norm_(gaze_params, max_norm)


class GradClipMixin:
    """Mixin coordinating manual-optimization grad clipping with Lightning MixedPrecision.

    Under FP16 GradScaler (``16-mixed``), ``LightningModule.clip_gradients`` runs inside
    ``spt.Module.training_step`` *before* ``opt.step()``, while Lightning's
    ``MixedPrecision.optimizer_step`` unconditionally calls ``scaler.unscale_(raw_optimizer)``
    *inside* ``opt.step()`` prior to ``on_before_optimizer_step``. Unscaling inside
    ``clip_gradients`` triggers ``RuntimeError: unscale_() has already been called``;
    not unscaling clips FP16-scaled gradients (``65536 * g``) by ``1/scale``.
    Deferring clipping to ``on_before_optimizer_step`` when an active GradScaler is
    present ensures ``scaler.unscale_`` runs exactly once before unscaled clipping.
    """

    def _resolve_trainer_and_scaler(self):
        trainer = getattr(self, "_trainer", None)
        if trainer is None:
            try:
                trainer = getattr(self, "trainer", None)
            except RuntimeError:
                trainer = None
        if trainer is None:
            return None, None
        for obj in (
            trainer,
            getattr(trainer, "precision_plugin", None),
            getattr(getattr(trainer, "strategy", None), "precision_plugin", None),
        ):
            scaler = getattr(obj, "scaler", None)
            if scaler is not None:
                return trainer, scaler
        return trainer, None

    def _apply_group_or_super_clip(self, optimizer, clip_val, clip_algo) -> None:
        has_soca_gaze = any(g.get("name") == "level1_soca_gaze" for g in optimizer.param_groups)
        per_level = bool(getattr(self, "_train_cfg", {}).get("grad_clip_per_level", False))
        algo = None if clip_algo is None else str(clip_algo).lower()
        if not per_level and not has_soca_gaze and algo in (None, "norm"):
            clip_and_unscale_optimizer_gradients(
                optimizer, clip_val=clip_val, scaler=None, per_level=False
            )
            return
        if not per_level and not has_soca_gaze:
            super().clip_gradients(optimizer, clip_val, clip_algo)
            return
        clip_and_unscale_optimizer_gradients(
            optimizer, clip_val=clip_val, scaler=None, per_level=per_level
        )

    def clip_gradients(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        trainer, scaler = self._resolve_trainer_and_scaler()
        clip_val = getattr(trainer, "gradient_clip_val", None) if gradient_clip_val is None else gradient_clip_val
        raw_opt = getattr(optimizer, "optimizer", getattr(optimizer, "_optimizer", optimizer))
        pending = getattr(self, "_pending_grad_clips", None)
        if pending is None:
            pending = {}
            self._pending_grad_clips = pending
        pending.pop(id(raw_opt), None)
        if clip_val is None or float(clip_val) <= 0:
            return
        if scaler is not None and (not hasattr(scaler, "is_enabled") or scaler.is_enabled()):
            pending[id(raw_opt)] = (float(clip_val), gradient_clip_algorithm)
            return
        self._apply_group_or_super_clip(optimizer, float(clip_val), gradient_clip_algorithm)

    def on_before_optimizer_step(self, optimizer) -> None:
        super().on_before_optimizer_step(optimizer)
        pending = getattr(self, "_pending_grad_clips", None)
        if not pending:
            return
        raw_opt = getattr(optimizer, "optimizer", getattr(optimizer, "_optimizer", optimizer))
        spec = pending.pop(id(raw_opt), None)
        if spec is None:
            return
        clip_val, clip_algo = spec
        self._apply_group_or_super_clip(optimizer, clip_val, clip_algo)
