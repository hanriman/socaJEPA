"""Train-only H1 Coarse Attention-Pooled IDM and H2 Single-Frame Gaze KL Distillation.

Implements Section 3 (H1 & H2) of docs/spec.md strictly in float32 (AMP autocast disabled):
- H1: Scores each coarse cell on consecutive scout maps (F_t, F_{t+1}), pools with
  w_t^IDM = softmax(s_t), and regresses Level-1 action a_t via MSE.
- H2: Distills sg(w_t^IDM) into the single-frame gaze distribution w_hat_t = softmax(l_t)
  via KL divergence D_KL(sg(w_t^IDM) || w_hat_t).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from loss import disable_autocast, init_module_weights


class CoarseAttentionIDM(nn.Module):
    """Coarse cell-level attention-pooled Inverse Dynamics Model + Gaze KL bridge.

    Scores each coarse cell from temporal-change features ``[delta, |delta|]`` (where
    ``delta = F_{t+1} - F_t``) without a leading LayerNorm that would erase the magnitude
    gap between static walls (``delta ≈ 0``) and moving entities (``delta != 0``), plus a
    learnable ``motion_scale * rel_motion`` prior where ``rel_motion`` is the per-frame
    z-score of ``rms(delta)`` across the 64 coarse cells (clamped to ``[-4, 8]``, safely
    zero on motionless frames). This breaks the 64-way softmax dilution barrier (~ln 63 =
    4.14 nats) so ``w_t^IDM`` focuses on moving entities from step 0, allowing ``act_mlp``
    to rapidly amplify ego-controllable entities and suppress uncontrollable distractors.
    """

    def __init__(
        self,
        scout_dim: int = 96,
        action_dim: int = 10,
        score_hidden_dim: int = 128,
        act_hidden_dim: int = 192,
        init_motion_scale: float = 1.0,
        confidence_beta: float = 1.0,
    ):
        super().__init__()
        pair_dim = int(scout_dim) * 2
        self.scout_dim = int(scout_dim)
        self.action_dim = int(action_dim)
        self.confidence_beta = float(confidence_beta)

        # No leading LayerNorm: preserve static (delta ≈ 0) vs. moving (delta != 0) scale.
        self.score_mlp = nn.Sequential(
            nn.Linear(pair_dim, score_hidden_dim),
            nn.GELU(),
            nn.Linear(score_hidden_dim, 1),
        )
        self.motion_scale = nn.Parameter(torch.tensor(float(init_motion_scale), dtype=torch.float32))
        self.act_mlp = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, act_hidden_dim),
            nn.GELU(),
            nn.Linear(act_hidden_dim, act_hidden_dim),
            nn.GELU(),
            nn.Linear(act_hidden_dim, self.action_dim),
        )
        self.apply(init_module_weights)
        # Keep initial learned score delta mild so the relative-motion prior breaks static-wall symmetry.
        nn.init.normal_(self.score_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.score_mlp[-1].bias)

    def forward(
        self,
        scout_feats: Tensor,
        gaze_logits: Tensor,
        actions: Tensor,
    ) -> dict[str, Tensor]:
        """Compute H1 IDM MSE loss and H2 single-frame gaze KL loss.

        Args:
            scout_feats: ``(B, T, 64, scout_dim)`` consecutive Level-1 coarse scout maps.
            gaze_logits: ``(B, T, 64)`` single-frame gaze head logits aligned with ``scout_feats``.
            actions: ``(B, T, action_dim)`` or ``(B, T-1, action_dim)`` Level-1 actions.

        Returns:
            Dict with ``idm_loss``, ``gaze_kl_loss``, ``w_idm``, and entropy diagnostics.
        """
        if scout_feats.ndim != 4:
            raise ValueError(
                f"Expected scout_feats of shape (B, T, C, D), got {tuple(scout_feats.shape)}"
            )
        if gaze_logits.ndim != 3:
            raise ValueError(
                f"Expected gaze_logits of shape (B, T, C), got {tuple(gaze_logits.shape)}"
            )
        B, T, C, D = scout_feats.shape
        if T < 2:
            raise ValueError(f"CoarseAttentionIDM requires at least 2 consecutive frames, got T={T}")

        with disable_autocast(scout_feats.device):
            f_t = scout_feats[:, :-1].float()  # (B, T-1, C, D)
            f_tp1 = scout_feats[:, 1:].float()  # (B, T-1, C, D)
            delta = f_tp1 - f_t  # (B, T-1, C, D)

            # H1: relative-motion temporal-change attention-pooled coarse IDM
            score_in = torch.cat([delta, delta.abs()], dim=-1)  # (B, T-1, C, 2D)
            mag = delta.pow(2).mean(dim=-1).add(1e-8).sqrt()  # (B, T-1, C)
            rel_motion = ((mag - mag.mean(dim=-1, keepdim=True)) / mag.std(dim=-1, keepdim=True).clamp_min(1e-3)).clamp(-4.0, 8.0)
            scores = self.score_mlp(score_in).squeeze(-1) + self.motion_scale.float() * rel_motion
            w_idm = torch.softmax(scores, dim=-1)  # (B, T-1, C)

            act_pair = torch.cat([f_t, delta], dim=-1)  # (B, T-1, C, 2D)
            pooled = (w_idm.unsqueeze(-1) * act_pair).sum(dim=-2)  # (B, T-1, 2D)
            pred_act = self.act_mlp(pooled)  # (B, T-1, A)

            target_act = actions[:, : T - 1].float().detach()
            if target_act.shape != pred_act.shape:
                raise ValueError(
                    f"Action target shape {tuple(target_act.shape)} does not match "
                    f"predicted action shape {tuple(pred_act.shape)}"
                )
            per_step_err = (pred_act - target_act).pow(2).mean(dim=-1)  # (B, T-1)
            idm_loss = per_step_err.mean()

            # H2: confidence-weighted D_KL(sg(w_t^IDM) || softmax(l_t))
            log_w_hat = F.log_softmax(gaze_logits[:, :-1].float(), dim=-1)  # (B, T-1, C)
            w_idm_sg = w_idm.detach()
            per_step_kl = (
                F.kl_div(
                    log_w_hat.reshape(-1, C),
                    w_idm_sg.reshape(-1, C),
                    reduction="none",
                )
                .sum(dim=-1)
                .reshape(B, T - 1)
            )
            if self.confidence_beta > 0:
                err_sg = per_step_err.detach()
                norm_err = (err_sg / err_sg.mean().clamp_min(1e-3)).reshape(-1)
                conf = (
                    (B * (T - 1))
                    * torch.softmax(-self.confidence_beta * norm_err, dim=0)
                ).reshape(B, T - 1).detach()
                gaze_kl_loss = (conf * per_step_kl).mean()
            else:
                conf = torch.ones_like(per_step_kl)
                gaze_kl_loss = per_step_kl.mean()

            with torch.no_grad():
                eps = 1e-8
                idm_entropy = -(w_idm_sg * (w_idm_sg.clamp_min(eps)).log()).sum(dim=-1).mean()
                w_hat = log_w_hat.exp()
                gaze_entropy = -(w_hat * log_w_hat).sum(dim=-1).mean()
                idm_max_weight = w_idm_sg.max(dim=-1).values.mean()
                gaze_conf_eff_frac = 1.0 / conf.pow(2).mean().clamp_min(eps)
                motion_scale = self.motion_scale.detach().float()

        return {
            "idm_loss": idm_loss,
            "gaze_kl_loss": gaze_kl_loss,
            "w_idm": w_idm_sg,
            "idm_entropy": idm_entropy,
            "gaze_entropy": gaze_entropy,
            "idm_max_weight": idm_max_weight,
            "gaze_conf_eff_frac": gaze_conf_eff_frac,
            "motion_scale": motion_scale,
        }
