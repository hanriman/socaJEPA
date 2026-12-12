"""Read-only SADL-style representation health diagnostics (FP32, zero training cost).

Computes fixed-probe and periodic training metrics from Sun et al. (2026) ("SADL: On the
Demand-Supply Geometry of Representation Collapse", arXiv:2611.21596):
- erank(H), erank(Z): effective rank of centered pre-projector H and post-projector Z.
- f_H: variation energy fraction Var(H) / E[||H||^2] in [0, 1] (Normal: f_H >= 0.5).
- mean_off_diag_cos: average pairwise off-diagonal cosine similarity.
- status: four-way seed health code ('N' Normal, 'O' Offset/mean-dominated,
  'D' Dimensional collapse, 'C' Complete collapse).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from loss import disable_autocast


@torch.no_grad()
def compute_effective_rank(x: Tensor, eps: float = 1e-12) -> float:
    """Effective rank ``exp(H(s / sum(s)))`` of centered representations ``(N, D)``."""
    with disable_autocast(x.device):
        xf = x.detach().reshape(-1, x.size(-1)).float()
        if xf.size(0) < 2 or not torch.isfinite(xf).all():
            return float("nan")
        xc = xf - xf.mean(dim=0, keepdim=True)
        try:
            s = torch.linalg.svdvals(xc)
        except RuntimeError:
            return float("nan")
        s = s.clamp_min(0.0)
        total = s.sum()
        if not torch.isfinite(total) or total <= eps:
            return 0.0
        p = (s / total).clamp_min(eps)
        entropy = -(p * p.log()).sum()
        return float(torch.exp(entropy).item())


@torch.no_grad()
def compute_variation_energy_fraction(x: Tensor, eps: float = 1e-12) -> float:
    """Fraction of uncentered feature energy carried by sample variation: ``E[||x - mu||^2] / E[||x||^2]``."""
    with disable_autocast(x.device):
        xf = x.detach().reshape(-1, x.size(-1)).float()
        if xf.size(0) < 2 or not torch.isfinite(xf).all():
            return float("nan")
        total_energy = xf.square().mean()
        if total_energy <= eps:
            return 0.0
        var_energy = (xf - xf.mean(dim=0, keepdim=True)).square().mean()
        return float((var_energy / total_energy).clamp(0.0, 1.0).item())


@torch.no_grad()
def compute_mean_off_diag_cosine(x: Tensor, max_samples: int = 256, eps: float = 1e-8) -> float:
    """Mean off-diagonal pairwise cosine similarity on up to ``max_samples`` rows."""
    with disable_autocast(x.device):
        xf = x.detach().reshape(-1, x.size(-1)).float()
        n = xf.size(0)
        if n < 2 or not torch.isfinite(xf).all():
            return float("nan")
        if n > max_samples:
            step = max(1, n // max_samples)
            xf = xf[::step][:max_samples]
            n = xf.size(0)
        xn = xf / xf.norm(dim=-1, keepdim=True).clamp_min(eps)
        sim = xn @ xn.T
        off_sum = sim.sum() - sim.diagonal().sum()
        return float((off_sum / (n * (n - 1))).item())


@torch.no_grad()
def classify_representation_status(
    erank_h: float,
    erank_z: float,
    f_h: float,
    *,
    f_h_thresh: float = 0.5,
    dim_collapse_thresh: float = 16.0,
    complete_collapse_thresh: float = 4.0,
) -> str:
    """Four-way SADL seed status: 'N' (Normal), 'O' (Offset), 'D' (Dim collapse), 'C' (Collapse)."""
    if any(math.isnan(v) for v in (erank_h, erank_z, f_h)):
        return "C"
    if erank_h < complete_collapse_thresh and erank_z < complete_collapse_thresh:
        return "C"
    if f_h < f_h_thresh and erank_z >= dim_collapse_thresh:
        return "O"
    if erank_h < dim_collapse_thresh or erank_z < dim_collapse_thresh:
        return "D"
    return "N"


@torch.no_grad()
def compute_representation_health(h: Tensor, z: Tensor) -> dict[str, float | str]:
    """Compute full read-only representation health summary on pre-proj ``h`` and post-proj ``z``."""
    erank_h = compute_effective_rank(h)
    erank_z = compute_effective_rank(z)
    f_h = compute_variation_energy_fraction(h)
    cos_h = compute_mean_off_diag_cosine(h)
    cos_z = compute_mean_off_diag_cosine(z)
    status = classify_representation_status(erank_h, erank_z, f_h)
    return {
        "erank_h": erank_h,
        "erank_z": erank_z,
        "f_h": f_h,
        "cos_h": cos_h,
        "cos_z": cos_z,
        "status": status,
    }
