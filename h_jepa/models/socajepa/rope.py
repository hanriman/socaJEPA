"""Arena-centered continuous 2D SR-RoPE and zero-initialized geometry residual MLP.

Adapted from CanViT-PyTorch / aViT (MIT License, Berreby et al., 2026; Fry et al., 2026).
All geometry computations execute strictly in float32 (AMP autocast disabled) for
FP16/BF16 numerical stability on T4/L4 GPUs.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn

from loss import disable_autocast


class RoPE(NamedTuple):
    sin: Tensor  # (B, 1, N_spatial, head_dim), float32
    cos: Tensor  # (B, 1, N_spatial, head_dim), float32


def make_rope_periods(*, head_dim: int, base: float = 100.0, device: torch.device | str = "cpu") -> Tensor:
    """Geometric wavelengths in ``[base**(1/n_freqs), base]``: shape ``(head_dim // 4,)``, float32.

    Starting at exponent ``1 / n_freqs`` avoids ``period = 1.0`` Nyquist aliasing on
    patch-unit grids (where integer coarse centers and half-integer fine centers would
    otherwise collapse to constant ``sin = 0, cos = ±1``).
    """
    if head_dim % 4 != 0:
        raise ValueError(f"2D SR-RoPE requires head_dim divisible by 4, got {head_dim}")
    n_freqs = head_dim // 4
    return base ** (torch.arange(1, n_freqs + 1, device=device, dtype=torch.float32) / n_freqs)


def compute_2d_rope(*, positions: Tensor, periods: Tensor, rope_scale: float = 8.0) -> RoPE:
    """Compute continuous 2D SR-RoPE tables for arena-centered positions in ``[-1, 1]^2``.

    Multiplying ``[-1, 1]`` by ``rope_scale=8.0`` places coordinates in ``[-8, 8]``
    (fine-patch units for a 16x16 grid), matching aViT's wavelength spectrum.
    """
    with disable_autocast(positions.device):
        pos_f = positions.float() * float(rope_scale)
        per_f = periods.to(device=pos_f.device, dtype=torch.float32)
        if pos_f.ndim != 3 or pos_f.size(-1) != 2:
            raise ValueError(f"Expected positions of shape (B, N, 2), got {tuple(pos_f.shape)}")
        angles = 2.0 * math.pi * pos_f.unsqueeze(-1) / per_f  # (B, N, 2, n_freqs)
        angles = angles.flatten(-2, -1).tile((2,))  # (B, N, head_dim)
        return RoPE(sin=torch.sin(angles).unsqueeze(1), cos=torch.cos(angles).unsqueeze(1))


def apply_2d_rope(x: Tensor, rope: RoPE) -> Tensor:
    """Rotate the last ``N_spatial`` tokens of ``x`` ``(B, heads, N_total, head_dim)``.

    Any unrotated prefix (e.g. ``[CLS]`` pinned at ``(0, 0)``) passes through unchanged.
    """
    if x.ndim != 4:
        raise ValueError(f"Expected (B, heads, N, head_dim), got {tuple(x.shape)}")
    n_prefix = x.size(2) - rope.sin.size(2)
    if n_prefix < 0:
        raise ValueError(
            f"RoPE covers {rope.sin.size(2)} tokens, but input only has {x.size(2)}"
        )
    half = x.size(3) // 2
    with disable_autocast(x.device):
        out = x.clone()
        rotated = x[:, :, n_prefix:].float()
        swapped = torch.cat([-rotated[..., half:], rotated[..., :half]], dim=-1)
        out[:, :, n_prefix:] = (rotated * rope.cos + swapped * rope.sin).to(x.dtype)
        return out


def build_quadtree_grid_geometry(
    coarse_grid: int = 8,
    device: torch.device | str = "cpu",
) -> tuple[Tensor, Tensor]:
    """Precompute arena-centered ``(cx, cy, s_tilde)`` for 8x8 coarse and 16x16 fine grids.

    Returns:
        coarse_geom: ``(64, 3)`` float32 tensor with ``cx, cy in [-1, 1]`` and ``s_tilde = 1.0``
            (corresponding to ``log2(2P / P) = 1``).
        fine_geom: ``(64, 4, 3)`` float32 tensor indexed as 4 quadrant children ``(dr, dc)``
            of each coarse cell, with ``s_tilde = 0.0`` (``log2(P / P) = 0``).
    """
    g = int(coarse_grid)
    fine_g = 2 * g
    # Coarse centers: (r, c) -> cx, cy in [-1, 1]
    rows = torch.arange(g, device=device, dtype=torch.float32)
    cols = torch.arange(g, device=device, dtype=torch.float32)
    grid_r, grid_c = torch.meshgrid(rows, cols, indexing="ij")
    coarse_cx = (2.0 * grid_c + 1.0) / g - 1.0
    coarse_cy = (2.0 * grid_r + 1.0) / g - 1.0
    coarse_s = torch.ones_like(coarse_cx)
    coarse_geom = torch.stack([coarse_cx, coarse_cy, coarse_s], dim=-1).reshape(g * g, 3)

    # Fine quadrant children in row-major order: (0,0), (0,1), (1,0), (1,1)
    dr = torch.tensor([0, 0, 1, 1], device=device, dtype=torch.float32)
    dc = torch.tensor([0, 1, 0, 1], device=device, dtype=torch.float32)
    fine_r = (2.0 * grid_r.reshape(-1, 1)) + dr.reshape(1, 4)
    fine_c = (2.0 * grid_c.reshape(-1, 1)) + dc.reshape(1, 4)
    fine_cx = (2.0 * fine_c + 1.0) / fine_g - 1.0
    fine_cy = (2.0 * fine_r + 1.0) / fine_g - 1.0
    fine_s = torch.zeros_like(fine_cx)
    fine_geom = torch.stack([fine_cx, fine_cy, fine_s], dim=-1)  # (64, 4, 3)
    return coarse_geom, fine_geom


class GeomPosMLP(nn.Module):
    """Zero-initialized FP32 geometry residual MLP over ``(cx, cy, s_tilde)``."""

    def __init__(self, embed_dim: int = 192, hidden_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(3, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        # Zero-init final projection so Block 1 starts unperturbed at step 0.
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, geom: Tensor) -> Tensor:
        """geom: ``(B, N, 3)`` -> ``(B, N, embed_dim)`` in float32."""
        with disable_autocast(geom.device):
            h = self.act(self.fc1(geom.float()))
            return self.fc2(h)
