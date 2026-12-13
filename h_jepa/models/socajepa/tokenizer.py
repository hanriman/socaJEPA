"""Dual-resolution frame-aligned QuadTree-B/A tokenizer, Tiny Coarse Scout, and H3 STE bridge.

Implements Section 2.1–2.3 and Section 3 (H3) of docs/spec.md:
- Frame-aligned 8x8 coarse grid (2x avg-pooled) and 16x16 fine grid via shared patch projection.
- Decoupled 2-block Tiny Coarse Scout (dim=96, 3 heads) with its own lightweight coarse stem
  so H1/H2 IDM gradients never leak into ViT-Tiny's visual patch projection.
- Single-frame FP32 Gaze Head producing per-cell split logits l_t (identical pass for o_t and o_goal).
- Dense packing with zero padding masks across all 4 experimental modes:
  ``quadtree_b`` (96), ``quadtree_a`` (88), ``random_split`` (96), and ``uniform_64`` (64).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from loss import disable_autocast

from .rope import build_quadtree_grid_geometry


@dataclass
class TokenizerOutput:
    tokens: Tensor  # (B, N, D)
    geom: Tensor  # (B, N, 3) float32: (cx, cy, s_tilde)
    scout_feats: Tensor | None  # (B, 64, scout_dim) or None
    gaze_logits: Tensor | None  # (B, 64) float32 or None
    split_indices: Tensor | None  # (B, m) int64 or None


def _build_2d_sincos_pos_embed(grid_size: int, dim: int) -> Tensor:
    """Fixed 2D sinusoidal positional embeddings of shape ``(1, grid_size**2, dim)``."""
    if dim % 4 != 0:
        raise ValueError(f"2D sincos pos embed requires dim divisible by 4, got {dim}")
    half = dim // 2
    quarter = dim // 4
    omega = torch.arange(quarter, dtype=torch.float32) / quarter
    omega = 1.0 / (10000.0**omega)

    grid = torch.arange(grid_size, dtype=torch.float32)
    yy, xx = torch.meshgrid(grid, grid, indexing="ij")
    out_y = yy.reshape(-1, 1) * omega.reshape(1, -1)
    out_x = xx.reshape(-1, 1) * omega.reshape(1, -1)
    emb = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=-1)
    return emb.unsqueeze(0)  # (1, G*G, dim)


class _ScoutBlock(nn.Module):
    """Lightweight Pre-LN Transformer block with native PyTorch SDPA."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        mlp_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(attn)
        x = x + self.mlp(self.norm2(x))
        return x


class TinyCoarseScout(nn.Module):
    """Dedicated 2-block coarse Transformer (dim=96, 3 heads) over the 8x8 coarse grid."""

    def __init__(
        self,
        patch_size: int,
        in_chans: int = 3,
        coarse_grid: int = 8,
        scout_dim: int = 96,
        depth: int = 2,
        heads: int = 3,
    ):
        super().__init__()
        self.scout_dim = int(scout_dim)
        self.coarse_grid = int(coarse_grid)
        self.patch_embed = nn.Conv2d(in_chans, self.scout_dim, kernel_size=patch_size, stride=patch_size)
        self.register_buffer(
            "pos_embed",
            _build_2d_sincos_pos_embed(self.coarse_grid, self.scout_dim),
            persistent=False,
        )
        self.blocks = nn.ModuleList([_ScoutBlock(self.scout_dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(self.scout_dim)

    def forward(self, coarse_img: Tensor) -> Tensor:
        """coarse_img: ``(B, 3, 8*P, 8*P)`` -> ``(B, 64, scout_dim)``."""
        x = self.patch_embed(coarse_img).flatten(2).transpose(1, 2)  # (B, 64, scout_dim)
        x = x + self.pos_embed.to(dtype=x.dtype)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


class GazeHead(nn.Module):
    """Lightweight FP32 single-frame per-cell MLP mapping scout features ``F_t -> l_t``."""

    def __init__(self, scout_dim: int = 96, hidden_dim: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(scout_dim),
            nn.Linear(scout_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        # Mild zero-mean initialization so initial split logits start near uniform.
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, scout_feats: Tensor) -> Tensor:
        """scout_feats: ``(B, 64, scout_dim)`` -> ``logits: (B, 64)`` in float32."""
        with disable_autocast(scout_feats.device):
            return self.net(scout_feats.float()).squeeze(-1)


class QuadTreeTokenizer(nn.Module):
    """Frame-aligned dual-resolution QuadTree tokenizer with H3 Fine-Minus-Coarse STE."""

    VALID_MODES = ("quadtree_b", "quadtree_a", "random_split", "uniform_64")

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 14,
        in_chans: int = 3,
        embed_dim: int = 192,
        mode: str = "quadtree_b",
        num_splits: int = 8,
        num_rand_splits: int = 2,
        scout_dim: int = 96,
        scout_depth: int = 2,
        scout_heads: int = 3,
        ste_enabled: bool = True,
    ):
        super().__init__()
        mode = str(mode).lower()
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported tokenizer mode '{mode}', choose from {self.VALID_MODES}")
        if image_size % patch_size != 0:
            raise ValueError(f"image_size={image_size} must be divisible by patch_size={patch_size}")
        fine_grid = image_size // patch_size
        if fine_grid % 2 != 0:
            raise ValueError(f"fine_grid={fine_grid} must be even for 2-level QuadTree")

        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.fine_grid = fine_grid
        self.coarse_grid = fine_grid // 2
        self.num_coarse = self.coarse_grid * self.coarse_grid
        self.embed_dim = int(embed_dim)
        self.mode = mode
        self.num_splits = int(num_splits)
        self.num_rand_splits = int(num_rand_splits)
        self.ste_enabled = bool(ste_enabled)

        if self.mode in ("quadtree_b", "quadtree_a", "random_split"):
            if not (0 < self.num_splits <= self.num_coarse):
                raise ValueError(f"num_splits={self.num_splits} must lie in (0, {self.num_coarse}]")
            if not (0 <= self.num_rand_splits <= self.num_splits):
                raise ValueError(
                    f"num_rand_splits={self.num_rand_splits} must lie in [0, {self.num_splits}]"
                )

        # Shared patch projection for both coarse (2x avg-pooled) and fine grids.
        self.patch_proj = nn.Conv2d(in_chans, self.embed_dim, kernel_size=patch_size, stride=patch_size)

        # Decoupled scout + 1-frame gaze head only for learned-focus modes.
        if self.mode in ("quadtree_b", "quadtree_a"):
            self.scout = TinyCoarseScout(
                patch_size=patch_size,
                in_chans=in_chans,
                coarse_grid=self.coarse_grid,
                scout_dim=scout_dim,
                depth=scout_depth,
                heads=scout_heads,
            )
            self.gaze_head = GazeHead(scout_dim=scout_dim, hidden_dim=scout_dim)
        else:
            self.scout = None
            self.gaze_head = None

        coarse_geom, fine_geom = build_quadtree_grid_geometry(self.coarse_grid)
        self.register_buffer("coarse_geom", coarse_geom, persistent=False)  # (64, 3)
        self.register_buffer("fine_geom", fine_geom, persistent=False)  # (64, 4, 3)

        # Deterministic per-frame content-hash buffers for Random-Split eval mode.
        eval_gen = torch.Generator().manual_seed(0)
        self.register_buffer(
            "_eval_rand_weights",
            torch.randn(in_chans, self.coarse_grid, self.coarse_grid, generator=eval_gen, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_eval_rand_freqs",
            torch.arange(1, self.num_coarse + 1, dtype=torch.float32) * 12.9898 + 78.233,
            persistent=False,
        )
        self.register_buffer(
            "_eval_rand_phases",
            torch.rand(self.num_coarse, generator=eval_gen, dtype=torch.float32) * (2.0 * math.pi),
            persistent=False,
        )

    @property
    def num_spatial_tokens(self) -> int:
        if self.mode == "uniform_64":
            return self.num_coarse
        if self.mode == "quadtree_a":
            return self.num_coarse - self.num_splits + 4 * self.num_splits
        return self.num_coarse + 4 * self.num_splits

    def _select_splits(self, logits: Tensor) -> Tensor:
        """FP32 Top-m selection with train-only uniform exploration splits."""
        B, C = logits.shape
        m = self.num_splits
        with disable_autocast(logits.device):
            logits_f = logits.float()
            m_rand = self.num_rand_splits if self.training else 0
            if m_rand == 0:
                return torch.topk(logits_f, k=m, dim=-1).indices
            m_exploit = m - m_rand
            if m_exploit == 0:
                rand_scores = torch.rand((B, C), device=logits.device, dtype=torch.float32)
                return torch.topk(rand_scores, k=m, dim=-1).indices
            exploit_idx = torch.topk(logits_f, k=m_exploit, dim=-1).indices
            mask = torch.zeros((B, C), device=logits.device, dtype=torch.bool)
            mask.scatter_(1, exploit_idx, True)
            rand_scores = torch.rand((B, C), device=logits.device, dtype=torch.float32)
            rand_scores = rand_scores.masked_fill(mask, -1.0)
            rand_idx = torch.topk(rand_scores, k=m_rand, dim=-1).indices
            return torch.cat([exploit_idx, rand_idx], dim=-1)

    def _select_random_splits(self, coarse_img: Tensor) -> Tensor:
        """Select m random cells (stochastic in train mode; content-hashed deterministic in eval)."""
        B = coarse_img.size(0)
        if self.training:
            rand_scores = torch.rand((B, self.num_coarse), device=coarse_img.device, dtype=torch.float32)
            return torch.topk(rand_scores, k=self.num_splits, dim=-1).indices

        G = self.coarse_grid
        P = self.patch_size
        with disable_autocast(coarse_img.device):
            cell_means = coarse_img.float().reshape(B, coarse_img.size(1), G, P, G, P).mean(dim=(3, 5))
            weights = self._eval_rand_weights.to(device=coarse_img.device, dtype=torch.float32)
            sig = (cell_means * weights.unsqueeze(0)).sum(dim=(1, 2, 3))
            freqs = self._eval_rand_freqs.to(device=coarse_img.device, dtype=torch.float32)
            phases = self._eval_rand_phases.to(device=coarse_img.device, dtype=torch.float32)
            raw = torch.sin(sig[:, None] * freqs[None, :] + phases[None, :]).abs() * 43758.5453
            rand_scores = raw - torch.floor(raw)
            return torch.topk(rand_scores, k=self.num_splits, dim=-1).indices

    def forward(self, img: Tensor) -> TokenizerOutput:
        """Tokenize ``img`` ``(B, 3, H, W)`` into dense spatial tokens and arena geometry."""
        B = img.size(0)
        G = self.coarse_grid

        # 1. Coarse grid (8x8): 2x average-pool -> shared patch projection.
        coarse_img = F.avg_pool2d(img, kernel_size=2, stride=2)
        x_coarse = self.patch_proj(coarse_img).flatten(2).transpose(1, 2)  # (B, 64, D)
        coarse_geom = self.coarse_geom.unsqueeze(0).expand(B, -1, -1)  # (B, 64, 3)

        if self.mode == "uniform_64":
            return TokenizerOutput(
                tokens=x_coarse,
                geom=coarse_geom,
                scout_feats=None,
                gaze_logits=None,
                split_indices=None,
            )

        # 2. Fine grid (16x16): shared patch projection reshaped as 4 quadrant children per coarse cell.
        x_fine_map = self.patch_proj(img)  # (B, D, 2G, 2G)
        x_fine = (
            x_fine_map.reshape(B, self.embed_dim, G, 2, G, 2)
            .permute(0, 2, 4, 3, 5, 1)
            .reshape(B, self.num_coarse, 4, self.embed_dim)
        )  # (B, 64, 4, D) in row-major child order (dr, dc) = (0,0),(0,1),(1,0),(1,1)

        # 3. Split cell selection.
        if self.mode == "random_split":
            scout_feats = None
            gaze_logits = None
            split_idx = self._select_random_splits(coarse_img)  # (B, m)
        else:
            scout_feats = self.scout(coarse_img)  # (B, 64, scout_dim)
            gaze_logits = self.gaze_head(scout_feats)  # (B, 64) float32
            split_idx = self._select_splits(gaze_logits)  # (B, m)

        # 4. Gather selected coarse parents and their 4 fine quadrant children.
        idx_c = split_idx.unsqueeze(-1).expand(-1, -1, self.embed_dim)  # (B, m, D)
        x_c_sel = x_coarse.gather(1, idx_c).unsqueeze(2)  # (B, m, 1, D)

        idx_f = split_idx[:, :, None, None].expand(-1, -1, 4, self.embed_dim)
        x_f_sel = x_fine.gather(1, idx_f)  # (B, m, 4, D)

        # 5. H3 Fine-Minus-Coarse STE Bridge (mean-centered FP32 sigmoid; bit-exact x_f forward).
        if gaze_logits is not None and self.ste_enabled:
            with disable_autocast(gaze_logits.device):
                l_f = gaze_logits.float()
                l_centered = l_f - l_f.mean(dim=-1, keepdim=True)
                p_sel = torch.sigmoid(l_centered.gather(1, split_idx))  # (B, m) fp32
                ste_zero = (p_sel - p_sel.detach())[:, :, None, None]  # 0 forward, grad=1 w.r.t. p_sel
                diff_f = (x_f_sel.float() - x_c_sel.float()).detach()
                x_f_sel = (x_f_sel.float() + ste_zero * diff_f).to(dtype=x_f_sel.dtype)

        x_f_flat = x_f_sel.reshape(B, self.num_splits * 4, self.embed_dim)  # (B, 4m, D)

        fine_geom_all = self.fine_geom.unsqueeze(0).expand(B, -1, -1, -1)  # (B, 64, 4, 3)
        idx_fg = split_idx[:, :, None, None].expand(-1, -1, 4, 3)
        fine_geom_sel = fine_geom_all.gather(1, idx_fg).reshape(B, self.num_splits * 4, 3)

        # 6. QuadTree-B (Append) vs. QuadTree-A (Replace) dense packing.
        if self.mode == "quadtree_a":
            keep = torch.ones((B, self.num_coarse), device=img.device, dtype=torch.bool)
            keep.scatter_(1, split_idx, False)
            num_kept = self.num_coarse - self.num_splits
            x_coarse_kept = x_coarse[keep].reshape(B, num_kept, self.embed_dim)
            geom_coarse_kept = coarse_geom[keep].reshape(B, num_kept, 3)
            tokens = torch.cat([x_coarse_kept, x_f_flat], dim=1)
            geom = torch.cat([geom_coarse_kept, fine_geom_sel], dim=1)
        else:
            tokens = torch.cat([x_coarse, x_f_flat], dim=1)
            geom = torch.cat([coarse_geom, fine_geom_sel], dim=1)

        return TokenizerOutput(
            tokens=tokens,
            geom=geom,
            scout_feats=scout_feats,
            gaze_logits=gaze_logits,
            split_indices=split_idx,
        )
