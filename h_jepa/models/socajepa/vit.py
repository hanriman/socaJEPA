"""Stateless Level-1 Vision Transformer with continuous arena-centered SR-RoPE.

Implements Section 2.4 of docs/spec.md:
- 12 Pre-LN Transformer blocks (D=192, 3 heads, head_dim=64, mlp_ratio=4) for ViT-Tiny.
- Zero-initialized FP32 GeomPosMLP residual added to spatial tokens before Block 1.
- Continuous arena-centered 2D SR-RoPE applied to Q and K in every attention block
  ([CLS] pinned at index 0 / unrotated (0, 0)).
- Native PyTorch scaled_dot_product_attention (zero padding masks, dense [B, 1+N, D]).
- Opt-in non-reentrant gradient checkpointing for memory-constrained GPUs.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .rope import GeomPosMLP, RoPE, apply_2d_rope, compute_2d_rope, make_rope_periods
from .tokenizer import QuadTreeTokenizer

SOCA_VIT_CONFIGS = {
    "tiny": {"embed_dim": 192, "depth": 12, "heads": 3},
    "small": {"embed_dim": 384, "depth": 12, "heads": 6},
    "base": {"embed_dim": 768, "depth": 12, "heads": 12},
}


@dataclass
class SocaEncoderOutput:
    """HuggingFace-compatible ViT output carrying optional QuadTree scout/gaze tensors."""

    last_hidden_state: Tensor  # (B, 1 + N_spatial, D)
    scout_feats: Tensor | None = None  # (B, 64, scout_dim)
    gaze_logits: Tensor | None = None  # (B, 64) float32
    split_indices: Tensor | None = None  # (B, m) int64


class SocaAttention(nn.Module):
    """Multi-head self-attention with per-layer FP32 continuous SR-RoPE and native SDPA."""

    def __init__(self, embed_dim: int, heads: int, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        if embed_dim % heads != 0:
            raise ValueError(f"embed_dim={embed_dim} must be divisible by heads={heads}")
        self.heads = heads
        self.head_dim = embed_dim // heads
        self.attn_drop = float(attn_drop)
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: Tensor, rope: RoPE) -> Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each: (B, heads, N, head_dim)
        q = apply_2d_rope(q, rope)
        k = apply_2d_rope(k, rope)
        drop_p = self.attn_drop if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)
        out = out.transpose(1, 2).reshape(B, N, D)
        return self.proj_drop(self.proj(out))


class SocaBlock(nn.Module):
    """Pre-LN ViT Transformer block with SR-RoPE self-attention and GELU MLP."""

    def __init__(
        self,
        embed_dim: int,
        heads: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.attn = SocaAttention(embed_dim, heads, attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-6)
        mlp_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(drop),
        )

    def forward(self, x: Tensor, rope: RoPE) -> Tensor:
        x = x + self.attn(self.norm1(x), rope)
        x = x + self.mlp(self.norm2(x))
        return x


class SocaViT(nn.Module):
    """Stateless Level-1 Vision Transformer backed by QuadTreeTokenizer + SR-RoPE."""

    def __init__(
        self,
        size: str = "tiny",
        image_size: int = 224,
        patch_size: int = 14,
        in_chans: int = 3,
        mode: str = "quadtree_b",
        num_splits: int = 8,
        num_rand_splits: int = 2,
        scout_dim: int = 96,
        scout_depth: int = 2,
        scout_heads: int = 3,
        ste_enabled: bool = True,
        rope_base: float = 100.0,
        rope_scale: float = 8.0,
        geom_hidden_dim: int = 64,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        size = str(size).lower()
        if size not in SOCA_VIT_CONFIGS:
            raise ValueError(f"Invalid size '{size}', choose from {list(SOCA_VIT_CONFIGS.keys())}")
        spec = SOCA_VIT_CONFIGS[size]
        embed_dim = spec["embed_dim"]
        depth = spec["depth"]
        heads = spec["heads"]
        head_dim = embed_dim // heads

        self.embed_dim = embed_dim
        self.depth = depth
        self.heads = heads
        self.rope_scale = float(rope_scale)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.config = SimpleNamespace(
            hidden_size=embed_dim,
            num_hidden_layers=depth,
            num_attention_heads=heads,
            image_size=int(image_size),
            patch_size=int(patch_size),
            mode=str(mode).lower(),
            scout_dim=int(scout_dim),
        )

        self.tokenizer = QuadTreeTokenizer(
            image_size=image_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            mode=mode,
            num_splits=num_splits,
            num_rand_splits=num_rand_splits,
            scout_dim=scout_dim,
            scout_depth=scout_depth,
            scout_heads=scout_heads,
            ste_enabled=ste_enabled,
        )

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.geom_pos_mlp = GeomPosMLP(embed_dim=embed_dim, hidden_dim=geom_hidden_dim)
        self.register_buffer(
            "rope_periods",
            make_rope_periods(head_dim=head_dim, base=rope_base, device="cpu"),
            persistent=False,
        )

        self.blocks = nn.ModuleList(
            [
                SocaBlock(
                    embed_dim=embed_dim,
                    heads=heads,
                    mlp_ratio=mlp_ratio,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for name, module in self.named_modules():
            if "geom_pos_mlp" in name or "gaze_head" in name:
                continue
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    @property
    def num_tokens(self) -> int:
        return 1 + self.tokenizer.num_spatial_tokens

    def forward(
        self,
        pixel_values: Tensor,
        interpolate_pos_encoding: bool = True,
    ) -> SocaEncoderOutput:
        del interpolate_pos_encoding  # Continuous arena-centered SR-RoPE handles all positions.
        tok = self.tokenizer(pixel_values)
        B = tok.tokens.size(0)

        # Inject zero-init FP32 geometry residual into spatial tokens before Block 1.
        geom_emb = self.geom_pos_mlp(tok.geom).to(dtype=tok.tokens.dtype)
        spatial = tok.tokens + geom_emb

        cls = self.cls_token.expand(B, -1, -1).to(dtype=spatial.dtype)
        x = torch.cat([cls, spatial], dim=1)  # (B, 1 + N_spatial, D)

        # Compute continuous arena-centered 2D SR-RoPE in FP32 ([CLS] prefix stays unrotated).
        rope = compute_2d_rope(
            positions=tok.geom[..., :2],
            periods=self.rope_periods,
            rope_scale=self.rope_scale,
        )

        if self.gradient_checkpointing and self.training:
            for blk in self.blocks:
                x = checkpoint(blk, x, rope, use_reentrant=False)
        else:
            for blk in self.blocks:
                x = blk(x, rope)

        x = self.norm(x)
        return SocaEncoderOutput(
            last_hidden_state=x,
            scout_feats=tok.scout_feats,
            gaze_logits=tok.gaze_logits,
            split_indices=tok.split_indices,
        )
