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

    def forward(self, x: Tensor, rope: RoPE | None = None) -> Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each: (B, heads, N, head_dim)
        if rope is not None:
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

    def forward(self, x: Tensor, rope: RoPE | None = None) -> Tensor:
        x = x + self.attn(self.norm1(x), rope)
        x = x + self.mlp(self.norm2(x))
        return x


class SocaAttnPoolReadout(nn.Module):
    """RoPE-free multi-head cross-attention readout over final normalized spatial tokens.

    ``query`` is strictly zero-initialized so step-0 attention weights are uniform
    (exact ``MeanPool`` over projected values) and sharpen onto salient entities
    during training while keeping SR-RoPE strictly spatial-to-spatial inside blocks.
    """

    def __init__(
        self,
        embed_dim: int,
        heads: int = 6,
        mlp_ratio: float = 2.0,
        drop: float = 0.0,
    ):
        super().__init__()
        if embed_dim % heads != 0:
            raise ValueError(f"embed_dim={embed_dim} must be divisible by heads={heads}")
        self.embed_dim = int(embed_dim)
        self.heads = int(heads)
        self.head_dim = self.embed_dim // self.heads

        # Strictly zero-initialized query => uniform 1/N attention weights at step 0.
        self.query = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        # Fused KV projection guarantees kv.weight.grad is non-zero on step 0 in DDP.
        self.kv = nn.Linear(self.embed_dim, self.embed_dim * 2)
        self.proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.proj_drop = nn.Dropout(drop)

        self.norm_mlp = nn.LayerNorm(self.embed_dim, eps=1e-6)
        mlp_dim = int(self.embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(self.embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_dim, self.embed_dim),
            nn.Dropout(drop),
        )
        self.norm_out = nn.LayerNorm(self.embed_dim, eps=1e-6)

    def compute_attn_weights(self, spatial: Tensor) -> Tensor:
        """Return head-averaged post-softmax attention weights ``(B, N_spatial)`` in float32."""
        B, N, _ = spatial.shape
        kv = self.kv(spatial).reshape(B, N, 2, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, _ = kv.unbind(0)
        q = self.query.expand(B, -1, -1).reshape(B, 1, self.heads, self.head_dim).transpose(1, 2)
        logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (self.head_dim ** -0.5)
        return torch.softmax(logits, dim=-1)[:, :, 0, :].mean(dim=1)

    def forward(self, spatial: Tensor) -> Tensor:
        """Pool ``spatial`` ``(B, N_spatial, D)`` -> ``(B, 1, D)`` with zero RoPE."""
        B, N, D = spatial.shape
        kv = self.kv(spatial).reshape(B, N, 2, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)
        q = (
            self.query.expand(B, -1, -1)
            .to(dtype=spatial.dtype)
            .reshape(B, 1, self.heads, self.head_dim)
            .transpose(1, 2)
        )
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        out = out.transpose(1, 2).reshape(B, 1, D)
        h = self.proj_drop(self.proj(out))
        h = h + self.mlp(self.norm_mlp(h))
        return self.norm_out(h)


class SocaViT(nn.Module):
    """Stateless Level-1 Vision Transformer backed by QuadTreeTokenizer + SR-RoPE or learned QuadTree pos."""

    VALID_POS_MODES = ("sr_rope", "learned_quadtree")
    VALID_READOUT_MODES = ("cls", "attn_pool")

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
        pos_mode: str = "sr_rope",
        readout_mode: str = "cls",
        readout_heads: int | None = None,
        readout_mlp_ratio: float = 2.0,
        rand_split_seed: int = 0,
    ):
        super().__init__()
        size = str(size).lower()
        if size not in SOCA_VIT_CONFIGS:
            raise ValueError(f"Invalid size '{size}', choose from {list(SOCA_VIT_CONFIGS.keys())}")
        pos_mode = str(pos_mode).lower()
        if pos_mode not in self.VALID_POS_MODES:
            raise ValueError(f"Invalid pos_mode '{pos_mode}', choose from {self.VALID_POS_MODES}")
        readout_mode = str(readout_mode).lower()
        if readout_mode not in self.VALID_READOUT_MODES:
            raise ValueError(f"Invalid readout_mode '{readout_mode}', choose from {self.VALID_READOUT_MODES}")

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
        self.pos_mode = pos_mode
        self.readout_mode = readout_mode
        self.config = SimpleNamespace(
            hidden_size=embed_dim,
            num_hidden_layers=depth,
            num_attention_heads=heads,
            image_size=int(image_size),
            patch_size=int(patch_size),
            mode=str(mode).lower(),
            scout_dim=int(scout_dim),
            pos_mode=self.pos_mode,
            readout_mode=self.readout_mode,
            rand_split_seed=int(rand_split_seed),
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
            rand_split_seed=rand_split_seed,
        )

        if self.readout_mode == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.attn_pool = None
        else:
            self.cls_token = None
            pool_heads = int(readout_heads) if readout_heads is not None else (heads * 2)
            self.attn_pool = SocaAttnPoolReadout(
                embed_dim=embed_dim,
                heads=pool_heads,
                mlp_ratio=readout_mlp_ratio,
                drop=drop_rate,
            )

        if self.pos_mode == "sr_rope":
            self.geom_pos_mlp = GeomPosMLP(embed_dim=embed_dim, hidden_dim=geom_hidden_dim)
            self.register_buffer(
                "rope_periods",
                make_rope_periods(head_dim=head_dim, base=rope_base, device="cpu"),
                persistent=False,
            )
            self.cls_pos = None
            self.coarse_pos = None
            self.quadrant_pos = None
            self.scale_embed = None
        else:
            self.geom_pos_mlp = None
            self.rope_periods = None
            self.cls_pos = nn.Parameter(torch.zeros(1, 1, embed_dim)) if self.readout_mode == "cls" else None
            self.coarse_pos = nn.Parameter(torch.zeros(1, self.tokenizer.num_coarse, embed_dim))
            if self.tokenizer.mode != "uniform_64":
                # Child offsets follow QuadTreeTokenizer row-major order: TL, TR, BL, BR.
                self.quadrant_pos = nn.Parameter(torch.zeros(1, 1, 4, embed_dim))
                self.scale_embed = nn.Parameter(torch.zeros(2, embed_dim))
            else:
                # Only allocate active rows so DDP never sees unused parameters in uniform_64.
                self.quadrant_pos = None
                self.scale_embed = nn.Parameter(torch.zeros(1, embed_dim))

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
        if getattr(self, "cls_token", None) is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        if getattr(self, "pos_mode", "sr_rope") == "learned_quadtree":
            if self.cls_pos is not None:
                nn.init.trunc_normal_(self.cls_pos, std=0.02)
            nn.init.trunc_normal_(self.coarse_pos, std=0.02)
            if self.quadrant_pos is not None:
                nn.init.trunc_normal_(self.quadrant_pos, std=0.02)
            nn.init.trunc_normal_(self.scale_embed, std=0.02)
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

    def _add_learned_quadtree_pos(self, tok) -> tuple[Tensor | None, Tensor]:
        """Apply factorized additive positional + scale embeddings for QuadTree tokens."""
        B, _, D = tok.tokens.shape
        num_coarse = self.tokenizer.num_coarse
        dtype = tok.tokens.dtype
        device = tok.tokens.device

        if self.cls_token is not None:
            cls: Tensor | None = (self.cls_token + self.cls_pos).expand(B, -1, -1).to(dtype=dtype)
        else:
            cls = None
        coarse_pe = self.coarse_pos + self.scale_embed[0].view(1, 1, D)

        if self.tokenizer.mode == "uniform_64":
            spatial_pe = coarse_pe.expand(B, -1, -1)
        else:
            split_idx = tok.split_indices
            if split_idx is None:
                raise RuntimeError("split_indices must be provided when tokenizer.mode != 'uniform_64'")
            parent_pe = self.coarse_pos.expand(B, -1, -1).gather(
                1, split_idx.unsqueeze(-1).expand(-1, -1, D)
            )
            fine_pe = (
                parent_pe.unsqueeze(2)
                + self.quadrant_pos
                + self.scale_embed[1].view(1, 1, 1, D)
            ).reshape(B, split_idx.size(1) * 4, D)

            if self.tokenizer.mode == "quadtree_a":
                keep = torch.ones((B, num_coarse), device=device, dtype=torch.bool)
                keep.scatter_(1, split_idx, False)
                num_kept = num_coarse - split_idx.size(1)
                coarse_pe_sel = coarse_pe.expand(B, -1, -1)[keep].reshape(B, num_kept, D)
                spatial_pe = torch.cat([coarse_pe_sel, fine_pe], dim=1)
            else:
                spatial_pe = torch.cat([coarse_pe.expand(B, -1, -1), fine_pe], dim=1)

        return cls, tok.tokens + spatial_pe.to(dtype=dtype)

    def forward(
        self,
        pixel_values: Tensor,
        interpolate_pos_encoding: bool = True,
    ) -> SocaEncoderOutput:
        del interpolate_pos_encoding  # Position handling is determined by self.pos_mode.
        tok = self.tokenizer(pixel_values)
        B = tok.tokens.size(0)
        pos_mode = getattr(self, "pos_mode", "sr_rope")
        readout_mode = getattr(self, "readout_mode", "cls")

        if pos_mode == "sr_rope":
            # Inject zero-init FP32 geometry residual into spatial tokens before Block 1.
            geom_emb = self.geom_pos_mlp(tok.geom).to(dtype=tok.tokens.dtype)
            spatial = tok.tokens + geom_emb
            cls = (
                self.cls_token.expand(B, -1, -1).to(dtype=spatial.dtype)
                if readout_mode == "cls"
                else None
            )
            rope: RoPE | None = compute_2d_rope(
                positions=tok.geom[..., :2],
                periods=self.rope_periods,
                rope_scale=self.rope_scale,
            )
        elif pos_mode == "learned_quadtree":
            cls, spatial = self._add_learned_quadtree_pos(tok)
            rope = None
        else:
            raise ValueError(f"Unsupported pos_mode '{pos_mode}', choose from {self.VALID_POS_MODES}")

        if readout_mode == "cls":
            x = torch.cat([cls, spatial], dim=1)  # (B, 1 + N_spatial, D)
        elif readout_mode == "attn_pool":
            x = spatial  # (B, N_spatial, D): pure spatial self-attention inside blocks
        else:
            raise ValueError(
                f"Unsupported readout_mode '{readout_mode}', choose from {self.VALID_READOUT_MODES}"
            )

        if self.gradient_checkpointing and self.training:
            for blk in self.blocks:
                x = checkpoint(blk, x, rope, use_reentrant=False)
        else:
            for blk in self.blocks:
                x = blk(x, rope)

        x = self.norm(x)
        if readout_mode == "attn_pool":
            pooled = self.attn_pool(x)  # (B, 1, D)
            x = torch.cat([pooled, x], dim=1)  # (B, 1 + N_spatial, D)

        return SocaEncoderOutput(
            last_hidden_state=x,
            scout_feats=tok.scout_feats,
            gaze_logits=tok.gaze_logits,
            split_indices=tok.split_indices,
        )
