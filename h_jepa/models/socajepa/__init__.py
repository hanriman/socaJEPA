"""socaJEPA: Self-Supervised Object-Centric Active JEPA Level-1 modules."""

from .coarse_idm import CoarseAttentionIDM
from .rope import (
    GeomPosMLP,
    RoPE,
    apply_2d_rope,
    build_quadtree_grid_geometry,
    compute_2d_rope,
    make_rope_periods,
)
from .tokenizer import GazeHead, QuadTreeTokenizer, TinyCoarseScout, TokenizerOutput
from .vit import SOCA_VIT_CONFIGS, SocaAttention, SocaBlock, SocaEncoderOutput, SocaViT

__all__ = [
    "CoarseAttentionIDM",
    "GazeHead",
    "GeomPosMLP",
    "QuadTreeTokenizer",
    "RoPE",
    "SOCA_VIT_CONFIGS",
    "SocaAttention",
    "SocaBlock",
    "SocaEncoderOutput",
    "SocaViT",
    "TinyCoarseScout",
    "TokenizerOutput",
    "apply_2d_rope",
    "build_quadtree_grid_geometry",
    "compute_2d_rope",
    "make_rope_periods",
]
