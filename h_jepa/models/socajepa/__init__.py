"""socaJEPA: Self-Supervised Object-Centric Active JEPA Level-1 modules."""

from .rope import (
    GeomPosMLP,
    RoPE,
    apply_2d_rope,
    build_quadtree_grid_geometry,
    compute_2d_rope,
    make_rope_periods,
)

__all__ = [
    "GeomPosMLP",
    "RoPE",
    "apply_2d_rope",
    "build_quadtree_grid_geometry",
    "compute_2d_rope",
    "make_rope_periods",
]
