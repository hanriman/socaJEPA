"""Qualitative 3-tier QuadTree focus & Gaze/IDM heatmap visualizer for socaJEPA checkpoints.

Renders:
1. ``*_splits.png``: 3-tier focus overlays on live ``o_t`` and goal ``o_goal`` frames:
   - Tier 1 (Unfocused background): 8x8 coarse grid (subtle dim tint outside focused cells).
   - Tier 2 (Secondary focus, ranks 9..16 by gaze_logits): cyan dashed boxes (coarse only).
   - Tier 3 (Primary fine focus, top-m split_indices): solid red boxes + yellow 2x2 splits.
2. ``*_gaze_heatmap.png``: Side-by-side breakdown per episode of Live ``o_t`` (3-tier splits),
   H1 Coarse IDM attention map ``w_t^IDM`` (when available), H2/H3 single-frame gaze map
   ``softmax(l_t)``, and Goal ``o_goal`` (3-tier splits).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HJEPA_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = HJEPA_DIR.parent
for p in (str(REPO_ROOT), str(HJEPA_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _to_display_img(img_hwc: np.ndarray) -> np.ndarray:
    disp = img_hwc
    if disp.dtype != np.uint8 and disp.size > 0 and float(np.max(disp)) > 1.5:
        disp = np.clip(disp, 0, 255).astype(np.uint8)
    return disp


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.maximum(np.sum(e), 1e-12)


def _entropy_nats(probs: np.ndarray) -> float:
    p = np.clip(probs.astype(np.float64), 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)))


def _default_heatmap_path(out_path: Path) -> Path:
    stem = out_path.stem
    if stem.endswith("_splits"):
        new_stem = stem[: -len("_splits")] + "_gaze_heatmap"
    else:
        new_stem = stem + "_gaze_heatmap"
    return out_path.with_name(f"{new_stem}{out_path.suffix}")


def _read_frameskip(ckpt_path: Path, default: int = 5) -> int:
    cfg_path = ckpt_path.parent / "config.yaml"
    if not cfg_path.is_file():
        return default
    try:
        from omegaconf import OmegaConf

        cfg = OmegaConf.load(cfg_path)
        return max(1, int(cfg.data.dataset.level1.frameskip))
    except Exception:
        return default


def _normalize_hwc_to_tensor(frames: list[np.ndarray], device: torch.device) -> torch.Tensor:
    px_chw = np.stack([np.transpose(im, (2, 0, 1)) for im in frames], axis=0)
    px_t = torch.from_numpy(px_chw).to(device)
    if px_t.dtype == torch.uint8:
        px_t = px_t.float() / 255.0
    else:
        px_t = px_t.float()
        if px_t.numel() > 0 and float(px_t.max().item()) > 1.5:
            px_t = px_t / 255.0
    return (px_t - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)


def _encode_frames(l1, px_norm: torch.Tensor) -> dict[str, torch.Tensor | None]:
    info = {"pixels": px_norm.unsqueeze(1)}
    if hasattr(l1.encoder, "pixel_encoder"):
        enc_out = l1.encoder.pixel_encoder.encode_info(info, key="pixels", allow_cls_token=True)
        return {
            "split_indices": enc_out.get("split_indices"),
            "gaze_logits": enc_out.get("gaze_logits"),
            "scout_feats": enc_out.get("scout_feats"),
        }
    out = l1.encode(info, key="pixels")
    return {
        "split_indices": out["split_indices_0"].squeeze(1) if "split_indices_0" in out else None,
        "gaze_logits": out["gaze_logits_0"].squeeze(1) if "gaze_logits_0" in out else None,
        "scout_feats": out["scout_feats_0"].squeeze(1) if "scout_feats_0" in out else None,
    }


def _draw_quadtree_overlay(
    ax,
    img_hwc: np.ndarray,
    split_cells: np.ndarray,
    title: str,
    *,
    gaze_logits: np.ndarray | None = None,
    grid: int = 8,
    num_secondary: int = 8,
    show_heatmap: bool = True,
):
    import matplotlib.patches as patches

    H, W = img_hwc.shape[:2]
    cell_h, cell_w = H / grid, W / grid
    ax.imshow(_to_display_img(img_hwc))

    split_set = {int(c) for c in split_cells}
    secondary_cells: list[int] = []
    probs: np.ndarray | None = None
    if gaze_logits is not None:
        probs = _softmax_np(gaze_logits)
        ranked = np.argsort(-gaze_logits)
        secondary_cells = [int(c) for c in ranked if int(c) not in split_set][:num_secondary]
        if show_heatmap:
            ax.imshow(
                probs.reshape(grid, grid),
                cmap="magma",
                alpha=0.25,
                extent=(0, W, H, 0),
                interpolation="nearest",
            )

    # Tier 1: Background unfocused cells (subtle tint so Tier 2/3 stand out).
    focused_set = split_set | set(secondary_cells)
    for cell in range(grid * grid):
        if cell in focused_set:
            continue
        r, c = cell // grid, cell % grid
        bg_rect = patches.Rectangle(
            (c * cell_w, r * cell_h),
            cell_w,
            cell_h,
            linewidth=0.0,
            facecolor="black",
            alpha=0.14,
        )
        ax.add_patch(bg_rect)

    for g in range(1, grid):
        ax.axhline(g * cell_h, color="white", linewidth=0.45, alpha=0.35)
        ax.axvline(g * cell_w, color="white", linewidth=0.45, alpha=0.35)

    # Tier 2: Secondary focus (runner-up coarse cells, no 2x2 split).
    for cell in secondary_cells:
        r, c = cell // grid, cell % grid
        rect = patches.Rectangle(
            (c * cell_w, r * cell_h),
            cell_w,
            cell_h,
            linewidth=1.25,
            linestyle="--",
            edgecolor="#00d4ff",
            facecolor="none",
        )
        ax.add_patch(rect)

    # Tier 3: Primary fine focus (top-m split cells with 2x2 fine quadrant subdivisions).
    for cell in split_cells:
        r, c = int(cell) // grid, int(cell) % grid
        y0, x0 = r * cell_h, c * cell_w
        rect = patches.Rectangle(
            (x0, y0), cell_w, cell_h, linewidth=1.7, edgecolor="#ff3b30", facecolor="none"
        )
        ax.add_patch(rect)
        ax.plot([x0, x0 + cell_w], [y0 + cell_h / 2, y0 + cell_h / 2], color="#ffcc00", linewidth=0.85, alpha=0.9)
        ax.plot([x0 + cell_w / 2, x0 + cell_w / 2], [y0, y0 + cell_h], color="#ffcc00", linewidth=0.85, alpha=0.9)

    if probs is not None:
        h_q = _entropy_nats(probs)
        top_mass = float(sum(probs[c] for c in split_set)) * 100.0
        title = f"{title}\nH={h_q:.2f} | top-{len(split_set)}={top_mass:.1f}%"
    ax.set_title(title, fontsize=8.5)
    ax.axis("off")


def _draw_prob_heatmap(
    ax,
    img_hwc: np.ndarray,
    probs: np.ndarray,
    title: str,
    *,
    grid: int = 8,
    cmap: str = "inferno",
):
    import matplotlib.patches as patches

    H, W = img_hwc.shape[:2]
    cell_h, cell_w = H / grid, W / grid
    ax.imshow(_to_display_img(img_hwc), alpha=0.45)
    grid_probs = probs.reshape(grid, grid)
    ax.imshow(
        grid_probs,
        cmap=cmap,
        alpha=0.72,
        extent=(0, W, H, 0),
        interpolation="nearest",
        vmin=0.0,
        vmax=max(float(grid_probs.max()), 1.0 / (grid * grid)),
    )
    for g in range(1, grid):
        ax.axhline(g * cell_h, color="white", linewidth=0.35, alpha=0.35)
        ax.axvline(g * cell_w, color="white", linewidth=0.35, alpha=0.35)

    top_cell = int(np.argmax(probs))
    tr, tc = top_cell // grid, top_cell % grid
    ax.add_patch(
        patches.Rectangle(
            (tc * cell_w, tr * cell_h), cell_w, cell_h, linewidth=1.6, edgecolor="#22c55e", facecolor="none"
        )
    )
    h_val = _entropy_nats(probs)
    p_max = float(probs[top_cell]) * 100.0
    ax.set_title(f"{title}\nH={h_val:.2f} | max={p_max:.1f}%", fontsize=8.5)
    ax.axis("off")


@torch.no_grad()
def visualize_splits(
    ckpt_path: Path,
    h5_path: Path,
    out_path: Path,
    *,
    num_samples: int = 4,
    device: torch.device,
    heatmap_out: Path | None = None,
) -> None:
    try:
        import hdf5plugin  # noqa: F401 - registers Blosc/LZ4/Zstd HDF5 filters
    except ImportError:
        pass
    import h5py
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    wm = torch.load(ckpt_path, map_location=device, weights_only=False)
    wm.eval()
    l1 = wm.get_level(1)
    frameskip = _read_frameskip(ckpt_path, default=5)

    frames: list[np.ndarray] = []
    next_frames: list[np.ndarray] = []
    labels: list[str] = []
    with h5py.File(h5_path, "r") as f:
        ep_len = f["ep_len"][:]
        ep_offset = f["ep_offset"][:]
        for ep in range(min(num_samples, len(ep_len))):
            off, length = int(ep_offset[ep]), int(ep_len[ep])
            mid = off + length // 2
            end = off + length - 1
            nxt = min(mid + frameskip, end)
            for tag, idx in ((f"ep{ep} live o_t", mid), (f"ep{ep} goal o_goal", end)):
                img = f["pixels"][idx]
                if img.ndim == 3 and img.shape[0] == 3:
                    img = np.transpose(img, (1, 2, 0))
                frames.append(img)
                labels.append(tag)
            img_nxt = f["pixels"][nxt]
            if img_nxt.ndim == 3 and img_nxt.shape[0] == 3:
                img_nxt = np.transpose(img_nxt, (1, 2, 0))
            next_frames.append(img_nxt)

    if not frames:
        print("Skipping split overlay: no frames found in HDF5.")
        return

    px_norm = _normalize_hwc_to_tensor(frames, device)
    enc = _encode_frames(l1, px_norm)
    splits_t = enc["split_indices"]
    if splits_t is None:
        print("Skipping split overlay: checkpoint does not use a split tokenizer (e.g. Uniform-64/256).")
        return

    splits = splits_t.cpu().numpy()
    gaze_logits = enc["gaze_logits"].cpu().numpy() if enc["gaze_logits"] is not None else None

    # Optional H1 CoarseAttentionIDM attention map w_t^IDM on (o_t, o_{t+frameskip}).
    idm_weights: np.ndarray | None = None
    coarse_idm = getattr(l1, "coarse_idm", None)
    if coarse_idm is not None and enc["scout_feats"] is not None and enc["gaze_logits"] is not None and next_frames:
        nxt_norm = _normalize_hwc_to_tensor(next_frames, device)
        nxt_enc = _encode_frames(l1, nxt_norm)
        if nxt_enc["scout_feats"] is not None:
            f_t = enc["scout_feats"][0::2]  # live frames (N_ep, 64, scout_dim)
            f_tp1 = nxt_enc["scout_feats"]  # next frames (N_ep, 64, scout_dim)
            f_pair = torch.stack([f_t, f_tp1], dim=1)  # (N_ep, 2, 64, scout_dim)
            g_pair = enc["gaze_logits"][0::2].unsqueeze(1).expand(-1, 2, -1)
            act_dim = int(getattr(coarse_idm, "action_dim", 2))
            dummy_act = torch.zeros(f_t.size(0), 2, act_dim, device=device)
            idm_out = coarse_idm(f_pair, g_pair, dummy_act)
            idm_weights = idm_out["w_idm"][:, 0].cpu().numpy()  # (N_ep, 64)

    # 1. 3-Tier Split Overlay figure (*_splits.png)
    n_rows = len(frames) // 2
    fig, axes = plt.subplots(n_rows, 2, figsize=(7.6, 3.35 * n_rows), dpi=150)
    if n_rows == 1:
        axes = axes[None, :]
    for i in range(n_rows):
        gl_live = gaze_logits[2 * i] if gaze_logits is not None else None
        gl_goal = gaze_logits[2 * i + 1] if gaze_logits is not None else None
        _draw_quadtree_overlay(axes[i, 0], frames[2 * i], splits[2 * i], labels[2 * i], gaze_logits=gl_live)
        _draw_quadtree_overlay(axes[i, 1], frames[2 * i + 1], splits[2 * i + 1], labels[2 * i + 1], gaze_logits=gl_goal)

    legend_handles = [
        mpatches.Patch(edgecolor="#ff3b30", facecolor="none", linewidth=1.6, label="Tier 3: Primary Fine Focus (2×2 split)"),
        mpatches.Patch(edgecolor="#00d4ff", facecolor="none", linewidth=1.25, linestyle="--", label="Tier 2: Secondary Focus (ranks 9–16)"),
        mpatches.Patch(edgecolor="white", facecolor="#222222", alpha=0.5, label="Tier 1: Coarse Background (8×8)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=3, frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved QuadTree 3-tier split overlay to {out_path}")

    # 2. Gaze & H1 IDM Attention Breakdown figure (*_gaze_heatmap.png)
    hm_path = heatmap_out if heatmap_out is not None else _default_heatmap_path(out_path)
    if gaze_logits is not None or idm_weights is not None:
        has_idm = idm_weights is not None
        n_cols = 4 if has_idm else 3
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 3.2 * n_rows), dpi=150)
        if n_rows == 1:
            axes = axes[None, :]
        for i in range(n_rows):
            col = 0
            gl_live = gaze_logits[2 * i] if gaze_logits is not None else None
            gl_goal = gaze_logits[2 * i + 1] if gaze_logits is not None else None
            _draw_quadtree_overlay(
                axes[i, col], frames[2 * i], splits[2 * i], f"ep{i} live o_t (3-tier)", gaze_logits=gl_live, show_heatmap=False
            )
            col += 1
            if has_idm:
                _draw_prob_heatmap(axes[i, col], frames[2 * i], idm_weights[i], f"ep{i} H1 IDM w_t^IDM", cmap="viridis")
                col += 1
            if gl_live is not None:
                _draw_prob_heatmap(axes[i, col], frames[2 * i], _softmax_np(gl_live), f"ep{i} Gaze softmax(l_t)", cmap="magma")
                col += 1
            _draw_quadtree_overlay(
                axes[i, col], frames[2 * i + 1], splits[2 * i + 1], f"ep{i} goal o_goal (3-tier)", gaze_logits=gl_goal, show_heatmap=False
            )
        fig.suptitle("socaJEPA Attention Breakdown — 3-Tier Splits, H1 IDM Motion & Single-Frame Gaze", fontsize=10.5, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        hm_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(hm_path, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved Gaze/IDM attention breakdown to {hm_path}")


def main():
    parser = argparse.ArgumentParser(description="Visualize 3-tier QuadTree focus & Gaze/IDM maps.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/socajepa_splits.png"))
    parser.add_argument("--heatmap-out", type=Path, default=None)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    visualize_splits(
        args.ckpt,
        args.h5,
        args.out,
        num_samples=args.num_samples,
        device=torch.device(args.device),
        heatmap_out=args.heatmap_out,
    )


if __name__ == "__main__":
    main()
