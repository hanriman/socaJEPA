"""Qualitative 2-level QuadTree split overlay visualizer for socaJEPA checkpoints.

Renders an 8x8 coarse grid and highlights the m=8 selected fine-split cells (with 2x2
quadrant subdivisions) on live observations o_t and goal frames o_goal.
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


def _draw_quadtree_overlay(ax, img_hwc: np.ndarray, split_cells: np.ndarray, title: str, grid: int = 8):
    import matplotlib.patches as patches

    H, W = img_hwc.shape[:2]
    cell_h, cell_w = H / grid, W / grid
    disp = img_hwc
    if disp.dtype != np.uint8 and float(np.max(disp)) > 1.5:
        disp = np.clip(disp, 0, 255).astype(np.uint8)
    ax.imshow(disp)
    for g in range(1, grid):
        ax.axhline(g * cell_h, color="white", linewidth=0.4, alpha=0.35)
        ax.axvline(g * cell_w, color="white", linewidth=0.4, alpha=0.35)
    for cell in split_cells:
        r, c = int(cell) // grid, int(cell) % grid
        y0, x0 = r * cell_h, c * cell_w
        rect = patches.Rectangle((x0, y0), cell_w, cell_h, linewidth=1.6, edgecolor="#ff3b30", facecolor="none")
        ax.add_patch(rect)
        ax.plot([x0, x0 + cell_w], [y0 + cell_h / 2, y0 + cell_h / 2], color="#ffcc00", linewidth=0.8, alpha=0.85)
        ax.plot([x0 + cell_w / 2, x0 + cell_w / 2], [y0, y0 + cell_h], color="#ffcc00", linewidth=0.8, alpha=0.85)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


@torch.no_grad()
def visualize_splits(
    ckpt_path: Path,
    h5_path: Path,
    out_path: Path,
    *,
    num_samples: int = 4,
    device: torch.device,
) -> None:
    try:
        import hdf5plugin  # noqa: F401 - registers Blosc/LZ4/Zstd HDF5 filters
    except ImportError:
        pass
    import h5py
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wm = torch.load(ckpt_path, map_location=device, weights_only=False)
    wm.eval()
    l1 = wm.get_level(1)

    frames = []
    labels = []
    with h5py.File(h5_path, "r") as f:
        ep_len = f["ep_len"][:]
        ep_offset = f["ep_offset"][:]
        for ep in range(min(num_samples, len(ep_len))):
            off, length = int(ep_offset[ep]), int(ep_len[ep])
            mid = off + length // 2
            end = off + length - 1
            for tag, idx in ((f"ep{ep} live o_t", mid), (f"ep{ep} goal o_goal", end)):
                img = f["pixels"][idx]
                if img.ndim == 3 and img.shape[0] == 3:
                    img = np.transpose(img, (1, 2, 0))
                frames.append(img)
                labels.append(tag)

    if not frames:
        print("Skipping split overlay: no frames found in HDF5.")
        return

    px_chw = np.stack([np.transpose(im, (2, 0, 1)) for im in frames], axis=0)
    px_t = torch.from_numpy(px_chw).to(device)
    if px_t.dtype == torch.uint8:
        px_t = px_t.float() / 255.0
    else:
        px_t = px_t.float()
        if px_t.numel() > 0 and float(px_t.max().item()) > 1.5:
            px_t = px_t / 255.0
    px_norm = (px_t - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)
    info = {"pixels": px_norm.unsqueeze(1)}
    if hasattr(l1.encoder, "pixel_encoder"):
        enc_out = l1.encoder.pixel_encoder.encode_info(info, key="pixels", allow_cls_token=True)
        splits_t = enc_out.get("split_indices")
    else:
        out = l1.encode(info, key="pixels")
        splits_t = out["split_indices_0"].squeeze(1) if "split_indices_0" in out else None

    if splits_t is None:
        print("Skipping split overlay: checkpoint does not use a split tokenizer (e.g. Uniform-64/256).")
        return
    splits = splits_t.cpu().numpy()

    n_rows = len(frames) // 2
    fig, axes = plt.subplots(n_rows, 2, figsize=(7, 3.2 * n_rows), dpi=150)
    if n_rows == 1:
        axes = axes[None, :]
    for i in range(n_rows):
        _draw_quadtree_overlay(axes[i, 0], frames[2 * i], splits[2 * i], labels[2 * i])
        _draw_quadtree_overlay(axes[i, 1], frames[2 * i + 1], splits[2 * i + 1], labels[2 * i + 1])

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved QuadTree split overlay to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Visualize 2-level QuadTree split overlays on o_t and o_goal.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/socajepa_splits.png"))
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    visualize_splits(
        args.ckpt, args.h5, args.out, num_samples=args.num_samples, device=torch.device(args.device)
    )


if __name__ == "__main__":
    main()
