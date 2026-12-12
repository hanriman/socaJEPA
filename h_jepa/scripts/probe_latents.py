"""Offline X-ray probing, SADL health diagnostics, and Gaze Recall / Distractor Split Rate.

Evaluates saved H-JEPA / socaJEPA checkpoints (*_object.ckpt) on validation HDF5 datasets:
- Episode-disjoint GroupKFold-5 Ridge R^2 on pre-projector H and post-projector Z1.
- Read-only SADL representation health: erank(H), erank(Z), f_H, off-diag cosine, status (N/O/D/C).
- Gaze Entity Cell Recall (on live o_t and goal o_goal) and Distractor Split Rate (Stage-0 Gate #4).
- H3 STE gradient check (with lambda_gaze=0) for Stage-0 Gate #2.

Example:
    python h_jepa/scripts/probe_latents.py \
        --ckpt "$HJEPA_HOME/ckpts/fourroom/fourroom_hjepa_l2_soca96/seed42/fourroom_hjepa_l2_soca96_object.ckpt" \
        --h5 "$HJEPA_HOME/fourroom_tp35_d1_val.h5" \
        --env fourroom --max-episodes 40 --out xray_fourroom.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HJEPA_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = HJEPA_DIR.parent
for p in (str(REPO_ROOT), str(HJEPA_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from models.socajepa import SocaViT, compute_representation_health

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _normalize_pixels(imgs: torch.Tensor) -> torch.Tensor:
    if imgs.dtype == torch.uint8:
        imgs = imgs.float() / 255.0
    else:
        imgs = imgs.float()
        if imgs.numel() > 0 and float(imgs.max().item()) > 1.5:
            imgs = imgs / 255.0
    mean = IMAGENET_MEAN.to(device=imgs.device, dtype=imgs.dtype)
    std = IMAGENET_STD.to(device=imgs.device, dtype=imgs.dtype)
    return (imgs - mean) / std


def _ridge_groupkfold_r2(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int = 5, alpha: float = 1.0
) -> float:
    """Episode-disjoint K-fold Ridge R^2 (closed-form normal equations, zero sklearn dependency)."""
    unique_groups = np.unique(groups)
    k = min(n_splits, len(unique_groups))
    if k < 2:
        return float("nan")
    folds = np.array_split(unique_groups, k)
    preds = np.zeros_like(y, dtype=np.float64)
    y64 = y.astype(np.float64)
    x64 = x.astype(np.float64)

    for fold_g in folds:
        val_mask = np.isin(groups, fold_g)
        tr_mask = ~val_mask
        x_tr, y_tr = x64[tr_mask], y64[tr_mask]
        x_va = x64[val_mask]
        x_mu = x_tr.mean(axis=0, keepdims=True)
        y_mu = y_tr.mean(axis=0, keepdims=True)
        xc = x_tr - x_mu
        yc = y_tr - y_mu
        d = xc.shape[1]
        w = np.linalg.solve(xc.T @ xc + alpha * np.eye(d), xc.T @ yc)
        preds[val_mask] = (x_va - x_mu) @ w + y_mu

    ss_res = np.sum((y64 - preds) ** 2)
    ss_tot = np.sum((y64 - y64.mean(axis=0, keepdims=True)) ** 2)
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def _xy_to_coarse_cell(xy: np.ndarray, env: str, coarse_grid: int = 8) -> np.ndarray:
    """Map continuous entity (x, y) into coarse cell index 0..63."""
    if env == "fourroom":
        # FourRoomDistractors coordinates are in [0, 224] pixel space (col=x, row=y).
        if float(np.max(xy)) <= 1.05 and float(np.min(xy)) >= -0.05:
            nx, ny = np.clip(xy[:, 0], 0.0, 0.9999), np.clip(xy[:, 1], 0.0, 0.9999)
        else:
            nx = np.clip(xy[:, 0] / 224.0, 0.0, 0.9999)
            ny = np.clip(xy[:, 1] / 224.0, 0.0, 0.9999)
    elif env == "pusht":
        # Push-T arena is 512x512 px.
        nx = np.clip(xy[:, 0] / 512.0, 0.0, 0.9999)
        ny = np.clip(xy[:, 1] / 512.0, 0.0, 0.9999)
    else:
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        nx = np.clip((xy[:, 0] - lo[0]) / max(hi[0] - lo[0], 1e-6), 0.0, 0.9999)
        ny = np.clip((xy[:, 1] - lo[1]) / max(hi[1] - lo[1], 1e-6), 0.0, 0.9999)
    col = np.floor(nx * coarse_grid).astype(np.int64)
    row = np.floor(ny * coarse_grid).astype(np.int64)
    return row * coarse_grid + col


def _cell_recall(split_idx: np.ndarray, target_cells: np.ndarray, radius: int = 0, grid: int = 8) -> float:
    """Fraction of frames whose target coarse cell (within L_inf ``radius``) is in ``split_idx``."""
    tr, tc = target_cells // grid, target_cells % grid
    sr, sc = split_idx // grid, split_idx % grid
    hit = (np.abs(sr - tr[:, None]) <= radius) & (np.abs(sc - tc[:, None]) <= radius)
    return float(hit.any(axis=1).mean())


def _find_soca_vit(wm) -> SocaViT | None:
    for m in wm.get_level(1).modules():
        if isinstance(m, SocaViT):
            return m
    return None


def _encode_pixel_batch(l1, batch_px: torch.Tensor) -> dict[str, torch.Tensor]:
    """Encode a batch of pixel frames ``(B, 3, H, W)`` for both ProjectedEncoder and FusionEncoder."""
    info = {"pixels": batch_px.unsqueeze(1)}
    if hasattr(l1.encoder, "pixel_encoder"):
        # AntMaze FusionEncoder: run pixel_encoder directly when proprio is absent.
        enc_out = l1.encoder.pixel_encoder.encode_info(info, key="pixels", allow_cls_token=True)
        return {
            "embed": enc_out["embed"],
            "pre_proj": enc_out.get("pre_proj", enc_out["embed"]),
            "split_indices": enc_out.get("split_indices"),
        }
    out = l1.encode(info, key="pixels")
    return {
        "embed": out["embed_0"].squeeze(1),
        "pre_proj": out.get("pre_proj_0", out["embed_0"]).squeeze(1),
        "split_indices": out["split_indices_0"].squeeze(1) if "split_indices_0" in out else None,
    }


def check_h3_ste_grad(wm, img_size: int, device: torch.device) -> float | None:
    """Gate #2 check: measure ||grad_{g_phi} L_WM|| from H3 STE alone (no IDM/KL)."""
    soca = _find_soca_vit(wm)
    if soca is None or soca.tokenizer.gaze_head is None:
        return None
    was_training = soca.training
    prev_req_grad = [(p, p.requires_grad) for p in soca.parameters()]
    try:
        for p, _ in prev_req_grad:
            p.requires_grad_(True)
        with torch.enable_grad():
            soca.train()
            soca.zero_grad(set_to_none=True)
            x = torch.randn(2, 3, img_size, img_size, device=device)
            out = soca(x)
            loss = out.last_hidden_state[:, 0].pow(2).mean()
            loss.backward()
            grads = [p.grad.detach().float() for p in soca.tokenizer.gaze_head.parameters() if p.grad is not None]
            norm = float(torch.sqrt(sum((g * g).sum() for g in grads)).item()) if grads else 0.0
            soca.zero_grad(set_to_none=True)
    finally:
        for p, req in prev_req_grad:
            p.requires_grad_(req)
        soca.train(was_training)
    return norm


def evaluate_checkpoint(
    ckpt_path: Path,
    h5_path: Path,
    *,
    env: str,
    max_episodes: int = 40,
    batch_size: int = 64,
    frameskip: int = 5,
    device: torch.device,
) -> dict:
    try:
        import hdf5plugin  # noqa: F401 - registers Blosc/LZ4/Zstd HDF5 filters
    except ImportError:
        pass
    import h5py

    wm = torch.load(ckpt_path, map_location=device, weights_only=False)
    wm.eval()
    l1 = wm.get_level(1)

    with h5py.File(h5_path, "r") as f:
        ep_len = f["ep_len"][:]
        ep_offset = f["ep_offset"][:]
        n_eps = min(int(max_episodes), len(ep_len))
        keys = set(f.keys())

        pixels_list, group_list = [], []
        target_cols = [
            c
            for c in ("xy", "agent_xy", "block_xy", "block_ori", "block_pos", "effector_pos", "distractor0_xy")
            if c in keys
        ]
        extract_pusht_state = env == "pusht" and "state" in keys and ("agent_xy" not in keys or "block_xy" not in keys)
        extract_cube_obs = env == "cube" and "observation" in keys and ("block_pos" not in keys or "effector_pos" not in keys)
        all_target_names = list(target_cols)
        if extract_pusht_state:
            for extra in ("agent_xy", "block_xy"):
                if extra not in all_target_names:
                    all_target_names.append(extra)
        if extract_cube_obs:
            for extra in ("block_pos", "effector_pos", "block_ori"):
                if extra not in all_target_names:
                    all_target_names.append(extra)

        targets = {c: [] for c in all_target_names}
        goal_pixels, goal_targets = [], {c: [] for c in all_target_names}

        for ep in range(n_eps):
            off, length = int(ep_offset[ep]), int(ep_len[ep])
            idxs = list(range(off, off + length, frameskip))
            if not idxs:
                continue
            ep_px = np.stack([f["pixels"][i] for i in idxs], axis=0)
            if ep_px.ndim == 4 and ep_px.shape[-1] == 3:
                ep_px = np.transpose(ep_px, (0, 3, 1, 2))
            pixels_list.append(ep_px)
            group_list.append(np.full(len(idxs), ep, dtype=np.int64))
            for c in target_cols:
                arr = np.stack([f[c][i] for i in idxs], axis=0)
                if arr.ndim == 1:
                    arr = arr[:, None]
                targets[c].append(arr)
                goal_targets[c].append(arr[-1:])
            if extract_pusht_state:
                st = np.stack([f["state"][i] for i in idxs], axis=0)
                if "agent_xy" not in target_cols:
                    targets["agent_xy"].append(st[:, 0:2])
                    goal_targets["agent_xy"].append(st[-1:, 0:2])
                if "block_xy" not in target_cols:
                    targets["block_xy"].append(st[:, 2:4])
                    goal_targets["block_xy"].append(st[-1:, 2:4])
            if extract_cube_obs:
                obs = np.stack([f["observation"][i] for i in idxs], axis=0)
                if "block_pos" not in target_cols:
                    targets["block_pos"].append(obs[:, 19:22])
                    goal_targets["block_pos"].append(obs[-1:, 19:22])
                if "effector_pos" not in target_cols:
                    targets["effector_pos"].append(obs[:, 12:15])
                    goal_targets["effector_pos"].append(obs[-1:, 12:15])
                if "block_ori" not in target_cols:
                    targets["block_ori"].append(obs[:, 22:28])
                    goal_targets["block_ori"].append(obs[-1:, 22:28])
            goal_pixels.append(ep_px[-1:])

    all_px = np.concatenate(pixels_list, axis=0)
    all_groups = np.concatenate(group_list, axis=0)
    all_targets = {c: np.concatenate(v, axis=0) for c, v in targets.items()}
    goal_px = np.concatenate(goal_pixels, axis=0)
    goal_tgts = {c: np.concatenate(v, axis=0) for c, v in goal_targets.items()}

    @torch.no_grad()
    def _encode_frames(px_np: np.ndarray):
        h_all, z_all, splits_all = [], [], []
        for s in range(0, len(px_np), batch_size):
            batch_px = _normalize_pixels(torch.from_numpy(px_np[s : s + batch_size]).to(device))
            out = _encode_pixel_batch(l1, batch_px)
            z_all.append(out["embed"].cpu())
            h_all.append(out["pre_proj"].cpu())
            if out["split_indices"] is not None:
                splits_all.append(out["split_indices"].cpu())
        h_cat = torch.cat(h_all, dim=0)
        z_cat = torch.cat(z_all, dim=0)
        sp_cat = torch.cat(splits_all, dim=0).numpy() if splits_all else None
        return h_cat, z_cat, sp_cat

    h_live, z_live, sp_live = _encode_frames(all_px)
    _, _, sp_goal = _encode_frames(goal_px)

    health = compute_representation_health(h_live, z_live)
    probe_r2 = {}
    for c, y in all_targets.items():
        probe_r2[f"{c}_post"] = round(_ridge_groupkfold_r2(z_live.numpy(), y, all_groups), 4)
        probe_r2[f"{c}_pre"] = round(_ridge_groupkfold_r2(h_live.numpy(), y, all_groups), 4)

    gaze_metrics = {}
    if sp_live is not None:
        agent_key = "xy" if "xy" in all_targets else ("agent_xy" if "agent_xy" in all_targets else None)
        if agent_key is not None:
            cells_live = _xy_to_coarse_cell(all_targets[agent_key], env)
            cells_goal = _xy_to_coarse_cell(goal_tgts[agent_key], env)
            gaze_metrics["agent_recall_live_exact"] = round(_cell_recall(sp_live, cells_live, radius=0), 4)
            gaze_metrics["agent_recall_live_r1"] = round(_cell_recall(sp_live, cells_live, radius=1), 4)
            gaze_metrics["agent_recall_goal_exact"] = round(_cell_recall(sp_goal, cells_goal, radius=0), 4)
            gaze_metrics["agent_recall_goal_r1"] = round(_cell_recall(sp_goal, cells_goal, radius=1), 4)
        if "block_xy" in all_targets:
            b_cells = _xy_to_coarse_cell(all_targets["block_xy"], env)
            gaze_metrics["block_recall_live_exact"] = round(_cell_recall(sp_live, b_cells, radius=0), 4)
            gaze_metrics["block_recall_live_r1"] = round(_cell_recall(sp_live, b_cells, radius=1), 4)
        if "distractor0_xy" in all_targets:
            d_cells = _xy_to_coarse_cell(all_targets["distractor0_xy"], env)
            hits = (sp_live == d_cells[:, None]).sum(axis=1) / float(sp_live.shape[1])
            gaze_metrics["distractor_split_rate"] = round(float(hits.mean()), 4)

    img_size = int(all_px.shape[-1])
    h3_grad = check_h3_ste_grad(wm, img_size, device)

    return {
        "ckpt": str(ckpt_path),
        "h5": str(h5_path),
        "num_frames": int(len(all_px)),
        "health": health,
        "probe_r2": probe_r2,
        "gaze": gaze_metrics,
        "h3_ste_grad_norm": h3_grad,
    }


def main():
    parser = argparse.ArgumentParser(description="Offline probing, SADL health, and Gaze Recall diagnostics.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--env", choices=["fourroom", "pusht", "cube", "ant"], default="fourroom")
    parser.add_argument("--max-episodes", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--frameskip", type=int, default=5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    res = evaluate_checkpoint(
        args.ckpt,
        args.h5,
        env=args.env,
        max_episodes=args.max_episodes,
        batch_size=args.batch_size,
        frameskip=args.frameskip,
        device=torch.device(args.device),
    )
    print(json.dumps(res, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
