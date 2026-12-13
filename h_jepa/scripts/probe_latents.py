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

from data import NORMALIZER_ARTIFACT_FILENAME, load_normalizer_artifact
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
    """Episode-disjoint K-fold standardized Ridge R^2 (NaN-safe, zero sklearn dependency)."""
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    if y64.ndim == 1:
        y64 = y64[:, None]
    groups_arr = np.asarray(groups)
    valid = np.isfinite(x64).all(axis=1) & np.isfinite(y64).all(axis=1)
    x64 = x64[valid]
    y64 = y64[valid]
    groups_arr = groups_arr[valid]

    unique_groups = np.unique(groups_arr)
    k = min(n_splits, len(unique_groups))
    if k < 2 or len(x64) < 2:
        return float("nan")
    folds = np.array_split(unique_groups, k)
    preds = np.zeros_like(y64, dtype=np.float64)

    for fold_g in folds:
        val_mask = np.isin(groups_arr, fold_g)
        tr_mask = ~val_mask
        x_tr, y_tr = x64[tr_mask], y64[tr_mask]
        x_va = x64[val_mask]
        x_mu = x_tr.mean(axis=0, keepdims=True)
        x_sd = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-6)
        y_mu = y_tr.mean(axis=0, keepdims=True)
        xc = (x_tr - x_mu) / x_sd
        x_va_c = (x_va - x_mu) / x_sd
        yc = y_tr - y_mu
        d = xc.shape[1]
        w = np.linalg.solve(xc.T @ xc + alpha * np.eye(d), xc.T @ yc)
        preds[val_mask] = x_va_c @ w + y_mu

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


def _compute_gaze_distribution_stats(gaze_logits: np.ndarray, num_splits: int = 8) -> tuple[float, float]:
    """Return mean Shannon entropy (nats) and top-m softmax mass from ``(N, C)`` gaze logits."""
    z = gaze_logits.astype(np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z)
    probs = exp_z / np.maximum(exp_z.sum(axis=-1, keepdims=True), 1e-12)
    entropy = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=-1).mean()
    k = min(int(num_splits), probs.shape[1])
    top_mass = np.sort(probs, axis=-1)[:, -k:].sum(axis=-1).mean()
    return round(float(entropy), 4), round(float(top_mass), 4)


def _compute_distractor_gaze_metrics(
    split_idx: np.ndarray,
    distractor_xy: np.ndarray,
    *,
    env: str = "fourroom",
    grid: int = 8,
) -> dict[str, float]:
    """Compute multi-distractor split rate, exact d/64 chance baseline, and any-distractor recall."""
    dxy = np.asarray(distractor_xy, dtype=np.float64)
    if dxy.ndim == 2:
        dxy = dxy[:, None, :]

    split_rates: list[float] = []
    chances: list[float] = []
    recalls: list[float] = []
    m = float(split_idx.shape[1])
    num_cells = float(grid * grid)

    for n in range(dxy.shape[0]):
        valid = np.isfinite(dxy[n]).all(axis=-1)
        if not valid.any():
            continue
        cells = np.unique(_xy_to_coarse_cell(dxy[n, valid], env, coarse_grid=grid))
        in_cells = np.isin(split_idx[n], cells)
        split_rates.append(float(in_cells.sum()) / m)
        chances.append(float(len(cells)) / num_cells)
        recalls.append(float(in_cells.any()))

    if not split_rates:
        return {}
    return {
        "distractor_split_rate": round(float(np.mean(split_rates)), 4),
        "distractor_split_chance": round(float(np.mean(chances)), 4),
        "distractor_recall_any": round(float(np.mean(recalls)), 4),
    }


def _find_soca_vit(wm) -> SocaViT | None:
    for m in wm.get_level(1).modules():
        if isinstance(m, SocaViT):
            return m
    return None


def _encode_pixel_batch(
    l1,
    batch_px: torch.Tensor,
    batch_proprio: torch.Tensor | None = None,
) -> dict[str, torch.Tensor | None]:
    """Encode a batch of frames ``(B, 3, H, W)`` for ProjectedEncoder or FusionEncoder."""
    info: dict[str, torch.Tensor] = {"pixels": batch_px.unsqueeze(1)}
    if hasattr(l1.encoder, "pixel_encoder"):
        if batch_proprio is not None:
            info["proprio"] = batch_proprio.unsqueeze(1)
            out = l1.encode(info, key="pixels")
            return {
                "embed": out["embed_0"].squeeze(1),
                "pixel_embed": out["pixel_embed_0"].squeeze(1) if "pixel_embed_0" in out else None,
                "pre_proj": out.get("pre_proj_0", out["embed_0"]).squeeze(1),
                "split_indices": out["split_indices_0"].squeeze(1) if "split_indices_0" in out else None,
                "gaze_logits": out["gaze_logits_0"].squeeze(1) if "gaze_logits_0" in out else None,
            }
        # Fallback when proprio is absent (e.g. unit tests without normalizer/proprio).
        enc_out = l1.encoder.pixel_encoder.encode_info(info, key="pixels", allow_cls_token=True)
        return {
            "embed": enc_out["embed"],
            "pixel_embed": None,
            "pre_proj": enc_out.get("pre_proj", enc_out["embed"]),
            "split_indices": enc_out.get("split_indices"),
            "gaze_logits": enc_out.get("gaze_logits"),
        }
    out = l1.encode(info, key="pixels")
    return {
        "embed": out["embed_0"].squeeze(1),
        "pixel_embed": None,
        "pre_proj": out.get("pre_proj_0", out["embed_0"]).squeeze(1),
        "split_indices": out["split_indices_0"].squeeze(1) if "split_indices_0" in out else None,
        "gaze_logits": out["gaze_logits_0"].squeeze(1) if "gaze_logits_0" in out else None,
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


def _to_numpy(val) -> np.ndarray:
    if torch.is_tensor(val):
        return val.detach().cpu().numpy()
    return np.asarray(val)


def _load_pt_trajectories(
    pt_path: Path,
    *,
    env: str,
    max_episodes: int,
    frameskip: int,
    proprio_stats: dict | None,
):
    payload = torch.load(pt_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "data" in payload:
        episodes = payload["data"]
    elif isinstance(payload, list):
        episodes = payload
    else:
        raise ValueError(f"Unsupported .pt trajectory payload in {pt_path}: {type(payload).__name__}")
    episodes = episodes[: int(max_episodes)]
    if not episodes:
        raise ValueError(f"No episodes found in {pt_path}")

    sample_keys = set(episodes[0].keys())
    target_cols = [
        c
        for c in ("xy", "agent_xy", "block_xy", "block_ori", "block_pos", "effector_pos", "distractor0_xy")
        if c in sample_keys
    ]
    distractor_slot_cols = [f"distractor{i}_xy" for i in range(5) if f"distractor{i}_xy" in sample_keys]
    has_distractor_xy = env == "fourroom" and ("distractor_xy" in sample_keys or len(distractor_slot_cols) > 0)

    pixels_list, group_list, proprio_list, goal_proprio_list = [], [], [], []
    distractor_all_list: list[np.ndarray] = []
    targets = {c: [] for c in target_cols}
    goal_pixels, goal_targets = [], {c: [] for c in target_cols}

    for ep_idx, ep in enumerate(episodes):
        px = _to_numpy(ep["pixels"])
        if px.ndim == 4 and px.shape[-1] in (1, 3, 4):
            px = np.transpose(px, (0, 3, 1, 2))
        length = int(px.shape[0])
        idxs = list(range(0, length, frameskip))
        if not idxs:
            continue
        goal_idx = length - 1
        pixels_list.append(px[idxs])
        group_list.append(np.full(len(idxs), ep_idx, dtype=np.int64))
        goal_pixels.append(px[goal_idx : goal_idx + 1])

        for c in target_cols:
            arr_full = _to_numpy(ep[c])
            arr = arr_full[idxs]
            if arr.ndim == 1:
                arr = arr[:, None]
            targets[c].append(arr)
            g_arr = arr_full[goal_idx : goal_idx + 1]
            if g_arr.ndim == 1:
                g_arr = g_arr[:, None]
            goal_targets[c].append(g_arr)

        if proprio_stats is not None and "qpos" in ep and "qvel" in ep:
            qp = _to_numpy(ep["qpos"])
            qv = _to_numpy(ep["qvel"])
            proprio_list.append(np.concatenate([qp[idxs, 2:], qv[idxs]], axis=-1).astype(np.float32))
            goal_proprio_list.append(
                np.concatenate([qp[goal_idx : goal_idx + 1, 2:], qv[goal_idx : goal_idx + 1]], axis=-1).astype(np.float32)
            )

        if has_distractor_xy:
            if "distractor_xy" in ep:
                d_arr = _to_numpy(ep["distractor_xy"])[idxs]
                if d_arr.ndim == 2:
                    d_arr = d_arr.reshape(len(idxs), -1, 2)
            else:
                d_arr = np.stack(
                    [_to_numpy(ep[col])[idxs] for col in distractor_slot_cols],
                    axis=1,
                )
            distractor_all_list.append(d_arr)

    return (
        pixels_list,
        group_list,
        targets,
        goal_pixels,
        goal_targets,
        proprio_list,
        goal_proprio_list,
        distractor_all_list,
    )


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
    wm = torch.load(ckpt_path, map_location=device, weights_only=False)
    wm.eval()
    l1 = wm.get_level(1)

    proprio_stats = None
    if env == "ant" and hasattr(l1.encoder, "pixel_encoder"):
        norm_path = ckpt_path.parent / NORMALIZER_ARTIFACT_FILENAME
        if norm_path.is_file():
            artifact = load_normalizer_artifact(norm_path)
            if "proprio" in artifact.get("stats", {}):
                proprio_stats = artifact["stats"]["proprio"]
        if proprio_stats is None:
            print(
                f"[probe_latents] Warning: {norm_path} missing 'proprio' stats; probing AntMaze pixel_encoder only.",
                file=sys.stderr,
            )

    if Path(h5_path).suffix.lower() == ".pt":
        (
            pixels_list,
            group_list,
            targets,
            goal_pixels,
            goal_targets,
            proprio_list,
            goal_proprio_list,
            distractor_all_list,
        ) = _load_pt_trajectories(
            Path(h5_path),
            env=env,
            max_episodes=max_episodes,
            frameskip=frameskip,
            proprio_stats=proprio_stats,
        )
    else:
        try:
            import hdf5plugin  # noqa: F401 - registers Blosc/LZ4/Zstd HDF5 filters
        except ImportError:
            pass
        import h5py

        with h5py.File(h5_path, "r") as f:
            ep_len = f["ep_len"][:]
            ep_offset = f["ep_offset"][:]
            n_eps = min(int(max_episodes), len(ep_len))
            keys = set(f.keys())

            pixels_list, group_list, proprio_list, goal_proprio_list = [], [], [], []
            target_cols = [
                c
                for c in ("xy", "agent_xy", "block_xy", "block_ori", "block_pos", "effector_pos", "distractor0_xy")
                if c in keys
            ]
            extract_pusht_state = env == "pusht" and "state" in keys and ("agent_xy" not in keys or "block_xy" not in keys)
            extract_cube_obs = env == "cube" and "observation" in keys and ("block_pos" not in keys or "effector_pos" not in keys)
            extract_ant_proprio = proprio_stats is not None and "qpos" in keys and "qvel" in keys
            distractor_slot_cols = [f"distractor{i}_xy" for i in range(5) if f"distractor{i}_xy" in keys]
            has_distractor_xy = env == "fourroom" and ("distractor_xy" in keys or len(distractor_slot_cols) > 0)
            distractor_all_list = []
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
                goal_idx = off + length - 1
                ep_px = np.stack([f["pixels"][i] for i in idxs], axis=0)
                if ep_px.ndim == 4 and ep_px.shape[-1] == 3:
                    ep_px = np.transpose(ep_px, (0, 3, 1, 2))
                pixels_list.append(ep_px)
                group_list.append(np.full(len(idxs), ep, dtype=np.int64))

                g_px = f["pixels"][goal_idx : goal_idx + 1]
                if g_px.ndim == 4 and g_px.shape[-1] == 3:
                    g_px = np.transpose(g_px, (0, 3, 1, 2))
                goal_pixels.append(g_px)

                for c in target_cols:
                    arr = np.stack([f[c][i] for i in idxs], axis=0)
                    if arr.ndim == 1:
                        arr = arr[:, None]
                    targets[c].append(arr)
                    g_arr = np.asarray(f[c][goal_idx : goal_idx + 1])
                    if g_arr.ndim == 1:
                        g_arr = g_arr[:, None]
                    goal_targets[c].append(g_arr)
                if extract_pusht_state:
                    st = np.stack([f["state"][i] for i in idxs], axis=0)
                    g_st = np.asarray(f["state"][goal_idx : goal_idx + 1])
                    if "agent_xy" not in target_cols:
                        targets["agent_xy"].append(st[:, 0:2])
                        goal_targets["agent_xy"].append(g_st[:, 0:2])
                    if "block_xy" not in target_cols:
                        targets["block_xy"].append(st[:, 2:4])
                        goal_targets["block_xy"].append(g_st[:, 2:4])
                if extract_cube_obs:
                    obs = np.stack([f["observation"][i] for i in idxs], axis=0)
                    g_obs = np.asarray(f["observation"][goal_idx : goal_idx + 1])
                    if "block_pos" not in target_cols:
                        targets["block_pos"].append(obs[:, 19:22])
                        goal_targets["block_pos"].append(g_obs[:, 19:22])
                    if "effector_pos" not in target_cols:
                        targets["effector_pos"].append(obs[:, 12:15])
                        goal_targets["effector_pos"].append(g_obs[:, 12:15])
                    if "block_ori" not in target_cols:
                        targets["block_ori"].append(obs[:, 22:28])
                        goal_targets["block_ori"].append(g_obs[:, 22:28])
                if extract_ant_proprio:
                    qp = np.stack([f["qpos"][i] for i in idxs], axis=0)
                    qv = np.stack([f["qvel"][i] for i in idxs], axis=0)
                    proprio_list.append(np.concatenate([qp[:, 2:], qv], axis=-1).astype(np.float32))
                    g_qp = np.asarray(f["qpos"][goal_idx : goal_idx + 1])
                    g_qv = np.asarray(f["qvel"][goal_idx : goal_idx + 1])
                    goal_proprio_list.append(np.concatenate([g_qp[:, 2:], g_qv], axis=-1).astype(np.float32))
                if has_distractor_xy:
                    if "distractor_xy" in keys:
                        d_arr = np.stack([f["distractor_xy"][i] for i in idxs], axis=0)
                        if d_arr.ndim == 2:
                            d_arr = d_arr.reshape(len(idxs), -1, 2)
                    else:
                        d_arr = np.stack(
                            [np.stack([f[col][i] for i in idxs], axis=0) for col in distractor_slot_cols],
                            axis=1,
                        )
                    distractor_all_list.append(d_arr)

    all_px = np.concatenate(pixels_list, axis=0)
    all_groups = np.concatenate(group_list, axis=0)
    all_targets = {c: np.concatenate(v, axis=0) for c, v in targets.items()}
    goal_px = np.concatenate(goal_pixels, axis=0)
    goal_tgts = {c: np.concatenate(v, axis=0) for c, v in goal_targets.items()}
    distractor_all_xy = np.concatenate(distractor_all_list, axis=0) if distractor_all_list else None
    if distractor_all_xy is not None:
        dxy = np.asarray(distractor_all_xy, dtype=np.float64)
        if dxy.ndim == 2:
            dxy = dxy[:, None, :]
        valid_mask = np.isfinite(dxy).all(axis=-1)
        counts = valid_mask.sum(axis=1, keepdims=True)
        d_mean = np.full((dxy.shape[0], 2), np.nan, dtype=np.float64)
        has_any = counts[:, 0] > 0
        if has_any.any():
            d_sum = np.where(valid_mask[..., None], dxy, 0.0).sum(axis=1)
            d_mean[has_any] = d_sum[has_any] / counts[has_any]
        if int(has_any.sum()) >= 10:
            all_targets["distractor_mean_xy"] = d_mean

    all_proprio = None
    goal_proprio = None
    if proprio_list:
        p_mean = np.asarray(proprio_stats["mean"], dtype=np.float32).reshape(1, -1)
        p_std = np.asarray(proprio_stats["std"], dtype=np.float32).reshape(1, -1)
        all_proprio = np.nan_to_num((np.concatenate(proprio_list, axis=0) - p_mean) / p_std, nan=0.0, posinf=0.0, neginf=0.0)
        goal_proprio = np.nan_to_num((np.concatenate(goal_proprio_list, axis=0) - p_mean) / p_std, nan=0.0, posinf=0.0, neginf=0.0)

    @torch.no_grad()
    def _encode_frames(px_np: np.ndarray, proprio_np: np.ndarray | None = None):
        h_all, z_all, zp_all, splits_all, gaze_all = [], [], [], [], []
        for s in range(0, len(px_np), batch_size):
            batch_px = _normalize_pixels(torch.from_numpy(px_np[s : s + batch_size]).to(device))
            batch_pr = (
                torch.from_numpy(proprio_np[s : s + batch_size]).to(device=device, dtype=torch.float32)
                if proprio_np is not None
                else None
            )
            out = _encode_pixel_batch(l1, batch_px, batch_pr)
            z_all.append(out["embed"].cpu())
            if out.get("pixel_embed") is not None:
                zp_all.append(out["pixel_embed"].cpu())
            h_all.append(out["pre_proj"].cpu())
            if out["split_indices"] is not None:
                splits_all.append(out["split_indices"].cpu())
            if out["gaze_logits"] is not None:
                gaze_all.append(out["gaze_logits"].cpu())
        h_cat = torch.cat(h_all, dim=0)
        z_cat = torch.cat(z_all, dim=0)
        zp_cat = torch.cat(zp_all, dim=0) if len(zp_all) == len(z_all) and zp_all else None
        sp_cat = torch.cat(splits_all, dim=0).numpy() if splits_all else None
        gl_cat = torch.cat(gaze_all, dim=0).numpy() if gaze_all else None
        return h_cat, z_cat, zp_cat, sp_cat, gl_cat

    h_live, z_live, zp_live, sp_live, gl_live = _encode_frames(all_px, all_proprio)
    _, _, _, sp_goal, gl_goal = _encode_frames(goal_px, goal_proprio)

    health = compute_representation_health(h_live, z_live)
    health_pixel = compute_representation_health(h_live, zp_live) if zp_live is not None else None
    probe_r2 = {}
    for c, y in all_targets.items():
        probe_r2[f"{c}_post"] = round(_ridge_groupkfold_r2(z_live.numpy(), y, all_groups), 4)
        probe_r2[f"{c}_pre"] = round(_ridge_groupkfold_r2(h_live.numpy(), y, all_groups), 4)

    gaze_metrics: dict[str, float] = {}
    num_splits = int(sp_live.shape[1]) if sp_live is not None else 8
    if gl_live is not None:
        h_live_g, mass_live_g = _compute_gaze_distribution_stats(gl_live, num_splits=num_splits)
        gaze_metrics["gaze_entropy_live"] = h_live_g
        gaze_metrics["top8_mass_live"] = mass_live_g
    if gl_goal is not None:
        h_goal_g, mass_goal_g = _compute_gaze_distribution_stats(gl_goal, num_splits=num_splits)
        gaze_metrics["gaze_entropy_goal"] = h_goal_g
        gaze_metrics["top8_mass_goal"] = mass_goal_g

    if sp_live is not None and env in ("fourroom", "pusht"):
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
            b_cells_goal = _xy_to_coarse_cell(goal_tgts["block_xy"], env)
            gaze_metrics["block_recall_live_exact"] = round(_cell_recall(sp_live, b_cells, radius=0), 4)
            gaze_metrics["block_recall_live_r1"] = round(_cell_recall(sp_live, b_cells, radius=1), 4)
            gaze_metrics["block_recall_goal_exact"] = round(_cell_recall(sp_goal, b_cells_goal, radius=0), 4)
            gaze_metrics["block_recall_goal_r1"] = round(_cell_recall(sp_goal, b_cells_goal, radius=1), 4)
        if distractor_all_xy is not None:
            gaze_metrics.update(_compute_distractor_gaze_metrics(sp_live, distractor_all_xy, env=env))

    img_size = int(all_px.shape[-1])
    h3_grad = check_h3_ste_grad(wm, img_size, device)

    result = {
        "ckpt": str(ckpt_path),
        "h5": str(h5_path),
        "num_frames": int(len(all_px)),
        "health": health,
        "probe_r2": probe_r2,
        "gaze": gaze_metrics,
        "h3_ste_grad_norm": h3_grad,
    }
    if health_pixel is not None:
        result["health_pixel"] = health_pixel
    return result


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
