"""Deep offline diagnostics for saved H-JEPA / socaJEPA checkpoints on Push-T.

This is a companion to ``probe_latents.py`` and leaves that script's JSON schema
untouched. It adds the cheap follow-up checks needed when CLS Ridge R^2 collapses:

- Token-level features: mean/max over all/coarse/fine tokens and block-region
  coarse/fine token pools (geometry-aware; works for SocaViT and official HF ViT).
- Level-2 features from the saved H-JEPA hierarchy (``l2_embed`` / ``l2_pre_proj``).
- Episode-disjoint GroupKFold Ridge with a full ``alpha`` sweep, per-dimension R^2,
  pooled R^2, circular angle MAE for ``block_ori``, and a target-standardized sweep.
- kNN (k=5,15,50) and small MLP nonlinear probes with inner episode-disjoint early
  stopping, plus per-target episode-mean/between-episode variance baselines.
- Legacy-compatible ``{target}_pre`` / ``{target}_post`` Ridge R^2 keys computed
  from CLS features exactly like ``probe_latents.py`` (alpha=1).

Example:
    python h_jepa/scripts/probe_deep.py \
        --ckpt "$HJEPA_HOME/ckpts/pusht/pusht_hjepa_l2_soca96/seed42/pusht_hjepa_l2_soca96_object.ckpt" \
        --h5 "$HJEPA_HOME/pusht_expert_val.h5" --env pusht --max-episodes 0 \
        --frameskip 1 --out diag_deep_soca96_s42.json
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HJEPA_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = HJEPA_DIR.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
for p in (str(REPO_ROOT), str(HJEPA_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from models.socajepa.rope import apply_2d_rope  # noqa: E402
from probe_latents import (  # noqa: E402
    _cell_recall,
    _encode_pixel_batch,
    _find_soca_vit,
    _normalize_pixels,
    _ridge_groupkfold_r2,
    _xy_to_coarse_cell,
)

PUSHT_ARENA_SIZE = 512.0
POST_POOLED_SOURCES = (
    "token_mean_all",
    "token_mean_coarse",
    "gaze_coarse_t1",
    "gaze_plus_coarse_mean",
    "gaze_coarse_topk",
    "block_coarse_mean",
    "block_fine_mean",
)
L2_POOLED_SOURCES = ("token_mean_all", "gaze_coarse_t1", "gaze_plus_coarse_mean", "block_coarse_mean")
DEFAULT_ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
DEFAULT_NONLINEAR_FEATURES = [
    "cls_pre",
    "cls_post",
    "token_mean_all",
    "block_fine_mean",
    "block_coarse_mean",
    "l2_embed",
]
DEFAULT_KNN_KS = [5, 15, 50]


def _round(value, digits: int = 4):
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _to_numpy(value) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _as_float_targets(value, n_frames: int) -> np.ndarray:
    arr = _to_numpy(value)
    if arr.ndim == 1:
        arr = arr[:, None]
    arr = np.asarray(arr, dtype=np.float32)
    if arr.shape[0] != n_frames:
        raise ValueError(f"target has {arr.shape[0]} rows, expected {n_frames}")
    return arr


def _load_pusht_h5(path: Path, *, max_episodes: int, frameskip: int) -> dict:
    try:
        import hdf5plugin  # noqa: F401 - registers Blosc/LZ4/Zstd HDF5 filters
    except ImportError:
        pass
    import h5py

    pixels_list, groups_list = [], []
    targets: dict[str, list[np.ndarray]] = {"agent_xy": [], "block_xy": [], "block_ori": []}

    with h5py.File(path, "r") as f:
        keys = set(f.keys())
        ep_len = f["ep_len"][:]
        ep_offset = f["ep_offset"][:]
        n_eps = len(ep_len) if max_episodes <= 0 else min(int(max_episodes), len(ep_len))
        for ep in range(n_eps):
            off, length = int(ep_offset[ep]), int(ep_len[ep])
            idxs = np.arange(off, off + length, frameskip, dtype=np.int64)
            if idxs.size == 0:
                continue

            ep_px = np.asarray(f["pixels"][idxs])
            if ep_px.ndim == 4 and ep_px.shape[-1] == 3:
                pixels_list.append(ep_px.astype(np.uint8, copy=False))
            elif ep_px.ndim == 4 and ep_px.shape[1] == 3:
                pixels_list.append(np.transpose(ep_px, (0, 2, 3, 1)).astype(np.uint8, copy=False))
            else:
                raise ValueError(f"Unsupported pixel shape {ep_px.shape} in {path}")
            groups_list.append(np.full(len(idxs), ep, dtype=np.int64))

            state = np.asarray(f["state"][idxs], dtype=np.float32) if "state" in keys else None
            if "agent_xy" in keys:
                agent_xy = np.asarray(f["agent_xy"][idxs], dtype=np.float32)
            elif state is not None and state.shape[-1] >= 2:
                agent_xy = state[:, 0:2]
            else:
                agent_xy = np.full((len(idxs), 2), np.nan, dtype=np.float32)

            if "block_xy" in keys:
                block_xy = np.asarray(f["block_xy"][idxs], dtype=np.float32)
            elif state is not None and state.shape[-1] >= 4:
                block_xy = state[:, 2:4]
            else:
                block_xy = np.full((len(idxs), 2), np.nan, dtype=np.float32)

            if "block_ori" in keys:
                block_ori = np.asarray(f["block_ori"][idxs], dtype=np.float32)
            elif state is not None and state.shape[-1] >= 5:
                angle = state[:, 4].astype(np.float64)
                block_ori = np.stack([np.cos(angle), np.sin(angle)], axis=1).astype(np.float32)
            else:
                block_ori = np.full((len(idxs), 2), np.nan, dtype=np.float32)

            targets["agent_xy"].append(_as_float_targets(agent_xy, len(idxs)))
            targets["block_xy"].append(_as_float_targets(block_xy, len(idxs)))
            targets["block_ori"].append(_as_float_targets(block_ori, len(idxs)))

    if not pixels_list:
        raise ValueError(f"No episodes loaded from {path}")
    return {
        "pixels": np.concatenate(pixels_list, axis=0),
        "groups": np.concatenate(groups_list, axis=0),
        "targets": {k: np.concatenate(v, axis=0) for k, v in targets.items()},
    }


def _load_pusht_pt(path: Path, *, max_episodes: int, frameskip: int) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "data" in payload:
        episodes = payload["data"]
    elif isinstance(payload, list):
        episodes = payload
    else:
        raise ValueError(f"Unsupported .pt trajectory payload in {path}: {type(payload).__name__}")
    if max_episodes > 0:
        episodes = episodes[: int(max_episodes)]
    if not episodes:
        raise ValueError(f"No episodes found in {path}")

    pixels_list, groups_list = [], []
    targets: dict[str, list[np.ndarray]] = {"agent_xy": [], "block_xy": [], "block_ori": []}

    for ep_idx, ep in enumerate(episodes):
        if not isinstance(ep, dict):
            raise ValueError(f"Episode {ep_idx} is not a dict")
        if "pixels" in ep:
            px = _to_numpy(ep["pixels"])
        elif "observation" in ep and "pixels" in ep["observation"]:
            px = _to_numpy(ep["observation"]["pixels"])
        else:
            raise KeyError(f"Episode {ep_idx} has no 'pixels' key")
        if px.ndim == 4 and px.shape[-1] in (1, 3, 4):
            px_hwc = px
        elif px.ndim == 4 and px.shape[1] == 3:
            px_hwc = np.transpose(px, (0, 2, 3, 1))
        else:
            raise ValueError(f"Unsupported pixel shape {px.shape} in episode {ep_idx}")
        length = int(px_hwc.shape[0])
        idxs = np.arange(0, length, frameskip, dtype=np.int64)
        if idxs.size == 0:
            continue
        px_sel = px_hwc[idxs]
        if px_sel.dtype != np.uint8:
            px_sel = px_sel.astype(np.uint8, copy=False)
        pixels_list.append(px_sel)
        groups_list.append(np.full(len(idxs), ep_idx, dtype=np.int64))

        state = _to_numpy(ep["state"]) if "state" in ep else None
        if state is not None and state.ndim == 2 and state.shape[-1] >= 5:
            state_sel = state[idxs].astype(np.float32)
            agent_xy = state_sel[:, 0:2]
            block_xy = state_sel[:, 2:4]
            angle = state_sel[:, 4].astype(np.float64)
            block_ori = np.stack([np.cos(angle), np.sin(angle)], axis=1).astype(np.float32)
        else:
            if "agent_xy" in ep:
                arr = _to_numpy(ep["agent_xy"])
                if arr.ndim == 1:
                    arr = arr[:, None]
                agent_xy = arr[idxs].astype(np.float32)
            elif "proprio" in ep:
                arr = _to_numpy(ep["proprio"])
                if arr.ndim == 2 and arr.shape[-1] >= 2:
                    agent_xy = arr[idxs, 0:2].astype(np.float32)
                else:
                    agent_xy = np.full((len(idxs), 2), np.nan, dtype=np.float32)
            else:
                agent_xy = np.full((len(idxs), 2), np.nan, dtype=np.float32)

            if "block_xy" in ep:
                arr = _to_numpy(ep["block_xy"])
                if arr.ndim == 1:
                    arr = arr[:, None]
                block_xy = arr[idxs].astype(np.float32)
            elif "block_pos" in ep:
                arr = _to_numpy(ep["block_pos"])
                if arr.ndim == 1:
                    arr = arr[:, None]
                block_xy = arr[idxs, :2].astype(np.float32)
            else:
                block_xy = np.full((len(idxs), 2), np.nan, dtype=np.float32)

            if "block_ori" in ep:
                arr = _to_numpy(ep["block_ori"])
                if arr.ndim == 1:
                    arr = arr[:, None]
                arr = arr[idxs].astype(np.float32)
                if arr.shape[-1] == 2:
                    block_ori = arr
                elif arr.shape[-1] >= 1:
                    angle = arr[:, 0].astype(np.float64)
                    block_ori = np.stack([np.cos(angle), np.sin(angle)], axis=1).astype(np.float32)
                else:
                    block_ori = np.full((len(idxs), 2), np.nan, dtype=np.float32)
            else:
                block_ori = np.full((len(idxs), 2), np.nan, dtype=np.float32)

        targets["agent_xy"].append(_as_float_targets(agent_xy, len(idxs)))
        targets["block_xy"].append(_as_float_targets(block_xy, len(idxs)))
        targets["block_ori"].append(_as_float_targets(block_ori, len(idxs)))

    if not pixels_list:
        raise ValueError(f"No valid frames loaded from {path}")
    return {
        "pixels": np.concatenate(pixels_list, axis=0),
        "groups": np.concatenate(groups_list, axis=0),
        "targets": {k: np.concatenate(v, axis=0) for k, v in targets.items()},
    }


def load_dataset(path: Path, *, max_episodes: int, frameskip: int) -> dict:
    path = Path(path)
    if path.suffix.lower() == ".pt":
        return _load_pusht_pt(path, max_episodes=max_episodes, frameskip=frameskip)
    return _load_pusht_h5(path, max_episodes=max_episodes, frameskip=frameskip)


def _find_base_encoder(wm) -> tuple[nn.Module, str]:
    soca = _find_soca_vit(wm)
    if soca is not None:
        return soca, "socavit"
    l1 = wm.get_level(1)
    enc = l1.encoder
    base = getattr(enc, "encoder", None)
    if base is None and hasattr(enc, "pixel_encoder"):
        pix = enc.pixel_encoder
        base = getattr(pix, "encoder", pix)
    if base is None:
        base = enc
    return base, "generic"


def _uniform_grid_geom(num_spatial: int) -> torch.Tensor:
    grid = int(round(math.sqrt(int(num_spatial))))
    if grid * grid != int(num_spatial):
        raise ValueError(f"Non-square spatial token grid: {num_spatial} tokens")
    rows = torch.arange(grid, dtype=torch.float32)
    cols = torch.arange(grid, dtype=torch.float32)
    grid_r, grid_c = torch.meshgrid(rows, cols, indexing="ij")
    cx = (2.0 * grid_c + 1.0) / grid - 1.0
    cy = (2.0 * grid_r + 1.0) / grid - 1.0
    s = torch.zeros_like(cx)
    return torch.stack([cx, cy, s], dim=-1).reshape(grid * grid, 3)


def _normalize_xy_to_geom(xy: np.ndarray, env: str) -> np.ndarray:
    if env == "pusht":
        out = (xy.astype(np.float64) / PUSHT_ARENA_SIZE) * 2.0 - 1.0
    else:
        raise ValueError(f"Unsupported env for block-region geometry: {env}")
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def _find_level1_projector(l1) -> nn.Module | None:
    """Return the frozen Level-1 pixel projector (or FusionEncoder pixel projector)."""
    enc = getattr(l1, "encoder", None)
    if enc is None:
        return None
    if hasattr(enc, "pixel_encoder"):
        pix = enc.pixel_encoder
        proj = getattr(pix, "projector", None)
        if proj is not None:
            return proj
        return getattr(pix, "encoder", None)
    return getattr(enc, "projector", None)


@torch.no_grad()
def _l2_encode_tensor(l2, z1: torch.Tensor) -> torch.Tensor:
    l2_out = l2.encode({"embed_1": z1.unsqueeze(1)}, key="embed_1")
    return l2_out["embed_0"].squeeze(1).float()


def _find_attention_layers(base, kind: str):
    """Return the encoder block list (SocaViT blocks or HF ViT layers) for attention hooks."""
    if kind == "socavit":
        blocks = list(getattr(base, "blocks", []))
        return blocks
    # HF ViT: transformers 5.x uses ViTModel.layers; older versions use encoder.layer.
    layers = getattr(base, "layers", None)
    if layers is None:
        encoder = getattr(base, "encoder", None)
        layers = getattr(encoder, "layer", None) if encoder is not None else None
    if layers is None:
        raise RuntimeError(f"Could not locate ViT layers on {type(base).__name__}")
    return list(layers)


@torch.no_grad()
def _capture_cls_attention(
    wm,
    dataset: dict,
    *,
    env: str,
    batch_size: int,
    device: torch.device,
    radius: float = 0.25,
) -> dict:
    """Mean final-4-layer [CLS] attention mass breakdown over self/agent/block/background."""
    l1 = wm.get_level(1)
    base, kind = _find_base_encoder(wm)
    layers = _find_attention_layers(base, kind)
    is_attn_pool = (
        kind == "socavit"
        and getattr(base, "readout_mode", "cls") == "attn_pool"
        and getattr(base, "attn_pool", None) is not None
    )
    if is_attn_pool:
        layer_indices = [len(layers)]
        last_layers = []
    else:
        last_layers = list(layers[-min(4, len(layers)):])
        layer_indices = list(range(len(layers) - len(last_layers), len(layers)))

    pixels = dataset["pixels"]
    targets = dataset.get("targets", {})
    agent_xy = targets.get("agent_xy")
    block_xy = targets.get("block_xy")
    n_total = int(pixels.shape[0])

    captured: dict[str, torch.Tensor] = {}
    current: dict[str, torch.Tensor | None] = {
        "agent_geom": None,
        "block_geom": None,
    }

    def _tok_hook(module, inputs, output):
        if hasattr(output, "geom") and output.geom is not None:
            captured["geom"] = output.geom.detach()

    metric_keys = [
        "cls_self",
        "agent",
        "block",
        "background",
        "overlap",
        "spatial_total",
    ]
    if kind == "socavit":
        metric_keys.extend(["coarse", "fine"])
    accum: dict[int, dict[str, float]] = {
        idx: {k: 0.0 for k in metric_keys} for idx in layer_indices
    }
    counts: dict[int, int] = {idx: 0 for idx in layer_indices}

    def _accumulate(layer_idx: int, weights: torch.Tensor) -> None:
        # weights: (B, 1 + N_spatial), post-softmax attention from [CLS] query averaged over heads.
        B = weights.shape[0]
        if kind == "socavit":
            geom = captured.get("geom")
            if geom is None:
                raise RuntimeError("SocaViT tokenizer hook did not capture geometry")
            geom = geom.to(device=device)
            geom_xy = geom[..., :2].float()
            coarse_mask = geom[..., 2] > 0.5
            fine_mask = ~coarse_mask
        else:
            n_spatial = weights.shape[1] - 1
            grid_geom = _uniform_grid_geom(n_spatial).to(device=device)
            geom_xy = grid_geom[None, :, :2].expand(B, -1, -1)
            coarse_mask = torch.zeros((B, n_spatial), dtype=torch.bool, device=device)
            fine_mask = torch.ones((B, n_spatial), dtype=torch.bool, device=device)

        agent_geom = current["agent_geom"]
        block_geom = current["block_geom"]
        if agent_geom is not None:
            dist_agent = torch.linalg.vector_norm(geom_xy - agent_geom[:, None, :], dim=-1)
            agent_mask = torch.isfinite(dist_agent) & (dist_agent <= float(radius))
        else:
            agent_mask = torch.zeros_like(coarse_mask)
        if block_geom is not None:
            dist_block = torch.linalg.vector_norm(geom_xy - block_geom[:, None, :], dim=-1)
            block_mask = torch.isfinite(dist_block) & (dist_block <= float(radius))
        else:
            block_mask = torch.zeros_like(coarse_mask)
        background_mask = ~(agent_mask | block_mask)
        overlap_mask = agent_mask & block_mask

        self_mass = weights[:, 0]
        spatial = weights[:, 1:]
        vals = {
            "cls_self": self_mass.sum().item(),
            "agent": (spatial * agent_mask).sum().item(),
            "block": (spatial * block_mask).sum().item(),
            "background": (spatial * background_mask).sum().item(),
            "overlap": (spatial * overlap_mask).sum().item(),
            "spatial_total": spatial.sum().item(),
        }
        if kind == "socavit":
            vals["coarse"] = (spatial * coarse_mask).sum().item()
            vals["fine"] = (spatial * fine_mask).sum().item()
        for k, v in vals.items():
            accum[layer_idx][k] += float(v)
        counts[layer_idx] += int(B)

    def _soca_hook(layer_idx: int):
        def hook(module, args):
            x_in = args[0]
            rope = args[1] if len(args) > 1 else None
            with torch.no_grad():
                h = module.norm1(x_in)
                attn = module.attn
                B, N, _ = h.shape
                qkv = attn.qkv(h).reshape(B, N, 3, attn.heads, attn.head_dim).permute(2, 0, 3, 1, 4)
                q, k, _ = qkv.unbind(0)
                if rope is not None:
                    q = apply_2d_rope(q, rope)
                    k = apply_2d_rope(k, rope)
                q_cls = q[:, :, :1, :]
                logits = torch.matmul(q_cls, k.transpose(-2, -1)) * (attn.head_dim ** -0.5)
                weights = torch.softmax(logits.float(), dim=-1)[:, :, 0, :].mean(dim=1)
                _accumulate(layer_idx, weights)
        return hook

    def _hf_hook(layer_idx: int):
        def hook(module, args):
            with torch.no_grad():
                h = args[0]
                B, N, _ = h.shape
                q = module.q_proj(h).view(B, N, module.num_attention_heads, module.head_dim).transpose(1, 2)
                k = module.k_proj(h).view(B, N, module.num_attention_heads, module.head_dim).transpose(1, 2)
                q_cls = q[:, :, :1, :]
                scaling = float(getattr(module, "scaling", module.head_dim ** -0.5))
                logits = torch.matmul(q_cls, k.transpose(-2, -1)) * scaling
                weights = torch.softmax(logits.float(), dim=-1)[:, :, 0, :].mean(dim=1)
                _accumulate(layer_idx, weights)
        return hook

    def _attn_pool_hook(layer_idx: int):
        def hook(module, args):
            spatial_in = args[0]
            with torch.no_grad():
                w_spatial = module.compute_attn_weights(spatial_in)
                zeros = torch.zeros(
                    (w_spatial.shape[0], 1),
                    device=w_spatial.device,
                    dtype=w_spatial.dtype,
                )
                _accumulate(layer_idx, torch.cat([zeros, w_spatial], dim=1))
        return hook

    handles = []
    if is_attn_pool:
        handles.append(base.tokenizer.register_forward_hook(_tok_hook))
        handles.append(base.attn_pool.register_forward_pre_hook(_attn_pool_hook(layer_indices[0])))
    elif kind == "socavit":
        handles.append(base.tokenizer.register_forward_hook(_tok_hook))
        for idx, block in zip(layer_indices, last_layers):
            handles.append(block.register_forward_pre_hook(_soca_hook(idx)))
    else:
        for idx, layer in zip(layer_indices, last_layers):
            attn = getattr(layer, "attention", None)
            if attn is None:
                attn = getattr(layer, "attn", layer)
            handles.append(attn.register_forward_pre_hook(_hf_hook(idx)))

    try:
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            captured.clear()
            if agent_xy is not None:
                current["agent_geom"] = torch.from_numpy(
                    _normalize_xy_to_geom(np.asarray(agent_xy[start:end]), env)
                ).to(device=device)
            else:
                current["agent_geom"] = None
            if block_xy is not None:
                current["block_geom"] = torch.from_numpy(
                    _normalize_xy_to_geom(np.asarray(block_xy[start:end]), env)
                ).to(device=device)
            else:
                current["block_geom"] = None
            batch_np = pixels[start:end]
            imgs = torch.from_numpy(np.ascontiguousarray(batch_np)).to(device)
            if imgs.ndim != 4:
                raise ValueError(f"Expected 4D pixel batch, got {tuple(imgs.shape)}")
            if imgs.shape[-1] in (1, 3, 4) and imgs.shape[1] not in (1, 3, 4):
                imgs = imgs.permute(0, 3, 1, 2).contiguous()
            imgs = _normalize_pixels(imgs)
            _encode_pixel_batch(l1, imgs, None)
    finally:
        for handle in handles:
            handle.remove()

    per_layer = []
    for idx in layer_indices:
        n = max(counts[idx], 1)
        entry = {"layer": int(idx)}
        for k in metric_keys:
            entry[k] = _round(accum[idx][k] / n, 6)
        per_layer.append(entry)
    mean_final4 = {
        k: _round(float(np.mean([e[k] for e in per_layer])), 6) if per_layer else None
        for k in metric_keys
    }
    return {
        "num_frames": n_total,
        "radius": float(radius),
        "layers": [int(i) for i in layer_indices],
        "mean_final4": mean_final4,
        "per_layer": per_layer,
        "definitions": {
            "cls_self": "attention mass on [CLS] itself (index 0)",
            "agent": "attention mass on spatial tokens with r<=radius of normalized agent_xy",
            "block": "attention mass on spatial tokens with r<=radius of normalized block_xy",
            "background": "attention mass on spatial tokens outside agent and block regions",
            "overlap": "attention mass on tokens inside both agent and block regions",
            "spatial_total": "1 - cls_self",
            "coarse": "attention mass on coarse tokens (SocaViT only)",
            "fine": "attention mass on fine tokens (SocaViT only)",
        },
    }


@torch.no_grad()
def _capture_split_recall(
    wm,
    dataset: dict,
    *,
    env: str,
    batch_size: int,
    device: torch.device,
) -> dict | None:
    """Compare eval-mode vs train-mode live agent/block split recall for SocaViT gaze tokenizer."""
    soca = _find_soca_vit(wm)
    if soca is None or getattr(soca.tokenizer, "gaze_head", None) is None:
        return None
    targets = dataset.get("targets", {})
    agent_xy = targets.get("agent_xy")
    block_xy = targets.get("block_xy")
    if agent_xy is None or block_xy is None:
        return None
    l1 = wm.get_level(1)
    tokens = soca.tokenizer
    n_total = int(dataset["pixels"].shape[0])
    agent_cells = _xy_to_coarse_cell(np.asarray(agent_xy), env)
    block_cells = _xy_to_coarse_cell(np.asarray(block_xy), env)

    orig_modes = [(m, m.training) for m in wm.modules()]

    def _run_splits(train_mode: bool) -> np.ndarray:
        # Only the tokenizer is toggled; the rest of the model stays in eval to avoid
        # dropout or BatchNorm running-stat mutation.
        for m, mode in orig_modes:
            m.training = mode
        tokens.train(train_mode)
        parts: list[np.ndarray] = []
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            batch_np = dataset["pixels"][start:end]
            imgs = torch.from_numpy(np.ascontiguousarray(batch_np)).to(device)
            if imgs.ndim != 4:
                raise ValueError(f"Expected 4D pixel batch, got {tuple(imgs.shape)}")
            if imgs.shape[-1] in (1, 3, 4) and imgs.shape[1] not in (1, 3, 4):
                imgs = imgs.permute(0, 3, 1, 2).contiguous()
            imgs = _normalize_pixels(imgs)
            out = _encode_pixel_batch(l1, imgs, None)
            sp = out.get("split_indices")
            if sp is None:
                raise RuntimeError("Tokenizer did not return split_indices for gaze model")
            parts.append(sp.detach().cpu().numpy())
        return np.concatenate(parts, axis=0)

    def _recall_dict(splits: np.ndarray) -> dict:
        return {
            "agent_recall_exact": _round(_cell_recall(splits, agent_cells, radius=0), 6),
            "agent_recall_r1": _round(_cell_recall(splits, agent_cells, radius=1), 6),
            "block_recall_exact": _round(_cell_recall(splits, block_cells, radius=0), 6),
            "block_recall_r1": _round(_cell_recall(splits, block_cells, radius=1), 6),
        }

    try:
        eval_splits = _run_splits(False)

        cpu_rng = torch.get_rng_state()
        mps_rng = None
        if device.type == "mps" and hasattr(torch.mps, "get_rng_state"):
            mps_rng = torch.mps.get_rng_state()
        torch.manual_seed(0)
        try:
            train_splits = _run_splits(True)
        finally:
            torch.set_rng_state(cpu_rng)
            if mps_rng is not None and hasattr(torch.mps, "set_rng_state"):
                torch.mps.set_rng_state(mps_rng)
    finally:
        for m, mode in orig_modes:
            m.training = mode

    m_exploit_train = max(0, int(tokens.num_splits) - int(tokens.num_rand_splits))
    exploit_splits = train_splits[:, :m_exploit_train]
    return {
        "enabled": True,
        "num_frames": n_total,
        "grid": 8,
        "tokenizer": {
            "mode": str(getattr(tokens, "mode", "")),
            "num_splits": int(tokens.num_splits),
            "num_rand_splits": int(tokens.num_rand_splits),
        },
        "eval_mode": {
            "m_exploit": int(tokens.num_splits),
            "m_rand": 0,
            **_recall_dict(eval_splits),
        },
        "train_mode": {
            "m_exploit": int(tokens.num_splits) - int(tokens.num_rand_splits),
            "m_rand": int(tokens.num_rand_splits),
            "exploit_only_top6": _recall_dict(exploit_splits),
            "full_top8": _recall_dict(train_splits),
        },
    }


def _pool_region(
    spatial: torch.Tensor,
    dist: torch.Tensor,
    mask: torch.Tensor,
    radius: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Mean/max pool tokens of one type inside ``radius`` of block center (fallback nearest)."""
    if not bool(mask.any()):
        return None
    valid_rows = mask.any(dim=1)
    if not bool(valid_rows.all()):
        # If a sample lacks that token type, skip feature for the whole batch.
        return None
    masked_d = dist.masked_fill(~mask, float("inf"))
    nearest = masked_d.argmin(dim=1)
    sel = mask & (masked_d <= radius)
    has_sel = sel.any(dim=1)
    sel = sel.clone()
    if bool((~has_sel).any()):
        rows = torch.nonzero(~has_sel, as_tuple=False).squeeze(-1)
        sel[rows, nearest[rows]] = True
    w = sel.unsqueeze(-1).to(dtype=spatial.dtype)
    mean = (spatial * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
    maxv = spatial.masked_fill(~sel.unsqueeze(-1), -1.0e9).max(dim=1).values
    return mean, maxv


@torch.no_grad()
def _capture_features(
    wm,
    dataset: dict,
    *,
    env: str,
    batch_size: int,
    block_radius: float,
    device: torch.device,
    skip_l2: bool = False,
) -> tuple[dict[str, np.ndarray], dict]:
    l1 = wm.get_level(1)
    l2 = wm.get_level(2) if (not skip_l2 and getattr(wm, "num_levels", 1) >= 2) else None
    base, kind = _find_base_encoder(wm)
    pixels = dataset["pixels"]
    block_xy = dataset["targets"].get("block_xy")
    block_xy_valid = (
        block_xy is not None
        and env == "pusht"
        and bool(np.isfinite(np.asarray(block_xy)).all())
    )
    n_total = int(pixels.shape[0])

    captured: dict[str, torch.Tensor] = {}

    def _base_hook(module, inputs, output):
        hidden = output.last_hidden_state if hasattr(output, "last_hidden_state") else output
        if torch.is_tensor(hidden):
            captured["hidden"] = hidden.detach()
        if hasattr(output, "split_indices") and output.split_indices is not None:
            captured["split_indices"] = output.split_indices.detach()

    def _tok_hook(module, inputs, output):
        if hasattr(output, "geom") and output.geom is not None:
            captured["geom"] = output.geom.detach()
        if hasattr(output, "gaze_logits") and output.gaze_logits is not None:
            captured["gaze_logits"] = output.gaze_logits.detach()
        if hasattr(output, "split_indices") and output.split_indices is not None:
            captured["split_indices"] = output.split_indices.detach()

    handle = base.register_forward_hook(_base_hook)
    tok_handle = base.tokenizer.register_forward_hook(_tok_hook) if kind == "socavit" else None

    chunks: dict[str, list[np.ndarray]] = {}
    feature_dims: dict[str, int] = {}
    l2_error: str | None = None
    l2_enabled = l2 is not None
    projector = _find_level1_projector(l1)

    def _record(name: str, tensor: torch.Tensor):
        arr = tensor.detach().to(device="cpu", dtype=torch.float32).numpy()
        chunks.setdefault(name, []).append(arr)
        feature_dims[name] = int(arr.shape[1])

    try:
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            captured.clear()
            batch_np = pixels[start:end]
            imgs = torch.from_numpy(np.ascontiguousarray(batch_np)).to(device)
            if imgs.ndim != 4:
                raise ValueError(f"Expected 4D pixel batch, got {tuple(imgs.shape)}")
            if imgs.shape[-1] in (1, 3, 4) and imgs.shape[1] not in (1, 3, 4):
                imgs = imgs.permute(0, 3, 1, 2).contiguous()
            imgs = _normalize_pixels(imgs)
            out = _encode_pixel_batch(l1, imgs, None)

            if "hidden" not in captured:
                raise RuntimeError("Base encoder hook did not capture hidden states")
            hidden = captured["hidden"].to(device=device)
            if hidden.ndim != 3:
                raise ValueError(f"Expected hidden states (B, 1+N, D), got {tuple(hidden.shape)}")
            B = hidden.shape[0]
            spatial = hidden[:, 1:].float()
            num_spatial = int(spatial.shape[1])

            if kind == "socavit":
                geom3 = captured.get("geom")
                if geom3 is None:
                    raise RuntimeError("SocaViT tokenizer hook did not capture geometry")
                geom3 = geom3.to(device=device)
                geom_xy = geom3[..., :2].float()
                coarse_mask = geom3[..., 2] > 0.5
                fine_mask = ~coarse_mask
            else:
                grid_geom = _uniform_grid_geom(num_spatial).to(device=device)
                geom_xy = grid_geom[None, :, :2].expand(B, -1, -1)
                coarse_mask = torch.zeros((B, num_spatial), dtype=torch.bool, device=device)
                fine_mask = torch.ones((B, num_spatial), dtype=torch.bool, device=device)

            cls_pre = hidden[:, 0].float()
            cls_post = out["embed"].to(device=device).float()
            _record("cls_pre", cls_pre)
            _record("cls_post", cls_post)

            pooled_batch: dict[str, torch.Tensor] = {}
            token_mean_all = spatial.mean(dim=1)
            token_max_all = spatial.max(dim=1).values
            _record("token_mean_all", token_mean_all)
            _record("token_max_all", token_max_all)
            pooled_batch["token_mean_all"] = token_mean_all

            coarse_avail = bool(coarse_mask.any())
            fine_avail = bool(fine_mask.any())

            if coarse_avail:
                w = coarse_mask.unsqueeze(-1).to(dtype=spatial.dtype)
                c_mean = (spatial * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
                c_max = spatial.masked_fill(~coarse_mask.unsqueeze(-1), -1.0e9).max(dim=1).values
                _record("token_mean_coarse", c_mean)
                _record("token_max_coarse", c_max)
                pooled_batch["token_mean_coarse"] = c_mean

                # Parameter-free gaze-guided coarse pooling readouts (SocaViT with gaze_head).
                gaze_logits = captured.get("gaze_logits")
                if gaze_logits is not None:
                    gaze_logits = gaze_logits.to(device=device).float()
                    n_gaze = int(gaze_logits.size(1))
                    coarse_counts = coarse_mask.sum(dim=1)
                    if bool(coarse_counts.eq(n_gaze).all()) and bool(coarse_mask[:, :n_gaze].all()):
                        # QuadTree-B (Append): first 64 spatial tokens align 1:1 with gaze_logits.
                        c_spatial = spatial[:, :n_gaze, :]
                        for tau_tag, tau in (("t05", 0.5), ("t1", 1.0), ("t2", 2.0)):
                            gw = torch.softmax(gaze_logits / tau, dim=-1).unsqueeze(-1)
                            g_pool = (c_spatial * gw).sum(dim=1)
                            feat_key = f"gaze_coarse_{tau_tag}"
                            _record(feat_key, g_pool)
                            if feat_key in POST_POOLED_SOURCES:
                                pooled_batch[feat_key] = g_pool
                            if tau_tag == "t1":
                                g_blend = 0.5 * c_mean + 0.5 * g_pool
                                _record("gaze_plus_coarse_mean", g_blend)
                                pooled_batch["gaze_plus_coarse_mean"] = g_blend
                        split_idx = captured.get("split_indices")
                        if split_idx is not None:
                            split_idx = split_idx.to(device=device).long()
                            g_topk = c_spatial.gather(
                                1, split_idx.unsqueeze(-1).expand(-1, -1, c_spatial.size(-1))
                            ).mean(dim=1)
                            _record("gaze_coarse_topk", g_topk)
                            pooled_batch["gaze_coarse_topk"] = g_topk
                    elif (split_idx_qa := captured.get("split_indices")) is not None:
                        # QuadTree-A (Replace): gather unsplit coarse logits matching kept coarse tokens.
                        split_idx_qa = split_idx_qa.to(device=device).long()
                        keep = torch.ones((B, n_gaze), device=device, dtype=torch.bool)
                        keep.scatter_(1, split_idx_qa, False)
                        n_kept = int(keep.sum(dim=1)[0].item())
                        if bool(coarse_counts.eq(n_kept).all()) and bool(coarse_mask[:, :n_kept].all()):
                            c_spatial = spatial[:, :n_kept, :]
                            g_kept = gaze_logits[keep].reshape(B, n_kept)
                            for tau_tag, tau in (("t05", 0.5), ("t1", 1.0), ("t2", 2.0)):
                                gw = torch.softmax(g_kept / tau, dim=-1).unsqueeze(-1)
                                g_pool = (c_spatial * gw).sum(dim=1)
                                feat_key = f"gaze_coarse_{tau_tag}"
                                _record(feat_key, g_pool)
                                if feat_key in POST_POOLED_SOURCES:
                                    pooled_batch[feat_key] = g_pool
                                if tau_tag == "t1":
                                    g_blend = 0.5 * c_mean + 0.5 * g_pool
                                    _record("gaze_plus_coarse_mean", g_blend)
                                    pooled_batch["gaze_plus_coarse_mean"] = g_blend
            if fine_avail:
                w = fine_mask.unsqueeze(-1).to(dtype=spatial.dtype)
                f_mean = (spatial * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
                f_max = spatial.masked_fill(~fine_mask.unsqueeze(-1), -1.0e9).max(dim=1).values
                _record("token_mean_fine", f_mean)
                _record("token_max_fine", f_max)

            if block_xy_valid and block_xy is not None:
                b_np = block_xy[start:end]
                b_geom = torch.from_numpy(_normalize_xy_to_geom(b_np, env)).to(device=device)
                dist = torch.linalg.vector_norm(geom_xy - b_geom[:, None, :], dim=-1)
                if coarse_avail:
                    pooled = _pool_region(spatial, dist, coarse_mask, block_radius)
                    if pooled is not None:
                        _record("block_coarse_mean", pooled[0])
                        _record("block_coarse_max", pooled[1])
                        pooled_batch["block_coarse_mean"] = pooled[0]
                if fine_avail:
                    pooled = _pool_region(spatial, dist, fine_mask, block_radius)
                    if pooled is not None:
                        _record("block_fine_mean", pooled[0])
                        _record("block_fine_max", pooled[1])
                        pooled_batch["block_fine_mean"] = pooled[0]

            if projector is not None:
                for src_name in POST_POOLED_SOURCES:
                    if src_name not in pooled_batch:
                        continue
                    post = projector(pooled_batch[src_name].float())
                    _record(f"{src_name}_post", post.float())

            if l2_enabled and l2 is not None:
                try:
                    z1 = out["embed"].to(device=device).float()
                    if z1.ndim != 2:
                        raise ValueError(f"Expected rank-2 Z1, got {tuple(z1.shape)}")
                    l2_out = l2.encode({"embed_1": z1.unsqueeze(1)}, key="embed_1")
                    _record("l2_embed", l2_out["embed_0"].squeeze(1).float())
                    _record(
                        "l2_pre_proj",
                        l2_out.get("pre_proj_0", l2_out["embed_0"]).squeeze(1).float(),
                    )
                except Exception as exc:  # noqa: BLE001 - optional diagnostic feature
                    l2_error = f"{type(exc).__name__}: {exc}"
                    l2_enabled = False
                    print(f"[probe_deep] warning: Level-2 feature capture disabled: {l2_error}", file=sys.stderr)
    finally:
        handle.remove()
        if tok_handle is not None:
            tok_handle.remove()

    # Stat-aligned projector outputs: match each pooled pre-projector feature's per-channel
    # (mean, std) over the val set to cls_pre's (mean, std) before passing through the frozen
    # projector. This separates BatchNorm1d running-stat shift from projector weight compression.
    if projector is not None and "cls_pre" in chunks:
        cls_pre_all = np.concatenate(chunks["cls_pre"], axis=0).astype(np.float64)
        cls_mu = cls_pre_all.mean(axis=0, keepdims=True)
        cls_sd = np.maximum(cls_pre_all.std(axis=0, keepdims=True), 1e-6)
        for src_name in POST_POOLED_SOURCES:
            if src_name not in chunks:
                continue
            src_arr = np.concatenate(chunks[src_name], axis=0).astype(np.float64)
            if src_arr.shape[1] != cls_pre_all.shape[1]:
                continue
            src_mu = src_arr.mean(axis=0, keepdims=True)
            src_sd = np.maximum(src_arr.std(axis=0, keepdims=True), 1e-6)
            aligned = ((src_arr - src_mu) / src_sd * cls_sd + cls_mu).astype(np.float32)
            aligned_parts: list[np.ndarray] = []
            for start in range(0, n_total, batch_size):
                end = min(start + batch_size, n_total)
                x_batch = torch.from_numpy(np.ascontiguousarray(aligned[start:end])).to(device=device)
                z_batch = projector(x_batch.float())
                aligned_parts.append(z_batch.detach().to(device="cpu", dtype=torch.float32).numpy())
            aligned_all = np.concatenate(aligned_parts, axis=0)
            chunks[f"{src_name}_post_aligned"] = [aligned_all]
            feature_dims[f"{src_name}_post_aligned"] = int(aligned_all.shape[1])

    # Level-2 probes from raw post-projector pooled features.
    if l2_enabled and l2 is not None:
        for src_name in L2_POOLED_SOURCES:
            post_key = f"{src_name}_post"
            if post_key not in chunks:
                continue
            try:
                post_all = np.concatenate(chunks[post_key], axis=0)
                l2_parts: list[np.ndarray] = []
                for start in range(0, n_total, batch_size):
                    end = min(start + batch_size, n_total)
                    z_batch = torch.from_numpy(np.ascontiguousarray(post_all[start:end])).to(device=device)
                    l2_z = _l2_encode_tensor(l2, z_batch.float())
                    l2_parts.append(l2_z.detach().to(device="cpu", dtype=torch.float32).numpy())
                l2_all = np.concatenate(l2_parts, axis=0)
                l2_key = f"l2_from_{src_name}"
                chunks[l2_key] = [l2_all]
                feature_dims[l2_key] = int(l2_all.shape[1])
            except Exception as exc:  # noqa: BLE001 - optional diagnostic feature
                l2_error = f"{type(exc).__name__}: {exc}"
                l2_enabled = False
                print(f"[probe_deep] warning: Level-2 feature capture disabled: {l2_error}", file=sys.stderr)
                break

    features = {name: np.concatenate(parts, axis=0) for name, parts in chunks.items()}
    meta = {
        "encoder_kind": kind,
        "num_frames": n_total,
        "feature_dims": feature_dims,
        "l2_error": l2_error,
        "num_spatial_tokens": int(hidden.shape[1] - 1),
        "projector_found": projector is not None,
    }
    return features, meta


def _group_folds(groups: np.ndarray, n_splits: int) -> list[np.ndarray]:
    unique_groups = np.unique(groups)
    k = min(int(n_splits), len(unique_groups))
    if k < 2:
        return []
    return list(np.array_split(unique_groups, k))


def _target_metrics_from_preds(y: np.ndarray, pred: np.ndarray) -> tuple[float, list[float]]:
    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
        pred = pred[:, None]
    mean = y.mean(axis=0, keepdims=True)
    ss_tot_dim = ((y - mean) ** 2).sum(axis=0)
    ss_res_dim = ((y - pred) ** 2).sum(axis=0)
    per_dim = []
    for r, t in zip(ss_res_dim, ss_tot_dim):
        per_dim.append(float(1.0 - r / t) if t > 1e-12 else float("nan"))
    ss_tot = float(ss_tot_dim.sum())
    pooled = float(1.0 - ss_res_dim.sum() / ss_tot) if ss_tot > 1e-12 else float("nan")
    return pooled, per_dim


def _circular_mae_deg(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.ndim != 2 or y_pred.ndim != 2 or y_true.shape[1] != 2 or y_pred.shape[1] != 2:
        return None
    ang_t = np.arctan2(y_true[:, 1], y_true[:, 0])
    ang_p = np.arctan2(y_pred[:, 1], y_pred[:, 0])
    diff = np.abs(np.arctan2(np.sin(ang_p - ang_t), np.cos(ang_p - ang_t)))
    return float(np.degrees(diff).mean())


def _ridge_alpha_sweep(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    alphas: list[float],
    *,
    n_splits: int = 5,
    target_name: str = "",
) -> dict:
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    if y64.ndim == 1:
        y64 = y64[:, None]
    groups_arr = np.asarray(groups)
    valid = np.isfinite(x64).all(axis=1) & np.isfinite(y64).all(axis=1)
    x64 = x64[valid]
    y64 = y64[valid]
    groups_arr = groups_arr[valid]
    n = len(x64)
    t = y64.shape[1]

    empty = {
        "best_alpha": None,
        "best_r2": None,
        "per_dim_r2": None,
        "r2_by_alpha": {},
        "per_dim_r2_by_alpha": {},
        "target_standardized": {
            "best_alpha": None,
            "best_r2": None,
            "per_dim_r2": None,
            "r2_by_alpha": {},
            "per_dim_r2_by_alpha": {},
        },
        "n_valid": int(n),
        "n_groups": int(len(np.unique(groups_arr))),
    }
    folds = _group_folds(groups_arr, n_splits)
    if len(x64) < 2 or not folds:
        if target_name == "block_ori":
            empty["circular_mae_deg_best"] = None
            empty["target_standardized"]["circular_mae_deg_best"] = None
        return empty

    preds_raw = {float(a): np.full((n, t), np.nan, dtype=np.float64) for a in alphas}
    preds_std = {float(a): np.full((n, t), np.nan, dtype=np.float64) for a in alphas}

    for fold_groups in folds:
        val_mask = np.isin(groups_arr, fold_groups)
        tr_mask = ~val_mask
        if not val_mask.any() or not tr_mask.any():
            continue
        x_tr, y_tr = x64[tr_mask], y64[tr_mask]
        x_va = x64[val_mask]
        x_mu = x_tr.mean(axis=0, keepdims=True)
        x_sd = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-6)
        x_tr_c = (x_tr - x_mu) / x_sd
        x_va_c = (x_va - x_mu) / x_sd

        y_mu = y_tr.mean(axis=0, keepdims=True)
        y_sd = np.maximum(y_tr.std(axis=0, keepdims=True), 1e-6)
        y_raw_c = y_tr - y_mu
        y_std_c = y_raw_c / y_sd

        gram = x_tr_c.T @ x_tr_c
        rhs_raw = x_tr_c.T @ y_raw_c
        rhs_std = x_tr_c.T @ y_std_c

        for a in alphas:
            a = float(a)
            mat = gram + a * np.eye(x_tr_c.shape[1], dtype=np.float64)
            try:
                w_raw = np.linalg.solve(mat, rhs_raw)
                w_std = np.linalg.solve(mat, rhs_std)
            except np.linalg.LinAlgError:
                w_raw = np.linalg.lstsq(mat, rhs_raw, rcond=None)[0]
                w_std = np.linalg.lstsq(mat, rhs_std, rcond=None)[0]
            preds_raw[a][val_mask] = x_va_c @ w_raw + y_mu
            preds_std[a][val_mask] = (x_va_c @ w_std) * y_sd + y_mu

    def _summarize(preds_dict: dict[float, np.ndarray]) -> dict:
        r2_pool: dict[float, float] = {}
        r2_dim: dict[float, list[float]] = {}
        for a in alphas:
            a = float(a)
            pooled, per_dim = _target_metrics_from_preds(y64, preds_dict[a])
            r2_pool[a] = pooled
            r2_dim[a] = per_dim
        best_a = None
        best_val = -math.inf
        for a in alphas:
            a = float(a)
            val = r2_pool[a]
            if math.isfinite(val) and val > best_val:
                best_val = val
                best_a = a
        if best_a is None:
            best_a = float(alphas[0])
        out = {
            "best_alpha": best_a,
            "best_r2": _round(r2_pool[best_a]),
            "per_dim_r2": [_round(v) for v in r2_dim[best_a]],
            "r2_by_alpha": {str(a): _round(r2_pool[float(a)]) for a in alphas},
            "per_dim_r2_by_alpha": {
                str(a): [_round(v) for v in r2_dim[float(a)]] for a in alphas
            },
        }
        if target_name == "block_ori":
            out["circular_mae_deg_best"] = _round(_circular_mae_deg(y64, preds_dict[best_a]), 3)
        return out

    raw_summary = _summarize(preds_raw)
    std_summary = _summarize(preds_std)
    result = {
        "best_alpha": raw_summary["best_alpha"],
        "best_r2": raw_summary["best_r2"],
        "per_dim_r2": raw_summary["per_dim_r2"],
        "r2_by_alpha": raw_summary["r2_by_alpha"],
        "per_dim_r2_by_alpha": raw_summary["per_dim_r2_by_alpha"],
        "target_standardized": std_summary,
        "n_valid": int(n),
        "n_groups": int(len(np.unique(groups_arr))),
    }
    if target_name == "block_ori":
        result["circular_mae_deg_best"] = raw_summary.get("circular_mae_deg_best")
    return result


def _target_diagnostics(targets: dict[str, np.ndarray], groups: np.ndarray) -> dict:
    out: dict[str, dict] = {}
    unique_groups = np.unique(groups)
    for name, arr in targets.items():
        y = np.asarray(arr, dtype=np.float64)
        if y.ndim == 1:
            y = y[:, None]
        valid = np.isfinite(y).all(axis=1)
        y = y[valid]
        g = np.asarray(groups)[valid]
        if len(y) == 0:
            out[name] = {"valid_frames": 0}
            continue
        mean = y.mean(axis=0)
        std = y.std(axis=0)
        total_ss_dim = ((y - mean) ** 2).sum(axis=0)
        within_ss_dim = np.zeros(y.shape[1], dtype=np.float64)
        group_sizes = []
        for grp in np.unique(g):
            yg = y[g == grp]
            group_sizes.append(len(yg))
            within_ss_dim += ((yg - yg.mean(axis=0)) ** 2).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            between_frac_dim = 1.0 - within_ss_dim / total_ss_dim
            within_frac_dim = within_ss_dim / total_ss_dim
        total_ss = float(total_ss_dim.sum())
        within_ss = float(within_ss_dim.sum())
        between_frac_pool = 1.0 - within_ss / total_ss if total_ss > 1e-12 else float("nan")
        within_frac_pool = within_ss / total_ss if total_ss > 1e-12 else float("nan")
        out[name] = {
            "valid_frames": int(len(y)),
            "num_episodes": int(len(np.unique(g))),
            "dims": int(y.shape[1]),
            "mean": [_round(v) for v in mean],
            "std": [_round(v) for v in std],
            "min": [_round(v) for v in y.min(axis=0)],
            "max": [_round(v) for v in y.max(axis=0)],
            "between_episode_var_fraction_per_dim": [_round(v) for v in between_frac_dim],
            "within_episode_var_fraction_per_dim": [_round(v) for v in within_frac_dim],
            "between_episode_var_fraction_pooled": _round(between_frac_pool),
            "within_episode_var_fraction_pooled": _round(within_frac_pool),
            "oracle_episode_mean_r2_pooled": _round(between_frac_pool),
            "oracle_episode_mean_r2_per_dim": [_round(v) for v in between_frac_dim],
            "episodes": int(len(unique_groups)),
            "episode_lengths_min": int(min(group_sizes)) if group_sizes else 0,
            "episode_lengths_max": int(max(group_sizes)) if group_sizes else 0,
        }
    return out


def _knn_probe(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    ks: list[int],
    *,
    n_splits: int = 5,
    target_name: str = "",
    device: torch.device | None = None,
) -> dict:
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    if y64.ndim == 1:
        y64 = y64[:, None]
    groups_arr = np.asarray(groups)
    valid = np.isfinite(x64).all(axis=1) & np.isfinite(y64).all(axis=1)
    x64 = x64[valid]
    y64 = y64[valid]
    groups_arr = groups_arr[valid]
    n = len(x64)
    t = y64.shape[1]
    ks = [int(k) for k in ks]
    preds = {k: np.full((n, t), np.nan, dtype=np.float64) for k in ks}
    folds = _group_folds(groups_arr, n_splits)
    if len(x64) < 2 or not folds:
        return {"ks": ks, "by_k": {}, "best_k": None, "best_r2": None}
    if device is None:
        device = torch.device("cpu")
    min_train_size = n

    for fold_groups in folds:
        val_mask = np.isin(groups_arr, fold_groups)
        tr_mask = ~val_mask
        if not val_mask.any() or not tr_mask.any():
            continue
        min_train_size = min(min_train_size, int(tr_mask.sum()))
        x_tr, y_tr = x64[tr_mask], y64[tr_mask]
        x_va = x64[val_mask]
        x_mu = x_tr.mean(axis=0, keepdims=True)
        x_sd = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-6)
        x_tr_c = ((x_tr - x_mu) / x_sd).astype(np.float32)
        x_va_c = ((x_va - x_mu) / x_sd).astype(np.float32)
        x_tr_t = torch.from_numpy(x_tr_c).to(device)
        y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)
        x_tr_sq = (x_tr_t * x_tr_t).sum(dim=1, keepdim=True)
        max_k = min(max(ks), len(x_tr_t))
        ks_eff = {k: min(k, max_k) for k in ks}
        n_val = len(x_va_c)
        mem_budget = 10_000_000
        chunk = max(32, min(1024, int(mem_budget / max(len(x_tr_t), 1))))
        va_indices = np.nonzero(val_mask)[0]
        for start in range(0, n_val, chunk):
            end = min(start + chunk, n_val)
            xv = torch.from_numpy(x_va_c[start:end]).to(device)
            d2 = xv.pow(2).sum(dim=1, keepdim=True) + x_tr_sq.T - 2.0 * (xv @ x_tr_t.T)
            d2 = d2.clamp_min(0.0)
            idx = torch.topk(d2, k=max_k, dim=1, largest=False).indices
            for k in ks:
                ke = ks_eff[k]
                neigh_y = y_tr_t[idx[:, :ke]].mean(dim=1)
                preds[k][va_indices[start:end]] = neigh_y.detach().cpu().numpy()

    by_k: dict[str, dict] = {}
    best_k = None
    best_r2 = -math.inf
    for k in ks:
        pooled, per_dim = _target_metrics_from_preds(y64, preds[k])
        item = {
            "k_effective": min(k, min_train_size),
            "r2": _round(pooled),
            "per_dim_r2": [_round(v) for v in per_dim],
        }
        if target_name == "block_ori":
            item["circular_mae_deg"] = _round(_circular_mae_deg(y64, preds[k]), 3)
        by_k[str(k)] = item
        if math.isfinite(pooled) and pooled > best_r2:
            best_r2 = pooled
            best_k = k
    return {
        "ks": ks,
        "by_k": by_k,
        "best_k": best_k,
        "best_r2": _round(best_r2) if best_k is not None else None,
    }


def _mlp_predict(model: nn.Module, x_t: torch.Tensor, batch_size: int = 2048) -> torch.Tensor:
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(x_t), batch_size):
            outs.append(model(x_t[i : i + batch_size]))
    return torch.cat(outs, dim=0)


def _mlp_probe(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    *,
    target_name: str = "",
    device: torch.device | None = None,
    n_splits: int = 5,
    max_epochs: int = 30,
    patience: int = 7,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 0,
) -> dict:
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    if y64.ndim == 1:
        y64 = y64[:, None]
    groups_arr = np.asarray(groups)
    valid = np.isfinite(x64).all(axis=1) & np.isfinite(y64).all(axis=1)
    x64 = x64[valid]
    y64 = y64[valid]
    groups_arr = groups_arr[valid]
    n, d = x64.shape
    t = y64.shape[1]
    if device is None:
        device = torch.device("cpu")
    folds = _group_folds(groups_arr, n_splits)
    if n < 2 or not folds:
        return {
            "best_r2": None,
            "per_dim_r2": None,
            "circular_mae_deg": None,
            "epochs_trained": [],
            "config": {
                "hidden_dims": [128, 64],
                "batch_size": batch_size,
                "max_epochs": max_epochs,
                "patience": patience,
                "lr": lr,
                "weight_decay": weight_decay,
            },
        }

    preds = np.full((n, t), np.nan, dtype=np.float64)
    epochs_used: list[int] = []

    class _SmallMLP(nn.Module):
        def __init__(self, in_dim: int, out_dim: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, 128),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(128, 64),
                nn.GELU(),
                nn.Linear(64, out_dim),
            )

        def forward(self, x_in):
            return self.net(x_in)

    for fold_idx, fold_groups in enumerate(folds):
        val_mask = np.isin(groups_arr, fold_groups)
        tr_mask = ~val_mask
        if not val_mask.any() or not tr_mask.any():
            continue
        x_tr, y_tr = x64[tr_mask], y64[tr_mask]
        x_va, y_va = x64[val_mask], y64[val_mask]
        g_tr = groups_arr[tr_mask]
        x_mu = x_tr.mean(axis=0, keepdims=True)
        x_sd = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-6)
        y_mu = y_tr.mean(axis=0, keepdims=True)
        y_sd = np.maximum(y_tr.std(axis=0, keepdims=True), 1e-6)
        x_tr_c = ((x_tr - x_mu) / x_sd).astype(np.float32)
        x_va_c = ((x_va - x_mu) / x_sd).astype(np.float32)
        y_tr_c = ((y_tr - y_mu) / y_sd).astype(np.float32)
        y_va_c = ((y_va - y_mu) / y_sd).astype(np.float32)

        unique_tr = np.unique(g_tr)
        inner_val_groups: np.ndarray | None = None
        inner_train_groups = unique_tr
        if len(unique_tr) >= 2:
            rng = np.random.default_rng(seed + 1009 * fold_idx)
            perm = rng.permutation(unique_tr)
            n_inner_val = max(1, int(round(0.15 * len(unique_tr))))
            n_inner_val = min(n_inner_val, len(unique_tr) - 1)
            inner_val_groups = perm[:n_inner_val]
            inner_train_groups = perm[n_inner_val:]

        if inner_val_groups is not None:
            inner_val_mask = np.isin(g_tr, inner_val_groups)
            inner_tr_mask = ~inner_val_mask
            x_it, y_it = x_tr_c[inner_tr_mask], y_tr_c[inner_tr_mask]
            x_iv, y_iv = x_tr_c[inner_val_mask], y_tr_c[inner_val_mask]
        else:
            inner_val_mask = np.zeros(len(x_tr_c), dtype=bool)
            inner_tr_mask = np.ones(len(x_tr_c), dtype=bool)
            x_it, y_it = x_tr_c, y_tr_c
            x_iv, y_iv = x_tr_c, y_tr_c

        if len(x_it) == 0:
            x_it, y_it = x_tr_c, y_tr_c
        if len(x_iv) == 0:
            x_iv, y_iv = x_tr_c, y_tr_c

        torch.manual_seed(seed + fold_idx)
        model = _SmallMLP(d, t).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        x_it_t = torch.from_numpy(np.ascontiguousarray(x_it)).to(device)
        y_it_t = torch.from_numpy(np.ascontiguousarray(y_it)).to(device)
        x_iv_t = torch.from_numpy(np.ascontiguousarray(x_iv)).to(device)
        y_iv_t = torch.from_numpy(np.ascontiguousarray(y_iv)).to(device)

        best_state = None
        best_loss = math.inf
        best_epoch = 0
        bad_epochs = 0
        epochs_run = 0
        for epoch in range(1, int(max_epochs) + 1):
            model.train()
            perm = torch.randperm(len(x_it_t), device=device)
            for start in range(0, len(x_it_t), batch_size):
                idx = perm[start : start + batch_size]
                xb = x_it_t[idx]
                yb = y_it_t[idx]
                opt.zero_grad(set_to_none=True)
                loss = F.mse_loss(model(xb), yb)
                loss.backward()
                opt.step()
            epochs_run = epoch
            if inner_val_groups is not None:
                with torch.no_grad():
                    pred_iv = _mlp_predict(model, x_iv_t)
                    val_loss = float(F.mse_loss(pred_iv, y_iv_t).item())
                if math.isfinite(val_loss) and val_loss < best_loss - 1e-6:
                    best_loss = val_loss
                    best_epoch = epoch
                    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
                    bad_epochs = 0
                else:
                    bad_epochs += 1
                    if bad_epochs >= int(patience):
                        break
            else:
                best_epoch = epoch
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        epochs_used.append(int(best_epoch if inner_val_groups is not None else epochs_run))

        x_va_t = torch.from_numpy(np.ascontiguousarray(x_va_c)).to(device)
        pred_std = _mlp_predict(model, x_va_t).detach().cpu().numpy().astype(np.float64)
        pred_raw = pred_std * y_sd + y_mu
        preds[val_mask] = pred_raw

    pooled, per_dim = _target_metrics_from_preds(y64, preds)
    result = {
        "best_r2": _round(pooled),
        "per_dim_r2": [_round(v) for v in per_dim],
        "epochs_trained": epochs_used,
        "config": {
            "hidden_dims": [128, 64],
            "batch_size": batch_size,
            "max_epochs": max_epochs,
            "patience": patience,
            "lr": lr,
            "weight_decay": weight_decay,
        },
    }
    if target_name == "block_ori":
        result["circular_mae_deg"] = _round(_circular_mae_deg(y64, preds), 3)
    return result


def evaluate_deep_checkpoint(
    ckpt_path: Path,
    data_path: Path,
    *,
    env: str = "pusht",
    max_episodes: int = 0,
    batch_size: int = 64,
    frameskip: int = 1,
    alphas: list[float] | None = None,
    features: list[str] | None = None,
    skip_l2: bool = False,
    skip_nonlinear: bool = False,
    nonlinear_features: list[str] | None = None,
    knn_ks: list[int] | None = None,
    mlp_max_epochs: int = 30,
    mlp_patience: int = 7,
    block_radius: float = 0.25,
    n_splits: int = 5,
    cls_attn: bool = False,
    device: torch.device | None = None,
) -> dict:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if alphas is None:
        alphas = list(DEFAULT_ALPHAS)
    if nonlinear_features is None:
        nonlinear_features = list(DEFAULT_NONLINEAR_FEATURES)
    if knn_ks is None:
        knn_ks = list(DEFAULT_KNN_KS)

    dataset = load_dataset(Path(data_path), max_episodes=max_episodes, frameskip=frameskip)
    wm = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
    wm.eval()
    if hasattr(wm, "requires_grad_"):
        wm.requires_grad_(False)

    captured, meta = _capture_features(
        wm,
        dataset,
        env=env,
        batch_size=batch_size,
        block_radius=block_radius,
        device=device,
        skip_l2=skip_l2,
    )

    cls_attention = None
    split_recall = None
    if cls_attn:
        cls_attention = _capture_cls_attention(
            wm,
            dataset,
            env=env,
            batch_size=batch_size,
            device=device,
            radius=block_radius,
        )
        split_recall = _capture_split_recall(
            wm,
            dataset,
            env=env,
            batch_size=batch_size,
            device=device,
        )

    groups = dataset["groups"]
    targets = dataset["targets"]
    all_feature_names = list(captured.keys())
    selected_features = list(features) if features else all_feature_names
    selected_features = [f for f in selected_features if f in captured]

    target_diag = _target_diagnostics(targets, groups)

    legacy_probe_r2: dict[str, float | None] = {}
    if "cls_pre" in captured and "cls_post" in captured:
        for name, y in targets.items():
            legacy_probe_r2[f"{name}_pre"] = _round(
                _ridge_groupkfold_r2(captured["cls_pre"], y, groups), 4
            )
            legacy_probe_r2[f"{name}_post"] = _round(
                _ridge_groupkfold_r2(captured["cls_post"], y, groups), 4
            )

    deep: dict[str, dict] = {}
    for feat_name in selected_features:
        x = captured[feat_name]
        deep[feat_name] = {}
        for target_name, y in targets.items():
            deep[feat_name][target_name] = _ridge_alpha_sweep(
                x,
                y,
                groups,
                alphas,
                n_splits=n_splits,
                target_name=target_name,
            )

    nonlinear: dict[str, dict] = {}
    if not skip_nonlinear:
        for feat_name in nonlinear_features:
            if feat_name not in captured:
                continue
            x = captured[feat_name]
            nonlinear[feat_name] = {}
            for target_name, y in targets.items():
                knn_res = _knn_probe(
                    x,
                    y,
                    groups,
                    knn_ks,
                    n_splits=n_splits,
                    target_name=target_name,
                    device=device,
                )
                mlp_res = _mlp_probe(
                    x,
                    y,
                    groups,
                    target_name=target_name,
                    device=device,
                    n_splits=n_splits,
                    max_epochs=mlp_max_epochs,
                    patience=mlp_patience,
                )
                nonlinear[feat_name][target_name] = {"knn": knn_res, "mlp": mlp_res}

    result = {
        "ckpt": str(ckpt_path),
        "h5": str(data_path),
        "env": env,
        "num_frames": int(dataset["pixels"].shape[0]),
        "num_episodes": int(len(np.unique(groups))),
        "frameskip": int(frameskip),
        "max_episodes": int(max_episodes),
        "config": {
            "alphas": [float(a) for a in alphas],
            "features": selected_features,
            "skip_l2": bool(skip_l2),
            "skip_nonlinear": bool(skip_nonlinear),
            "nonlinear_features": [f for f in nonlinear_features if f in captured]
            if not skip_nonlinear
            else [],
            "knn_ks": [int(k) for k in knn_ks],
            "mlp_max_epochs": int(mlp_max_epochs),
            "mlp_patience": int(mlp_patience),
            "block_radius": float(block_radius),
            "n_splits": int(n_splits),
            "cls_attn": bool(cls_attn),
            "device": str(device),
        },
        "feature_meta": meta,
        "targets": target_diag,
        "legacy_probe_r2": legacy_probe_r2,
        "deep": deep,
        "nonlinear": nonlinear,
        "cls_attention": cls_attention,
        "split_recall": split_recall,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description="Deep offline probing diagnostics for Push-T checkpoints.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--h5", type=Path, required=True, help="Validation .h5 or .pt trajectories")
    parser.add_argument("--env", choices=["pusht"], default="pusht")
    parser.add_argument("--max-episodes", type=int, default=0, help="0 = all validation episodes")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--frameskip", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--alphas", nargs="+", type=float, default=list(DEFAULT_ALPHAS))
    parser.add_argument("--features", nargs="+", default=None)
    parser.add_argument("--skip-l2", action="store_true")
    parser.add_argument("--skip-nonlinear", action="store_true")
    parser.add_argument("--nonlinear-features", nargs="+", default=list(DEFAULT_NONLINEAR_FEATURES))
    parser.add_argument("--knn-ks", nargs="+", type=int, default=list(DEFAULT_KNN_KS))
    parser.add_argument("--mlp-max-epochs", type=int, default=30)
    parser.add_argument("--mlp-patience", type=int, default=7)
    parser.add_argument("--block-radius", type=float, default=0.25)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument(
        "--cls-attn",
        action="store_true",
        help="Include final-4-layer [CLS] attention mass breakdown and SocaViT split-recall diagnostics.",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    res = evaluate_deep_checkpoint(
        args.ckpt,
        args.h5,
        env=args.env,
        max_episodes=args.max_episodes,
        batch_size=args.batch_size,
        frameskip=args.frameskip,
        alphas=args.alphas,
        features=args.features,
        skip_l2=args.skip_l2,
        skip_nonlinear=args.skip_nonlinear,
        nonlinear_features=args.nonlinear_features,
        knn_ks=args.knn_ks,
        mlp_max_epochs=args.mlp_max_epochs,
        mlp_patience=args.mlp_patience,
        block_radius=args.block_radius,
        n_splits=args.n_splits,
        cls_attn=args.cls_attn,
        device=torch.device(args.device),
    )
    text = json.dumps(res, indent=2, allow_nan=False)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)


if __name__ == "__main__":
    main()
