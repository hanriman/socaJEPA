"""Matched-batch GPU VRAM, step latency, and Level-1 GFLOPs profiler for socaJEPA vs. Uniform-256.

Measures Stage-0 Gate #1 apples-to-apples on the exact target GPU (Kaggle T4 or Colab L4):
- Peak allocated & reserved GPU VRAM (GB)
- Median / p10 / p90 train step time (ms/step) with CUDA sync
- Level-1 encoder forward GFLOPs (via torch.utils.flop_counter.FlopCounterMode)
- Parameter count (M)

Example:
    python h_jepa/scripts/bench_vram_speed.py \
        --configs fourroom_hjepa_l2 fourroom_hjepa_l2_soca96 fourroom_hjepa_l2_qta88 fourroom_hjepa_l2_uniform64 \
        --batch-size 64 --amp fp16 --warmup 5 --steps 30 --out bench_t4.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

HJEPA_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = HJEPA_DIR.parent
for p in (str(REPO_ROOT), str(HJEPA_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from hjepa_utils import create_world_model, hjepa_forward


def _register_eval_resolver():
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval)


def _make_synthetic_batch(cfg, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
    img_size = int(cfg.img_size)
    frameskip = int(cfg.data.dataset.level1.frameskip)
    act_dim = int(cfg.level1.wm.action_dim) * frameskip
    # H-JEPA L2 (stride=2, window=1, history=3, rollout=1 -> 7 level-1 frames).
    l2_steps = int(cfg.level2.wm.history_size) + int(cfg.level2.wm.get("rollout_n", 1))
    seq_len = (l2_steps - 1) * int(cfg.level2.stride) + int(cfg.level2.window_size)
    batch = {
        "pixels_level1": torch.randn(batch_size, seq_len, 3, img_size, img_size, device=device),
        "action_level1": torch.randn(batch_size, seq_len, act_dim, device=device),
    }
    if cfg.level1.wm.get("use_proprio", False):
        batch["proprio_level1"] = torch.randn(
            batch_size, seq_len, int(cfg.level1.wm.proprio_dim), device=device
        )
    return batch


def _measure_l1_encoder_gflops(wm, cfg, device: torch.device) -> float:
    from torch.utils.flop_counter import FlopCounterMode

    img_size = int(cfg.img_size)
    l1_enc = wm.get_level(1).encoder
    pixel_mod = l1_enc.pixel_encoder.encoder if hasattr(l1_enc, "pixel_encoder") else l1_enc.encoder
    x = torch.randn(1, 3, img_size, img_size, device=device)
    was_training = pixel_mod.training
    pixel_mod.eval()
    try:
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            _ = pixel_mod(x)
        return float(fc.get_total_flops()) / 1e9
    finally:
        pixel_mod.train(was_training)


def benchmark_config(
    config_name: str,
    *,
    batch_size: int,
    amp: str,
    warmup: int,
    steps: int,
    grad_ckpt: bool,
    device: torch.device,
    pos_mode: str | None = None,
    readout_mode: str | None = None,
) -> dict:
    _register_eval_resolver()
    cfg_dir = str((HJEPA_DIR / "config" / "train").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name=config_name)

    enc = cfg.level1.encoder
    is_fusion = "pixel_encoder" in enc and "encoder" in enc.pixel_encoder
    vis_enc = enc.pixel_encoder.encoder if is_fusion else enc
    if grad_ckpt:
        vis_enc.gradient_checkpointing = True
    is_soca = str(vis_enc.type).lower() == "socajepa"
    if is_soca:
        if pos_mode is not None:
            vis_enc.pos_mode = pos_mode
        if readout_mode is not None:
            vis_enc.readout_mode = readout_mode
    applied_pos_mode = str(vis_enc.get("pos_mode", "sr_rope")) if is_soca else None
    applied_readout_mode = str(vis_enc.get("readout_mode", "cls")) if is_soca else None

    wm, losses = create_world_model(cfg)
    wm = wm.to(device)
    for k, v in losses.items():
        losses[k] = v.to(device)

    params_m = sum(p.numel() for p in wm.parameters()) / 1e6
    l1_gflops = _measure_l1_encoder_gflops(wm, cfg, device)

    optimizer = torch.optim.AdamW(wm.parameters(), lr=float(cfg.level1.lr), weight_decay=1e-3)
    mod = SimpleNamespace(model=wm, global_step=1, log_dict=lambda *a, **kw: None, **losses)
    batch = _make_synthetic_batch(cfg, batch_size, device)

    use_cuda = device.type == "cuda"
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "none": None}[amp]
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and amp == "fp16"))

    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    times_ms: list[float] = []
    wm.train()
    for it in range(warmup + steps):
        if use_cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=(amp_dtype is not None),
        ):
            out = hjepa_forward(mod, dict(batch), "train", cfg, normalize_batch=lambda b: None)
            loss = out["loss"]
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if use_cuda:
            torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if it >= warmup:
            times_ms.append(dt_ms)

    times_sorted = sorted(times_ms)
    n = len(times_sorted)
    median_ms = times_sorted[n // 2]
    p10_ms = times_sorted[max(0, int(0.1 * (n - 1)))]
    p90_ms = times_sorted[min(n - 1, int(0.9 * (n - 1)))]

    peak_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if use_cuda else 0.0
    peak_res_gb = torch.cuda.max_memory_reserved(device) / (1024**3) if use_cuda else 0.0

    result = {
        "config": config_name,
        "pos_mode": applied_pos_mode,
        "readout_mode": applied_readout_mode,
        "device": torch.cuda.get_device_name(device) if use_cuda else "cpu",
        "amp": amp,
        "batch_size": batch_size,
        "grad_ckpt": grad_ckpt,
        "params_m": round(params_m, 3),
        "l1_encoder_gflops": round(l1_gflops, 4),
        "median_ms": round(median_ms, 2),
        "p10_ms": round(p10_ms, 2),
        "p90_ms": round(p90_ms, 2),
        "peak_alloc_gb": round(peak_alloc_gb, 3),
        "peak_reserved_gb": round(peak_res_gb, 3),
    }

    del wm, optimizer, batch, losses
    if use_cuda:
        torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description="Profile socaJEPA vs Uniform-256 VRAM, latency, and GFLOPs.")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["fourroom_hjepa_l2", "fourroom_hjepa_l2_soca96", "fourroom_hjepa_l2_uniform64"],
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--amp", choices=["fp16", "bf16", "none"], default="fp16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--pos-mode", choices=["sr_rope", "learned_quadtree"], default=None)
    parser.add_argument("--readout-mode", choices=["cls", "attn_pool"], default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    rows = []
    for cfg_name in args.configs:
        row = benchmark_config(
            cfg_name,
            batch_size=args.batch_size,
            amp=args.amp,
            warmup=args.warmup,
            steps=args.steps,
            grad_ckpt=args.grad_ckpt,
            device=device,
            pos_mode=args.pos_mode,
            readout_mode=args.readout_mode,
        )
        rows.append(row)
        print(
            f"{row['config']:30s} | {row['params_m']:5.2f}M | {row['l1_encoder_gflops']:6.3f} GFLOPs | "
            f"{row['median_ms']:7.1f} ms/step (p10={row['p10_ms']:.1f}, p90={row['p90_ms']:.1f}) | "
            f"VRAM alloc={row['peak_alloc_gb']:.2f} GB res={row['peak_reserved_gb']:.2f} GB"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2))
        print(f"Saved profile to {args.out}")


if __name__ == "__main__":
    main()
