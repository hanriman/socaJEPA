"""Generate publication-style training, profiling, X-ray, and OOD visual dashboards for notebooks.

Outputs crisp PNG figures to ``--out-dir`` so Kaggle/Colab notebooks can both display them
inline (via ``IPython.display.Image``) and archive them in the session zip / Google Drive.
All inputs are optional; missing files are skipped gracefully.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any


def _load_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#fafafa",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
        }
    )
    return plt


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _read_lightning_metrics_csv(run_dir: Path) -> dict[str, tuple[list[float], list[float]]]:
    """Read the latest Lightning/spt metrics.csv into ``col -> (steps, values)``."""
    candidates = list(run_dir.glob("lightning_logs/version_*/metrics.csv")) + list(
        run_dir.glob("spt/runs/**/metrics.csv")
    )
    candidates = sorted(candidates, key=lambda p: p.stat().st_mtime)
    if not candidates:
        return {}
    csv_path = candidates[-1]
    series: dict[str, tuple[list[float], list[float]]] = {}
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            step = _to_float(row.get("step"))
            if step is None:
                step = float(row_idx)
            for k, v in row.items():
                if k in ("step", "epoch") or not k:
                    continue
                fv = _to_float(v)
                if fv is None:
                    continue
                xs, ys = series.setdefault(k, ([], []))
                xs.append(step)
                ys.append(fv)
    return series


def _load_yaml_or_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    text = path.read_text()
    if path.suffix == ".json":
        return json.loads(text)
    try:
        import yaml

        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else None
    except Exception:
        # Fallback regex extraction for simple key: value YAML (zero extra deps)
        out: dict[str, Any] = {}
        for line in text.splitlines():
            m = re.match(r"^([a-zA-Z0-9_]+):\s*([0-9.eE+-]+)\s*$", line.strip())
            if m:
                out[m.group(1)] = float(m.group(2))
        return out or None


def plot_profile_bar(profile_json: Path, out_path: Path) -> Path | None:
    if not profile_json.is_file():
        return None
    rows = json.loads(profile_json.read_text())
    if not rows:
        return None

    plt = _load_matplotlib()
    labels = [r["config"].replace("_hjepa_l2", "").replace("_", "\n") for r in rows]
    x = list(range(len(rows)))
    alloc = [r.get("peak_alloc_gb", 0.0) for r in rows]
    reserved = [r.get("peak_reserved_gb", 0.0) for r in rows]
    med_ms = [r.get("median_ms", 0.0) for r in rows]
    err_lo = [max(0.0, r.get("median_ms", 0.0) - r.get("p10_ms", r.get("median_ms", 0.0))) for r in rows]
    err_hi = [max(0.0, r.get("p90_ms", r.get("median_ms", 0.0)) - r.get("median_ms", 0.0)) for r in rows]
    gflops = [r.get("l1_encoder_gflops", 0.0) for r in rows]

    device_label = rows[0].get("device", "GPU")
    bs = rows[0].get("batch_size", "?")
    amp = rows[0].get("amp", "?")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), dpi=150)

    # Panel 1: VRAM
    w = 0.36
    b1 = axes[0].bar([i - w / 2 for i in x], alloc, width=w, label="Peak Alloc", color="#2563eb")
    b2 = axes[0].bar([i + w / 2 for i in x], reserved, width=w, label="Peak Reserved", color="#93c5fd")
    axes[0].set_title("Peak GPU VRAM (GB)")
    axes[0].set_xticks(x, labels, fontsize=8)
    axes[0].set_ylabel("GB")
    axes[0].legend(frameon=False, fontsize=8)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        if h > 0:
            axes[0].text(bar.get_x() + bar.get_width() / 2, h, f"{h:.2f}", ha="center", va="bottom", fontsize=7)

    # Panel 2: Step Latency
    bars = axes[1].bar(x, med_ms, yerr=[err_lo, err_hi], capsize=4, color="#059669", alpha=0.9)
    axes[1].set_title("Train Step Latency (ms/step, p10–p90)")
    axes[1].set_xticks(x, labels, fontsize=8)
    axes[1].set_ylabel("ms / step")
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h, f"{h:.0f}", ha="center", va="bottom", fontsize=8)

    # Panel 3: L1 Encoder GFLOPs
    bars = axes[2].bar(x, gflops, color="#d97706", alpha=0.9)
    axes[2].set_title("Level-1 Encoder Forward GFLOPs")
    axes[2].set_xticks(x, labels, fontsize=8)
    axes[2].set_ylabel("GFLOPs / frame")
    for bar in bars:
        h = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width() / 2, h, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle(f"Efficiency Profile — {device_label} | batch_size={bs} | amp={amp}", fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_train_dashboard(run_dir: Path, out_path: Path) -> Path | None:
    if not run_dir.is_dir():
        return None
    series = _read_lightning_metrics_csv(run_dir)
    eff_path = run_dir / "train_efficiency.json"
    eff = json.loads(eff_path.read_text()) if eff_path.is_file() else None
    if not series and eff is None:
        return None

    plt = _load_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), dpi=150)

    def _find_series(*keys: str):
        for k in keys:
            if k in series:
                return series[k]
        return None

    def _plot_keys(ax, specs):
        plotted = False
        for key_spec, label, color in specs:
            keys = (key_spec,) if isinstance(key_spec, str) else key_spec
            found = _find_series(*keys)
            if found is not None:
                xs, ys = found
                ax.plot(xs, ys, label=label, color=color, linewidth=1.4, alpha=0.9)
                plotted = True
        if plotted:
            ax.legend(frameon=False, fontsize=8, loc="best")
        return plotted

    # (0, 0) Losses (spt logs stage="fit", Lightning standalone tests may log "train")
    ax = axes[0, 0]
    ok = _plot_keys(
        ax,
        [
            (("fit/loss", "train/loss"), "total loss", "#111827"),
            (("fit/loss_level1", "train/loss_level1"), "L1 loss", "#2563eb"),
            (("fit/loss_level2", "train/loss_level2"), "L2 loss", "#dc2626"),
            (("fit/pred_loss_level1", "train/pred_loss_level1"), "L1 pred", "#60a5fa"),
        ],
    )
    ax.set_title("World Model Training Losses")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    if not ok:
        ax.text(0.5, 0.5, "No loss series logged", ha="center", va="center", transform=ax.transAxes)

    # (0, 1) Gaze & IDM dynamics
    ax = axes[0, 1]
    ok_g = _plot_keys(
        ax,
        [
            (("fit/coarse_idm_loss_level1", "train/coarse_idm_loss_level1"), "H1 IDM loss", "#7c3aed"),
            (("fit/gaze_kl_loss_level1", "train/gaze_kl_loss_level1"), "H2 Gaze KL", "#db2777"),
            (("fit/gaze_entropy_level1", "train/gaze_entropy_level1"), "Gaze H(q)", "#059669"),
            (("fit/idm_entropy_level1", "train/idm_entropy_level1"), "IDM H(w)", "#d97706"),
        ],
    )
    gaze_grad = _find_series("train/soca/gaze_head_grad_norm", "fit/soca/gaze_head_grad_norm")
    if gaze_grad is not None:
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        xs, ys = gaze_grad
        ax2.plot(xs, ys, label="||grad gaze_head||", color="#0ea5e9", linestyle=":", linewidth=1.2)
        ax2.set_ylabel("||grad||", color="#0ea5e9")
        ax2.tick_params(axis="y", labelcolor="#0ea5e9")
        ok_g = True
    ax.set_title("socaJEPA Gaze & Coarse IDM Dynamics")
    ax.set_xlabel("Step")
    if not ok_g:
        ax.text(0.5, 0.5, "No gaze/IDM metrics (Uniform/Random baseline)", ha="center", va="center", transform=ax.transAxes)

    # (1, 0) SADL Representation Health
    ax = axes[1, 0]
    ok_h = _plot_keys(
        ax,
        [
            (("fit/health/erank_h", "train/health/erank_h"), "erank(H) pre-proj", "#2563eb"),
            (("fit/health/erank_z", "train/health/erank_z"), "erank(Z) post-proj", "#059669"),
        ],
    )
    fh_series = _find_series("fit/health/f_h", "train/health/f_h")
    if fh_series is not None:
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        xs, ys = fh_series
        ax2.plot(xs, ys, label="f_H", color="#dc2626", linestyle="--", linewidth=1.3)
        ax2.axhline(0.5, color="#dc2626", linestyle=":", alpha=0.5, linewidth=1.0)
        ax2.set_ylim(0.0, 1.05)
        ax2.set_ylabel("f_H (healthy >= 0.5)", color="#dc2626")
        ax2.tick_params(axis="y", labelcolor="#dc2626")
        ok_h = True
    ax.set_title("Read-Only SADL Representation Health")
    ax.set_xlabel("Step")
    ax.set_ylabel("Effective Rank")
    if not ok_h:
        ax.text(0.5, 0.5, "No health diagnostics logged", ha="center", va="center", transform=ax.transAxes)

    # (1, 1) GPU VRAM & Step Throughput
    ax = axes[1, 1]
    ok_sys = _plot_keys(
        ax,
        [
            ("train/sys/vram_alloc_gb", "VRAM alloc (GB)", "#2563eb"),
            ("train/sys/vram_peak_alloc_gb", "VRAM peak alloc (GB)", "#1d4ed8"),
            ("train/sys/vram_peak_reserved_gb", "VRAM peak reserved (GB)", "#93c5fd"),
        ],
    )
    if "train/sys/step_ms" in series:
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        xs, ys = series["train/sys/step_ms"]
        ax2.plot(xs, ys, label="step_ms", color="#d97706", alpha=0.6, linewidth=1.0)
        ax2.set_ylabel("ms / step", color="#d97706")
        ax2.tick_params(axis="y", labelcolor="#d97706")
        ok_sys = True
    if eff is not None:
        title_extra = (
            f" | max alloc={eff.get('max_peak_alloc_gb', 0):.2f} GB, "
            f"res={eff.get('max_peak_reserved_gb', 0):.2f} GB"
        )
    else:
        title_extra = ""
    ax.set_title(f"GPU VRAM & Step Speed{title_extra}")
    ax.set_xlabel("Step")
    ax.set_ylabel("VRAM (GB)")
    if not ok_sys:
        ax.text(0.5, 0.5, "No VRAM/throughput series logged", ha="center", va="center", transform=ax.transAxes)

    fig.suptitle(f"Training Dashboard — {run_dir.parent.name}/{run_dir.name}", fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_xray_and_eval(
    xray_json: Path | None,
    eval_dir: Path | None,
    out_path: Path,
) -> Path | None:
    xray = json.loads(xray_json.read_text()) if (xray_json and xray_json.is_file()) else None
    eval_metrics = _load_yaml_or_json(eval_dir / "metrics.yaml") if eval_dir else None
    if xray is None and eval_metrics is None:
        return None

    plt = _load_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2), dpi=150)

    # Panel 1: Probe Ridge R^2 (Pre-proj H vs Post-proj Z1)
    ax = axes[0]
    probe_r2 = (xray or {}).get("probe_r2", {})
    base_names = []
    for k in probe_r2:
        bn = k.removesuffix("_pre").removesuffix("_post")
        if bn not in base_names:
            base_names.append(bn)
    if base_names:
        x = list(range(len(base_names)))
        pre_vals = [probe_r2.get(f"{n}_pre", 0.0) for n in base_names]
        post_vals = [probe_r2.get(f"{n}_post", 0.0) for n in base_names]
        w = 0.36
        b1 = ax.bar([i - w / 2 for i in x], pre_vals, width=w, label="Pre-proj H", color="#2563eb")
        b2 = ax.bar([i + w / 2 for i in x], post_vals, width=w, label="Post-proj Z1", color="#10b981")
        ax.set_xticks(x, base_names, rotation=18, ha="right", fontsize=8)
        ax.set_ylim(min(0.0, min(pre_vals + post_vals) - 0.05), 1.08)
        ax.set_ylabel("GroupKFold-5 Ridge R²")
        ax.legend(frameon=False, fontsize=8)
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, max(h, 0.0), f"{h:.2f}", ha="center", va="bottom", fontsize=7)
    else:
        ax.text(0.5, 0.5, "No probe targets found", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("X-Ray Linear Probe R² (Pre-Proj H vs Post-Proj Z1)")

    # Panel 2: Gaze Entity Recall & Distractor Split Rate
    ax = axes[1]
    gaze = (xray or {}).get("gaze", {})
    if gaze:
        g_labels = list(gaze.keys())
        g_vals = [float(gaze[k]) * 100.0 for k in g_labels]
        colors = ["#dc2626" if "distractor" in k else "#2563eb" for k in g_labels]
        y = list(range(len(g_labels)))
        bars = ax.barh(y, g_vals, color=colors, alpha=0.9)
        ax.set_yticks(y, [lbl.replace("_", " ") for lbl in g_labels], fontsize=8)
        ax.set_xlim(0, 108)
        ax.set_xlabel("Percentage (%)")
        ax.axvline(62.5, color="#059669", linestyle="--", linewidth=1.1, label="Gate #4 target (62.5%)")
        ax.axvline(12.5, color="#6b7280", linestyle=":", linewidth=1.1, label="Random chance (12.5%)")
        ax.legend(frameon=False, fontsize=7.5, loc="lower right")
        for bar in bars:
            w_val = bar.get_width()
            ax.text(w_val + 1.2, bar.get_y() + bar.get_height() / 2, f"{w_val:.1f}%", va="center", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No gaze splits (Uniform baseline)", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("QuadTree Gaze Recall & Distractor Split Rate")

    # Summary subtitle with SADL health, H3 STE grad, and Planning SR%
    parts = []
    if eval_metrics and "success_rate" in eval_metrics:
        parts.append(f"Planning SR: {float(eval_metrics['success_rate']):.1f}%")
    if xray and "health" in xray:
        h = xray["health"]
        parts.append(
            f"SADL: {h.get('status', '?')} | erank(H)={h.get('erank_h', 0):.1f}, "
            f"erank(Z)={h.get('erank_z', 0):.1f}, f_H={h.get('f_h', 0):.2f}"
        )
    if xray and xray.get("h3_ste_grad_norm") is not None:
        parts.append(f"H3 STE ||grad||={float(xray['h3_ste_grad_norm']):.3e}")
    fig.suptitle("  |  ".join(parts) if parts else "Offline X-Ray & Eval Diagnostics", fontsize=10, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_ood_distractor_curve(ood_root: Path, out_path: Path) -> Path | None:
    if not ood_root.is_dir():
        return None
    points: list[tuple[int, float]] = []
    for sub in sorted(ood_root.glob("eval_ood_d*")):
        m = re.match(r"eval_ood_d(\d+)$", sub.name)
        if not m:
            continue
        metrics = _load_yaml_or_json(sub / "metrics.yaml")
        if metrics and "success_rate" in metrics:
            points.append((int(m.group(1)), float(metrics["success_rate"])))
    if not points:
        return None
    points.sort(key=lambda t: t[0])
    ds = [p[0] for p in points]
    srs = [p[1] for p in points]

    plt = _load_matplotlib()
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=150)
    ax.plot(ds, srs, marker="o", linewidth=2.0, markersize=7, color="#2563eb")
    for d, sr in zip(ds, srs):
        ax.annotate(f"{sr:.1f}%", (d, sr), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax.set_xticks(ds)
    ax.set_ylim(0, 108)
    ax.set_xlabel("Active Distractors (d)")
    ax.set_ylabel("Planning Success Rate (%)")
    ax.set_title(f"Zero-Shot OOD Distractor Robustness — {ood_root.parent.name}/{ood_root.name}")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Render inline notebook visual summaries as PNGs.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prefix", default="summary")
    parser.add_argument("--profile-json", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--xray-json", type=Path, default=None)
    parser.add_argument("--eval-dir", type=Path, default=None)
    parser.add_argument("--ood-root", type=Path, default=None)
    args = parser.parse_args()

    generated: list[Path] = []
    if args.profile_json is not None:
        p = plot_profile_bar(args.profile_json, args.out_dir / f"{args.prefix}_profile_bar.png")
        if p is not None:
            generated.append(p)
    if args.run_dir is not None:
        p = plot_train_dashboard(args.run_dir, args.out_dir / f"{args.prefix}_train_dashboard.png")
        if p is not None:
            generated.append(p)
    if args.xray_json is not None or args.eval_dir is not None:
        p = plot_xray_and_eval(args.xray_json, args.eval_dir, args.out_dir / f"{args.prefix}_xray_eval.png")
        if p is not None:
            generated.append(p)
    if args.ood_root is not None:
        p = plot_ood_distractor_curve(args.ood_root, args.out_dir / f"{args.prefix}_ood_curve.png")
        if p is not None:
            generated.append(p)

    for p in generated:
        print(f"Saved visual: {p}")


if __name__ == "__main__":
    main()
