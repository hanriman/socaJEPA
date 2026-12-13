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
    for val_key, val_lbl, val_col in (
        ("validate/loss_epoch", "val total", "#111827"),
        ("validate/loss_level1_epoch", "val L1", "#2563eb"),
    ):
        found = _find_series(val_key)
        if found is not None:
            xs, ys = found
            ax.plot(xs, ys, linestyle="--", marker="o", markersize=4, label=val_lbl, color=val_col, alpha=0.8)
            ok = True
    if ok:
        ax.legend(frameon=False, fontsize=7.5, loc="best")
    ax.set_title("World Model Training & Val Losses")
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
    grad_specs = (
        (("train/soca/gaze_head_grad_norm", "fit/soca/gaze_head_grad_norm"), "||g gaze||", "#0ea5e9", ":"),
        (("train/soca/scout_grad_norm", "fit/soca/scout_grad_norm"), "||g scout||", "#6366f1", "-."),
        (("train/soca/coarse_idm_grad_norm", "fit/soca/coarse_idm_grad_norm"), "||g cidm||", "#14b8a6", "--"),
    )
    ax2_g = None
    for keys, lbl, col, ls in grad_specs:
        found = _find_series(*keys)
        if found is not None:
            if ax2_g is None:
                ax2_g = ax.twinx()
                ax2_g.spines["top"].set_visible(False)
            xs, ys = found
            ax2_g.plot(xs, ys, label=lbl, color=col, linestyle=ls, linewidth=1.1, alpha=0.85)
            ok_g = True
    if ax2_g is not None:
        ax2_g.set_ylabel("||grad||", color="#0ea5e9")
        ax2_g.tick_params(axis="y", labelcolor="#0ea5e9")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2_g.get_legend_handles_labels()
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        ax2_g.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7, ncol=2, loc="upper right")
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


def plot_diagnostics_detail(run_dir: Path, out_path: Path) -> Path | None:
    """Detailed 2x2 diagnostic figure: pred/SIGReg split, cosine/std, IDM focus gap, LRs."""
    if not run_dir.is_dir():
        return None
    series = _read_lightning_metrics_csv(run_dir)
    if not series:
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
            ax.legend(frameon=False, fontsize=7.5, loc="best")
        return plotted

    # (0, 0) Pred vs SIGReg decomposition
    ax = axes[0, 0]
    ok0 = _plot_keys(
        ax,
        [
            (("fit/pred_loss_level1", "train/pred_loss_level1"), "L1 pred MSE", "#2563eb"),
            (("fit/pred_loss_level2", "train/pred_loss_level2"), "L2 pred MSE", "#dc2626"),
            (("fit/sigreg_loss_level1", "train/sigreg_loss_level1"), "L1 SIGReg", "#60a5fa"),
            (("fit/sigreg_loss_level2", "train/sigreg_loss_level2"), "L2 SIGReg", "#f87171"),
        ],
    )
    ax.set_title("Prediction MSE vs. SIGReg Loss Decomposition")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    if not ok0:
        ax.text(0.5, 0.5, "No pred/SIGReg series", ha="center", va="center", transform=ax.transAxes)

    # (0, 1) Representation cosine similarity & latent std
    ax = axes[0, 1]
    ok1 = _plot_keys(
        ax,
        [
            (("fit/health/cos_h", "train/health/cos_h"), "cos(H) pre-proj", "#dc2626"),
            (("fit/health/cos_z", "train/health/cos_z"), "cos(Z) post-proj", "#059669"),
        ],
    )
    ax2_1 = None
    for keys, lbl, col in (
        (("fit/dim_std_loss_level1", "train/dim_std_loss_level1"), "std(Z1)", "#2563eb"),
        (("fit/dim_std_loss_level2", "train/dim_std_loss_level2"), "std(Z2)", "#7c3aed"),
    ):
        found = _find_series(*keys)
        if found is not None:
            if ax2_1 is None:
                ax2_1 = ax.twinx()
                ax2_1.spines["top"].set_visible(False)
            xs, ys = found
            ax2_1.plot(xs, ys, linestyle="--", label=lbl, color=col, linewidth=1.2)
            ok1 = True
    if ax2_1 is not None:
        ax2_1.set_ylabel("Latent Std", color="#2563eb")
        ax2_1.tick_params(axis="y", labelcolor="#2563eb")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2_1.get_legend_handles_labels()
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        ax2_1.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.5, ncol=2, loc="center right")
    ax.set_title("Off-Diag Cosine Similarity & Latent Std")
    ax.set_xlabel("Step")
    ax.set_ylabel("Mean Off-Diag Cosine")
    if not ok1:
        ax.text(0.5, 0.5, "No cosine/std series", ha="center", va="center", transform=ax.transAxes)

    # (1, 0) IDM Peak Weight & Gaze-IDM Entropy Gap
    ax = axes[1, 0]
    ok2 = _plot_keys(
        ax,
        [
            (("fit/idm_max_weight_level1", "train/idm_max_weight_level1"), "IDM max(w_t)", "#7c3aed"),
        ],
    )
    gaze_h = _find_series("fit/gaze_entropy_level1", "train/gaze_entropy_level1")
    idm_h = _find_series("fit/idm_entropy_level1", "train/idm_entropy_level1")
    if gaze_h is not None and idm_h is not None:
        idm_map = dict(zip(idm_h[0], idm_h[1]))
        xs_gap, ys_gap = [], []
        for x_val, y_val in zip(*gaze_h):
            if x_val in idm_map:
                xs_gap.append(x_val)
                ys_gap.append(y_val - idm_map[x_val])
        if xs_gap:
            ax2_2 = ax.twinx()
            ax2_2.spines["top"].set_visible(False)
            ax2_2.plot(xs_gap, ys_gap, linestyle="--", color="#db2777", linewidth=1.3, label="H(q) - H(w)")
            ax2_2.axhline(0.0, color="#db2777", linestyle=":", alpha=0.5)
            ax2_2.set_ylabel("Entropy Gap H(q)-H(w)", color="#db2777")
            ax2_2.tick_params(axis="y", labelcolor="#db2777")
            ok2 = True
    ax.set_title("H1 IDM Peak Weight & H2 Gaze–IDM Entropy Gap")
    ax.set_xlabel("Step")
    ax.set_ylabel("Max Cell Weight")
    if not ok2:
        ax.text(0.5, 0.5, "No IDM/Gaze series", ha="center", va="center", transform=ax.transAxes)

    # (1, 1) Learning Rate Schedules
    ax = axes[1, 1]
    ok3 = _plot_keys(
        ax,
        [
            ("model_opt/level1", "LR level1 (WM)", "#2563eb"),
            ("model_opt/level2", "LR level2", "#dc2626"),
            ("model_opt/level1_soca_gaze", "LR soca_gaze", "#059669"),
        ],
    )
    if ok3:
        ax.set_yscale("log")
    else:
        ax.text(0.5, 0.5, "No LR schedule logged", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Optimizer Learning Rate Schedules")
    ax.set_xlabel("Step")
    ax.set_ylabel("Learning Rate (log)")

    fig.suptitle(f"Detailed Diagnostics — {run_dir.parent.name}/{run_dir.name}", fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_planning_breakdown(eval_dir: Path | None, out_path: Path) -> Path | None:
    """Plot per-episode planning outcomes and Level-1/Level-2 planner latency."""
    if eval_dir is None or not eval_dir.is_dir():
        return None
    metrics = _load_yaml_or_json(eval_dir / "metrics.yaml")
    compute_path = eval_dir / "planning_compute.json"
    compute = json.loads(compute_path.read_text()) if compute_path.is_file() else None
    if metrics is None and not compute:
        return None

    plt = _load_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.8), dpi=150)

    # Panel 1: Per-episode pass/fail & steps-to-success
    ax = axes[0]
    ep_succ = (metrics or {}).get("episode_successes")
    steps_to = (metrics or {}).get("steps_to_success")
    orig_lens = (metrics or {}).get("loaded_eval_original_lengths")
    if isinstance(ep_succ, list) and ep_succ:
        n_ep = len(ep_succ)
        xs = list(range(n_ep))
        heights = []
        colors = []
        for idx, ok in enumerate(ep_succ):
            s_val = None
            if isinstance(steps_to, list) and idx < len(steps_to):
                s_val = _to_float(steps_to[idx])
            fallback = _to_float(orig_lens[idx]) if isinstance(orig_lens, list) and idx < len(orig_lens) else 1.0
            heights.append(s_val if s_val is not None else (fallback or 1.0))
            colors.append("#10b981" if ok else "#ef4444")
        bars = ax.bar(xs, heights, color=colors, alpha=0.88)
        for bar, ok in zip(bars, ep_succ):
            lbl = "OK" if ok else "FAIL"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), lbl, ha="center", va="bottom", fontsize=7.5)
        sr = float(metrics.get("success_rate", 0.0))
        ax.set_title(f"Per-Task Planning Outcomes (SR={sr:.1f}%, n={n_ep})")
        ax.set_xlabel("Eval Task Index")
        ax.set_ylabel("Steps (to success or episode length)")
        if n_ep <= 25:
            ax.set_xticks(xs)
    else:
        ax.text(0.5, 0.5, "No per-task outcomes found", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Per-Task Planning Outcomes")

    # Panel 2: Level-1 vs Level-2 planner latency by horizon
    ax = axes[1]
    if isinstance(compute, list) and compute:
        by_lvl: dict[int, list[tuple[int, float]]] = {}
        for rec in compute:
            lvl = int(rec.get("level", 1))
            hor = int(rec.get("horizon", 1))
            wc = float(rec.get("wall_clock", 0.0))
            by_lvl.setdefault(lvl, []).append((hor, wc))
        for lvl, pairs in sorted(by_lvl.items()):
            by_h: dict[int, list[float]] = {}
            for h, wc in pairs:
                by_h.setdefault(h, []).append(wc)
            hs = sorted(by_h.keys())
            means = [sum(by_h[h]) / len(by_h[h]) for h in hs]
            col = "#2563eb" if lvl == 1 else "#d97706"
            ax.plot(hs, means, marker="o", linewidth=1.6, label=f"Level {lvl} (n={len(pairs)} calls)", color=col)
        ax.set_title("Planner Solver Latency by Horizon")
        ax.set_xlabel("Planning Horizon")
        ax.set_ylabel("Mean Wall-Clock / Call (s)")
        ax.legend(frameon=False, fontsize=8)
    else:
        ax.text(0.5, 0.5, "No planning_compute.json found", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Planner Solver Latency by Horizon")

    fig.suptitle("Closed-Loop Planning Breakdown", fontsize=10.5, fontweight="bold")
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
    pct_keys = [
        k
        for k, v in gaze.items()
        if not k.startswith("gaze_entropy_")
        and k != "distractor_split_chance"
        and _to_float(v) is not None
    ]
    if pct_keys:
        g_labels = pct_keys
        g_vals = [float(gaze[k]) * 100.0 for k in g_labels]
        colors = ["#dc2626" if "distractor" in k else "#2563eb" for k in g_labels]
        y = list(range(len(g_labels)))
        bars = ax.barh(y, g_vals, color=colors, alpha=0.9)
        ax.set_yticks(y, [lbl.replace("_", " ") for lbl in g_labels], fontsize=8)
        ax.set_xlim(0, 114)
        ax.set_xlabel("Percentage (%)")
        has_recall = any("recall" in k or "top8_mass" in k for k in g_labels)
        if has_recall:
            ax.axvline(62.5, color="#059669", linestyle="--", linewidth=1.1, label="Gate #4 target (62.5%)")
            ax.axvline(12.5, color="#6b7280", linestyle=":", linewidth=1.1, label="Entity recall chance (12.5%)")
            ax.legend(frameon=False, fontsize=7.5, loc="lower right")
        split_chance = _to_float(gaze.get("distractor_split_chance"))
        for idx, (bar, key) in enumerate(zip(bars, g_labels)):
            w_val = bar.get_width()
            if key == "distractor_split_rate" and split_chance is not None:
                ch_pct = split_chance * 100.0
                ax.plot([ch_pct, ch_pct], [idx - 0.35, idx + 0.35], color="#111827", linewidth=1.5)
                lbl = f"{w_val:.1f}% (chance {ch_pct:.1f}%)"
            else:
                lbl = f"{w_val:.1f}%"
            ax.text(w_val + 1.2, bar.get_y() + bar.get_height() / 2, lbl, va="center", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No gaze splits (Uniform baseline)", ha="center", va="center", transform=ax.transAxes)
    gaze_title = "QuadTree Gaze Recall & Distractor Split Rate"
    if _to_float(gaze.get("gaze_entropy_live")) is not None:
        gaze_title += f" (H_live={float(gaze['gaze_entropy_live']):.2f})"
    ax.set_title(gaze_title)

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
    series_specs = (
        ("blue", re.compile(r"eval_ood_blue_d(\d+)$"), re.compile(r"xray_ood_blue_d(\d+)\.json$"), "Pure Blue (clutter scaling)", "#2563eb", "o"),
        ("multicolor", re.compile(r"eval_ood_multicolor_d(\d+)$"), re.compile(r"xray_ood_multicolor_d(\d+)\.json$"), "Multi-Color (unseen colors)", "#dc2626", "s"),
        ("legacy", re.compile(r"eval_ood_d(\d+)$"), re.compile(r"xray_ood_d(\d+)\.json$"), "Active Distractors", "#059669", "^"),
    )
    collected: list[tuple[str, str, str, str, list[tuple[int, float]]]] = []
    xray_collected: list[tuple[str, str, str, str, list[dict[str, float]]]] = []
    for tag, sr_pat, xr_pat, label, color, marker in series_specs:
        pts: list[tuple[int, float]] = []
        for sub in sorted(ood_root.glob("eval_ood_*")):
            m = sr_pat.match(sub.name)
            if not m:
                continue
            metrics = _load_yaml_or_json(sub / "metrics.yaml")
            if metrics and "success_rate" in metrics:
                pts.append((int(m.group(1)), float(metrics["success_rate"])))
        if pts:
            pts.sort(key=lambda t: t[0])
            collected.append((tag, label, color, marker, pts))

        xpts: list[dict[str, float]] = []
        for xf in sorted(ood_root.glob("xray_ood_*.json")):
            m = xr_pat.match(xf.name)
            if not m:
                continue
            try:
                xdata = json.loads(xf.read_text())
            except Exception:
                continue
            d_val = int(m.group(1))
            probe_r2 = xdata.get("probe_r2", {}) or {}
            gaze = xdata.get("gaze", {}) or {}
            leak_r2 = _to_float(probe_r2.get("distractor_mean_xy_post"))
            if leak_r2 is None:
                leak_r2 = _to_float(probe_r2.get("distractor0_xy_post"))
            split_rate = _to_float(gaze.get("distractor_split_rate"))
            split_chance = _to_float(gaze.get("distractor_split_chance"))
            recall_any = _to_float(gaze.get("distractor_recall_any"))
            if any(v is not None for v in (leak_r2, split_rate, recall_any)):
                xpts.append(
                    {
                        "d": float(d_val),
                        "leak_r2": float("nan") if leak_r2 is None else leak_r2,
                        "split_rate": float("nan") if split_rate is None else split_rate * 100.0,
                        "split_chance": (
                            min(d_val, 64) / 64.0 * 100.0 if split_chance is None else split_chance * 100.0
                        ),
                        "recall_any": float("nan") if recall_any is None else recall_any * 100.0,
                    }
                )
        if xpts:
            xpts.sort(key=lambda t: t["d"])
            xray_collected.append((tag, label, color, marker, xpts))

    # Prefer explicit blue/multicolor curves when present; keep legacy only as fallback.
    if any(tag in ("blue", "multicolor") for tag, *_ in collected):
        collected = [c for c in collected if c[0] != "legacy"]
    if any(tag in ("blue", "multicolor") for tag, *_ in xray_collected):
        xray_collected = [c for c in xray_collected if c[0] != "legacy"]
    if not collected and not xray_collected:
        return None

    plt = _load_matplotlib()
    has_xray_panels = bool(xray_collected)
    if has_xray_panels:
        fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.2), dpi=150)
        ax_sr, ax_leak, ax_split = axes[0], axes[1], axes[2]
    else:
        fig, ax_sr = plt.subplots(figsize=(7.2, 4.0), dpi=150)

    all_ds: set[int] = set()
    for _, label, color, marker, pts in collected:
        ds = [p[0] for p in pts]
        srs = [p[1] for p in pts]
        all_ds.update(ds)
        ax_sr.plot(ds, srs, marker=marker, linewidth=2.0, markersize=7, color=color, label=label)
        for d, sr in zip(ds, srs):
            ax_sr.annotate(f"{sr:.1f}%", (d, sr), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color=color)
    if all_ds:
        ax_sr.set_xticks(sorted(all_ds))
    ax_sr.set_ylim(0, 108)
    ax_sr.set_xlabel("Active Distractors (d)")
    ax_sr.set_ylabel("Planning Success Rate (%)")
    ax_sr.set_title(
        "Planning Success Rate (%)" if has_xray_panels else f"Zero-Shot OOD Distractor Robustness — {ood_root.name}"
    )
    if len(collected) > 1 or (has_xray_panels and collected):
        ax_sr.legend(frameon=False, fontsize=8.0, loc="best")

    if has_xray_panels:
        leak_ds: set[int] = set()
        split_ds: set[int] = set()
        chance_map: dict[int, float] = {}
        leak_vals_all: list[float] = []

        for _, label, color, marker, xpts in xray_collected:
            l_pts = [(int(p["d"]), p["leak_r2"]) for p in xpts if math.isfinite(p["leak_r2"])]
            if l_pts:
                ds_l = [p[0] for p in l_pts]
                vs_l = [p[1] for p in l_pts]
                leak_ds.update(ds_l)
                leak_vals_all.extend(vs_l)
                ax_leak.plot(ds_l, vs_l, marker=marker, linewidth=2.0, markersize=6.5, color=color, label=label)
                for d_v, r2_v in l_pts:
                    ax_leak.annotate(f"{r2_v:.2f}", (d_v, r2_v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.0, color=color)

            s_pts = [(int(p["d"]), p["split_rate"]) for p in xpts if math.isfinite(p["split_rate"])]
            r_pts = [(int(p["d"]), p["recall_any"]) for p in xpts if math.isfinite(p["recall_any"])]
            for p in xpts:
                d_i = int(p["d"])
                split_ds.add(d_i)
                chance_map[d_i] = p["split_chance"]
            if s_pts:
                ax_split.plot(
                    [p[0] for p in s_pts],
                    [p[1] for p in s_pts],
                    marker=marker,
                    linewidth=2.0,
                    markersize=6.5,
                    color=color,
                    label=f"{label} split%",
                )
            if r_pts:
                ax_split.plot(
                    [p[0] for p in r_pts],
                    [p[1] for p in r_pts],
                    marker=marker,
                    linestyle=":",
                    linewidth=1.6,
                    markersize=5.5,
                    color=color,
                    alpha=0.85,
                    label=f"{label} any-recall%",
                )

        if leak_ds:
            ax_leak.set_xticks(sorted(leak_ds))
        y_lo = min(0.0, min(leak_vals_all) - 0.05) if leak_vals_all else 0.0
        ax_leak.set_ylim(y_lo, 1.08)
        ax_leak.set_xlabel("Active Distractors (d)")
        ax_leak.set_ylabel("Ridge R² on Z1")
        ax_leak.set_title("Distractor Position Leakage (R²)")
        if not leak_vals_all:
            ax_leak.text(0.5, 0.5, "No distractor_mean_xy R² (d=0 only)", ha="center", va="center", transform=ax_leak.transAxes, fontsize=8.5)
        elif len(xray_collected) > 1:
            ax_leak.legend(frameon=False, fontsize=8.0, loc="best")

        if split_ds:
            sorted_sds = sorted(split_ds)
            ax_split.set_xticks(sorted_sds)
            ax_split.plot(
                sorted_sds,
                [chance_map[d_i] for d_i in sorted_sds],
                color="#111827",
                linestyle="--",
                linewidth=1.5,
                label="d/64 uniform chance",
            )
        ax_split.set_ylim(0, 108)
        ax_split.set_xlabel("Active Distractors (d)")
        ax_split.set_ylabel("Percentage (%)")
        ax_split.set_title("Gaze Distractor Split Rate vs d/64")
        ax_split.legend(frameon=False, fontsize=7.5, loc="best")

        fig.suptitle(f"Zero-Shot OOD Distractor Robustness & Gaze Leakage — {ood_root.name}", fontsize=10.5, fontweight="bold")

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
        p_det = plot_diagnostics_detail(args.run_dir, args.out_dir / f"{args.prefix}_diagnostics_detail.png")
        if p_det is not None:
            generated.append(p_det)
    if args.xray_json is not None or args.eval_dir is not None:
        p = plot_xray_and_eval(args.xray_json, args.eval_dir, args.out_dir / f"{args.prefix}_xray_eval.png")
        if p is not None:
            generated.append(p)
    if args.eval_dir is not None:
        p_plan = plot_planning_breakdown(args.eval_dir, args.out_dir / f"{args.prefix}_planning_breakdown.png")
        if p_plan is not None:
            generated.append(p_plan)
    if args.ood_root is not None:
        p = plot_ood_distractor_curve(args.ood_root, args.out_dir / f"{args.prefix}_ood_curve.png")
        if p is not None:
            generated.append(p)

    for p in generated:
        print(f"Saved visual: {p}")


if __name__ == "__main__":
    main()
