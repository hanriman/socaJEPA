"""Analyze Push-T planning failures against task geometry and required block rotation.

Consumes:
- The fixed 50-task eval payload (``goal_offset_75_val.pt``), using each task's
  first/last ``state`` to recover initial/goal agent & block pose.
- Per-arm ``eval_l2/metrics.yaml`` files with ``episode_successes``.

Produces per-arm success-rate breakdowns by required block rotation, correlations
and Mann-Whitney tests of task geometry vs success, and pairwise discordant-task
comparisons. Pure Python/NumPy/SciPy; no GPU or model checkpoint needed.

Example:
    python h_jepa/scripts/analyze_pusht_failures.py \
        --eval-trajs h_jepa/assets/eval_trajs/pusht/goal_offset_75_val.pt \
        --metrics-root /content/drive/MyDrive/Document/research/socaJEPA/ckpts/pusht \
        --models pusht_hjepa_l2 pusht_hjepa_l2_soca96 pusht_hjepa_l2_uniform64 \
        --seed 42 --out diag_failures_s42.json --csv diag_failures_s42.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise SystemExit("PyYAML is required (pip install pyyaml)") from exc

try:
    from scipy import stats as sp_stats
except ImportError:  # pragma: no cover
    sp_stats = None

DEFAULT_MODELS = [
    "pusht_hjepa_l2",
    "pusht_hjepa_l2_soca96",
    "pusht_hjepa_l2_uniform64",
]
ROTATION_BINS = [(0.0, 10.0), (10.0, 30.0), (30.0, 60.0), (60.0, 180.0 + 1e-6)]
FEATURE_NAMES = [
    "required_block_rotation_deg",
    "block_translation",
    "agent_displacement",
    "position_distance",
    "initial_agent_block_dist",
    "goal_agent_block_dist",
]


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


def _wrap_deg(delta_rad: float) -> float:
    return float(math.degrees(math.atan2(math.sin(delta_rad), math.cos(delta_rad))))


def _extract_pose(ep: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (init_state_like, goal_state_like) from an eval trajectory chunk."""
    if "state" in ep:
        st = _to_numpy(ep["state"])
        if st.ndim >= 2 and st.shape[-1] >= 5 and st.shape[0] >= 1:
            st = np.asarray(st, dtype=np.float64)
            return st[0], st[-1]
        if st.ndim == 1 and st.shape[0] >= 5:
            st = np.asarray(st, dtype=np.float64)
            return st, st

    # Fallback: explicit pose columns if present.
    agent = None
    block = None
    ori = None
    for key, target in (("agent_xy", "agent"), ("proprio", "agent"), ("block_xy", "block"), ("block_ori", "ori")):
        if key not in ep:
            continue
        arr = _to_numpy(ep[key])
        if torch.is_tensor(ep[key]):
            arr = arr
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.shape[0] == 0:
            continue
        if key == "proprio":
            if arr.shape[-1] < 2:
                continue
            arr = arr[:, :2]
        if target == "agent" and agent is None:
            agent = (np.asarray(arr[0], dtype=np.float64), np.asarray(arr[-1], dtype=np.float64))
        elif target == "block" and block is None:
            block = (np.asarray(arr[0], dtype=np.float64), np.asarray(arr[-1], dtype=np.float64))
        elif target == "ori" and ori is None:
            if arr.shape[-1] >= 2:
                ori = (
                    np.asarray(arr[0, :2], dtype=np.float64),
                    np.asarray(arr[-1, :2], dtype=np.float64),
                )
            else:
                ori = (
                    np.asarray(arr[0, :1], dtype=np.float64),
                    np.asarray(arr[-1, :1], dtype=np.float64),
                )
    if agent is None and block is None:
        return None

    def _state_from(agent_xy, block_xy, ori_val) -> np.ndarray:
        st = np.full(5, np.nan, dtype=np.float64)
        if agent_xy is not None:
            st[0:2] = agent_xy
        if block_xy is not None:
            st[2:4] = block_xy
        if ori_val is not None:
            if ori_val.shape[0] >= 2:
                st[4] = math.atan2(float(ori_val[1]), float(ori_val[0]))
            else:
                st[4] = float(ori_val[0])
        return st

    return (
        _state_from(agent[0] if agent else None, block[0] if block else None, ori[0] if ori else None),
        _state_from(agent[1] if agent else None, block[1] if block else None, ori[1] if ori else None),
    )


def _extract_tasks(payload: dict, num_tasks: int) -> list[dict]:
    data = payload.get("data", payload if isinstance(payload, list) else None)
    if data is None:
        raise ValueError("Eval payload has no 'data' list")
    n = min(int(num_tasks), len(data))
    episodes_idx = payload.get("episodes_idx") or []
    start_steps = payload.get("start_steps") or []
    columns = payload.get("columns") or []
    tasks: list[dict] = []
    for task_idx in range(n):
        ep = data[task_idx]
        pose = _extract_pose(ep)
        if pose is None:
            raise ValueError(f"Task {task_idx} has no recoverable 'state' or pose columns (columns={columns})")
        init, goal = pose
        agent_init, block_init = init[0:2], init[2:4]
        agent_goal, block_goal = goal[0:2], goal[2:4]
        angle_init, angle_goal = init[4], goal[4]

        if np.isfinite(angle_init) and np.isfinite(angle_goal):
            signed_rot = _wrap_deg(angle_goal - angle_init)
            required_rot = abs(signed_rot)
            init_angle_deg = float(math.degrees(math.atan2(math.sin(angle_init), math.cos(angle_init))))
            goal_angle_deg = float(math.degrees(math.atan2(math.sin(angle_goal), math.cos(angle_goal))))
        else:
            signed_rot = math.nan
            required_rot = math.nan
            init_angle_deg = math.nan
            goal_angle_deg = math.nan

        if np.isfinite(block_init).all() and np.isfinite(block_goal).all():
            block_translation = float(np.linalg.norm(block_goal - block_init))
        else:
            block_translation = math.nan
        if np.isfinite(agent_init).all() and np.isfinite(agent_goal).all():
            agent_displacement = float(np.linalg.norm(agent_goal - agent_init))
        else:
            agent_displacement = math.nan
        if np.isfinite(agent_init).all() and np.isfinite(block_init).all():
            initial_agent_block_dist = float(np.linalg.norm(agent_init - block_init))
        else:
            initial_agent_block_dist = math.nan
        if np.isfinite(agent_goal).all() and np.isfinite(block_goal).all():
            goal_agent_block_dist = float(np.linalg.norm(agent_goal - block_goal))
        else:
            goal_agent_block_dist = math.nan
        if np.isfinite(init[:4]).all() and np.isfinite(goal[:4]).all():
            position_distance = float(np.linalg.norm(goal[:4] - init[:4]))
        else:
            position_distance = math.nan

        tasks.append(
            {
                "task": int(task_idx),
                "episode_idx": int(episodes_idx[task_idx]) if task_idx < len(episodes_idx) else None,
                "start_step": int(start_steps[task_idx]) if task_idx < len(start_steps) else None,
                "required_block_rotation_deg": required_rot,
                "block_rotation_signed_deg": signed_rot,
                "block_translation": block_translation,
                "agent_displacement": agent_displacement,
                "position_distance": position_distance,
                "initial_agent_block_dist": initial_agent_block_dist,
                "goal_agent_block_dist": goal_agent_block_dist,
                "init_agent_x": float(agent_init[0]),
                "init_agent_y": float(agent_init[1]),
                "init_block_x": float(block_init[0]),
                "init_block_y": float(block_init[1]),
                "init_block_angle_deg": init_angle_deg,
                "goal_agent_x": float(agent_goal[0]),
                "goal_agent_y": float(agent_goal[1]),
                "goal_block_x": float(block_goal[0]),
                "goal_block_y": float(block_goal[1]),
                "goal_block_angle_deg": goal_angle_deg,
            }
        )
    return tasks


def _as_bool_list(values) -> list[bool]:
    out = []
    for v in values:
        if isinstance(v, (bool, np.bool_)):
            out.append(bool(v))
        elif isinstance(v, str):
            out.append(v.strip().lower() in ("true", "1", "yes"))
        elif v is None:
            out.append(False)
        else:
            out.append(bool(v))
    return out


def _load_metrics_from_path(path: Path, n_tasks: int) -> list[bool] | None:
    metrics = yaml.safe_load(path.read_text()) or {}
    successes = None
    if "episode_successes" in metrics and metrics["episode_successes"] is not None:
        successes = _as_bool_list(metrics["episode_successes"])
    else:
        chunk_dir = path.parent / "chunks"
        if chunk_dir.is_dir():
            parts: list[bool] = []
            for chunk_path in sorted(chunk_dir.glob("tasks_*.json")):
                chunk = json.loads(chunk_path.read_text())
                parts.extend(_as_bool_list(chunk.get("episode_successes", [])))
            if parts:
                successes = parts
    if successes is None:
        return None
    if len(successes) < n_tasks:
        raise ValueError(f"{path}: only {len(successes)} episode_successes for {n_tasks} tasks")
    return successes[:n_tasks]


def _read_eval_policy(eval_dir: Path) -> tuple[str | None, str | None]:
    cfg_path = eval_dir / "eval_config.yaml"
    if not cfg_path.is_file():
        return None, None
    cfg = yaml.safe_load(cfg_path.read_text()) or {}
    policy = cfg.get("policy") if isinstance(cfg, dict) else None
    if policy is None:
        return None, None
    policy_str = str(policy)
    return policy_str, Path(policy_str).stem


def _policy_stem_to_model(policy_stem: str, models: list[str]) -> str | None:
    """Map a checkpoint stem (e.g. ``pusht_hjepa_l2_soca96_object``) to the requested arm exactly."""
    stem = str(policy_stem)
    canonical = re.sub(r"(?:_epoch_\d+)?_object$", "", stem)
    for model in sorted(models, key=len, reverse=True):
        if stem == model or canonical == model:
            return model
    return None


def _discover_policy_mapped_metrics(
    metrics_root: Path,
    seed: int,
    eval_subdir: str,
    n_tasks: int,
    models: list[str],
) -> dict[str, dict]:
    """Scan metrics_root/*/seed{seed}/{eval_subdir} and map eval dirs to arms by policy stem."""
    candidate_dirs: list[Path] = []
    if metrics_root.name == f"seed{seed}":
        candidate_dirs.extend(sorted(metrics_root.glob(f"*/{eval_subdir}")))
    else:
        candidate_dirs.extend(sorted(metrics_root.glob(f"*/seed{seed}/{eval_subdir}")))
    candidate_dirs.extend(sorted(metrics_root.glob(f"seed{seed}/*/{eval_subdir}")))
    # Deduplicate while preserving order.
    seen: set[Path] = set()
    unique_dirs: list[Path] = []
    for d in candidate_dirs:
        if not d.is_dir():
            continue
        key = d.resolve()
        if key in seen:
            continue
        seen.add(key)
        unique_dirs.append(d)

    mapped: dict[str, dict] = {}
    for eval_dir in unique_dirs:
        policy, stem = _read_eval_policy(eval_dir)
        if not policy or not stem:
            continue
        model = _policy_stem_to_model(stem, models)
        if model is None:
            continue
        metrics_path = eval_dir / "metrics.yaml"
        if not metrics_path.is_file():
            continue
        successes = _load_metrics_from_path(metrics_path, n_tasks)
        if successes is None:
            continue
        entry = {
            "successes": successes,
            "metrics_path": metrics_path,
            "policy": policy,
            "policy_stem": stem,
            "eval_dir": eval_dir,
        }
        # Prefer the directory whose parent name matches the arm if duplicates exist.
        existing = mapped.get(model)
        parent_arm = next(
            (part for part in (eval_dir.parent.name, eval_dir.parent.parent.name) if part in models),
            None,
        )
        if existing is None or parent_arm == model:
            mapped[model] = entry
    return mapped


def _load_metrics(
    metrics_root: Path,
    model: str,
    seed: int,
    n_tasks: int,
    eval_subdir: str = "eval_l2",
) -> tuple[list[bool] | None, Path | None, str | None, str | None]:
    seed_dir = metrics_root / model / f"seed{seed}" / eval_subdir
    candidates = [
        seed_dir / "metrics.yaml",
        metrics_root / f"seed{seed}" / model / eval_subdir / "metrics.yaml",
        metrics_root / model / eval_subdir / "metrics.yaml",
    ]
    if metrics_root.name == f"seed{seed}":
        candidates.insert(0, metrics_root / model / eval_subdir / "metrics.yaml")
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        return None, None, None, None
    successes = _load_metrics_from_path(path, n_tasks)
    policy, stem = _read_eval_policy(path.parent)
    if successes is None:
        return None, path, policy, stem
    return successes, path, policy, stem


def _rotation_bins(tasks: list[dict], successes: np.ndarray) -> dict:
    rot = np.asarray([t["required_block_rotation_deg"] for t in tasks], dtype=np.float64)
    out = {}
    for lo, hi in ROTATION_BINS:
        if hi > 180.0:
            mask = np.isfinite(rot) & (rot >= lo) & (rot <= 180.0)
            label = f"{int(lo)}-180"
        else:
            mask = np.isfinite(rot) & (rot >= lo) & (rot < hi)
            label = f"{int(lo)}-{int(hi)}"
        n = int(mask.sum())
        succ = int(successes[mask].sum()) if n else 0
        out[label] = {
            "n_tasks": n,
            "successes": succ,
            "success_rate": _round(100.0 * succ / n, 2) if n else None,
        }
    return out


def _feature_correlation(tasks: list[dict], feature: str, successes: np.ndarray) -> dict:
    x = np.asarray([t[feature] for t in tasks], dtype=np.float64)
    y = successes.astype(np.float64)
    valid = np.isfinite(x)
    xv, yv = x[valid], y[valid]
    n = int(valid.sum())
    res = {
        "n_valid": n,
        "mean": _round(xv.mean()) if n else None,
        "median": _round(np.median(xv)) if n else None,
        "std": _round(xv.std()) if n else None,
        "pearson_r": None,
        "pearson_p": None,
        "spearman_rho": None,
        "spearman_p": None,
        "mannwhitney_u": None,
        "mannwhitney_p": None,
        "mean_success": None,
        "mean_failure": None,
    }
    if n < 3 or float(xv.std()) == 0.0 or float(yv.std()) == 0.0:
        return res
    if sp_stats is not None:
        pr = sp_stats.pearsonr(xv, yv)
        res["pearson_r"] = _round(pr[0])
        res["pearson_p"] = _round(pr[1], 6)
        sr = sp_stats.spearmanr(xv, yv)
        res["spearman_rho"] = _round(sr[0])
        res["spearman_p"] = _round(sr[1], 6)
        xa, xb = xv[yv == 1.0], xv[yv == 0.0]
        if len(xa) > 0 and len(xb) > 0:
            mw = sp_stats.mannwhitneyu(xa, xb, alternative="two-sided")
            res["mannwhitney_u"] = _round(mw[0])
            res["mannwhitney_p"] = _round(mw[1], 6)
    else:
        # Minimal fallback without SciPy: Pearson r only.
        r = float(np.corrcoef(xv, yv)[0, 1])
        res["pearson_r"] = _round(r)
    xa, xb = xv[yv == 1.0], xv[yv == 0.0]
    if len(xa):
        res["mean_success"] = _round(xa.mean())
    if len(xb):
        res["mean_failure"] = _round(xb.mean())
    return res


def _summary_stats(tasks: list[dict]) -> dict:
    out = {}
    for feat in FEATURE_NAMES:
        x = np.asarray([t[feat] for t in tasks], dtype=np.float64)
        x = x[np.isfinite(x)]
        if len(x) == 0:
            out[feat] = {"n": 0}
            continue
        out[feat] = {
            "n": int(len(x)),
            "min": _round(x.min()),
            "p25": _round(np.percentile(x, 25)),
            "median": _round(np.median(x)),
            "p75": _round(np.percentile(x, 75)),
            "max": _round(x.max()),
            "mean": _round(x.mean()),
            "std": _round(x.std()),
        }
    return out


def _task_brief(t: dict, model_success: dict[str, bool], models: list[str]) -> dict:
    out = {
        "task": int(t["task"]),
        "required_block_rotation_deg": _round(t["required_block_rotation_deg"]),
        "block_translation": _round(t["block_translation"]),
        "agent_displacement": _round(t["agent_displacement"]),
        "position_distance": _round(t["position_distance"]),
        "initial_agent_block_dist": _round(t["initial_agent_block_dist"]),
        "goal_agent_block_dist": _round(t["goal_agent_block_dist"]),
    }
    for m in models:
        out[f"success_{m}"] = bool(model_success.get(m, False))
    return out


def analyse_pusht_failures(
    eval_trajs: Path,
    metrics_root: Path,
    models: list[str],
    seed: int = 42,
    num_tasks: int = 50,
    top_k: int = 10,
    eval_subdir: str = "eval_l2",
    resolve_by_policy: bool = False,
) -> dict:
    payload = torch.load(eval_trajs, map_location="cpu", weights_only=False)
    tasks = _extract_tasks(payload, num_tasks)
    n = len(tasks)

    policy_map: dict[str, dict] = {}
    if resolve_by_policy:
        policy_map = _discover_policy_mapped_metrics(metrics_root, seed, eval_subdir, n, models)

    model_success: dict[str, np.ndarray] = {}
    model_metrics_path: dict[str, str | None] = {}
    model_policy: dict[str, str | None] = {}
    model_policy_stem: dict[str, str | None] = {}
    model_resolved_by_policy: dict[str, bool] = {}
    missing_models: list[str] = []
    for model in models:
        if resolve_by_policy and model in policy_map:
            entry = policy_map[model]
            model_success[model] = np.asarray(entry["successes"], dtype=bool)
            model_metrics_path[model] = str(entry["metrics_path"])
            model_policy[model] = entry["policy"]
            model_policy_stem[model] = entry["policy_stem"]
            model_resolved_by_policy[model] = True
            continue
        if resolve_by_policy and policy_map:
            # Policy scan succeeded for other arms; do not fall back to a possibly swapped dir.
            missing_models.append(model)
            model_metrics_path[model] = None
            model_policy[model] = None
            model_policy_stem[model] = None
            model_resolved_by_policy[model] = False
            continue
        successes, path, policy, stem = _load_metrics(
            metrics_root, model, seed, n, eval_subdir=eval_subdir
        )
        model_policy[model] = policy
        model_policy_stem[model] = stem
        model_resolved_by_policy[model] = False
        if successes is None:
            missing_models.append(model)
            model_metrics_path[model] = str(path) if path is not None else None
            continue
        model_success[model] = np.asarray(successes, dtype=bool)
        model_metrics_path[model] = str(path)

    if not model_success:
        raise FileNotFoundError(
            f"No metrics.yaml found under {metrics_root} for models={models} seed={seed} "
            f"eval_subdir={eval_subdir} resolve_by_policy={resolve_by_policy}"
        )

    models_loaded = [m for m in models if m in model_success]
    model_results: dict[str, dict] = {}
    for model in models_loaded:
        succ = model_success[model]
        model_results[model] = {
            "metrics_path": model_metrics_path[model],
            "policy": model_policy.get(model),
            "policy_stem": model_policy_stem.get(model),
            "resolved_by_policy": bool(model_resolved_by_policy.get(model, False)),
            "num_tasks": n,
            "num_successes": int(succ.sum()),
            "success_rate": _round(100.0 * float(succ.mean()), 2),
            "rotation_bins": _rotation_bins(tasks, succ),
            "correlations": {
                feat: _feature_correlation(tasks, feat, succ) for feat in FEATURE_NAMES
            },
            "failed_tasks": [
                _task_brief(tasks[i], {m: bool(model_success[m][i]) for m in models_loaded}, models_loaded)
                for i in np.nonzero(~succ)[0]
            ],
        }

    discordant: dict[str, dict] = {}
    for a, b in combinations(models_loaded, 2):
        ya, yb = model_success[a], model_success[b]
        only_a = np.nonzero(ya & ~yb)[0]
        only_b = np.nonzero(~ya & yb)[0]
        both_s = np.nonzero(ya & yb)[0]
        both_f = np.nonzero(~ya & ~yb)[0]
        groups = {
            "both_success": both_s,
            "both_fail": both_f,
            "only_a_success": only_a,
            "only_b_success": only_b,
        }
        mean_features = {}
        for gname, idxs in groups.items():
            entry = {"n": int(len(idxs))}
            for feat in FEATURE_NAMES:
                vals = np.asarray([tasks[i][feat] for i in idxs], dtype=np.float64)
                vals = vals[np.isfinite(vals)]
                entry[feat] = _round(vals.mean()) if len(vals) else None
            mean_features[gname] = entry
        pair_key = f"{a}_vs_{b}"
        discordant[pair_key] = {
            "a": a,
            "b": b,
            "counts": {
                "both_success": int(len(both_s)),
                "both_fail": int(len(both_f)),
                "only_a_success": int(len(only_a)),
                "only_b_success": int(len(only_b)),
                "total_discordant": int(len(only_a) + len(only_b)),
            },
            "mean_features_by_outcome": mean_features,
            "discordant_tasks": [
                _task_brief(
                    tasks[i],
                    {m: bool(model_success[m][i]) for m in models_loaded},
                    models_loaded,
                )
                for i in sorted(set(only_a.tolist()) | set(only_b.tolist()))
            ],
            "top_discordant_by_rotation": [
                _task_brief(
                    tasks[i],
                    {m: bool(model_success[m][i]) for m in models_loaded},
                    models_loaded,
                )
                for i in sorted(
                    set(only_a.tolist()) | set(only_b.tolist()),
                    key=lambda idx: (
                        tasks[idx]["required_block_rotation_deg"]
                        if math.isfinite(tasks[idx]["required_block_rotation_deg"])
                        else -1.0
                    ),
                    reverse=True,
                )[: int(top_k)]
            ],
        }

    task_table = [
        _task_brief(
            tasks[i],
            {m: bool(model_success[m][i]) for m in models_loaded},
            models_loaded,
        )
        for i in range(n)
    ]

    return {
        "eval_trajs": str(eval_trajs),
        "metrics_root": str(metrics_root),
        "seed": int(seed),
        "eval_subdir": str(eval_subdir),
        "resolve_by_policy": bool(resolve_by_policy),
        "num_tasks": n,
        "goal_offset_steps": payload.get("goal_offset_steps") if isinstance(payload, dict) else None,
        "eval_budget": payload.get("eval_budget") if isinstance(payload, dict) else None,
        "models": model_results,
        "models_loaded": models_loaded,
        "missing_models": missing_models,
        "target_summary": _summary_stats(tasks),
        "discordant": discordant,
        "tasks": task_table,
    }


def write_csv(path: Path, result: dict) -> None:
    models = result["models_loaded"]
    rows = []
    for t in result["tasks"]:
        row = dict(t)
        for m in models:
            row[f"success_{m}"] = t[f"success_{m}"]
        rows.append(row)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _print_summary(result: dict) -> None:
    print("=" * 78)
    print(
        f"Push-T failure analysis: {result['num_tasks']} tasks | seed={result['seed']} | "
        f"eval_subdir={result.get('eval_subdir')} resolve_by_policy={result.get('resolve_by_policy')} | "
        f"models={result['models_loaded']}"
    )
    if result["missing_models"]:
        print(f"[warn] Missing metrics for: {result['missing_models']}")
    print("=" * 78)
    for model in result["models_loaded"]:
        m = result["models"][model]
        print(
            f"\n[{model}] SR={m['success_rate']}% ({m['num_successes']}/{m['num_tasks']})"
            f" | policy={m.get('policy')} | metrics={m.get('metrics_path')}"
        )
        bins = " | ".join(
            f"{label}: {v['success_rate']}% ({v['successes']}/{v['n_tasks']})"
            if v["n_tasks"]
            else f"{label}: n/a"
            for label, v in m["rotation_bins"].items()
        )
        print(f"  rotation bins: {bins}")
        for feat in ("required_block_rotation_deg", "block_translation", "agent_displacement"):
            c = m["correlations"][feat]
            print(
                f"  {feat}: r={c['pearson_r']} (p={c['pearson_p']}) "
                f"rho={c['spearman_rho']} (p={c['spearman_p']}) "
                f"MW p={c['mannwhitney_p']} | success_mean={c['mean_success']} fail_mean={c['mean_failure']}"
            )
    for key, d in result["discordant"].items():
        c = d["counts"]
        print(
            f"\nDiscordant {key}: both_succ={c['both_success']} both_fail={c['both_fail']} "
            f"only_{d['a']}_succ={c['only_a_success']} only_{d['b']}_succ={c['only_b_success']}"
        )
        for g in ("only_a_success", "only_b_success"):
            mf = d["mean_features_by_outcome"][g]
            print(
                f"  {g} (n={mf['n']}): rotation={mf['required_block_rotation_deg']} "
                f"block_translation={mf['block_translation']} agent_disp={mf['agent_displacement']}"
            )


def main():
    parser = argparse.ArgumentParser(description="Push-T failed-task vs required-rotation correlation.")
    parser.add_argument("--eval-trajs", type=Path, required=True)
    parser.add_argument("--metrics-root", type=Path, required=True)
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="Model directory names (space-separated and/or comma-separated).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-tasks", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--eval-subdir",
        default="eval_l2",
        help="Evaluation subdirectory under each model/seed dir (e.g. eval_l2_pymunk730).",
    )
    parser.add_argument(
        "--resolve-by-policy",
        action="store_true",
        help=(
            "Map eval directories to model arms by reading eval_config.yaml's policy checkpoint "
            "stem under metrics_root/*/seed{seed}/{eval_subdir}/ (handles swapped directories)."
        ),
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()

    models: list[str] = []
    for item in args.models:
        models.extend([m.strip() for m in str(item).split(",") if m.strip()])

    result = analyse_pusht_failures(
        args.eval_trajs,
        args.metrics_root,
        models,
        seed=args.seed,
        num_tasks=args.num_tasks,
        top_k=args.top_k,
        eval_subdir=args.eval_subdir,
        resolve_by_policy=args.resolve_by_policy,
    )
    _print_summary(result)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(f"\nSaved JSON: {args.out}")
    if args.csv is not None:
        write_csv(args.csv, result)
        print(f"Saved CSV:  {args.csv}")


if __name__ == "__main__":
    main()
