# socaJEPA Experiment Design & Research Flow

A practical guide to **what each experiment proves, which model arms answer each Research Question, and which notebook runs each step**. For architectural math and implementation specs, see [spec.md](spec.md); for empirical run history, see [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

---

## 1. Big-Picture Research Flow

All experiments keep the upstream **2-level H-JEPA (`H-JEPA L2`)** objective, `BatchNorm1d(2048)` heads, predictor, Level-2 hierarchy, and 50-task MPC planner **identical**, varying **only the Level-1 visual tokenizer (`Uniform-256` vs. `64`/`88`/`96`-token variants)**.

```mermaid
flowchart TD
    P["Pre-Stage Smoke Tests (Optional Sanity)<br/>fourroom_mini_smoke_test.ipynb & pusht_10k_smoke_test.ipynb"] --> S0A

    subgraph S0["Stage 0 — FourRoom Go/No-Go Gate (Colab L4 bf16-mixed, Seed 42)"]
        S0A["1. T4/L4 Profile + Uniform-256 Calibration + socaJEPA-96 (s42)<br/>fourroom_train.ipynb & fourroom_eval.ipynb"] --> S0B["Check 5 Gates:<br/>VRAM/Speed, H1-H3 Grads, SADL, Recall > 62.5%, SR%"]
        S0B --> S0C["2. Controls: Uniform-64 & Random-Split-96 (s42)<br/>fourroom_train.ipynb & fourroom_eval.ipynb"]
    end

    S0C -->|"All 5 Gates Pass"| S1

    subgraph S1["Stage 1 — Mechanism & Ablation Proof (Seed 42)"]
        S1A["FourRoom Ablations (Colab L4)<br/>QuadTree-A (88) & STE-Only<br/>fourroom_train.ipynb"]
        S1B["Push-T Main + Controls + Ablation (Colab L4)<br/>socaJEPA-96, Uniform-64, Random-Split-96, IDM-Only<br/>pusht_train.ipynb"]
    end

    S1A --> S2
    S1B --> S2

    subgraph S2["Stage 2 — 3-Seed Scaling & OOD Stress Tests"]
        S2A["FourRoom Seeds 43, 44 (Colab L4)<br/>fourroom_train.ipynb"]
        S2B["Push-T Seeds 43, 44 (Colab L4)<br/>pusht_train.ipynb"]
        S2C["OGBench Cube Seeds 42, 43, 44 (Colab L4)<br/>cube_train.ipynb"]
        S2D["Visual AntMaze Seeds 42, 43, 44 (Colab L4)<br/>antmaze_train.ipynb"]
        S2E["Zero-Shot OOD Distractors d=0..5<br/>Blue vs. Multicolor (Colab T4 / L4)<br/>fourroom_eval.ipynb (RUN_OOD_EVAL=True)"]
    end

    S2A --> S2E
```

### Why This Order?
1. **Stage 0 (FourRoom Gate, Seed 42):** Proves on the fastest benchmark (`FourRoom`) that `socaJEPA-96` saves VRAM/time, learns agent lock-on (`> 62.5%` cell recall), and beats `Uniform-64` / `Random-Split-96` while staying competitive with downloaded `Uniform-256` (`81.3 ± 6.7%`) **before** spending L4/T4 hours on ablations or multi-seed runs.
2. **Stage 1 (Surgical Ablations + Push-T, Seed 42):** Tests *why* `socaJEPA-96` works (`QuadTree-B` vs `QuadTree-A`, `H1/H2 IDM` vs `STE-Only`, and `H3 STE` vs `IDM-Only` on Push-T where the T-block starts stationary).
3. **Stage 2 (3-Seed Statistical Table + OOD Stress Test):** Scales `socaJEPA-96` across all 3 upstream seeds (`42, 43, 44`) on all 4 benchmarks (`FourRoom`, `Push-T`, `OGBench Cube`, `Visual AntMaze`) against the **12 downloaded official `H-JEPA 2` (`Uniform-256`) checkpoints**, plus zero-shot FourRoom OOD distractor sweeps (`d=0..5`).

---

## 2. Research Questions & Which Arms Answer Them

| RQ | Research Question | Arms Compared (How It Is Answered) | Primary Evidence / Metrics | Notebooks Providing the Answer |
| :--- | :--- | :--- | :--- | :--- |
| **RQ1** | **Accuracy-per-VRAM Pareto Frontier:** Can `socaJEPA-96` match or beat official `Uniform-256` planning SR% while slashing VRAM and step latency? | **3-point Pareto curve across token counts (`64 → 96 → 256`):**<br>• **`Uniform-64`** *(coarse lower bound, 64 tokens)*<br>• **`socaJEPA-96`** *(proposed, 96 tokens, 3 seeds × 4 envs)*<br>• **`Uniform-256`** *(downloaded official `H-JEPA 2` ceiling, 256 tokens, 3 seeds × 4 envs)* | • 50-task closed-loop planning SR% (mean ± SE across seeds `42, 43, 44`)<br>• Matched-batch peak VRAM (GB), ms/step, s/epoch, L1 GFLOPs (`bench_vram_speed.py`)<br>• Planner TFLOPs/ep | • [fourroom_{train,eval}.ipynb](../notebooks/colab/fourroom/fourroom_train.ipynb)<br>• [pusht_{train,eval}.ipynb](../notebooks/colab/pusht/pusht_train.ipynb)<br>• [cube_{train,eval}.ipynb](../notebooks/colab/cube/cube_train.ipynb)<br>• [antmaze_{train,eval}.ipynb](../notebooks/colab/antmaze/antmaze_train.ipynb) |
| **RQ2** | **Emergent Multi-Region Focus Without Detectors:** Does combining Coarse IDM (`H1/H2`) + Fine-Minus-Coarse STE (`H3`) beat matched-token random splits and discover both moving and stationary objects? | **Matched-96-token & gradient-highway comparison:**<br>• **`socaJEPA-96`** *(full `H1/H2 + H3`, 96 tokens)*<br>• **`Random-Split-96`** *(control: identical backbone with 8 random splits, proves focus beats +32 random tokens)*<br>• **`STE-Only`** *(ablation on FourRoom: no `H1/H2 IDM`, proves `IDM` speeds lock-on and avoids distractor capture)*<br>• **`IDM-Only`** *(ablation on Push-T: `ste_enabled=false`, proves `H3 STE` is needed to discover the stationary T-block)* | • Planning SR% (`socaJEPA-96` > `Random-Split-96`, `STE-Only`, `IDM-Only`)<br>• Agent & block coarse-cell recall on `o_t` and `o_goal` (`> 62.5%` vs `12.5%` chance)<br>• Gaze entropy / `top8_mass` & 3-tier split overlays (`*_splits.png`) | • [fourroom_train.ipynb](../notebooks/colab/fourroom/fourroom_train.ipynb) & [fourroom_eval.ipynb](../notebooks/colab/fourroom/fourroom_eval.ipynb)<br>• [pusht_train.ipynb](../notebooks/colab/pusht/pusht_train.ipynb) & [pusht_eval.ipynb](../notebooks/colab/pusht/pusht_eval.ipynb) |
| **RQ3** | **Wall Sharpness & Motion Preservation (`QuadTree-B` vs `QuadTree-A`):** Does keeping all 64 coarse background cells (`QuadTree-B Append`, 96 tokens) preserve maze walls and fine motion better than replacing split parents (`QuadTree-A Replace`, 88 tokens)? | **Tokenizer packing comparison on FourRoom (seed `42`):**<br>• **`socaJEPA-96`** *(`quadtree_b`: 64 coarse + 32 fine = 96 tokens)*<br>• **`QuadTree-A (88)`** *(`quadtree_a`: 56 unsplit coarse + 32 fine = 88 tokens)*<br>• **`Uniform-64`** *(64 coarse tokens — isolates coarse wall clarity alone)* | • FourRoom planning SR% & wall-clipping failure breakdown<br>• GroupKFold-5 Ridge `xy` $R^2$ (`pre-proj H` & `post-proj Z1`)<br>• Peak VRAM & ms/step overhead (`88` vs `96`) | • [fourroom_train.ipynb](../notebooks/colab/fourroom/fourroom_train.ipynb)<br>• [fourroom_eval.ipynb](../notebooks/colab/fourroom/fourroom_eval.ipynb) |
| **RQ4** | **Zero-Shot OOD Distractor Robustness:** Under unseen numbers and colors of uncontrollable distractors (`d = 0..5`), does `socaJEPA-96` resist visual clutter better than uniform and ablated baselines? | **Zero-shot frozen-checkpoint sweep on FourRoom (`blue d=0..5` & `multicolor d>=2`, skipping visually identical `multicolor d<=1`):**<br>• **`socaJEPA-96`** *(3 seeds: `42, 43, 44`)*<br>• **`Uniform-256`** *(3 downloaded seeds: `42, 43, 44`)*<br>• **`Uniform-64`** *(seed `42`)*<br>• **`Random-Split-96`** *(seed `42`)*<br>• **`STE-Only`** *(seed `42` — directly tests if `H1 IDM` prevents wasted splits on moving distractors)* | • 3-panel RQ4 figure (`plot_ood_distractor_curve`) across `xray_ood_*_d*.json` & `eval_ood_*`:<br>  1. Planning SR% degradation $\Delta\text{SR}$ vs `d` (`blue` clutter vs unseen `multicolor`)<br>  2. Distractor `distractor_mean_xy` Ridge leakage $R^2$ (`post Z1`)<br>  3. `distractor_split_rate` (vs exact `d/64` chance) & `distractor_recall_any` | • [fourroom_eval.ipynb](../notebooks/colab/fourroom/fourroom_eval.ipynb) (`RUN_OOD_EVAL=True`) |

> **Data-provenance caveat (FourRoom):** the official `val`, `probing`, and `probing_val` files are prefixes of the same `fourroom_tp35_d1` collection seed, so a substantial fraction of validation frames were seen during world-model training, probing heads are evaluated on a prefix of their own training file, and the 50 official planning tasks come from the val split. Treat probe/decoding $R^2$ as decodability diagnostics (not held-out generalization) and absolute planning SR as optimistic vs. a disjoint benchmark; because every arm uses the same official files and tasks, paired/relative claims remain valid. See [spec.md §4.2](spec.md#42-benchmarks-uniform-h-jepa-l2-anchors-seeds--platform-allocation) for details; no re-split for the current paper.

---

## 3. Master Experiment Matrix & Required Notebooks

**Total compute budget:** **19 full trained runs** on **Colab `L4`** (`bf16-mixed`, single GPU `bs = 128` across all 4 environments; Kaggle `T4 x2` used strictly for mini smoke tests, Gate-1 T4 profile, & optional OOD eval) + **12 downloaded official `H-JEPA 2` (`Uniform-256`) checkpoints** + **zero-shot OOD sweeps** (eval only).

### A. Pre-Stage Smoke Tests (Fast Verification Only — Not in Final 19-Run Table)

| Status | Purpose | Benchmark & Hardware | Config (`CONFIG_NAME`) | Budget | Notebook Needed |
| :---: | :--- | :--- | :--- | :--- | :--- |
| ✅ Done | FourRoom mini end-to-end checks (`learned_quadtree` & `sr_rope+attn_pool`) | FourRoom (`T4 x2`) | `fourroom_hjepa_l2_soca96` (`POS_MODE` + `READOUT_MODE` toggles) | `1M` transitions, `5 ep`, `50` eval tasks → **`learned_quadtree+cls`: `80.0%` SR** (`40/50`; `status="O"`, `100%` agent recall; **confounded** vs. Stage-0 `7 ep` L4 `sr_rope` `90.0%`); **`sr_rope+attn_pool`: `92.0%` SR** (`46/50`; same T4x2 budget/data as previous mini but both pos/readout differ, exact McNemar `p=0.146`; still not comparable to Stage-0; distractor split `3.66%` vs. chance `1.56%`) | [fourroom_mini_smoke_test.ipynb](../notebooks/kaggle/test/fourroom_mini_smoke_test.ipynb) |
| 🟡 Partial | Push-T 10k pilot (`learned_quadtree` vs. `sr_rope`; `cls` vs. `attn_pool`; `soca96` & `uniform64`) | Push-T (`T4 x2`) | `pusht_hjepa_l2_soca96` / `pusht_hjepa_l2_uniform64` (`POS_MODE`, `READOUT_MODE` toggles, 1 arm/session) | `Hanifanrn/pusht-10k` (`7,125` steps/ep ≈ `2.7–2.9 h/ep`), `3 ep` (~`8.2–8.6 h`); `soca96+learned_quadtree+cls`: **`16.0%` (`8/50`)**; `soca96+sr_rope+attn_pool`: **`8.0%` (`4/50`)**; `soca96+sr_rope+cls`: **`8.0%` (`4/50`)** (McNemar `cls` vs. `attn_pool`: `p=1.000`; both vs. `learned_quadtree`: `p=0.289`); `uniform64+learned_quadtree`: 5-task smoke only (`0/5`) | [pusht_10k_smoke_test.ipynb](../notebooks/kaggle/test/pusht_10k_smoke_test.ipynb) |

### B. Main Experiment Plan (Stages 0 → 1 → 2)

> Status legend: `✅ Done` = finished · `🟡 Partial` = subset of seeds/metrics done · `--` = not started.

| Status | Stage | Run # | Benchmark | Platform & Epochs | Arm Name | Exact `CONFIG_NAME` | Seeds | RQs Answered | Notebook Needed & Key Setting |
| :---: | :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| ✅ `s42` | **Stage 0** *(Calib)* | DL 1–3 | FourRoom | Kaggle `T4` / Colab `T4`/`L4` *(Download + Eval)* | **`Uniform-256`** *(Official Anchor)* | `fourroom_hjepa_l2` | `42` *(+ `43, 44` in Stage 2)* | RQ1, RQ3, RQ4 | [fourroom_eval.ipynb](../notebooks/colab/fourroom/fourroom_eval.ipynb) (`s42` done: `86.0%` SR) |
| ✅ | **Stage 0** *(Gate)* | **1** | FourRoom | Colab `L4`, `7 ep` (`bf16-mixed`, `bs=128`) | **`socaJEPA-96`** *(Main)* | `fourroom_hjepa_l2_soca96` | `42` | RQ1, RQ2, RQ3, RQ4 | [fourroom_train.ipynb](../notebooks/colab/fourroom/fourroom_train.ipynb) + [fourroom_eval.ipynb](../notebooks/colab/fourroom/fourroom_eval.ipynb) (`s42` done: **`90.0%`** SR) |
| ✅ | **Stage 0** *(Ctrl)* | **2** | FourRoom | Colab `L4`, `7 ep` | **`Uniform-64`** *(Coarse Floor)* | `fourroom_hjepa_l2_uniform64` | `42` | RQ1, RQ3, RQ4 | [fourroom_train.ipynb](../notebooks/colab/fourroom/fourroom_train.ipynb) + [fourroom_eval.ipynb](../notebooks/colab/fourroom/fourroom_eval.ipynb) (`s42` done: `94.0%` SR) |
| 🟡 | **Stage 0** *(Ctrl)* | **3** | FourRoom | Colab `L4`, `7 ep` | **`Random-Split-96`** *(Matched Control)* | `fourroom_hjepa_l2_rand96` | `42` | RQ2, RQ4 | [fourroom_train.ipynb](../notebooks/colab/fourroom/fourroom_train.ipynb) + [fourroom_eval.ipynb](../notebooks/colab/fourroom/fourroom_eval.ipynb) (`s42` legacy per-frame: `0.0%` SR — re-run under fixed-seed `random_split` + `learned_quadtree`) |
| `--` | **Stage 1** *(Abl)* | **4** | FourRoom | Colab `L4`, `7 ep` | **`QuadTree-A (88)`** *(Replace Abl.)* | `fourroom_hjepa_l2_qta88` | `42` | RQ3 | [fourroom_train.ipynb](../notebooks/colab/fourroom/fourroom_train.ipynb) + [fourroom_eval.ipynb](../notebooks/colab/fourroom/fourroom_eval.ipynb) (`SEED=42`) |
| `--` | **Stage 1** *(Abl)* | **5** | FourRoom | Colab `L4`, `7 ep` | **`STE-Only`** *(No H1/H2 IDM)* | `fourroom_hjepa_l2_ste_only` | `42` | RQ2, RQ4 | [fourroom_train.ipynb](../notebooks/colab/fourroom/fourroom_train.ipynb) + [fourroom_eval.ipynb](../notebooks/colab/fourroom/fourroom_eval.ipynb) (`SEED=42`) |
| 🟡 `s42` | **Stage 1** *(Main)* | **6** | Push-T | Colab `L4`, `9 ep` | **`socaJEPA-96`** *(Main)* | `pusht_hjepa_l2_soca96` | `42` | RQ1, RQ2 | [pusht_train.ipynb](../notebooks/colab/pusht/pusht_train.ipynb) + [pusht_eval.ipynb](../notebooks/colab/pusht/pusht_eval.ipynb) (`s42` done: `34.0%` `pymunk 7.3.0`; `block_ori` probe flag — diagnose before `43/44`) |
| 🟡 `s42` | **Stage 1** *(Ctrl)* | **7** | Push-T | Colab `L4`, `9 ep` | **`Uniform-64`** *(Coarse Floor)* | `pusht_hjepa_l2_uniform64` | `42` | RQ1 | [pusht_train.ipynb](../notebooks/colab/pusht/pusht_train.ipynb) + [pusht_eval.ipynb](../notebooks/colab/pusht/pusht_eval.ipynb) (`s42` done: **`32.0%`** `pymunk 7.3.0`) |
| `--` | **Stage 1** *(Ctrl)* | **8** | Push-T | Colab `L4`, `9 ep` | **`Random-Split-96`** *(Matched Control)* | `pusht_hjepa_l2_rand96` | `42` | RQ2 | [pusht_train.ipynb](../notebooks/colab/pusht/pusht_train.ipynb) + [pusht_eval.ipynb](../notebooks/colab/pusht/pusht_eval.ipynb) (`SEED=42`) |
| `--` | **Stage 1** *(Abl)* | **9** | Push-T | Colab `L4`, `9 ep` | **`IDM-Only`** *(No H3 STE)* | `pusht_hjepa_l2_idm_only` | `42` | RQ2 | [pusht_train.ipynb](../notebooks/colab/pusht/pusht_train.ipynb) + [pusht_eval.ipynb](../notebooks/colab/pusht/pusht_eval.ipynb) (`SEED=42`) |
| `--` | **Stage 2** *(Main)* | **10–11** | FourRoom | Colab `L4`, `7 ep` | **`socaJEPA-96`** *(Multi-Seed)* | `fourroom_hjepa_l2_soca96` | `43, 44` | RQ1, RQ2, RQ4 | [fourroom_train.ipynb](../notebooks/colab/fourroom/fourroom_train.ipynb) + [fourroom_eval.ipynb](../notebooks/colab/fourroom/fourroom_eval.ipynb) (`SEED=43` then `44`) |
| `--` | **Stage 2** *(Main)* | **12–13** | Push-T | Colab `L4`, `9 ep` | **`socaJEPA-96`** *(Multi-Seed)* | `pusht_hjepa_l2_soca96` | `43, 44` | RQ1, RQ2 | [pusht_train.ipynb](../notebooks/colab/pusht/pusht_train.ipynb) + [pusht_eval.ipynb](../notebooks/colab/pusht/pusht_eval.ipynb) (`SEED=43` then `44`) |
| 🟡 `s42` | **Stage 2** *(Calib)* | DL 4–6 | Push-T | Colab `T4`/`L4` *(Download + Eval)* | **`Uniform-256`** *(Official Anchor)* | `pusht_hjepa_l2` | `42, 43, 44` | RQ1 | [pusht_eval.ipynb](../notebooks/colab/pusht/pusht_eval.ipynb) (`s42` done: **`48.0%`** `pymunk 7.3.0`; `43, 44` pending) |
| `--` | **Stage 2** *(Main)* | **14–16** | OGBench Cube | Colab `L4`, `8 ep` | **`socaJEPA-96`** *(Main 3-Seed)* | `cube_hjepa_l2_soca96` | `42, 43, 44` | RQ1, RQ2 | [cube_train.ipynb](../notebooks/colab/cube/cube_train.ipynb) + [cube_eval.ipynb](../notebooks/colab/cube/cube_eval.ipynb) (`SEED=42, 43, 44`) |
| `--` | **Stage 2** *(Calib)* | DL 7–9 | OGBench Cube | Colab `T4`/`L4` *(Download + Eval)* | **`Uniform-256`** *(Official Anchor)* | `cube_hjepa_l2` | `42, 43, 44` | RQ1 | [cube_eval.ipynb](../notebooks/colab/cube/cube_eval.ipynb) (`EVAL_MODELS=["cube_hjepa_l2"]`, `SEEDS=[42,43,44]`) |
| `--` | **Stage 2** *(Main)* | **17–19** | Visual AntMaze | Colab `L4`, `5 ep` (`64×64`, `L1 proprio`) | **`socaJEPA-96`** *(Main 3-Seed)* | `ant_hjepa_l2_soca96` | `42, 43, 44` | RQ1 | [antmaze_train.ipynb](../notebooks/colab/antmaze/antmaze_train.ipynb) + [antmaze_eval.ipynb](../notebooks/colab/antmaze/antmaze_eval.ipynb) (`SEED=42, 43, 44`) |
| `--` | **Stage 2** *(Calib)* | DL 10–12 | Visual AntMaze | Colab `T4`/`L4` *(Download + Eval)* | **`Uniform-256`** *(Official Anchor)* | `ant_hjepa_l2` | `42, 43, 44` | RQ1 | [antmaze_eval.ipynb](../notebooks/colab/antmaze/antmaze_eval.ipynb) (`EVAL_MODELS=["ant_hjepa_l2"]`, `SEEDS=[42,43,44]`) |
| `--` | **Stage 2** *(OOD)* | **Eval Only** | FourRoom OOD | Colab `T4`/`L4` *(Zero-Shot)* | **`Uniform-256`** (3s), **`socaJEPA-96`** (3s), **`Uniform-64`** (s42), **`Random-Split-96`** (s42), **`STE-Only`** (s42) | `EVAL_MODELS` matching each frozen ckpt | `42, 43, 44` / `42` | RQ4 | [fourroom_eval.ipynb](../notebooks/colab/fourroom/fourroom_eval.ipynb) (`RUN_OOD_EVAL=True`) |

---

## 4. Notebook Directory Guide (12 Total: 9 Colab + 3 Kaggle)

All training and smoke notebooks now default to `POS_MODE = "learned_quadtree"` and `READOUT_MODE = "cls"`, and enforce official H-JEPA package parity (`torch==2.7.1+cu128` on Colab, with automatic driver fallback to PyPI `torch==2.7.1` on Kaggle, plus pinned `pymunk==7.3.0`, `mujoco==3.14.0`, `ogbench==1.2.1`, and `stable-pretraining==0.1.7`).

| Notebook | Platform | Role | When to Run |
| :--- | :--- | :--- | :--- |
| [fourroom_train.ipynb](../notebooks/colab/fourroom/fourroom_train.ipynb) | Colab `L4` | Local SSD (`/content/hjepa_data`), `bf16-mixed` `bs=128`, Drive `ckpts` auto-resume; `POS_MODE="learned_quadtree"`, `READOUT_MODE="cls"`; L4 profiling + FourRoom training | Retrain FourRoom `socaJEPA-96` + fixed-seed `Random-Split-96` (`learned_quadtree`), Stage 1 ablations, Stage 2 seeds |
| [fourroom_eval.ipynb](../notebooks/colab/fourroom/fourroom_eval.ipynb) | Colab `T4` / `L4` | `VAL_ONLY=1` multi-model/multi-seed 50-task planning eval (`EVAL_MODELS` defaults to `*_soca96_learned_quadtree`, recursive `spt/**/metrics.csv` scan), X-ray, split overlays, & zero-shot OOD `d0..d5` (`RUN_OOD_EVAL=True`) | After FourRoom checkpoints train (or baseline `Uniform-256` calib) |
| [pusht_train.ipynb](../notebooks/colab/pusht/pusht_train.ipynb) | Colab `L4` | Local SSD Push-T L4 profiling + training (`POS_MODE="learned_quadtree"`, `READOUT_MODE="cls"`, Drive `ckpts` auto-resume) | Stage 1 (`socaJEPA-96` `learned_quadtree`, `Random-Split-96`, controls/ablations) & Stage 2 (seeds `43, 44`) |
| [pusht_eval.ipynb](../notebooks/colab/pusht/pusht_eval.ipynb) | Colab `T4` / `L4` | Pinned-env (`pymunk==7.3.0`, `torch cu128`) `VAL_ONLY=1` Push-T 50-task eval with `eval_environment.json` provenance + X-ray/split overlays; `EVAL_MODELS` defaults to `pusht_hjepa_l2_soca96_learned_quadtree` with recursive `spt/**/metrics.csv` scan | After Push-T `learned_quadtree` (or any Push-T) checkpoint finishes training |
| [pusht_diagnostics.ipynb](../notebooks/colab/pusht/pusht_diagnostics.ipynb) | Colab `T4` / `L4` | Diagnostics only (no training/MPC): deep token/block/L2 probes, alpha sweep, nonlinear kNN/MLP, epoch sweep (`frameskip=5`), failure vs required-rotation correlation (includes `pusht_hjepa_l2_soca96_learned_quadtree` with exact `_policy_stem_to_model` matching) | After Push-T eval checkpoints/metrics exist |
| [cube_train.ipynb](../notebooks/colab/cube/cube_train.ipynb) | Colab `L4` | Local SSD OGBench Cube L4 profiling + training (`POS_MODE="learned_quadtree"`, `READOUT_MODE="cls"`, caches val split to Drive `val_cache/`) | Stage 2 after Stage 0 & Push-T |
| [cube_eval.ipynb](../notebooks/colab/cube/cube_eval.ipynb) | Colab `T4` / `L4` | Cube 50-task eval (`EVAL_MODELS` defaults to `*_soca96_learned_quadtree`, recursive `spt/**/metrics.csv` scan), X-ray, split overlays (reuses Drive `val_cache/`) | After Cube training or for `Uniform-256` calibration |
| [antmaze_train.ipynb](../notebooks/colab/antmaze/antmaze_train.ipynb) | Colab `L4` | Local SSD Visual AntMaze (`64×64`, `P=4`, L1 `proprio`, `POS_MODE="learned_quadtree"`, `READOUT_MODE="cls"`) L4 profiling + training | Stage 2 after Stage 0 & Push-T |
| [antmaze_eval.ipynb](../notebooks/colab/antmaze/antmaze_eval.ipynb) | Colab `T4` / `L4` | `VAL_ONLY=1` AntMaze 50-task eval (`EVAL_MODELS` defaults to `*_soca96_learned_quadtree`, recursive `spt/**/metrics.csv` scan), X-ray, split overlays (`EVAL_MODELS × SEEDS`) | After AntMaze training or for `Uniform-256` calibration |
| [fourroom_mini_smoke_test.ipynb](../notebooks/kaggle/test/fourroom_mini_smoke_test.ipynb) | Kaggle `T4 x2` | Fast FourRoom mini e2e verification (`1M`/`250k`); defaults `POS_MODE="learned_quadtree"`, `READOUT_MODE="cls"`; runs `pytest h_jepa/tests -v`; non-colliding `_ARCH_SUFFIX` | **Done:** `soca96+learned_quadtree+cls` `5 ep` `80.0%` and `soca96+sr_rope+attn_pool` `5 ep` `1M` `92.0%` (50 tasks); rerun only for new pos/readout modes |
| [pusht_10k_smoke_test.ipynb](../notebooks/kaggle/test/pusht_10k_smoke_test.ipynb) | Kaggle `T4 x2` | Single-arm `Hanifanrn/pusht-10k` pilot/smoke test: defaults `POS_MODE="learned_quadtree"`, `READOUT_MODE="cls"` (toggleable); runs `pytest h_jepa/tests -v`, `probe_deep`, + 50-task eval | **Done:** `soca96+sr_rope+cls` `3 ep` (**`8.0%`**, `4/50`), `soca96+sr_rope+attn_pool` `3 ep` (**`8.0%`**, `4/50`), and `soca96+learned_quadtree+cls` (**`16.0%`**, `8/50`) |
| [pusht_eval_only.ipynb](../notebooks/kaggle/test/pusht_eval_only.ipynb) | Kaggle `T4 x2` | Standalone Push-T 50-task eval-only runner with pinned `pymunk==7.3.0` + `torch==2.7.1+cu128`/driver-fallback parity | Running standalone Push-T evals on Kaggle without retraining |

---

## 5. Current Status & Immediate Next Action

- **Completed:** **Stage 0 Complete** on FourRoom (`seed=42`, Colab `L4` `bf16-mixed`, `bs=128`): `socaJEPA-96` **`90.0%`** (`45/50`, `status="N"`, `100%` agent recall, `-52.1%` VRAM) vs. Official `Uniform-256` `86.0%` (`43/50`), `Uniform-64` `94.0%` (`47/50`), and legacy per-frame `Random-Split-96` `0.0%` (`0/50`). **Push-T `seed=42` (`pymunk==7.3.0`):** Official `Uniform-256` **`48.0%`** (`24/50`), `socaJEPA-96` **`34.0%`** (`17/50`), and `Uniform-64` **`32.0%`** (`16/50`); zero-training `probe_deep` isolated `[CLS]`-only pooling as the `block_ori` bottleneck (`block_coarse_mean = 0.837` / `post = 0.795` / `l2_from_block_coarse_mean = 0.732` vs `cls_post = 0.077`). Implemented `pos_mode="learned_quadtree"` and `readout_mode="attn_pool"` (RoPE-free spatial readout, `f378c53`). **Kaggle `T4 x2` pilots (`seed=42`):** FourRoom mini `5 ep` (`1M` transitions, 50 tasks) — `soca96+learned_quadtree+cls` **`80.0%`** (`40/50`, `100%` agent recall, `status="O"`; confounded vs. Stage-0 `7 ep` L4 `sr_rope` `90.0%`) and `soca96+sr_rope+attn_pool` **`92.0%`** (`46/50`, `100%` agent recall, `status="O"`, but distractor split `3.66%` vs. chance `1.56%`; same T4x2 budget/data as previous mini though both pos/readout differ, exact McNemar `p=0.146`; still not comparable to Stage-0). Push-T 10k `3 ep` (50 tasks) — `soca96+learned_quadtree+cls` **`16.0%`** (`8/50`, `block_xy` decodable but `block_ori` weak with steep rotation failure), `soca96+sr_rope+attn_pool` **`8.0%`** (`4/50`; pooled readout still fails `block_ori`: `cls_pre -0.116`, `cls_post -0.182`, `l2 -0.243`; `block_coarse_mean = 0.630`; readout block attention `14.1%` vs. `16.7%` for `sr_rope+cls`), and `soca96+sr_rope+cls` **`8.0%`** (`4/50`; `0–10°: 50% (2/4)`, `10–30°: 20% (1/5)`, `30–60°: 12.5% (1/8)`, `60–180°: 0% (0/33)`, `r=-0.394, p=0.0046`; McNemar vs. `sr_rope+attn_pool` **`p=1.000`**, both vs. `learned_quadtree+cls` `p=0.289`); `Uniform-64+learned_quadtree` still only has a 5-task smoke eval (`0/5`).
- **`2026-12-21` Audit & Test Redesign:** Fixed `random_split` into a single persistent seed-deterministic buffer (`fixed_rand_splits`), hardened AntMaze `FusionEncoder` resume fingerprinting & recursive `spt/**/metrics.csv` detection, fixed `analyze_pusht_failures.py` stem collision and `GpuVramAndThroughputCallback` mid-epoch resume telemetry, unified all 12 notebooks to official H-JEPA package parity (`torch==2.7.1+cu128` + pinned physics/training libs, Kaggle driver fallback) with `POS_MODE = "learned_quadtree"` / `READOUT_MODE = "cls"` defaults, and refactored the monolithic `test_socajepa.py` into 5 focused modules in `h_jepa/tests/` (**`49/49` passing**). Full reasoning in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).
- **Next:** Run full Colab `L4` `socaJEPA-96` (`learned_quadtree + cls`, `seed=42`) on **Push-T** and retrain **FourRoom** (`socaJEPA-96` + fixed-seed `Random-Split-96` under `learned_quadtree + cls`, `seed=42`) before scaling seeds `43/44` and moving to OGBench Cube / Visual AntMaze.
