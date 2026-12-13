# socaJEPA Experiment Design & Research Flow

A practical guide to **what each experiment proves, which model arms answer each Research Question, and which notebook runs each step**. For architectural math and implementation specs, see [spec.md](spec.md); for empirical run history, see [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

---

## 1. Big-Picture Research Flow

All experiments keep the upstream **2-level H-JEPA (`H-JEPA L2`)** objective, `BatchNorm1d(2048)` heads, predictor, Level-2 hierarchy, and 50-task MPC planner **identical**, varying **only the Level-1 visual tokenizer (`Uniform-256` vs. `64`/`88`/`96`-token variants)**.

```mermaid
flowchart TD
    P["Pre-Stage Smoke Tests (Optional Sanity)<br/>fourroom_mini_smoke_test.ipynb & pusht_10k_smoke_test.ipynb"] --> S0A

    subgraph S0["Stage 0 — FourRoom Go/No-Go Gate (Kaggle T4 x2, Seed 42)"]
        S0A["1. Profile + Uniform-256 Calibration + socaJEPA-96 (s42)<br/>fourroom_stage0_gate.ipynb"] --> S0B["Check 5 Gates:<br/>VRAM/Speed, H1-H3 Grads, SADL, Recall > 62.5%, SR%"]
        S0B --> S0C["2. Controls: Uniform-64 & Random-Split-96 (s42)<br/>fourroom_stage0_gate.ipynb / fourroom_soca_train.ipynb"]
    end

    S0C -->|"All 5 Gates Pass"| S1

    subgraph S1["Stage 1 — Mechanism & Ablation Proof (Seed 42)"]
        S1A["FourRoom Ablations (Kaggle T4 x2)<br/>QuadTree-A (88) & STE-Only<br/>fourroom_soca_train.ipynb"]
        S1B["Push-T Main + Controls + Ablation (Colab L4)<br/>socaJEPA-96, Uniform-64, Random-Split-96, IDM-Only<br/>pusht_soca_l2.ipynb"]
    end

    S1A --> S2
    S1B --> S2

    subgraph S2["Stage 2 — 3-Seed Scaling & OOD Stress Tests"]
        S2A["FourRoom Seeds 43, 44 (Kaggle T4 x2)<br/>fourroom_soca_train.ipynb"]
        S2B["Push-T Seeds 43, 44 (Colab L4)<br/>pusht_soca_l2.ipynb"]
        S2C["OGBench Cube Seeds 42, 43, 44 (Colab L4)<br/>cube_soca_l2.ipynb"]
        S2D["Visual AntMaze Seeds 42, 43, 44 (Colab L4)<br/>antmaze_soca_l2.ipynb"]
        S2E["Zero-Shot OOD Distractors d=0..5<br/>Blue vs. Multicolor (Kaggle T4 x2)<br/>fourroom_soca_ood_eval.ipynb"]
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
| **RQ1** | **Accuracy-per-VRAM Pareto Frontier:** Can `socaJEPA-96` match or beat official `Uniform-256` planning SR% while slashing VRAM and step latency? | **3-point Pareto curve across token counts (`64 → 96 → 256`):**<br>• **`Uniform-64`** *(coarse lower bound, 64 tokens)*<br>• **`socaJEPA-96`** *(proposed, 96 tokens, 3 seeds × 4 envs)*<br>• **`Uniform-256`** *(downloaded official `H-JEPA 2` ceiling, 256 tokens, 3 seeds × 4 envs)* | • 50-task closed-loop planning SR% (mean ± SE across seeds `42, 43, 44`)<br>• Matched-batch peak VRAM (GB), ms/step, s/epoch, L1 GFLOPs (`bench_vram_speed.py`)<br>• Planner TFLOPs/ep | • [fourroom_stage0_gate.ipynb](../notebooks/kaggle/fourroom_stage0_gate.ipynb)<br>• [fourroom_soca_train.ipynb](../notebooks/kaggle/fourroom_soca_train.ipynb)<br>• [pusht_soca_l2.ipynb](../notebooks/colab/pusht_soca_l2.ipynb)<br>• [cube_soca_l2.ipynb](../notebooks/colab/cube_soca_l2.ipynb)<br>• [antmaze_soca_l2.ipynb](../notebooks/colab/antmaze_soca_l2.ipynb) |
| **RQ2** | **Emergent Multi-Region Focus Without Detectors:** Does combining Coarse IDM (`H1/H2`) + Fine-Minus-Coarse STE (`H3`) beat matched-token random splits and discover both moving and stationary objects? | **Matched-96-token & gradient-highway comparison:**<br>• **`socaJEPA-96`** *(full `H1/H2 + H3`, 96 tokens)*<br>• **`Random-Split-96`** *(control: identical backbone with 8 random splits, proves focus beats +32 random tokens)*<br>• **`STE-Only`** *(ablation on FourRoom: no `H1/H2 IDM`, proves `IDM` speeds lock-on and avoids distractor capture)*<br>• **`IDM-Only`** *(ablation on Push-T: `ste_enabled=false`, proves `H3 STE` is needed to discover the stationary T-block)* | • Planning SR% (`socaJEPA-96` > `Random-Split-96`, `STE-Only`, `IDM-Only`)<br>• Agent & block coarse-cell recall on `o_t` and `o_goal` (`> 62.5%` vs `12.5%` chance)<br>• Gaze entropy / `top8_mass` & 3-tier split overlays (`*_splits.png`) | • [fourroom_stage0_gate.ipynb](../notebooks/kaggle/fourroom_stage0_gate.ipynb)<br>• [fourroom_soca_train.ipynb](../notebooks/kaggle/fourroom_soca_train.ipynb)<br>• [pusht_soca_l2.ipynb](../notebooks/colab/pusht_soca_l2.ipynb) |
| **RQ3** | **Wall Sharpness & Motion Preservation (`QuadTree-B` vs `QuadTree-A`):** Does keeping all 64 coarse background cells (`QuadTree-B Append`, 96 tokens) preserve maze walls and fine motion better than replacing split parents (`QuadTree-A Replace`, 88 tokens)? | **Tokenizer packing comparison on FourRoom (seed `42`):**<br>• **`socaJEPA-96`** *(`quadtree_b`: 64 coarse + 32 fine = 96 tokens)*<br>• **`QuadTree-A (88)`** *(`quadtree_a`: 56 unsplit coarse + 32 fine = 88 tokens)*<br>• **`Uniform-64`** *(64 coarse tokens — isolates coarse wall clarity alone)* | • FourRoom planning SR% & wall-clipping failure breakdown<br>• GroupKFold-5 Ridge `xy` $R^2$ (`pre-proj H` & `post-proj Z1`)<br>• Peak VRAM & ms/step overhead (`88` vs `96`) | • [fourroom_stage0_gate.ipynb](../notebooks/kaggle/fourroom_stage0_gate.ipynb)<br>• [fourroom_soca_train.ipynb](../notebooks/kaggle/fourroom_soca_train.ipynb) |
| **RQ4** | **Zero-Shot OOD Distractor Robustness:** Under unseen numbers and colors of uncontrollable distractors (`d = 0..5`), does `socaJEPA-96` resist visual clutter better than uniform and ablated baselines? | **Zero-shot frozen-checkpoint sweep on FourRoom (`blue d=0..5` & `multicolor d>=2`, skipping visually identical `multicolor d<=1`):**<br>• **`socaJEPA-96`** *(3 seeds: `42, 43, 44`)*<br>• **`Uniform-256`** *(3 downloaded seeds: `42, 43, 44`)*<br>• **`Uniform-64`** *(seed `42`)*<br>• **`Random-Split-96`** *(seed `42`)*<br>• **`STE-Only`** *(seed `42` — directly tests if `H1 IDM` prevents wasted splits on moving distractors)* | • 3-panel RQ4 figure (`plot_ood_distractor_curve`) across `xray_ood_*_d*.json` & `eval_ood_*`:<br>  1. Planning SR% degradation $\Delta\text{SR}$ vs `d` (`blue` clutter vs unseen `multicolor`)<br>  2. Distractor `distractor_mean_xy` Ridge leakage $R^2$ (`post Z1`)<br>  3. `distractor_split_rate` (vs exact `d/64` chance) & `distractor_recall_any` | • [fourroom_soca_ood_eval.ipynb](../notebooks/kaggle/fourroom_soca_ood_eval.ipynb) |

> **Data-provenance caveat (FourRoom):** the official `val`, `probing`, and `probing_val` files are prefixes of the same `fourroom_tp35_d1` collection seed, so a substantial fraction of validation frames were seen during world-model training, probing heads are evaluated on a prefix of their own training file, and the 50 official planning tasks come from the val split. Treat probe/decoding $R^2$ as decodability diagnostics (not held-out generalization) and absolute planning SR as optimistic vs. a disjoint benchmark; because every arm uses the same official files and tasks, paired/relative claims remain valid. See [spec.md §4.2](spec.md#42-benchmarks-uniform-h-jepa-l2-anchors-seeds--platform-allocation) for details; no re-split for the current paper.

---

## 3. Master Experiment Matrix & Required Notebooks

**Total compute budget:** **19 trained runs** (`7` on Kaggle `T4 x2` + `12` on Colab `L4`) + **12 downloaded official `H-JEPA 2` (`Uniform-256`) checkpoints** + **zero-shot OOD sweeps** (eval only).

### A. Pre-Stage Smoke Tests (Fast Verification Only — Not in Final 19-Run Table)

| Purpose | Benchmark & Hardware | Config (`CONFIG_NAME`) | Budget | Notebook Needed |
| :--- | :--- | :--- | :--- | :--- |
| FourRoom mini end-to-end check | FourRoom (`T4 x2`) | `fourroom_hjepa_l2_soca96` (or controls) | `100k`–`250k` transitions, `3–4 ep`, `5` eval tasks | [fourroom_mini_smoke_test.ipynb](../notebooks/kaggle/test/fourroom_mini_smoke_test.ipynb) |
| Push-T 10k pilot check | Push-T (`T4 x2`) | `pusht_hjepa_l2_soca96` (or controls) | `Hanifanrn/pusht-10k`, `2 ep`, `5` eval tasks | [pusht_10k_smoke_test.ipynb](../notebooks/kaggle/test/pusht_10k_smoke_test.ipynb) |

### B. Main Experiment Plan (Stages 0 → 1 → 2)

| Stage | Run # | Benchmark | Platform & Epochs | Arm Name | Exact `CONFIG_NAME` | Seeds | RQs Answered | Notebook Needed & Key Setting |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **Stage 0** *(Calib)* | DL 1–3 | FourRoom | Kaggle `T4 x2` *(Download + Eval)* | **`Uniform-256`** *(Official Anchor)* | `fourroom_hjepa_l2` | `42` *(+ `43, 44` in Stage 2)* | RQ1, RQ3, RQ4 | [fourroom_stage0_gate.ipynb](../notebooks/kaggle/fourroom_stage0_gate.ipynb) (`RUN_BASELINE_XRAY=True`, `SKIP_TRAINING=True` optional) |
| **Stage 0** *(Gate)* | **1** | FourRoom | Kaggle `T4 x2`, `7 ep` | **`socaJEPA-96`** *(Main)* | `fourroom_hjepa_l2_soca96` | `42` | RQ1, RQ2, RQ3, RQ4 | [fourroom_stage0_gate.ipynb](../notebooks/kaggle/fourroom_stage0_gate.ipynb) (`CONFIG_NAME="fourroom_hjepa_l2_soca96"`, `SEED=42`) |
| **Stage 0** *(Ctrl)* | **2** | FourRoom | Kaggle `T4 x2`, `7 ep` | **`Uniform-64`** *(Coarse Floor)* | `fourroom_hjepa_l2_uniform64` | `42` | RQ1, RQ3, RQ4 | [fourroom_soca_train.ipynb](../notebooks/kaggle/fourroom_soca_train.ipynb) *(or `fourroom_stage0_gate.ipynb`)* (`CONFIG_NAME="fourroom_hjepa_l2_uniform64"`, `SEED=42`) |
| **Stage 0** *(Ctrl)* | **3** | FourRoom | Kaggle `T4 x2`, `7 ep` | **`Random-Split-96`** *(Matched Control)* | `fourroom_hjepa_l2_rand96` | `42` | RQ2, RQ4 | [fourroom_soca_train.ipynb](../notebooks/kaggle/fourroom_soca_train.ipynb) *(or `fourroom_stage0_gate.ipynb`)* (`CONFIG_NAME="fourroom_hjepa_l2_rand96"`, `SEED=42`) |
| **Stage 1** *(Abl)* | **4** | FourRoom | Kaggle `T4 x2`, `7 ep` | **`QuadTree-A (88)`** *(Replace Abl.)* | `fourroom_hjepa_l2_qta88` | `42` | RQ3 | [fourroom_soca_train.ipynb](../notebooks/kaggle/fourroom_soca_train.ipynb) (`CONFIG_NAME="fourroom_hjepa_l2_qta88"`, `SEED=42`) |
| **Stage 1** *(Abl)* | **5** | FourRoom | Kaggle `T4 x2`, `7 ep` | **`STE-Only`** *(No H1/H2 IDM)* | `fourroom_hjepa_l2_ste_only` | `42` | RQ2, RQ4 | [fourroom_soca_train.ipynb](../notebooks/kaggle/fourroom_soca_train.ipynb) (`CONFIG_NAME="fourroom_hjepa_l2_ste_only"`, `SEED=42`) |
| **Stage 1** *(Main)* | **6** | Push-T | Colab `L4`, `9 ep` | **`socaJEPA-96`** *(Main)* | `pusht_hjepa_l2_soca96` | `42` | RQ1, RQ2 | [pusht_soca_l2.ipynb](../notebooks/colab/pusht_soca_l2.ipynb) (`CONFIG_NAME="pusht_hjepa_l2_soca96"`, `SEED=42`) |
| **Stage 1** *(Ctrl)* | **7** | Push-T | Colab `L4`, `9 ep` | **`Uniform-64`** *(Coarse Floor)* | `pusht_hjepa_l2_uniform64` | `42` | RQ1 | [pusht_soca_l2.ipynb](../notebooks/colab/pusht_soca_l2.ipynb) (`CONFIG_NAME="pusht_hjepa_l2_uniform64"`, `SEED=42`) |
| **Stage 1** *(Ctrl)* | **8** | Push-T | Colab `L4`, `9 ep` | **`Random-Split-96`** *(Matched Control)* | `pusht_hjepa_l2_rand96` | `42` | RQ2 | [pusht_soca_l2.ipynb](../notebooks/colab/pusht_soca_l2.ipynb) (`CONFIG_NAME="pusht_hjepa_l2_rand96"`, `SEED=42`) |
| **Stage 1** *(Abl)* | **9** | Push-T | Colab `L4`, `9 ep` | **`IDM-Only`** *(No H3 STE)* | `pusht_hjepa_l2_idm_only` | `42` | RQ2 | [pusht_soca_l2.ipynb](../notebooks/colab/pusht_soca_l2.ipynb) (`CONFIG_NAME="pusht_hjepa_l2_idm_only"`, `SEED=42`) |
| **Stage 2** *(Main)* | **10–11** | FourRoom | Kaggle `T4 x2`, `7 ep` | **`socaJEPA-96`** *(Multi-Seed)* | `fourroom_hjepa_l2_soca96` | `43, 44` | RQ1, RQ2, RQ4 | [fourroom_soca_train.ipynb](../notebooks/kaggle/fourroom_soca_train.ipynb) (`CONFIG_NAME="fourroom_hjepa_l2_soca96"`, `SEED=43` then `44`) |
| **Stage 2** *(Main)* | **12–13** | Push-T | Colab `L4`, `9 ep` | **`socaJEPA-96`** *(Multi-Seed)* | `pusht_hjepa_l2_soca96` | `43, 44` | RQ1, RQ2 | [pusht_soca_l2.ipynb](../notebooks/colab/pusht_soca_l2.ipynb) (`CONFIG_NAME="pusht_hjepa_l2_soca96"`, `SEED=43` then `44`) |
| **Stage 2** *(Calib)* | DL 4–6 | Push-T | Colab `L4` *(Download + Eval)* | **`Uniform-256`** *(Official Anchor)* | `pusht_hjepa_l2` | `42, 43, 44` | RQ1 | [pusht_soca_l2.ipynb](../notebooks/colab/pusht_soca_l2.ipynb) (downloads pretrained `H-JEPA 2` & benchmarks) |
| **Stage 2** *(Main)* | **14–16** | OGBench Cube | Colab `L4`, `8 ep` | **`socaJEPA-96`** *(Main 3-Seed)* | `cube_hjepa_l2_soca96` | `42, 43, 44` | RQ1, RQ2 | [cube_soca_l2.ipynb](../notebooks/colab/cube_soca_l2.ipynb) (`CONFIG_NAME="cube_hjepa_l2_soca96"`, `SEED=42, 43, 44`) |
| **Stage 2** *(Calib)* | DL 7–9 | OGBench Cube | Colab `L4` *(Download + Eval)* | **`Uniform-256`** *(Official Anchor)* | `cube_hjepa_l2` | `42, 43, 44` | RQ1 | [cube_soca_l2.ipynb](../notebooks/colab/cube_soca_l2.ipynb) (downloads pretrained `H-JEPA 2` & benchmarks) |
| **Stage 2** *(Main)* | **17–19** | Visual AntMaze | Colab `L4`, `5 ep` (`64×64`, `L1 proprio`) | **`socaJEPA-96`** *(Main 3-Seed)* | `ant_hjepa_l2_soca96` | `42, 43, 44` | RQ1 | [antmaze_soca_l2.ipynb](../notebooks/colab/antmaze_soca_l2.ipynb) (`CONFIG_NAME="ant_hjepa_l2_soca96"`, `SEED=42, 43, 44`) |
| **Stage 2** *(Calib)* | DL 10–12 | Visual AntMaze | Colab `L4` *(Download + Eval)* | **`Uniform-256`** *(Official Anchor)* | `ant_hjepa_l2` | `42, 43, 44` | RQ1 | [antmaze_soca_l2.ipynb](../notebooks/colab/antmaze_soca_l2.ipynb) (downloads pretrained `H-JEPA 2` & benchmarks) |
| **Stage 2** *(OOD)* | **Eval Only** | FourRoom OOD | Kaggle `T4 x2` *(Zero-Shot)* | **`Uniform-256`** (3s), **`socaJEPA-96`** (3s), **`Uniform-64`** (s42), **`Random-Split-96`** (s42), **`STE-Only`** (s42) | `MODEL_NAME` matching each frozen ckpt | `42, 43, 44` / `42` | RQ4 | [fourroom_soca_ood_eval.ipynb](../notebooks/kaggle/fourroom_soca_ood_eval.ipynb) (`OOD_COLOR_MODES=("blue", "multicolor")`, `OOD_DISTRACTOR_COUNTS=(0, 1, 3, 5)`) |

---

## 4. Notebook Directory Guide (8 Total)

| Notebook | Platform | Role | When to Run |
| :--- | :--- | :--- | :--- |
| [fourroom_mini_smoke_test.ipynb](../notebooks/kaggle/test/fourroom_mini_smoke_test.ipynb) | Kaggle `T4 x2` | Fast `100k`/`250k` FourRoom verification | After code changes, before Stage 0 (**Done: passed on `250k × 4 ep`**) |
| [pusht_10k_smoke_test.ipynb](../notebooks/kaggle/test/pusht_10k_smoke_test.ipynb) | Kaggle `T4 x2` | Fast `10k` Push-T pipeline pilot | Optional sanity check before Push-T on Colab L4 |
| [fourroom_stage0_gate.ipynb](../notebooks/kaggle/fourroom_stage0_gate.ipynb) | Kaggle `T4 x2` | T4 profiling + `Uniform-256` baseline calibration + full FourRoom training (`RESUME_MIRROR_DIR` + `RESUME_FROM_DIR`) | **Start here next** for Stage 0 (`socaJEPA-96` seed `42`) |
| [fourroom_soca_train.ipynb](../notebooks/kaggle/fourroom_soca_train.ipynb) | Kaggle `T4 x2` | Clean parameterized FourRoom trainer with `RESUME_MIRROR_DIR` + `RESUME_FROM_DIR` multi-session resume | Stage 0 controls (`Uniform-64`, `Random-Split-96`), Stage 1 ablations (`QuadTree-A 88`, `STE-Only`), Stage 2 seeds (`43, 44`) |
| [fourroom_soca_ood_eval.ipynb](../notebooks/kaggle/fourroom_soca_ood_eval.ipynb) | Kaggle `T4 x2` | Frozen-checkpoint zero-shot OOD distractor eval + OOD `.pt` X-ray (`blue` & `multicolor`, skipping `d<=1` multicolor duplicate) | Stage 2 after FourRoom checkpoints are trained |
| [pusht_soca_l2.ipynb](../notebooks/colab/pusht_soca_l2.ipynb) | Colab `L4` | Local SSD (`/content/hjepa_data`, `ckpts` symlinked to Drive) Push-T profiling, `Uniform-256` calibration, training, eval | Stage 1 (seed `42` × 4 arms) & Stage 2 (seeds `43, 44`) |
| [cube_soca_l2.ipynb](../notebooks/colab/cube_soca_l2.ipynb) | Colab `L4` | Local SSD OGBench Cube profiling, `Uniform-256` calibration, training (`socaJEPA-96` × 3 seeds), eval | Stage 2 after Stage 0 & Push-T |
| [antmaze_soca_l2.ipynb](../notebooks/colab/antmaze_soca_l2.ipynb) | Colab `L4` | Local SSD Visual AntMaze (`64×64`, `P=4`, L1 `proprio`) profiling, `Uniform-256` calibration, training, eval | Stage 2 after Stage 0 & Push-T |

---

## 5. Current Status & Immediate Next Action

- **Completed:** Second deep repository audit & fixes (`GradScaler` double-unscale prevention, `Uniform-256` Gate #3 calibration & `mask_token` freeze, H2 Boltzmann confidence weighting, Kaggle resume mirroring, `.pt` OOD X-ray + 3-panel RQ4 plot, Colab local-SSD data + Drive `ckpts` symlink & Baseline Calibration cells, scoped `download_datasets.sh` SHA256 verification), unit tests, and FourRoom mini smoke test (`20261213_100813`, `250k × 4 ep`: `99.96%` live / `100%` goal agent recall, `xy R² = 0.90/0.92`, `20.0%` 5-task smoke SR).
- **Next:** Open [fourroom_stage0_gate.ipynb](../notebooks/kaggle/fourroom_stage0_gate.ipynb) on Kaggle `T4 x2` to run Gate 1 T4 profiling + `Uniform-256` calibration + full 7-epoch `fourroom_hjepa_l2_soca96` (seed `42`). *(Tip: run once with `SKIP_TRAINING=True` in ~15 min to get Gate 1 & `Uniform-256` baseline cleanly, then run full 7-epoch training with `RUN_BASELINE_XRAY=False`, `RUN_BASELINE_PLANNING_EVAL=False` so the ~10.6h train + ~1.1h 50-task eval comfortably clears Kaggle's 12h timeout.)*
