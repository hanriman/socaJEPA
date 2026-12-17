# socaJEPA Empirical Results & Benchmark Tables

Compiled empirical results across all Research Questions (**RQ1–RQ4**) and Stage-0 Go/No-Go gates. All main benchmark runs use **2-level H-JEPA (`H-JEPA L2`)** with `BatchNorm1d(2048)` heads, `SIGReg` objective, `bf16-mixed` on single-GPU **Colab `L4`** (`batch_size = 128`), and the official **50 fixed MPC planning tasks** (`planner seed = model seed`).

- Technical spec: [spec.md](spec.md)
- Experiment roadmap & status: [experiment_design.md](experiment_design.md)
- Chronological engineering & run log: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)

*Cells marked `—` are pending execution.*

---

## 1. Stage-0 Go/No-Go Gate Scorecard (`FourRoom L2`, Seed `42`)

| Gate | Criterion | `Uniform-256` *(Official `s42`)* | `socaJEPA-96` *(Colab `L4 s42`)* | Status |
| :---: | --- | :---: | :---: | :---: |
| **1. Efficiency** | Lower peak VRAM & faster step/epoch than `Uniform-256` (`L4` & `T4`) | `18.96 GB` · `866.7 ms/step` · `3.40 GFLOPs` | **`9.08 GB` (`-52.1%`) · `613.1 ms` (`1.41×`) · `1.23 GFLOPs` (`2.76×` fewer)** | **PASS** |
| **2. Dual Gradients** | Both H1/H2 (`IDM → KL`) and H3 (`STE`) deliver finite non-zero grads | — | Live `gaze`, `scout`, `cidm` grad norms $> 0$ across `50,050` steps; final H3 STE grad norm `= 1.088e-5` | **PASS** |
| **3. Latent Health** | `status not in {"D", "C"}`, `cos_Z < 0.05`, calibrated vs. `Uniform-256` | `status = "O"` · `erank(H)=42.7` · `erank(Z)=83.7` · `f_H=0.154` | **`status = "N"` · `erank(H)=60.5` · `erank(Z)=91.2` · `f_H=0.750`** (`cos_Z = 0.0045`) | **PASS** |
| **4. Emergent Lock-On** | Agent cell recall $> 62.5\%$ on live $o_t$ and goal $o_{\text{goal}}$ | — | **`100.0%` live exact / `100.0%` goal exact** (`top8_mass = 94.5% / 93.7%`) | **PASS** |
| **5. Planning Integrity** | Competitive with/beats `Uniform-256` (`81.3 ± 6.7%` paper ref); beats controls | `86.0%` (`43/50`) | **`90.0%` (`45/50`)** *(vs. `Random-Split-96`: `0.0%`; `Uniform-64`: `94.0%`)* | **PASS** |

---

## 2. Main Benchmark Table — 50-Task Planning SR% (`RQ1`, Seeds `42, 43, 44`)

| Benchmark *(Epochs, Res)* | Model Arm | Tokens $N$ | Seed `42` | Seed `43` | Seed `44` | Mean ± SE | Official `H-JEPA 2` Ref |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FourRoomDistractors** *(`7 ep`, `224×224`)* | `Uniform-256` *(Official HF)* | `256` | `86.0%` (`43/50`) | — | — | — | `81.3 ± 6.7%` |
| | **`socaJEPA-96`** *(Proposed)* | `96` | **`90.0%`** (`45/50`) | — | — | — | — |
| | `Uniform-64` *(Coarse Floor)* | `64` | `94.0%` (`47/50`) | *n/a* | *n/a* | — | — |
| | `Random-Split-96` *(Control)* | `96` | `0.0%` (`0/50`) | *n/a* | *n/a* | — | — |
| **Push-T** *(`9 ep`, `224×224`)* | `Uniform-256` *(Official HF)* | `256` | **`48.0%`** (`24/50`, `pymunk 7.3.0`; `34.0%` pre-pin) | — | — | — | `45.3 ± 1.3%` |
| | **`socaJEPA-96`** *(Proposed)* | `96` | **`34.0%`** (`17/50`, `pymunk 7.3.0`; `28.0%`‡ pre-pin) | — | — | — | — |
| | `Uniform-64` *(Coarse Floor)* | `64` | **`32.0%`** (`16/50`, `pymunk 7.3.0`; `24.0%`‡ pre-pin) | *n/a* | *n/a* | — | — |
| | `Random-Split-96` *(Control)* | `96` | — | *n/a* | *n/a* | — | — |
| **OGBench Cube** *(`8 ep`, `224×224`)* | `Uniform-256` *(Official HF)* | `256` | — | — | — | — | `47.3 ± 2.7%` |
| | **`socaJEPA-96`** *(Proposed)* | `96` | — | — | — | — | — |
| **Visual AntMaze** *(`5 ep`, `64×64`)* | `Uniform-256` *(Official HF)* | `256` | — | — | — | — | `39.3 ± 3.7%` |
| | **`socaJEPA-96`** *(Proposed)* | `96` | — | — | — | — | — |

---

## 3. Matched-Batch Hardware Efficiency & Planning Compute (`RQ1`)

### 3.1 FourRoom Matched-Batch Encoder & Step Profile (`L4 bf16 bs=128` & `T4 fp16 bs=64`)

| Config | Tokens | Params (M) | L1 GFLOPs | `L4` Peak Alloc / Res (GB) | `L4` Step (ms) | `T4` Peak Alloc / Res (GB) | `T4` Step (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fourroom_hjepa_l2` (`Uniform-256`) | `256` | `16.48` | `3.395` | `18.96` / `19.33` | `866.7` | `9.59` / `9.80` | `610.7` |
| **`fourroom_hjepa_l2_soca96`** | `96` | `16.83` | **`1.231`** | **`9.08` / `9.54`** (`-52.1%`) | **`613.1`** (`1.41×`) | **`4.67` / `4.91`** (`-51.3%`) | **`403.0`** (`1.52×`) |
| `fourroom_hjepa_l2_qta88` | `88` | `16.83` | `1.132` | `8.60` / `9.04` | `566.7` | `4.54` / `4.79` | `380.8` |
| `fourroom_hjepa_l2_uniform64` | `64` | `16.44` | `0.745` | `6.04` / `6.42` | `366.7` | `3.28` / `3.53` | `266.7` |

### 3.2 Full-Run Training Telemetry & 50-Task Planner Compute (`Seed 42`, `Colab L4`)

| Benchmark & Arm | Epochs × Steps | Epoch Time (s) | Train Median Step (ms) | Max Peak Alloc / Res (GB) | Eval Total Time (s) | Solver Compute (s) | Mean Steps-to-Success *(Success Only)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FourRoom `Uniform-256`** *(Official)* | — *(HF download)* | — | — | — | `4,389.3` (`73.2m`) | `4,269.3` *(`2,050` calls; L1: `1,084.3`, L2: `3,185.0`)* | `164.95` (`43/50`) |
| **FourRoom `socaJEPA-96`** | `7 × 7,150` (`50,050`) | `5,061–5,082` | `662.7–664.1` | `9.158` / `9.629` | **`4,031.7` (`67.2m`)** | **`3,901.9`** *(`2,050` calls; L1: `1,042.7`, L2: `2,859.2`)* | `171.64` (`45/50`) |
| **FourRoom `Uniform-64`** | `7 × 7,150` (`50,050`) | `3,243–3,315` | `409.5–413.8` | `6.065` / `6.504` | `4,021.7` (`67.0m`) | `3,896.3` *(`2,050` calls; L1: `1,044.7`, L2: `2,851.6`)* | `164.32` (`47/50`) |
| **FourRoom `Random-Split-96`** | `7 × 7,150` (`50,050`) | `4,842–4,873` | `630.3–631.5` | `8.519` / `9.002` | `3,654.3` (`60.9m`) | `3,527.3` *(`2,050` calls; L1: `1,002.5`, L2: `2,524.8`)* | `—` (`0/50`) |
| **Push-T `Uniform-256`** *(Official)* | — *(HF download)* | — | — | — | `2,236.8` (`37.3m`, `pymunk 7.3.0`) / `2,109.0` *(pre)* | `2,062.4` *(pre)* | `73.00` (`24/50`, `pymunk 7.3.0`) |
| **Push-T `socaJEPA-96`** | `9 × 13,292` (`119,628`) | `14,052–17,693` † | `676.0` | `9.144` / `9.602` | `2,173.5` (`36.2m`, `pymunk 7.3.0`) / `2,138.6` *(pre)* | `2,086.9` *(pre)* | `70.41` (`17/50`, `pymunk 7.3.0`) |
| **Push-T `Uniform-64`** | `9 × 13,292` (`119,628`) | `13,037–16,690` † | `419.4` | `6.129` / `6.578` | `2,206.6` (`36.8m`, `pymunk 7.3.0`) / `2,298.1` *(pre)* | `2,244.3` *(pre)* | `75.63` (`16/50`, `pymunk 7.3.0`) |

*† Push-T epoch-time ranges are stitched from notebook outputs and resumed telemetry: `train_efficiency.json` was overwritten when each run auto-resumed mid-epoch (it retains only epochs 5–8, with epoch 5 `epoch_sec = 0`; pre-resume epochs 0–3 for `socaJEPA-96` and 0–4 for `Uniform-64` are in notebook output; epochs 4–5 were split across resumes). Both arms reached the full nominal `119,628` steps and emitted the standard “dataloader is not resumable” warning on resume. Push-T matched-batch profile (`profile_pusht_l4.json`, `L4 bf16 bs=128`): `Uniform-256` `19.037` GB alloc / `19.416` GB res / `881.1` ms; `socaJEPA-96` `9.232` GB / `9.695` GB / `625.6` ms (`1.2311` GFLOPs); `Uniform-64` `6.381` GB / `6.814` GB / `377.1` ms (`0.7451` GFLOPs). Planner solver wall-clock is not a clean model-speed measure because total optimizer iterations differ (`31,741` / `31,326` / `32,448`).*

*‡ Push-T seed-42 paired comparisons on the same 50 tasks: all pairwise differences are statistically indistinguishable (exact McNemar: `Uniform-256` vs `socaJEPA-96` `p = 0.607`; `Uniform-256` vs `Uniform-64` `p = 0.267`; `socaJEPA-96` vs `Uniform-64` `p = 0.754`).*

---

## 4. Representation Health, Probing & Gaze Emergence (`RQ2`)

*Note on FourRoom data provenance: official `val` / `probing` / `probing_val` are prefixes of collection seed `3072` ([spec.md §4.2](spec.md#42-benchmarks-uniform-h-jepa-l2-anchors-seeds--platform-allocation)); interpret Ridge $R^2$ as decodability diagnostics on identical official files.*

### 4.1 Read-Only SADL Representation Health & Ridge Probing ($R^2$)

| Run | Val Frames | SADL Status | `erank(H)` / `erank(Z)` | $f_H$ | `cos_H` / `cos_Z` | `xy` $R^2$ (`pre` / `post`) | `distractor0_xy` $R^2$ (`pre` / `post`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FourRoom `Uniform-256` (`s42`, L4)** | `3,240` | `"O"` | `42.70` / `83.68` | `0.1538` | `0.8461` / `0.0058` | `0.9954` / `0.9887` | `0.7264` / `0.1276` |
| **FourRoom `socaJEPA-96` (`s42`, L4, 7 ep)** | `3,240` | **`"N"`** | **`60.51` / `91.17`** | **`0.7501`** | `0.2452` / `0.0045` | `0.9938` / `0.9880` | **`-0.3543` / `-0.6724`** |
| **FourRoom `Uniform-64` (`s42`, L4, 7 ep)** | `3,240` | `"O"` | `57.33` / `94.09` | `0.4870` | `0.5127` / `0.0048` | `0.9972` / `0.9862` | `-0.2294` / `-0.5760` |
| **FourRoom `Random-Split-96` (`s42`, L4, 7 ep)** | `3,240` | `"N"` | `85.67` / `122.53` | `0.9288` | `0.0719` / `0.0145` | `-0.1492` / `-0.1455` | `-0.1321` / `-0.1323` |
| *FourRoom Mini Smoke (`s42`, T4 x2, 250k, 3 ep)* | `2,430` | `"O"` | `30.87` / `47.56` | `0.0256` | `0.9746` / `0.0172` | `0.9711` / `0.9843` | `-0.9239` / `-0.9063` |
| **Push-T `Uniform-256` (`s42`, L4)** | `512` | `"N"` | `81.27` / `88.29` | `0.7305` | `0.2661` / `0.0124` | `agent_xy: 0.875 / 0.719` | `block_xy: 0.835 / 0.580` · `ori: 0.860 / 0.353` |
| **Push-T `socaJEPA-96` (`s42`, L4, 9 ep)** | `512` | `"N"` | `88.96` / `92.79` | `0.7647` | `0.2320` / `0.0095` | `agent_xy: 0.907 / 0.747` | `block_xy: 0.729 / 0.141` · `ori: 0.071 / -1.275` |
| **Push-T `Uniform-64` (`s42`, L4, 9 ep)** | `512` | `"N"` | `88.54` / `91.04` | `0.7585` | `0.2381` / `0.0094` | `agent_xy: 0.920 / 0.837` | `block_xy: 0.764 / 0.463` · `ori: 0.295 / -0.449` |

### 4.2 Gaze Emergence & Distractor Suppression

| Run | Agent Recall (`live` / `goal`) | Top-8 Mass (`live` / `goal`) | Gaze Entropy (`live` / `goal`) | Distractor Split Rate *(Chance `1.56%`)* | Distractor Recall Any | H3 STE Grad Norm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FourRoom `Uniform-256` (`s42`, L4)** | — | — | — | — | — | — |
| **FourRoom `socaJEPA-96` (`s42`, L4, 7 ep)** | **`100.0%` / `100.0%`** | `94.5%` / `93.7%` | `0.68` / `0.74` | `1.54%` | `12.3%` | `1.088e-5` |
| **FourRoom `Random-Split-96` (`s42`, L4, 7 ep)** | `12.9%` / `15.0%` *(r1: `68.2%` / `75.0%`)* | — | — | `1.63%` | `13.0%` | — |
| *FourRoom Mini Smoke (`s42`, T4 x2, 250k, 3 ep)* | `100.0%` / `100.0%` | `93.5%` / `94.9%` | `0.71` / `0.61` | `0.67%` | `5.4%` | `4.212e-5` |
| **Push-T `socaJEPA-96` (`s42`, L4, 9 ep)** | **`100.0%` / `100.0%`** | `97.9%` / `95.7%` | `1.30` / `1.39` | *n/a* | *n/a* | `5.343e-4` |

*Push-T `socaJEPA-96` block recall: live exact `70.7%` / r1 `95.9%`; goal exact `100.0%` / r1 `100.0%`. Push-T `Uniform-64` has no gaze head (gaze and H3 STE diagnostics are `n/a`); Push-T `Uniform-256` is the downloaded official checkpoint with no gaze head.*

### 4.3 Push-T Seed-42 Diagnostic Flag (Block-Pose Probing & Baseline Gap)

- **Probe pattern:** `block_xy` / `block_ori` decodability collapses after the projector on both scratch-trained SocaViT arms, worst on `socaJEPA-96` (`block_ori` pre `0.071` → post `-1.275`; `block_xy` `0.729` → `0.141`). `Uniform-64` shows `block_ori` `0.295` → `-0.449`, `block_xy` `0.764` → `0.463`; official `Uniform-256` shows `block_ori` `0.860` → `0.353`, `block_xy` `0.835` → `0.580`. Agent pose remains healthy across all arms (`agent_xy` post `0.719–0.837`).
- **What is robust:** Ridge $R^2$ is scale-invariant, so negative values mean out-of-fold prediction on unseen episodes is worse than the global mean; they are not an artifact of small target variance. Pre-projector `block_ori` is already near zero for `socaJEPA-96` and weak for `Uniform-64` versus `Uniform-256`, so the orientation signal is not linearly decodable from CLS `H` even before the projector. The `block_xy` drop to `0.141` in post-projector `Z1`—the embedding used for planning cost—is the more functionally relevant warning.
- **Training is not obviously broken:** losses/health metrics are healthy, `h3_ste_grad_norm = 5.343e-4` is finite and nonzero, and gaze visits the block (`70.7%` exact / `95.9%` r1 live; `100%` goal). The failure is representation/readout of block pose, not optimization instability or missing gaze attention.
- **Working hypothesis:** `socaJEPA-96`'s 8 adaptive fine cells (and `Uniform-64`'s zero fine cells) do not give the encoder enough sustained 14 px detail on the T-block to learn orientation or preserve fine block geometry, whereas official `Uniform-256` sees all 256 fine tokens. The projector additionally compresses pose information in all arms. **Caveat:** the diagnostic probes only linear readout from CLS `H`/`Z1` on `512` frames (`frameskip=5`); pose may live in fine-token features, Level-2 embeddings, or nonlinearly in CLS.
- **Baseline gap audit & `pymunk 7.3.0` re-eval (2026-12-17):** Under pinned `pymunk==7.3.0` + `torch 2.7.1+cu128` (`eval_l2_pymunk730`), official `Uniform-256` seed `42` recovered from `34.0%` → **`48.0%` (`24/50`)** (matching upstream `45.3 ± 1.3%` — confirming the unpinned `pymunk 7.4.0` contact-dynamics shift), `socaJEPA-96` seed `42` improved from `28.0%` → **`34.0%` (`17/50`)**, and `Uniform-64` seed `42` improved from `24.0%` → **`32.0%` (`16/50`)**. *(Note: in the saved `outputs/colab/pusht/` folders, `pusht_hjepa_l2_soca96/seed42/eval_l2_pymunk730` holds the `Uniform-256` `48.0%` run and `pusht_hjepa_l2/seed42/eval_l2_pymunk730` holds the `socaJEPA-96` `34.0%` run per each `eval_config.yaml`'s `policy:` field.)* Thus under `pymunk==7.3.0`, `socaJEPA-96` (`34.0%`) is essentially tied with `Uniform-64` (`32.0%`, `+1` task) and trails `Uniform-256` (`48.0%`) by `14.0%`.
- **Deep diagnostics (`pusht_diagnostics.ipynb`, 2026-12-17, `2,514` val frames at `frameskip=1` + 50-task failure analysis):**
  - **Root cause pinpointed — `[CLS]` pooling & projector bottleneck, NOT missing spatial features:** In `socaJEPA-96`, `block_ori` is **strongly encoded in the spatial tokens** (`block_coarse_mean` Ridge $R^2 = \mathbf{0.837}$, MLP $= \mathbf{0.866}$, kNN $= 0.776$ — matching `Uniform-256`'s `0.874`), **yet `[CLS]` drops it** (`cls_pre = 0.328` → `cls_post = 0.077` → `l2_embed = -0.299`, vs. `Uniform-256`'s `cls_pre = 0.874` / `cls_post = 0.602` / `l2_embed = 0.404`). Meanwhile `agent_xy` is over-represented in `[CLS]` (`cls_pre = 0.929`, `token_mean_coarse = 0.981`).
  - **Epoch sweep (`1, 3, 5, 7, 9` at `frameskip=5`):** `block_ori` in `block_fine_mean` climbs steadily (`0.234 → 0.481 → 0.470`), while `cls_post` (`-1.05 → -1.27`) and `l2_embed` (`-0.223 → -0.103`) never pick it up.
  - **Causal failure signature (`failures_s42.json`, pre-pin `eval_l2`):** `socaJEPA-96` success rate collapses monotonically with required T-block rotation (**`75.0%`** at `0–10°` → **`60.0%`** at `10–30°` → **`37.5%`** at `30–60°` → **`15.15%`** at `60–180°`; Pearson `r = -0.479, p = 0.0004`, Spearman `rho = -0.485`), whereas `Uniform-256` shows no significant rotation drop (`r = -0.182, p = 0.205`).
- **Next before committing to Push-T seeds `43/44`:** Do **not** spend `~75+` L4 hours on `pusht_hjepa_l2_soca96` seeds `43/44` yet — the bottleneck is `[CLS]` failing to aggregate `block_ori` from the spatial tokens into `Z1` / `L2` (so more seeds would reproduce the same `~34%` ceiling). Either investigate fixing spatial-to-`[CLS]` pooling (e.g., mean/attention pooling or `[CLS]` readout) on Push-T, or proceed to **FourRoom (`s43, s44`, ablations, OOD)** and **Cube / AntMaze** first depending on paper scope.

---

## 5. Surgical Single-Seed Ablations (`RQ2` / `RQ3`, Seed `42`)

| Ablation | Environment | Tokens $N$ | Planning SR% | `xy` $R^2$ (`pre` / `post`) | Entity Recall (`live` / `goal`) | Key Takeaway |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`QuadTree-A (88)`** *(Replace vs. Append)* | FourRoom `L2` | `88` | — | — | — | — |
| **`STE-Only`** *(No H1/H2 IDM)* | FourRoom `L2` | `96` | — | — | — | — |
| **`IDM-Only`** *(No H3 STE)* | Push-T `L2` | `96` | — | — | — | — |

---

## 6. Zero-Shot OOD Distractor Stress Test (`RQ4`, FourRoom `d = 0..5`)

| Color Mode | Model Arm | `d = 0` SR% | `d = 1` SR% | `d = 2` SR% | `d = 3` SR% | `d = 4` SR% | `d = 5` SR% |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`blue`** *(In-dist color)* | `Uniform-256` *(3 seeds)* | — | — | — | — | — | — |
| | `socaJEPA-96` *(3 seeds)* | — | — | — | — | — | — |
| | `Uniform-64` *(s42)* | — | — | — | — | — | — |
| | `Random-Split-96` *(s42)* | — | — | — | — | — | — |
| | `STE-Only` *(s42)* | — | — | — | — | — | — |
| **`multicolor`** *(Unseen colors, `d >= 2`)* | `Uniform-256` *(3 seeds)* | *n/a* | *n/a* | — | — | — | — |
| | `socaJEPA-96` *(3 seeds)* | *n/a* | *n/a* | — | — | — | — |
| | `Uniform-64` *(s42)* | *n/a* | *n/a* | — | — | — | — |
| | `Random-Split-96` *(s42)* | *n/a* | *n/a* | — | — | — | — |
| | `STE-Only` *(s42)* | *n/a* | *n/a* | — | — | — | — |
