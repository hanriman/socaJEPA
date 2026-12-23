# socaJEPA Empirical Results & Benchmark Tables

Compiled empirical results across all Research Questions (**RQ1–RQ4**) and Stage-0 Go/No-Go gates. All main benchmark runs use **2-level H-JEPA (`H-JEPA L2`)** with `BatchNorm1d(2048)` heads, `SIGReg` objective, `bf16-mixed` on single-GPU **Colab `L4`** (`batch_size = 128`), and the official **50 fixed MPC planning tasks** (`planner seed = model seed`).

- Technical spec: [spec.md](spec.md)
- Experiment roadmap & status: [experiment_design.md](experiment_design.md)
- Chronological engineering & run log: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)
- Public checkpoints (no token required): [`Hanifanrn/socaJEPA`](https://huggingface.co/Hanifanrn/socaJEPA) *(official `Uniform-256` baselines at [`jepa-world-models/h-jepa`](https://huggingface.co/jepa-world-models/h-jepa))*

*Cells marked `—` are pending execution.*

---

## 1. Stage-0 Go/No-Go Gate Scorecard (`FourRoom L2`, Seed `42`)

| Gate | Criterion | `Uniform-256` *(Official `s42`)* | `socaJEPA-96` *(Colab `L4 s42`)* | Status |
| :---: | --- | :---: | :---: | :---: |
| **1. Efficiency** | Lower peak VRAM & faster step/epoch than `Uniform-256` (`L4` & `T4`) | `18.96 GB` · `866.7 ms/step` · `3.40 GFLOPs` | **`9.08 GB` (`-52.1%`) · `613.1 ms` (`1.41×`) · `1.23 GFLOPs` (`2.76×` fewer)** | **PASS** |
| **2. Dual Gradients** | Both H1/H2 (`IDM → KL`) and H3 (`STE`) deliver finite non-zero grads | — | Live `gaze`, `scout`, `cidm` grad norms $> 0$ across `50,050` steps; final H3 STE grad norm `= 1.088e-5` | **PASS** |
| **3. Latent Health** | `status not in {"D", "C"}`, `cos_Z < 0.05`, calibrated vs. `Uniform-256` | `status = "O"` · `erank(H)=42.7` · `erank(Z)=83.7` · `f_H=0.154` | **`status = "N"` · `erank(H)=60.5` · `erank(Z)=91.2` · `f_H=0.750`** (`cos_Z = 0.0045`) | **PASS** |
| **4. Emergent Lock-On** | Agent cell recall $> 62.5\%$ on live $o_t$ and goal $o_{\text{goal}}$ | — | **`100.0%` live exact / `100.0%` goal exact** (`top8_mass = 94.5% / 93.7%`) | **PASS** |
| **5. Planning Integrity** | Competitive with/beats `Uniform-256` (`81.3 ± 6.7%` paper ref); beats controls | `86.0%` (`43/50`) | **`90.0%` (`45/50`)** *(vs. legacy per-frame `Random-Split-96`: `0.0%` ††; `Uniform-64`: `94.0%`)* | **PASS** |

---

## 2. Main Benchmark Table — 50-Task Planning SR% (`RQ1`, Seeds `42, 43, 44`)

| Benchmark *(Epochs, Res)* | Model Arm | Tokens $N$ | Seed `42` | Seed `43` | Seed `44` | Mean ± SE | Official `H-JEPA 2` Ref |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FourRoomDistractors** *(`7 ep`, `224×224`)* | `Uniform-256` *(Official HF)* | `256` | `86.0%` (`43/50`) | — | — | — | `81.3 ± 6.7%` |
| | **`socaJEPA-96`** *(Proposed)* | `96` | **`90.0%`** (`45/50`) | — | — | — | — |
| | `Uniform-64` *(Coarse Floor)* | `64` | `94.0%` (`47/50`) | *n/a* | *n/a* | — | — |
| | `Random-Split-96` *(Control)* | `96` | `0.0%` (`0/50`) *††* | *n/a* | *n/a* | — | — |
| **Push-T** *(`9 ep`, `224×224`)* | `Uniform-256` *(Official HF)* | `256` | **`48.0%`** (`24/50`, `pymunk 7.3.0`; `34.0%` pre-pin) | — | — | — | `45.3 ± 1.3%` |
| | **`socaJEPA-96` (`learned_quadtree`)** *(Default)* | `96` | **`36.0%`** (`18/50`, `pymunk 7.3.0`, `cu128`) | — | — | — | — |
| | `socaJEPA-96` (`sr_rope`) *(Legacy)* | `96` | `34.0%` (`17/50`, `pymunk 7.3.0`; `28.0%`‡ pre-pin) | *n/a* | *n/a* | — | — |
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
| **Push-T `Uniform-256`** *(Official)* | — *(HF download)* | — | — | — | `2,236.8` (`37.3m`, `pymunk 7.3.0`) / `2,109.0` *(pre)* | `2,187.2` *(`850` calls; L1: `662.8`, L2: `1,524.4`)* | `73.00` (`24/50`, `pymunk 7.3.0`) |
| **Push-T `socaJEPA-96` (`learned_quadtree`)** | `9 × 13,292` (`119,628`) | **`12,197–12,819`** † | **`439.7–441.4`** | **`8.449` / `8.977`** | `2,330.1` (`38.8m`, `pymunk 7.3.0`) | `2,282.2` *(`850` calls; L1: `606.9`, L2: `1,675.3`)* | `78.06` (`18/50`, `pymunk 7.3.0`) |
| **Push-T `socaJEPA-96` (`sr_rope`)** | `9 × 13,292` (`119,628`) | `14,052–17,693` † | `676.0` | `9.144` / `9.602` | `2,173.5` (`36.2m`, `pymunk 7.3.0`) / `2,138.6` *(pre)* | `2,120.7` *(`850` calls; L1: `585.2`, L2: `1,535.5`)* | `70.41` (`17/50`, `pymunk 7.3.0`) |
| **Push-T `Uniform-64`** | `9 × 13,292` (`119,628`) | `13,037–16,690` † | `419.4` | `6.129` / `6.578` | `2,206.6` (`36.8m`, `pymunk 7.3.0`) / `2,298.1` *(pre)* | `2,156.3` *(`850` calls; L1: `607.0`, L2: `1,549.3`)* | `75.63` (`16/50`, `pymunk 7.3.0`) |

*† Push-T `learned_quadtree` telemetry retains all 9 epochs `0..8` cleanly (resumed mid-epoch 6: `3,044` steps, `2,397.85 s`); range above covers the 8 full epochs (`13,292` steps each). Earlier `sr_rope`/`Uniform-64` epoch-time ranges were stitched from notebook outputs and resumed telemetry before the `2026-12-21` callback fix. Push-T matched-batch profile (`profile_pusht_l4.json`, `L4 bf16 bs=128`, `sr_rope` base): `Uniform-256` `19.037` GB alloc / `19.416` GB res / `881.1` ms; `socaJEPA-96` `9.232` GB / `9.695` GB / `625.6` ms (`1.2311` GFLOPs); `Uniform-64` `6.381` GB / `6.814` GB / `377.1` ms (`0.7451` GFLOPs). Planner solver wall-clock varies with total optimizer iterations (`32,018` / `32,903` / `31,095` / `32,171`).*

*‡ Push-T seed-42 paired comparisons on the same 50 tasks (`pymunk==7.3.0`): all pairwise differences are statistically indistinguishable (exact McNemar: `Uniform-256` vs `soca96_lq` **`p = 0.2379`**; `Uniform-256` vs `soca96_sr_rope` `p = 0.1185`; `Uniform-256` vs `Uniform-64` `p = 0.1153`; `soca96_lq` vs `soca96_sr_rope` `p = 1.0000`; `soca96_lq` vs `Uniform-64` `p = 0.8036`; `soca96_sr_rope` vs `Uniform-64` `p = 1.0000`).*

*†† Legacy control note (`2026-12-21` audit): The logged FourRoom `Random-Split-96` (`0.0%`, `xy R² = -0.149`) run used the old per-frame stochastic split, which collapsed under a `SIGReg` mask-jitter shortcut (`fit/pred_loss_level1` rose `0.358 → 0.594` while `erank(Z) = 122.5`). It has been replaced by a single clean seed-deterministic fixed 8-cell `random_split` (persisted inside the checkpoint buffer `fixed_rand_splits`) and will be re-run under `pos_mode = "learned_quadtree"`.*

### 3.3 Kaggle `T4 x2` Pilot Runs (`Seed 42`, `16-mixed`, `bs=64/GPU`) — *Preliminary, Not in Main 19-Run Table*

All rows use `Kaggle T4 x2 DDP` (`seed=42`, `16-mixed`, `bs=64×2=128`, `sync_batchnorm=true`) and evaluate with `pymunk==7.3.0`. Push-T 10k pilots train on `Hanifanrn/pusht-10k` (`7,125` steps/ep); the FourRoom mini uses `1M` transitions and `5` epochs. None of these rows belong to the main 50-task benchmark table (§2).

| Run | Pos / Readout | Epochs × Steps | Epoch Time (s) | Train Median Step (ms) | Max Peak Alloc / Res (GB) | Eval Tasks | Planning SR | Eval Time (s) | Solver Compute (s) | Mean Steps-to-Success *(Success Only)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FourRoom Mini `socaJEPA-96`** | `learned_quadtree` / `cls` | `5 × 7,150` (`35,750`) | `5,062.6–5,135.7` | `598.6–605.3` | `4.666 / 5.002` | `50` | **`80.0%` (`40/50`)** | `4,760.4` (`79.3m`) | `4,629.1` *(`2,050` calls; L1: `1,027.1`, L2: `3,602.0`)* | `168.93` |
| **FourRoom Mini `socaJEPA-96`** | `sr_rope` / `attn_pool` | `5 × 7,150` (`35,750`) | `5,361.8–5,467.8` | `713.4–724.5` | `5.032 / 5.318` | `50` | **`92.0%` (`46/50`)** | `4,161.8` (`69.4m`) | `4,033.1` *(`2,050` calls; L1: `947.0`, L2: `3,086.1`)* | `168.30` |
| **Push-T 10k `socaJEPA-96`** *(RoPE control)* | `sr_rope` / `cls` | `3 × 7,125` (`21,375`) | `10,062.0–10,229.1` | `1,060.9–1,270.0` | `4.981 / 5.344` | `50` | **`8.0%` (`4/50`)** | `3,185.9` (`53.10m`) | `3,133.6` *(`850` calls; L1: `544.0`, L2: `2,589.6`)* | `76.00` |
| **Push-T 10k `socaJEPA-96`** | `learned_quadtree` / `cls` | `3 × 7,125` (`21,375`) | `10,035.3–10,249.9` | `645.4–1,239.4` | `4.626 / 5.014` | `50` | **`16.0%` (`8/50`)** | `3,512.6` (`59.45m`) | `3,460.1` *(`850` calls; L1: `624.5`, L2: `2,835.6`)* | `76.75` |
| **Push-T 10k `socaJEPA-96`** | `sr_rope` / `attn_pool` | `3 × 7,125` (`21,375`) | `10,288.7–10,376.2` | `744.4–755.6` | `4.992 / 5.346` | `50` | `8.0%` (`4/50`) | `3,417.1` (`56.95m`) | `3,357.9` *(`850` calls; L1: `660.0`, L2: `2,697.8`)* | `75.75` |
| **Push-T 10k `Uniform-64`** | `learned_quadtree` / `cls` | `3 × 7,125` (`21,375`) | `9,658.6–9,909.3` | `1,193.0–1,249.1` | `3.434 / 3.658` | `5`† | `0.0%` (`0/5`)† | `352.2` | `346.7` *(`85` calls; L1: `69.5`, L2: `277.2`)* | `—` |

*† 5-task smoke evals cover only tasks `0–4` and are not meaningful planning-SR measurements. The `socaJEPA-96` (`sr_rope`, `/cls`) row is the 3-epoch RoPE control (verified from its `config.yaml` / hydra overrides), not `learned_quadtree`; its original 5-task smoke (`1/5`, `311.9 s`) was replaced by the full 50-task `pymunk==7.3.0` eval (`8.0%`, `4/50`, `2026-12-20`). The FourRoom mini `80.0%` (`learned_quadtree + cls`) is not comparable to Stage-0 `socaJEPA-96` (`90.0%`, L4, `bf16-mixed`, `7 ep`, `sr_rope + cls`); budget, precision, and pos-mode all differ. The FourRoom mini `92.0%` (`sr_rope + attn_pool`) shares the earlier mini's `T4 x2` hardware/precision/budget/data but differs in **both** `pos_mode` and readout (`40/50` vs `46/50`: exact McNemar `p = 0.146`, `b=3, c=9`), and remains non-comparable to Stage-0 L4 `90.0%` (platform/precision/epoch and readout differ). Push-T 10k exact paired McNemar (`n = 50`): `sr_rope + cls` (`4/50`) vs. `sr_rope + attn_pool` (`4/50`) **`p = 1.000`** (`both_ok=2, both_fail=44, only_cls=2, only_attn=2`); both `sr_rope` arms vs. `learned_quadtree + cls` (`8/50`) **`p = 0.289`** (`both_ok=2, both_fail=40, only_sr=2, only_lq=6`). Rotation breakdown for `sr_rope + cls`: `0–10°: 50.0% (2/4)`, `10–30°: 20.0% (1/5)`, `30–60°: 12.5% (1/8)`, `60–180°: 0.0% (0/33)` (`r = -0.3943, p = 0.0046`; `rho = -0.4010, p = 0.0039`; MW `p = 0.0053`). T4 profile (`fp16 bs=64`): FourRoom mini `socaJEPA-96` `397.46 ms`, `4.666 / 4.936 GB`, `16.831M` params; Push-T `socaJEPA-96` `417.49 ms`, `4.749 / 5.020 GB`, `23.577M` params (both `1.2311` L1 GFLOPs); profile configs are base models and do not include `pos_mode`/`readout_mode` overrides.*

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
| *FourRoom Mini `socaJEPA-96+learned_quadtree` (`s42`, T4 x2, 5 ep, 1M)* | `2,430` | `"O"` | `55.96` / `82.42` | `0.1295` | `0.8707` / `0.0058` | `0.9883` / `0.9842` | `-0.7885` / `-1.0466` |
| *FourRoom Mini `socaJEPA-96` (`sr_rope+attn_pool`, `s42`, T4 x2, 5 ep, 1M)* | `2,430` | `"O"` | `30.27` / `68.13` | `0.1954` | `0.8055` / `0.0083` | `0.9819` / `0.9765` | `-0.4231` / `-1.8911` |
| **Push-T `Uniform-256` (`s42`, L4)** | `512` | `"N"` | `81.27` / `88.29` | `0.7305` | `0.2661` / `0.0124` | `agent_xy: 0.875 / 0.719` | `block_xy: 0.835 / 0.580` · `ori: 0.860 / 0.353` |
| **Push-T `socaJEPA-96` (`learned_quadtree`, `s42`, L4, 9 ep)** | `512` | `"N"` | `87.87` / `91.50` | `0.7697` | `0.2270` / `0.0111` | `agent_xy: 0.900 / 0.836` | **`block_xy: 0.785 / 0.701` · `ori: 0.583 / 0.358`** |
| **Push-T `socaJEPA-96` (`sr_rope`, `s42`, L4, 9 ep)** | `512` | `"N"` | `88.96` / `92.79` | `0.7647` | `0.2320` / `0.0095` | `agent_xy: 0.907 / 0.747` | `block_xy: 0.729 / 0.141` · `ori: 0.071 / -1.275` |
| **Push-T `Uniform-64` (`s42`, L4, 9 ep)** | `512` | `"N"` | `88.54` / `91.04` | `0.7585` | `0.2381` / `0.0094` | `agent_xy: 0.920 / 0.837` | `block_xy: 0.764 / 0.463` · `ori: 0.295 / -0.449` |
| *Push-T 10k `socaJEPA-96+learned_quadtree` (`s42`, T4 x2, 3 ep)* | `512` | `"N"` | `67.52` / `66.50` | `0.6923` | `0.3051` / `0.0101` | `agent_xy: 0.930 / 0.928` | `block_xy: 0.789 / 0.681` · `ori: -0.324 / -0.676` |
| *Push-T 10k `socaJEPA-96` (`sr_rope`, `s42`, T4 x2, 3 ep)* | `512` | `"O"` | `57.14` / `68.17` | `0.2580` | `0.7412` / `0.0096` | `agent_xy: 0.957 / 0.944` | `block_xy: 0.713 / 0.583` · `ori: -0.854 / -0.996` |
| *Push-T 10k `socaJEPA-96` (`sr_rope+attn_pool`, `s42`, T4 x2, 3 ep)* | `512` | `"O"` | `32.98` / `55.33` | `0.1962` | `0.8030` / `0.0089` | `agent_xy: 0.959 / 0.964` | `block_xy: 0.759 / 0.717` · `ori: -0.847 / -1.016` |
| *Push-T 10k `Uniform-64+learned_quadtree` (`s42`, T4 x2, 3 ep)* | `512` | `"O"` | `69.87` / `65.24` | `0.0270` | `0.9728` / `0.0122` | `agent_xy: 0.897 / 0.848` | `block_xy: 0.648 / 0.697` · `ori: -0.858 / -0.943` |

### 4.2 Gaze Emergence & Distractor Suppression

| Run | Agent Recall (`live` / `goal`) | Top-8 Mass (`live` / `goal`) | Gaze Entropy (`live` / `goal`) | Distractor Split Rate *(Chance `1.56%`)* | Distractor Recall Any | H3 STE Grad Norm |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FourRoom `Uniform-256` (`s42`, L4)** | — | — | — | — | — | — |
| **FourRoom `socaJEPA-96` (`s42`, L4, 7 ep)** | **`100.0%` / `100.0%`** | `94.5%` / `93.7%` | `0.68` / `0.74` | `1.54%` | `12.3%` | `1.088e-5` |
| **FourRoom `Random-Split-96` (`s42`, L4, 7 ep)** | `12.9%` / `15.0%` *(r1: `68.2%` / `75.0%`)* | — | — | `1.63%` | `13.0%` | — |
| *FourRoom Mini Smoke (`s42`, T4 x2, 250k, 3 ep)* | `100.0%` / `100.0%` | `93.5%` / `94.9%` | `0.71` / `0.61` | `0.67%` | `5.4%` | `4.212e-5` |
| *FourRoom Mini `socaJEPA-96+learned_quadtree` (`s42`, T4 x2, 5 ep, 1M)* | `100.0%` / `100.0%` | `94.7%` / `96.0%` | `0.63` / `0.57` | `0.50%` | `4.0%` | `3.336e-6` |
| *FourRoom Mini `socaJEPA-96` (`sr_rope+attn_pool`, `s42`, T4 x2, 5 ep, 1M)* | `100.0%` / `100.0%` | `94.7%` / `95.9%` | `0.67` / `0.59` | `3.66%` | `29.3%` | `3.558e-5` |
| **Push-T `socaJEPA-96` (`learned_quadtree`, `s42`, L4, 9 ep)** | **`100.0%` / `100.0%`** | `97.8%` / `97.3%` | `1.21` / `1.07` | *n/a* | *n/a* | `3.474e-4` |
| **Push-T `socaJEPA-96` (`sr_rope`, `s42`, L4, 9 ep)** | **`100.0%` / `100.0%`** | `97.9%` / `95.7%` | `1.30` / `1.39` | *n/a* | *n/a* | `5.343e-4` |
| *Push-T 10k `socaJEPA-96+learned_quadtree` (`s42`, T4 x2, 3 ep)* | `100.0%` / `100.0%` | `94.7%` / `95.5%` | `1.27` / `1.08` | *n/a* | *n/a* | `6.148e-5` |
| *Push-T 10k `socaJEPA-96` (`sr_rope`, `s42`, T4 x2, 3 ep)* | `100.0%` / `100.0%` | `97.0%` / `94.5%` | `1.24` / `1.22` | *n/a* | *n/a* | `8.936e-5` |
| *Push-T 10k `socaJEPA-96` (`sr_rope+attn_pool`, `s42`, T4 x2, 3 ep)* | `100.0%` / `100.0%` | `97.3%` / `94.9%` | `1.27` / `1.47` | *n/a* | *n/a* | `5.828e-4` |
| *Push-T 10k `Uniform-64+learned_quadtree` (`s42`, T4 x2, 3 ep)* | — | — | — | *n/a* | *n/a* | — |

*Push-T `socaJEPA-96` (`learned_quadtree`, L4 9 ep) block recall: live exact `63.7%` / r1 `95.3%`; goal exact `100.0%` / r1 `100.0%` (512-frame X-ray). Push-T `socaJEPA-96` (`sr_rope`, L4 9 ep) block recall: live exact `70.7%` / r1 `95.9%`; goal exact `100.0%` / r1 `100.0%`. Push-T 10k `3 ep` pilots: `socaJEPA-96+learned_quadtree` live exact `49.2%` / r1 `93.2%` (goal `90.5%` / `100.0%`; 512-frame X-ray) and split recall eval `48.4%` / r1 `93.5%` (2,514 frames); `socaJEPA-96` (`sr_rope+cls`) live exact `62.5%` / r1 `95.5%` (goal `81.0%` / `100.0%`) and split recall eval `61.7%` / r1 `95.1%`; `socaJEPA-96` (`sr_rope+attn_pool`) live exact `62.1%` / r1 `94.0%` (goal `100.0%` / `100.0%`; 512-frame X-ray) and split recall eval `62.1%` / r1 `94.4%` (2,514 frames). FourRoom mini `sr_rope+attn_pool` distractor split `3.66%` (chance `1.56%`) and distractor recall any `29.3%` are elevated vs. the `learned_quadtree` mini (`0.50%` / `4.0%`) and Stage-0 `socaJEPA-96` (`1.54%` / `12.3%`) despite `92.0%` planning SR. Push-T `Uniform-64` arms (L4 9 ep and T4 3 ep) have no gaze head (gaze and H3 STE diagnostics are `n/a`); Push-T `Uniform-256` is the downloaded official checkpoint with no gaze head. The Push-T 10k `3 ep` arms are preliminary pilots, not main-table evidence.*

### 4.3 Push-T Seed-42 Diagnostic Flag (Block-Pose Probing, Pooling Bottleneck & Baseline Gap)

All deep-probe numbers below are zero-training read-only probes on the saved seed-42 checkpoints over the full val set (`2,514` frames, `21` episodes, `frameskip=1`; GroupKFold-5 episode-disjoint; Ridge alpha sweep `[0.01 … 1000]` with best-R² reporting). `Uniform-256` is the official HF checkpoint; `socaJEPA-96` (`learned_quadtree` and `sr_rope`) and `Uniform-64` are the scratch-trained L4 runs. Failure analysis uses the pinned `eval_l2_pymunk730` metrics (`pymunk==7.3.0`) with `--eval-subdir eval_l2_pymunk730 --resolve-by-policy`. *(All 7 local `outputs/colab/pusht/` eval directories now match their `eval_config.yaml` `policy:` stems after swapping back the two previously mismatched `eval_l2_pymunk730` folders on `2026-12-23`.)*

#### 4.3.1 Pinned Planning SR & Failure Geometry (`pymunk==7.3.0`, 50 fixed tasks)

| Arm | Planning SR | Policy stem (`policy:` in eval config) | Rotation `0–10°` | `10–30°` | `30–60°` | `60–180°` | Rotation Pearson `r` (`p`) | Rotation Spearman `ρ` (`p`) | Rotation MW `p` | Block-translation `r` (`p`) | Block-translation MW `p` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Uniform-256`** *(official)* | **`48.0%` (`24/50`)** | `pusht_hjepa_l2_object` | `25.0%` (`1/4`) | `60.0%` (`3/5`) | `62.5%` (`5/8`) | `45.45%` (`15/33`) | `-0.0304` (`0.8339`) | `-0.0222` (`0.8784`) | `0.8842` | `-0.2378` (`0.0964`) | `0.1710` |
| **`socaJEPA-96` (`learned_quadtree`)** | **`36.0%` (`18/50`)** | `pusht_hjepa_l2_soca96_learned_quadtree_object` | `75.0%` (`3/4`) | `40.0%` (`2/5`) | `37.5%` (`3/8`) | **`30.30%` (`10/33`)** | `-0.3047` (`0.0314`) | `-0.3046` (`0.0315`) | `0.0338` | `-0.3579` (`0.0107`) | `0.0322` |
| **`socaJEPA-96` (`sr_rope`)** | `34.0%` (`17/50`) | `pusht_hjepa_l2_soca96_object` | `75.0%` (`3/4`) | `80.0%` (`4/5`) | `37.5%` (`3/8`) | `21.21%` (`7/33`) | **`-0.4337` (`0.0017`)** | **`-0.4520` (`0.0010`)** | **`0.0016`** | **`-0.3905` (`0.0051`)** | **`0.0065`** |
| **`Uniform-64`** | `32.0%` (`16/50`) | `pusht_hjepa_l2_uniform64_object` | `50.0%` (`2/4`) | `80.0%` (`4/5`) | `62.5%` (`5/8`) | `15.15%` (`5/33`) | **`-0.4578` (`0.0008`)** | **`-0.4472` (`0.0011`)** | **`0.0018`** | **`-0.3240` (`0.0217`)** | **`0.0234`** |

- **Correlations under pinned eval:** Under `pymunk 7.3.0`, switching `socaJEPA-96` to `learned_quadtree` raises hard-rotation (`60–180°`) success from `21.2%` (`7/33`) → **`30.3%` (`10/33`)** (double `Uniform-64`'s `15.2%`) and weakens the rotation penalty (`r = -0.434, p = 0.0017` → `r = -0.305, p = 0.0314`). All pairwise SR differences remain statistically indistinguishable at `n = 50` (exact McNemar: `U-256` vs `soca96_lq` `p = 0.2379`; `soca96_lq` vs `soca96_sr` `p = 1.0000`; `soca96_lq` vs `U-64` `p = 0.8036`).
- **Discordant-task geometry (`only-A success` vs `only-B success`, mean required rotation° / block translation):**
  - `Uniform-256` vs `soca96_lq`: both success `12`, both fail `20`, only `Uniform-256` `12` (`95.44°` / `82.08`), only `soca96_lq` `6` (`50.36°` / `55.60`).
  - `soca96_sr` vs `soca96_lq`: both success `10`, both fail `25`, only `soca96_sr` `7` (`73.42°` / `55.55`), only `soca96_lq` `8` (`93.61°` / `63.60`).
  - `soca96_lq` vs `Uniform-64`: both success `9`, both fail `25`, only `soca96_lq` `9` (`92.68°` / `71.95`), only `Uniform-64` `7` (`70.48°` / `75.83`).
  - `Uniform-256` vs `soca96_sr`: both success `13`, both fail `22`, only `Uniform-256` `11` (`110.35°` / `88.07`), only `soca96_sr` `4` (`33.93°` / `49.37`).
  - `Uniform-256` vs `Uniform-64`: both success `10`, both fail `20`, only `Uniform-256` `14` (`109.42°` / `90.79`), only `Uniform-64` `6` (`57.99°` / `83.82`).
  - `soca96_sr` vs `Uniform-64`: both success `10`, both fail `27`, only `soca96_sr` `7` (`80.24°` / `72.13`), only `Uniform-64` `6` (`75.98°` / `84.69`).

#### 4.3.2 Ridge Probing $R^2$ — All Pooled / Projector / Aligned / L2 Features

Features: `*_post` are L1 `[CLS]` or pooled spatial tokens after the frozen Level-1 decoder projector (input to `l2_embed`); `*_post_aligned` are the same pooled tokens mean/std-matched per channel across the val set to `cls_pre` before the projector; `l2_from_token_mean_all` / `l2_from_block_coarse_mean` are encoded by Level-2 from those post-projector pooled vectors instead of `[CLS]`.

**`agent_xy` Ridge $R^2$ (best alpha)**

| Feature | Uniform-256 | socaJEPA-96 | Uniform-64 |
| :--- | :---: | :---: | :---: |
| `cls_pre` | 0.894 | 0.929 | 0.924 |
| `cls_post` | 0.711 | 0.765 | 0.876 |
| `token_mean_all` | 0.909 | 0.976 | 0.926 |
| `token_mean_coarse` | — | 0.981 | 0.926 |
| `block_coarse_mean` | — | 0.791 | 0.683 |
| `block_fine_mean` | 0.852 | 0.837 | — |
| `token_mean_all_post` | 0.910 | 0.972 | 0.928 |
| `token_mean_coarse_post` | — | 0.979 | 0.928 |
| `block_coarse_mean_post` | — | 0.660 | 0.641 |
| `block_fine_mean_post` | 0.860 | 0.748 | — |
| `token_mean_all_post_aligned` | 0.851 | 0.940 | 0.813 |
| `token_mean_coarse_post_aligned` | — | 0.945 | 0.813 |
| `block_coarse_mean_post_aligned` | — | 0.608 | 0.615 |
| `block_fine_mean_post_aligned` | 0.848 | 0.676 | — |
| `l2_embed` | 0.812 | 0.760 | 0.818 |
| `l2_from_token_mean_all` | 0.892 | 0.951 | 0.914 |
| `l2_from_block_coarse_mean` | — | 0.637 | 0.590 |

**`block_xy` Ridge $R^2$ (best alpha)**

| Feature | Uniform-256 | socaJEPA-96 | Uniform-64 |
| :--- | :---: | :---: | :---: |
| `cls_pre` | 0.830 | 0.765 | 0.804 |
| `cls_post` | 0.574 | 0.191 | 0.499 |
| `token_mean_all` | 0.933 | 0.792 | 0.738 |
| `token_mean_coarse` | — | 0.797 | 0.738 |
| `block_coarse_mean` | — | 0.507 | 0.286 |
| `block_fine_mean` | 0.833 | 0.604 | — |
| `token_mean_all_post` | 0.910 | 0.792 | 0.741 |
| `token_mean_coarse_post` | — | 0.818 | 0.741 |
| `block_coarse_mean_post` | — | 0.323 | 0.273 |
| `block_fine_mean_post` | 0.653 | 0.549 | — |
| `token_mean_all_post_aligned` | 0.817 | 0.691 | 0.509 |
| `token_mean_coarse_post_aligned` | — | 0.696 | 0.509 |
| `block_coarse_mean_post_aligned` | — | 0.201 | 0.260 |
| `block_fine_mean_post_aligned` | 0.642 | 0.429 | — |
| `l2_embed` | 0.564 | 0.324 | 0.408 |
| `l2_from_token_mean_all` | 0.882 | 0.730 | 0.743 |
| `l2_from_block_coarse_mean` | — | 0.202 | 0.013 |

**`block_ori` Ridge $R^2$ (best alpha)**

| Feature | Uniform-256 | socaJEPA-96 | Uniform-64 |
| :--- | :---: | :---: | :---: |
| `cls_pre` | 0.874 | 0.328 | 0.490 |
| `cls_post` | 0.602 | 0.077 | 0.225 |
| `token_mean_all` | 0.840 | 0.669 | 0.686 |
| `token_mean_coarse` | — | 0.668 | 0.686 |
| `block_coarse_mean` | — | **0.837** | **0.797** |
| `block_fine_mean` | 0.868 | 0.499 | — |
| `token_mean_all_post` | 0.751 | 0.660 | 0.621 |
| `token_mean_coarse_post` | — | 0.632 | 0.621 |
| `block_coarse_mean_post` | — | **0.795** | **0.723** |
| `block_fine_mean_post` | 0.802 | 0.403 | — |
| `token_mean_all_post_aligned` | 0.597 | 0.605 | 0.523 |
| `token_mean_coarse_post_aligned` | — | 0.548 | 0.523 |
| `block_coarse_mean_post_aligned` | — | **0.773** | **0.710** |
| `block_fine_mean_post_aligned` | 0.775 | 0.393 | — |
| `l2_embed` | 0.404 | -0.299 | -0.089 |
| `l2_from_token_mean_all` | 0.596 | 0.598 | 0.608 |
| `l2_from_block_coarse_mean` | — | **0.732** | 0.531 |

**`block_ori` circular MAE (°) at best Ridge alpha**

| Feature | Uniform-256 | socaJEPA-96 | Uniform-64 |
| :--- | :---: | :---: | :---: |
| `cls_pre` | 9.5 | 34.2 | 25.6 |
| `cls_post` | 20.8 | 44.2 | 39.3 |
| `token_mean_all` | 10.6 | 18.1 | 18.2 |
| `token_mean_coarse` | — | 18.5 | 18.2 |
| `block_coarse_mean` | — | **10.0** | **12.6** |
| `block_fine_mean` | 9.9 | 25.1 | — |
| `token_mean_all_post` | 12.7 | 18.8 | 20.4 |
| `token_mean_coarse_post` | — | 19.4 | 20.4 |
| `block_coarse_mean_post` | — | **13.1** | **16.7** |
| `block_fine_mean_post` | 11.7 | 28.7 | — |
| `token_mean_all_post_aligned` | 21.7 | 21.9 | 25.5 |
| `token_mean_coarse_post_aligned` | — | 24.4 | 25.5 |
| `block_coarse_mean_post_aligned` | — | **13.7** | **17.4** |
| `block_fine_mean_post_aligned` | 13.0 | 29.8 | — |
| `l2_embed` | 21.1 | 53.3 | 45.9 |
| `l2_from_token_mean_all` | 18.0 | 20.7 | 21.6 |
| `l2_from_block_coarse_mean` | — | **15.5** | 22.3 |

#### 4.3.3 Nonlinear Probes — kNN (`k=5/15/50` best) / MLP (best)

**`agent_xy` kNN / MLP $R^2$**

| Feature | Uniform-256 | socaJEPA-96 | Uniform-64 |
| :--- | :---: | :---: | :---: |
| `cls_pre` | 0.789 / 0.861 | 0.808 / 0.870 | 0.821 / 0.895 |
| `cls_post` | 0.693 / 0.605 | 0.782 / 0.632 | 0.771 / 0.666 |
| `token_mean_all` | 0.731 / 0.897 | 0.826 / 0.956 | 0.801 / 0.895 |
| `block_fine_mean` | 0.698 / 0.847 | 0.546 / 0.807 | — |
| `block_coarse_mean` | — | 0.511 / 0.751 | 0.407 / 0.592 |
| `l2_embed` | 0.686 / 0.691 | 0.720 / 0.728 | 0.749 / 0.766 |

**`block_xy` kNN / MLP $R^2$**

| Feature | Uniform-256 | socaJEPA-96 | Uniform-64 |
| :--- | :---: | :---: | :---: |
| `cls_pre` | 0.713 / 0.609 | 0.690 / 0.470 | 0.729 / 0.594 |
| `cls_post` | 0.591 / 0.314 | 0.469 / 0.221 | 0.481 / 0.251 |
| `token_mean_all` | 0.739 / 0.783 | 0.327 / 0.724 | 0.353 / 0.613 |
| `block_fine_mean` | 0.654 / 0.686 | 0.071 / 0.524 | — |
| `block_coarse_mean` | — | -0.053 / 0.339 | 0.008 / 0.247 |
| `l2_embed` | 0.579 / 0.344 | 0.447 / 0.251 | 0.474 / 0.291 |

**`block_ori` kNN / MLP $R^2$**

| Feature | Uniform-256 | socaJEPA-96 | Uniform-64 |
| :--- | :---: | :---: | :---: |
| `cls_pre` | 0.439 / 0.738 | -0.104 / 0.120 | -0.017 / 0.297 |
| `cls_post` | 0.325 / 0.476 | -0.147 / 0.052 | -0.159 / 0.121 |
| `token_mean_all` | -0.015 / 0.566 | 0.273 / 0.623 | 0.241 / 0.615 |
| `block_fine_mean` | 0.630 / 0.846 | 0.487 / 0.543 | — |
| `block_coarse_mean` | — | **0.776 / 0.868** | **0.704 / 0.810** |
| `l2_embed` | 0.289 / 0.352 | -0.113 / -0.153 | -0.052 / -0.114 |

#### 4.3.4 Final-4-Layer `[CLS]` Attention Mass Breakdown (`radius = 0.25`, `2,514` frames)

Layers are `[8, 9, 10, 11]` on all four encoders. `overlap` = tokens within radius of both agent and block; `spatial_total = 1 - cls_self`.

| Arm | self | agent | block | background | overlap | spatial | coarse | fine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform-256 | 0.0090 | 0.2219 | 0.2349 | 0.5906 | 0.0564 | 0.9910 | — | — |
| **soca96 (`lq`)** | 0.0551 | **0.3456** | **0.2684** | **0.4192** | 0.0883 | 0.9449 | 0.7603 | **0.1846** |
| soca96 (`sr_rope`) | 0.0202 | 0.2070 | 0.2471 | 0.5927 | 0.0671 | 0.9798 | 0.8374 | 0.1424 |
| Uniform-64 | 0.0376 | 0.1808 | 0.2568 | 0.5810 | 0.0562 | 0.9624 | 0.9624 | 0.0000 |

| Arm | Layer | self | agent | block | background | overlap | coarse | fine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform-256 | 8 | 0.0126 | 0.1761 | 0.2279 | 0.6203 | 0.0368 | — | — |
| Uniform-256 | 9 | 0.0069 | 0.1139 | 0.2875 | 0.6432 | 0.0515 | — | — |
| Uniform-256 | 10 | 0.0152 | 0.2428 | 0.3105 | 0.4990 | 0.0675 | — | — |
| Uniform-256 | 11 | 0.0012 | 0.3548 | 0.1138 | 0.6000 | 0.0699 | — | — |
| socaJEPA-96 | 8 | 0.0188 | 0.1756 | 0.3362 | 0.5502 | 0.0808 | 0.8796 | 0.1016 |
| socaJEPA-96 | 9 | 0.0195 | 0.2258 | 0.1364 | 0.6661 | 0.0478 | 0.8142 | 0.1663 |
| socaJEPA-96 | 10 | 0.0343 | 0.1347 | 0.2992 | 0.5913 | 0.0594 | 0.8651 | 0.1007 |
| socaJEPA-96 | 11 | 0.0083 | 0.2918 | 0.2167 | 0.5634 | 0.0803 | 0.7904 | 0.2012 |
| Uniform-64 | 8 | 0.0475 | 0.2113 | 0.1892 | 0.6011 | 0.0491 | 0.9525 | 0.0000 |
| Uniform-64 | 9 | 0.0398 | 0.1821 | 0.2783 | 0.5523 | 0.0525 | 0.9602 | 0.0000 |
| Uniform-64 | 10 | 0.0353 | 0.1560 | 0.3366 | 0.5411 | 0.0690 | 0.9647 | 0.0000 |
| Uniform-64 | 11 | 0.0278 | 0.1738 | 0.2231 | 0.6297 | 0.0543 | 0.9722 | 0.0000 |
| soca96 (`lq`) | 8 | 0.0643 | 0.1600 | 0.2577 | 0.5734 | 0.0553 | 0.8480 | 0.0877 |
| soca96 (`lq`) | 9 | 0.0541 | 0.2939 | 0.2900 | 0.4411 | 0.0791 | 0.8009 | 0.1449 |
| soca96 (`lq`) | 10 | 0.0268 | 0.5186 | 0.2382 | 0.3220 | 0.1056 | 0.7038 | 0.2694 |
| soca96 (`lq`) | 11 | 0.0752 | 0.4099 | 0.2876 | 0.3404 | 0.1131 | 0.6884 | 0.2364 |

- `[CLS]` attention is **not block-starved**: `soca96 (learned_quadtree)` cuts background mass (`59.3% → 41.9%`), putting **`61.4%`** on agent+block (`34.6%` agent, `26.8%` block) vs. `45.7%` for `Uniform-256`, and lifts fine-token attention from `14.2% → 18.5%` (still `76.0%` coarse).

#### 4.3.5 Split/Gaze Recall: Eval Mode (`m=8, m_rand=0`) vs Train Mode (`m_exploit=6, m_rand=2`)

Live `socaJEPA-96` split recall on `2,514` val frames (`quadtree_b`, `num_splits=8`, `num_rand_splits=2`; only the split tokenizer toggled between modes, model remained in eval):

| Arm | Mode / subset | Agent exact | Agent r1 | Block exact | Block r1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `soca96 (sr_rope)` | Eval (`m_exploit=8, m_rand=0`) | `1.0000` | `1.0000` | **`0.7080`** | **`0.9654`** |
| `soca96 (sr_rope)` | Train, exploit-only top-6 | `1.0000` | `1.0000` | `0.5708` | `0.9344` |
| `soca96 (sr_rope)` | Train, full top-8 (`6 exploit + 2 rand`) | `1.0000` | `1.0000` | `0.5863` | `0.9519` |
| `soca96 (lq)` | Eval (`m_exploit=8, m_rand=0`) | `1.0000` | `1.0000` | **`0.6396`** | **`0.9554`** |
| `soca96 (lq)` | Train, exploit-only top-6 | `1.0000` | `1.0000` | `0.5342` | `0.9328` |
| `soca96 (lq)` | Train, full top-8 (`6 exploit + 2 rand`) | `1.0000` | `1.0000` | `0.5481` | `0.9566` |

- The 2 random splits in train mode **lower** live block recall (`0.708 → 0.586` exact, `0.965 → 0.952` r1), so the split-flicker hypothesis is weakened: eval-mode gaze already locks onto the block well, and training-time random splits slightly dilute recall. `Uniform-64` and `Uniform-256` have no split tokenizer (`split_recall = null`).

#### 4.3.6 Uniform-64 Epoch Sweep (`epochs 1/3/5/7/9`, `frameskip=5`, `512` frames / `21` episodes, `--skip-nonlinear`)

| Epoch | Frames | `agent_xy` `cls_pre` | `block_xy` `cls_pre` / `cls_post` | `block_xy` `block_coarse_mean` | `block_ori` `cls_pre` / `cls_post` | `block_ori` `block_coarse_mean` pre / post / aligned | `block_ori` `l2_embed` | `block_ori` `l2_from_token_mean_all` / `l2_from_block_coarse_mean` | `cls_post` circ MAE° |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 512 | 0.968 | 0.798 / 0.540 | 0.286 | 0.011 / -0.070 | 0.606 / 0.550 / 0.520 | -0.138 | -0.211 / 0.468 | 52.9 |
| 3 | 512 | 0.952 | 0.771 / 0.462 | 0.358 | 0.147 / 0.020 | 0.695 / 0.627 / 0.617 | -0.099 | 0.198 / 0.482 | 49.4 |
| 5 | 512 | 0.947 | 0.817 / 0.469 | 0.280 | 0.410 / 0.110 | 0.780 / 0.684 / 0.660 | -0.053 | 0.552 / 0.583 | 45.4 |
| 7 | 512 | 0.931 | 0.813 / 0.472 | 0.255 | 0.459 / 0.189 | 0.783 / 0.701 / 0.686 | 0.010 | 0.593 / 0.560 | 43.0 |
| 9 | 512 | 0.925 | 0.807 / 0.481 | 0.254 | 0.468 / 0.198 | 0.782 / 0.694 / 0.680 | 0.025 | 0.582 / 0.521 | 42.6 |

- `Uniform-64` develops block-region orientation late (`block_coarse_mean` `0.606 → 0.782` pre-projector; `0.550 → 0.694` post; `0.520 → 0.680` aligned), while `[CLS]`/`l2_embed` remain weak. `socaJEPA-96 (sr_rope)`'s sweep showed `block_fine_mean` `block_ori` `0.234 → 0.481 → 0.470` while `cls_post` (`-1.05 → -1.27`) and `l2_embed` (`-0.223 → -0.103`) never picked it up.

#### 4.3.7 `socaJEPA-96 (learned_quadtree)` Epoch Sweep (`epochs 1/3/5/7/9`, `frameskip=5`, `512` frames / `21` episodes, `--skip-nonlinear`)

| Epoch | Frames | `agent_xy` `cls_pre` | `block_xy` `cls_pre` / `cls_post` | `block_xy` `fine` / `coarse` | `block_ori` `cls_pre` / `cls_post` | `block_ori` `fine` / `coarse` | `block_ori` `coarse` post / aligned | `block_ori` `l2` / `l2_tok` / `l2_blk` | `cls_post` circ MAE° |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 512 | 0.972 | 0.759 / 0.641 | 0.785 / 0.896 | -0.059 / -0.632 | 0.254 / 0.627 | 0.445 / 0.394 | -0.026 / -0.062 / 0.379 | 51.6 |
| 3 | 512 | 0.922 | 0.811 / 0.759 | 0.847 / 0.890 | 0.418 / -0.929 | 0.436 / 0.682 | 0.605 / 0.579 | 0.157 / 0.055 / 0.417 | 41.5 |
| 5 | 512 | 0.915 | 0.809 / 0.775 | 0.845 / 0.858 | 0.610 / 0.200 | 0.600 / 0.740 | 0.616 / 0.591 | 0.227 / 0.124 / 0.394 | 30.2 |
| 7 | 512 | 0.904 | 0.794 / 0.719 | 0.829 / 0.841 | 0.580 / 0.326 | 0.596 / 0.758 | 0.615 / 0.565 | 0.276 / 0.127 / 0.404 | 26.4 |
| 9 | 512 | 0.900 | 0.785 / 0.700 | 0.821 / 0.834 | **0.582 / 0.358** | 0.607 / **0.759** | 0.612 / 0.564 | **0.283** / 0.132 / 0.415 | **25.7** |

- Unlike `sr_rope`, `learned_quadtree` steadily transfers `block_ori` into `cls_post` (`-0.632 → 0.358`, MAE `51.6° → 25.7°`) and `l2_embed` (`-0.026 → 0.283`) right through epoch 9, while `block_coarse_mean` plateaus around ep 5–7 (`0.740 → 0.758 → 0.759`).

#### 4.3.7 Decision-Gate Interpretation

- **The projector does NOT destroy pooled block-region orientation.** `socaJEPA-96` `block_coarse_mean_post` `block_ori` R² = **`0.795`** (stat-aligned `0.773`), and feeding that pooled vector through Level-2 gives `l2_from_block_coarse_mean` = **`0.732`** — both above the `0.65` gate, with circular MAE `13.1°` / `15.5°`. `Uniform-64` gives `0.723` / `0.710` / `0.531`, and `Uniform-256`'s pooled features retain `0.751–0.802`. So the failure is specifically **`[CLS]`-only aggregation for the planning embedding**, not missing spatial features or a projector that erases orientation.
- **Yet global mean pooling is not enough:** `token_mean_all_post` `block_ori` is only `0.660` (`soca96`), `0.621` (`Uniform-64`), `0.751` (`Uniform-256`), and `l2_from_token_mean_all` is `0.598` / `0.608` / `0.596` — below `block_coarse_mean_post` (`0.795`) and below `Uniform-256`'s `[CLS]` (`0.874`). Plain `MeanPool` is expected to help but not close the gap.
- **Attention is already placed on the block** (`0.247` final-4 `[CLS]` mass vs `0.207` agent), and split-flicker is not the primary cause. **Next action according to the gate:** prototype a **gaze/attention-pooled readout** (or block-coarse pooled readout) on the cheap Kaggle 10k smoke test and recheck FourRoom gates; hold Push-T seeds `43/44` until a pooled readout closes the `block_ori` planning gap. If the pooled readout does not translate into planning SR, Cube seed `42` becomes valuable to test whether the orientation gap is systemic across pixel-contact domains. *(Follow-up: `readout_mode="attn_pool"` was implemented and piloted at 3 epochs — see §4.4.1–§4.4.3; it did not close the pooled `block_ori` gap at `21.4k` steps.)*

### 4.4 Kaggle `T4 x2` Pilot Deep Probes (`Seed 42`, 3–5 ep) — *Preliminary, Not Main-Table Evidence*

Zero-training read-only deep probes on the seed-42 saved Kaggle pilot checkpoints (`2,514` val frames, `21` episodes, `frameskip=1`; GroupKFold-5 episode-disjoint; Ridge alpha sweep `[0.01 … 1000]` with best-$R^2$ reporting). All four Push-T arms below are `3 ep` (`21,375` steps, Kaggle `T4 x2` `16-mixed`) trained on `Hanifanrn/pusht-10k`; compare them to the 9-ep L4 checkpoints in §4.3 only descriptively because training data (`Hanifanrn/pusht-10k` vs. the L4 Push-T training data), epoch budget, and precision differ. `socaJEPA-96` (`sr_rope + cls`) is the RoPE control; `socaJEPA-96` (`learned_quadtree + cls`) and `Uniform-64` (`learned_quadtree + cls`) are the no-RoPE arms; `socaJEPA-96` (`sr_rope + attn_pool`) replaces `[CLS]` with a RoPE-free attention-pooled readout. For the `attn_pool` arm, deep-probe `cls_pre` / `cls_post` are the attention-pooled readout vector at token index `0` (no literal `[CLS]` token), and “`[CLS]` attention” is the layer-12 readout query's spatial attention weights.

#### 4.4.1 Planning SR & Failure Geometry (`50` fixed tasks)

| Arm | `pos_mode` / readout | Epochs | Planning SR | Rotation `0–10°` | `10–30°` | `30–60°` | `60–180°` | Rotation Pearson `r` (`p`) | Rotation MW `p` | Block-translation `r` (`p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `socaJEPA-96` *(L4, ref.)* | `sr_rope` / `cls` | `9` | **`34.0%` (`17/50`)** | `75.0%` (`3/4`) | `80.0%` (`4/5`) | `37.5%` (`3/8`) | `21.21%` (`7/33`) | `-0.4337` (`0.0017`) | `0.0016` | `-0.3905` (`0.0051`) |
| **`socaJEPA-96`** *(T4 x2 pilot)* | `learned_quadtree` / `cls` | `3` | **`16.0%` (`8/50`)** | `50.0%` (`2/4`) | `80.0%` (`4/5`) | `12.5%` (`1/8`) | `3.03%` (`1/33`) | **`-0.5298` (`7.6e-5`)** | **`0.000223`** | `-0.2775` (`0.051`) |
| **`socaJEPA-96`** *(T4 x2 pilot)* | `sr_rope` / `attn_pool` | `3` | **`8.0%` (`4/50`)** | `25.0%` (`1/4`) | `20.0%` (`1/5`) | `0.0%` (`0/8`) | `6.06%` (`2/33`) | `-0.1437` (`0.319`) | `0.325` | `-0.0531` (`0.714`) |

- Rotation dependence steepens at 3 epochs for `learned_quadtree + cls` (`mean success rotation 23.87°` vs. failure `96.98°`; Spearman `ρ = -0.5293, p = 7.7e-5`). The `attn_pool` arm's rotation correlation is non-significant (`mean success 60.63°` vs. failure `87.43°`) amid low SR in every bin (`1/4`, `1/5`, `0/8`, `2/33`), so it does not represent solved orientation. Against `learned_quadtree + cls`, discordant outcomes are: both success `2`, both fail `40`, only `learned_quadtree + cls` success `6` (mean rotation `27.88°`), only `attn_pool` success `2` (`109.40°`); exact McNemar `p = 0.289`. `Uniform-64 + learned_quadtree` and `socaJEPA-96` (`sr_rope + cls`) still only have 5-task smoke evals (`0/5`, `1/5`), so no 50-task `sr_rope + cls` control exists yet.

#### 4.4.2 Ridge Probing $R^2$ (deep, `2,514` frames, `frameskip=1`)

| Target / Feature | `socaJEPA-96` `learned_quadtree` / `cls` (`3 ep`) | `socaJEPA-96` `sr_rope` / `cls` (`3 ep`) | `socaJEPA-96` `sr_rope` / `attn_pool` (`3 ep`) | `Uniform-64` `learned_quadtree` / `cls` (`3 ep`) |
| :--- | :---: | :---: | :---: | :---: |
| **`agent_xy`** `cls_pre` | `0.940` | `0.969` | `0.961` | `0.930` |
| `agent_xy` `cls_post` | `0.931` | `0.961` | `0.968` | `0.865` |
| `agent_xy` `l2_embed` | `0.919` | `0.945` | `0.940` | `0.764` |
| `agent_xy` `block_coarse_mean` *(pre / post / l2)* | `0.805 / 0.860 / 0.785` | `0.857 / 0.773 / 0.654` | `0.889 / 0.830 / 0.786` | `0.606 / 0.554 / 0.558` |
| **`block_xy`** `cls_pre` | `0.798` | `0.752` | `0.803` | `0.739` |
| `block_xy` `cls_post` | `0.715` | `0.631` | `0.726` | `0.700` |
| `block_xy` `l2_embed` | `0.571` | `0.663` | `0.686` | `0.624` |
| `block_xy` `block_coarse_mean` *(pre / post / l2)* | `0.865 / 0.815 / 0.719` | `0.677 / 0.413 / 0.270` | `0.853 / 0.768 / 0.620` | `0.843 / 0.818 / 0.831` |
| **`block_ori`** `cls_pre` *(circ MAE°)* | `0.053` (`46.8°`) | `-0.157` (`52.9°`) | `-0.116` (`51.1°`) | `-0.047` (`50.4°`) |
| `block_ori` `cls_post` | `-0.104` (`50.6°`) | `-0.200` (`54.0°`) | `-0.182` (`52.5°`) | `-0.246` (`55.1°`) |
| `block_ori` `l2_embed` | `-0.166` (`55.1°`) | `-0.234` (`55.2°`) | `-0.243` (`55.5°`) | `-0.392` (`58.8°`) |
| `block_ori` `token_mean_all` | `-0.116` (`52.2°`) | `-0.174` (`53.6°`) | `-0.165` (`52.2°`) | `-0.250` (`56.6°`) |
| `block_ori` `block_coarse_mean` *(pre / post / aligned / l2)* | `0.523 / 0.411 / 0.262 / 0.341` (`24.0° / 28.3° / 35.5° / 32.0°`) | `0.590 / 0.556 / 0.506 / 0.534` (`21.8° / 23.3° / 24.4° / 23.7°`) | `0.630 / 0.612 / 0.491 / 0.551` (`20.6° / 22.2° / 27.2° / 24.9°`) | `0.311 / 0.214 / 0.193 / 0.218` (`34.6° / 38.8° / 38.1° / 32.7°`) |
| `block_ori` `block_fine_mean` *(pre / post)* | `0.172 / 0.118` (`37.0° / 40.7°`) | `0.267 / 0.261` (`36.7° / 36.7°`) | `0.235 / 0.206` (`37.7° / 37.4°`) | — *(no fine tokens)* |

*`l2` in the `block_coarse_mean` rows is `l2_from_block_coarse_mean`; circular MAE is the best-alpha Ridge prediction error in degrees (`block_ori` only).*

#### 4.4.3 Final-4 `[CLS]` Attention Mass (`radius = 0.25`) & Split/Gaze Recall

| Arm | `pos_mode` / readout | self | agent | block | background | overlap | coarse | fine | Split recall eval (`m=8`) agent / block exact / r1 | X-ray block recall live exact / r1 (`512`f) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `socaJEPA-96` (`3 ep`) | `learned_quadtree` / `cls` | `0.0519` | `0.2621` | `0.3264` | `0.4459` | `0.0864` | `0.7986` | `0.1495` | `100%` / `48.4%` / `93.5%` | `49.2%` / `93.2%` |
| `socaJEPA-96` (`3 ep`) | `sr_rope` / `cls` | `0.0038` | `0.2340` | `0.1674` | `0.6510` | `0.0562` | `0.8135` | `0.1827` | `100%` / `61.7%` / `95.1%` | `62.5%` / `95.5%` |
| `socaJEPA-96` (`3 ep`) | `sr_rope` / `attn_pool` | `0.0000` | `0.1690` | `0.1407` | `0.7390` | `0.0487` | `0.8473` | `0.1527` | `100%` / `62.1%` / `94.4%` | `62.1%` / `94.0%` |
| `Uniform-64` (`3 ep`) | `learned_quadtree` / `cls` | `0.0128` | `0.0539` | `0.0416` | `0.9001` | `0.0082` | `0.9872` | `0.0000` | — *(no split tokenizer)* | — *(no gaze head)* |

*For the `sr_rope / attn_pool` row, attention is the layer-12 readout query's spatial attention (`cls_self = 0.0`, no literal `[CLS]` token); goal recall in X-ray is `100%` exact / `100%` r1 and live/goal top-8 mass `97.3% / 94.9%` (entropy `1.27 / 1.47`).*

- **At `3 ep`, no arm solves `block_ori` in its readout vector:** against the matched 3-ep `sr_rope + cls` control on the same `pusht-10k` data, `learned_quadtree + cls` is similar on `agent_xy` (`cls_pre/cls_post/l2 = 0.940/0.931/0.919` vs. `0.969/0.961/0.945`) and `block_xy` (`0.798/0.715/0.571` vs. `0.752/0.631/0.663`), while `block_ori` remains near zero in `[CLS]`/`L2` for both (`cls_pre 0.053` vs. `-0.157`; `block_coarse_mean 0.523` vs. `0.590`). `sr_rope + attn_pool` is slightly stronger on spatial features (`cls_pre/cls_post/l2` `block_xy = 0.803/0.726/0.686`; `block_coarse_mean` `block_ori = 0.630` vs. `0.590`), but its pooled readout still fails `block_ori` (`cls_pre -0.116`, `cls_post -0.182`, `l2 -0.243`) and 50-task SR is `8.0%` (`4/50`) vs. `16.0%` (`8/50`) for `learned_quadtree + cls` (exact McNemar `p = 0.289`; no 50-task `sr_rope + cls` control yet). Comparing to the 9-ep L4 run (`cls_post` `block_xy 0.191`; `block_coarse_mean` `block_ori 0.837`) is confounded by training data, precision, and epoch budget, so the 3-ep pilots mainly show that orientation has not emerged in the readout/pooled tokens yet at `21.4k` steps.
- **`learned_quadtree` shifts `[CLS]` attention toward the block, while `attn_pool` puts less mass there:** final-4 block mass is `32.6%` for `learned_quadtree + cls`, `16.7%` for `sr_rope + cls`, `14.1%` for `sr_rope + attn_pool` (with `73.9%` background), and `4.2%` for `Uniform-64` (no gaze supervision). Split-recall eval (`m=8`) shows `socaJEPA-96` `100%` agent recall on all three arms, with block exact/r1 `48.4%`/`93.5%` (`learned_quadtree + cls`), `61.7%`/`95.1%` (`sr_rope + cls`), and `62.1%`/`94.4%` (`sr_rope + attn_pool`). The `attn_pool` arm's X-ray goal block recall is `100%/100%`, live `62.1%/94.0%`.
- **FourRoom mini pilots (`5 ep`, `1M`, `50` tasks):** `learned_quadtree + cls` reached `80.0%` (`40/50`) with `status="O"` (`erank(H)=55.96`, `f_H=0.1295`), and `sr_rope + attn_pool` reached `92.0%` (`46/50`, `status="O"`, `erank(H)=30.27`, `f_H=0.1954`, `100%` agent gaze recall; §3.3, §4.1–4.2). Both are X-ray only (no `probe_deep` JSON). The two mini runs share `T4 x2` hardware/precision/budget/data but differ in both `pos_mode` and readout (`b=3, c=9`, exact McNemar `p = 0.146`), and neither is a controlled comparison to Stage-0 L4 `90.0%` (§3.3 footnote). The `attn_pool` mini also has an elevated distractor split rate `3.66%` (chance `1.56%`) / distractor recall any `29.3%` vs. `0.50%` / `4.0%` for the `learned_quadtree` mini.
- **Follow-up (`attn_pool` pilot done):** `readout_mode="attn_pool"` did not close `block_ori` at 3 epochs (`21.4k` steps) and has not improved Push-T 10k planning SR over the 3-ep `learned_quadtree + cls` baseline (`p = 0.289`). Next cheap check: 50-task eval of the existing 3-ep `sr_rope + cls` checkpoint (~57–59 min, no training) to isolate readout from eval noise; optionally a matched FourRoom mini `sr_rope + cls` (`5 ep`, `1M`, ~7.5h). Hold Colab `L4` Push-T seeds `43/44` until a readout/config closes `block_ori` without losing spatial sharpness.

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
