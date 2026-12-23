# socaJEPA Research & Experiment Log (Latest First)

Reverse-chronological record of every **design & implementation choice, mistake, fix, and empirical finding** in **socaJEPA**. Latest entries always go at the top. For the full technical specification see [spec.md](spec.md); for compiled tables see [RESULTS.md](RESULTS.md).

---

## 2026-12-23 — Public Hugging Face Checkpoint Repo Published (`Hanifanrn/socaJEPA`)

### Why & How
- Published eval-ready trained **socaJEPA** checkpoints to a public Hugging Face model repo ([`Hanifanrn/socaJEPA`](https://huggingface.co/Hanifanrn/socaJEPA)) so Kaggle and Colab eval notebooks can pull runs directly with **no HF token required**.
- Added [upload_ckpts_hf.py](../scripts/upload_ckpts_hf.py) to discover clean per-run files (`<model>_object.ckpt`, `normalizer.pt`, `config.yaml`, `resume_meta.json`, `train_efficiency.json`, `hydra/.hydra/overrides.yaml`, plus `metrics.yaml` / `eval_config.yaml` / `eval_environment.json` from `eval_l2_pymunk730` or `eval_l2`), auto-generate the `README.md` model card with SHA-256 checksums, and push everything in a single atomic commit (`HfApi.create_commit` with `CommitOperationAdd`).
- Fixed legacy `resume_meta.json` metadata lookup to fall back to `config.yaml` for missing fields (`num_splits`, `coarse_idm_enabled`).

### Uploaded Checkpoints (`5` runs, `43` files + `README.md`, `416.4 MB`)
| Env | Model Arm | Seed | `pos_mode` / `readout` | `num_splits` / `coarse_idm` | SR% | Files / Size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `fourroom` | `fourroom_hjepa_l2_soca96` | `42` | `sr_rope` / `cls` | `8` / `true` | `90.0%` (`eval_l2`) | `8` / `67.7 MB` |
| `fourroom` | `fourroom_hjepa_l2_uniform64` | `42` | `sr_rope` / `cls` | `0` / `false` | `94.0%` (`eval_l2`) | `8` / `66.1 MB` |
| `pusht` | `pusht_hjepa_l2_soca96` | `42` | `sr_rope` / `cls` | `8` / `true` | `34.0%` (`eval_l2_pymunk730`) | `9` / `94.7 MB` |
| `pusht` | `pusht_hjepa_l2_soca96_learned_quadtree` | `42` | `learned_quadtree` / `cls` | `8` / `true` | `36.0%` (`eval_l2_pymunk730`) | `9` / `94.7 MB` |
| `pusht` | `pusht_hjepa_l2_uniform64` | `42` | `sr_rope` / `cls` | `0` / `false` | `32.0%` (`eval_l2_pymunk730`) | `9` / `93.1 MB` |

- **Excluded:** legacy `fourroom_hjepa_l2_rand96` (`0.0%` per-frame random split), official `Uniform-256` baselines (linked to [`jepa-world-models/h-jepa`](https://huggingface.co/jepa-world-models/h-jepa)), `lightning_resume/`, and intermediate `*_epoch_*.ckpt` files.
- **Verification:** Unauthenticated `HfApi(token=False)` confirmed `private=False`, `gated=False`, and `45` total files (`.gitattributes` + `README.md` + `43` run files) with zero stray artifacts.

---

## 2026-12-23 — Full Push-T L4 `socaJEPA-96` (`learned_quadtree + cls`, Seed `42`): `36.0%` SR, `1.54×` Faster, `block_ori` Collapse Fixed

### Run Configuration & Provenance
- **Artifact:** `outputs/colab/pusht/pusht_hjepa_l2_soca96_learned_quadtree/seed42/` (self-contained `outputs/` & `outputs/diagnostics/` layout from `run_paths.py`).
- **Config:** `pusht_hjepa_l2_soca96` + `pos_mode=learned_quadtree`, `readout_mode=cls`, `seed=42`, Colab `NVIDIA L4`, `bf16-mixed`, `bs=128`, `9 × 13,292 = 119,628` steps (`loader.num_workers=2`, `prefetch_factor=2`, `resume_every_n_steps=2000`).
- **Eval parity:** `eval_l2_pymunk730` ran cleanly on `NVIDIA L4`, `torch==2.7.1+cu128`, `pymunk==7.3.0`, `stable-pretraining==0.1.7`, clean git `46414d3e879d4f0a5724964cbc7a2a8b056ae3f1`, checkpoint SHA-256 `835ac26ff068540254794b9e154b63c307c59796afee6328a5f21361236db772`.
- **Resume telemetry verified:** Auto-resumed once mid-epoch during Epoch 6 (`3,044` resumed steps, `2,397.85 s`); `GpuVramAndThroughputCallback` cleanly preserved all 9 epochs `0..8` in `train_efficiency.json`.
- **Local folder cleanup:** Swapped the two previously mismatched local `eval_l2_pymunk730` subdirectories (`pusht_hjepa_l2/seed42/eval_l2_pymunk730` ↔ `pusht_hjepa_l2_soca96/seed42/eval_l2_pymunk730`); verified `eval.py` / `planning_eval.py` has no code bug (`resolve_results_dir` always writes next to `cfg.policy`), and all 7 local Push-T eval directories now match their `eval_config.yaml` `policy:` stems.

### Empirical Results (vs. Official `Uniform-256`, `socaJEPA-96 sr_rope`, & `Uniform-64`)
- **Planning SR (`pymunk==7.3.0`, 50 fixed tasks):** **`36.0%` (`18/50`)**, mean steps-to-success `78.06`, eval `2,330.1 s` (`38.8 min`), solver `2,282.2 s` (`850` calls; L1 `606.9`, L2 `1,675.3`, `n_iters=32,903`).
  - Paired exact McNemar (`n=50`): `Uniform-256` (`24/50`, `48.0%`) vs. `soca96_lq` (`18/50`): `both=12, only_U256=12, only_lq=6, p=0.2379`; `soca96_lq` vs. `soca96_sr_rope` (`17/50`, `34.0%`): `both=10, only_lq=8, only_sr=7, p=1.0000`; `soca96_lq` vs. `Uniform-64` (`16/50`, `32.0%`): `both=9, only_lq=9, only_u64=7, p=0.8036`.
  - **Rotation bins:** `0–10°: 75.0% (3/4)`, `10–30°: 40.0% (2/5)`, `30–60°: 37.5% (3/8)`, `60–180°: 30.3% (10/33)` (up from `21.2%` `sr_rope` and `15.2%` `Uniform-64`); rotation Pearson `r=-0.3047 (p=0.0314)`, Spearman `rho=-0.3046 (p=0.0315)`, MW `p=0.0338` (weakened from `sr_rope`'s `r=-0.4337, p=0.0017`).
- **Hardware efficiency (`L4 bf16-mixed bs=128`):** **`439.7–441.4 ms/step`** (`12,197–12,819 s/epoch`, **`1.54×` faster than `sr_rope`'s `676.0 ms/step`** and nearly matching `Uniform-64`'s `419.4 ms/step`); peak VRAM **`8.449 / 8.977 GB`** (`-0.70 GB` vs. `sr_rope`, **`-55.6%` alloc vs. `Uniform-256` profile `19.04 GB`**).
- **Val curve (`validate/*_epoch`, ep `0 → 8`):** total loss `0.9050 → 0.7597 → 0.7347 → 0.7225 → 0.7250 → 0.7101 → 0.7169 → 0.7056 → 0.6979` (better than `sr_rope` ep 8 `0.7040`); `erank(H) 59.7 → 78.2`, `erank(Z) 60.9 → 80.0`, `f_H 0.616 → 0.759`.
- **X-ray (`512` frames):** `status="N"` (`erank 87.87 / 91.50`, `f_H=0.7697`, `cos_H=0.2270`, `cos_Z=0.0111`, `h3_ste_grad_norm=3.474e-4`); `agent_xy 0.900 / 0.836`, `block_xy 0.785 / 0.701`, **`block_ori 0.583 / 0.358`** (`pre/post` — massive recovery from `sr_rope`'s `0.071 / -1.275`, matching `Uniform-256`'s `post = 0.353`).
- **Deep probe (`2,514` frames, `frameskip=1`):**
  - `block_ori` best Ridge (`α`): `cls_pre 0.648 (19.8°)`, `cls_post 0.481 (23.9°)`, `l2_embed 0.301 (32.7°)` (vs. `sr_rope`: `0.328 / 0.077 / -0.299`), `block_coarse_mean 0.757 (14.2°)` > `block_fine_mean 0.612 (21.4°)`.
  - `block_xy`: `cls_post 0.690` and `l2_embed 0.708` **beat `Uniform-256`** (`0.574 / 0.564`).
  - `agent_xy`: `token_mean_coarse_post = 0.995`.
  - `[CLS]` final-4 attention: `agent = 0.346`, `block = 0.268`, `background = 0.419` (down from `0.593` `sr_rope` and `0.591` `U-256`), `coarse = 0.760`, `fine = 0.185`, `self = 0.055`.
  - Live split recall (`m=8`): eval `agent 100% / 100%`, `block exact 64.0% / r1 95.5%`; train top-6 `block 53.4% / 93.3%`, full top-8 `54.8% / 95.7%`.
  - Epoch sweep (`1, 3, 5, 7, 9`, `frameskip=5`): `block_ori` `cls_post` `-0.632 → -0.929 → 0.200 → 0.326 → 0.358` (MAE `51.6° → 25.7°`) and `l2_embed` `-0.026 → 0.157 → 0.227 → 0.276 → 0.283`, still climbing gently at ep 9 while `block_coarse_mean` plateaued around ep 5–7 (`0.740 → 0.758 → 0.759`).

### Key Takeaway & Next
- **`learned_quadtree` is a decisive upgrade over `sr_rope` on Push-T** (`block_ori` `cls_pre/cls_post/l2` up `+0.320/+0.404/+0.600`, `block_xy` `l2` beats `Uniform-256`, `60–180°` SR `21.2% → 30.3%`, `1.54×` faster, `-0.70 GB` VRAM).
- **Decision — retire `sr_rope` (and `attn_pool`) from new training runs:** On matched Push-T comparisons, `sr_rope` showed no planning advantage over `learned_quadtree` (`34%` vs. `36%`, `p = 1.000`; 10k 3-ep `8%` vs. `16%`, `p = 0.289`) while running `1.54×` slower and matching `HFViT` less closely (official `Uniform-256` uses learned positional embeddings with no RoPE). Note nuance: inside spatial tokens bypassing `[CLS]`, `sr_rope` retained slightly higher `block_coarse_mean` `block_ori` (`0.837` vs. `0.757`) and live exact block recall (`70.8%` vs. `64.0%`). `pos_mode="sr_rope"` remains in code strictly for backward-compatible loading of existing checkpoints and as the completed Push-T ablation; all new main-matrix runs standardize on **`learned_quadtree + cls`**.
- **Open scientific question — `socaJEPA-96` vs. `Uniform-64`:** Headline 50-task SR has not yet separated `socaJEPA-96` from `Uniform-64` on FourRoom (`90%` vs. `94%`, `sr_rope`) or Push-T (`36%` vs. `32%` `sr_rope`, `p = 0.804`; though `60–180°` rotations are `30.3%` vs. `15.2%`). Because `Uniform-64` has not yet been trained with `learned_quadtree`, a matched **`Uniform-64 + learned_quadtree`** Push-T run (plus FourRoom OOD `d=0..5` and Cube, where coarse `28×28` patches are genuinely challenged) is needed to cleanly isolate the value of `+32` active fine tokens.
- **Why not jump straight to larger `m` (`num_splits`)?** Even under `learned_quadtree`, `block_coarse_mean` (`0.757`) still exceeds `block_fine_mean` (`0.612`) on `block_ori`, and `[CLS]` still allocates `76.0%` of attention to coarse tokens vs. `18.5%` to fine tokens (despite fine tokens being `33%` of the sequence). Split count (`m=8`) is not the main bottleneck; run a quick zero-training frozen probe sweep (`m=8,12,16,24`) only if testing token budget directly.
- **Next:** Confirm **FourRoom `seed=42`** under `learned_quadtree + cls` (`soca96`, fixed-seed `rand96`, `uniform64`) and run **Push-T `Uniform-64 + learned_quadtree`** (`seed=42`) / **FourRoom OOD `d=0..5`** (zero training) before scaling ablations or seeds `43/44`.

---

## 2026-12-21 — Full Repo Audit, Fixed-Seed `Random-Split-96`, Official H-JEPA Parity, `learned_quadtree` Defaults & Modular Test Redesign

### 1. Research-Validity & Engineering Audit Fixes (with Reasoning)
1. **Single Clean Fixed-Seed `random_split` Control ([tokenizer.py](../h_jepa/models/socajepa/tokenizer.py), [vit.py](../h_jepa/models/socajepa/vit.py), [fourroom_hjepa_l2_rand96.yaml](../h_jepa/config/train/fourroom_hjepa_l2_rand96.yaml), [pusht_hjepa_l2_rand96.yaml](../h_jepa/config/train/pusht_hjepa_l2_rand96.yaml)):**
   - **Problem:** The prior FourRoom `Random-Split-96` run (`0.0%` SR, `xy R² = -0.149`) sampled independent i.i.d. 8-cell splits on every frame in training and used a chaotic pixel-mean hash in eval. Under `SIGReg`, this created a mask-jitter failure: encoding the unpredictable mask gave high variance (`erank(Z) = 122.5`, `f_H = 0.929`), while temporal unpredictability blew up `fit/pred_loss_level1` (`0.358 → 0.594`).
   - **Why a single fixed-seed split instead of clip-consistent random splits:** A per-clip random mask ($M_b$ fixed across $T$, i.i.d. across batch $B$) would create an even subtler static-nuisance shortcut — encoding $M_b$ simultaneously satisfies `SIGReg` (huge batch variance across $\binom{64}{8} \approx 4.4\times 10^9$ patterns) *and* gives zero prediction loss ($M_{b,t+1} = M_{b,t}$), while breaking single-frame stateless parity between live $o_t$ and goal $o_{\text{goal}}$ in MPC. Fixing one sorted 8-cell subset once per run (`fixed_rand_splits` persistent buffer seeded by `rand_split_seed: ${seed}`) has zero batch variance, zero temporal jitter, and identical cells across train/eval/goal — cleanly isolating *adaptive state-dependent focus* (`socaJEPA-96`) from *static unguided 96-token allocation*.
   - **Implementation & compatibility:** Registered `fixed_rand_splits` only when `tokenizer_mode == "random_split"` so `quadtree_b`, `quadtree_a`, and `uniform_64` state dicts remain bit-exact compatible with existing checkpoints; works identically with `pos_mode = "learned_quadtree"` and `uniform_64`. The earlier FourRoom `Random-Split-96` (`0.0%`) result is marked legacy (`††`) and queued for re-run.
2. **Exact Checkpoint Stem Matching in Failure Analysis ([analyze_pusht_failures.py](../h_jepa/scripts/analyze_pusht_failures.py)):**
   - **Problem & reasoning:** `_policy_stem_to_model` matched arms by prefix, so once `pusht_hjepa_l2_soca96_learned_quadtree_object.ckpt` exists it would collide with `pusht_hjepa_l2_soca96` (and `pusht_hjepa_l2`) and corrupt Push-T failure tables.
   - **Fix:** Strip only the trailing `(?:_epoch_\d+)?_object$` suffix and require an exact arm name match.
3. **AntMaze `FusionEncoder` Resume Guardrail & Fingerprint Hardening ([utils.py](../h_jepa/utils.py), [check_resume_guardrail.py](../h_jepa/scripts/check_resume_guardrail.py)):**
   - **Problem & reasoning:** `build_run_fingerprint` and `check_resume_guardrail.py` read `cfg.model.level1.encoder.type` directly, which fails on AntMaze's `FusionEncoder` wrapper where `SocaViT` lives under `level1.encoder.pixel_encoder.encoder`. The fingerprint also omitted key ablation/tokenizer fields (`ste_enabled`, `num_splits`, `num_rand_splits`, `rand_split_seed`, `coarse_idm.{enabled,lambda_idm,lambda_gaze}`), risking silent cross-ablation resume, and `_find_existing_run_artifacts` checked non-existent `spt/metrics.csv` instead of recursive `spt/**/metrics.csv`.
   - **Fix:** Added `_resolve_visual_encoder_cfg(cfg)` shared by both files, added the missing fingerprint fields with backward-compatible backfill for legacy `resume_meta.json`, and made `spt/**/metrics.csv` discovery recursive.
4. **Mid-Epoch Resume Efficiency Telemetry ([callbacks.py](../h_jepa/models/socajepa/callbacks.py)):**
   - **Problem & reasoning:** Resuming mid-epoch (seen in Push-T seed `42`) overwrote prior epochs in `train_efficiency.json` and recorded `epoch_sec = 0.0` because `on_train_epoch_start` had not run for the resumed epoch.
   - **Fix:** `GpuVramAndThroughputCallback` lazily initializes `_epoch_t0` on the first resumed batch, loads and retains prior epochs (`< current_epoch`) from existing `train_efficiency.json`, deduplicates by epoch, and writes atomically via `.tmp`.
5. **Profiler Flags & Eval Dashboard Fixes ([bench_vram_speed.py](../h_jepa/scripts/bench_vram_speed.py), Colab eval & diagnostics notebooks):**
   - Added optional `--pos-mode` and `--readout-mode` overrides to `bench_vram_speed.py` (scoped to `type == "socajepa"` so `Uniform-256` stays untouched) so `learned_quadtree` can be profiled directly against `Uniform-256`.
   - Fixed the always-false `(run_dir / "spt" / "metrics.csv").is_file()` check in all 4 Colab eval notebooks (`fourroom`, `pusht`, `cube`, `antmaze`) to scan `spt/` recursively, and added `pusht_hjepa_l2_soca96_learned_quadtree` to [pusht_diagnostics.ipynb](../notebooks/colab/pusht/pusht_diagnostics.ipynb).

### 2. Official H-JEPA Version Parity & `learned_quadtree` Notebook Defaults
1. **Exact Version Parity with Official `kevinghst/H-JEPA`:**
   - **Reasoning:** To keep comparisons against official `H-JEPA 2` (`Uniform-256`) valid without environment drift, upstream H-JEPA core code (`hjepa.py`, `jepa.py`, `loss.py`, `eval.py`, `planning_eval.py`, `hierarchical_solver.py`, `hf_vit.py`, `stable_worldmodel/*`) remains strictly unmodified, and all notebooks now pin official versions.
   - **Change:** All 9 Colab notebooks install **`torch==2.7.1+cu128`** and assert exact versions for `torch` (`+cu128`), `pymunk==7.3.0`, `mujoco==3.14.0`, `ogbench==1.2.1`, and `stable-pretraining==0.1.7`. All 3 Kaggle notebooks ([fourroom_mini_smoke_test.ipynb](../notebooks/kaggle/test/fourroom_mini_smoke_test.ipynb), [pusht_10k_smoke_test.ipynb](../notebooks/kaggle/test/pusht_10k_smoke_test.ipynb), [pusht_eval_only.ipynb](../notebooks/kaggle/test/pusht_eval_only.ipynb)) install `torch==2.7.1+cu128` with automatic fallback to PyPI `torch==2.7.1` if Kaggle's host NVIDIA driver does not support CUDA 12.8, plus the same pinned library assertions.
2. **`POS_MODE = "learned_quadtree"` & `READOUT_MODE = "cls"` Default in All Notebooks:**
   - **Reasoning:** `learned_quadtree + cls` removes SR-RoPE's absolute-orientation conflict on Push-T (`16.0%` vs `8.0%` on 3-ep `pusht-10k`, while `attn_pool` gave zero gain over `cls` at `8.0%` vs `8.0%`, `p = 1.000`) and works uniformly across all 4 tokenizer modes (`quadtree_b`, `quadtree_a`, `random_split`, `uniform_64`). Keeping base Hydra YAMLs at `sr_rope` preserves backward compatibility with existing checkpoints and configs while notebooks explicitly pass the `learned_quadtree` override (guarded by `_IS_SOCA` so `Uniform-256` `vit` configs never hit Hydra struct errors) and default eval notebooks to `*_soca96_learned_quadtree`.

### 3. Modular Unit Test Suite Redesign (`h_jepa/tests/`)
- **Problem & reasoning:** `h_jepa/tests/test_socajepa.py` had grown into a 2,278-line monolith mixing critical architectural invariants with trivial boilerplate (e.g., matplotlib PNG byte-size checks and duplicated synthetic mocks), making regressions harder to locate and maintain.
- **Redesign:** Replaced `test_socajepa.py` with 5 focused modules totaling 1,105 lines:
  - [conftest.py](../h_jepa/tests/conftest.py) (`70L`) — shared fixtures & synthetic helpers.
  - [test_tokenizer_and_vit.py](../h_jepa/tests/test_tokenizer_and_vit.py) (`291L`) — quadrant pixel alignment, FP32 SR-RoPE / `learned_quadtree` / `attn_pool` contracts & zero unused DDP params, fixed-seed `random_split` determinism, seed sensitivity, and non-registration on other modes.
  - [test_training_core.py](../h_jepa/tests/test_training_core.py) (`356L`) — H1/H2/H3 dual gradient flow, `sparse_level1_encode` temporal alignment, AntMaze `FusionEncoder` E2E backward, and Hydra config composition.
  - [test_resume_and_callbacks.py](../h_jepa/tests/test_resume_and_callbacks.py) (`190L`) — AntMaze fingerprint & guardrail checks, legacy backfill, mid-epoch resume efficiency merging, and `spawn` DataLoader pickling.
  - [test_probing_and_analysis.py](../h_jepa/tests/test_probing_and_analysis.py) (`198L`) — SADL `N/O/D/C` classification, `probe_deep`, and `_policy_stem_to_model` non-collision.
- **Verification:** Pruned low-value plotting/size smoke tests while strengthening core invariants and edge cases. `./.venv/bin/pytest h_jepa/tests -v` → **`49 passed in 19.25s`**; updated [README.md](../README.md) and Kaggle smoke notebooks to invoke `pytest h_jepa/tests -v`.

### 4. Audit Items Intentionally Left Unchanged (with Reasoning)
- **`probe_deep.py` `_ridge_alpha_sweep` (in-fold vs. nested alpha selection):** Left untouched so new `learned_quadtree` deep-probe outputs remain 1:1 comparable with all previously logged Push-T probe tables; scores are read as relative diagnostics across arms rather than held-out generalization bounds.
- **`SocaGazeGradNormCallback` pre/post-clip grad norm logging under `16-mixed`:** Diagnostic-only metric; all full Colab `L4` runs use `bf16-mixed` (no `GradScaler`), and training dynamics are unaffected.

### 5. Follow-Up (`2026-12-22`) — Strictly Self-Contained Per-Run Outputs via `run_paths.py`
- **Problem & reasoning:** Colab notebooks previously wrote dashboards, X-ray JSONs, split overlays, OOD curves, profiles, and diagnostics into a shared top-level `MyDrive/.../outputs/` folder, mixing artifacts across environments, arms, and seeds and complicating local per-run downloads.
- **Fix:** Added zero-dependency [run_paths.py](../h_jepa/scripts/run_paths.py) as the single source of truth for Drive paths and wired all 9 Colab notebooks to keep **every run 100% self-contained** inside `ckpts/<env>/<model>/seed<seed>/outputs/` (zero writes to top-level `outputs/`):
  - Train/eval artifacts (`*_train_dashboard.png`, `*_diagnostics_detail.png`, mode-scoped `profile_<env>_l4<arch_suffix>.*`, `xray_*.json`, `splits_*.png`, `*_gaze_heatmap.png`, `*_planning_breakdown.png`) write directly to `ckpts/<env>/<model>/seed<seed>/outputs/`.
  - FourRoom OOD sweeps write to `.../outputs/ood/`, and per-model diagnostics (`smoke_deep_*`, `deep_*`, `epoch_*`) write to `.../outputs/diagnostics/`. Verified ignored by `_find_existing_run_artifacts` / `validate_run_resume_state(resume_mode="fresh")`.
  - Only when `pusht_diagnostics.ipynb` aggregates multiple models together do `failures_s*.{json,csv}` and `diagnostics_summary_*.{md,json}` land in `ckpts/<env>/_diagnostics/` (for single-model runs they stay in `.../outputs/diagnostics/`). Eval/summary cells keep read-only legacy fallback via `resolve_existing_artifact`.

---

## 2026-12-20 — Kaggle `T4 x2` `sr_rope + attn_pool` Pilots: FourRoom Mini `92.0%` (`46/50`) & Push-T 10k `3 ep` `8.0%` (`4/50`)

### Run Configurations & Telemetry
Common: `seed=42`, `Kaggle T4 x2 DDP`, `16-mixed`, `bs=64×2=128`, `sync_batchnorm=true`, `resume_every_n_steps=0`; both arms explicitly set `level1.encoder.pos_mode=sr_rope` and `level1.encoder.readout_mode=attn_pool` in `hydra/.hydra/overrides.yaml` / `config.yaml`. Eval uses `pymunk==7.3.0` on the fixed 50 tasks.

1. **FourRoom mini `socaJEPA-96` (`sr_rope + attn_pool`)** (`fourroom_hjepa_l2_soca96_attn_pool_mini_test`, `5 × 7,150 = 35,750` steps): `data.dataset.total_transitions=1000000`, `trainer.max_epochs=5`, `loader.batch_size=64`, `loader.num_workers=2`, `trainer.devices=2`, `trainer.precision=16-mixed`, `trainer.sync_batchnorm=true`, `trainer.limit_val_batches=50`, `planning_eval.run_on_train_end=false`, `final_probing_decoding_eval.enabled=false`.
   - Telemetry: `5,361.8–5,467.8 s/epoch` (`7.49 h` total training), median step `713.4–724.5 ms`, max peak alloc/reserved `5.032 / 5.318 GB` (higher than the earlier `learned_quadtree + cls` mini: `598.6–605.3 ms`, `4.666 / 5.002 GB`, same hardware/budget/data).
2. **Push-T 10k `socaJEPA-96` (`sr_rope + attn_pool`)** (`pusht_hjepa_l2_soca96_attn_pool_pusht10k_test`, `Hanifanrn/pusht-10k`, `3 × 7,125 = 21,375` steps): same batch/device/precision/sync/val-cap overrides as above, `trainer.max_epochs=3`.
   - Telemetry: `10,288.7–10,376.2 s/epoch` (`8.59 h` total training), median step `744.4–755.6 ms`, max peak alloc/reserved `4.992 / 5.346 GB`.

### Empirical Results (preliminary pilot evidence)
1. **FourRoom mini `sr_rope + attn_pool` (`5 ep`, `50` fixed tasks):**
   - **Planning SR `92.0%` (`46/50`)**, mean steps-to-success `168.30`, eval `4,161.8 s` (`69.4 min`), solver `4,033.1 s` (`2,050` calls; L1 `947.0`, L2 `3,086.1`); failed tasks `[4, 9, 16, 18]`.
   - **X-ray (`2,430` frames):** `status="O"` (`erank(H)=30.27`, `erank(Z)=68.13`, `f_H=0.1954`, `cos_H=0.8055`, `cos_Z=0.0083`, `h3_ste_grad_norm=3.558e-5`); `xy` Ridge `0.9819 / 0.9765` (`pre/post`); `distractor0_xy` `-0.4231 / -1.8911`.
   - **Gaze:** `100.0% / 100.0%` agent recall (`live/goal`), top-8 mass `94.7% / 95.9%`, entropy `0.67 / 0.59`; **`distractor_split_rate = 3.66%`** (chance `1.56%`), `distractor_recall_any = 29.26%` — elevated vs. the earlier mini (`0.50%` / `4.0%`) and Stage-0 (`1.54%` / `12.3%`), despite the high SR.
   - Val curves epochs `0 → 4`: loss `1.322 → 1.004 → 0.865 → 0.855 → 0.849`, `erank(H) 16.11 → 18.60 → 21.74 → 25.70 → 26.60`, `erank(Z) 39.15 → 48.93 → 53.20 → 55.06 → 55.51`, `f_H 0.0220 → 0.0365 → 0.0860 → 0.1738 → 0.1966`.
   - **Caveat:** Same `T4 x2` hardware/precision/budget/data as the earlier `learned_quadtree + cls` mini (`80.0%`, `40/50`), but **both** `pos_mode` and readout mode differ; exact McNemar vs. `40/50` is `p = 0.146` (`b=3, c=9`), so this is not an isolated `attn_pool` gain. Still **not** comparable to Stage-0 L4 `90.0%` (`7 ep`, `bf16-mixed`, `sr_rope + cls`); platform/precision/epoch and readout differ.
2. **Push-T 10k `sr_rope + attn_pool` (`3 ep`, `50` fixed tasks):**
   - **Planning SR `8.0%` (`4/50`; successes `3, 15, 37, 41`)**, mean steps-to-success `75.75`, eval `3,417.1 s` (`56.95 min`), solver `3,357.9 s` (`850` calls; L1 `660.0`, L2 `2,697.8`). Exact McNemar vs. 3-ep `learned_quadtree + cls` (`16.0%`, `8/50`): `b=6, c=2`, **`p = 0.289`**.
   - **Failure geometry:** rotation bins `0–10°: 25.0% (1/4)`, `10–30°: 20.0% (1/5)`, `30–60°: 0.0% (0/8)`, `60–180°: 6.06% (2/33)`; rotation `r = -0.1437, p = 0.319`, Spearman `rho = -0.143, p = 0.322`, MW `p = 0.325`; block translation `r = -0.0531, p = 0.714`; agent displacement `r = 0.0451, p = 0.756`. The rotation correlation is non-significant with low SR in every bin (1/4, 1/5, 0/8, 2/33), so this is not evidence that orientation is solved.
   - **X-ray (`512` frames):** `status="O"` (`erank 32.98 / 55.33`, `f_H=0.1962`, `cos_H=0.8030`, `cos_Z=0.0089`, `h3=5.828e-4`); `agent_xy 0.959 / 0.964`, `block_xy 0.759 / 0.717`, `block_ori -0.847 / -1.016` (`pre/post`); gaze agent recall `100% / 100%`, top-8 mass `97.3% / 94.9%`, entropy `1.27 / 1.47`; block recall live exact `62.11%` / r1 `93.95%` (goal `100% / 100%`).
   - **Deep probe (`2,514` frames, `frameskip=1`):** `agent_xy` `cls_pre/cls_post/l2 = 0.961 / 0.968 / 0.940`; `block_xy = 0.803 / 0.726 / 0.686`; `block_ori = -0.116 (51.1°) / -0.182 (52.5°) / -0.243 (55.5°)`; `block_coarse_mean` (`pre/post/aligned/l2`) `= 0.630 / 0.612 / 0.491 / 0.551` (`20.6° / 22.2° / 27.2° / 24.9°`); `block_fine_mean = 0.235 / 0.206` (`37.7° / 37.4°`). Final-4 readout attention: agent `0.1690`, block `0.1407`, background `0.7390`, coarse `0.8473`, fine `0.1527` (no `[CLS]`: `cls_self = 0.0`). Split recall eval (`m=8`): agent `100%`, block exact `62.13%` / r1 `94.43%`.
   - **Interpretation:** `attn_pool` slightly improves spatial features vs. 3-ep `sr_rope + cls` (e.g., `block_xy cls_post 0.726` vs. `0.632`; `block_coarse_mean` `block_ori` `0.630` vs. `0.590`), but the pooled readout vector (`cls_pre/cls_post/l2`) still fails `block_ori`, readout attention puts *less* mass on the block (`14.1%` vs. `16.7%` `sr_rope + cls`), and 50-task SR is `8.0%` vs. `16.0%` for `learned_quadtree + cls` (`p = 0.289`). **50-task `sr_rope + cls` control (added `2026-12-20` below):** **`8.0%` (`4/50`)** — identical SR to `sr_rope + attn_pool` (`both_ok=2, both_fail=44, only_cls=2, only_attn=2, p = 1.000`), confirming `attn_pool` gives zero planning SR gain over `cls` on 3-ep `pusht-10k`.

### Key Takeaways & Next
- All three `2026-12-20` runs/evals are preliminary Kaggle `T4 x2` pilots and do not alter the main 19-run table or Stage-0 conclusions.
- **`attn_pool` did not close the `block_ori` readout gap at 3 epochs** (`21.4k` steps), and matched `sr_rope + cls` identically on 50-task planning SR (`8.0%` vs. `8.0%`, `p = 1.000`); `learned_quadtree + cls` (`16.0%`, `8/50`) is numerically `2×` higher on `0–30°` (`6/9` vs. `3/9`), though not yet statistically significant (`p = 0.289` vs. both `sr_rope` arms). All three 3-ep `pusht-10k` arms collapse on `60–180°` rotations (`0/33`, `1/33`, `2/33`).
- **Next:** The 50-task `sr_rope + cls` control is now complete (`eval_50`, `53.1 min`). Optional cheap follow-up: a matched FourRoom mini `sr_rope + cls` (`5 ep`, `1M`, ~7.5h) to isolate the `attn_pool` readout there. Keep Colab `L4` Push-T seeds `43/44` on hold until a readout/config closes `block_ori` without losing spatial sharpness (or test whether 3-ep `pusht-10k` is simply budget-limited before touching `L4`).

### Follow-Up Eval (Same Day) — Push-T 10k `sr_rope + cls` 50-Task Control (`eval_50`)
- **Artifact:** `outputs/kaggle/socaJEPA_pusht10k_soca96_sr_rope_cls_s42_eval50_20261220_061349/ckpts/pusht/pusht10k_soca96_sr_rope_cls_s42_eval50/seed42/eval_50/` (checkpoint `pusht_hjepa_l2_soca96_pusht10k_test_object.ckpt`, SHA-256 `d7146fc87e727a9bc99cc4d7a7ec9c65626d7b6d4b023f6be72ad344f9d383b6`; normalizer SHA-256 `6dce3afe551783797a2ad6cbf0b04c7dc4b9f80c80f9eb5aec678658231a3bbc`; eval trajs SHA-256 `588e8db4a6be13e41f00b83332906ac91bc6fda8e3e211a06c8a31431b0d0742`).
- **Environment:** `Kaggle Tesla T4` (`cuda_device_count=2`), `pymunk==7.3.0`, `torch 2.7.1+cu126`, git `f77346a9802cdb2e5d6ab545c1e8b5900aaddee4` (clean), `2026-12-20 05:20:37 UTC`.
- **Planning SR:** **`8.0%` (`4/50`; successes `22, 36, 37, 41`)**, `steps_to_success_success_only = 76.0`, `evaluation_time = 3,185.9 s` (`53.10 min`), solver `3,133.6 s` (`850` calls; L1 `544.0 s`, L2 `2,589.6 s`), `total_n_iters = 31,529`.
- **Failure geometry (`required_block_rotation_deg`):** `0–10°: 50.00% (2/4)`, `10–30°: 20.00% (1/5)`, `30–60°: 12.50% (1/8)`, `60–180°: 0.00% (0/33)`; `pearson r = -0.3943 (p = 0.0046)`, `spearman rho = -0.4010 (p = 0.0039)`, `MW p = 0.0053`, mean rotation success `17.64°` vs. fail `91.16°`.
- **Paired exact McNemar (all three 50-task 3-ep `pusht-10k` runs, `seed 42`):**
  - `sr_rope + cls` (`4/50`) vs. `sr_rope + attn_pool` (`4/50`): `both_ok=2, both_fail=44, only_cls=2, only_attn=2`, **`p = 1.0000`**.
  - `sr_rope + cls` (`4/50`) vs. `learned_quadtree + cls` (`8/50`): `both_ok=2, both_fail=40, only_sr_cls=2, only_lq=6`, **`p = 0.2891`**.
  - `sr_rope + attn_pool` (`4/50`) vs. `learned_quadtree + cls` (`8/50`): `both_ok=2, both_fail=40, only_attn=2, only_lq=6`, **`p = 0.2891`**.

---

## 2026-12-19 — `readout_mode = "attn_pool"` (`SR-RoPE` + RoPE-Free Spatial Readout) Implemented & Parallel Kaggle Notebooks Ready

### Design Choice & Implementation
1. **`SocaAttnPoolReadout` & `readout_mode` (`h_jepa/models/socajepa/vit.py`, `__init__.py`):**
   - Added `readout_mode: str = "cls"` (`"cls"` default | `"attn_pool"`), `readout_heads: int | None = None` (`heads * 2 = 6` for ViT-Tiny), and `readout_mlp_ratio: float = 2.0` to `SocaViT` (with `getattr(self, "readout_mode", "cls")` backward compatibility for legacy checkpoints).
   - Under `readout_mode="attn_pool"`, `cls_token` (and `cls_pos` under `learned_quadtree`) is removed (`None`), so the 12 SR-RoPE blocks process pure spatial tokens `(B, N_spatial, D)` with translation-equivariant `R(p_j - p_i)`.
   - After `self.norm`, `SocaAttnPoolReadout` applies a RoPE-free multi-head cross-attention readout with a strictly zero-initialized `query` (exact `MeanPool` over projected `V` at step `0`; fused `kv` linear guarantees non-zero `kv.weight.grad` on step `0` in DDP; no raw `mean` skip so distractors can be zeroed out), residual `MLP`, and `norm_out`, concatenated at index `0` to preserve `(B, 1 + N_spatial, D)`.
2. **Configs & Diagnostic Tooling:**
   - Exposed `readout_mode: cls` across all 8 base `socajepa` Hydra train YAMLs (inherited by `qta88`, `ste_only`, `idm_only`), enabling `level1.encoder.readout_mode=attn_pool`.
   - Updated `h_jepa/scripts/probe_deep.py` `_capture_cls_attention` to hook `base.attn_pool` (`layers = [12]`, `cls_self = 0.0`, `spatial_total = 1.0`) when `readout_mode == "attn_pool"`, avoiding shape mismatches when no `[CLS]` token enters `self.blocks`.
3. **Parallel Kaggle `T4 x2` Notebooks:**
   - Updated `notebooks/kaggle/test/pusht_10k_smoke_test.ipynb` (default `POS_MODE="sr_rope"`, `READOUT_MODE="attn_pool"`, `MAX_EPOCHS=3`, `NUM_EVAL=50`, `RESUME_EVERY_N_STEPS=0`, non-colliding `_ARCH_SUFFIX`, expanded `probe_deep` summary) and `notebooks/kaggle/test/fourroom_mini_smoke_test.ipynb` (default `POS_MODE="sr_rope"`, `READOUT_MODE="attn_pool"`, same `_ARCH_SUFFIX`) so Push-T 10k and FourRoom Mini can run in parallel.

---

## 2026-12-19 — Push-T 10k `socaJEPA-96` (`pos_mode="learned_quadtree"`, `3 ep`, Kaggle `T4 x2`): `xy` Unlocked, `block_ori` Still Missing in `[CLS]`

### Run Configuration & Telemetry
- **Arm:** `pusht_hjepa_l2_soca96_learned_quadtree_pusht10k_test` (`seed=42`, git `fbc4d47`), trained via `notebooks/kaggle/test/pusht_10k_smoke_test.ipynb` on **`Hanifanrn/pusht-10k`** (`3 × 7,125 = 21,375` steps; `~17.9%` of full 9-ep `119,628`-step budget, cosine LR decayed to `1.86e-10`).
- **Hardware (`Kaggle T4 x2 DDP`, `16-mixed`, `bs=64×2=128`, `sync_batchnorm=true`):** `10,035–10,250 s/epoch` (`510.65 min` / `8.51h` total training; `4.626 GB` max peak alloc / `5.014 GB` reserved); matched T4 profile (`bs=64`, `fp16`): `4.749 / 5.020 GB`, `417.49 ms/step`, `1.2311` L1 GFLOPs (vs. `Uniform-256`: `9.666 / 9.832 GB`, `610.25 ms`, `3.395` GFLOPs).
- **Eval (`pymunk==7.3.0`, `torch 2.7.1+cu126`, all 50 fixed Push-T tasks):** `59.45 min` (`eval_time = 3,512.6s`).

### Empirical Results
1. **50-Task Planning SR & Failure Geometry (`pymunk==7.3.0`):**
   - **Planning SR:** **`16.0%` (`8/50`)** (`steps_to_success = 76.75`).
   - **Rotation bins:** `0–10°: 50.0% (2/4)`, `10–30°: 80.0% (4/5)`, `30–60°: 12.5% (1/8)`, `60–180°: 3.03% (1/33)` — steep rotation failure (`pearson r = -0.5298, p = 7.6e-5`, `spearman rho = -0.5293, p = 7.7e-5`, `MW p = 0.000223`; mean success rotation `23.87°` vs. failure `96.98°`; block translation `r = -0.2775, p = 0.051`).
2. **SADL Health, Gaze Emergence & Split Recall:**
   - **Health (`512` frames, `xray.json`):** `status = "N"`, `erank(H) = 67.52`, `erank(Z) = 66.50`, `f_H = 0.6923`, `cos_H = 0.3051`, `cos_Z = 0.0101`, `h3_ste_grad_norm = 6.148e-5`. Training val losses decayed smoothly across epochs `0 → 2` (`validate/loss_epoch: 1.352 → 0.983 → 0.923`, `validate/pred_loss_level1_epoch: 0.0608 → 0.0369 → 0.0339`, `validate/gaze_kl_loss_level1_epoch: 0.384 → 0.319 → 0.313`).
   - **Gaze (`2,514` frames, `deep.json`):** `agent_recall` = **`100.0%` live & goal**; `block_recall` = **`48.4%` exact / `93.5%` r1** eval (`41.9%` / `93.8%` train full top-8; `40.1%` exploit top-6), goal (`512`f `xray.json`): `90.5%` exact / `100.0%` r1 (`gaze_entropy = 1.269 / 1.080`, `top8_mass = 94.7% / 95.5%`).
3. **Deep Zero-Training Ridge Probes (`2,514` val frames, `frameskip=1`, alpha-swept):**
   - **`agent_xy`:** `cls_pre = 0.940`, **`cls_post = 0.931`**, **`l2_embed = 0.919`** (vs. 9-ep `sr_rope`: `0.929 / 0.765 / 0.760`; `Uniform-256`: `0.894 / 0.711 / 0.812`). `token_mean_all` (`pre/post/l2`) = `0.940 / 0.939 / 0.927`; `block_coarse_mean` = `0.805 / 0.860 / 0.785`.
   - **`block_xy`:** `cls_pre = 0.798`, **`cls_post = 0.715`**, **`l2_embed = 0.571`** (huge jump vs. 9-ep `sr_rope` `0.765 / 0.191 / 0.324`, even above `Uniform-256` `0.830 / 0.574 / 0.564`). `block_coarse_mean` = **`0.865`** / `post = 0.815` / `l2 = 0.719`; `token_mean_all` = `0.736 / 0.740 / 0.720`.
   - **`block_ori` (and circ MAE°):** `cls_pre = 0.053 (46.8°)`, `cls_post = -0.104 (50.6°)`, `l2_embed = -0.166 (55.1°)`; `token_mean_all = -0.116 (52.2°) / post = -0.160 (51.5°) / l2 = -0.138 (50.9°)`; **`block_coarse_mean = 0.523 (24.0°) / post = 0.411 (28.3°) / aligned = 0.262 (35.5°) / l2 = 0.341 (32.0°)`**; `block_fine_mean = 0.172 (37.0°) / post = 0.118 (40.7°)`.
   - **Final-4 `[CLS]` Attention (`layers 8..11`, `r=0.25`):** `self = 0.0519`, `agent = 0.2621`, **`block = 0.3264`**, `background = 0.4459`, `overlap = 0.0864`, `coarse = 0.7986`, `fine = 0.1495`.

### Key Takeaways & Next Options
- **Removing SR-RoPE solved `[CLS]`/`L2` `xy` readout:** In just `21.4k` steps, `learned_quadtree` raised `cls_post` `block_xy` from `0.191 → 0.715` and `agent_xy` from `0.765 → 0.931`, beating both 9-ep `sr_rope` and official `Uniform-256`.
- **`block_ori` remains unresolved in `[CLS]` (`0.053` vs `0.523` in `block_coarse_mean`):** Part of the low overall `block_ori` (`token_mean_all = -0.116`, `erank(H) = 67.5`, `block_recall_exact = 48.4%`) reflects the short `21.4k`-step budget (`Uniform-64` Epoch 1 at `13.3k` steps similarly had `cls_pre = 0.011`, `l2_from_token_mean_all = -0.211`, before emerging at epochs 3–5). However, `[CLS]` still dropped `block_ori` from `0.523` (`block_coarse_mean`) to `0.053` despite placing `32.6%` attention on the block, and `block_coarse_mean` (`0.523`) also trailed `Uniform-64` Epoch 1 (`0.606`).
- **Next options before Colab `L4`:** (a) Run a matched `3`-ep `pusht-10k` `POS_MODE="sr_rope"` control (`NUM_EVAL=0`, ~8.5h) to isolate step-budget effects from `learned_quadtree` vs. `sr_rope`; **or** (b) prototype a post-norm RoPE-free spatial readout (`attn_pool` starting from `MeanPool`, keeping `SR-RoPE`'s `0.837` spatial geometry).

> **Follow-up (see `2026-12-18` batch below):** the matched `3`-ep `pusht-10k` `sr_rope` control (same hardware/precision/data, `pos_mode=sr_rope` confirmed from config/overrides) reaches `agent_xy` `cls_post 0.961` and `block_xy` `cls_post 0.631` (`l2_embed 0.663`), with similar `block` attention (`0.167`). So the `0.191 → 0.715` `block_xy` contrast against the 9-ep L4 `sr_rope` run is confounded by training data (`Hanifanrn/pusht-10k` vs. the L4 Push-T training data), precision, and epoch budget; both `3`-ep arms still fail `block_ori` in `[CLS]` (`cls_pre 0.053` vs. `-0.157`). `readout_mode="attn_pool"` is now implemented (`f378c53`) to test a RoPE-free spatial readout on the matched `sr_rope` setup.

---

## 2026-12-18 — Kaggle `T4 x2` Pilot Batch: FourRoom Mini `learned_quadtree` (`5 ep`, `80.0%`) & Push-T 10k `3 ep` Controls

> Companion to the `2026-12-19` entry above (`pusht_hjepa_l2_soca96_learned_quadtree_pusht10k_test`, `3 ep`, 50-task SR `16.0%`). This entry logs the other three local Kaggle `T4 x2` runs in `outputs/kaggle/`; every `pos_mode` below was verified from the run's `config.yaml` / `hydra/.hydra/overrides.yaml`.

### Run Configurations & Telemetry
Common: `seed=42`, `Kaggle T4 x2 DDP`, `16-mixed`, `bs=64×2=128`, `sync_batchnorm=true`, `resume_every_n_steps=0`; eval uses `pymunk==7.3.0`.

1. **FourRoom mini `socaJEPA-96` + `pos_mode=learned_quadtree`** (`fourroom_hjepa_l2_soca96_learned_quadtree_mini_test`, git `fbc4d47`, ckpt sha `d97f61f8…`): `data.dataset.total_transitions=1000000`, `5 × 7,150 = 35,750` steps; `5,062.6–5,135.7 s/epoch` (`7.07 h` total training), median step `598.6–605.3 ms`, max peak alloc/reserved `4.666 / 5.002 GB`; T4 profile (`fp16 bs=64`): `397.46 ms`, `4.666 / 4.936 GB`, `16.831M` params, `1.2311` L1 GFLOPs.
2. **Push-T 10k `socaJEPA-96` + `pos_mode=sr_rope`** (`pusht_hjepa_l2_soca96_pusht10k_test`, git `c7feecc`, ckpt sha `d7146fc8…`; **not** `learned_quadtree`): `3 × 7,125 = 21,375` steps; `10,062.0–10,229.1 s/epoch` (`8.45 h` total), median step `1,060.9–1,270.0 ms`, max peak alloc/reserved `4.981 / 5.344 GB`; T4 profile `417.49 ms`, `4.749 / 5.020 GB`, `1.2311` L1 GFLOPs. `overrides.yaml` explicitly contains `level1.encoder.pos_mode=sr_rope`.
3. **Push-T 10k `Uniform-64` + `pos_mode=learned_quadtree`** (`pusht_hjepa_l2_uniform64_learned_quadtree_pusht10k_test`, git `c7feecc`, ckpt sha `8c4117cd…`): `3 × 7,125 = 21,375` steps; `9,658.6–9,909.3 s/epoch` (`8.18 h` total), median step `1,193.0–1,249.1 ms`, max peak alloc/reserved `3.434 / 3.658 GB`.

### Empirical Results (preliminary smoke/pilot evidence)
1. **FourRoom mini (`5 ep`, `learned_quadtree`, `50` fixed tasks):** planning SR **`80.0%` (`40/50`)**, mean steps-to-success `168.925`, eval `4,760.4 s` (`79.3 min`), solver `4,629.1 s` (`2,050` calls; L1 `1,027.1`, L2 `3,602.0`); failed tasks `[1, 10, 14, 15, 16, 19, 23, 36, 43, 49]`. X-ray (`2,430` frames): `status="O"` (`erank(H)=55.96`, `erank(Z)=82.42`, `f_H=0.1295`, `cos_H=0.8707`, `cos_Z=0.00583`, `h3_ste_grad_norm=3.336e-6`); `xy` Ridge `0.9883 / 0.9842`, `distractor0_xy` `-0.7885 / -1.0466`; gaze `100.0% / 100.0%` agent recall, top8 mass `94.7% / 96.0%`, entropy `0.635 / 0.571`, distractor split `0.50%` (chance `1.56%`), distractor recall any `4.03%`. Val curves epochs `0 → 4`: loss `1.273 → 1.029 → 0.837 → 0.819 → 0.811`, `erank(H) 40.93 → 44.81 → 46.88 → 48.04 → 48.28`, `erank(Z) 51.96 → 60.01 → 63.76 → 65.31 → 65.73`, `f_H 0.0185 → 0.0396 → 0.0743 → 0.1125 → 0.1278`.
2. **Push-T 10k `3 ep` arms — smoke evals only (`5` tasks, tasks `0–4`; not meaningful SR):** `socaJEPA-96` (`sr_rope`): `1/5` (`20.0%`), mean steps `74.0`, eval `311.9 s`, solver `305.3 s` (`85` calls; L1 `57.2`, L2 `248.2`). `Uniform-64` (`learned_quadtree`): `0/5` (`0.0%`), eval `352.2 s`, solver `346.7 s` (`85` calls; L1 `69.5`, L2 `277.2`).
3. **Push-T `3 ep` X-ray (`512` frames) & deep probes (`2,514` val frames, `frameskip=1`):**
   - `socaJEPA-96` (`sr_rope`): `status="O"` (`erank 57.14 / 68.17`, `f_H=0.2580`, `cos_H=0.7412`, `cos_Z=0.00959`, `h3=8.936e-5`); xray `agent_xy 0.9568/0.9444`, `block_xy 0.7129/0.5827`, `block_ori -0.8543/-0.9959`. Deep: `agent_xy` `cls_pre/cls_post/l2 = 0.969/0.961/0.945`; `block_xy` `0.752/0.631/0.663`; `block_ori` `cls_pre=-0.157 (52.9°)`, `cls_post=-0.200 (54.0°)`, `block_coarse_mean=0.590 (21.8°) / post 0.556 (23.3°) / l2 0.534 (23.7°)`, `l2_embed=-0.234 (55.2°)`; gaze block recall live `62.5%` exact / `95.5%` r1 (goal `80.95% / 100%`).
   - `Uniform-64` (`learned_quadtree`): `status="O"` (`erank 69.87 / 65.24`, `f_H=0.0270`, `cos_H=0.9728`, `cos_Z=0.0122`; gaze/H3 `n/a`); xray `agent_xy 0.8968/0.8475`, `block_xy 0.6483/0.6965`, `block_ori -0.8583/-0.9433`. Deep: `agent_xy` `cls_pre/cls_post/l2 = 0.930/0.865/0.764`; `block_xy` `0.739/0.700/0.624`; `block_ori` `cls_pre=-0.047 (50.4°)`, `cls_post=-0.246 (55.1°)`, `block_coarse_mean=0.311 (34.6°) / post 0.214 (38.8°) / l2 0.218 (32.7°)`, `l2_embed=-0.392 (58.8°)`.

### Key Takeaways & Caveats
- **Do not read the FourRoom mini `80.0%` as a `learned_quadtree` win or regression vs. Stage-0 `90.0%`:** the mini run differs in budget (`5` vs. `7` ep), platform/precision (`T4 x2 16-mixed` vs. `L4 bf16-mixed`), **and** `pos_mode` (`learned_quadtree` vs. `sr_rope`). It does verify the end-to-end pipeline and gaze lock-on (`100%` agent recall, `0.50%` distractor split) at `1M` transitions; `status="O"` vs. Stage-0 `status="N"` also tracks the shorter schedule.
- **The Push-T `soca96` arm without `learned_quadtree` in its directory name ran `sr_rope`:** config/overrides confirm it is the 3-ep `SR-RoPE` control (originally 5-task smoke `1/5`; subsequently evaluated on all 50 tasks on `2026-12-20` at **`8.0%`, `4/50`**, see top entry), alongside `Uniform-64+learned_quadtree` (`0/5`). The 50-task `16.0%` (`8/50`) result belongs to `socaJEPA-96+learned_quadtree` (logged `2026-12-19` above).
- **Next:** `readout_mode="attn_pool"` was added in `f378c53` (after this batch); both Kaggle notebooks now default to `POS_MODE="sr_rope"` + `READOUT_MODE="attn_pool"` for parallel Push-T 10k & FourRoom mini runs. Hold Colab `L4` Push-T seeds `43/44` until a pooled readout or config closes the `block_ori` gap. *(Update `2026-12-20`: the 50-task `sr_rope + cls` control is now complete at `8.0%` (`4/50`), matching `sr_rope + attn_pool` `8.0%` (`4/50`, `p = 1.000`).)*

---

## 2026-12-18 — `pos_mode = "learned_quadtree"` in `SocaViT` & Kaggle `pusht-10k` Pilot Prep

### Design Choice & Implementation
1. **Factorized Learned Positional Embeddings (`h_jepa/models/socajepa/vit.py`):**
   - Added a `pos_mode` switch (`"sr_rope"` default | `"learned_quadtree"`) to `SocaViT` (`SocaAttention` and `SocaBlock` accept `rope: RoPE | None = None`).
   - Under `pos_mode="learned_quadtree"`, both 2D SR-RoPE and `GeomPosMLP` are disabled (`None`), isolating positional encoding as the clean delta from upstream `HFViT`. Spatial and `[CLS]` tokens receive factorized additive learned parameters (`trunc_normal_(std=0.02)`): `cls_pos` `(1, 1, D)`, `coarse_pos` `(1, 64, D)`, `quadrant_pos` `(1, 1, 4, D)` in row-major `(TL, TR, BL, BR)` child order matching `QuadTreeTokenizer`, and `scale_embed` `(2, D)` (`(1, D)` and `quadrant_pos=None` under `uniform_64` so DDP never sees unused parameters).
   - Preserved bit-for-bit RNG/state-dict parity for default `pos_mode="sr_rope"` and legacy unpickled checkpoints (`getattr(self, "pos_mode", "sr_rope")`).
2. **Configs & Diagnostic Tooling:**
   - Exposed `pos_mode: sr_rope` in all 8 base `socajepa` Hydra train YAMLs (inherited by `qta88`, `ste_only`, `idm_only`), enabling CLI override `level1.encoder.pos_mode=learned_quadtree`.
   - Guarded `apply_2d_rope` with `if rope is not None:` inside `h_jepa/scripts/probe_deep.py`'s `_capture_cls_attention` hook so `--cls-attn` works on `learned_quadtree` checkpoints.
3. **Kaggle `T4 x2` Single-Arm Pilot (`Hanifanrn/pusht-10k`):**
   - Updated `notebooks/kaggle/test/pusht_10k_smoke_test.ipynb` (1 arm per session) to default `POS_MODE="learned_quadtree"` (no RoPE, learned pos; toggle `"sr_rope"` for the original with RoPE) and `RUN_DEEP_PROBE=True` (`probe_deep.py --frameskip 1 --cls-attn --skip-nonlinear`).
   - Observed `Hanifanrn/pusht-10k` is 10k episodes (`7,125` steps/epoch at `bs=128`, ~2.5h/epoch on Kaggle `T4 x2` at `~0.8 it/s`), so `MAX_EPOCHS=2` runs in ~5h per arm inside Kaggle's 12h limit.

### Pre-Flight Verification & Next
- Pre-flight CPU checks added to `h_jepa/tests/test_socajepa.py`: **61/61 passed** (`sr_rope` bit-for-bit & legacy checkpoint compatibility, shapes & zero unused DDP params across `quadtree_b`/`quadtree_a`/`random_split`/`uniform_64`, quadrant corner alignment, gradient checkpointing, Hydra + H-JEPA E2E backward flow, and `probe_deep --cls-attn`).
- **Next:** Finish the 2-epoch `POS_MODE="learned_quadtree"` run in `pusht_10k_smoke_test.ipynb` (~5h on Kaggle `T4 x2`, plus optional matched 2-epoch `POS_MODE="sr_rope"` baseline), then inspect `probe_deep` (`[CLS]` vs `block_coarse_mean` on `block_ori` and `agent_xy`) before running FourRoom checks or Colab `L4` Push-T (`learned_quadtree` vs RoPE-free `attn_pool`).

---

## 2026-12-17 — Push-T `socaJEPA-96` & `Uniform-64` (`seed 42`, `L4`), `pymunk 7.3.0` Calibration & `block_ori` Gap

### Empirical Results (Colab `L4`, `bf16-mixed`, `bs=128`, `seed 42`)
1. **`pymunk==7.3.0` Pin & Eval Directory Note:**
   - Under `pymunk==7.3.0` (commit `71e638f`), official `Uniform-256` (`pusht_hjepa_l2_object.ckpt`, saved in `soca96/seed42/eval_l2_pymunk730` due to swapped `output.dir`) jumped from `34.0%` → **`48.0%` (`24/50`)** (matching upstream `45.3 ± 1.3%`), while `socaJEPA-96` (`pusht_hjepa_l2_soca96_object.ckpt`, saved in `pusht_hjepa_l2/seed42/eval_l2_pymunk730`) jumped from `28.0%` → **`34.0%` (`17/50`)**.
2. **Push-T `socaJEPA-96` (`9` ep, `119,628` steps) & `Uniform-64` (`9` ep):**
   - **`socaJEPA-96`:** **`34.0%` (`17/50`, `pymunk 7.3.0`)** (`28.0%` pre-pin), `status = "N"` (`erank(H)=88.96`, `erank(Z)=92.79`, `f_H=0.7647`), `h3_ste_grad_norm = 5.343e-4`. Gaze lock-on succeeded on **both** entities: **`100.0%` live/goal agent recall** and **`70.7%` exact / `95.9%` r1 live (`100.0%` goal) T-block recall**.
   - **`Uniform-64`:** **`32.0%` (`16/50`, `pymunk 7.3.0`)** (`24.0%` pre-pin `eval_l2`), `status = "N"` (`erank(H)=88.54`, `erank(Z)=91.04`, `f_H=0.7585`).
   - **Diagnosed `block_ori` Gap (`xray_pusht_*`):** `socaJEPA-96` beats `Uniform-256` on `agent_xy` Ridge $R^2$ (`0.907 / 0.747` vs. `0.875 / 0.719`), **but** `block_ori` Ridge $R^2$ is `0.071 (pre) / -1.275 (post)` vs. `Uniform-256`'s `0.860 / 0.353` (`Uniform-64` is `0.295 / -0.449`).
3. **Deep Push-T Diagnostics (`diagnostics_pusht/diagnostics_summary_s42.md`, `2,514` frames at `frameskip=1` + 50-task failure correlation):**
   - **Major bottleneck found (`[CLS]` pooling; mixed with global dilution/projector loss, not missing spatial features):** Spatial tokens inside `socaJEPA-96` encode `block_ori` strongly when pooled near the block (`block_coarse_mean` Ridge $R^2 = \mathbf{0.837}$, MLP $= \mathbf{0.866}$, kNN $= 0.776$), **but `[CLS]` drops it** (`cls_pre = 0.328` → `cls_post = 0.077` → `l2_embed = -0.299`). Global pooled tokens recover only part of the signal (`token_mean_all` Ridge $= \mathbf{0.670}$, MLP $= 0.622$, kNN $= 0.273$; `token_mean_coarse` $= 0.668$), well below oracle block-region pooling (`0.837`) and official `Uniform-256` (`cls_pre = 0.874`, `token_mean_all = 0.840`, `cls_post = 0.602`, `l2_embed = 0.404`). So plain `MeanPool` is expected to help but not close the gap; selective (gaze/attention) pooling plus checking what survives the projector is needed. `soca96` also fails specifically on large-rotation tasks (`75.0%` at `0–10°` → `15.15%` at `60–180°`, `r = -0.479, p = 0.0004`, vs. `Uniform-256` `r = -0.182, p = 0.205`), using pre-pin `eval_l2` metrics.
   - **Diagnostic gaps (resolved by follow-up below; pinned failure numbers in §Follow-up):** (a) `Uniform-64` deep probe + epoch sweep added; (b) `failures_s42_pinned.json` recomputed on `eval_l2_pymunk730` via `--resolve-by-policy`; (c) swapped eval dirs resolved by `eval_config.yaml` `policy:` stem mapping.
4. **Next:** Hold Push-T seeds `43/44` until the pooling bottleneck is resolved. Follow-up zero-training probes are complete (below); decision gate passes on pooled post-projector `block_ori` (`0.795`), so prototype a gaze/attention-pooled readout on the cheap Kaggle 10k smoke test (and recheck FourRoom gates). If the pooled readout does not translate into planning SR, Cube seed `42` becomes valuable to test whether the orientation gap is systemic.

### Follow-up Zero-Training Diagnostics (Pinned Eval, 2026-12-17)

- **Tooling added:** `probe_deep.py` now emits post-projector pooled features (`token_mean_all_post`, `token_mean_coarse_post`, `block_coarse_mean_post`, `block_fine_mean_post`), stat-aligned projector features (`*_post_aligned` matched per-channel mean/std across the val set to `cls_pre`), L2-from-pooled features (`l2_from_token_mean_all`, `l2_from_block_coarse_mean`), and optional `--cls-attn` final-4 `[CLS]` attention-mass breakdown + live eval-vs-train split recall; all legacy JSON keys preserved. `analyze_pusht_failures.py` adds `--eval-subdir` (default `eval_l2`) and `--resolve-by-policy` reading `eval_config.yaml` `policy:` stems and recording `policy`, `policy_stem`, `resolved_by_policy`, `metrics_path`. `pusht_diagnostics.ipynb` exposes `EVAL_SUBDIR = "eval_l2_pymunk730"` and passes the new flags. Unit tests added in `h_jepa/tests/test_socajepa.py` (`54 passed`).
- **Artifacts:** pinned deep probes for all three final checkpoints (`deep_*_s42.json`), Uniform-64 epoch sweep (`epoch_pusht_hjepa_l2_uniform64_s42_ep{1,3,5,7,9}.json`), and pinned policy-resolved failure analysis (`failures_s42_pinned.json`), under ignored `outputs/colab/pusht/diagnostics_pusht/pinned/`.

All deep-probe numbers below are zero-training read-only probes on the saved seed-42 checkpoints over the full val set (`2,514` frames, `21` episodes, `frameskip=1`; GroupKFold-5 episode-disjoint; Ridge alpha sweep `[0.01 … 1000]` with best-R² reporting). `Uniform-256` is the official HF checkpoint; `socaJEPA-96` and `Uniform-64` are the scratch-trained L4 runs. Failure analysis uses the pinned `eval_l2_pymunk730` metrics (`pymunk==7.3.0`) with model-to-directory resolution via `eval_config.yaml` `policy:` stems (`--eval-subdir eval_l2_pymunk730 --resolve-by-policy`). *(In the saved `outputs/colab/pusht/` folders, `pusht_hjepa_l2_soca96/seed42/eval_l2_pymunk730` holds the `Uniform-256` `48.0%` run and `pusht_hjepa_l2/seed42/eval_l2_pymunk730` holds the `socaJEPA-96` `34.0%` run per each `eval_config.yaml`'s `policy:` field.)*

#### Pinned Planning SR & Failure Geometry (`pymunk==7.3.0`, 50 fixed tasks)

| Arm | Planning SR | Policy stem (`policy:` in eval config) | Rotation `0–10°` | `10–30°` | `30–60°` | `60–180°` | Rotation Pearson `r` (`p`) | Rotation Spearman `ρ` (`p`) | Rotation MW `p` | Block-translation `r` (`p`) | Block-translation MW `p` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Uniform-256`** *(official)* | **`48.0%` (`24/50`)** | `pusht_hjepa_l2_object` | `25.0%` (`1/4`) | `60.0%` (`3/5`) | `62.5%` (`5/8`) | `45.45%` (`15/33`) | `-0.0304` (`0.8339`) | `-0.0222` (`0.8784`) | `0.8842` | `-0.2378` (`0.0964`) | `0.1710` |
| **`socaJEPA-96`** | **`34.0%` (`17/50`)** | `pusht_hjepa_l2_soca96_object` | `75.0%` (`3/4`) | `80.0%` (`4/5`) | `37.5%` (`3/8`) | `21.21%` (`7/33`) | **`-0.4337` (`0.0017`)** | **`-0.4520` (`0.0010`)** | **`0.0016`** | **`-0.3905` (`0.0051`)** | **`0.0065`** |
| **`Uniform-64`** | **`32.0%` (`16/50`)** | `pusht_hjepa_l2_uniform64_object` | `50.0%` (`2/4`) | `80.0%` (`4/5`) | `62.5%` (`5/8`) | `15.15%` (`5/33`) | **`-0.4578` (`0.0008`)** | **`-0.4472` (`0.0011`)** | **`0.0018`** | **`-0.3240` (`0.0217`)** | **`0.0234`** |

- **Correlations under pinned eval:** Under `pymunk 7.3.0`, both scratch-trained arms retain a strong negative dependence on required T-block rotation and block translation, while `Uniform-256` shows no statistically significant geometry dependence. Under `pymunk 7.3.0`, `socaJEPA-96` (`34.0%`) is essentially tied with `Uniform-64` (`32.0%`, `+1` task) and trails `Uniform-256` (`48.0%`) by `14.0%`; the baseline gap was a contact-dynamics artifact of unpinned `pymunk 7.4.0`.
- **Discordant-task geometry (`only-A success` vs `only-B success`, mean required rotation° / block translation):**
  - `Uniform-256` vs `socaJEPA-96`: both success `13`, both fail `22`, only `Uniform-256` `11` (`110.35°` / `88.07`), only `socaJEPA-96` `4` (`33.93°` / `49.37`).
  - `Uniform-256` vs `Uniform-64`: both success `10`, both fail `20`, only `Uniform-256` `14` (`109.42°` / `90.79`), only `Uniform-64` `6` (`57.99°` / `83.82`).
  - `socaJEPA-96` vs `Uniform-64`: both success `10`, both fail `27`, only `socaJEPA-96` `7` (`80.24°` / `72.13`), only `Uniform-64` `6` (`75.98°` / `84.69`).

#### Ridge Probing $R^2$ — All Pooled / Projector / Aligned / L2 Features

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

#### Nonlinear Probes — kNN (`k=5/15/50` best) / MLP (best)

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

#### Final-4-Layer `[CLS]` Attention Mass Breakdown (`radius = 0.25`, `2,514` frames)

Layers are `[8, 9, 10, 11]` on all three encoders. `overlap` = tokens within radius of both agent and block; `spatial_total = 1 - cls_self`.

| Arm | self | agent | block | background | overlap | spatial | coarse | fine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform-256 | 0.0090 | 0.2219 | 0.2349 | 0.5906 | 0.0564 | 0.9910 | — | — |
| socaJEPA-96 | 0.0202 | 0.2070 | 0.2471 | 0.5927 | 0.0671 | 0.9798 | 0.8374 | 0.1424 |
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

- `[CLS]` attention is **not block-starved**: block-attending mass is `0.235` (Uniform-256), `0.247` (socaJEPA-96), `0.257` (Uniform-64), with agent mass `0.222` / `0.207` / `0.181` and ~`0.59` on background. `socaJEPA-96` routes `83.7%` of spatial attention to coarse tokens and `14.2%` to fine tokens.

#### Split/Gaze Recall: Eval Mode (`m=8, m_rand=0`) vs Train Mode (`m_exploit=6, m_rand=2`)

Live `socaJEPA-96` split recall on `2,514` val frames (`quadtree_b`, `num_splits=8`, `num_rand_splits=2`; only the split tokenizer toggled between modes, model remained in eval):

| Mode / subset | Agent exact | Agent r1 | Block exact | Block r1 |
| :--- | :---: | :---: | :---: | :---: |
| Eval (`m_exploit=8, m_rand=0`) | `1.0000` | `1.0000` | **`0.7080`** | **`0.9654`** |
| Train, exploit-only top-6 | `1.0000` | `1.0000` | `0.5708` | `0.9344` |
| Train, full top-8 (`6 exploit + 2 rand`) | `1.0000` | `1.0000` | `0.5863` | `0.9519` |

- The 2 random splits in train mode **lower** live block recall (`0.708 → 0.586` exact, `0.965 → 0.952` r1), so the split-flicker hypothesis is weakened: eval-mode gaze already locks onto the block well, and training-time random splits slightly dilute recall. `Uniform-64` and `Uniform-256` have no split tokenizer (`split_recall = null`).

#### Uniform-64 Epoch Sweep (`epochs 1/3/5/7/9`, `frameskip=5`, `512` frames / `21` episodes, `--skip-nonlinear`)

| Epoch | Frames | `agent_xy` `cls_pre` | `block_xy` `cls_pre` / `cls_post` | `block_xy` `block_coarse_mean` | `block_ori` `cls_pre` / `cls_post` | `block_ori` `block_coarse_mean` pre / post / aligned | `block_ori` `l2_embed` | `block_ori` `l2_from_token_mean_all` / `l2_from_block_coarse_mean` | `cls_post` circ MAE° |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 512 | 0.968 | 0.798 / 0.540 | 0.286 | 0.011 / -0.070 | 0.606 / 0.550 / 0.520 | -0.138 | -0.211 / 0.468 | 52.9 |
| 3 | 512 | 0.952 | 0.771 / 0.462 | 0.358 | 0.147 / 0.020 | 0.695 / 0.627 / 0.617 | -0.099 | 0.198 / 0.482 | 49.4 |
| 5 | 512 | 0.947 | 0.817 / 0.469 | 0.280 | 0.410 / 0.110 | 0.780 / 0.684 / 0.660 | -0.053 | 0.552 / 0.583 | 45.4 |
| 7 | 512 | 0.931 | 0.813 / 0.472 | 0.255 | 0.459 / 0.189 | 0.783 / 0.701 / 0.686 | 0.010 | 0.593 / 0.560 | 43.0 |
| 9 | 512 | 0.925 | 0.807 / 0.481 | 0.254 | 0.468 / 0.198 | 0.782 / 0.694 / 0.680 | 0.025 | 0.582 / 0.521 | 42.6 |

- `Uniform-64` develops block-region orientation late (`block_coarse_mean` `0.606 → 0.782` pre-projector; `0.550 → 0.694` post; `0.520 → 0.680` aligned), while `[CLS]`/`l2_embed` remain weak. `socaJEPA-96`'s previously recorded sweep (`epoch_pusht_hjepa_l2_soca96_s42_ep*.json`) showed `block_fine_mean` `block_ori` `0.234 → 0.481 → 0.470` while `cls_post` (`-1.05 → -1.27`) and `l2_embed` (`-0.223 → -0.103`) never picked it up.

#### Decision-Gate Interpretation

- **The projector does NOT destroy pooled block-region orientation.** `socaJEPA-96` `block_coarse_mean_post` `block_ori` R² = **`0.795`** (stat-aligned `0.773`), and feeding that pooled vector through Level-2 gives `l2_from_block_coarse_mean` = **`0.732`** — both above the `0.65` gate, with circular MAE `13.1°` / `15.5°`. `Uniform-64` gives `0.723` / `0.710` / `0.531`, and `Uniform-256`'s pooled features retain `0.751–0.802`. So the failure is specifically **`[CLS]`-only aggregation for the planning embedding**, not missing spatial features or a projector that erases orientation.
- **Yet global mean pooling is not enough:** `token_mean_all_post` `block_ori` is only `0.660` (`soca96`), `0.621` (`Uniform-64`), `0.751` (`Uniform-256`), and `l2_from_token_mean_all` is `0.598` / `0.608` / `0.596` — below `block_coarse_mean_post` (`0.795`) and below `Uniform-256`'s `[CLS]` (`0.874`). Plain `MeanPool` is expected to help but not close the gap.
- **Attention is already placed on the block** (`0.247` final-4 `[CLS]` mass vs `0.207` agent), and split-flicker is not the primary cause. **Next action according to the gate:** prototype a **gaze/attention-pooled readout** (or block-coarse pooled readout) on the cheap Kaggle 10k smoke test and recheck FourRoom gates; hold Push-T seeds `43/44` until a pooled readout closes the `block_ori` planning gap. If the pooled readout does not translate into planning SR, Cube seed `42` becomes valuable to test whether the orientation gap is systemic across pixel-contact domains.

- **Updated decision-gate next step:** pooled post-projector `block_ori` stays high (`socaJEPA-96 block_coarse_mean_post = 0.795`, aligned `0.773`, `l2_from_block_coarse_mean = 0.732` > `0.65` gate), so the projector does not destroy block-region pooled orientation; the bottleneck is `[CLS]`-only aggregation. Prototype a gaze/attention-pooled readout on the cheap Kaggle 10k smoke test (and recheck FourRoom gates); hold Push-T seeds `43/44` until that resolves the planning gap. Absence of split-flicker (`train full top-8 block exact 0.586` vs eval `0.708`) and adequate `[CLS]` block attention mass (`0.247`) rule out those hypotheses.
---

## 2026-12-17 — Push-T Stage-1 Seed `42` (`socaJEPA-96` & `Uniform-64`): Negative SR & Block-Pose Probe Flag

### Runs Completed (`Colab L4`, `bf16-mixed`, `bs=128`, `9 epochs`)
- **`pusht_hjepa_l2_soca96` (`seed 42`)** and **`pusht_hjepa_l2_uniform64` (`seed 42`)** both finished `9 × 13,292 = 119,628` steps, saved epoch `1–9` + final `*_object.ckpt`, and produced all 50 eval chunk JSONs. Eval configs are identical to the official `pusht_hjepa_l2` run except for the checkpoint `policy` path.
- Both new runs auto-resumed mid-epoch from `lightning_resume/last.ckpt` with Lightning's “checkpoint ended before the epoch ended and your dataloader is not resumable” warning. `train_efficiency.json` was overwritten on resume (only epochs 5–8 remain, epoch 5 `epoch_sec = 0`); full epoch times are stitched from notebook outputs and resumed logs.

### Empirical Results (`seed 42`, same 50 fixed tasks)
| Arm | Planning SR | Successes | Mean Steps-to-Success | Eval Time | L1 / L2 Solver Compute | Profile VRAM Alloc / Res | Train Median Step |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Uniform-256` *(Official HF, eval-only)* | **`34.0%`** | `17/50` | `74.12` | `2,109.0 s` | `603.8 / 1,458.6 s` | `19.037 / 19.416 GB` | `881.1 ms` *(profile)* |
| **`socaJEPA-96`** | **`28.0%`** | `14/50` | `76.07` | `2,138.6 s` | `574.7 / 1,512.2 s` | **`9.232 / 9.695 GB`** | **`625.6 ms`** *(profile; `676.0 ms` train median)* |
| `Uniform-64` | **`24.0%`** | `12/50` | `76.92` | `2,298.1 s` | `664.9 / 1,579.4 s` | **`6.381 / 6.814 GB`** | **`377.1 ms`** *(profile; `419.4 ms` train median)* |

- **Headline:** Push-T seed 42 is a **negative result for `socaJEPA-96` vs local official `Uniform-256`** (`28.0%` vs `34.0%`, −6 pp), though `socaJEPA-96` beats `Uniform-64` by +4 pp. All pairwise differences are statistically indistinguishable on 50 paired tasks (exact McNemar: `Uniform-256` vs `socaJEPA-96` `p = 0.607`; `Uniform-256` vs `Uniform-64` `p = 0.267`; `socaJEPA-96` vs `Uniform-64` `p = 0.754`).
- **Efficiency:** `socaJEPA-96` still cuts L4 profile peak VRAM by ~52% (`9.23` vs `19.04 GB`), runs ~1.41× faster by profile step (`625.6` vs `881.1 ms`), and uses `1.231` vs `3.395` L1 GFLOPs (`2.76×` fewer). Planner solver totals are not clean speed metrics because total optimizer iterations differ (`31,741` / `31,326` / `32,448`).
- **Baseline gap audit:** local official `Uniform-256` `34.0%` vs paper `45.3 ± 1.3%` was checked against the official artifacts. The 50-task payload checksum matches HF (`588e8db4...`), checkpoint/normalizer SHA-256 match HF, and eval config/code paths match upstream. However, paper `45.3%` predates upstream's post-paper `predictor_context=train` config (fresh 3-seed context-1 `39.3%` → context-train `44.0%`), and upstream leaves `pymunk` unpinned: the Dec-15 Colab venv likely resolved `7.4.0` (Munk2D `2.4.1`) instead of paper-era `7.3.0` (Munk2D `2.0.1`), altering Push-T contact dynamics; notebook torch was also `2.7.1+cu126` vs upstream README `cu128`.
- **Eval environment pin & provenance:** pinned `pymunk==7.3.0` in `pyproject.toml`; `pusht_eval.ipynb` / `pusht_diagnostics.ipynb` now install `torch 2.7.1+cu128` and assert `pymunk==7.3.0`; `planning_eval.py` writes `eval_environment.json` with package versions, GPU info, and checkpoint/normalizer/eval-payload SHA-256 fingerprints. `pusht_eval.ipynb` defaults to re-validating official `Uniform-256` seed `42` into fresh `eval_l2_pymunk730` so old `eval_l2/chunks` are not reused.

### X-Ray / Diagnostics
- **Health (all `"N"`):** `socaJEPA-96` `erank(H)/erank(Z) = 88.96/92.79`, `f_H = 0.7647`, `cos_Z = 0.0095`; `Uniform-64` `88.54/91.04`, `0.7585`, `0.0094`; official `81.27/88.29`, `0.7305`, `0.0124`.
- **Ridge $R^2$ (`pre H` / `post Z1`, `512` val frames):**
  - `socaJEPA-96`: `agent_xy 0.907/0.747`, **`block_xy 0.729/0.141`**, **`block_ori 0.071/-1.275`**.
  - `Uniform-64`: `agent_xy 0.920/0.837`, `block_xy 0.764/0.463`, `block_ori 0.295/-0.449`.
  - `Uniform-256`: `agent_xy 0.875/0.719`, `block_xy 0.835/0.580`, `block_ori 0.860/0.353`.
- **Flag:** block-pose probing collapses after the projector on both new arms, worst on `socaJEPA-96` (`block_ori` post `-1.275`; `block_xy` post `0.141`), while agent pose stays healthy. Pre-projector `block_ori` is already weak for both scratch-trained SocaViT arms (`0.071` / `0.295`) versus official (`0.860`). Ridge $R^2$ is scale-invariant, so negative values reflect genuine out-of-episode prediction failure, not a variance artifact.
- **Not an optimization or gaze failure:** training losses/health are healthy, `h3_ste_grad_norm = 5.343e-4` is finite/nonzero, and `socaJEPA-96` gaze recalls agent `100%` live/goal and block live exact `70.7%` / r1 `95.9%`, goal exact `100%` / r1 `100%` (`top8_mass` `97.9%` / `95.7%`, entropy `1.30` / `1.39`). The failure is decodable block pose in CLS/projector, not missing attention.
- **Working hypothesis:** `socaJEPA-96`'s 8 adaptive fine cells (and `Uniform-64`'s zero fine cells) do not provide enough sustained 14 px detail on the T-block to learn orientation/fine block geometry in CLS, while official `Uniform-256` sees all 256 fine tokens; the projector then compresses pose further. Caveat: the probe tests only linear CLS `H`/`Z1` readout on 512 frames, not token-level features, Level-2 embeddings, or nonlinear readout.

### Cheap Diagnostics Tooling (Ready to Run)
- Added `h_jepa/scripts/probe_deep.py` (token-level / block-region / Level-2 features for SocaViT & official HF ViT; Ridge `alpha` sweep + per-dim & target-standardized $R^2$ + circular angle MAE; kNN/MLP nonlinear probes; legacy CLS probe keys preserved) and `h_jepa/scripts/analyze_pusht_failures.py` (rotation bins, Pearson/Spearman/Mann-Whitney correlations, discordant tasks; pure Python/NumPy/SciPy).
- Added `notebooks/colab/pusht/pusht_diagnostics.ipynb`: smoke test → all-val-frame deep probes → epoch sweep (`1/3/5/7/9 @ frameskip=5`) → failure correlation, writing artifacts under Drive `outputs/diagnostics_pusht/`. **Commit/push before running on Colab.**

### Next (before seeds `43/44`)
1. Re-run official `Uniform-256` seed `42` under the pinned eval environment (`pymunk==7.3.0`, `torch 2.7.1+cu128`) via `notebooks/colab/pusht/pusht_eval.ipynb`, writing fresh `eval_l2_pymunk730` results and `eval_environment.json`; verify the baseline moves toward the upstream fresh ~`44%` context-train anchor. Do not reuse old `eval_l2/chunks` or run diagnostics yet.
2. Once baseline is reconciled, run `notebooks/colab/pusht/pusht_diagnostics.ipynb` for the cheap diagnostics on saved checkpoints: token-level / mean-pooled / block-region probes + Level-2 embeddings; nonlinear probes and per-episode-mean baselines; ridge `alpha`/target-standardization/per-dimension $R^2$ sweeps on all val frames; epoch-checkpoint (`1/3/5/7/9`) probe trajectory; correlate failed tasks with required block rotation from `assets/eval_trajs/pusht/goal_offset_75_val.pt`.
3. Do not spend ~30–40 GPU-hours/seed on seeds `43/44` until the block-pose probe result is understood; hold Push-T `rand96` / `idm_only` and FourRoom ablations accordingly.

---

## 2026-12-15 — Stage-0 Complete (FourRoom `L4`, `seed 42`) & Push-T `Uniform-256` Calibration

### Empirical Results (Colab `L4`, `bf16-mixed`, `bs=128`, `seed 42`)
1. **FourRoom Stage-0 Complete (All 4 Arms, 50-Task MPC + X-Ray):**
   - **`socaJEPA-96` (`fourroom_hjepa_l2_soca96`, 7 ep):** **`90.0%` (`45/50`)** planning SR, `status = "N"` (`erank(H) = 60.51`, `erank(Z) = 91.17`, `f_H = 0.7501`), `xy R^2 = 0.9938 / 0.9880`, **`distractor0_xy R^2 = -0.3543 / -0.6724`**, `100.0%` exact live & goal agent recall, `h3_ste_grad_norm = 1.088e-5`, `-52.1%` L4 profile alloc VRAM (`9.08 GB` vs `18.96 GB`), `1.41×` faster step. **All 5 Stage-0 gates pass.**
   - **`Uniform-256` (`fourroom_hjepa_l2`, downloaded official ckpt):** `86.0%` (`43/50`) planning SR, `status = "O"` (`erank(H) = 42.70`, `erank(Z) = 83.68`, `f_H = 0.1538`), `xy R^2 = 0.9954 / 0.9887`, `distractor0_xy R^2 = 0.7264 / 0.1276` (heavy distractor encoding in `H`).
   - **`Random-Split-96` (`fourroom_hjepa_l2_rand96`, 7 ep):** **`0.0%` (`0/50`)** planning SR, `xy R^2 = -0.1492 / -0.1455` (world-model `total_loss` plateaued at `~2.0` vs `~0.5` for `soca96` because ungrounded random fine splits inject frame-to-frame token noise). Decisively proves **RQ2** on FourRoom: learned focus (`+90.0%` over `Random-Split-96`) is essential.
   - **`Uniform-64` (`fourroom_hjepa_l2_uniform64`, 7 ep):** **`94.0%` (`47/50`)** planning SR (`status = "O"`, `f_H = 0.4870`, `xy R^2 = 0.9972 / 0.9862`). Because FourRoom has a large `~14px` high-contrast red dot and thick static walls, an `8×8` coarse grid (`112×112` effective clarity) is already sufficient to resolve `(x, y)` without token-selection jitter — making **Push-T** (which requires fine $20^\circ$ T-block orientation & contact geometry) the critical **Stage-1** test comparing `socaJEPA-96` vs. `Uniform-64`.
2. **Push-T Official `Uniform-256` Calibration (`pusht_hjepa_l2`, `seed 42`):**
   - **`34.0%` (`17/50`)** planning SR (`74.12` mean steps-to-success, `2,109s` eval), `status = "N"` (`erank(H) = 81.27`, `erank(Z) = 88.29`, `f_H = 0.7305`), Ridge $R^2$: `agent_xy = 0.875 / 0.719`, `block_xy = 0.835 / 0.580`, `block_ori = 0.860 / 0.353`.
3. **Next:** Run **Stage 1** — `pusht_hjepa_l2_soca96` & `pusht_hjepa_l2_uniform64` (and `rand96` / `idm_only`) on Colab `L4` via `pusht_train.ipynb`, plus FourRoom ablations (`qta88`, `ste_only`).

---

## 2026-12-14 — Reorganize Colab into Per-Env `<env>_{train,eval}.ipynb` (`VAL_ONLY=1`) & Move Full FourRoom to Colab `L4`

### Motivation & Changes
1. **Eliminate `16-mixed` / DDP Precision Confounder on FourRoom ([spec.md](spec.md), [experiment_design.md](experiment_design.md), [README.md](../README.md)):**
   - Moved all 7 full FourRoom training runs (Stages 0–2) from Kaggle `T4 x2` (`16-mixed` + `SyncBatchNorm`) to **Colab `L4`** (`bf16-mixed`, single-GPU `batch_size = 128`), matching upstream `H-JEPA 2` (`Uniform-256`) and Push-T / Cube / AntMaze precision identically. Kaggle `T4 x2` remains reserved strictly for `notebooks/kaggle/test/`.
2. **Per-Environment `<env>_train.ipynb` + `<env>_eval.ipynb` (`notebooks/colab/{fourroom,pusht,cube,antmaze}/`) & `VAL_ONLY=1` Downloads ([download_datasets.sh](../scripts/download_datasets.sh)):**
   - Split all Colab workflows into dedicated `<env>_train.ipynb` (`L4`, profiling + training + dashboard) and `<env>_eval.ipynb` (`T4` or `L4`, multi-model/seed `EVAL_MODELS × SEEDS` 50-task planning, X-ray, split overlays, plus RQ4 OOD `d=0..5` in `fourroom_eval.ipynb`).
   - Added `VAL_ONLY=1` to `scripts/download_datasets.sh` (plus Drive `val_cache/` caching for Cube) so `<env>_eval.ipynb` skips multi-GB training `.h5` downloads.
3. **Fail-Loud Resume & Artifact Guardrail ([utils.py](../h_jepa/utils.py), [main_hjepa.py](../h_jepa/main_hjepa.py), [check_resume_guardrail.py](../h_jepa/scripts/check_resume_guardrail.py)):**
   - Replaced silent fresh-start fallback with explicit binary `resume_mode` (`"fresh"` vs. `"resume"` only, rejecting `"auto"`).
   - Added a dedicated pre-flight guardrail cell in all 4 `<env>_train.ipynb` notebooks running **after repo clone / `.venv` setup and before HDF5 download**, strictly asserting Drive mount + `DATA_DIR/ckpts` symlink, rejecting clobbering in `"fresh"` mode, and verifying `last.ckpt` readability, `normalizer.pt`, `resume_meta.json` config fingerprint, and non-completed epoch state in `"resume"` mode.

---

## 2026-12-13 — Stage-0 Gate-1 T4 Profile & Official `Uniform-256` Baseline Calibration (`20261213_192259`)

### Empirical Results (`outputs/kaggle/stage0/socaJEPA_fourroom_stage0_fourroom_hjepa_l2_soca96_s42_20261213_192259`)
Ran `fourroom_stage0_gate.ipynb` *(subsequently replaced by Colab [fourroom_{train,eval}.ipynb](../notebooks/colab/fourroom/fourroom_train.ipynb))* with `SKIP_TRAINING=True` on Kaggle `T4 x2`:

1. **Gate 1 — Matched-Batch T4 `fp16` (`bs=64`) Profile (`stage0_t4_profile.json`):**
   - `Uniform-256` (`fourroom_hjepa_l2`): `16.48M` params · `3.395 GFLOPs` · `602.97 ms/step` · `9.590 GB` alloc (`9.799 GB` reserved)
   - `socaJEPA-96` (`fourroom_hjepa_l2_soca96`): `16.83M` params · **`1.231 GFLOPs` (`2.76×` lower)** · **`398.11 ms/step` (`1.51×` faster)** · **`4.659 GB` alloc (`-51.4%` VRAM)**
   - `QuadTree-A (88)` (`fourroom_hjepa_l2_qta88`): `16.83M` params · `1.132 GFLOPs` · `376.71 ms/step` · `4.543 GB` alloc
   - `Uniform-64` (`fourroom_hjepa_l2_uniform64`): `16.44M` params · `0.745 GFLOPs` · `263.24 ms/step` · `3.430 GB` alloc
2. **Official `Uniform-256` (Seed `42`) X-Ray (`stage0_uniform256_s42_xray.json`, 3,240 val frames):**
   - **SADL Health:** `erank(H) = 42.67`, `erank(Z) = 83.63`, `f_H = 0.1538`, `cos_H = 0.8460`, `cos_Z = 0.0058`, `status = "O"`.
   - **GroupKFold-5 Ridge $R^2$:** `xy = 0.9955 (pre) / 0.9887 (post)`, `distractor0_xy = distractor_mean_xy = 0.7167 (pre) / 0.1223 (post)`.
3. **Official `Uniform-256` (Seed `42`) 5-Task Planning Calibration (`eval_l2_baseline/metrics.yaml`):**
   - **`100.0%` (`5/5`)** planning SR, `163.0` mean steps-to-success, `424.7s` total eval time.
4. **Next:** Run `fourroom_stage0_gate.ipynb` with `SKIP_TRAINING=False`, `RUN_BASELINE_XRAY=False`, `RUN_BASELINE_PLANNING_EVAL=False` for full 7-epoch `fourroom_hjepa_l2_soca96` (seed `42`) training + 50-task eval.

---

## 2026-12-13 — Second Full-Repo Audit: `GradScaler` Double-Unscale Fix, `Uniform-256` Gate #3 Calibration & H2 Confidence Gating

### Critical Training / Validity Bugs Found & Fixed
1. **`GradScaler` Double-Unscaling Bug Under `LightningOptimizer` (`16-mixed` on Kaggle `T4 x2`) ([hjepa_utils.py](../h_jepa/hjepa_utils.py), [main_hjepa.py](../h_jepa/main_hjepa.py)):**
   - **Root cause:** `GradClipModule.clip_gradients(optimizer, ...)` received Lightning's `LightningOptimizer` wrapper and called `scaler.unscale_(optimizer)`, while Lightning's `MixedPrecision.optimizer_step` later called `scaler.unscale_(optimizer._optimizer)`. Because `GradScaler` keys `_per_optimizer_states` by `id(opt)` (`id(lo) != id(raw_opt)`), both calls succeeded silently and divided gradients by the loss scale (`65536`) **twice**!
   - **Fix:** Extracted `clip_and_unscale_optimizer_gradients` in `hjepa_utils.py` to unwrap `getattr(optimizer, "optimizer", getattr(optimizer, "_optimizer", optimizer))` before calling `scaler.unscale_(raw_optimizer)`, and updated `GradClipModule.clip_gradients` to check `trainer.scaler`, `trainer.precision_plugin.scaler`, and `trainer.strategy.precision_plugin.scaler`.
2. **Official `Uniform-256` Baseline Calibration (`fourroom_hjepa_l2/seed42`) & Gate #3 Recalibration ([hf_vit.py](../h_jepa/models/encoders/hf_vit.py), [spec.md](spec.md)):**
   - **Empirical baseline:** Saved Kaggle output `stage0_uniform256_s42_xray.json` measured `erank_h=42.67`, `erank_z=83.63`, `f_h=0.1538`, `cos_h=0.8460`, `cos_z=0.0058`, `status="O"` alongside `100%` (`5/5`) planning SR. Because official `Uniform-256` itself yields `status="O"` (`f_H=0.154`) under upstream `BatchNorm1d(2048)` heads, Stage-0 Gate #3 now requires zero dimensional/complete collapse (`status not in {"D", "C"}`, `cos_z < 0.05`, tracking `Uniform-256` `erank(H)`/`erank(Z)`).
   - **DDP safety (`hf_vit.py`):** Verified official `Uniform-256` checkpoints retain `embeddings.mask_token` (`requires_grad=True`); froze `mask_token.requires_grad_(False)` after `ViTModel(..., use_mask_token=use_mask_token)` so checkpoints stay bit-compatible without leaving unused trainable parameters in DDP.
3. **H2 Boltzmann IDM-Confidence Weighting ([coarse_idm.py](../h_jepa/models/socajepa/coarse_idm.py), [hjepa_utils.py](../h_jepa/hjepa_utils.py)):**
   - Weighted per-transition H2 KL loss by detached, mean-1-normalized Boltzmann confidence $c_{b,t} = \text{sg}(B(T-1)\,\text{softmax}(-\beta\,e_{b,t}/\max(\bar{e}, 10^{-3})))$ (`confidence_beta = 1.0`) so wall-bump and distractor-hijacked transitions are suppressed without changing `lambda_gaze = 0.02` scale; added logging for `idm_motion_scale_level1` and `gaze_conf_eff_frac_level1`, fixed `"validate"` stage health logging, and logged isolated `pixel_embed_1` health + `erank_z_fused`.
4. **Kaggle Multi-Session Resume Mirroring, Colab Local SSD Storage & Scoped SHA256 Verification ([utils.py](../h_jepa/utils.py), [download_datasets.sh](../scripts/download_datasets.sh), 6 notebooks):**
   - Added atomic checkpoint mirroring (`resume_mirror_dir` in base YAMLs, `ModelObjectCallBack`, `ResumeCheckpoint`, and `RESUME_FROM_DIR`/`RESUME_MIRROR_DIR` in `fourroom_stage0_gate.ipynb` & `fourroom_soca_train.ipynb`).
   - Updated Colab notebooks (`{pusht,cube,antmaze}`, subsequently organized into `{fourroom,pusht,cube,antmaze}/<env>_{train,eval}.ipynb`) to stage HDF5 datasets on local SSD (`DATA_DIR = /content/hjepa_data`, `ckpts` symlinked to Drive) and added `Uniform-256` baseline calibration.
   - Scoped `sha256sum` checks in `download_datasets.sh` per `$env`, added `.pt` trajectory support + `distractor_mean_xy` + `health_pixel` + Push-T `block_recall_goal_{exact,r1}` to [probe_latents.py](../h_jepa/scripts/probe_latents.py), upgraded `plot_ood_distractor_curve` in [plot_notebook_summary.py](../h_jepa/scripts/plot_notebook_summary.py) to a 3-panel RQ4 figure, and skipped redundant `multicolor` `d <= 1` in `fourroom_soca_ood_eval.ipynb`.
5. **Regression Tests & Verification ([test_socajepa.py](../h_jepa/tests/test_socajepa.py)):**
   - Added 6 targeted regression tests covering single-pass `GradScaler` unscaling, Boltzmann H2 weighting, `HF ViT` `mask_token` freeze, atomic checkpoint mirroring, `.pt` OOD probing, and the 3-panel RQ4 plot.

### Data-Provenance Clarification (Added 2026-12-13, Doc/Diagnostics Only)
- **Finding:** The official FourRoom files `fourroom_tp35_d1_val` (150 episodes), `fourroom_tp35_d1_probing` (600), and `fourroom_tp35_d1_probing_val` (150) are all prefixes of the same `fourroom_tp35_d1` collection seed (`3072`), per the [official dataset card](https://huggingface.co/datasets/jepa-world-models/h-jepa). World-model training samples `1M`/`1.5M` transitions by episode, so a substantial fraction of val frames were seen; final probing heads train on the 600-episode file and evaluate on a prefix of it; and the official 50 planning tasks come from the val split.
- **Interpretation:** This is upstream protocol, not a socaJEPA training/eval bug. Probe/decoding $R^2$ are decodability diagnostics rather than held-out generalization, and absolute planning SR is optimistic relative to a truly disjoint benchmark. All arms use the same official files and 50 tasks, so paired/relative claims remain valid.
- **Action:** Documented canonically in [spec.md §4.2](spec.md#42-benchmarks-uniform-h-jepa-l2-anchors-seeds--platform-allocation) with cross-references in [experiment_design.md](experiment_design.md) and [README.md](../README.md); **no data re-split** (preserves 1:1 comparability with official checkpoints and paper anchors). A disjoint split for held-out probe/decoding diagnostics is listed as future work.
- **Stale Gate/Plot Labels Fixed:** Gate #3 checklist text now matches the recalibrated `status not in {"D", "C"}` criterion, Gate #4 text cites the latest mini-run numbers (`99.96%` live exact / `100%` goal / `6.89%` split), and the `f_H` plot label no longer implies a `>= 0.5` threshold.

---

## 2026-12-13 — Full Repository Audit & Validity Remediation (Pre-Stage-0 Hardening)

### Audit Findings & Fixes Implemented
1. **H3 STE Logit Saturation & FP16 Arithmetic ([tokenizer.py](../h_jepa/models/socajepa/tokenizer.py)):**
   - **Root cause:** H2 `F.log_softmax(l_t)` is shift-invariant, driving non-agent cells (including stationary T-block/cube) down to $l_i - l_{\text{agent}} \approx -7$ where raw `torch.sigmoid(l_t)` saturates ($\sigma' \to 0$) — explaining the `10×` drop in `h3_ste_grad_norm` (`7.14e-5 -> 7.80e-6`) in Smoke Test #2 — and `ste_zero` was cast to FP16 before backward reduction.
   - **Fix:** Mean-centered `gaze_logits` per frame (`l_f - l_f.mean(dim=-1, keepdim=True)`) prior to `sigmoid` and executed the entire STE bridge strictly in FP32 inside `disable_autocast`.
2. **Non-Deterministic `Random-Split-96` Eval ([tokenizer.py](../h_jepa/models/socajepa/tokenizer.py)):**
   - **Root cause:** `mode="random_split"` called unseeded `torch.rand()` even in `.eval()`, giving static `o_goal` a different random mask on every MPC replanning step.
   - **Fix:** Added fixed-seed content-hashed per-frame scores in `.eval()` so static `o_goal` is bit-exact deterministic while distinct frames receive distinct splits.
3. **SR-RoPE Nyquist Aliasing & `Conv2d` Initialization ([rope.py](../h_jepa/models/socajepa/rope.py), [vit.py](../h_jepa/models/socajepa/vit.py)):**
   - **Fix:** Updated `make_rope_periods` to `arange(1, n_freqs + 1) / n_freqs` (`[1.33, 100.0]` instead of `per_f[0] = 1.0`, which aliased coarse cells to `+1` and fine patches to `-1`) and initialized `SocaViT` `nn.Conv2d` stems with `trunc_normal_(std=0.02)`.
4. **Moving-Camera AntMaze Prior, DDP Guard & Portable Checkpoints ([hjepa_utils.py](../h_jepa/hjepa_utils.py), [ant_hjepa_l2_soca96.yaml](../h_jepa/config/train/ant_hjepa_l2_soca96.yaml), [utils.py](../h_jepa/utils.py)):**
   - **Fix:** Set `init_motion_scale: 0.0` for Visual AntMaze (`camera_name: back`), raised `ValueError` if `lambda_idm == 0` with `lambda_gaze > 0`, and reverted `nn.SyncBatchNorm` -> `BatchNorm1d` before saving `*_object.ckpt`.
5. **Probing & Dashboard Metric Validity ([probe_latents.py](../h_jepa/scripts/probe_latents.py), [plot_notebook_summary.py](../h_jepa/scripts/plot_notebook_summary.py)):**
   - **Fix:** Fold-standardized & NaN-filtered `_ridge_groupkfold_r2`, read exact terminal `goal_idx = off + length - 1`, loaded normalized `proprio` for AntMaze `FusionEncoder` probing, disabled geometrically invalid global-xy recall on AntMaze/Cube (adding camera-agnostic `gaze_entropy` / `top8_mass`), aggregated `distractor_split_rate` across all active distractors with exact `d/64` chance + `distractor_recall_any`, and fixed `plot_xray_and_eval` / `plot_ood_distractor_curve`.
6. **FourRoom Blue vs. Multi-Color OOD Protocol ([generate_fourroom_eval_tasks.py](../h_jepa/scripts/generate_fourroom_eval_tasks.py), [fourroom_l2.yaml](../h_jepa/config/eval/fourroom_l2.yaml), [fourroom_eval.ipynb](../notebooks/colab/fourroom/fourroom_eval.ipynb)):**
   - **Fix:** Separated `blue` (`world.distractor_colors=[[0,114,178]]`) vs. `multicolor` OOD sweeps under non-colliding stems (`fourroom_tp35_ood_{blue,multicolor}_*`) and writable `OUTPUT_DIR` paths. Also replaced bare `subprocess.run` in [pusht_10k_smoke_test.ipynb](../notebooks/kaggle/test/pusht_10k_smoke_test.ipynb) with `run_cmd`.
7. **Sync & Verification:** Synchronized [spec.md](spec.md) and [README.md](../README.md); added 7 regression tests in [test_socajepa.py](../h_jepa/tests/test_socajepa.py) (`42/42` pytest tests passing; `8/8` notebooks AST-validated).

---

## 2026-12-13 — FourRoom Mini Smoke Test #2 (`69b05af`): Gate #4 Crushed (`99.2%` Live / `100%` Goal Recall) & Uniform-256 Baseline Calibration

### Empirical Results (`outputs/kaggle/fourroom/socaJEPA_test_fourroom_mini_fourroom_hjepa_l2_soca96_s42_20261212_172922`)
Decoupling `(scout, gaze_head, coarse_idm)` into `"level1_soca_gaze"` (`lr=1e-3`, isolated `clip_grad_norm_=1.0`) completely unlocked H1→H2 distillation and emergent agent lock-on:

| Metric | Previous Run (`9cecac9`) | This Run (`69b05af`) | Target / Status |
| :--- | :---: | :---: | :--- |
| **`agent_recall_live_exact` / `r1`** | `16.5%` / `62.4%` | **`99.2%` / `99.9%`** | **Gate #4 PASS** (`> 62.5%`) |
| **`agent_recall_goal_exact` / `r1`** | `23.3%` / `70.0%` | **`100.0%` / `100.0%`** | **Gate #4 PASS** (`> 62.5%`) |
| **`distractor_split_rate`** | `1.74%` | **`0.84%`** | Strong distractor suppression |
| **`gaze_entropy_level1` $H(q)$** | `4.158` (stuck at $\ln 64$) | **`~1.2–1.5`** | Cleanly distills IDM (`max(w) ≈ 0.88`) |
| **`xy` Ridge $R^2$ (`pre` / `post`)** | `0.004` / `-0.117` | **`0.258` / `0.212`** | Climbing sharply once splits track agent |
| **SADL Health (`status`, `f_H`, `erank`)** | `O`, `f_H=0.004`, `15.1/20.6` | `O`, `f_H=0.005`, `16.6/28.6` | **Open — calibrate vs. official `Uniform-256`** |
| **5-Task Planning SR (`eval_smoke`)** | `0.0%` (`0/5`) | `0.0%` (`0/5`) | Expected at 3.9% of full training (`2.1k` steps) |
| **Peak VRAM / Step Speed (`T4 x2`)** | `5.03 GB` / `765 ms` | **`4.96 GB` / `635 ms`** | **Gate #1 PASS** (flat across all 3 epochs) |

### Key Observations & Next Step
1. **Qualitative Overlays (`*_gaze_heatmap.png`, `*_splits.png`):** Single-frame `GazeHead` allocates `77–97%` of probability mass onto the red agent cell on both live $o_t$ and static goal $o_{\text{goal}}$ frames (ignoring the blue distractor), with remaining fine splits covering the central wall/doorway cross.
2. **Gate #3 (`SADL status = "O"`, `f_H = 0.005`, `cos_H = 0.995`) Must Be Calibrated Against Official `Uniform-256`:** Because upstream `H-JEPA 2` uses `BatchNorm1d(2048)` heads on an uncentered ViT `[CLS]` token, official `Uniform-256` itself may exhibit `status = "O"` (`f_H ≈ 0`) even at `81.3%` planning SR.
3. **Notebook & Plot Updates:**
   - Added a **Baseline Calibration (`Uniform-256` X-Ray & Optional Planning Eval)** cell plus `RUN_BASELINE_XRAY`, `RUN_BASELINE_PLANNING_EVAL`, `BASELINE_NUM_EVAL`, and `SKIP_TRAINING` toggles to `fourroom_stage0_gate.ipynb` so we can probe official `H-JEPA 2` (`Uniform-256` seed `42`) before launching full Stage-0 training.
   - Merged overlapping `twinx` legends in [plot_notebook_summary.py](../h_jepa/scripts/plot_notebook_summary.py) (`plot_train_dashboard` and `plot_diagnostics_detail`).

---

## 2026-12-12 — 3-Epoch FourRoom Mini Smoke Test (`5.03 GB` Flat VRAM) & Decoupled `soca_gaze` Param Group / Clipping Fix

### Empirical Results (`outputs/kaggle/fourroom/socaJEPA_test_fourroom_mini_fourroom_hjepa_l2_soca96_s42_20261212_153251`)
1. **VRAM Leak Fixed (`5.03 GB` Flat Across All 3 Epochs / 2,139 Steps):**
   - `train_efficiency.json`: Epoch 0 `4.955 GB`, Epoch 1 `5.026 GB`, Epoch 2 `4.955 GB` (`peak_reserved = 5.354 GB`), `median_step_ms = 758.9–767.7 ms`, zero OOMs.
   - Matched-batch T4 `fp16` profile (`bs=64`): `socaJEPA-96` (`4.663 GB`, `400.5 ms/step`, `1.231 GFLOPs`) vs. `Uniform-256` (`9.589 GB`, `609.3 ms/step`, `3.395 GFLOPs`) — **`-51.4%` peak VRAM, `1.52×` faster, `2.76×` fewer L1 GFLOPs**.
2. **H1 `CoarseAttentionIDM` Focused, But Global `clip_grad_norm_` Crushed `gaze_head` & `scout` (`5.5e-7`):**
   - `idm_entropy_level1` dropped to **`1.17–1.24`** (`idm_max_weight_level1 = 0.69–0.71`), proving the `rel_motion` prior cleanly locks `w_t^IDM` onto the moving agent.
   - **However**, `gaze_entropy_level1` stayed stuck at **`4.1586 → 4.1581 ≈ ln(64)`**, `gaze_kl_loss` stayed at `2.89 → 2.91`, `coarse_idm_loss` stayed at `0.94 → 0.99`, `splits.png` remained locked on static walls, and `train/soca/gaze_head_grad_norm` was **`5.47e-7`** (`scout_grad_norm = 2.25e-7`) even though `h3_ste_grad_norm` alone (unclipped in `probe_latents.py`) was `7.14e-5`.
   - **Root cause:** `scout`, `gaze_head`, and `coarse_idm` shared the `level1` param group (`lr = 5e-5`) and global `clip_grad_norm_(all_params, 1.0)`. Large `SIGReg` + `L2` gradients scaled all gradients down by `~100×–1500×` to `~5e-7` (near `AdamW.eps`), starving H1/H2 learning completely.
   - **X-Ray (`2,430` val frames):** `loss` converged `9.01 → 2.97` (`cos_Z = 0.00017`, `erank(Z) = 20.6` val / `33.5` train, `erank(H) = 15.1` val / `18.3` train), `SADL status = "O"` (`f_H = 0.004`), `xy_pre R^2 = 0.0035`, `planning SR = 0.0%` (`0/5`) — expected while fine splits are stuck on static walls at 3.9% of full training steps.

### Fixes Implemented
1. **Isolated `level1_soca_gaze` param group & dedicated LR ([hjepa_utils.py](../h_jepa/hjepa_utils.py), [main_hjepa.py](../h_jepa/main_hjepa.py), `*_soca96.yaml`):**
   - Added `split_level1_soca_gaze_params(level1_module)` to separate `(scout, gaze_head, coarse_idm)` into `"level1_soca_gaze"` with `level1.soca_gaze_lr = 1.0e-3` (while keeping `level1.lr = 5e-5` unchanged for ViT/projector/predictor).
2. **Isolated gradient clipping ([main_hjepa.py](../h_jepa/main_hjepa.py)):**
   - Updated `GradClipModule.clip_gradients` to clip `"level1_soca_gaze"` independently (`max_norm = 1.0`) from the main world-model parameters so `SIGReg`/`L2` spikes never crush H1/H2/H3 gradients.
3. **Diagnostic logging & test ([callbacks.py](../h_jepa/models/socajepa/callbacks.py), [test_socajepa.py](../h_jepa/tests/test_socajepa.py)):**
   - Logged `train/soca/coarse_idm_grad_norm` in `SocaGazeGradNormCallback` and added `test_split_level1_soca_gaze_params_disjoint_and_complete`.
4. **3-Tier Focus Overlays & Expanded Notebook Visuals ([viz_socajepa.py](../h_jepa/scripts/viz_socajepa.py), [plot_notebook_summary.py](../h_jepa/scripts/plot_notebook_summary.py), 7 notebooks):**
   - Upgraded `*_splits.png` to display Tier 1 (coarse background tint), Tier 2 (cyan dashed runner-up ranks 9–16), Tier 3 (red+yellow `2×2` fine splits), and gaze probability heatmap, plus a side-by-side `*_gaze_heatmap.png` comparing live 3-tier splits, H1 `w_t^IDM`, H2/H3 `softmax(l_t)`, and goal 3-tier splits.
   - Added `*_diagnostics_detail.png` (Pred/SIGReg, `cos_H`/`cos_Z`, `idm_max_weight` & `H(q)-H(w)` gap, LR schedules) and `*_planning_breakdown.png` (per-task pass/fail & horizon latency) across all 7 training/eval notebooks.

---

## 2026-12-12 — Fix Kaggle `T4` Step-87 `OutOfMemoryError` (`14.06 GiB` Cross-Step Tensor Retention)

### Root Cause
- FourRoom mini smoke test (`fourroom_hjepa_l2_soca96`, `bs=64/GPU`, `16-mixed`) hit `CUDA out of memory` at `step 87/713` with **`14.06 GiB` active allocated** (only `218 MiB` unallocated reserved), even though a single step only requires `~5.4–6.7 GB`.
- `hjepa_forward` ([hjepa_utils.py](../h_jepa/hjepa_utils.py)) left raw `float32` `pixels_level1` in both `batch` (`~270 MB`) and `output` (`~154 MB`), and `_hjepa_training_forward` ([main_hjepa.py](../h_jepa/main_hjepa.py)) returned the full `output` dict (raw pixels, `embed_*`, `pre_proj_1`, `scout_feats_1`, `gaze_logits_1`, and intermediate tensors) to `stable_pretraining` / Lightning. Any Python reference cycle holding `state` or `batch` across steps escaped gen-2 GC (which tracks Python object count rather than CUDA bytes) and accumulated `>8 GB` of dead GPU tensors before step 87.

### Fixes Implemented
1. **Drop raw pixels immediately after encoding ([hjepa_utils.py](../h_jepa/hjepa_utils.py)):** Popped `"pixels"` and `"pixels_level*"` from both `batch` and `output` right after `self.model.encode_hierarchical(batch)`.
2. **In-place pixel normalization & minimal step return ([main_hjepa.py](../h_jepa/main_hjepa.py)):** Switched `_normalize_uint8_images_on_device` to in-place `.div_(255.0).sub_(mean).div_(std)` and changed `_hjepa_training_forward` to return only `{"loss": out["loss"]}` (metrics are already logged via `self.log_dict`).
3. **Periodic cyclic GC ([callbacks.py](../h_jepa/models/socajepa/callbacks.py)):** Added `gc.collect()` every 25 steps on CUDA devices inside `GpuVramAndThroughputCallback.on_train_batch_end`.
4. **Unit test ([test_socajepa.py](../h_jepa/tests/test_socajepa.py)):** Added `test_hjepa_forward_drops_raw_pixels_after_encoding` (AST-validated locally; full `pytest` + Kaggle `T4 x2` verification pending in `.venv`).

---

## 2026-12-12 — Fix Kaggle `stdout` Pipe Deadlock (`run_cmd`) & H1 64-Way Softmax Dilution Barrier

### Root Causes Found
1. **Kaggle `0% CPU / 0% GPU` hang in `eval.py`, `probe_latents.py`, and `viz_socajepa.py`:**
   - Caught red-handed in `viz_socajepa.py` line 125 (`print(f"Saved QuadTree split overlay to {out_path}")`): `subprocess.run([...])` inheriting Kaggle Jupyter's OS `fd 1` pipe blocks forever inside child `print(...)` once the `64 KB` pipe buffer fills.
   - **Fix:** Added a streaming `run_cmd(cmd, env=None)` helper (`subprocess.Popen(..., stdout=PIPE, stderr=STDOUT)` draining line-by-line into IPython's `sys.stdout`) across all 8 Kaggle & Colab notebooks (AST-validated). Also restores live `stdout` streaming (`tasks 0-1: success_rate ...`, `[Efficiency]` lines, `bench_vram_speed.py` tables, X-ray JSON).
2. **H1 `CoarseAttentionIDM` 64-way softmax dilution (`idm_entropy = 4.153 ≈ ln 64`, `idm_max_weight = 0.026`, `gaze_head_grad_norm = 4.13e-7`):**
   - Diagnosed from 3-epoch `metrics.csv` (`2,139` steps) and confirmed via local synthetic FourRoom simulation: `TinyCoarseScout` `delta RMS` is `0.00035` on static walls/floor vs. `0.521` on the moving 7px red dot (`1,500×` ratio!), **but** `2.0 * log1p(0.521) = 0.84` into a 64-way softmax only yields `exp(0.84) / (63 + exp(0.84)) = 0.035` (`96.5%` background dilution!), starving both `act_mlp` and `gaze_kl_loss`.
   - **Fix ([coarse_idm.py](../h_jepa/models/socajepa/coarse_idm.py)):** Normalized per-cell motion `mag = rms(delta)` by its per-frame mean/std across the 64 coarse cells: `rel_motion = ((mag - mean) / std.clamp_min(1e-3)).clamp(-4.0, 8.0)` with learnable `motion_scale` (`init = 1.0`).
   - **Local Synthetic Verification (40 steps, red agent + blue distractor + static walls):** `idm_max_weight` jumped from `0.026 → 0.490` at step 0 (`H_idm: 4.15 → 1.92`), `gaze_head_grad_norm` jumped `11,000×–44,000×` (`4.13e-7 → 1.84e-2`), and single-frame `gaze_top8_agent` hit **`93.8%` in 40 steps** (up from `11.85%` after 2,139 steps!).

---

## 2026-12-12 — Fix `val_dataloader` Fork-After-CUDA `SIGABRT` (`c10::TensorImpl::~TensorImpl()`)

### Root Cause
- At the end of Epoch 0 (`global_step=713`), `val_loop.run()` spawned workers for `val_dataloader` (`persistent_workers=False`) using Linux's default `fork()` multiprocessing context **after** CUDA was initialized in the parent DDP process.
- The forked child inherited uncollected CUDA `TensorImpl` objects from the parent's Python heap; when cyclic GC ran inside the child (`PyType_GenericAlloc → c10::TensorImpl::~TensorImpl()`), releasing a CUDA tensor in a `fork()`ed child raised `c10::Error: CUDA error: initialization error` and aborted the worker (`SIGABRT`).

### Fix
1. **Picklable column normalizers ([h_jepa/data.py](../h_jepa/data.py)):** Replaced unpicklable local `norm_fn` closures in `get_column_normalizer` and `get_column_normalizer_from_artifact` with a top-level picklable `StandardizeTensor` callable class, and made `import stable_worldmodel` lazy inside `build_hdf5_dataset`.
2. **`spawn` DataLoader context ([h_jepa/main_hjepa.py](../h_jepa/main_hjepa.py), [h_jepa/final_probing_decoding_eval.py](../h_jepa/final_probing_decoding_eval.py)):** Set `multiprocessing_context="spawn"` whenever `num_workers > 0` for both `train` and `val` loaders (and capped `val` workers to `min(num_workers, 2)` for fast per-epoch startup). This guarantees workers start with a clean Python interpreter (zero inherited CUDA context, zero inherited CUDA tensors, and eliminates the `lance is not fork-safe` warning).
3. **Kaggle worker default:** Lowered default `NUM_WORKERS` from `4` to `2` per GPU across all 4 Kaggle training/smoke notebooks (`2 × 2 = 4` workers matching Kaggle's 4 vCPUs on `T4 x2`, halving RAM and `spawn` startup overhead).
4. **Verification:** Added `test_spawn_dataloader_pickles_column_normalizers` in [h_jepa/tests/test_socajepa.py](../h_jepa/tests/test_socajepa.py) exercising real 2-worker `multiprocessing_context="spawn"` `DataLoader` execution (`33` total unit tests).

---

## 2026-12-12 — Patched H1 `CoarseAttentionIDM` Static-Wall Shortcut & Preserved `spt` `metrics.csv`

### Fixes Implemented
1. **Temporal-change H1 `CoarseAttentionIDM` ([coarse_idm.py](../h_jepa/models/socajepa/coarse_idm.py)):**
   - Replaced raw `[F_t, F_{t+1}]` scoring (which let `score_mlp` lock onto high-contrast static black walls/closed doors in FourRoom) with explicit temporal-change scoring on `[delta, |delta|]` (`delta = F_{t+1} - F_t`) **without** a leading `LayerNorm` (so static `delta ≈ 0` cells are never normalized up to unit variance!), plus a learnable residual motion prior `motion_scale * log1p(rms(delta))` (`init_motion_scale = 2.0`) and mild zero-mean init (`std=0.01`) on `score_mlp[-1]`.
   - Pools `[F_t, delta]` with `w_t^IDM = softmax(scores)` into `act_mlp` so uncontrollable moving distractors are down-weighted while ego-controllable entities are amplified; remains fully general on moving-camera Visual AntMaze (`motion_scale` is learnable).
2. **`spt` `metrics.csv` discovery & Kaggle zip preservation ([plot_notebook_summary.py](../h_jepa/scripts/plot_notebook_summary.py), all 5 Kaggle notebooks):**
   - Discovered from the smoke-test archive that `stable_pretraining` logs `fit/*` metrics into `run_dir/spt/runs/**/metrics.csv`, which was excluded by `SKIP_DIRS = {"spt", ...}` and missed by `plot_notebook_summary.py`.
   - Updated `plot_notebook_summary.py` to scan both `lightning_logs/version_*/metrics.csv` and `spt/runs/**/metrics.csv`, and match both `fit/*` and `train/*` keys.
   - Updated all 5 Kaggle zip cells to retain lightweight `metrics.csv`, `hparams.yaml`, and `summary.json` under `spt/runs/` while still skipping heavy `spt` checkpoints.
3. **Smoke-test budget ([fourroom_mini_smoke_test.ipynb](../notebooks/kaggle/test/fourroom_mini_smoke_test.ipynb)):**
   - Raised default `MAX_EPOCHS` from `1` (`713` steps = `1.4%` of full training) to `3` (`~2,140` steps, ~22 min on `T4 x2`) so we can clearly inspect gaze lock-on and rising `erank(H)` / `f_H` / `xy R^2` before committing an 8.8-hour full run.
4. **Verification:** Added `test_coarse_idm_breaks_static_wall_symmetry`; **32/32 pytest tests pass** (including all 11 Hydra DDP zero-unused-param checks) and all 8 notebooks pass Python 3.11 AST validation.

---

## 2026-12-12 — FourRoom Mini Smoke Test Results (`fourroom_hjepa_l2_soca96`, Seed 42, Kaggle `T4 x2`)

### 1. Gate #1 — Matched-Batch T4 Efficiency Profile (`bs=64`, `fp16`, `grad_ckpt=false`)
| Config | Params | L1 GFLOPs | Median Step | Peak Alloc | Peak Reserved |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fourroom_hjepa_l2` (Uniform-256) | 16.48M | 3.395 | 600.6 ms | 9.88 GB | 10.13 GB |
| **`fourroom_hjepa_l2_soca96` (Ours)** | **16.83M** | **1.231 (`2.76×` lower)** | **394.5 ms (`1.52×` faster)** | **6.72 GB (`-32%`)** | **7.10 GB (`-30%`)** |
| `fourroom_hjepa_l2_qta88` | 16.83M | 1.132 | 372.5 ms | 7.67 GB | 8.00 GB |
| `fourroom_hjepa_l2_uniform64` | 16.44M | 0.745 | 262.3 ms | 6.23 GB | 6.56 GB |

### 2. DDP Mini Training Run (`100k` transitions, `1` epoch = `713` steps, `T4 x2`, `bs=64/GPU`, `16-mixed`)
- **Peak VRAM:** `5.39 GB` alloc / `5.70 GB` reserved per T4 (huge headroom, no grad checkpointing needed).
- **Throughput:** `451.9s` (`7.53 min`) epoch time, `569.7 ms/step` median (`578.9 ms/step` mean).
- **Projected full 7-epoch FourRoom run (`1M` transitions):** ~`75 min/epoch` → ~`8.8 hr` total (fits in 1 Kaggle 12h session with `RESUME_EVERY_N_STEPS=2000` safety!).

### 3. Diagnostics & Key Warning Signs (DO NOT Blindly Launch 7-Epoch Run Yet!)
- **5-task closed-loop planning (`eval_smoke`):** `0.0%` (`0/5`, `377.5s`). Expected to be weak after 1 mini epoch, **but** X-ray + overlays reveal two real issues:
- **X-Ray (`2,430` val frames, `30` episodes):**
  - SADL Health: **`status = "D"`** — `erank(H) = 11.86`, **`f_H = 0.0029`**, **`cos_H = 0.9971`** (pre-projector `H` nearly constant!), `erank(Z) = 14.77`, `cos_Z = 0.3224`.
  - Linear Probe $R^2$: `xy_pre = -0.0721`, `xy_post = -0.0229`, `distractor0_xy_pre = +0.0325`, `distractor0_xy_post = +0.1467`.
  - Gaze Recall: `agent_recall_live_exact = 17.3%` (chance `12.5%`), `agent_recall_live_r1 = 67.7%`, `agent_recall_goal_exact = 26.7%`, `agent_recall_goal_r1 = 70.0%`, `distractor_split_rate = 2.3%`.
  - H3 STE grad norm: `5.33e-5` (non-zero, very small).
- **Visual Diagnosis (`*_splits.png`):** All 8 red split boxes are **locked onto the static black walls/closed doors** and are **identical between `live o_t` and `goal o_goal`** — they are NOT tracking the red agent or blue distractor!
  - **Root cause hypothesis (H1/H2 shortcut):** `CoarseAttentionIDM` currently feeds raw `[f_t, f_{t+1}]` into `score_mlp` without an explicit temporal-change cue `f_{t+1} - f_t`, and `TinyCoarseScout`'s 2 global self-attention blocks can broadcast the agent position into static high-contrast wall tokens. So `score_mlp` easily locks onto static walls/closed doors (which change norm per episode) rather than the moving agent.
  - **Root cause hypothesis (`status="D"` / `cos_H=0.997`):** 713 steps at `lr=5e-5` with `BatchNorm1d` + MLP projector may simply be too early for `SocaViT-Tiny` from scratch — we should verify whether `f_H` rises and `xy R^2` climbs cleanly over 2–3 epochs on a small subset **before** committing 8.8 hours.

---

## 2026-12-12 — Inline Visual Dashboards Across All 8 Kaggle & Colab Notebooks

### What Was Added
- Created [h_jepa/scripts/plot_notebook_summary.py](../h_jepa/scripts/plot_notebook_summary.py) to render crisp PNG figures into `OUTPUT_DIR` (archived in Kaggle `.zip` / Colab Google Drive) and display them inline in Jupyter via `IPython.display.Image`:
  1. **Efficiency Profile Bar Chart (`*_profile_bar.png`):** Peak VRAM (Alloc & Reserved, GB), median step latency (ms/step with p10–p90 bars), and Level-1 encoder GFLOPs across configs.
  2. **2×2 Training Dashboard (`*_train_dashboard.png`):** World-model losses, socaJEPA H1/H2 IDM/Gaze dynamics + `||grad gaze_head||`, read-only SADL health (`erank(H)`, `erank(Z)`, `f_H`), and GPU VRAM + `step_ms` from Lightning's `metrics.csv` + `train_efficiency.json`.
  3. **X-Ray & Planning Chart (`*_xray_eval.png`):** Pre-proj $H$ vs. Post-proj $Z_1$ GroupKFold-5 Ridge $R^2$, Gaze Entity Recall vs. Distractor Split Rate (with 62.5% Gate #4 target & 12.5% random-chance baselines), plus Planning SR%, SADL status, and H3 STE grad norm header.
  4. **QuadTree Split Overlays (`*_splits.png`):** Displayed inline directly below the charts (`8×8` coarse grid + highlighted `2×2` fine-split cells on live `o_t` and goal `o_goal`).
  5. **Zero-Shot OOD Distractor Curve (`*_ood_curve.png`):** Planning SR% vs. active distractor count $d$ in `fourroom_soca_ood_eval.ipynb`.
- Wired inline visuals into all 8 notebooks (AST-validated) and added `test_plot_notebook_summary_renders_all_dashboards` (`31` total unit tests).

---

## 2026-12-12 — First Kaggle `T4 x2` Smoke Run & Full End-to-End Script/Notebook Audit

### Empirical Milestone
- **FourRoom Mini (`100k` transitions, `1` epoch, `T4 x2` DDP, `batch_size=64/GPU` = `128` global, `SyncBatchNorm=True`, `16-mixed`, no gradient checkpointing)** trained cleanly in **`581.8s` (`9.70 min`)** with zero OOMs, and 5-task closed-loop `eval.py` (`FourRoomDistractors-v0`) completed end-to-end!
- Added `GpuVramAndThroughputCallback` (`h_jepa/models/socajepa/callbacks.py`) to log step/epoch GPU VRAM (`alloc`, `peak_alloc`, `peak_reserved`), `step_ms`, and `epoch_sec` into Lightning metrics and `<run_dir>/train_efficiency.json`.

### Mistakes Caught & Fixed (Full Pipeline Audit)
1. **CPU device check in `GpuVramAndThroughputCallback` (`5c5641c`):** Calling `torch.cuda.reset_peak_memory_stats(pl_module.device)` when `pl_module.device == cpu` inside a GPU environment raised `ValueError: Expected a cuda device, but got: cpu`. Guarded all CUDA stats calls with `torch.cuda.is_available() and torch.device(device).type == "cuda"` and enabled `sync_dist=True` on epoch-end system logs.
2. **Stale `droid_eval` import in `h_jepa/eval.py` (`ca661a1`):** Pruned DROID eval left `from droid_eval import run_clip_eval` at top of `eval.py`. Removed.
3. **Missing `hdf5plugin` before `h5py` (`1937534` + `add_pusht_block_ori.py`):** Reading Blosc/LZ4-compressed HDF5 datasets failed with `OSError: can't open directory (/usr/local/lib/plugin)`. Added `import hdf5plugin` before `import h5py` in `h_jepa/scripts/probe_latents.py`, `h_jepa/scripts/viz_socajepa.py`, and `scripts/data/add_pusht_block_ori.py`.
4. **`check_h3_ste_grad` inside `@torch.no_grad()` (`probe_latents.py`):** Decorating `evaluate_checkpoint` with `@torch.no_grad()` caused `loss.backward()` inside `check_h3_ste_grad` to fail with `RuntimeError: element 0 of tensors does not require grad`. Scoped `@torch.no_grad()` strictly to `_encode_frames`, wrapped `check_h3_ste_grad` in `torch.enable_grad()` with temporary `requires_grad_(True)` restoration.
5. **Cross-environment probing & visualization edge cases (`probe_latents.py`, `viz_socajepa.py`):**
   - Added AntMaze `FusionEncoder` support (`pixel_encoder.encode_info`) when `proprio` is absent.
   - Fixed FourRoom `_xy_to_coarse_cell` to normalize by exact `224.0` pixel bounds (`FourRoomEnv.IMG_SIZE = 224`) instead of batch max.
   - Added Push-T `state` fallback (`agent_xy = state[:, 0:2]`, `block_xy = state[:, 2:4]`) and Cube `observation` fallback (`block_pos = obs[:, 19:22]`, `effector_pos = obs[:, 12:15]`, `block_ori = obs[:, 22:28]`).
   - Made `viz_socajepa.py` skip gracefully on `Uniform-64`/`Uniform-256` checkpoints (no `split_indices_0`), guard `n_rows = len(frames) // 2`, and handle both `uint8` and float pixel ranges.
6. **Push-T validation `block_ori` & `PYTHON` env in dataset scripts:** Updated `scripts/download_datasets.sh` and `notebooks/kaggle/test/pusht_10k_smoke_test.ipynb` to run idempotent `add_pusht_block_ori.py` on **both** `pusht_expert_train.h5` and `pusht_expert_val.h5` (since `base/pusht.yaml` loads `block_ori` on both splits) and respect `${PYTHON:-python}` (`VENV_PY`).
7. **Eliminated DDP NCCL barrier timeout / T4 OOM risk & Colab duplicate 50-task eval:** Disabled in-trainer `planning_eval.run_on_train_end` and `final_probing_decoding_eval` inside `main_hjepa.py` across the full Kaggle & Colab notebooks, running `eval.py` once in a clean standalone single-GPU cell immediately after training exits.
8. **Verification Expanded (`30/30` tests passing):** Added `test_probe_latents_helpers_and_h3_grad_inside_no_grad` and `test_all_soca_configs_ddp_zero_unused_params` verifying all 11 Hydra configs perform full 2-level forward + backward with **zero unused trainable parameters** (DDP-safe) and all finite gradients.

---

## 2026-12-12 — Kaggle Python 3.13 Fix (`uv` Python 3.11 `.venv`), Trainer YAML Keys & Separated Config Cells

### Mistakes Caught & Fixed
- **Hydra struct error on `trainer.sync_batchnorm` / `trainer.limit_{train,val}_batches`:** `base/{fourroom,pusht,cube,ant}.yaml` did not declare `sync_batchnorm`, `limit_train_batches`, or `limit_val_batches` under `trainer:`, causing Hydra struct-mode override failure on Kaggle smoke test. Declared all three as `null` defaults in all 4 base YAMLs and filtered `None` keys out of `trainer_kwargs` in `main_hjepa.py`.
- **Kaggle default Python 3.13.16 rejected `h-jepa` (`requires-python = ">=3.11,<3.12"`):** Running `pip install -e ".[train,env]"` directly against Kaggle's system Python 3.13 failed immediately (and `stable-worldmodel`'s `labmaze` has no prebuilt Python 3.13 wheels).
- **Fix:** Updated all 8 Kaggle & Colab notebooks to install `uv` + `zstd`, create an isolated **Python 3.11 `.venv`** inside `<REPO_DIR>/.venv` via `uv venv --python 3.11`, install `.[train,env]` + `pytest` into it, prepend `.venv/bin` to `PATH`, and invoke `VENV_PY` / `VENV_PYTEST` for every training, eval, profiling, and probing command.
- **Notebook UX:** Separated all user-editable global configuration variables into a documented **Cell 1 (`User Configuration`)** across all 8 notebooks.

---

## 2026-12-12 — Kaggle End-of-Session Zip Export & `kaggle/test/` Smoke Notebooks (`5665e83`, `e7e0b5f`)

### What Was Done
- Connected repo to `https://github.com/hanriman/socaJEPA.git` (`main`) and updated all 8 notebooks (`5` Kaggle + `3` Colab) to clone/pull from `hanriman/socaJEPA`.
- Added notebook-level start/end/total-elapsed timers and per-cell start/end/elapsed timers across every code cell in all 8 notebooks.
- Configured all 3 Colab `L4` notebooks (`pusht`, `cube`, `antmaze`) to mount Google Drive and persist checkpoints, profiles, X-rays, and split overlays under `MyDrive/Document/research/socaJEPA`.
- Updated all Kaggle `T4 x2` notebooks to store repo clones and multi-GB `.h5` datasets in `/tmp/` (avoiding Kaggle's 20 GB `/kaggle/working` cap) and package checkpoints, logs, profiles, X-rays, and PNG overlays into `/kaggle/working/socaJEPA_<tag>_<timestamp>.zip` at session end.
- Added two fast Kaggle smoke/pilot notebooks in `notebooks/kaggle/test/`:
  - `pusht_10k_smoke_test.ipynb` using `Hanifanrn/pusht-10k` (`pusht_expert_train.h5.zst` + `pusht_expert_val.h5`).
  - `fourroom_mini_smoke_test.ipynb` (`100k`-transition subset, `1` epoch, `5` eval tasks).

### Mistakes Caught & Fixed
- **IPython `!` inside `if` blocks broke Python AST check:** Using `!git clone` directly inside `if not REPO_DIR.exists():` failed `ast.parse` validation when stripping shell magics. Replaced all shell invocations inside notebooks with `subprocess.run(..., check=True)`, so all 8 notebooks pass strict Python 3.11 `ast.parse`.

---

## 2026-12-12 — Full 5-Phase Codebase Implementation & CPU Verification (`d4575c6`..`d2bcd53`)

### Key Implementation Choices
1. **Base Codebase (`kevinghst/H-JEPA` over `CleanJepa`):** Audited `HappyFox001/CleanJepa` and rejected it as a base because its `HJEPAWorldModel` uses a different `ActionEmbedder`, lacks proprioception fusion (needed for AntMaze), lacks `FourRoomDistractors` / `Visual AntMaze` eval presets, and breaks parity with the 12 official `jepa-world-models/h-jepa` checkpoints. Built directly on `kevinghst/H-JEPA` and adapted `CleanJepa`'s CUDA-synced profiling protocol (`bench_vram_speed.py`) and read-only `SADL` health metrics (`diagnostics.py`).
2. **Decoupled `TinyCoarseScout` Stem:** Gave `TinyCoarseScout` (`dim=96`, 2 blocks, 3 heads) its own lightweight `Conv2d(3, 96, P, P)` over the `2×` avg-pooled coarse image (~0.9% overhead) instead of sharing ViT-Tiny's `patch_proj`. This prevents H1 IDM gradients from leaking into ViT-Tiny's visual patch projection and keeps the `IDM-Only` (`ste_enabled=False`) ablation 100% unconfounded.
3. **Bit-Exact FP16/BF16 H3 STE Formulation:** Implemented the Fine-Minus-Coarse STE bridge as `x_f_sel + (p_sel - p_sel.detach()) * (x_f_sel - x_c_sel)` instead of `x_c_sel + (1 + p_sel - p_sel.detach()) * (x_f_sel - x_c_sel)`. Both have identical analytical gradients (`∂x_tilde/∂p = x_f - x_c`), while the former avoids FP16/BF16 cancellation rounding error so forward passes are bit-exact native fine patches.
4. **Arena-Centered Continuous 2D SR-RoPE Frequency Scale:** Verified from `aViT` (`avit/canvas.py`) that `[-1, 1]^2` scene positions are multiplied by `rope_scale = 8.0` with `rope_base = 100.0`, placing coordinates in `[-8, 8]` (1 unit = 1 fine patch on a `16×16` grid) with wavelengths spanning `1..100` fine patches. Kept SR-RoPE, `GeomPosMLP`, `GazeHead`, Top-$m$, and `CoarseAttentionIDM` strictly in FP32.
5. **Temporal Alignment Under `sparse_level1_encode=True`:** Upstream `HJEPA._encode_level1` encodes a sparse union of frames needed by L1 and L2 (whose slots include non-adjacent strided frames). Scattered `scout_feats`, `gaze_logits`, `split_indices`, and `pre_proj` back onto the full clip timeline and cropped them with Level 1's `crop_starts[1]` so H1 (`IDM`) and H2 (`Gaze KL`) run strictly on true consecutive `(t, t+1)` Level-1 transitions paired with `action_level1[:, t]`.
6. **Generic Resolution Support (`P = H / 16`):** Parameterized `QuadTreeTokenizer` and `SocaViT` by `P = image_size // 16` so the exact same `8×8` coarse + `16×16` fine (`64 + 32 = 96` tokens) architecture runs on both `224×224 (P=14)` (FourRoom, Push-T, Cube) and `64×64 (P=4, use_proprio=true)` (Visual AntMaze via `FusionEncoder`).
7. **Ported `foveaJEPA` Infra Fixes:** Fast fork-safe per-frame `h5py` reader (`stable_worldmodel/data/dataset.py`, avoiding `65–110×` strided hyperslab slowdown), FP32 `SIGReg` with rank-0 `broadcast(A)` + coalesced STE `all_reduce`, `GradClipModule` `GradScaler.unscale_()`, DDP lockstep non-finite `all_reduce(MAX)`, and auto `sync_batchnorm=True` on multi-GPU DDP.

### Mistakes Caught & Fixed During Build
- **`transformers` v6 `activation_checkpointing_enable` kwarg mismatch:** Initially passed `gradient_checkpointing_kwargs` to `model.activation_checkpointing_enable(...)` in `h_jepa/models/encoders/hf_vit.py`, raising `TypeError`. Fixed to `activation_checkpointing_kwargs={"use_reentrant": False}` (keeping `gradient_checkpointing_kwargs` on the fallback branch).
- **Eager `h5py` / `matplotlib` top-level imports in diagnostic scripts:** Blocked running unit-level verification of `probe_latents.py` and `viz_socajepa.py` in minimal CPU venvs without `h5py`. Converted to lazy imports inside HDF5/plotting functions.
- **Missing `HJEPA_HOME` fallbacks in upstream eval/probing YAMLs:** Upstream `h_jepa/config/{eval,probing}/*.yaml` used `${oc.env:HJEPA_HOME}` without a default, crashing Hydra composition if unset. Added `${oc.env:HJEPA_HOME,${oc.env:HOME}/.stable_worldmodel}` across all 12 files.

### Initial Findings (CPU Verification & Profiling)
- **Unit tests (`h_jepa/tests/test_socajepa.py`):** **17 / 17 passed**, confirming pixel-to-quadrant alignment, FP32 SR-RoPE autocast safety, exact token counts (`97 / 89 / 65`) on `224×224` & `64×64`, eval determinism, Stage-0 Gate #2 dual gradient flow (H3 STE alone + H1/H2 IDM with stop-grad + exact zero WM grad in `IDM-Only`), `sparse_level1_encode` temporal alignment, AntMaze `FusionEncoder` E2E backward, gradient checkpointing parity, SADL `N/O/D/C` classification, and composition of all 27 Hydra YAMLs.
- **Measured Level-1 GFLOPs & Step Speed (`bench_vram_speed.py`, CPU `batch_size=2`):**
  - `fourroom_hjepa_l2` (`Uniform-256`): `16.48M` params · `3.395 GFLOPs` · `3418.7 ms/step`
  - `fourroom_hjepa_l2_soca96` (`socaJEPA-96`): `16.83M` params (`+2.1%`) · **`1.231 GFLOPs` (`2.76×` lower)** · **`1550.4 ms/step` (`2.21×` faster)**
  - `fourroom_hjepa_l2_uniform64` (`Uniform-64`): `16.44M` params · `0.745 GFLOPs` · `924.1 ms/step`

---

## 2026-12-11 to 2026-12-12 — Spec Refinement & Budget Optimization (`spec.md` v2 → v4)

### Design Decisions & Rationale
1. **Seeds `{42, 43, 44}` (not `{0, 42, 3072}`):** Verified directly in `H-JEPA/docs/RESULTS.md` and `train_all.sh` that official H-JEPA trains and evaluates on seeds `42, 43, 44` with paired planner seed = model seed (`3072` was from SADL / AntMaze data generation).
2. **Uniform `H-JEPA L2` Across All 4 Benchmarks:** Prior `foveaJEPA` counterfactual diagnostics proved the **Sharp-Wall Paradox** at `L=1` (`20%` vs `46%` under flat `H=23` GD because sharper hard walls create a non-convex basin, unlocked to `92.0%` at `L=2`). Standardizing all 4 tasks to `H-JEPA L2` avoids the L1 paradox, saves `~1.6×` VRAM/time over `L=3`, and gives exact 1-to-1 parity against official Figure-6 `H-JEPA 2` checkpoints (`81.3%`, `45.3%`, `47.3%`, `39.3%`).
3. **Vanilla `BatchNorm1d(2048)` + `SIGReg` (Deferred `LayerNorm` + `SADL` Training):** Keeping upstream `BatchNorm1d` + `SIGReg` lets all **12 official `Uniform-256` checkpoints** be downloaded from `jepa-world-models/h-jepa` (**0 `Uniform-256` training runs**), while still logging read-only SADL health metrics (`erank(H)`, `erank(Z)`, `f_H`, `N/O/D/C`) at zero training cost.
4. **Solo-MSc 19-Run Budget (Cut from 58 → 19 Runs):** Kept full 3-seed error bars (`42, 43, 44`) for `socaJEPA-96` vs. downloaded `Uniform-256` across all 4 benchmarks (12 runs), seed-42 `Uniform-64` & `Random-Split-96` controls on FourRoom + Push-T (4 runs), and 3 surgical single-env ablations (`QuadTree-A 88` & `STE-Only` on FourRoom; `IDM-Only` on Push-T). Locked **Kaggle `T4 x2`** for FourRoom (7 runs) and **Colab `L4`** (`bf16-mixed`, native `batch_size=128`) for Push-T, Cube, and AntMaze (12 runs).
5. **FourRoom OOD Split:** Carried over `foveaJEPA`'s OOD lesson — separate `blue d=0..5` clutter-count scaling from multi-color `d=3, d=5` to catch any single-channel Red shortcut in single-frame `g_phi`.

---

## Stage-0 Go/No-Go Gate Checklist (FourRoom `L2`, Kaggle `T4 x2`, Seed `42`)

- [x] **Gate 1 — Efficiency Win:** `socaJEPA-96` lower peak VRAM & faster ms/step than `Uniform-256` at matched batch size on `T4` *(T4 `bs=64 fp16`, `20261213_192259`: `4.66` vs `9.59 GB` = `-51.4%` VRAM, `398.1` vs `603.0 ms/step` = `1.51×` faster, `1.231` vs `3.395` GFLOPs = `2.76×` lower)*.
- [x] **Gate 2 — Dual Gradient Flow:** Both H1/H2 (`IDM -> KL`) and H3 (`STE`, checked with `lambda_gaze=0`) non-zero & finite *(T4 mini run verified: H1/H2 `||g gaze||` / `||g scout||` active with `gaze_kl` dropping `3.2 -> 1.3`, H3 STE `||grad|| = 7.80e-6 > 0`)*.
- [ ] **Gate 3 — Healthy Latents:** Read-only SADL `status not in {"D", "C"}` with `cos_Z < 0.05` and `erank(H)`/`erank(Z)` tracking the official `Uniform-256` anchor (`erank(H)=42.67`, `erank(Z)=83.63`, `f_H=0.1538`, `status="O"`; no `f_H >= 0.5` requirement) *(pending full Stage-0 run; mini run gave `status=O, f_H=0.005, erank(Z)=28.6`)*.
- [x] **Gate 4 — Emergent Lock-On:** Agent cell recall `> 62.5%` on live `o_t` and single-frame `o_goal` *(latest mini run `20261213_100813`: **`99.96%` live exact / `100.0%` goal exact**, `6.89%` distractor split rate)*.
- [ ] **Gate 5 — Planning Integrity:** Beats `Uniform-64` & `Random-Split-96`, competitive with downloaded `Uniform-256` (`81.3 ± 6.7%`).

---

## 19-Run Execution Tracker

| # | Stage | Env | Platform | Config | Seed | Status | SR% (50 tasks) | Peak VRAM (GB) | ms/step | `erank(H)` / `f_H` | Agent Recall (`o_t` / `o_goal`) |
| :---: | --- | --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Stage 0 | FourRoom | Kaggle `T4 x2` | `fourroom_hjepa_l2_soca96` | 42 | pending | — | — | — | — | — |
| 2 | Stage 0 | FourRoom | Kaggle `T4 x2` | `fourroom_hjepa_l2_uniform64` | 42 | pending | — | — | — | — | — |
| 3 | Stage 0 | FourRoom | Kaggle `T4 x2` | `fourroom_hjepa_l2_rand96` | 42 | pending | — | — | — | — | — |
| 4 | Stage 1 | FourRoom | Kaggle `T4 x2` | `fourroom_hjepa_l2_qta88` | 42 | pending | — | — | — | — | — |
| 5 | Stage 1 | FourRoom | Kaggle `T4 x2` | `fourroom_hjepa_l2_ste_only` | 42 | pending | — | — | — | — | — |
| 6 | Stage 1 | Push-T | Colab `L4` | `pusht_hjepa_l2_soca96` | 42 | pending | — | — | — | — | — |
| 7 | Stage 1 | Push-T | Colab `L4` | `pusht_hjepa_l2_uniform64` | 42 | pending | — | — | — | — | — |
| 8 | Stage 1 | Push-T | Colab `L4` | `pusht_hjepa_l2_rand96` | 42 | pending | — | — | — | — | — |
| 9 | Stage 1 | Push-T | Colab `L4` | `pusht_hjepa_l2_idm_only` | 42 | pending | — | — | — | — | — |
| 10 | Stage 2 | FourRoom | Kaggle `T4 x2` | `fourroom_hjepa_l2_soca96` | 43 | pending | — | — | — | — | — |
| 11 | Stage 2 | FourRoom | Kaggle `T4 x2` | `fourroom_hjepa_l2_soca96` | 44 | pending | — | — | — | — | — |
| 12 | Stage 2 | Push-T | Colab `L4` | `pusht_hjepa_l2_soca96` | 43 | pending | — | — | — | — | — |
| 13 | Stage 2 | Push-T | Colab `L4` | `pusht_hjepa_l2_soca96` | 44 | pending | — | — | — | — | — |
| 14 | Stage 2 | Cube | Colab `L4` | `cube_hjepa_l2_soca96` | 42 | pending | — | — | — | — | — |
| 15 | Stage 2 | Cube | Colab `L4` | `cube_hjepa_l2_soca96` | 43 | pending | — | — | — | — | — |
| 16 | Stage 2 | Cube | Colab `L4` | `cube_hjepa_l2_soca96` | 44 | pending | — | — | — | — | — |
| 17 | Stage 2 | AntMaze | Colab `L4` | `ant_hjepa_l2_soca96` | 42 | pending | — | — | — | — | — |
| 18 | Stage 2 | AntMaze | Colab `L4` | `ant_hjepa_l2_soca96` | 43 | pending | — | — | — | — | — |
| 19 | Stage 2 | AntMaze | Colab `L4` | `ant_hjepa_l2_soca96` | 44 | pending | — | — | — | — | — |

*Official downloaded `Uniform-256` (`H-JEPA 2`) paper anchors (seeds `42, 43, 44`): FourRoom `81.3 ± 6.7%`, Push-T `45.3 ± 1.3%`, OGBench Cube `47.3 ± 2.7%`, Visual AntMaze `39.3 ± 3.7%`.*
