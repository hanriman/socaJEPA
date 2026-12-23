# socaJEPA

**Self-Supervised Object-Centric Active JEPA** — replaces H-JEPA's uniform $16 \times 16$ (`256`-token) Level-1 ViT-Tiny stem with an action-grounded, stateless 2-level **QuadTree-B tokenizer** at a strictly fixed **`96`-token** budget (`64` coarse + `32` fine; `2.67×` shorter sequence, `2.76×` fewer Level-1 encoder GFLOPs) with zero custom sparse CUDA kernels, pretrained teachers, or external detectors.

Built directly on upstream [`kevinghst/H-JEPA`](https://github.com/kevinghst/H-JEPA) (`H-JEPA L2`) for exact 1-to-1 comparison against official pretrained `H-JEPA 2` (`Uniform-256`) checkpoints (`jepa-world-models/h-jepa`, seeds `42, 43, 44`).

Trained **socaJEPA** checkpoints (public, no token required) are hosted at [`Hanifanrn/socaJEPA`](https://huggingface.co/Hanifanrn/socaJEPA).

See [docs/spec.md](docs/spec.md) for the complete technical specification, [docs/RESULTS.md](docs/RESULTS.md) for compiled result tables and metrics, and [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) for the 19-run tracker.

## Architecture Highlights

- **Dual-resolution frame-aligned patchification:** `8×8 = 64` coarse cells (`2×` avg-pooled) + `16×16 = 256` fine patches via shared `Conv2d` (`P = H / 16`: `P = 14` on `224×224`, `P = 4` on `64×64` AntMaze).
- **Tiny Separate Coarse Scout & 1-Frame Gaze Head:** Decoupled 2-block Transformer (`dim = 96`, 3 heads) + FP32 per-cell MLP $g_\phi \mapsto l_t \in \mathbb{R}^{64}$ (identical forward pass for live $o_t$ and static goal $o_{\text{goal}}$).
- **QuadTree-B Append (`96` tokens) + H1/H2/H3 Gradient Highways:**
  - **H1 (`CoarseAttentionIDM`, $\lambda_{\text{IDM}} = 0.1$):** Attention-pooled consecutive coarse scout maps $(F_t, F_{t+1}) \mapsto a_t$ aligned strictly to Level-1 consecutive crops under `sparse_level1_encode=True`. Cells are scored on temporal change $[\Delta, |\Delta|]$ plus a learnable per-frame **relative-motion z-score prior** (`init = 1.0` static camera; `0.0` moving-camera AntMaze), breaking the 64-way softmax dilution barrier from step 0.
  - **H2 (`Gaze KL`, $\lambda_{\text{gaze}} = 0.02$):** Distills $\text{sg}(w_t^{\text{IDM}})$ into single-frame $\hat{w}_t = \text{softmax}(l_t)$.
  - **H3 (`Fine-Minus-Coarse STE`):** Bit-exact native fine patches forward using mean-centered FP32 $\tilde{p}_{t,i} = \sigma(l_{t,i} - \bar{l}_t)$; world-model gradients flow into $g_\phi$ to discover stationary manipulable objects (T-block, cube, doorways).
- **Positional Encodings (`learned_quadtree` notebook default & `sr_rope` YAML default):** `"learned_quadtree"` uses factorized additive QuadTree embeddings (`cls_pos`, `coarse_pos`, `quadrant_pos`, `scale_embed`) and is now the default across all training, smoke, and eval notebooks; `"sr_rope"` uses strictly FP32 non-aliased continuous 2D SR-RoPE (`rope_scale = 8.0, rope_base = 100.0`, wavelengths `[1.33, 100.0]`) + zero-init FP32 `GeomPosMLP` and remains the base YAML default for backward compatibility. Both run inside a stateless 12-block ViT-Tiny with native PyTorch SDPA.

## Quickstart

```bash
# Install
pip install -e ".[train,env]"
export HJEPA_HOME=/path/to/hjepa_data

# Download datasets, official 50-task eval trajectories, and official H-JEPA 2 Uniform-256 checkpoints
ENVS="fourroom" bash scripts/download_datasets.sh
ENVS="fourroom" bash scripts/download_eval_trajs.sh
ENVS="fourroom" SEEDS="42 43 44" bash scripts/download_pretrained_ckpt.sh

# Download or publish trained socaJEPA checkpoints (public, no token required)
python -c "from huggingface_hub import snapshot_download; snapshot_download('Hanifanrn/socaJEPA', allow_patterns=['ckpts/fourroom/fourroom_hjepa_l2_soca96/seed42/**'], local_dir='$HJEPA_HOME')"
python scripts/upload_ckpts_hf.py --repo-id Hanifanrn/socaJEPA --dry-run

# Profile Uniform-256 vs. socaJEPA-96 VRAM, ms/step, and Level-1 GFLOPs
python h_jepa/scripts/bench_vram_speed.py \
  --configs fourroom_hjepa_l2 fourroom_hjepa_l2_soca96 fourroom_hjepa_l2_uniform64 \
  --batch-size 64 --amp fp16

# Train socaJEPA-96 on FourRoom L2 (Seed 42)
cd h_jepa
python main_hjepa.py --config-name fourroom_hjepa_l2_soca96 seed=42

# Offline probing, SADL health diagnostics, Gaze Recall, and split visualization
cd ..
python h_jepa/scripts/probe_latents.py --ckpt <ckpt> --h5 <val.h5> --env fourroom
python h_jepa/scripts/viz_socajepa.py --ckpt <ckpt> --h5 <val.h5> --out outputs/splits.png

# Run unit tests (5 focused modules in h_jepa/tests/)
pytest h_jepa/tests -v
```

> **Data note (FourRoom):** the official `val`, `probing`, and `probing_val` files are prefixes of the same `fourroom_tp35_d1` collection seed, so world-model training sees a substantial fraction of val frames, probing heads evaluate on a prefix of their own training file, and the 50 official planning tasks come from val. Probe/decoding $R^2$ are decodability diagnostics, not held-out generalization, and absolute planning SR is optimistic vs. a disjoint benchmark; paired/relative comparisons remain valid because all arms use the same files and tasks. Details in [docs/spec.md §4.2](docs/spec.md#42-benchmarks-uniform-h-jepa-l2-anchors-seeds--platform-allocation).

## Notebooks

- **Colab (`{fourroom,pusht,cube,antmaze}/<env>_{train,eval}.ipynb` — uniform `bf16-mixed` `bs = 128` on `L4` for training; `T4`/`L4` with `VAL_ONLY=1` for eval, local SSD + Google Drive persistence):**
  - `notebooks/colab/fourroom/` — `fourroom_train.ipynb`, `fourroom_eval.ipynb` *(50-task planning, X-ray, split overlays, & RQ4 OOD `d=0..5`)*
  - `notebooks/colab/pusht/` — `pusht_train.ipynb`, `pusht_eval.ipynb`, `pusht_diagnostics.ipynb`
  - `notebooks/colab/cube/` — `cube_train.ipynb`, `cube_eval.ipynb`
  - `notebooks/colab/antmaze/` — `antmaze_train.ipynb`, `antmaze_eval.ipynb`
- **Kaggle `T4 x2` (Single-arm mini smoke tests, fast pilots & standalone eval):**
  - `notebooks/kaggle/test/fourroom_mini_smoke_test.ipynb` *(fast 100k/250k-transition FourRoom mini smoke test; defaults `POS_MODE = "learned_quadtree"`, `READOUT_MODE = "cls"`)*
  - `notebooks/kaggle/test/pusht_10k_smoke_test.ipynb` *(1 arm per session via `Hanifanrn/pusht-10k`; defaults `POS_MODE = "learned_quadtree"`, `READOUT_MODE = "cls"`, toggleable to `"sr_rope"` / `"attn_pool"`, includes `probe_deep.py`)*
  - `notebooks/kaggle/test/fourroom_eval_only.ipynb` *(standalone FourRoom `L2` eval + zero-shot RQ4 OOD `d=0..5` sweep pulling directly from public `Hanifanrn/socaJEPA` + official `jepa-world-models/h-jepa`, no token required)*
  - `notebooks/kaggle/test/pusht_eval_only.ipynb` *(standalone Push-T 50-task eval-only runner with pinned `pymunk==7.3.0`; defaults to public `Hanifanrn/socaJEPA` via `HF_CKPT_SUBDIR`)*

### Notebook Runtime Notes

- All global settings live in **Cell 1 (`User Configuration`)**; every cell prints start/end/elapsed times.
- All training and smoke notebooks default to **`POS_MODE = "learned_quadtree"`** and **`READOUT_MODE = "cls"`** and pin official H-JEPA package versions (**`torch==2.7.1+cu128`** on Colab, with automatic driver fallback to PyPI `torch==2.7.1` on Kaggle, plus `pymunk==7.3.0`, `mujoco==3.14.0`, `ogbench==1.2.1`, and `stable-pretraining==0.1.7`).
- Each notebook builds an isolated **Python 3.11 `uv` venv** (Kaggle/Colab default to 3.12/3.13).
- All subprocesses run through a streaming **`run_cmd()`** helper — never plain `subprocess.run`, which can deadlock on Jupyter's 64 KB stdout pipe.
- Colab notebooks stream HDF5 datasets from local SSD (`/content/hjepa_data`) with `ckpts` symlinked to Google Drive (`MyDrive/Document/research/socaJEPA/ckpts`) for persistent checkpoints & explicit resume (`RESUME_MODE = "fresh"` vs. `"resume"`, no `"auto"`, verified by `h_jepa/scripts/check_resume_guardrail.py` before dataset download). Each `<env>_eval.ipynb` supports `EVAL_MODELS × SEEDS` sweeps on `T4` or `L4` using `VAL_ONLY=1` (skipping multi-GB training files).
- Kaggle defaults: `NUM_WORKERS = 2` per GPU (4 vCPUs on `T4 x2`); DataLoaders use the `spawn` start method.
- Inline visuals (efficiency bars, training dashboard, X-ray chart, split overlays, 3-panel RQ4 OOD curve) are rendered by `h_jepa/scripts/plot_notebook_summary.py`. On Colab, every run is self-contained inside `ckpts/<env>/<model>/seed<seed>/outputs/` (profiles, dashboards, X-rays, `ood/`, `diagnostics/`) via `h_jepa/scripts/run_paths.py`; no shared top-level `outputs/` directory is written (multi-model Push-T diagnostic summaries go to `ckpts/pusht/_diagnostics/`).
