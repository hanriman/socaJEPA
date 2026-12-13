# socaJEPA

**Self-Supervised Object-Centric Active JEPA** — replaces H-JEPA's uniform $16 \times 16$ (`256`-token) Level-1 ViT-Tiny stem with an action-grounded, stateless 2-level **QuadTree-B tokenizer** at a strictly fixed **`96`-token** budget (`64` coarse + `32` fine; `2.67×` shorter sequence, `2.76×` fewer Level-1 encoder GFLOPs) with zero custom sparse CUDA kernels, pretrained teachers, or external detectors.

Built directly on upstream [`kevinghst/H-JEPA`](https://github.com/kevinghst/H-JEPA) (`H-JEPA L2`) for exact 1-to-1 comparison against official pretrained `H-JEPA 2` (`Uniform-256`) checkpoints (`jepa-world-models/h-jepa`, seeds `42, 43, 44`).

See [docs/spec.md](docs/spec.md) for the complete technical specification and [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md) for the 19-run tracker.

## Architecture Highlights

- **Dual-resolution frame-aligned patchification:** `8×8 = 64` coarse cells (`2×` avg-pooled) + `16×16 = 256` fine patches via shared `Conv2d` (`P = H / 16`: `P = 14` on `224×224`, `P = 4` on `64×64` AntMaze).
- **Tiny Separate Coarse Scout & 1-Frame Gaze Head:** Decoupled 2-block Transformer (`dim = 96`, 3 heads) + FP32 per-cell MLP $g_\phi \mapsto l_t \in \mathbb{R}^{64}$ (identical forward pass for live $o_t$ and static goal $o_{\text{goal}}$).
- **QuadTree-B Append (`96` tokens) + H1/H2/H3 Gradient Highways:**
  - **H1 (`CoarseAttentionIDM`, $\lambda_{\text{IDM}} = 0.1$):** Attention-pooled consecutive coarse scout maps $(F_t, F_{t+1}) \mapsto a_t$ aligned strictly to Level-1 consecutive crops under `sparse_level1_encode=True`. Cells are scored on temporal change $[\Delta, |\Delta|]$ plus a learnable per-frame **relative-motion z-score prior** (`init = 1.0` static camera; `0.0` moving-camera AntMaze), breaking the 64-way softmax dilution barrier from step 0.
  - **H2 (`Gaze KL`, $\lambda_{\text{gaze}} = 0.02$):** Distills $\text{sg}(w_t^{\text{IDM}})$ into single-frame $\hat{w}_t = \text{softmax}(l_t)$.
  - **H3 (`Fine-Minus-Coarse STE`):** Bit-exact native fine patches forward using mean-centered FP32 $\tilde{p}_{t,i} = \sigma(l_{t,i} - \bar{l}_t)$; world-model gradients flow into $g_\phi$ to discover stationary manipulable objects (T-block, cube, doorways).
- **Arena-Centered Continuous SR-RoPE & `GeomPosMLP`:** Strictly FP32 non-aliased continuous 2D SR-RoPE (`rope_scale = 8.0, rope_base = 100.0`, wavelengths `[1.33, 100.0]`) + zero-init FP32 geometry residual MLP inside a stateless 12-block ViT-Tiny with native PyTorch SDPA.

## Quickstart

```bash
# Install
pip install -e ".[train,env]"
export HJEPA_HOME=/path/to/hjepa_data

# Download datasets, official 50-task eval trajectories, and official H-JEPA 2 Uniform-256 checkpoints
ENVS="fourroom" bash scripts/download_datasets.sh
ENVS="fourroom" bash scripts/download_eval_trajs.sh
ENVS="fourroom" SEEDS="42 43 44" bash scripts/download_pretrained_ckpt.sh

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

# Run unit tests
pytest h_jepa/tests/test_socajepa.py -v
```

> **Data note (FourRoom):** the official `val`, `probing`, and `probing_val` files are prefixes of the same `fourroom_tp35_d1` collection seed, so world-model training sees a substantial fraction of val frames, probing heads evaluate on a prefix of their own training file, and the 50 official planning tasks come from val. Probe/decoding $R^2$ are decodability diagnostics, not held-out generalization, and absolute planning SR is optimistic vs. a disjoint benchmark; paired/relative comparisons remain valid because all arms use the same files and tasks. Details in [docs/spec.md §4.2](docs/spec.md#42-benchmarks-uniform-h-jepa-l2-anchors-seeds--platform-allocation).

## Notebooks

- **Kaggle `T4 x2` (FourRoom `L2`, 7 runs — auto-zips outputs at session end):**
  - `notebooks/kaggle/fourroom_stage0_gate.ipynb`
  - `notebooks/kaggle/fourroom_soca_train.ipynb`
  - `notebooks/kaggle/fourroom_soca_ood_eval.ipynb`
  - `notebooks/kaggle/test/pusht_10k_smoke_test.ipynb` *(fast Push-T 10k pilot via `Hanifanrn/pusht-10k`)*
  - `notebooks/kaggle/test/fourroom_mini_smoke_test.ipynb` *(fast 100k-transition FourRoom mini smoke test)*
- **Colab `L4` (Push-T, Cube, AntMaze `L2`, 12 runs):**
  - `notebooks/colab/pusht_soca_l2.ipynb`
  - `notebooks/colab/cube_soca_l2.ipynb`
  - `notebooks/colab/antmaze_soca_l2.ipynb`

### Notebook Runtime Notes

- All global settings live in **Cell 1 (`User Configuration`)**; every cell prints start/end/elapsed times.
- Each notebook builds an isolated **Python 3.11 `uv` venv** (Kaggle/Colab default to 3.12/3.13).
- All subprocesses run through a streaming **`run_cmd()`** helper — never plain `subprocess.run`, which can deadlock on Jupyter's 64 KB stdout pipe.
- Kaggle defaults: `NUM_WORKERS = 2` per GPU (4 vCPUs on `T4 x2`); DataLoaders use the `spawn` start method.
- Inline visuals (efficiency bars, training dashboard, X-ray chart, split overlays) are rendered by `h_jepa/scripts/plot_notebook_summary.py` and saved to the outputs folder / zip.
