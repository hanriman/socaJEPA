# socaJEPA: Technical & Experimental Specification (v4.1)

**socaJEPA** (*Self-Supervised Object-Centric Active JEPA*) is a standalone self-supervised visual world-modeling architecture that replaces the uniform $16 \times 16$ (`256`-token) Level-1 Vision Transformer stem of H-JEPA with an **action-grounded, top-down 2-level QuadTree-B tokenizer** operating at a strictly fixed **`96`-token** budget ($2.67\times$ shorter sequence length). It achieves substantial VRAM and runtime reduction directly at the input tokenizer without pretrained teachers, external object detectors, reinforcement learning policies, custom sparse CUDA kernels, or $O(N^2)$ bottom-up clustering.

To keep tokenization as the sole variable, avoid the Level-1 *Sharp-Wall Paradox* on maze planning, and maximize compute efficiency on `T4`/`L4` hardware, **all four benchmarks use a uniform 2-level hierarchy (`H-JEPA L2`) with unmodified upstream `BatchNorm1d(2048)` heads and `SIGReg` objective**. This enables direct 1-to-1 apples-to-apples comparison against all **12 official `H-JEPA 2` (`Uniform-256`) checkpoints** downloaded from Hugging Face (`jepa-world-models/h-jepa`, seeds `42, 43, 44`), eliminating all `Uniform-256` full training runs. *(Hidden-layer `LayerNorm` + `SADL` training, photometric dark-floor OOD sweeps, and optional `L3` depth-scaling checks are deferred to future work; lightweight read-only representation-rank diagnostics `erank(H)`, `erank(Z)`, and $f_H$ are still logged at zero training cost.)*

---

## 1. Core Claim & Related Work Positioning

Visual world models such as LeWorldModel (LeWM) and H-JEPA spend 80%–95% of their Level-1 ViT-Tiny compute encoding static walls, floors, and arena backgrounds at native patch resolution. Prior adaptive vision architectures each leave a distinct gap for self-supervised world modeling:

* **DePatch / DPT (Chen et al., 2021):** Replaces fixed grid patches with learnable rectangular offsets and scales via bilinear interpolation at stages 2–4 of a pyramid ViT, preserving local object semantics while keeping a fixed token count per stage and relying on supervised recognition objectives.
* **Deformable Attention Transformer — DAT (Xia et al., 2022):** Learns shared, data-dependent deformed key/value sampling points inside deep self-attention layers (Stages 3–4 of a 4-stage pyramid), keeping all dense query tokens across every projection and FFN.
* **QuadTree Attention (Tang et al., 2022):** Performs top-$K$ coarse-to-fine attention over multi-scale $Q, K, V$ pyramids and shows that overlapping coarse-plus-fine aggregation (**QuadTree-B**) consistently outperforms non-overlapping replacement (**QuadTree-A**); however, it retains all $N$ tokens through the network and requires custom per-query sparse CUDA kernels.
* **Hierarchical Diffusion Transformers — HiT (Wu et al., 2026):** Extends dynamic chunking (H-Net; Hwang et al., 2025) to 2D pixel-space diffusion via progressive bottom-up $O(N^2)$ pairwise affinity average-linkage grouping and all-token soft pooling; while effective in generative U-Nets, its sequential $O(N^2)$ merge trees and dense FP32 soft-pooling matrices inflate peak VRAM and stall throughput on noisy frames in encoder-only SSL.
* **Active Vision Transformers — aViT (Fry et al., 2026):** Moves multi-scale quadtree foveation to the input tokenizer with scene-relative positional embeddings (SR-RoPE from CanViT; Berreby et al., 2026) to slash token count before Block 1, but trains via dense teacher-student distillation from a frozen full-resolution ViT and relies on external policies or detectors (e.g., YOLO11) at inference.
* **Foveated Active Vision System — FoAViS (Hassler et al., 2026):** Demonstrates that co-training a fixation policy jointly with visual representations outperforms uniform random glimpse training, but relies on supervised classification/segmentation labels, log-polar CNN/ConvLSTM backbones, and single sequential fixations.

**socaJEPA** unifies these insights cleanly: it moves **QuadTree-B coarse-to-fine top-$m$ selection** directly into a **purely self-supervised, stateless world-model tokenizer** (`64` coarse background cells + `32` fine fovea patches = `96` dense tokens), grounds focus emergence via a **Coarse IDM + Fine-Minus-Coarse STE bridge**, and plugs directly into unmodified upstream **2-level H-JEPA (`H-JEPA L2`)**.

### Research Questions

* **RQ1 (Accuracy-per-VRAM Pareto Frontier):** Across FourRoomDistractors, Push-T, OGBench Cube, and Visual AntMaze under uniform **`H-JEPA L2`** on upstream seeds `{42, 43, 44}`, can `socaJEPA-96` match or exceed the closed-loop planning success of official `Uniform-256` `H-JEPA 2` while substantially reducing peak training VRAM and epoch wall-clock time?
* **RQ2 (Emergent Multi-Region Focus Without Detectors):** Does combining Coarse IDM action grounding (H1/H2) with the Fine-Minus-Coarse STE bridge (H3) outperform `Random-Split-96` and `Uniform-64`, and spontaneously allocate fine tokens across *multiple disconnected regions* (e.g., moving pusher and stationary T-block in Push-T; gripper and cube in OGBench Cube)?
* **RQ3 (Wall Sharpness & Motion Preservation):** Does QuadTree-B Append (`64 + 32 = 96` tokens) with frame-aligned grid splits and arena-centered geometry preserve thin maze walls and fine object velocity better than QuadTree-A Replace (`88` tokens)?
* **RQ4 (Zero-Shot OOD Distractor Robustness):** Under unseen uncontrollable distractors (`d0..d5` — separating pure clutter count from unseen colors), does `socaJEPA-96` maintain higher planning success, lower distractor leakage ($R^2$ on frozen latents), and low wasted Distractor Split Rate compared to uniform baselines?

---

## 2. Architecture Specification (`socaJEPA` Level-1 Encoder)

All upstream **`H-JEPA L2`** components—input resolutions (`224×224` with `P = 14` on FourRoom/Push-T/Cube; `64×64` with `P = 4` on Visual AntMaze), `BatchNorm1d(2048)` MLP `projector` and `pred_proj`, causal latent dynamics predictor, Level-2 temporal hierarchy (`stride = 2, window_size = 1`), `SIGReg` objective, and 2-level hierarchical planning protocol (Zhang et al., 2026)—remain **strictly unchanged**. `socaJEPA` replaces only the Level-1 pixel ViT backbone (working seamlessly for both `use_proprio: false` on FourRoom/Push-T/Cube and inside `encoder.pixel_encoder` for `use_proprio: true` on Visual AntMaze).

### 2.1 Dual-Resolution Frame-Aligned Patchification

Every input frame $o_t \in \mathbb{R}^{3 \times H \times W}$ with native patch size $P = H / 16$ (`P = 14` for `224×224`; `P = 4` for `64×64`) is tokenized on two fixed, frame-aligned grids:

* **Coarse Grid ($8 \times 8 = 64$ cells, `2P × 2P px` each):** Average-pooled $2\times$ down to `P × P px` and embedded into $x^{\text{coarse}} \in \mathbb{R}^{64 \times D}$. On `224×224` frames, capping peripheral cells at `28 px` keeps 100% of the arena—including thin walls and doorways—at `112×112` effective clarity.
* **Fine Grid ($16 \times 16 = 256$ patches, `P × P px` each):** Embedded via a shared patch projection into $x^{\text{fine}} \in \mathbb{R}^{64 \times 4 \times D}$, indexed as the 4 quadrant children $c \in \{1..4\}$ of each coarse cell $i \in \{1..64\}$.
* **Motion Preservation:** Because splits remain locked to the fixed frame grid rather than sliding a moving crop onto the agent, small frame-to-frame displacements stay directly visible in raw patch pixels.

### 2.2 Tiny Separate Coarse Scout & 1-Frame Gaze Head

* **Tiny Separate Scout ($E_{\text{scout}}$):** A dedicated 2-block Transformer (`dim = 96`, 3 heads, standard 2D grid positional encoding) over the 64 coarse cells producing $F_t \in \mathbb{R}^{64 \times 96}$. Keeping the scout decoupled from ViT-Tiny avoids gradient interference between coarse localization and fine visual encoding at negligible parameter (~4% of ViT-Tiny) and VRAM cost.
* **1-Frame Gaze Head ($g_\phi$):** A lightweight per-cell MLP mapping $F_t \mapsto l_t \in \mathbb{R}^{64}$, outputting both mean-centered per-cell split probabilities $\tilde{p}_{t,i} = \sigma(l_{t,i} - \bar{l}_t)$ (for H3) and normalized spatial gaze $\hat{w}_t = \text{softmax}(l_t) \in \Delta^{64}$ (for H2). Because $g_\phi$ takes only a single frame $o_t$, live observations and static goal frames $o_{\text{goal}}$ execute the exact same forward pass at evaluation.

### 2.3 QuadTree-B Append Selection (Fixed $m = 8 \implies N = 96$ Tokens)

* **Inference Selection:** Select the top $m = 8$ cell indices $\mathcal{I}_t = \text{TopK}(l_t, m=8) \subset \{1, \dots, 64\}$ independently across the entire $8 \times 8$ grid—enabling freeform single-region or multi-region focus islands in one forward pass without NMS thresholds or contiguity rules.
* **Training Exploration Splits:** Select the top $m_{\text{exploit}} = 6$ cells from $l_t$ plus $m_{\text{rand}} = 2$ distinct cells sampled uniformly at random from the remaining 58 cells, ensuring stationary manipulable objects are regularly probed by H3 and maintaining invariance to small gaze shifts between $o_t$ and $o_{\text{goal}}$.
* **Random-Split-96 Fixed Seed Split:** For the `Random-Split-96` baseline, a single sorted subset of `m = 8` coarse cells is sampled once from `rand_split_seed` (`${seed}`) and persisted in the checkpoint buffer `fixed_rand_splits`. Both training and evaluation reuse those exact same 8 cells on every frame — eliminating both the `SIGReg` per-frame mask-jitter shortcut and goal/live split mismatch while isolating *adaptive state-dependent focus* from static unguided 96-token allocation.
* **QuadTree-B Packing:** Keep **all 64** coarse cells intact and append the $4m = 32$ fine children from $\mathcal{I}_t$, producing a strictly dense `[B, 96, D]` sequence (`97` tokens with `[CLS]`) with zero padding masks and full native PyTorch SDPA throughput.

### 2.4 Scene-Centered Geometry & Stateless ViT-Tiny

* **Positional Encoding (`pos_mode`):**
  * **`"learned_quadtree"` (Main-Matrix & Notebook Default):** Disables SR-RoPE and `geom_pos_mlp` (`None`), reverting to `HFViT`-style additive learned positional embeddings (`trunc_normal_(std=0.02)`) factorized over the QuadTree hierarchy: `cls_pos` `(1, 1, D)`, `coarse_pos` `(1, 64, D)`, `quadrant_pos` `(1, 1, 4, D)` in `(TL, TR, BL, BR)` child order, and `scale_embed` `(2, D)` (`quadrant_pos=None` and `scale_embed` `(1, D)` under `uniform_64` for zero unused DDP parameters). Standardized across all new main-matrix runs (matching official `HFViT`'s no-RoPE learned pos design, `1.54×` faster than `sr_rope`, `-0.70 GB` VRAM, and fixing `[CLS]`/`L2` `block_ori` readout on Push-T) across all 4 tokenizer modes (`quadtree_b`, `quadtree_a`, `random_split`, and `uniform_64`).
  * **`"sr_rope"` (Retired From New Runs; Kept for Backward Compatibility):** Every spatial token carries its arena-centered normalized box center $(c_{x,j}, c_{y,j}) \in [-1, 1]^2$ and log-scale scalar $\tilde{s}_j = \log_2(s_j / P) \in \{0, 1\}$, injected via a zero-initialized FP32 residual `geom_pos_mlp(cx, cy, s_tilde)` before Block 1 and via continuous arena-centered SR-RoPE in every attention layer (with `[CLS]` pinned at `(0, 0)`). Wavelengths span $[100^{1/16}, 100] \approx [1.33, 100.0]$ fine-patch units (avoiding `period = 1.0` Nyquist aliasing on patch-unit grids). Retained as the base Hydra YAML default solely for strict loading of existing checkpoints and the completed Push-T `sr_rope` vs. `learned_quadtree` ablation.
* **Readout Mode (`readout_mode`):**
  * **`"cls"` (Default):** Prepends `[CLS]` at index `0` inside all 12 blocks and outputs `norm(x)` `(B, 1 + N_spatial, D)`.
  * **`"attn_pool"` (RoPE-Free Spatial Readout Candidate):** Removes `[CLS]` from the 12 SR-RoPE blocks (pure translation-equivariant spatial self-attention over `N_spatial` tokens), then pools `norm(spatial)` via `SocaAttnPoolReadout` — a post-norm, RoPE-free multi-head cross-attention readout with a strictly zero-initialized query (exact `MeanPool` of `V` at step `0`, no unweighted `mean` skip so distractors can be suppressed), `proj`, residual FFN, and final `LayerNorm`, concatenated at index `0` to keep the `(B, 1 + N_spatial, D)` interface unchanged.
* **Stateless Level-1 ViT-Tiny:** Processes the 97 tokens through 12 standard blocks (`D = 192`, 3 heads) with no multi-frame video canvas—preventing history mismatch against single-frame goal embeddings $z_{\text{goal}}$ during planning. Both `nn.Linear` and `nn.Conv2d` patch stems use `trunc_normal_(std=0.02)` initialization (matching HuggingFace `ViTModel`).
* **Projector & Predictor Heads:** Standard upstream H-JEPA `MLP(192 -> 2048 -> 192)` with `BatchNorm1d(2048)` + `GELU` (`projector` and `pred_proj`).

---

## 3. Training Objective & Three Gradient Highways (H1–H3)

$$\mathcal{L}_{\text{total}} = \underbrace{\mathcal{L}_{\text{H-JEPA}}(Z) + \lambda_D \mathcal{D}_{\text{SIGReg}}(Z)}_{\text{Upstream L1 + L2 World Model}} + \underbrace{\lambda_{\text{IDM}} \mathcal{L}_{\text{IDM}} + \lambda_{\text{gaze}} \mathcal{L}_{\text{gaze}}}_{\text{H1 \& H2: Action-Grounded Gaze}}$$

* **H1 — Coarse Attention-Pooled IDM (Train Only, Aligned to Level-1 Crop):** Under upstream `sparse_level1_encode=True`, `HJEPA` encodes a sparse union of frames needed by L1 and L2 (whose slots are not all adjacent in time). Scout maps $F_t$ and gaze logits $l_t$ are scattered back to the full clip timeline and sliced with Level 1's consecutive 4-frame crop (`crop_starts[1]`), ensuring H1 runs strictly on the 3 true consecutive transitions $(F_t, F_{t+1}) \mapsto a_t$. With temporal change $\Delta_{t,i} = F_{t+1,i} - F_{t,i}$ and per-cell motion magnitude $m_{t,i} = \text{rms}(\Delta_{t,i})$:

$$s_{t,i} = \text{MLP}_{\text{score}}\big([\Delta_{t,i}, |\Delta_{t,i}|]\big) + \alpha \cdot \text{clip}\Big(\tfrac{m_{t,i} - \mu_t(m)}{\max(\sigma_t(m), 10^{-3})}, -4, 8\Big), \qquad w_t^{\text{IDM}} = \text{softmax}(s_t) \in \Delta^{64}$$

  where $\mu_t, \sigma_t$ are taken over the 64 coarse cells of frame $t$, $\alpha$ is a learnable `motion_scale` (`init = 1.0` on static-camera benchmarks FourRoom/Push-T/Cube; `init = 0.0` on moving-camera Visual AntMaze so sweeping corridor walls are not prioritized at step 0), and $\text{MLP}_{\text{score}}$ has **no leading LayerNorm** (so static cells with $\Delta \approx 0$ are never rescaled to unit variance). Pool $u_t = \sum_{i=1}^{64} w_{t,i}^{\text{IDM}}[F_{t,i}, \Delta_{t,i}]$ and minimize $\mathcal{L}_{\text{IDM}} = \Vert{}\text{MLP}_{\text{act}}(u_t) - a_t\Vert{}_2^2$. The relative-motion prior breaks the 64-way softmax dilution barrier from step 0 (a raw-feature or absolute-magnitude score leaves $w_t^{\text{IDM}}$ near-uniform, $H \approx \ln 64$, see EXPERIMENT_LOG 2026-12-12); $\mathcal{L}_{\text{IDM}}$ then sharpens it from *moving* cells onto *controllable* ones, since uncontrollable distractors carry zero mutual information with $a_t$.
* **H2 — Confidence-Weighted Single-Frame Gaze Distillation (Train Only):** $\mathcal{L}_{\text{gaze}} = \frac{1}{B(T-1)}\sum_{b,t} c_{b,t}\,D_{\text{KL}}(\text{sg}(w_{b,t}^{\text{IDM}}) \,\Vert{}\, \hat{w}_{b,t})$ with detached, mean-1-normalized Boltzmann confidence $c_{b,t} = \text{sg}\big(B(T-1)\,\text{softmax}(-\beta\,e_{b,t} / \max(\bar{e}, 10^{-3}))\big)$ where $e_{b,t}$ is the per-transition IDM MSE and $\beta = 1.0$ (`confidence_beta`), suppressing wall-bump or distractor-hijacked transitions without changing $\lambda_{\text{gaze}} = 0.02$ scale.
* **H3 — Fine-Minus-Coarse STE Bridge (Pure-SSL Multi-Region Discovery):** Using mean-centered split probabilities $\tilde{p}_{t,i} = \sigma(l_{t,i} - \bar{l}_t)$ strictly in **FP32**, feed ViT-Tiny for each selected parent cell $i \in \mathcal{I}_t$ and child $c \in \{1..4\}$:

$$\tilde{x}_{i,c} = x_{i,c}^{\text{fine}} + \big(\tilde{p}_{t,i} - \text{sg}(\tilde{p}_{t,i})\big)\,\text{sg}\big(x_{i,c}^{\text{fine}} - x_i^{\text{coarse}}\big)$$

Forward passes see bit-exact native `P×P` patches ($\tilde{x}_{i,c} \equiv x_{i,c}^{\text{fine}}$); backward passes route $\partial \mathcal{L}_{\text{WM}} / \partial \tilde{p}_{t,i} = \sum_{c=1}^{4} \langle \nabla_{\tilde{x}_{i,c}} \mathcal{L}_{\text{WM}},\, x_{i,c}^{\text{fine}} - x_i^{\text{coarse}} \rangle$ from **both L1 and L2 world-model losses** directly into $g_\phi$. Mean-centering $l_t$ before $\sigma(\cdot)$ prevents H2's shift-invariant `softmax` from saturating stationary cells into $\sigma'(l) \to 0$, keeping H3 active to pull leftover splits onto stationary manipulable objects (untouched T-block, cube, tight doorways).

### Locked Starting Loss Weights & Optimizer Isolation

| Hyperparameter | Locked Default | Role |
| --- | --- | --- |
| SIGReg weight $\lambda_D$ | Upstream H-JEPA default per task | Upstream isotropic Gaussian regularizer |
| Projector / Predictor Norm | Upstream `BatchNorm1d(2048)` | Exact parity with official `H-JEPA 2` checkpoints |
| Coarse IDM weight $\lambda_{\text{IDM}}$ | `0.1` | Drives H1 action-grounded localization (`> 0` required when $\lambda_{\text{gaze}} > 0$) |
| Gaze KL weight $\lambda_{\text{gaze}}$ & $\beta$ | `0.02`, `confidence_beta = 1.0` | Confidence-weighted H2 distillation prior into 1-frame head $g_\phi$ |
| H1 relative-motion prior scale $\alpha$ (`motion_scale`) | `1.0` init (`0.0` on AntMaze), learnable | Breaks 64-way softmax dilution on static cameras without biasing moving-camera AntMaze |
| Gaze/Scout/IDM param group (`level1_soca_gaze`) | `lr = 1.0e-3`, isolated `clip_grad_norm_ = 1.0` | Prevents global `SIGReg`/L2 gradient clipping from crushing H1/H2/H3 gradients |
| Exploration split count $m_{\text{rand}}$ | `2` of `m = 8` (train only; `0` at eval) | Stationary-object probing & goal-frame shift robustness |

---

## 4. Experimental Matrix, Baselines & Stress Tests

### 4.1 Controlled 4-Arm Model Ladder (`H-JEPA L2` Everywhere)

All four arms share the upstream `H-JEPA L2` objective (`SIGReg`), `BatchNorm1d(2048)` heads, data loader, AR dynamics predictors, Level-2 hierarchy, and 2-level hierarchical planner, with zero edits to upstream H-JEPA core code and exact official environment parity across notebooks (`torch==2.7.1+cu128` with automatic Kaggle driver fallback, `pymunk==7.3.0`, `mujoco==3.14.0`, `ogbench==1.2.1`, `stable-pretraining==0.1.7`). Remaining documented differences between the downloaded official `Uniform-256` checkpoints and the `SocaViT` arms across **all four benchmarks** (FourRoom, Push-T, OGBench Cube, and Visual AntMaze) are noted explicitly for full transparency: `Uniform-256` uses HuggingFace `ViTModel` (learned absolute pos embeddings, `LayerNorm eps=1e-12`, single-GPU `bf16-mixed`, with unused `embeddings.mask_token` frozen via `requires_grad_(False)` for DDP safety without breaking checkpoint compatibility), whereas `Uniform-64` / `Random-Split-96` / `socaJEPA-96` share the identical `SocaViT` backbone (`pos_mode`: `"learned_quadtree"` notebook default or `"sr_rope"` base YAML default, `LayerNorm eps=1e-6`, and **exact single-GPU `bf16-mixed` `bs=128` on Colab `L4` across all 4 benchmarks**, eliminating the `16-mixed` + `SyncBatchNorm` precision/DDP confounder while reserving Kaggle `T4 x2` `16-mixed` for fast mini smoke tests and T4 profiling), and `socaJEPA-96` adds the isolated `level1_soca_gaze` optimizer group (`lr=1e-3`, separate `clip_grad_norm_=1.0` after single-pass raw-optimizer `GradScaler` unscaling) for `(scout, gaze_head, coarse_idm)`.

| Model Arm | Tokens $N$ (excl. `[CLS]`) | Tokenizer | Training Cost | Confounder Isolated |
| --- | --- | --- | --- | --- |
| **Uniform-256** (Official `H-JEPA 2`) | `256` ($16 \times 16$, `P px`) | Standard uniform grid | **Download 12 HF ckpts** (3 seeds × 4 tasks) + 50–100 step GPU VRAM/speed profile | Official accuracy anchor & VRAM/speed ceiling |
| **Uniform-64** (Coarse Floor) | `64` ($8 \times 8$, `2P px`) | Coarse grid only (`2×` avg-pooled) | Train seed `42` *(FourRoom & Push-T; 2 runs)* | Baseline accuracy from sharp coarse walls alone (`m = 0` Pareto anchor) |
| **Random-Split-96** (Matched-Token Control) | `96` (`64` coarse + `32` fine) | Identical QuadTree-B backbone with $m = 8$ seed-deterministic fixed random cells | Train seed `42` *(FourRoom & Push-T; 2 runs)* | Isolates *adaptive state-dependent focus* from static unguided +32 tokens |
| **socaJEPA-96** (Proposed) | `96` (`64` coarse + `32` fine) | Full QuadTree-B Append + Tiny Scout + H1/H2 IDM + H3 STE + arena geometry | Train all 3 seeds × 4 tasks *(12 runs)* | Full proposed architecture (`2.67×` shorter sequence) |

### 4.2 Benchmarks, Uniform `H-JEPA L2` Anchors, Seeds & Platform Allocation

Main-table runs use upstream H-JEPA's exact **3 seeds (`{42, 43, 44}`)** with **paired planner seed = model seed**, evaluated on the official **50 fixed start/goal tasks** per environment (reporting mean ± SE, matching `H-JEPA/docs/RESULTS.md` Figure 6):

| Benchmark | Config & Platform | Resolution (`img` / `patch`), Epochs | Official `H-JEPA 2` Ref SR% | Arms Run | Primary Focus Behavior Tested |
| --- | --- | --- | :---: | --- | --- |
| **FourRoomDistractors** | `fourroom_hjepa_l2`, Colab (`L4`) *(T4 mini smoke only)* | `224×224` / `14 px`, `7 ep` | `81.3 ± 6.7%` | `Uniform-256` (dl 3s), `socaJEPA-96` (3s), `Uniform-64` & `Random-Split-96` (s42) | Agent ball + doorways; distractor suppression |
| **Push-T** | `pusht_hjepa_l2`, Colab (`L4`) | `224×224` / `14 px`, `9 ep` | `45.3 ± 1.3%` | `Uniform-256` (dl 3s), `socaJEPA-96` (3s), `Uniform-64` & `Random-Split-96` (s42) | **2-region split:** moving pusher + untouched T-block ($20^\circ$ orientation) |
| **OGBench Cube** | `cube_hjepa_l2`, Colab (`L4`) | `224×224` / `14 px`, `8 ep` | `47.3 ± 2.7%` | `Uniform-256` (dl 3s), `socaJEPA-96` (3s) | **2-region split:** robot end-effector + cube prior to grasp |
| **Visual AntMaze** | `ant_hjepa_l2`, Colab (`L4`) | `64×64` / `4 px`, `5 ep` (`L1 proprio=true`) | `39.3 ± 3.7%` | `Uniform-256` (dl 3s), `socaJEPA-96` (3s) | Fine ant body/leg pose + coarse corridor geometry |

**Evaluation-data provenance (FourRoom).** The official H-JEPA FourRoom files are **not disjoint**: `fourroom_tp35_d1_val` (150 episodes), `fourroom_tp35_d1_probing` (600 episodes), and `fourroom_tp35_d1_probing_val` (150 episodes) are all prefixes of the same `fourroom_tp35_d1` collection seed (`3072`), as documented on the [official dataset card](https://huggingface.co/datasets/jepa-world-models/h-jepa). World-model training subsamples `1M`/`1.5M` transitions by episode from the full training file, so a substantial fraction of validation frames were seen during training; the final probing heads train on the 600-episode file and evaluate on a prefix of it; and the official 50 planning tasks are drawn from the val split. Consequently, probe/decoding $R^2$ are **decodability diagnostics rather than held-out generalization**, and absolute planning SR is optimistic relative to a truly disjoint benchmark. This is upstream protocol, not a socaJEPA bug: all arms consume the same official files and 50 tasks, so paired and relative claims (`socaJEPA-96` vs. `Uniform-256` / `Uniform-64` / `Random-Split-96`) remain valid. The current paper does **not** re-split the data (preserving 1:1 comparability with official checkpoints and paper anchors); a disjoint split reserved for held-out probe/decoding diagnostics is deferred to future work.

### 4.3 Surgical Single-Seed Ablations (3 Runs Total, Seed `42`)

Each component ablation is placed on the single benchmark that directly exercises its mechanism (`Uniform-64` → `socaJEPA-96` → `Uniform-256` already provides the 3-point token/VRAM Pareto curve `64 → 96 → 256`):

| # | Ablation Variant | Change vs. `socaJEPA-96` | Tokens $N$ | Environment & Platform | Research Question / Hypothesis Tested |
| :---: | --- | --- | :---: | --- | --- |
| 1 | **QuadTree-A Replace** | Drop the 8 split coarse parents | `88` | FourRoom `L2` (Colab `L4`) | RQ3: Does keeping all 64 coarse cells preserve thin maze walls & planning? |
| 2 | **STE-Only (`No H1/H2 IDM`)** | $\lambda_{\text{IDM}} = \lambda_{\text{gaze}} = 0$ | `96` | FourRoom `L2` (Colab `L4`) | RQ2/RQ4: Does Coarse IDM prevent distractor lock-on and speed agent convergence? |
| 3 | **IDM-Only (`No H3 STE`)** | Detach $p_i$ in STE bridge | `96` | Push-T `L2` (Colab `L4`) | RQ2: Does Push-T degrade without H3 stationary T-block discovery? |

### 4.4 Zero-Shot OOD Distractor Stress-Test Protocol (FourRoom)

Evaluate frozen checkpoints zero-shot on FourRoom `L2` (Colab `L4` or Kaggle `T4 x2`) under **uncontrollable distractors (`d0..d5`)** (3-seed `Uniform-256` & `socaJEPA-96`, plus seed-42 `Uniform-64`, `Random-Split-96`, and `STE-Only`):

* Separate **pure clutter-count scaling (`blue d=0..5`, matching the `d=1` training color via `world.distractor_colors=[[0,114,178]]`)** from **unseen multi-color distractors (`multicolor d>=2`, skipping visually identical `d <= 1` when `SKIP_REDUNDANT_MULTICOLOR_D01=True`)** using dedicated non-colliding trajectory stems (`fourroom_tp35_ood_{blue,multicolor}_*`) so official `d=1` eval trajectories are never overwritten.
* Measure closed-loop planning success drop ($\Delta\text{SR}$) and run `probe_latents.py` directly on each OOD `.pt` trajectory file (`xray_ood_{color_mode}_d{d}.json`): fold-standardized episode-disjoint `GroupKFold-5` Ridge distractor leakage ($R^2$ on `distractor_mean_xy` and `distractor0_xy` in frozen $H$ and $Z_1$), **Distractor Split Rate** (fraction of $m=8$ splits wasted on active distractor cells vs. its exact `d/64` random chance), and **Any-Distractor Recall** (`12.5%` chance for $d=1$), rendered together in a **3-panel RQ4 figure** by `plot_ood_distractor_curve`. *(Push-T visual distractors are deferred to future work.)*

---

## 5. Diagnostics, Stage-0 Go/No-Go Gates & Execution Plan

### Mandatory Logged Diagnostics

* **Planning & Efficiency:** Upstream `H-JEPA L2` task success rate (3-seed mean ± SE on 50 fixed tasks), exact `2× fwd` planner TFLOPs/ep, peak allocated/reserved GPU VRAM (GB), wall-clock ms/step and s/epoch (benchmarked on matched hardware/batch size against `Uniform-256`), and Level-1 encoder GFLOPs.
* **Representation Health (Read-Only):** Fold-standardized, NaN-safe episode-disjoint `GroupKFold-5` Ridge probes (`xy`, `block_xy`, `block_ori`, `distractor0_xy`, `distractor_mean_xy`, probing full `FusionEncoder` `embed_1` with `proprio` on AntMaze), plus fixed-probe $\text{erank}(H)$, $\text{erank}(Z)$ (isolated pixel `pixel_embed_1` in trainer health + `erank_z_fused` and `health_pixel` in `probe_latents.py` when `FusionEncoder` is used), variation energy fraction $f_H$, mean off-diagonal cosine, and four-way seed status (`N/O/D/C`) following Sun et al. (2026) — logged in both `"val"` and `"validate"` stages at zero extra training cost. *(Probe/decoding scores inherit the upstream FourRoom split overlap described in §4.2; read them as decodability diagnostics, not held-out generalization.)*
* **Gaze Emergence:** Verified non-zero H3 norm $\Vert{}\nabla_{g_\phi} \mathcal{L}_{\text{WM}}\Vert{}_{\text{H3}} > 0$ (checked with $\lambda_{\text{gaze}}=0$), 2D pixel-grid entity cell recall (`agent` + Push-T `block` on both live $o_t$ and true terminal goal $o_{\text{goal}}$), camera-agnostic `gaze_entropy` / `top8_mass` / `gaze_conf_eff_frac_level1` / `idm_motion_scale_level1`, multi-distractor `distractor_split_rate` (with exact `d/64` chance) & `distractor_recall_any`, and qualitative 3-tier split overlays.

### Stage-0 Go/No-Go Gate (FourRoom `L2`: T4 Profile + Colab `L4` Seed `42`)

Advance past Stage 0 only after all five gates pass on FourRoom `L2`:

1. **Efficiency Win:** `socaJEPA-96` achieves strictly lower peak VRAM and faster ms/step & s/epoch than `Uniform-256` in a matched-batch profiling run (verified on both Kaggle `T4` and Colab `L4`).
2. **Dual Gradient Flow:** Both H1/H2 (`IDM -> KL`) and H3 (`STE`) deliver finite, non-zero gradients into $g_\phi$.
3. **Healthy Latents (Calibrated vs. Official `Uniform-256`):** Read-only representation diagnostics confirm zero dimensional/complete collapse (`status not in {"D", "C"}`, $\cos_Z < 0.05$, matching or exceeding the verified `Uniform-256` anchor `erank(H)=42.67, erank(Z)=83.63, f_H=0.1538, status="O"` under upstream `BatchNorm1d(2048)` heads) under matching Colab `L4` `bf16-mixed`.
4. **Emergent Lock-On:** Agent cell recall exceeds $5\times$ random chance ($> 62.5\%$) on both $o_t$ and single-frame $o_{\text{goal}}$.
5. **Planning Integrity:** `socaJEPA-96` beats `Uniform-64` and `Random-Split-96` without wall-clipping artifacts and stays competitive with or beats downloaded `Uniform-256` `H-JEPA 2` (`81.3 ± 6.7%` paper anchor).

### Hardware Guardrails (`T4` / `L4`, No A100) & Expanded Run Budget

* **Precision & AntMaze Watch-Item:** Native `bf16-mixed` on Colab `L4` (`sm_89`) across **all 4 full benchmarks** (matching upstream `H-JEPA 2` precision and fitting native `batch_size = 128` on 1 GPU); `FP16 + GradScaler` (`16-mixed`, unscaling raw underlying optimizer at most once inside `GradClipModule`) with DDP lockstep non-finite `all_reduce(MAX)` on Kaggle `T4 x2` (`sm_75`, used for mini smoke tests and T4 profiling); disable autocast (strict **FP32**) inside `Coarse IDM` softmax/Boltzmann confidence, `g_phi` logits/KL/Top-$m$, and `geom_pos_mlp`/SR-RoPE. *(AntMaze watch-item: with `init_motion_scale = 0.0` under a moving camera, monitor `idm_motion_scale_level1`, `gaze_conf_eff_frac_level1`, and `gaze_entropy_level1` to verify `act_mlp` grounding does not drift onto corridor walls.)*
* **Colab `L4` & `T4` Storage / Fail-Loud Resume Guardrail:** Maintain exact `GLOBAL_BATCH_SIZE = 128` (`128` on single `L4` Colab; `64/GPU` × 2 + `SYNC_BATCHNORM = True` on Kaggle mini tests), `RESUME_EVERY_N_STEPS = 2000`, Colab local-SSD `DATA_DIR = /content/hjepa_data` with a hard-asserted `ckpts -> DRIVE_ROOT/ckpts` symlink so HDF5 streaming stays off Drive FUSE while checkpoints persist to Google Drive, explicit `resume_mode` (`"fresh"` vs. `"resume"` only — never `"auto"`, enforced both pre-download in `check_resume_guardrail.py` and in `main_hjepa.py` against `resume_meta.json` fingerprints and checkpoint integrity), and `VAL_ONLY=1` in `scripts/download_datasets.sh` (plus Drive `val_cache/` for `cube`) so `<env>_eval.ipynb` runs on cheaper `T4` or `L4` without downloading multi-GB training `.h5` files.
* **Runtime Robustness (learned from Kaggle smoke tests):**
  * **DataLoader workers:** `multiprocessing_context="spawn"` whenever `num_workers > 0` (never `fork` after CUDA init → avoids `c10::TensorImpl` `SIGABRT` in val workers); column normalizers are top-level picklable `StandardizeTensor` objects; `NUM_WORKERS = 2` per GPU on Kaggle (`2 × 2` = 4 vCPUs), `4–6` on Colab `L4`; val workers capped at `2`.
  * **Notebook subprocesses:** every training/eval/probe call goes through a streaming `run_cmd()` (`Popen` + `stdout=PIPE, stderr=STDOUT`, drained line-by-line) — plain `subprocess.run` inheriting Jupyter's `fd 1` deadlocks once the 64 KB pipe fills (`0% CPU / 0% GPU` hang).
  * **Planning eval:** run once as a standalone single-GPU `eval.py` after DDP training (in-trainer `planning_eval` / `final_probing_decoding_eval` disabled) to avoid NCCL barrier timeouts and duplicate 50-task evals.

#### Run Budget by Environment × Arm / Ablation (**19 Total Runs**)

| Environment (Config, Platform) | Input (`img` / `patch`), Epochs | `Uniform-256` *(HF Download)* | `socaJEPA-96` *(Main, 3 seeds)* | Controls *(Seed `42`)* | Surgical Ablations *(Seed `42`)* | Zero-Shot OOD `d0..d5` | **Total Runs** |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FourRoomDistractors** (`fourroom_hjepa_l2`, Colab `L4`) | `224×224` / `14 px`, `7 ep` | **0** *(dl `42,43,44` + profile)* | **3** (`42,43,44`) | **2** (`Uniform-64`, `Random-Split-96`) | **2** (`QuadTree-A 88`, `STE-Only`) | Eval only (`blue d=0..5` + `multicolor d>=2`) | **7** |
| **Push-T** (`pusht_hjepa_l2`, Colab `L4`) | `224×224` / `14 px`, `9 ep` | **0** *(dl `42,43,44` + profile)* | **3** (`42,43,44`) | **2** (`Uniform-64`, `Random-Split-96`) | **1** (`IDM-Only`) | — | **6** |
| **OGBench Cube** (`cube_hjepa_l2`, Colab `L4`) | `224×224` / `14 px`, `8 ep` | **0** *(dl `42,43,44` + profile)* | **3** (`42,43,44`) | — | — | — | **3** |
| **Visual AntMaze** (`ant_hjepa_l2`, Colab `L4`) | `64×64` / `4 px`, `5 ep` *(fast)* | **0** *(dl `42,43,44` + profile)* | **3** (`42,43,44`) | — | — | — | **3** |
| **Total** | `batch_size = 128` | **0 trained** *(12 dl)* | **12** | **4** | **3** | **0 trained** | **19 runs** |

#### Run Schedule by Stage × Environment

| Stage | Environment | Platform | Exact Runs Executed | New Runs |
| --- | --- | --- | --- | :---: |
| **Stage 0** *(Gate)* | **FourRoomDistractors** | Kaggle `T4` *(Profile)* + Colab `L4` *(Full)* | T4/L4 VRAM & speed profile + `Uniform-256` (`42`) calib; train `Uniform-64` (`42`), `Random-Split-96` (`42`), `socaJEPA-96` (`42`) on Colab `L4` (`bf16-mixed`, `bs=128`) | **3** |
| **Stage 1** *(Ablations)* | **FourRoomDistractors** | Colab `L4` | Seed `42`: `QuadTree-A (88)`, `STE-Only` *(reuses Stage-0 `socaJEPA-96` seed `42`)* | **2** |
| **Stage 1** *(Ablations)* | **Push-T** | Colab `L4` | Seed `42`: `socaJEPA-96`, `Uniform-64`, `Random-Split-96`, `IDM-Only` | **4** |
| **Stage 2** *(Main 3-Seed)* | **FourRoomDistractors** | Colab `L4` | Download `Uniform-256` (`43,44`); train `socaJEPA-96` (`43,44`) | **2** |
| **Stage 2** *(Main 3-Seed)* | **Push-T** | Colab `L4` | Download `Uniform-256` (`42,43,44`); train `socaJEPA-96` (`43,44`) | **2** |
| **Stage 2** *(Main 3-Seed)* | **OGBench Cube** | Colab `L4` | Download `Uniform-256` (`42,43,44`); train `socaJEPA-96` (`42,43,44`) | **3** |
| **Stage 2** *(Main 3-Seed)* | **Visual AntMaze** | Colab `L4` | Download `Uniform-256` (`42,43,44`); train `socaJEPA-96` (`42,43,44`) | **3** |
| **Stage 2** *(Zero-Shot OOD)* | **FourRoom** | Colab `L4` / Kaggle | Eval only on frozen checkpoints: `blue d=0..5` + `multicolor d>=2` | **0** |
| **Grand Total** | **Colab `L4`: 19 full · Kaggle `T4 x2`: mini smoke & T4 profile** | | **19 trained + 12 downloaded `H-JEPA 2` = 31 evaluated models** | **19** |

### Deferred Future Work (Out of Current Compute Budget)

* **Hidden-Layer `LayerNorm(2048)` + `SADL` & Photometric / Push-T Visual OOD:** Replacing `BatchNorm1d(2048)` with `LayerNorm(2048)` (Zhang, 2026) paired with `SADL` (Sun et al., 2026), testing zero-shot darkened-floor OOD shifts ($\alpha \in \{0.5, 1.0\}$), and adding visual distractors to `PushT`.
* **Additional Hyperparameter Sweeps & Deeper Hierarchy (`H-JEPA L3`):** Fine-grained budget sweep ($m \in \{4, 12\}$), $m_{\text{rand}} = 0$ ablation, and optional `L3` confirmation on `64×64` Visual AntMaze (`73.3%` anchor) once the 19-run uniform `H-JEPA L2` study completes.
* **Disjoint FourRoom Probe/Decoding Split:** Build an episode-disjoint held-out split (beyond the upstream prefix files in §4.2) for stricter probe/decoding generalization diagnostics, while keeping the official files and 50 tasks for the main planning table.

---

## 6. References

1. Jimmy Lei Ba, Jamie Ryan Kiros, and Geoffrey E. Hinton. *Layer Normalization*. arXiv:1607.06450, 2016.
2. Randall Balestriero and Yann LeCun. *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*. arXiv:2511.08544, 2025.
3. Yohaï-Eliel Berreby, Sabrina Du, Audrey Durand, and B. Suresh Krishna. *CanViT: Toward Active-Vision Foundation Models*. NeurIPS 2026 (arXiv:2603.22570).
4. Zhiyang Chen, Yousong Zhu, Chaoyang Zhao, Guosheng Hu, Wei Zeng, Jinqiao Wang, and Ming Tang. *DPT: Deformable Patch-based Transformer for Visual Recognition*. Proceedings of the 29th ACM International Conference on Multimedia (MM '21), 2021 (arXiv:2107.14467).
5. Nicholas Fry, Shinjeong Kim, Maciej Lewandowski, Marwan Taher, Piotr Dudek, Paul H. J. Kelly, and Andrew J. Davison. *Active Vision Transformers*. arXiv:2611.39952, 2026.
6. Valentin Hassler, Jonathan Henrich, Yohaï-Eliel Berreby, Haoze Zhu, and Alexander Ecker. *FoAViS: Analyzing Learned Fixation Strategies in a Foveated Active Vision System*. arXiv:2610.41987, 2026.
7. Sukjun Hwang, Brandon Wang, and Albert Gu. *Dynamic Chunking for End-to-End Hierarchical Sequence Modeling*. arXiv:2507.07955, 2025.
8. Lucas Maes, Quentin Le Lidec, Damien Scieur, Yann LeCun, and Randall Balestriero. *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels*. arXiv:2603.19312, 2026.
9. Junhan Sun, Yigui Feng, Mingzhe Liu, Haoyan Xu, Lei Ye, Ziqi Han, Hanru Bai, Yanzhao Zhang, Hao Zhao, and Guofeng Zhang. *SADL: On the Demand-Supply Geometry of Representation Collapse*. arXiv:2611.21596, 2026.
10. Shitao Tang, Jiahui Zhang, Siyu Zhu, and Ping Tan. *QuadTree Attention for Vision Transformers*. ICLR 2022 (arXiv:2201.02767).
11. Xiaoyu Wu, Yifei Wang, Weihang Guo, Chen Wei, Lydia E. Kavraki, Niloofar Mireshghallah, and Zhiwei Steven Wu. *Hierarchical Diffusion Transformer for End-to-End Image Generation*. arXiv:2611.22962, 2026.
12. Zhuofan Xia, Xuran Pan, Shiji Song, Li Erran Li, and Gao Huang. *Vision Transformer with Deformable Attention*. CVPR 2022 (arXiv:2201.00520).
13. Qian Zhang. *BatchNorm Breaks LeJEPA*. Technical blog post, Dec 2026 (`https://happyfox.dev/blog/batchnorm-breaks-lejepa/`).
14. Wancong Zhang, Basile Terver, Mike Rabbat, Yann LeCun, and Randall Balestriero. *H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning*. arXiv:2610.06805, 2026.
