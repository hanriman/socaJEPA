# socaJEPA Experiment Log (19-Run Uniform `H-JEPA L2` Matrix)

Tracks every run across **Stage 0 (Gate)**, **Stage 1 (Surgical Ablations)**, and **Stage 2 (Main 3-Seed Table + Zero-Shot OOD)** on seeds `{42, 43, 44}`.

---

## Stage-0 Go/No-Go Gate Checklist (FourRoom `L2`, Kaggle `T4 x2`, Seed `42`)

- [ ] **Gate 1 — Efficiency Win:** `socaJEPA-96` lower peak VRAM & faster ms/step than `Uniform-256` at matched batch size on `T4` *(CPU GFLOPs verified: `1.231` vs `3.395` GFLOPs = `2.76×` reduction)*.
- [ ] **Gate 2 — Dual Gradient Flow:** Both H1/H2 (`IDM -> KL`) and H3 (`STE`, checked with `lambda_gaze=0`) non-zero & finite.
- [ ] **Gate 3 — Healthy Latents:** Read-only SADL `status == N` (`f_H >= 0.5`, high `erank(H)`, zero collapse).
- [ ] **Gate 4 — Emergent Lock-On:** Agent cell recall `> 62.5%` on live `o_t` and single-frame `o_goal`.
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
