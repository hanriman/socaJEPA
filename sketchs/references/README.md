# Reference Codebases & Technical Documents

Local reference archive for implementing **socaJEPA** faithfully on top of upstream **H-JEPA**.

## Cloned Repositories

| Directory | Upstream Source | Key Files to Reference |
| --- | --- | --- |
| `H-JEPA/` | [kevinghst/H-JEPA](https://github.com/kevinghst/H-JEPA) (arXiv:2610.06805) | `h_jepa/ARCHITECTURE.md`, `docs/RESULTS.md`, `h_jepa/main_hjepa.py`, `h_jepa/models/hjepa.py`, `h_jepa/models/jepa.py`, `h_jepa/models/encoders/`, `h_jepa/loss.py`, `h_jepa/config/train/`, `h_jepa/scripts/train_all.sh`, `stable_worldmodel/envs/` |
| `SADL/` | [zju3dv/SADL](https://github.com/zju3dv/SADL) (arXiv:2611.21596) | `src/model/collapse_study/regularizers.py`, `src/model/shared_model.py`, `src/model/jepa.py`, `src/protocol.py`, `docs/TRAINING.md`, `RESULTS.md` |
| `active-vision-transformers/` | [nmjfry/active-vision-transformers](https://github.com/nmjfry/active-vision-transformers) (arXiv:2611.39952) | `avit/fovea.py`, `avit/rope.py`, `avit/encoder.py`, `avit/vit.py`, `avit/tokensets.py` |
| `canvit/` | [m2b3/canvit](https://github.com/m2b3/canvit) (arXiv:2603.22570) | `canvit-pytorch/canvit_pytorch/model/rope.py`, `canvit-pytorch/canvit_pytorch/model/backbone.py`, `canvit-pytorch/canvit_pytorch/policies/quadtree.py` |
| `CleanJepa/` | [HappyFox001/CleanJepa](https://github.com/HappyFox001/CleanJepa) | `cleanjepa/systems/sigreg_kernel.py` (Triton `SIGReg`), `cleanjepa/regularizers/sadl.py`, `recipes/bench_speed.py`, `recipes/eval_health.py` |

## Technical Documents (`docs/`)

- `docs/H-JEPA_2610.06805.pdf` — *H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning* (Zhang et al., 2026)
- `docs/SADL_2611.21596.pdf` — *SADL: On the Demand-Supply Geometry of Representation Collapse* (Sun et al., 2026)
- `docs/aViT_2611.39952.pdf` — *Active Vision Transformers* (Fry et al., 2026)
- `docs/CanViT_2603.22570.pdf` — *CanViT: Toward Active-Vision Foundation Models* (Berreby et al., 2026)
- `docs/batchnorm-breaks-lejepa.html` — *BatchNorm Breaks LeJEPA* (Qian Zhang, Dec 2026, `https://happyfox.dev/blog/batchnorm-breaks-lejepa/`)

## Official H-JEPA Pretrained Checkpoints (`Uniform-256` Baseline)

The 12 official `H-JEPA 2` (`Uniform-256`) checkpoints matching the uniform `L2` main ladder (seeds `42, 43, 44`; FourRoom `L2`, Push-T `L2`, Cube `L2`, AntMaze `L2`) can be downloaded directly from Hugging Face (`jepa-world-models/h-jepa`) without retraining:

```bash
hf download jepa-world-models/h-jepa --local-dir "$HJEPA_HOME/ckpts" \
  --include "fourroom/fourroom_hjepa_l2/*" \
  --include "pusht/pusht_hjepa_l2/*" \
  --include "cube/cube_hjepa_l2/*" \
  --include "ant/ant_hjepa_l2/*"
```

Official 50-task evaluation trajectories:

```bash
hf download jepa-world-models/h-jepa --repo-type dataset --local-dir assets --include "eval_trajs/*"
```
