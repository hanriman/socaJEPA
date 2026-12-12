#!/usr/bin/env bash
# Download official H-JEPA 2 (Uniform-256) pretrained checkpoints from Hugging Face.
# Usage:
#   HJEPA_HOME=/path/to/data ENVS="fourroom pusht cube ant" SEEDS="42 43 44" bash scripts/download_pretrained_ckpt.sh
set -euo pipefail

HJEPA_HOME="${HJEPA_HOME:-$HOME/.stable_worldmodel}"
ENVS="${ENVS:-fourroom pusht cube ant}"
SEEDS="${SEEDS:-42 43 44}"

INCLUDES=()
for env in $ENVS; do
  for seed in $SEEDS; do
    INCLUDES+=(--include "${env}/${env}_hjepa_l2/seed${seed}/*")
  done
done

mkdir -p "$HJEPA_HOME/ckpts"
echo "Downloading official H-JEPA L2 checkpoints to $HJEPA_HOME/ckpts ..."
hf download jepa-world-models/h-jepa \
  --local-dir "$HJEPA_HOME/ckpts" \
  "${INCLUDES[@]}"
echo "Done."
