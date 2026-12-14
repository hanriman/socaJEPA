#!/usr/bin/env bash
# Download HDF5 training/validation datasets for FourRoom, Push-T, Cube, and Visual AntMaze.
# Usage:
#   HJEPA_HOME=/path/to/data ENVS="fourroom" bash scripts/download_datasets.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HJEPA_HOME="${HJEPA_HOME:-$HOME/.stable_worldmodel}"
ENVS="${ENVS:-fourroom}"
VAL_ONLY="${VAL_ONLY:-0}"
PYTHON="${PYTHON:-python}"
mkdir -p "$HJEPA_HOME"

for env in $ENVS; do
  case "$env" in
    fourroom)
      if [[ "$VAL_ONLY" == "1" ]]; then
        echo "[fourroom] Downloading validation split fourroom_tp35_d1_val.h5 from jepa-world-models/h-jepa..."
        hf download jepa-world-models/h-jepa --repo-type dataset --local-dir "$HJEPA_HOME" \
          --include "fourroom_tp35_d1_val.h5" --include "SHA256SUMS"
        (cd "$HJEPA_HOME" && grep -E 'fourroom_tp35_d1_val\.h5' SHA256SUMS | sha256sum -c --ignore-missing -)
      else
        echo "[fourroom] Downloading fourroom_tp35_d1* from jepa-world-models/h-jepa..."
        hf download jepa-world-models/h-jepa --repo-type dataset --local-dir "$HJEPA_HOME" \
          --include "fourroom_tp35_d1*" --include "SHA256SUMS"
        (cd "$HJEPA_HOME" && grep -E 'fourroom_tp35_d1' SHA256SUMS | sha256sum -c --ignore-missing -)
      fi
      ;;
    ant)
      if [[ "$VAL_ONLY" == "1" ]]; then
        echo "[ant] Downloading validation split visual_antmaze_medium_stitch_val.h5 from jepa-world-models/h-jepa..."
        hf download jepa-world-models/h-jepa --repo-type dataset --local-dir "$HJEPA_HOME" \
          --include "visual_antmaze_medium_stitch_val.h5" --include "SHA256SUMS"
        (cd "$HJEPA_HOME" && grep -E 'visual_antmaze_medium_stitch_val\.h5' SHA256SUMS | sha256sum -c --ignore-missing -)
      else
        echo "[ant] Downloading visual_antmaze_medium_* from jepa-world-models/h-jepa..."
        hf download jepa-world-models/h-jepa --repo-type dataset --local-dir "$HJEPA_HOME" \
          --include "visual_antmaze_medium_*" --include "SHA256SUMS"
        (cd "$HJEPA_HOME" && grep -E 'visual_antmaze_medium_' SHA256SUMS | sha256sum -c --ignore-missing -)
      fi
      ;;
    pusht)
      if [[ "$VAL_ONLY" == "1" ]]; then
        echo "[pusht] Downloading validation split pusht_expert_val.h5..."
        hf download jepa-world-models/h-jepa pusht_expert_val.h5 --repo-type dataset --local-dir "$HJEPA_HOME"
        "$PYTHON" "$REPO_ROOT/scripts/data/add_pusht_block_ori.py" "$HJEPA_HOME/pusht_expert_val.h5"
      else
        echo "[pusht] Downloading pusht_expert_train.h5.zst and pusht_expert_val.h5..."
        hf download quentinll/lewm-pusht --repo-type dataset --local-dir "$HJEPA_HOME" --include "*.zst"
        hf download jepa-world-models/h-jepa pusht_expert_val.h5 --repo-type dataset --local-dir "$HJEPA_HOME"
        if [[ ! -f "$HJEPA_HOME/pusht_expert_train.h5" ]]; then
          unzstd "$HJEPA_HOME/pusht_expert_train.h5.zst" -o "$HJEPA_HOME/pusht_expert_train.h5"
        fi
        "$PYTHON" "$REPO_ROOT/scripts/data/add_pusht_block_ori.py" \
          "$HJEPA_HOME/pusht_expert_train.h5" "$HJEPA_HOME/pusht_expert_val.h5"
      fi
      ;;
    cube)
      if [[ "$VAL_ONLY" == "1" && -f "$HJEPA_HOME/cube_single_expert_val.h5" ]]; then
        echo "[cube] Found existing cube_single_expert_val.h5; skipping archive download."
      else
        echo "[cube] Downloading cube_single_expert.tar.zst and splitting train/val..."
        hf download quentinll/lewm-cube --repo-type dataset --local-dir "$HJEPA_HOME" --include "*.zst"
        if [[ ! -f "$HJEPA_HOME/cube_single_expert_train.h5" ]]; then
          tar -I unzstd -xf "$HJEPA_HOME/cube_single_expert.tar.zst" -C "$HJEPA_HOME"
          HJEPA_HOME="$HJEPA_HOME" "$PYTHON" "$REPO_ROOT/scripts/data/split_cube.py"
        fi
      fi
      ;;
    *)
      echo "Unknown env: $env (expected fourroom|pusht|cube|ant)" >&2
      exit 1
      ;;
  esac
done
echo "All requested datasets ready in $HJEPA_HOME."
