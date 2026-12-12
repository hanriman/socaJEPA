#!/usr/bin/env bash
# Download official 50-task evaluation trajectories from Hugging Face.
# Usage:
#   ENVS="fourroom pusht cube ant" bash scripts/download_eval_trajs.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENVS="${ENVS:-fourroom pusht cube ant}"
DEST="$REPO_ROOT/h_jepa/assets"
mkdir -p "$DEST"

INCLUDES=(--include "eval_trajs/SHA256SUMS")
for env in $ENVS; do
  if [[ "$env" == "cube" ]]; then
    INCLUDES+=(--include "eval_trajs/ogbench/*")
  else
    INCLUDES+=(--include "eval_trajs/${env}/*")
  fi
done

echo "Downloading official eval_trajs to $DEST ..."
hf download jepa-world-models/h-jepa \
  --repo-type dataset \
  --local-dir "$DEST" \
  "${INCLUDES[@]}"
(cd "$DEST/eval_trajs" && sha256sum -c --ignore-missing SHA256SUMS)
echo "Done."
