#!/usr/bin/env bash
# Download the DreamDojo LAM_400k.ckpt from Hugging Face (nvidia/DreamDojo).
#
# Usage:
#   bash scripts/data/download_lam_checkpoint.sh
#
# On another cluster the defaults below are not writable, so override them
# instead of editing this file:
#   DEST_DIR=/their/ckpts HF_HOME=/their/hf_cache \
#     bash scripts/data/download_lam_checkpoint.sh
#   # then pass the same path to the LAM job:
#   LAM_CKPT=/their/ckpts/LAM_400k.ckpt sbatch scripts/data/submit_worldengine_lam_slurm_new.sh
#
# Optional: set HF_TOKEN if the repo requires authentication.
#   export HF_TOKEN=hf_...
# Optional: HF_ENDPOINT=https://hf-mirror.com for nodes that cannot reach huggingface.co.

set -euo pipefail

DEST_DIR=${DEST_DIR:-/mnt/beegfs/scratch/boqianli/DreamDojo/checkpoints}
DEST_FILE="${DEST_DIR}/LAM_400k.ckpt"
HF_REPO="nvidia/DreamDojo"
HF_FILE="LAM_400k.ckpt"

if [[ -f "$DEST_FILE" ]]; then
    echo "Already exists: $DEST_FILE  ($(du -sh "$DEST_FILE" | cut -f1))"
    echo "Delete it first if you want to re-download."
    exit 0
fi

if ! mkdir -p "$DEST_DIR" 2>/dev/null; then
    echo "ERROR: cannot create DEST_DIR: $DEST_DIR"
    echo "Pick a writable location: DEST_DIR=/your/ckpts bash $0"
    exit 1
fi

# Any python with huggingface_hub works; prefer the pipeline env when present.
ENV_PYTHON=${PYTHON:-/mnt/beegfs/scratch/boqianli/envs/dreamzero/bin/python}
PYTHON=$(command -v python3 2>/dev/null || echo "python3")
if [[ -x "$ENV_PYTHON" ]]; then PYTHON="$ENV_PYTHON"; fi

echo "Downloading $HF_REPO/$HF_FILE  ->  $DEST_FILE"
echo "Using Python: $PYTHON"

"$PYTHON" - <<EOF
from huggingface_hub import hf_hub_download
import os, shutil

token = os.environ.get("HF_TOKEN") or None
_shared = "/mnt/beegfs/shared/huggingface_cache"
cache = (os.environ.get("HF_HOME")
         or (_shared if os.path.isdir(_shared) else os.path.expanduser("~/.cache/huggingface")))
os.environ.setdefault("HF_HOME", cache)
# Domestic mirror when the node can't reach huggingface.co directly:
#   HF_ENDPOINT=https://hf-mirror.com bash scripts/data/download_lam_checkpoint.sh
os.environ.setdefault("HF_ENDPOINT", os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
print(f"HF endpoint: {os.environ['HF_ENDPOINT']}")

print(f"HF cache: {os.environ['HF_HOME']}")
path = hf_hub_download(
    repo_id="$HF_REPO",
    filename="$HF_FILE",
    token=token,
    local_dir="$DEST_DIR",
)
print(f"Downloaded to: {path}")
EOF

echo "Done: $DEST_FILE  ($(du -sh "$DEST_FILE" | cut -f1))"
