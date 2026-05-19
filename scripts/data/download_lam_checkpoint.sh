#!/usr/bin/env bash
# Download the DreamDojo LAM_400k.ckpt from Hugging Face (nvidia/DreamDojo).
#
# Output: /mnt/beegfs/heng/DreamDojo/checkpoints/LAM_400k.ckpt
#
# Usage:
#   bash scripts/data/download_lam_checkpoint.sh
#
# Optional: set HF_TOKEN if the repo requires authentication.
#   export HF_TOKEN=hf_...

set -euo pipefail

DEST_DIR=/mnt/beegfs/heng/DreamDojo/checkpoints
DEST_FILE="${DEST_DIR}/LAM_400k.ckpt"
HF_REPO="nvidia/DreamDojo"
HF_FILE="LAM_400k.ckpt"

if [[ -f "$DEST_FILE" ]]; then
    echo "Already exists: $DEST_FILE  ($(du -sh "$DEST_FILE" | cut -f1))"
    echo "Delete it first if you want to re-download."
    exit 0
fi

mkdir -p "$DEST_DIR"

# Prefer huggingface_hub CLI if available
ENV_PYTHON=/mnt/beegfs/heng/envs/dreamzero/bin/python
PYTHON=$(command -v python3 2>/dev/null || echo "python3")
if [[ -x "$ENV_PYTHON" ]]; then PYTHON="$ENV_PYTHON"; fi

echo "Downloading $HF_REPO/$HF_FILE  ->  $DEST_FILE"
echo "Using Python: $PYTHON"

"$PYTHON" - <<EOF
from huggingface_hub import hf_hub_download
import os, shutil

token = os.environ.get("HF_TOKEN") or None
cache = os.environ.get("HF_HOME", "/mnt/beegfs/shared/huggingface_cache")
os.environ.setdefault("HF_HOME", cache)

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
