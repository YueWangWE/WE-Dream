#!/usr/bin/env bash
# Set up a minimal Python 3.11 virtual environment for the EgoVerse data pipeline
# on the beegfs server (no conda; uses uv which is pre-installed at ~/.local/bin/uv).
#
# Creates env at: /mnt/beegfs/heng/envs/dreamzero
# Installs only the packages needed for data pipeline steps 1-4:
#   index -> LAM extract -> convert to LeRobot -> convert to GEAR
#
# Usage (run once on the login node or a compute node with GPU):
#   bash scripts/data/setup_dreamzero_env_beegfs.sh

set -euo pipefail

ENV_DIR=/mnt/beegfs/heng/envs/dreamzero
PROJECT=/mnt/beegfs/heng/DreamZero-private

UV=${HOME}/.local/bin/uv
if ! command -v uv &>/dev/null && [[ ! -x "$UV" ]]; then
    echo "ERROR: uv not found. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi
UV=$(command -v uv 2>/dev/null || echo "$UV")

echo "=== Creating Python 3.11 venv at $ENV_DIR ==="
"$UV" venv --python 3.11 "$ENV_DIR"

PYTHON="$ENV_DIR/bin/python"

echo "=== Installing PyTorch (CUDA 12.x) ==="
"$UV" pip install --python "$PYTHON" torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 \
    --index-url https://download.pytorch.org/whl/cu124

echo "=== Installing data pipeline dependencies ==="
"$UV" pip install --python "$PYTHON" \
    numpy==1.26.4 \
    pandas \
    pyarrow \
    tqdm \
    opencv-python-headless \
    imageio==2.34.2 \
    imageio-ffmpeg \
    huggingface_hub \
    zstandard \
    einops \
    timm \
    transformers==4.51.3 \
    piq \
    lightning \
    "zarr>=3.0"

echo "=== Installing DreamZero in editable mode (for lam_project imports) ==="
cd "$PROJECT"
"$UV" pip install --python "$PYTHON" -e . --no-deps

echo "=== Verifying ==="
"$PYTHON" -c "
import torch, cv2, numpy, pandas, pyarrow, tqdm, zstandard, huggingface_hub
print('torch:', torch.__version__)
print('cuda:', torch.cuda.is_available(), torch.cuda.device_count(), 'GPU(s)')
print('cv2:', cv2.__version__)
print('numpy:', numpy.__version__)
print('all imports OK')
"

echo ""
echo "=== Setup complete ==="
echo "Activate with:  source $ENV_DIR/bin/activate"
echo "Or prefix calls: $PYTHON scripts/data/..."
