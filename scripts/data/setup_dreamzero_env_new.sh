#!/usr/bin/env bash
# Create the Python environment for the NEW-format WorldEngine data pipeline
# (Steps 1-5: index -> mp4 export -> LAM latent -> LeRobot -> GEAR).
#
# Differences from setup_dreamzero_env_beegfs.sh: adds the mcap readers and
# decord, which that script omitted. Without `mcap` + `mcap-protobuf-support`
# Step 1 cannot open the files at all; without `decord` Step 3 falls back to
# nothing and the verifiers cannot run.
#
# Usage:
#   bash scripts/data/setup_dreamzero_env_new.sh [ENV_DIR] [PROJECT_DIR]
#
# Example (another cluster):
#   bash scripts/data/setup_dreamzero_env_new.sh /shared/envs/dreamzero /shared/DreamZero-private

set -euo pipefail

# Default the project to the checkout this script lives in, so a fresh clone on
# any cluster works without editing anything.
_SELF_PROJECT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PROJECT=${2:-${PROJECT:-$_SELF_PROJECT}}
ENV_DIR=${1:-${ENV_DIR:-$PROJECT/.venv-dreamzero}}

echo "=== Target env:     $ENV_DIR"
echo "=== Target project: $PROJECT"

if [[ ! -f "$PROJECT/pyproject.toml" ]]; then
    echo "ERROR: $PROJECT does not look like a DreamZero checkout (no pyproject.toml)."
    echo "Usage: bash scripts/data/setup_dreamzero_env_new.sh [ENV_DIR] [PROJECT_DIR]"
    exit 1
fi

UV=${HOME}/.local/bin/uv
if ! command -v uv &>/dev/null && [[ ! -x "$UV" ]]; then
    echo "ERROR: uv not found. Install it with:"
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi
UV=$(command -v uv 2>/dev/null || echo "$UV")

echo "=== Creating Python 3.11 venv ==="
"$UV" venv --python 3.11 "$ENV_DIR"
PYTHON="$ENV_DIR/bin/python"

echo "=== Installing PyTorch (CUDA 12.4) ==="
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
    "zarr>=3.0" \
    mcap \
    mcap-protobuf-support \
    "protobuf>=4.25" \
    decord

echo "=== Installing DreamZero in editable mode (for lam_project imports) ==="
cd "$PROJECT"
"$UV" pip install --python "$PYTHON" -e . --no-deps

echo "=== Verifying ==="
"$PYTHON" - <<'EOF'
import importlib
import sys

# (module, which pipeline step needs it)
required = [
    ("torch", "Step 3 LAM"),
    ("cv2", "Steps 3-4"),
    ("numpy", "all"),
    ("pandas", "Steps 4-5"),
    ("pyarrow", "Steps 3-5"),
    ("tqdm", "Steps 1-5"),
    ("mcap", "Step 1 index"),
    ("mcap_protobuf", "Step 1 index"),
    ("google.protobuf", "Step 1 index"),
    ("decord", "Step 3 + verifiers"),
    ("imageio_ffmpeg", "Step 2 export (bundled ffmpeg)"),
    ("piq", "Step 3 LAM"),
    ("lightning", "Step 3 LAM"),
]
missing = []
for mod, why in required:
    try:
        importlib.import_module(mod)
        print(f"  ok   {mod:<20} ({why})")
    except Exception as exc:
        missing.append((mod, why, exc))
        print(f"  FAIL {mod:<20} ({why}): {type(exc).__name__}: {exc}")

import torch
print(f"\ntorch: {torch.__version__}  cuda_available={torch.cuda.is_available()} "
      f"devices={torch.cuda.device_count()}")

import imageio_ffmpeg
print(f"bundled ffmpeg: {imageio_ffmpeg.get_ffmpeg_exe()}")

if missing:
    print(f"\n{len(missing)} required package(s) missing -- fix before running the pipeline.")
    sys.exit(1)
print("\nall imports OK")
EOF

echo ""
echo "=== Setup complete ==="
echo "Run the pipeline from $PROJECT with:"
echo "  $ENV_DIR/bin/python scripts/data/..."
echo ""
echo "Export these before sbatch (the slurm scripts default to another cluster's paths):"
echo "  export PROJECT=$PROJECT"
echo "  export PYTHON=$ENV_DIR/bin/python"
echo "  export LAM_CKPT=/path/to/LAM_400k.ckpt"
