#!/usr/bin/env bash
# G1 Sonic server -- bf16 baseline (no quantization).
# Run from the repo root (DreamZero-private) on a GPU node.
set -euo pipefail

# ---- editable knobs ----
PORT=${PORT:-5000}
GPU=${GPU:-0}
MODEL_PATH=${MODEL_PATH:-/mnt/beegfs/datasets/gt_wam_data/experiment_workspace_boqian/dreamzero_g1_sonic_throw_trash_wan/checkpoint-14500}

# ---- cache / offline / cuda-stub env (cluster-specific) ----
export TRITON_CACHE_DIR=/mnt/beegfs/scratch/boqianli/cache/triton
export TRITON_HOME=/mnt/beegfs/scratch/boqianli/cache/triton
export HF_HOME=/mnt/beegfs/scratch/boqianli/cache/hf
export TORCH_HOME=/mnt/beegfs/scratch/boqianli/cache/torch
export XDG_CACHE_HOME=/mnt/beegfs/scratch/boqianli/cache/xdg
export TORCHINDUCTOR_CACHE_DIR=/mnt/beegfs/scratch/boqianli/cache/inductor
export MPLCONFIGDIR=/mnt/beegfs/scratch/boqianli/cache/matplotlib
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export LIBRARY_PATH=/mnt/beegfs/scratch/boqianli/cuda_stubs:${LIBRARY_PATH:-}
export TRITON_LIBCUDA_PATH=/usr/lib/x86_64-linux-gnu

export CUDA_VISIBLE_DEVICES=${GPU}

echo "[run] bf16 server | port=${PORT} gpu=${GPU}"
echo "[run] model=${MODEL_PATH}"

# Historical resource-allocation detail omitted.
    scripts/serve/g1_sonic_server.py \
    --port "${PORT}" \
    --enable-dit-cache \
    --include-neck \
    --model-path "${MODEL_PATH}" \
    --warmup-mode both
