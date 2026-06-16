#!/usr/bin/env bash
# G1 Sonic server -- INT8 (torchao) quantized DiT, TE attention. Same streaming/
# per-block load as fp8. int8 is 8-bit, so the DiT footprint is the SAME as fp8
# (~16.8GB) -- this is NOT a memory win over fp8; run it to A/B accuracy & speed.
#   int8_dynamic     : int8 weight + dynamic int8 activation (W8A8 integer GEMM).
#   int8_weight_only : int8 weight, bf16 activation (memory/bandwidth only).
# Attention + KV cache stay bf16. Covers both normal and action_only inference.
# Run from the repo root (DreamZero-private) on a GPU node.
set -euo pipefail

# ---- editable knobs ----
PORT=${PORT:-5000}
GPU=${GPU:-0}
QUANT_MODE=${QUANT_MODE:-int8_dynamic}   # int8_dynamic | int8_weight_only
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

echo "[run] INT8 server | port=${PORT} gpu=${GPU} quant_mode=${QUANT_MODE}"
echo "[run] model=${MODEL_PATH}"

# Historical resource-allocation detail omitted.
    scripts/serve/g1_sonic_server.py \
    --port "${PORT}" \
    --enable-dit-cache \
    --include-neck \
    --model-path "${MODEL_PATH}" \
    --warmup-mode both \
    --fp8 \
    --fp8-mode "${QUANT_MODE}"
