#!/usr/bin/env bash
# G1 Sonic server -- FP8 (torchao) quantized DiT, TE attention. Same scheme as the
# benchmark (TE + fp8). DiT is quantized block-by-block on the GPU at load time so the
# full bf16 model (~33GB) never lands on the GPU at once (fits 32GB). Attention + KV
# cache stay bf16. Covers both normal and action_only inference.
# Run from the repo root (DreamZero-private) on a GPU node.
set -euo pipefail

# ---- editable knobs ----
PORT=${PORT:-5000}
GPU=${GPU:-0}
FP8_MODE=${FP8_MODE:-dynamic}   # dynamic | weight_only
FP8_T5=${FP8_T5:-0}             # 1 = also fp8-quantize the T5 text encoder (weight-only, ~5.5GB saved -> normal fits 32GB)
FP8_EMB=${FP8_EMB:-0}           # 1 = also int8-quantize the T5 token_embedding (~1GB saved)
FP8_KV=${FP8_KV:-0}             # 1 = store self-attention KV cache in fp8 (per-head scale; mem win, no speedup)
MAX_GPU_GB=${MAX_GPU_GB:-0}     # >0 = cap process GPU mem to N GB (e.g. 32) to simulate a 32GB RTX 5090 on this H100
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

T5_FLAG=""
[ "${FP8_T5}" = "1" ] && T5_FLAG="--fp8-text-encoder"
EMB_FLAG=""
[ "${FP8_EMB}" = "1" ] && EMB_FLAG="--fp8-token-embedding"
KV_FLAG=""
[ "${FP8_KV}" = "1" ] && KV_FLAG="--fp8-kv-cache"
CAP_FLAG=""
[ "${MAX_GPU_GB}" != "0" ] && CAP_FLAG="--max-gpu-gb ${MAX_GPU_GB}"

echo "[run] FP8 server | port=${PORT} gpu=${GPU} fp8_mode=${FP8_MODE} fp8_t5=${FP8_T5} fp8_emb=${FP8_EMB} fp8_kv=${FP8_KV} max_gpu_gb=${MAX_GPU_GB}"
echo "[run] model=${MODEL_PATH}"

# Historical resource-allocation detail omitted.
    scripts/serve/g1_sonic_server.py \
    --port "${PORT}" \
    --enable-dit-cache \
    --include-neck \
    --model-path "${MODEL_PATH}" \
    --warmup-mode both \
    --fp8 \
    --fp8-mode "${FP8_MODE}" \
    ${T5_FLAG} \
    ${EMB_FLAG} \
    ${KV_FLAG} \
    ${CAP_FLAG}
