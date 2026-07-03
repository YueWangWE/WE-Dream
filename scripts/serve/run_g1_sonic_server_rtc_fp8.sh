#!/usr/bin/env bash
# G1 Sonic RTC server -- FP8 (torchao) quantized DiT, TE attention.
# Same setup as run_g1_sonic_server_fp8.sh but serves scripts/serve/g1_sonic_server_rtc.py,
# which routes RTC requests (rtc=True in the client obs) to the Real-Time Chunking
# inference path (pseudo-inverse guidance + Option-C KV commit gating). Non-RTC requests
# fall back to the normal causal path, so this server is a drop-in replacement.
# Run from the repo root (DreamZero-private) on a GPU node.
set -euo pipefail

# ---- editable knobs ----
PORT=${PORT:-5000}
GPU=${GPU:-0}
# Default 0.0.0.0 (real deployment / remote client). For local open-loop testing pass
# BIND_HOST=127.0.0.1 so internet port scanners on this node's public IP cannot spam the log.
BIND_HOST=${BIND_HOST:-0.0.0.0}
FP8_MODE=${FP8_MODE:-dynamic}   # dynamic | weight_only
FP8_T5=${FP8_T5:-0}             # 1 = also fp8-quantize the T5 text encoder (weight-only)
FP8_EMB=${FP8_EMB:-0}           # 1 = also int8-quantize the T5 token_embedding
FP8_KV=${FP8_KV:-0}             # 1 = store self-attention KV cache in fp8
MAX_GPU_GB=${MAX_GPU_GB:-0}     # >0 = cap process GPU mem to N GB
RTC_STRIDE1=${RTC_STRIDE1:-0}   # 1 = stride-1 KV scheme (1 observed latent/step) instead of Option-C
INCLUDE_NECK=${INCLUDE_NECK:-1} # 1 = g1_sonic_neck (state45/action80); 0 = no-neck (state43/action78). Must match ckpt + client.
MODEL_PATH=${MODEL_PATH:-/mnt/beegfs/datasets/psi-brain/boqian_experiment_workspace/dreamzero_g1_sonic_throw_trash_wan/checkpoint-14500}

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
export TRITON_LIBCUDA_PATH=/usr/lib/x86_64-linux-gnu

# ---- workaround: TE/cuDNN-frontend "Multiple libcudart libraries found" ----
# This host has CUDA 13 installed system-wide (/usr/local/cuda -> cuda-13, added to
# ld.so.conf.d), while the conda env ships nvidia-cuda-runtime-cu12 (libcudart.so.12).
# cuDNN-frontend's load_cudart_so() blindly dlopen()s BOTH "libcudart.so.12" and
# "libcudart.so.13"; when both succeed it aborts. The env var override
# (CUDNN_FRONTEND_CUDART_LIB_NAME) only exists in newer cudnn-frontend than the one
# compiled into this transformer_engine build, so we make dlopen("libcudart.so.13")
# FAIL instead: drop an empty (invalid ELF) libcudart.so.13 into a dir placed first on
# LD_LIBRARY_PATH (searched before ld.so.cache). Only .12 then loads -> no conflict.
# The shim dir has no libcudart.so.12, so torch's own cu12 runtime is unaffected.
CUDART_SHIM_DIR=${CUDART_SHIM_DIR:-/mnt/beegfs/scratch/boqianli/cudart_shim}
mkdir -p "${CUDART_SHIM_DIR}"
: > "${CUDART_SHIM_DIR}/libcudart.so.13"
export LD_LIBRARY_PATH="${CUDART_SHIM_DIR}:${LD_LIBRARY_PATH:-}"
# Also set the newer cudnn-frontend override in case a future TE build honors it.
export CUDNN_FRONTEND_CUDART_LIB_NAME=${CUDNN_FRONTEND_CUDART_LIB_NAME:-libcudart.so.12}

export CUDA_VISIBLE_DEVICES=${GPU}
export RTC_STRIDE1=${RTC_STRIDE1}   # consumed in WanFlowMatchingActionTF.__init__

T5_FLAG=""
[ "${FP8_T5}" = "1" ] && T5_FLAG="--fp8-text-encoder"
EMB_FLAG=""
[ "${FP8_EMB}" = "1" ] && EMB_FLAG="--fp8-token-embedding"
KV_FLAG=""
[ "${FP8_KV}" = "1" ] && KV_FLAG="--fp8-kv-cache"
CAP_FLAG=""
[ "${MAX_GPU_GB}" != "0" ] && CAP_FLAG="--max-gpu-gb ${MAX_GPU_GB}"
NECK_FLAG=""
[ "${INCLUDE_NECK}" = "1" ] && NECK_FLAG="--include-neck"

echo "[run] RTC FP8 server | port=${PORT} gpu=${GPU} fp8_mode=${FP8_MODE} fp8_t5=${FP8_T5} fp8_emb=${FP8_EMB} fp8_kv=${FP8_KV} max_gpu_gb=${MAX_GPU_GB} rtc_stride1=${RTC_STRIDE1} include_neck=${INCLUDE_NECK}"
echo "[run] model=${MODEL_PATH}"

# Historical resource-allocation detail omitted.
    scripts/serve/g1_sonic_server_rtc.py \
    --port "${PORT}" \
    --host "${BIND_HOST}" \
    --enable-dit-cache \
    ${NECK_FLAG} \
    --model-path "${MODEL_PATH}" \
    --warmup-mode action_only \
    --fp8 \
    --fp8-mode "${FP8_MODE}" \
    ${T5_FLAG} \
    ${EMB_FLAG} \
    ${KV_FLAG} \
    ${CAP_FLAG}
