#!/usr/bin/env bash
# G1 Sonic server -- INT4 weight-only (torchao) quantized DiT, TE attention.
# Same streaming/per-block load as fp8, but weights are int4 (group_size=128) ->
# DiT drops to ~8.4GB (half of fp8's 16.8GB), the only lever that also lets the
# `normal` path fit a 32GB RTX 5090. int4 is WEIGHT-ONLY (bf16 activations, no
# W4A4 integer GEMM): like fp8 weight_only it mainly saves memory/bandwidth and
# does NOT speed up small (action_only) GEMMs, and the accuracy hit is larger
# than 8-bit -- watch the client L1/MSE. Attention + KV cache stay bf16. Covers
# both normal and action_only inference. Run from the repo root on a GPU node.
set -euo pipefail

# ---- editable knobs ----
PORT=${PORT:-5000}
GPU=${GPU:-0}
QUANT_MODE=${QUANT_MODE:-int4_weight_only}   # int4_weight_only (also accepts int8_*/fp8 modes)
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

echo "[run] INT4 server | port=${PORT} gpu=${GPU} quant_mode=${QUANT_MODE}"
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
