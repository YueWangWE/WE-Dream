#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FASTWAM_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DREAMZERO_ROOT="$(cd "${FASTWAM_ROOT}/../.." && pwd)"

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/fastwam_env.sh"

MODE=${MODE:-single_debug}
REQUESTED_PARTITION=${SLURM_PARTITION_NAME:-def}
PARTITION=${REQUESTED_PARTITION}
if ! scontrol show partition "${REQUESTED_PARTITION}" >/dev/null 2>&1; then
  PARTITION=${SLURM_FALLBACK_PARTITION:-def}
fi

case "${MODE}" in
  single_debug)
    JOB_SUFFIX=sgpu-debug
    GPUS=${GPUS:-1}
    TIME_LIMIT=${TIME_LIMIT:-00:45:00}
    ACCOUNT=${SLURM_ACCOUNT_NAME:-prj-02-spatial-intelligence}
    QOS=${SLURM_QOS_NAME:-scavenger}
    MAX_STEPS=${MAX_STEPS:-30}
    SAVE_EVERY=${SAVE_EVERY:-10}
    EVAL_EVERY=${EVAL_EVERY:-100000}
    WANDB_ENABLED=false
    WANDB_MODE_VALUE=disabled
    DEBUG_FINITE_CHECKS=${DEBUG_FINITE_CHECKS:-1}
    MOT_CHECKPOINT_MIXED_ATTN=${MOT_CHECKPOINT_MIXED_ATTN:-true}
    ;;
  four_debug)
# Historical resource-allocation detail omitted.
    GPUS=${GPUS:-4}
    TIME_LIMIT=${TIME_LIMIT:-00:45:00}
    ACCOUNT=${SLURM_ACCOUNT_NAME:-prj-02-spatial-intelligence}
    QOS=${SLURM_QOS_NAME:-scavenger}
    MAX_STEPS=${MAX_STEPS:-30}
    SAVE_EVERY=${SAVE_EVERY:-10}
    EVAL_EVERY=${EVAL_EVERY:-100000}
    WANDB_ENABLED=false
    WANDB_MODE_VALUE=disabled
    DEBUG_FINITE_CHECKS=${DEBUG_FINITE_CHECKS:-1}
    MOT_CHECKPOINT_MIXED_ATTN=${MOT_CHECKPOINT_MIXED_ATTN:-true}
    ;;
  final)
# Historical resource-allocation detail omitted.
    GPUS=${GPUS:-4}
    TIME_LIMIT=${TIME_LIMIT:-2-00:00:00}
    ACCOUNT=${SLURM_ACCOUNT_NAME:-prj-02-spatial-intelligence}
    QOS=${SLURM_QOS_NAME:-scavenger}
    MAX_STEPS=${MAX_STEPS:-20000}
    SAVE_EVERY=${SAVE_EVERY:-100}
    EVAL_EVERY=${EVAL_EVERY:-500}
    WANDB_ENABLED=true
    WANDB_MODE_VALUE=online
    DEBUG_FINITE_CHECKS=${DEBUG_FINITE_CHECKS:-0}
    MOT_CHECKPOINT_MIXED_ATTN=${MOT_CHECKPOINT_MIXED_ATTN:-true}
    ;;
  *)
    echo "ERROR: MODE must be one of: single_debug, four_debug, final. Got: ${MODE}" >&2
    exit 1
    ;;
esac

BATCH_SIZE=${BATCH_SIZE:-16}
NUM_WORKERS=${NUM_WORKERS:-4}
LEARNING_RATE=${LEARNING_RATE:-1e-6}
CHECKPOINT_KEEP_LAST=${CHECKPOINT_KEEP_LAST:-0}
RESUME=${RESUME:-}
PRETRAINED_NORM_STATS=${FASTWAM_PRETRAINED_NORM_STATS:-}
NORM_DEFAULT_MODE=${FASTWAM_NORM_DEFAULT_MODE:-}
MAX_GRAD_NORM=${MAX_GRAD_NORM:-}
WEIGHT_DECAY=${WEIGHT_DECAY:-}
TRAINABLE_PARAM_DTYPE=${TRAINABLE_PARAM_DTYPE:-}
MIXED_PRECISION=${MIXED_PRECISION:-bf16}
GRAD_ACCUM=${GRAD_ACCUM:-1}
SDPA_BACKEND=${SDPA_BACKEND:-}
DEBUG_DEEPSPEED_MANUAL_STEP=${DEBUG_DEEPSPEED_MANUAL_STEP:-0}
ZERO2_CONFIG_VARIANT=${ZERO2_CONFIG_VARIANT:-offload}
CPUS_PER_TASK=${CPUS_PER_TASK:-$((GPUS * 16))}
MEMORY=${MEMORY:-0}
JOB_NAME=${JOB_NAME:-fwam-g1-${JOB_SUFFIX}}
BASE_OUTPUT_DIR=${BASE_OUTPUT_DIR:-${FASTWAM_OUTPUT_DIR:-${DREAMZERO_ROOT}/logs/fastwam_g1_sonic_raw_320x192}}
SLURM_DIR=${SLURM_DIR:-${BASE_OUTPUT_DIR}/slurm}
mkdir -p "${SLURM_DIR}"

STAMP="$(date +%Y%m%d_%H%M%S)"
SBATCH_FILE="${SLURM_DIR}/${STAMP}_${JOB_NAME}.sbatch"

cat > "${SBATCH_FILE}" <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=${JOB_NAME}
#SBATCH --partition=${PARTITION}
#SBATCH --account=${ACCOUNT}
#SBATCH --qos=${QOS}
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#SBATCH --gres=gpu:${GPUS}
#SBATCH --cpus-per-task=${CPUS_PER_TASK}
#SBATCH --mem=${MEMORY}
#SBATCH --time=${TIME_LIMIT}
#SBATCH --output=${SLURM_DIR}/%x_%j.out
#SBATCH --error=${SLURM_DIR}/%x_%j.err

set -euo pipefail

if [ -f /etc/profile.d/modules.sh ]; then
  # shellcheck disable=SC1091
  source /etc/profile.d/modules.sh
fi
if command -v module >/dev/null 2>&1; then
  module load CUDA/12.8.0 >/dev/null 2>&1 || module load cuda12.8/toolkit/12.8.1 >/dev/null 2>&1 || module load cuda >/dev/null 2>&1 || true
fi

cd "${FASTWAM_ROOT}"
# shellcheck disable=SC1091
source scripts/fastwam_env.sh
if [ -z "\${CUDA_HOME:-}" ] && [ -d /sw/eb/sw/CUDA/12.8.0 ]; then
  export CUDA_HOME=/sw/eb/sw/CUDA/12.8.0
fi
if [ -n "\${CUDA_HOME:-}" ]; then
  export PATH="\${CUDA_HOME}/bin:\${PATH}"
  export LD_LIBRARY_PATH="\${CUDA_HOME}/lib64:\${LD_LIBRARY_PATH:-}"
fi
# shellcheck disable=SC1091
source "\${FASTWAM_UV_ENV}/bin/activate"

export FASTWAM_OUTPUT_DIR="${BASE_OUTPUT_DIR}/runs/${JOB_NAME}_\${SLURM_JOB_ID}"
export FASTWAM_BATCH_SIZE="${BATCH_SIZE}"
export FASTWAM_LEARNING_RATE="${LEARNING_RATE}"
export NUM_GPUS="${GPUS}"
export DATA_FORMAT=raw
export TASK_CONFIG=g1_sonic_raw_1cam_320x192_24a
export DEEPSPEED_STAGE=2
export FINETUNE_MODE=full
export MAX_STEPS="${MAX_STEPS}"
export SAVE_EVERY="${SAVE_EVERY}"
export EVAL_EVERY="${EVAL_EVERY}"
export CHECKPOINT_KEEP_LAST="${CHECKPOINT_KEEP_LAST}"
export RESUME="${RESUME}"
export FASTWAM_PRETRAINED_NORM_STATS="${PRETRAINED_NORM_STATS}"
export FASTWAM_NORM_DEFAULT_MODE="${NORM_DEFAULT_MODE}"
export NUM_WORKERS="${NUM_WORKERS}"
export WANDB_MODE="${WANDB_MODE_VALUE}"
export FASTWAM_DEBUG_FINITE_CHECKS="${DEBUG_FINITE_CHECKS}"
export FASTWAM_FREEZE_MODULES="${FREEZE_MODULES:-}"
export FASTWAM_TRAINABLE_PARAM_DTYPE="${TRAINABLE_PARAM_DTYPE}"
export FASTWAM_SDPA_BACKEND="${SDPA_BACKEND}"
export FASTWAM_DEBUG_DEEPSPEED_MANUAL_STEP="${DEBUG_DEEPSPEED_MANUAL_STEP}"
if [ "${ZERO2_CONFIG_VARIANT}" = "offload" ]; then
  export FASTWAM_ACCELERATE_CONFIG_FILE=scripts/accelerate_configs/accelerate_zero2_offload_ds.yaml
elif [ "${ZERO2_CONFIG_VARIANT}" = "standard" ]; then
  export FASTWAM_ACCELERATE_CONFIG_FILE=scripts/accelerate_configs/accelerate_zero2_ds.yaml
else
  echo "ERROR: ZERO2_CONFIG_VARIANT must be standard or offload, got ${ZERO2_CONFIG_VARIANT}" >&2
  exit 1
fi

WANDB_WORKSPACE_VALUE="\${WANDB_ENTITY:-null}"
if [ -z "\${WANDB_WORKSPACE_VALUE}" ]; then
  WANDB_WORKSPACE_VALUE=null
fi

echo "[slurm] job=\${SLURM_JOB_ID} mode=${MODE} partition=${PARTITION} account=${ACCOUNT} qos=${QOS}"
echo "[slurm] fastwam_output=\${FASTWAM_OUTPUT_DIR}"
echo "[slurm] gpus=${GPUS} batch_per_gpu=${BATCH_SIZE} grad_accum=${GRAD_ACCUM} max_steps=${MAX_STEPS} save_every=${SAVE_EVERY}"
echo "[slurm] checkpoint_keep_last=${CHECKPOINT_KEEP_LAST}"
echo "[slurm] resume=${RESUME:-<none>}"
echo "[slurm] FASTWAM_PRETRAINED_NORM_STATS=\${FASTWAM_PRETRAINED_NORM_STATS:-<dataset-calculated>}"
echo "[slurm] FASTWAM_NORM_DEFAULT_MODE=\${FASTWAM_NORM_DEFAULT_MODE:-<config-default>}"
echo "[slurm] deepspeed_stage=2"
echo "[slurm] zero2_config_variant=${ZERO2_CONFIG_VARIANT}"
echo "[slurm] wandb_enabled=${WANDB_ENABLED} wandb_mode=${WANDB_MODE_VALUE}"
echo "[slurm] CUDA_HOME=\${CUDA_HOME:-<unset>}"
echo "[slurm] FASTWAM_DEBUG_FINITE_CHECKS=\${FASTWAM_DEBUG_FINITE_CHECKS}"
echo "[slurm] FASTWAM_FREEZE_MODULES=\${FASTWAM_FREEZE_MODULES:-<none>}"
echo "[slurm] FASTWAM_TRAINABLE_PARAM_DTYPE=\${FASTWAM_TRAINABLE_PARAM_DTYPE:-<default>}"
echo "[slurm] FASTWAM_SDPA_BACKEND=\${FASTWAM_SDPA_BACKEND:-<default>}"
echo "[slurm] FASTWAM_DEBUG_DEEPSPEED_MANUAL_STEP=\${FASTWAM_DEBUG_DEEPSPEED_MANUAL_STEP}"
echo "[slurm] FASTWAM_ACCELERATE_CONFIG_FILE=\${FASTWAM_ACCELERATE_CONFIG_FILE}"

EXTRA_ARGS=()
if [ -n "${MAX_GRAD_NORM}" ]; then
  EXTRA_ARGS+=("max_grad_norm=${MAX_GRAD_NORM}")
fi
if [ -n "${WEIGHT_DECAY}" ]; then
  EXTRA_ARGS+=("weight_decay=${WEIGHT_DECAY}")
fi

bash scripts/train_g1_sonic.sh \\
  wandb.enabled=${WANDB_ENABLED} \\
  wandb.mode=${WANDB_MODE_VALUE} \\
  wandb.workspace="\${WANDB_WORKSPACE_VALUE}" \\
  wandb.project=fastwam-g1-sonic \\
  wandb.name=${JOB_NAME}_\${SLURM_JOB_ID} \\
  wandb.group=${MODE} \\
  model.mot_checkpoint_mixed_attn=${MOT_CHECKPOINT_MIXED_ATTN} \\
  gradient_accumulation_steps=${GRAD_ACCUM} \\
  log_every=1 \\
  mixed_precision=${MIXED_PRECISION} \\
  "\${EXTRA_ARGS[@]}"
EOF

echo "[submit] mode=${MODE} partition=${PARTITION} account=${ACCOUNT} qos=${QOS} gpus=${GPUS}"
echo "[submit] sbatch file: ${SBATCH_FILE}"
sbatch "${SBATCH_FILE}"
