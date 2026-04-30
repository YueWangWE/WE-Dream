#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FASTWAM_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DREAMZERO_ROOT="$(cd "${FASTWAM_ROOT}/../.." && pwd)"

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/fastwam_env.sh"

REQUESTED_PARTITION=${SLURM_PARTITION_NAME:-def}
PARTITION=${REQUESTED_PARTITION}
if ! scontrol show partition "${REQUESTED_PARTITION}" >/dev/null 2>&1; then
  PARTITION=${SLURM_FALLBACK_PARTITION:-def}
fi

ACCOUNT=${SLURM_ACCOUNT_NAME:-prj-02-spatial-intelligence}
QOS=${SLURM_QOS_NAME:-scavenger}
TIME_LIMIT=${TIME_LIMIT:-00:15:00}
GPUS=${GPUS:-1}
CPUS_PER_TASK=${CPUS_PER_TASK:-16}
MEMORY=${MEMORY:-0}
JOB_NAME=${JOB_NAME:-fwam-g1-eval-smoke}
BASE_OUTPUT_DIR=${BASE_OUTPUT_DIR:-${FASTWAM_OUTPUT_DIR:-${DREAMZERO_ROOT}/logs/fastwam_g1_sonic_raw_320x192}}
SLURM_DIR=${SLURM_DIR:-${BASE_OUTPUT_DIR}/slurm}
mkdir -p "${SLURM_DIR}"

CHECKPOINT=${CHECKPOINT:-}
DATASET_STATS=${DATASET_STATS:-}
DATASET_ROOTS_DIR=${DATASET_ROOTS_DIR:-${FASTWAM_G1_SONIC_RAW_ROOT}}
TASK_MAPPING_JSON=${TASK_MAPPING_JSON:-${FASTWAM_G1_SONIC_MAPPING_JSON}}
EVAL_MODE=${EVAL_MODE:-sequential}
NUM_SAMPLES=${NUM_SAMPLES:-2}
ROLLOUT_EPISODES=${ROLLOUT_EPISODES:-1}
ROLLOUT_STEPS=${ROLLOUT_STEPS:-3}
LOOP_STRIDE=${LOOP_STRIDE:-1}
ROLLOUT_EPISODE_INDEX=${ROLLOUT_EPISODE_INDEX:-0}
ROLLOUT_START_LOCAL=${ROLLOUT_START_LOCAL:-0}
EXEC_INDEX=${EXEC_INDEX:-0}
NUM_INFERENCE_STEPS=${NUM_INFERENCE_STEPS:-5}
MIXED_PRECISION=${MIXED_PRECISION:-bf16}
DEVICE=${DEVICE:-cuda:0}
RAND_DEVICE=${RAND_DEVICE:-cpu}
SEED=${SEED:-}
VISUALIZE=${VISUALIZE:-1}
VIS_MAX_FRAMES=${VIS_MAX_FRAMES:-240}
VIS_FPS=${VIS_FPS:-12}
OUTPUT_DIR=${OUTPUT_DIR:-${BASE_OUTPUT_DIR}/eval/${JOB_NAME}_pending}

if [ -z "${CHECKPOINT}" ]; then
  echo "ERROR: CHECKPOINT must be set to a FastWAM .pt weights checkpoint." >&2
  exit 1
fi
if [ ! -f "${CHECKPOINT}" ]; then
  echo "ERROR: CHECKPOINT not found: ${CHECKPOINT}" >&2
  exit 1
fi
if [ -z "${DATASET_STATS}" ]; then
  echo "ERROR: DATASET_STATS must be set to the training run dataset_stats.json." >&2
  exit 1
fi
if [ ! -f "${DATASET_STATS}" ]; then
  echo "ERROR: DATASET_STATS not found: ${DATASET_STATS}" >&2
  exit 1
fi
if [ ! -d "${DATASET_ROOTS_DIR}" ]; then
  echo "ERROR: DATASET_ROOTS_DIR not found: ${DATASET_ROOTS_DIR}" >&2
  exit 1
fi
if [ ! -f "${TASK_MAPPING_JSON}" ]; then
  echo "ERROR: TASK_MAPPING_JSON not found: ${TASK_MAPPING_JSON}" >&2
  exit 1
fi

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

export WANDB_MODE=disabled
export FASTWAM_EVAL_OUTPUT_DIR="${BASE_OUTPUT_DIR}/eval/${JOB_NAME}_\${SLURM_JOB_ID}"

echo "[eval-slurm] job=\${SLURM_JOB_ID} partition=${PARTITION} account=${ACCOUNT} qos=${QOS}"
echo "[eval-slurm] checkpoint=${CHECKPOINT}"
echo "[eval-slurm] dataset_stats=${DATASET_STATS}"
echo "[eval-slurm] dataset_roots_dir=${DATASET_ROOTS_DIR}"
echo "[eval-slurm] eval_mode=${EVAL_MODE} output=\${FASTWAM_EVAL_OUTPUT_DIR}"

EXTRA_ARGS=()
if [ -n "${SEED}" ]; then
  EXTRA_ARGS+=(--seed "${SEED}")
fi

python scripts/open_loop_g1_sonic.py \\
  --eval-mode "${EVAL_MODE}" \\
  --checkpoint "${CHECKPOINT}" \\
  --dataset-roots-dir "${DATASET_ROOTS_DIR}" \\
  --task-mapping-json "${TASK_MAPPING_JSON}" \\
  --dataset-stats "${DATASET_STATS}" \\
  --device "${DEVICE}" \\
  --mixed-precision "${MIXED_PRECISION}" \\
  --num-samples "${NUM_SAMPLES}" \\
  --rollout-episodes "${ROLLOUT_EPISODES}" \\
  --rollout-steps "${ROLLOUT_STEPS}" \\
  --loop-stride "${LOOP_STRIDE}" \\
  --rollout-episode-index "${ROLLOUT_EPISODE_INDEX}" \\
  --rollout-start-local "${ROLLOUT_START_LOCAL}" \\
  --exec-index "${EXEC_INDEX}" \\
  --num-inference-steps "${NUM_INFERENCE_STEPS}" \\
  --rand-device "${RAND_DEVICE}" \\
  --output-dir "\${FASTWAM_EVAL_OUTPUT_DIR}" \\
  --log-every 1 \\
  "\${EXTRA_ARGS[@]}"

python scripts/analyze_g1_sonic_chunk_smoothness.py \\
  --pred-chunks "\${FASTWAM_EVAL_OUTPUT_DIR}/pred_chunks.npy" \\
  --gt-chunks "\${FASTWAM_EVAL_OUTPUT_DIR}/gt_chunks.npy" \\
  --output-json "\${FASTWAM_EVAL_OUTPUT_DIR}/smoothness.json" \\
  2>&1 | tee "\${FASTWAM_EVAL_OUTPUT_DIR}/smoothness.log"

if [ "${VISUALIZE}" = "1" ]; then
  python scripts/visualize_g1_sonic_chunk_debug.py \\
    --pred-chunks "\${FASTWAM_EVAL_OUTPUT_DIR}/pred_chunks.npy" \\
    --gt-chunks "\${FASTWAM_EVAL_OUTPUT_DIR}/gt_chunks.npy" \\
    --output-video "\${FASTWAM_EVAL_OUTPUT_DIR}/chunk_debug.mp4" \\
    --output-png "\${FASTWAM_EVAL_OUTPUT_DIR}/chunk_debug_summary.png" \\
    --max-frames "${VIS_MAX_FRAMES}" \\
    --fps "${VIS_FPS}"
fi

echo "[eval-slurm] artifacts:"
find "\${FASTWAM_EVAL_OUTPUT_DIR}" -maxdepth 1 -type f | sort | xargs -r ls -lh
EOF

echo "[submit-eval] partition=${PARTITION} account=${ACCOUNT} qos=${QOS} gpus=${GPUS} time=${TIME_LIMIT}"
echo "[submit-eval] sbatch file: ${SBATCH_FILE}"
sbatch "${SBATCH_FILE}"
