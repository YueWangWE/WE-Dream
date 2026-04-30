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
JOB_NAME=${JOB_NAME:-fwam-g1-video-gen}
BASE_OUTPUT_DIR=${BASE_OUTPUT_DIR:-${FASTWAM_OUTPUT_DIR:-${DREAMZERO_ROOT}/logs/fastwam_g1_sonic_raw_320x192}}
SLURM_DIR=${SLURM_DIR:-${BASE_OUTPUT_DIR}/slurm}
mkdir -p "${SLURM_DIR}"

CHECKPOINT=${CHECKPOINT:-}
DATASET_STATS=${DATASET_STATS:-}
RAW_DATASET_ROOT=${RAW_DATASET_ROOT:-${FASTWAM_G1_SONIC_RAW_ROOT}}
TASK_MAPPING_JSON=${TASK_MAPPING_JSON:-${FASTWAM_G1_SONIC_MAPPING_JSON}}
SEQUENCES=${SEQUENCES:-}
NUM_INFERENCE_STEPS=${NUM_INFERENCE_STEPS:-10}
MIXED_PRECISION=${MIXED_PRECISION:-bf16}
DEVICE=${DEVICE:-cuda:0}
RAND_DEVICE=${RAND_DEVICE:-cpu}
SEED=${SEED:-42}
FPS=${FPS:-4}
REPEAT_FRAMES=${REPEAT_FRAMES:-2}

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
if [ ! -d "${RAW_DATASET_ROOT}" ]; then
  echo "ERROR: RAW_DATASET_ROOT not found: ${RAW_DATASET_ROOT}" >&2
  exit 1
fi
if [ ! -f "${TASK_MAPPING_JSON}" ]; then
  echo "ERROR: TASK_MAPPING_JSON not found: ${TASK_MAPPING_JSON}" >&2
  exit 1
fi
if [ -z "${SEQUENCES}" ]; then
  echo "ERROR: SEQUENCES must be set, e.g. 'pick_place_1:6:192 pour_water_3:3:420'." >&2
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
export FASTWAM_VIDEO_OUTPUT_DIR="${BASE_OUTPUT_DIR}/video_gen/${JOB_NAME}_\${SLURM_JOB_ID}"

echo "[video-gen-slurm] job=\${SLURM_JOB_ID} partition=${PARTITION} account=${ACCOUNT} qos=${QOS}"
echo "[video-gen-slurm] checkpoint=${CHECKPOINT}"
echo "[video-gen-slurm] dataset_stats=${DATASET_STATS}"
echo "[video-gen-slurm] raw_dataset_root=${RAW_DATASET_ROOT}"
echo "[video-gen-slurm] sequences=${SEQUENCES}"
echo "[video-gen-slurm] output=\${FASTWAM_VIDEO_OUTPUT_DIR}"

SEQ_ARGS=()
for seq in ${SEQUENCES}; do
  SEQ_ARGS+=(--sequence "\${seq}")
done

python scripts/generate_g1_sonic_video_chunk.py \\
  --checkpoint "${CHECKPOINT}" \\
  --dataset-stats "${DATASET_STATS}" \\
  --raw-dataset-root "${RAW_DATASET_ROOT}" \\
  --task-mapping-json "${TASK_MAPPING_JSON}" \\
  --output-dir "\${FASTWAM_VIDEO_OUTPUT_DIR}" \\
  --device "${DEVICE}" \\
  --mixed-precision "${MIXED_PRECISION}" \\
  --num-inference-steps "${NUM_INFERENCE_STEPS}" \\
  --seed "${SEED}" \\
  --rand-device "${RAND_DEVICE}" \\
  --fps "${FPS}" \\
  --repeat-frames "${REPEAT_FRAMES}" \\
  "\${SEQ_ARGS[@]}"

echo "[video-gen-slurm] artifacts:"
find "\${FASTWAM_VIDEO_OUTPUT_DIR}" -maxdepth 3 -type f | sort | xargs -r ls -lh
EOF

echo "[submit-video-gen] partition=${PARTITION} account=${ACCOUNT} qos=${QOS} gpus=${GPUS} time=${TIME_LIMIT}"
echo "[submit-video-gen] sbatch file: ${SBATCH_FILE}"
sbatch "${SBATCH_FILE}"
