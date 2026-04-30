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
EXCLUDE_NODES=${EXCLUDE_NODES:-}
JOB_NAME=${JOB_NAME:-fwam-g1-server-loopback}
BASE_OUTPUT_DIR=${BASE_OUTPUT_DIR:-${FASTWAM_OUTPUT_DIR:-${DREAMZERO_ROOT}/logs/fastwam_g1_sonic_raw_320x192}}
SLURM_DIR=${SLURM_DIR:-${BASE_OUTPUT_DIR}/slurm}
mkdir -p "${SLURM_DIR}"

CHECKPOINT=${CHECKPOINT:-}
DATASET_STATS=${DATASET_STATS:-}
TASK_CONFIG=${TASK_CONFIG:-g1_sonic_raw_1cam_320x192_24a}
PORT=${PORT:-5000}
DEVICE=${DEVICE:-cuda:0}
MIXED_PRECISION=${MIXED_PRECISION:-bf16}
NUM_INFERENCE_STEPS=${NUM_INFERENCE_STEPS:-5}
SEED=${SEED:-}
PROMPT=${PROMPT:-pick up the object and place it}
WARMUP_PROMPT=${WARMUP_PROMPT:-${PROMPT}}
RUN_DATASET_LOOPBACK=${RUN_DATASET_LOOPBACK:-1}
LOOPBACK_VIDEO_DIR=${LOOPBACK_VIDEO_DIR:-}
LOOPBACK_VIDEO_NAME=${LOOPBACK_VIDEO_NAME:-episode_000000.mp4}
LOOPBACK_DATASET_MODE=${LOOPBACK_DATASET_MODE:-raw}
RAW_DATASET_ROOTS_DIR=${RAW_DATASET_ROOTS_DIR:-${FASTWAM_G1_SONIC_RAW_ROOT:-}}
TASK_MAPPING_JSON=${TASK_MAPPING_JSON:-${FASTWAM_G1_SONIC_MAPPING_JSON:-}}
RAW_TASK_NAME=${RAW_TASK_NAME:-}
RAW_EPISODE_INDEX=${RAW_EPISODE_INDEX:-0}
RAW_START_ANCHOR=${RAW_START_ANCHOR:-0}
NUM_CHUNKS=${NUM_CHUNKS:-2}
VISUALIZE=${VISUALIZE:-1}
VIS_MAX_FRAMES=${VIS_MAX_FRAMES:-240}
VIS_FPS=${VIS_FPS:-12}

if [ -z "${CHECKPOINT}" ]; then
  echo "ERROR: CHECKPOINT must be set to a FastWAM .pt weights checkpoint." >&2
  exit 1
fi
if [ ! -f "${CHECKPOINT}" ]; then
  echo "ERROR: CHECKPOINT not found: ${CHECKPOINT}" >&2
  exit 1
fi
if [ -z "${DATASET_STATS}" ]; then
  echo "ERROR: DATASET_STATS must be set to the matching dataset_stats.json." >&2
  exit 1
fi
if [ ! -f "${DATASET_STATS}" ]; then
  echo "ERROR: DATASET_STATS not found: ${DATASET_STATS}" >&2
  exit 1
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
SBATCH_FILE="${SLURM_DIR}/${STAMP}_${JOB_NAME}.sbatch"
EXCLUDE_DIRECTIVE=""
if [ -n "${EXCLUDE_NODES}" ]; then
# Historical resource-allocation detail omitted.
fi

cat > "${SBATCH_FILE}" <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=${JOB_NAME}
#SBATCH --partition=${PARTITION}
#SBATCH --account=${ACCOUNT}
#SBATCH --qos=${QOS}
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#SBATCH --gres=gpu:${GPUS}
${EXCLUDE_DIRECTIVE}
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
export PYTHONPATH="${DREAMZERO_ROOT}:${FASTWAM_ROOT}/src:\${PYTHONPATH:-}"

OUTPUT_DIR="${BASE_OUTPUT_DIR}/server_loopback/${JOB_NAME}_\${SLURM_JOB_ID}"
mkdir -p "\${OUTPUT_DIR}"
SERVER_LOG="\${OUTPUT_DIR}/server.log"

echo "[loopback] job=\${SLURM_JOB_ID} partition=${PARTITION} account=${ACCOUNT} qos=${QOS}"
echo "[loopback] checkpoint=${CHECKPOINT}"
echo "[loopback] dataset_stats=${DATASET_STATS}"
echo "[loopback] output_dir=\${OUTPUT_DIR}"

EXTRA_SERVER_ARGS=()
if [ -n "${SEED}" ]; then
  EXTRA_SERVER_ARGS+=(--seed "${SEED}")
fi
if [ -n "${WARMUP_PROMPT}" ]; then
  EXTRA_SERVER_ARGS+=(--warmup-prompt "${WARMUP_PROMPT}")
fi

python scripts/serve_g1_sonic_server.py \\
  --checkpoint "${CHECKPOINT}" \\
  --dataset-stats "${DATASET_STATS}" \\
  --task-config "${TASK_CONFIG}" \\
  --host 127.0.0.1 \\
  --port "${PORT}" \\
  --device "${DEVICE}" \\
  --mixed-precision "${MIXED_PRECISION}" \\
  --num-inference-steps "${NUM_INFERENCE_STEPS}" \\
  --output-dir "\${OUTPUT_DIR}/server_dumps" \\
  "\${EXTRA_SERVER_ARGS[@]}" \\
  > "\${SERVER_LOG}" 2>&1 &
SERVER_PID=\$!
trap 'kill "\${SERVER_PID}" >/dev/null 2>&1 || true; wait "\${SERVER_PID}" >/dev/null 2>&1 || true' EXIT

python - <<'PY'
import os
import time
import urllib.request

port = os.environ.get("PORT", "${PORT}")
url = f"http://127.0.0.1:{port}/healthz"
deadline = time.time() + 1800
last_err = None
while time.time() < deadline:
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            if r.status == 200:
                print(f"[loopback] server health OK: {url}")
                raise SystemExit(0)
    except Exception as exc:
        last_err = exc
        time.sleep(5)
raise SystemExit(f"server did not become healthy: {last_err}")
PY

python scripts/smoke_g1_sonic_ws_client.py \\
  --host 127.0.0.1 \\
  --port "${PORT}" \\
  --prompt "${PROMPT}" \\
  --expected-horizon 24 \\
  --expected-dim 78 \\
  | tee "\${OUTPUT_DIR}/synthetic_smoke.json"

if [ "${RUN_DATASET_LOOPBACK}" = "1" ]; then
  VIDEO_DIR="${LOOPBACK_VIDEO_DIR}"
  VIDEO_NAME="${LOOPBACK_VIDEO_NAME}"
  if [ "${LOOPBACK_DATASET_MODE}" != "raw" ] && [ -z "\${VIDEO_DIR}" ]; then
    if [ -d "\${FASTWAM_G1_SONIC_DATA_ROOTS_DIR:-}" ]; then
      FIRST_MP4=\$(find "\${FASTWAM_G1_SONIC_DATA_ROOTS_DIR}" -path "*/videos/*/observation.images.head/episode_*.mp4" | sort | head -n 1 || true)
      if [ -n "\${FIRST_MP4}" ]; then
        VIDEO_DIR=\$(dirname "\${FIRST_MP4}")
        VIDEO_NAME=\$(basename "\${FIRST_MP4}")
      fi
    fi
  fi
  if [ "${LOOPBACK_DATASET_MODE}" != "raw" ] && [ -n "\${VIDEO_DIR}" ] && [ -f "\${VIDEO_DIR}/\${VIDEO_NAME}" ]; then
    echo "[loopback] running dataset client video=\${VIDEO_DIR}/\${VIDEO_NAME}"
    python "${DREAMZERO_ROOT}/scripts/serve/g1_sonic_test_client.py" \\
      --host 127.0.0.1 \\
      --port "${PORT}" \\
      --video-dir "\${VIDEO_DIR}" \\
      --video-name "\${VIDEO_NAME}" \\
      --num-chunks "${NUM_CHUNKS}" \\
      --prompt "${PROMPT}" \\
      2>&1 | tee "\${OUTPUT_DIR}/dataset_loopback.log"
  elif [ "${LOOPBACK_DATASET_MODE}" != "converted" ] && [ -d "${RAW_DATASET_ROOTS_DIR}" ] && [ -f "${TASK_MAPPING_JSON}" ]; then
    echo "[loopback] running raw JSON/JPG loopback"
    RAW_ARGS=()
    if [ -n "${RAW_TASK_NAME}" ]; then
      RAW_ARGS+=(--task-name "${RAW_TASK_NAME}")
    fi
    RAW_OUTPUT_DIR="\${OUTPUT_DIR}/raw_loopback"
    python scripts/raw_g1_sonic_ws_loopback_client.py \\
      --host 127.0.0.1 \\
      --port "${PORT}" \\
      --dataset-roots-dir "${RAW_DATASET_ROOTS_DIR}" \\
      --task-mapping-json "${TASK_MAPPING_JSON}" \\
      --episode-index "${RAW_EPISODE_INDEX}" \\
      --start-anchor "${RAW_START_ANCHOR}" \\
      --num-chunks "${NUM_CHUNKS}" \\
      --prompt "${PROMPT}" \\
      --output-dir "\${RAW_OUTPUT_DIR}" \\
      "\${RAW_ARGS[@]}" \\
      2>&1 | tee "\${OUTPUT_DIR}/raw_dataset_loopback.log"

    python scripts/analyze_g1_sonic_chunk_smoothness.py \\
      --pred-chunks "\${RAW_OUTPUT_DIR}/pred_chunks.npy" \\
      --gt-chunks "\${RAW_OUTPUT_DIR}/gt_chunks.npy" \\
      --output-json "\${RAW_OUTPUT_DIR}/smoothness.json" \\
      2>&1 | tee "\${RAW_OUTPUT_DIR}/smoothness.log"

    if [ "${VISUALIZE}" = "1" ]; then
      python scripts/visualize_g1_sonic_chunk_debug.py \\
        --pred-chunks "\${RAW_OUTPUT_DIR}/pred_chunks.npy" \\
        --gt-chunks "\${RAW_OUTPUT_DIR}/gt_chunks.npy" \\
        --output-video "\${RAW_OUTPUT_DIR}/chunk_debug.mp4" \\
        --output-png "\${RAW_OUTPUT_DIR}/chunk_debug_summary.png" \\
        --max-frames "${VIS_MAX_FRAMES}" \\
        --fps "${VIS_FPS}"
    fi
  else
    echo "[loopback] dataset loopback skipped: set converted LOOPBACK_VIDEO_DIR/LOOPBACK_VIDEO_NAME or raw RAW_DATASET_ROOTS_DIR/TASK_MAPPING_JSON"
  fi
fi

echo "[loopback] done. Server log: \${SERVER_LOG}"
echo "[loopback] artifacts:"
find "\${OUTPUT_DIR}" -maxdepth 3 -type f | sort | xargs -r ls -lh
EOF

echo "[submit-loopback] partition=${PARTITION} account=${ACCOUNT} qos=${QOS} gpus=${GPUS} time=${TIME_LIMIT}"
echo "[submit-loopback] sbatch file: ${SBATCH_FILE}"
PORT="${PORT}" sbatch "${SBATCH_FILE}"
