#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FASTWAM_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DREAMZERO_ROOT="$(cd "${FASTWAM_ROOT}/../.." && pwd)"

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/fastwam_env.sh"

export RCLONE_CONFIG="${RCLONE_CONFIG:-${FASTWAM_CHECKPOINT_DIR}/cache/rclone/rclone.conf}"
mkdir -p "$(dirname "${RCLONE_CONFIG}")"

# Historical resource-allocation detail omitted.
CKPT=${CKPT:-${DEFAULT_RUN_DIR}/checkpoints/weights/step_005300.pt}
DATASET_STATS=${DATASET_STATS:-${DEFAULT_RUN_DIR}/dataset_stats.json}
REMOTE=${REMOTE:-gdrive}
DEST_DIR=${DEST_DIR:-FastWAM_G1_SONIC/step_005300}
RCLONE_BIN=${RCLONE_BIN:-rclone}
DRY_RUN=${DRY_RUN:-0}

if ! command -v "${RCLONE_BIN}" >/dev/null 2>&1; then
  SHARED_RCLONE="/scratch/project/prj-02-spatial-intelligence/jwang/tools/rclone/rclone"
  if [ -x "${SHARED_RCLONE}" ]; then
    RCLONE_BIN="${SHARED_RCLONE}"
  else
    echo "ERROR: rclone not found. Install rclone or set RCLONE_BIN=/path/to/rclone." >&2
    echo "Then configure a Google Drive remote, for example:" >&2
    echo "  rclone config create ${REMOTE} drive" >&2
    exit 1
  fi
fi

if [ ! -f "${CKPT}" ]; then
  echo "ERROR: CKPT not found: ${CKPT}" >&2
  exit 1
fi
if [ ! -f "${DATASET_STATS}" ]; then
  echo "ERROR: DATASET_STATS not found: ${DATASET_STATS}" >&2
  exit 1
fi

if ! "${RCLONE_BIN}" listremotes | grep -qx "${REMOTE}:"; then
  echo "ERROR: rclone remote '${REMOTE}:' is not configured." >&2
  echo "Configure it with:" >&2
  echo "  RCLONE_CONFIG=${RCLONE_CONFIG} ${RCLONE_BIN} config create ${REMOTE} drive" >&2
  exit 1
fi

SHARE_DIR="${DEFAULT_RUN_DIR}/share_step_005300"
mkdir -p "${SHARE_DIR}"

SHA_FILE="${SHARE_DIR}/checksums.sha256"
README_FILE="${SHARE_DIR}/README_step_005300.txt"

sha256sum "${CKPT}" "${DATASET_STATS}" > "${SHA_FILE}"
cat > "${README_FILE}" <<EOF
FastWAM G1 SONIC checkpoint share

Weights:
  step_005300.pt

Required eval stats:
  dataset_stats.json

Eval notes:
  - This is a FastWAM eval weights checkpoint, not a DeepSpeed training state directory.
  - Pair this checkpoint with dataset_stats.json for correct G1 SONIC state/action denormalization.
  - Action format is SONIC: hand_joints[14] + token[64] = 78 dims.
  - State format is qpos[29] + hand_joints[14] = 43 dims.
  - See baselines/FastWAM/baseline.md, Open-Loop Evaluation.

Source paths:
  CKPT=${CKPT}
  DATASET_STATS=${DATASET_STATS}
EOF

RCLONE_ARGS=(--progress --transfers 1 --checkers 4 --drive-chunk-size 256M)
if [ "${DRY_RUN}" = "1" ]; then
  RCLONE_ARGS+=(--dry-run)
fi

echo "[upload] remote=${REMOTE}:"
echo "[upload] dest=${REMOTE}:${DEST_DIR}"
echo "[upload] ckpt=${CKPT}"
echo "[upload] dataset_stats=${DATASET_STATS}"
echo "[upload] dry_run=${DRY_RUN}"

"${RCLONE_BIN}" mkdir "${REMOTE}:${DEST_DIR}"
"${RCLONE_BIN}" copyto "${CKPT}" "${REMOTE}:${DEST_DIR}/step_005300.pt" "${RCLONE_ARGS[@]}"
"${RCLONE_BIN}" copyto "${DATASET_STATS}" "${REMOTE}:${DEST_DIR}/dataset_stats.json" "${RCLONE_ARGS[@]}"
"${RCLONE_BIN}" copyto "${SHA_FILE}" "${REMOTE}:${DEST_DIR}/checksums.sha256" "${RCLONE_ARGS[@]}"
"${RCLONE_BIN}" copyto "${README_FILE}" "${REMOTE}:${DEST_DIR}/README_step_005300.txt" "${RCLONE_ARGS[@]}"

echo "[upload] uploaded files:"
"${RCLONE_BIN}" lsf "${REMOTE}:${DEST_DIR}"
