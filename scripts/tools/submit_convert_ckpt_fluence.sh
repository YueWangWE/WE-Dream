#!/usr/bin/env bash
# Convert a DeepSpeed ZeRO-3 checkpoint to FSDP2 format on the fluence cluster.
#
# Usage:
#   sbatch scripts/tools/submit_convert_ckpt_fluence.sh
#   DS_CKPT_DIR=... OUT_DIR=... sbatch scripts/tools/submit_convert_ckpt_fluence.sh
#
# Two fluence quirks are baked in:
#
#   1. --gres=gpu:1, even though the conversion is pure CPU. A job_submit plugin
#      reclassifies any job that requests no GPU as "CPU-only" and reroutes it to
#      the cpu partition, which caps memory at 16 GiB per node -- far below the
# Historical resource-allocation detail omitted.
#      partition and get real memory.
#   2. A real script with a bash shebang instead of `sbatch --wrap`, whose
#      generated script runs under /bin/sh (dash) where `source` does not exist.

#SBATCH --job-name=ds2fsdp2
#SBATCH --partition=gpu
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=500G
#SBATCH --output=/mnt/cachefs/boqianli/slurm_logs/convert-%j.out

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/mnt/cachefs/boqianli/projects/psi-brain/code/DreamZero-private}"
CONDA_SH="${CONDA_SH:-/mnt/cachefs/boqianli/miniforge3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-dreamzero}"

DS_CKPT_DIR="${DS_CKPT_DIR:-checkpoints/dreamzero_hand_pretrain/checkpoint-STEP}"
OUT_DIR="${OUT_DIR:-checkpoints/dreamzero_hand_pretrain_fsdp2/checkpoint-STEP}"
# Carry the old loss history over so the training curve stays continuous.
SRC_LOSS_LOG="${SRC_LOSS_LOG:-checkpoints/dreamzero_hand_pretrain/loss_log.jsonl}"

cd "${PROJECT_DIR}"

[ -d "${DS_CKPT_DIR}" ] || { echo "ERROR: no such checkpoint: ${DS_CKPT_DIR}" >&2; exit 1; }

set +u
# shellcheck disable=SC1090
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"
set -u
export PYTHONNOUSERSITE=1

echo "[$(date)] Job ${SLURM_JOB_ID} on $(hostname)"
echo "  source: ${DS_CKPT_DIR}"
echo "  output: ${OUT_DIR}"
echo "  python: $(which python)"
echo

python scripts/tools/convert_deepspeed_ckpt_for_fsdp2.py \
    --ds-ckpt-dir "${DS_CKPT_DIR}" \
    --output-dir "${OUT_DIR}"

if [ -f "${SRC_LOSS_LOG}" ]; then
    dst="$(dirname "${OUT_DIR}")/$(basename "${SRC_LOSS_LOG}")"
    if [ ! -f "${dst}" ]; then
        cp "${SRC_LOSS_LOG}" "${dst}"
        echo "  Copied loss history -> ${dst}"
    fi
fi

echo
echo "[$(date)] Done. Resume with:"
echo "  sbatch scripts/train/submit_hand_pretrain_fsdp2_fluence.sh"
