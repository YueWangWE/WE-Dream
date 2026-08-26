#!/usr/bin/env bash
# Export an FSDP2 sharded (DCP) checkpoint to HuggingFace safetensors on fluence.
#
# Usage:
#   sbatch scripts/tools/submit_export_ckpt_fluence.sh
#   CKPT_DIR=... OUT_DIR=... DTYPE=bf16 sbatch scripts/tools/submit_export_ckpt_fluence.sh
#
# Same two fluence quirks as submit_convert_ckpt_fluence.sh:
#
#   1. --gres=gpu:1, even though the export is pure CPU. A job_submit plugin
#      reclassifies any job that requests no GPU as "CPU-only" and reroutes it to
#      the cpu partition, which caps memory at 16 GiB per node -- far below the
#      ~90 GB of weights this holds in RAM at once.
#   2. A real script with a bash shebang instead of `sbatch --wrap`, whose
#      generated script runs under /bin/sh (dash) where `source` does not exist.

#SBATCH --job-name=export_ckpt
#SBATCH --partition=gpu
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/cachefs/boqianli/slurm_logs/export_ckpt-%j.out

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/mnt/cachefs/boqianli/projects/psi-brain/code/DreamZero-private}"
CONDA_SH="${CONDA_SH:-/mnt/cachefs/boqianli/miniforge3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-dreamzero}"

CKPT_DIR="${CKPT_DIR:-checkpoints/dreamzero_hand_pretrain_fsdp2/checkpoint-50000}"
# Default to an in-place export, so the checkpoint ends up serving both roles:
# model_dcp/ for resuming, safetensors for pretrained_model_path.
OUT_DIR="${OUT_DIR:-${CKPT_DIR}}"
# keep = stay in the training dtype (fp32 master weights, lossless).
DTYPE="${DTYPE:-keep}"
# Element-wise re-read of the DCP source. Only meaningful for DTYPE=keep, where
# the export is a pure repackaging and the bar is bit-exact equality.
VERIFY_DCP="${VERIFY_DCP:-1}"

cd "${PROJECT_DIR}"

[ -f "${CKPT_DIR}/model_dcp/.metadata" ] || {
    echo "ERROR: no DCP checkpoint at ${CKPT_DIR}/model_dcp" >&2; exit 1; }

set +u
# shellcheck disable=SC1090
source "${CONDA_SH}"
conda activate "${CONDA_ENV}"
set -u
export PYTHONNOUSERSITE=1

echo "[$(date)] Job ${SLURM_JOB_ID} on $(hostname)"
echo "  source: ${CKPT_DIR}"
echo "  output: ${OUT_DIR}"
echo "  dtype : ${DTYPE}"
echo "  python: $(which python)"
echo

python scripts/tools/export_fsdp2_dcp_to_hf.py \
    --checkpoint-dir "${CKPT_DIR}" \
    --output-dir "${OUT_DIR}" \
    --dtype "${DTYPE}"

# The exported directory is what downstream finetuning loads, so it needs the
# tokenizer/processor side-files that live next to the weights in the checkpoint.
for name in config.json generation_config.json preprocessor_config.json; do
    src="${CKPT_DIR}/${name}"
    [ -f "${src}" ] && [ ! -f "${OUT_DIR}/${name}" ] && cp "${src}" "${OUT_DIR}/"
done

echo
if [ "${VERIFY_DCP}" = "1" ] && [ "${DTYPE}" = "keep" ]; then
    echo "[$(date)] Verifying export against the DCP source …"
    python scripts/tools/verify_exported_hf_ckpt.py "${OUT_DIR}" \
        --meta "${CKPT_DIR}" --against-dcp "${CKPT_DIR}"
else
    echo "[$(date)] Structural check only (VERIFY_DCP=${VERIFY_DCP}, DTYPE=${DTYPE}) …"
    python scripts/tools/verify_exported_hf_ckpt.py "${OUT_DIR}" --meta "${CKPT_DIR}"
fi

echo
echo "[$(date)] Done. $(du -sh "${OUT_DIR}" | cut -f1) at ${OUT_DIR}"
echo
echo "Use it downstream with:"
echo "  PRETRAINED_MODEL_PATH=${PROJECT_DIR}/${OUT_DIR} sbatch <your_finetune_script>.sh"
