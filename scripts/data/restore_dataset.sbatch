#!/usr/bin/env bash
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --partition=gpu
# Historical resource-allocation detail omitted.
#SBATCH --time=0
#SBATCH --output=/mnt/cachefs/boqianli/slurm_logs/%x-%j.out
#SBATCH --error=/mnt/cachefs/boqianli/slurm_logs/%x-%j.err
#
# Restore one ModelScope-backed pretrain dataset on a dedicated node.
#
# --exclusive is what actually spreads the six jobs across six nodes. Without
# it Slurm happily packs them all onto one 224-core node, and the unpack stages
# then fight each other for CPU and for the same filesystem.
#
# The GPU request is not for compute: on this cluster a job that asks for no
# GPU can be capped at a fraction of the node's cores, and unpacking is
# CPU-bound. One card per node is the cheapest way to keep the cores.
#
# Auth comes from the shared `modelscope login` session on cachefs, so no token
# needs to be exported into the job environment.
#
# Submit all six:  scripts/data/submit_restore_datasets.sh
# Submit one:
#   sbatch --job-name=restore-egodex_latentaction \
#          --export=ALL,DATASET=egodex_latentaction \
#          scripts/data/restore_dataset.sbatch
#
# Resume: re-submit the same job. Finished stages are skipped via the markers
# in <dataset>/.restore_state, so nothing is re-downloaded.

set -uo pipefail

REPO_DIR="/mnt/cachefs/boqianli/projects/psi-brain/code/DreamZero-private"
: "${DATASET:?set DATASET=<name>; see restore_datasets.sh --list}"

export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-/mnt/cachefs/boqianli/.modelscope}"
export MODELSCOPE_CREDENTIALS_PATH="${MODELSCOPE_CREDENTIALS_PATH:-${MODELSCOPE_CACHE}/credentials}"
# Pinning the endpoint avoids a failed lookup against modelscope.cn per call.
export MODELSCOPE_ENDPOINT="${MODELSCOPE_ENDPOINT:-https://www.modelscope.ai}"

# Conda's activate.d hooks read unset variables (cuda-nvcc touches
# NVCC_PREPEND_FLAGS), which aborts instantly under `set -u`.
set +u
source /mnt/cachefs/boqianli/miniforge3/etc/profile.d/conda.sh
conda activate dreamzero
set -u

echo "node    : $(hostname)"
echo "dataset : ${DATASET}"
echo "cpus    : ${SLURM_CPUS_PER_TASK:-?}"
echo "python  : $(command -v python)"
echo "started : $(date -Is)"
echo

"${REPO_DIR}/scripts/data/restore_datasets.sh" --only "${DATASET}"
rc=$?

echo
echo "finished: $(date -Is)  exit=${rc}"
exit "${rc}"
