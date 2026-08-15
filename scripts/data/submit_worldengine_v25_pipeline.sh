#!/usr/bin/env bash
#SBATCH --job-name=we25-pipe
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#SBATCH --cpus-per-task=224
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=0
#SBATCH --output=/mnt/cachefs/boqianli/slurm_logs/we25_pipe-%j.out
#SBATCH --error=/mnt/cachefs/boqianli/slurm_logs/we25_pipe-%j.err
#
# ⚠ This job never touches a GPU, yet asks for one. The cluster rejects
# "CPU-only jobs" above 16 CPUs total (and the `cpu` partition caps
# MaxCPUsPerNode=16 on top of that), so 16 cores is all a genuinely GPU-free
# request can get -- roughly 14x slower at transcoding. Attaching any --gres
# lifts the cap, so we take the smallest possible claim, gpu:1, and leave the
# other 7 allocatable.
#
# Run the v25 streaming pipeline (download -> export -> delete) across the cluster.
#
# Each node takes a disjoint, hash-stable slice of the 203,502 mcaps and walks it
# in batches, so nodes never touch the same file and the job can be cancelled and
# resubmitted at will -- finished batches are skipped on the next run.
#
#   sbatch scripts/data/submit_worldengine_v25_pipeline.sh
# Historical resource-allocation detail omitted.
#
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#     scripts/data/submit_worldengine_v25_pipeline.sh
#
# NOTE: every #SBATCH line must sit in the comment block directly under the
# shebang. sbatch stops scanning at the first line that is not a comment or
# blank, so putting `set -uo pipefail` above them silently discards the lot --
# including --output, which is why a failing job would leave no log at all.
set -uo pipefail

PROJECT="${PROJECT:-/mnt/cachefs/boqianli/projects/psi-brain/code/DreamZero-private}"
_SELF="${PROJECT}/scripts/data/submit_worldengine_v25_pipeline.sh"

# Historical resource-allocation detail omitted.
# spool copy that the other nodes cannot read. Re-exec from the shared path so
# every allocated node runs it and gets its own SLURM_NODEID.
if [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${SLURM_STEP_ID:-}" ]; then
    echo "[batch] launching ${SLURM_NNODES} tasks via srun"
    exec srun --export=ALL --kill-on-bad-exit=0 bash "${_SELF}" "$@"
fi

DATASETS="${DATASETS:-/mnt/cachefs/boqianli/projects/psi-brain/datasets}"
MANIFEST="${MANIFEST:-${PROJECT}/data/worldengine_v25/index/segments_manifest.jsonl}"
WORK_ROOT="${WORK_ROOT:-${DATASETS}/worldengine-v25-work}"
OUTPUT_DIR="${OUTPUT_DIR:-${DATASETS}/worldengine-v25-mp4}"
BATCH_MCAPS="${BATCH_MCAPS:-200}"
EXPORT_THREADS="${EXPORT_THREADS:-4}"
SCALE_WIDTH="${SCALE_WIDTH:-0}"
MAX_BATCHES="${MAX_BATCHES:-0}"

CONDA_SH="${CONDA_SH:-/mnt/cachefs/boqianli/miniforge3/etc/profile.d/conda.sh}"
ENV_NAME="${ENV_NAME:-dreamzero}"
# shellcheck disable=SC1090
source "${CONDA_SH}" && conda activate "${ENV_NAME}"

EXTRA=()
[ "${KEEP_MCAPS:-0}" = "1" ] && EXTRA+=(--keep_mcaps)

echo "[node ${SLURM_NODEID:-0}] $(hostname) cpus=$(nproc) batch=${BATCH_MCAPS}"
exec python "${PROJECT}/scripts/data/run_worldengine_v25_pipeline.py" \
    --manifest "${MANIFEST}" \
    --work_root "${WORK_ROOT}" \
    --output_dir "${OUTPUT_DIR}" \
    --batch_mcaps "${BATCH_MCAPS}" \
    --export_threads "${EXPORT_THREADS}" \
    --scale_width "${SCALE_WIDTH}" \
    --max_batches "${MAX_BATCHES}" \
    "${EXTRA[@]}"
