#!/usr/bin/env bash
# Submit the WorldEngine R2 streaming pipeline on the BeeGFS/Slurm-Pyxis cluster.
#
# Each node runs, concurrently:
#   * CPU_LOOPS cpu workers  -> download + index + export mp4 + hand-extract + delete mcap
#   * GPU_LOOPS gpu workers  -> LAM latent (1 per GPU)
# Historical resource-allocation detail omitted.
# time. All coordination is on BeeGFS, so requeue / node loss / mid-run kills
# are recovered automatically (idempotent steps + stale-lock stealing).
#
# Usage:
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#   ROLE=cpu sbatch scripts/data/submit_r2_pipeline.sh        # CPU-only nodes
#   ROLE=gpu sbatch scripts/data/submit_r2_pipeline.sh        # latent-only nodes
#
# Resume: just sbatch the same command again; finished shards are skipped.
# After everything is done, run:  bash scripts/data/r2_finalize.sh
#
# Historical resource-allocation detail omitted.
# var). Other knobs ARE env vars, export before sbatch:
#   ROLE ROOT CPU_LOOPS GPU_LOOPS TARGET_SHARD_GB SCALE_WIDTH PRESET CRF LAM_BATCH_SIZE ...

#SBATCH --job-name=we_r2
#SBATCH --partition=gpu
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=120
#SBATCH --mem=1900000M
#SBATCH --time=23:30:00
#SBATCH --signal=B:USR1@600
#SBATCH --requeue
#SBATCH --output=/mnt/beegfs/scratch/boqianli/slurm_logs/we_r2-%j.out

set -uo pipefail

PROJECT_DIR="${PROJECT_DIR:-/mnt/beegfs/datasets/gt_wam_data/code/DreamZero-private}"
CONTAINER_ENV="${CONTAINER_ENV:-/mnt/beegfs/scratch/boqianli/container_env.sh}"
CONDA_ENV="${CONDA_ENV:-/mnt/beegfs/scratch/boqianli/envs/dreamzero}"
IMAGE="${IMAGE:-/mnt/beegfs/containers/nvidia-pytorch-25.06-py3-cuda12.9.sqsh}"
ROLE="${ROLE:-all}"          # all | cpu | gpu
ROOT="${ROOT:-/mnt/beegfs/datasets/gt_wam_data/worldengine_r2}"

mkdir -p /mnt/beegfs/scratch/boqianli/slurm_logs

echo "[$(date)] job ${SLURM_JOB_ID} role=${ROLE} nodes=${SLURM_NNODES} root=${ROOT}"

# The shard plan is built inside the container by node 0 (so conda/python are
# available); other nodes wait for it. Run it ahead of time if you prefer:
#   source scripts/data/r2_env.sh && python scripts/data/r2_make_shards.py

export PROJECT_DIR CONTAINER_ENV CONDA_ENV ROLE ROOT

# ---- auto-requeue 10 min before the time limit ----
handle_usr1() {
    echo "[$(date)] caught SIGUSR1 -> scontrol requeue ${SLURM_JOB_ID}"
    scontrol requeue "${SLURM_JOB_ID}" || true
}
trap handle_usr1 USR1

INNER_CMD=$(cat <<'INNER'
set -uo pipefail
cd "${PROJECT_DIR}"
source "${CONTAINER_ENV}"
conda activate "${CONDA_ENV}"
source scripts/data/r2_env.sh
r2_mkdirs

NODE_ID="${SLURM_NODEID:-0}"
# Node 0 builds the shard plan (idempotent, cached); all nodes wait for it.
if [ "${NODE_ID}" = "0" ] && ! ls "${SHARD_DIR}"/shard_*.lst >/dev/null 2>&1; then
    echo "[node 0] building shard plan..."
    python scripts/data/r2_make_shards.py || { echo "make_shards failed"; exit 1; }
fi
for _ in $(seq 1 360); do
    ls "${SHARD_DIR}"/shard_*.lst >/dev/null 2>&1 && break
    echo "[node ${NODE_ID}] waiting for shard plan..."; sleep 10
done
ls "${SHARD_DIR}"/shard_*.lst >/dev/null 2>&1 || { echo "[node ${NODE_ID}] no shard plan; abort"; exit 1; }

# Node-local caches (avoid BeeGFS contention for matplotlib/torch/etc).
_LC="/tmp/we_r2_${SLURM_JOB_ID}_${SLURM_NODEID:-0}"
mkdir -p "${_LC}"
export MPLCONFIGDIR="${_LC}/mpl" MPLBACKEND=Agg
export XDG_CACHE_HOME="${_LC}/xdg" TORCHINDUCTOR_CACHE_DIR="${_LC}/ti"
export HF_HOME="${_LC}/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}" "${TORCHINDUCTOR_CACHE_DIR}" "${HF_HOME}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

echo "[node ${NODE_ID}] $(hostname) role=${ROLE} cpu_loops=${CPU_LOOPS} gpu_loops=${GPU_LOOPS}"

PIDS=()
if [ "${ROLE}" = "all" ] || [ "${ROLE}" = "gpu" ]; then
    NG=$(python -c 'import torch;print(torch.cuda.device_count())' 2>/dev/null || echo 0)
    [ "${NG}" -lt "${GPU_LOOPS}" ] && GPU_LOOPS="${NG}"
    for g in $(seq 0 $((GPU_LOOPS - 1))); do
        [ "${GPU_LOOPS}" -le 0 ] && break
        CUDA_VISIBLE_DEVICES="${g}" bash scripts/data/r2_worker.sh --role gpu --rank "${g}" &
        PIDS+=($!)
    done
fi
if [ "${ROLE}" = "all" ] || [ "${ROLE}" = "cpu" ]; then
    for c in $(seq 0 $((CPU_LOOPS - 1))); do
        bash scripts/data/r2_worker.sh --role cpu --rank "$((100 + c))" &
        PIDS+=($!)
    done
fi

echo "[node ${NODE_ID}] launched ${#PIDS[@]} workers (pids: ${PIDS[*]})"
# Stop workers gracefully on SIGTERM/USR1 (they finish the current shard).
term() { for p in "${PIDS[@]}"; do kill -TERM "$p" 2>/dev/null || true; done; }
trap term TERM USR1
wait
echo "[node ${NODE_ID}] all workers exited"
INNER
)

srun \
    --container-image="${IMAGE}" \
    --container-mounts=/mnt/beegfs:/mnt/beegfs \
    --container-workdir="${PROJECT_DIR}" \
    --export=ALL \
    bash -lc "${INNER_CMD}" &
SRUN_PID=$!
wait "${SRUN_PID}"
EXIT_CODE=$?
echo "[$(date)] srun exited with ${EXIT_CODE}"
exit "${EXIT_CODE}"
