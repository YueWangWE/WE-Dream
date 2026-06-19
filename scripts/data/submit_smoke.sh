#!/usr/bin/env bash
# Historical resource-allocation detail omitted.
#   sbatch scripts/data/submit_smoke.sh
# Output: /mnt/beegfs/scratch/boqianli/slurm_logs/we_smoke-<jid>.out

#SBATCH --job-name=we_smoke
#SBATCH --partition=gpu
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200000M
#SBATCH --time=1:00:00
#SBATCH --output=/mnt/beegfs/scratch/boqianli/slurm_logs/we_smoke-%j.out

set -uo pipefail
PROJECT_DIR="${PROJECT_DIR:-/mnt/beegfs/datasets/gt_wam_data/code/DreamZero-private}"
CONTAINER_ENV="${CONTAINER_ENV:-/mnt/beegfs/scratch/boqianli/container_env.sh}"
CONDA_ENV="${CONDA_ENV:-/mnt/beegfs/scratch/boqianli/envs/dreamzero}"
IMAGE="${IMAGE:-/mnt/beegfs/containers/nvidia-pytorch-25.06-py3-cuda12.9.sqsh}"
SMOKE_N="${SMOKE_N:-6}"
export PROJECT_DIR CONTAINER_ENV CONDA_ENV SMOKE_N

srun --container-image="${IMAGE}" \
     --container-mounts=/mnt/beegfs:/mnt/beegfs \
     --container-workdir="${PROJECT_DIR}" \
     --export=ALL \
     bash -lc 'source "${CONTAINER_ENV}" && conda activate "${CONDA_ENV}" && SMOKE_N="${SMOKE_N}" bash scripts/data/r2_smoke_test.sh'
