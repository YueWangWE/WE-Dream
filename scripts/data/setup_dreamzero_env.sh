#!/usr/bin/env bash
#SBATCH --job-name=boqianli-setup-dreamzero
#SBATCH --partition=gpu
# Historical resource-allocation detail omitted.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/beegfs/scratch/boqianli/slurm_logs/setup-dreamzero-%j.out

set -euo pipefail

# Install DreamZero dependencies into the conda env on beegfs.
#
# Prerequisites (run once on bare-metal login node or in a container):
#   source /mnt/beegfs/shared/use-miniforge.sh
#   conda create -p /mnt/beegfs/scratch/boqianli/envs/dreamzero python=3.11 -y
#
# Usage:
#   sbatch scripts/data/setup_dreamzero_env.sh

ENV_PATH=/mnt/beegfs/scratch/boqianli/envs/dreamzero
PROJECT=/mnt/beegfs/datasets/gt_wam_data/code/DreamZero-private

srun \
  --container-image=/mnt/beegfs/containers/nvidia-pytorch-25.06-py3-cuda12.9.sqsh \
  --container-mounts=/mnt/beegfs:/mnt/beegfs \
  --container-workdir=${PROJECT} \
  bash -lc '
    source /mnt/beegfs/scratch/boqianli/container_env.sh
    conda activate '"${ENV_PATH}"'

    echo "=== Environment info ==="
    echo "python: $(which python)"
    python --version
    echo "Time:   $(date)"

    echo "=== Installing DreamZero (python -m pip install -e .) ==="
    python -m pip install -e .

    echo "=== Installing flash-attn ==="
    MAX_JOBS=8 python -m pip install --no-build-isolation flash-attn

    echo "=== Verifying installation ==="
    python -c "
import torch
print(\"torch:\", torch.__version__)
print(\"cuda:\", torch.cuda.is_available())
print(\"gpu count:\", torch.cuda.device_count())
import flash_attn
print(\"flash_attn:\", flash_attn.__version__)
"

    echo "=== Setup complete ==="
    echo "Time: $(date)"
  '
