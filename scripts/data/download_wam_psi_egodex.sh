#!/usr/bin/env bash
#SBATCH --job-name=boqianli-hf-download-wam-psi
#SBATCH --partition=gpu
# Historical resource-allocation detail omitted.
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=/mnt/beegfs/scratch/boqianli/slurm_logs/hf-download-wam-psi-%j.out

set -euo pipefail

# HuggingFace：`download_hf_dataset.sh`（hf CLI）。若出口/DNS 不稳定，改用 manifest+curl：
#   scripts/data/download_wam_psi_egodex_manifest.sbatch
REPO=Boqian-Li/WAM_Psi_Egodex_dataset
INCLUDE="*"

# Usage: HF_TOKEN=hf_xxx sbatch scripts/data/download_wam_psi_egodex.sh
: "${HF_TOKEN:?ERROR: set HF_TOKEN before submitting, e.g. HF_TOKEN=hf_xxx sbatch ...}"

DOWNLOAD_SCRIPT=/mnt/beegfs/datasets/gt_wam_data/code/DreamZero-private/scripts/data/download_hf_dataset.sh

srun \
  --container-image=/mnt/beegfs/containers/nvidia-pytorch-25.06-py3-cuda12.9.sqsh \
  --container-mounts=/mnt/beegfs:/mnt/beegfs \
  --container-workdir=/mnt/beegfs/datasets/gt_wam_data \
  --export=ALL \
  bash -lc '
    source /mnt/beegfs/scratch/boqianli/container_env.sh
    conda activate /mnt/beegfs/scratch/boqianli/envs/dreamzero

    export HF_HUB_DOWNLOAD_NUM_WORKERS=8

    echo "=== Environment ==="
    echo "python: $(which python)"
    echo "Time  : $(date)"

    bash '"${DOWNLOAD_SCRIPT}"' \
      '"${REPO}"' \
      '"${INCLUDE}"' \
      '"${DEST}"' \
      100 \
      180
  '
