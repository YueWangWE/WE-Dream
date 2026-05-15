#!/usr/bin/env bash
#SBATCH --job-name=boqianli-hf-wam-psi
#SBATCH --partition=gpu
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/mnt/beegfs/scratch/boqianli/slurm_logs/hf-wam-psi-%j.out
#SBATCH --error=/mnt/beegfs/scratch/boqianli/slurm_logs/hf-wam-psi-%j.err

# WAM Psi Egoverse：通过容器下载 HuggingFace 数据集。
# 裸机节点无外网，必须通过 --container-image 才有网络出口。
#
# 提交方式：
#   HF_TOKEN=hf_xxx sbatch scripts/data/download_wam_psi_egodex_manifest.sbatch
# 若无需 token（公开 repo）直接 sbatch 即可。

set -euo pipefail

REPO_ID="Boqian-Li/WAM_Psi_Egoverse_dataset"
LOCAL_DIR="/mnt/beegfs/datasets/gt_wam_data/v1/WAM_Psi_Egoverse_dataset"

srun \
  --container-image=/mnt/beegfs/containers/nvidia-pytorch-25.06-py3-cuda12.9.sqsh \
  --container-mounts=/mnt/beegfs:/mnt/beegfs \
  --container-workdir=/mnt/beegfs/scratch/boqianli \
  bash -lc "
    source /mnt/beegfs/scratch/boqianli/container_env.sh

    # 中国集群可能需要镜像站；若官方能通则注释掉下面这行
    export HF_ENDPOINT=https://hf-mirror.com

    pip install -q huggingface_hub[hf_transfer]
    export HF_HUB_ENABLE_HF_TRANSFER=1

    # 若设了 HF_TOKEN 则传入
    if [ -n \"\${HF_TOKEN:-}\" ]; then
      huggingface-cli login --token \"\$HF_TOKEN\" 2>/dev/null || true
    fi

    echo \"[\$(date '+%F %T')] Starting download: $REPO_ID -> $LOCAL_DIR\"

    huggingface-cli download $REPO_ID \
      --repo-type dataset \
      --local-dir $LOCAL_DIR

    echo \"[\$(date '+%F %T')] Download complete.\"
    echo \"Disk usage:\"
    du -sh $LOCAL_DIR
    echo \"File count:\"
    find $LOCAL_DIR -type f | wc -l
  "
