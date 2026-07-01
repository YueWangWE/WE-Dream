#!/usr/bin/env bash
# Multi-node multi-GPU DreamDojo LAM latent extraction on the SLURM cluster.
#
# Historical resource-allocation detail omitted.
# its GPUs fail to initialize -- CUDA Error 802 "system not yet initialized" /
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#
# Episodes are split by a stable md5(episode_uid) % 168 hash (same hash the
# convert step uses), so the shards are DISJOINT. Each shard writes its own
# shard_<id>.parquet (+ shard_<id>_parts/) into the shared SHARD_DIR -> no
# cross-shard collision. --resume skips episodes already present in a shard's
# output, so restarts / preemptions are idempotent.
#
# Reads the mp4 index from Step 2 (worldengine_index_mp4.jsonl) with
# --frame_source mp4 --stride 1 (30Hz direct). Latent = z_rep (32-D).
#
# Submit:
#   mkdir -p /mnt/beegfs/datasets/psi-brain/DreamZero-private/data/worldengine/manifests/lam_shards
#   sbatch scripts/data/submit_worldengine_lam_slurm.sh
#
# Monitor:
#   squeue -u "$USER"
#   tail -f data/worldengine/manifests/lam_shards/shard_0.log
#
# After ALL shards finish, the convert step reads the shard dir directly
# (--latent_file data/worldengine/manifests/lam_shards); no manual merge needed.
#
#SBATCH --job-name=we_lam
#SBATCH --partition=gpu
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#SBATCH --gres=gpu:8
#SBATCH --exclusive
# Historical resource-allocation detail omitted.
#SBATCH --time=24:00:00
#SBATCH --output=/mnt/beegfs/datasets/psi-brain/DreamZero-private/data/worldengine/manifests/lam_shards/_node_%a.log

set -uo pipefail

PROJECT=/mnt/beegfs/datasets/psi-brain/DreamZero-private
PYTHON=/mnt/beegfs/shared/miniforge3/envs/dreamzero/bin/python
INDEX_JSONL=data/worldengine/index/worldengine_index_mp4.jsonl
LAM_ROOT=./external/lam_project
LAM_CKPT=/mnt/beegfs/scratch/boqianli/DreamDojo/checkpoints/LAM_400k.ckpt
SHARD_DIR=data/worldengine/manifests/lam_shards
BATCH_SIZE=256
STRIDE=1

# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
NODE_ID=${SLURM_ARRAY_TASK_ID}
BASE=$((NODE_ID * GPUS_PER_NODE))

cd "$PROJECT"
umask 000
mkdir -p "$SHARD_DIR"

# Historical resource-allocation detail omitted.

PIDS=()
# Historical resource-allocation detail omitted.
    SID=$((BASE + g))
    CUDA_VISIBLE_DEVICES=$g PYTHONUNBUFFERED=1 \
    "$PYTHON" scripts/data/extract_dreamdojo_latent_actions.py \
        --index_jsonl "${INDEX_JSONL}" \
        --frame_source mp4 \
        --stride "${STRIDE}" \
        --lam_root "${LAM_ROOT}" \
        --lam_ckpt "${LAM_CKPT}" \
        --device cuda:0 \
        --batch_size "${BATCH_SIZE}" \
        --shard_idx "${SID}" --num_shards "${NUM_SHARDS}" \
        --resume \
        --output_parquet "${SHARD_DIR}/shard_${SID}.parquet" \
        > "${SHARD_DIR}/shard_${SID}.log" 2>&1 &
    PIDS+=($!)
    echo "  shard ${SID} -> cuda:${g} (pid $!)"
done

FAIL=0
for pid in "${PIDS[@]}"; do
    wait "$pid" || FAIL=$((FAIL + 1))
done
echo "[node ${NODE_ID}] DONE end=$(date -u) failed_shards=${FAIL}"
exit "$FAIL"
