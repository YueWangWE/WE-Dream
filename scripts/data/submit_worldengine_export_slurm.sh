#!/usr/bin/env bash
# Multi-node WorldEngine av1 mcap -> h264 mp4 export on the SLURM cluster.
#
# Historical resource-allocation detail omitted.
# md5(episode_uid) % 22 hash, so the shards are DISJOINT: different nodes write
# different <uid>.mp4 files into the SAME shared output_dir -> no write collision.
# --resume makes this idempotent: already-exported mp4s are skipped, and any
# episodes that failed during the earlier beegfs outage (no mp4) are re-done.
#
# Each shard runs with --threads 1 --num_workers 0 (= use ALL cores of its node,
# 224), which the bench confirmed is the fastest batch setup for this CPU x264
# transcode.
#
# Per-shard mp4 index files are written as
#   data/worldengine/index/worldengine_index_mp4.shardNNNN.jsonl
# (the export script auto-appends the shard suffix when num_shards > 1).
# Concatenate them into worldengine_index_mp4.jsonl once ALL shards finish.
#
# Submit:
#   mkdir -p /mnt/beegfs/datasets/psi-brain/DreamZero-private/data/worldengine/export_logs
#   sbatch scripts/data/submit_worldengine_export_slurm.sh
#
# Monitor:
#   squeue -u "$USER"
#   tail -f data/worldengine/export_logs/export_shard_0.log
#
#SBATCH --job-name=we_export
#SBATCH --partition=gpu
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/beegfs/datasets/psi-brain/DreamZero-private/data/worldengine/export_logs/export_shard_%a.log

set -euo pipefail

PROJECT=/mnt/beegfs/datasets/psi-brain/DreamZero-private
PYTHON=/mnt/beegfs/shared/miniforge3/envs/dreamzero/bin/python
NUM_SHARDS=22
SHARD=${SLURM_ARRAY_TASK_ID}

cd "$PROJECT"
# Same user on every node, but keep dirs/files group-writable defensively so a
# shared output tree never trips permission errors across nodes.
umask 000

echo "[shard ${SHARD}/${NUM_SHARDS}] host=$(hostname) start=$(date -u) cores=$(nproc)"

PYTHONUNBUFFERED=1 "$PYTHON" scripts/data/export_worldengine_videos.py \
  --index_jsonl data/worldengine/index/worldengine_index.jsonl \
  --output_dir data/worldengine/videos_down_lview \
  --output_index_jsonl data/worldengine/index/worldengine_index_mp4.jsonl \
  --video_topic /image/camera/down/lview/image \
  --codec h264 --preset veryfast \
  --threads 1 --num_workers 0 \
  --num_shards "${NUM_SHARDS}" --shard_idx "${SHARD}" \
  --resume

echo "[shard ${SHARD}] DONE end=$(date -u)"
