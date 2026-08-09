#!/usr/bin/env bash
# Multi-node WorldEngine av1 mcap -> h264 mp4 export (NEW delivery format).
#
# Episodes are split by a stable md5(episode_uid) % NUM_SHARDS hash, so shards
# are DISJOINT: different nodes write different <uid>.mp4 files into the SAME
# shared output dir, no write collision. --resume makes it idempotent: existing
# mp4s are skipped, so a preempted or crashed array task just re-runs.
#
# Each shard uses --threads 1 --num_workers 0 (all cores of its node running one
# episode each), the fastest batch setup for this CPU x264 transcode.
#
# ---------------------------------------------------------------------------
# PORTING TO ANOTHER CLUSTER -- edit these two places:
#   1. The #SBATCH block below (partition, array size, time limit, log path).
#      SBATCH directives are parsed by sbatch itself and CANNOT read variables,
#      so the log path must be edited literally.
#   2. The CONFIG block (or export the same names before calling sbatch).
# Historical resource-allocation detail omitted.
# ---------------------------------------------------------------------------
#
# Submit:
#   mkdir -p data/worldengine_new/export_logs
#   sbatch scripts/data/submit_worldengine_export_slurm_new.sh
#
# Monitor:
#   squeue -u "$USER"
#   tail -f data/worldengine_new/export_logs/export_shard_0.log
#
#SBATCH --job-name=we_export_new
#SBATCH --partition=gpu
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/beegfs/datasets/gt_wam_data/code/DreamZero-private/data/worldengine_new/export_logs/export_shard_%a.log

set -euo pipefail

# ---- CONFIG (override by exporting these before sbatch) -------------------
PROJECT=${PROJECT:-/mnt/beegfs/datasets/gt_wam_data/code/DreamZero-private}
PYTHON=${PYTHON:-/mnt/beegfs/shared/miniforge3/envs/dreamzero/bin/python}
INDEX_JSONL=${INDEX_JSONL:-data/worldengine_new/index/worldengine_index.jsonl}
OUTPUT_DIR=${OUTPUT_DIR:-data/worldengine_new/videos_down_lview}
OUTPUT_INDEX=${OUTPUT_INDEX:-data/worldengine_new/index/worldengine_index_mp4.jsonl}
VIDEO_TOPIC=${VIDEO_TOPIC:-/image/camera/down/lview/image}
NUM_SHARDS=${NUM_SHARDS:-22}
# ---------------------------------------------------------------------------

SHARD=${SLURM_ARRAY_TASK_ID:-0}

cd "$PROJECT"
# Same user on every node, but keep files group-writable defensively so a shared
# output tree never trips permission errors across nodes.
umask 000
mkdir -p "$OUTPUT_DIR" "$(dirname "$OUTPUT_INDEX")"

if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: PYTHON not executable: $PYTHON"
    echo "Set it for your cluster: PYTHON=/your/env/bin/python sbatch $0"
    exit 1
fi

echo "[shard ${SHARD}/${NUM_SHARDS}] host=$(hostname) start=$(date -u) cores=$(nproc)"

# --codec h264 is REQUIRED: OpenCV/decord cannot decode the source av1.
# The exporter passes -g 30 internally so decord can seek reliably in long
# episodes (see docs/PSI_BRAIN_SCALE_UP_NEW.md, "decord long-video bug").
PYTHONUNBUFFERED=1 "$PYTHON" scripts/data/export_worldengine_videos.py \
  --index_jsonl "${INDEX_JSONL}" \
  --output_dir "${OUTPUT_DIR}" \
  --output_index_jsonl "${OUTPUT_INDEX}" \
  --video_topic "${VIDEO_TOPIC}" \
  --codec h264 --preset veryfast \
  --threads 1 --num_workers 0 \
  --num_shards "${NUM_SHARDS}" --shard_idx "${SHARD}" \
  --resume

echo "[shard ${SHARD}] DONE end=$(date -u)"
# The exporter only appends a .shardNNNN suffix when num_shards > 1; with a
# single shard it already wrote the final index and there is nothing to merge.
if [[ "${NUM_SHARDS}" -gt 1 ]]; then
    echo "When ALL shards finish, merge the per-shard indexes:"
    echo "  cat ${OUTPUT_INDEX%.jsonl}.shard*.jsonl > ${OUTPUT_INDEX}"
fi
