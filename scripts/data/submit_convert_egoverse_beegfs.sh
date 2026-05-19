#!/usr/bin/env bash
# Historical resource-allocation detail omitted.
# Runs convert_30hz_manifest_to_lerobot.py with --resume.
#
# Usage:
#   cd /mnt/beegfs/heng/DreamZero-private
#   bash scripts/data/submit_convert_egoverse_beegfs.sh

set -euo pipefail

PROJECT=/mnt/beegfs/heng/DreamZero-private
PYTHON=/mnt/beegfs/heng/envs/dreamzero/bin/python

INDEX_JSONL=data/egoverse/index/egoverse_index.jsonl
LATENT_DIR=data/egoverse/manifests/dreamdojo_latent_actions.parquet
OUTPUT_ROOT=data/egoverse_latent_pretrain_lerobot
LOG_DIR=${OUTPUT_ROOT}/convert_logs

VIDEO_KEY=front
FPS=30
STATE_DIM=1
CHUNK_SIZE=1000
MANIFEST_BATCH=3000
NUM_WORKERS=12

cd "$PROJECT"
mkdir -p "$OUTPUT_ROOT" "$LOG_DIR"

echo "[convert] index:   $INDEX_JSONL"
echo "[convert] latents: $LATENT_DIR"
echo "[convert] output:  $OUTPUT_ROOT"
echo "[convert] workers: $NUM_WORKERS"
echo "[convert] log:     $LOG_DIR/convert.log"
echo ""

PYTHONPATH=${PROJECT} PYTHONUNBUFFERED=1 \
"$PYTHON" scripts/data/convert_30hz_manifest_to_lerobot.py \
    --index_jsonl "${INDEX_JSONL}" \
    --latent_file "${LATENT_DIR}" \
    --frame_source egoverse_zarr \
    --video_mode reencode \
    --num_workers "${NUM_WORKERS}" \
    --output_root "${OUTPUT_ROOT}" \
    --video_key "${VIDEO_KEY}" \
    --fps "${FPS}" \
    --state_dim "${STATE_DIM}" \
    --chunk_size "${CHUNK_SIZE}" \
    --train_ratio 1.0 \
    --val_ratio 0.0 \
    --test_ratio 0.0 \
    --manifest_episode_batch "${MANIFEST_BATCH}" \
    --resume \
    2>&1 | tee "${LOG_DIR}/convert.log"

echo "[convert] Done."
