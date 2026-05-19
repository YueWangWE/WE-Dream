#!/usr/bin/env bash
# Multi-node EgoVerse zarr -> LeRobot conversion for the beegfs cluster.
# Historical resource-allocation detail omitted.
# (global episode_idx %% num_shards == node_id) into the SAME output_root.
# episode_idx is deterministic (precomputed uid_to_idx map), so per-episode
# output paths never collide and --resume makes restarts idempotent.
#
# Prereq: LAM latents merged into the single parquet (Step 2d).
#
# Usage (run on each node separately):
#   wh4:  bash scripts/data/submit_convert_egoverse_multinode.sh 0   # shard 0/3
#   wh2:  bash scripts/data/submit_convert_egoverse_multinode.sh 1   # shard 1/3
#   wh3:  bash scripts/data/submit_convert_egoverse_multinode.sh 2   # shard 2/3
#
# Historical resource-allocation detail omitted.
#   pkill -f convert_30hz_manifest_to_lerobot.py

set -euo pipefail

NODE_ID=${1:?Usage: $0 <node_id>   # node_id: 0, 1, or 2}

PROJECT=/mnt/beegfs/heng/DreamZero-private
PYTHON=/mnt/beegfs/heng/envs/dreamzero/bin/python

INDEX_JSONL=data/egoverse/index/egoverse_index.jsonl
OUTPUT_ROOT=data/egoverse_latent_pretrain_lerobot
LOG_DIR=${OUTPUT_ROOT}/convert_logs

NUM_SHARDS=3
# Per-node latent slice (run split_latent_by_shard.py once first). Each node
# reads only its ~1/NUM_SHARDS file -> no cross-node 18 GB re-scan/contention.
LATENT_FILE=data/egoverse/manifests/dreamdojo_latent_actions_shard${NODE_ID}of${NUM_SHARDS}.parquet
NUM_WORKERS=48          # per-node multiprocessing pool (255 cores avail; beegfs I/O bound)
VIDEO_KEY=front
FPS=30
STATE_DIM=1
CHUNK_SIZE=1000
# Each batch re-reads the whole ~6GB per-shard latent file once (cost ~constant
# regardless of batch size), so fewer/larger batches cut total latent-load time
# ~linearly. 6000 -> ~10 batches/node (~20 min) vs 3000 -> ~19 (~38 min).
# Peak RAM ~15-20GB/batch (latent df + manifest + merge/sort); fine on this box.
MANIFEST_BATCH=6000

cd "$PROJECT"

# Historical resource-allocation detail omitted.
# Every chunk-NNN/ dir is created on demand by whichever node hits it first;
# without a permissive umask the other two nodes get "Permission denied" on
# its .mp4.tmp. umask 000 -> new dirs 777 / files 666, writable by all nodes.
umask 000
mkdir -p "$OUTPUT_ROOT" "$LOG_DIR"
# Historical resource-allocation detail omitted.
# by all nodes too. Best-effort: only the owner can chmod files it owns.
chmod -R a+rwX "$OUTPUT_ROOT" 2>/dev/null || true

if [[ ! -f "$LATENT_FILE" ]]; then
    echo "ERROR: per-shard latent file not found: $LATENT_FILE" >&2
    echo "       run scripts/data/split_latent_by_shard.py first (needs the" >&2
    echo "       merged parquet from scripts/data/merge_lam_final.py, Step 2d)." >&2
    exit 1
fi

echo "[node ${NODE_ID}] hostname=$(hostname)"
echo "[node ${NODE_ID}] shard ${NODE_ID}/${NUM_SHARDS}  workers=${NUM_WORKERS}"
echo "[node ${NODE_ID}] latents: $LATENT_FILE"
echo "[node ${NODE_ID}] output:  $OUTPUT_ROOT (shared)"
echo "[node ${NODE_ID}] log:     $LOG_DIR/node_${NODE_ID}.log"
echo ""

PYTHONPATH=${PROJECT} PYTHONUNBUFFERED=1 \
"$PYTHON" scripts/data/convert_30hz_manifest_to_lerobot.py \
    --index_jsonl "${INDEX_JSONL}" \
    --latent_file "${LATENT_FILE}" \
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
    --shard_idx "${NODE_ID}" --num_shards "${NUM_SHARDS}" \
    2>&1 | stdbuf -oL tr -d '\000' | tee "${LOG_DIR}/node_${NODE_ID}.log"

echo "[node ${NODE_ID}] Done."
