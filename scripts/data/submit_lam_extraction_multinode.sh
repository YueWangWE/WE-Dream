#!/usr/bin/env bash
# Historical resource-allocation detail omitted.
# Each node handles 8 shards.  All nodes share /mnt/beegfs output dir.
#
# Usage (run on each node separately):
#   wh4:  bash scripts/data/submit_lam_extraction_multinode.sh 0   # shards  0-7
#   wh2:  bash scripts/data/submit_lam_extraction_multinode.sh 1   # shards  8-15
#   wh3:  bash scripts/data/submit_lam_extraction_multinode.sh 2   # shards 16-23

set -euo pipefail

NODE_ID=${1:?Usage: $0 <node_id>   # node_id: 0, 1, or 2}

PROJECT=/mnt/beegfs/heng/DreamZero-private
PYTHON=/mnt/beegfs/heng/envs/dreamzero/bin/python

INDEX_JSONL=data/egoverse/index/egoverse_index.jsonl
FRAME_SOURCE=egoverse_zarr
LAM_ROOT=./external/lam_project
LAM_CKPT=/mnt/beegfs/heng/DreamDojo/checkpoints/LAM_400k.ckpt
BATCH_SIZE=256
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
SHARD_DIR=data/egoverse/manifests/lam_shards_30hz_24

# Historical resource-allocation detail omitted.

cd "$PROJECT"
mkdir -p "$SHARD_DIR"
chmod a+w "$SHARD_DIR" 2>/dev/null || true

echo "[node ${NODE_ID}] hostname=$(hostname)"
# Historical resource-allocation detail omitted.
echo "[node ${NODE_ID}] output: $SHARD_DIR"
echo ""

PIDS=()
# Historical resource-allocation detail omitted.
    SHARD_ID=$((BASE_SHARD + GPU_ID))
    {
        echo "[shard ${SHARD_ID}] hostname=$(hostname) cuda:${GPU_ID}"
        CUDA_VISIBLE_DEVICES=${GPU_ID} PYTHONPATH=${PROJECT} PYTHONUNBUFFERED=1 \
        "$PYTHON" scripts/data/extract_dreamdojo_latent_actions.py \
            --index_jsonl "${INDEX_JSONL}" \
            --frame_source "${FRAME_SOURCE}" \
            --lam_root "${LAM_ROOT}" \
            --lam_ckpt "${LAM_CKPT}" \
            --device cuda:0 \
            --batch_size "${BATCH_SIZE}" \
            --shard_idx "${SHARD_ID}" --num_shards "${TOTAL_SHARDS}" \
            --resume \
            --output_parquet "${SHARD_DIR}/shard_${SHARD_ID}.parquet"
        echo "[shard ${SHARD_ID}] DONE"
    } > "${SHARD_DIR}/shard_${SHARD_ID}.log" 2>&1 &
    PIDS+=($!)
    echo "  shard $SHARD_ID -> cuda:$GPU_ID  (pid $!)"
done

echo ""
echo "Logs: tail -f $SHARD_DIR/shard_${BASE_SHARD}.log"
echo ""

while true; do
    ALIVE=0
    for pid in "${PIDS[@]}"; do
        kill -0 "$pid" 2>/dev/null && ALIVE=$((ALIVE + 1))
    done
    [[ $ALIVE -eq 0 ]] && break
    echo "[$(date +%H:%M:%S)] node=${NODE_ID} running=$ALIVE/$NUM_GPUS"
# Historical resource-allocation detail omitted.
        SHARD_ID=$((BASE_SHARD + GPU_ID))
        PROG=$(grep 'Extracting:' "${SHARD_DIR}/shard_${SHARD_ID}.log" 2>/dev/null | tail -1 || true)
        [[ -n "$PROG" ]] && echo "  shard${SHARD_ID}: $PROG"
    done
    sleep 60
done

wait
echo "[node ${NODE_ID}] All shards done."
