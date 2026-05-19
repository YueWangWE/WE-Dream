#!/usr/bin/env bash
# Redistributed LAM extraction: re-run the killed stragglers' backlog spread
# Historical resource-allocation detail omitted.
# redist_lists/list_<k>.txt and writes redist_shards/redist_<k>.parquet.
#
# Prereq: run redistribute_lam_remaining.py first to generate the list files.
#
# Usage (run on each node separately):
#   wh4:  bash scripts/data/submit_lam_redistribute_multinode.sh 0   # workers  0-7
#   wh2:  bash scripts/data/submit_lam_redistribute_multinode.sh 1   # workers  8-15
#   wh3:  bash scripts/data/submit_lam_redistribute_multinode.sh 2   # workers 16-23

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
LIST_DIR=${SHARD_DIR}/redist_lists
OUT_DIR=${SHARD_DIR}/redist_shards

# Historical resource-allocation detail omitted.

cd "$PROJECT"
mkdir -p "$OUT_DIR"
chmod a+w "$OUT_DIR" 2>/dev/null || true

if [[ ! -d "$LIST_DIR" ]]; then
    echo "ERROR: $LIST_DIR not found. Run redistribute_lam_remaining.py first." >&2
    exit 1
fi

echo "[node ${NODE_ID}] hostname=$(hostname)"
# Historical resource-allocation detail omitted.
echo "[node ${NODE_ID}] lists:  $LIST_DIR"
echo "[node ${NODE_ID}] output: $OUT_DIR"
echo ""

PIDS=()
# Historical resource-allocation detail omitted.
    W_ID=$((BASE_W + GPU_ID))
    LIST_FILE="${LIST_DIR}/list_${W_ID}.txt"
    if [[ ! -s "$LIST_FILE" ]]; then
        echo "  worker $W_ID -> cuda:$GPU_ID  (SKIP: $LIST_FILE empty/missing)"
        continue
    fi
    {
        echo "[worker ${W_ID}] hostname=$(hostname) cuda:${GPU_ID}"
        CUDA_VISIBLE_DEVICES=${GPU_ID} PYTHONPATH=${PROJECT} PYTHONUNBUFFERED=1 \
        "$PYTHON" scripts/data/extract_dreamdojo_latent_actions.py \
            --index_jsonl "${INDEX_JSONL}" \
            --frame_source "${FRAME_SOURCE}" \
            --lam_root "${LAM_ROOT}" \
            --lam_ckpt "${LAM_CKPT}" \
            --device cuda:0 \
            --batch_size "${BATCH_SIZE}" \
            --episode_list "${LIST_FILE}" \
            --resume \
            --output_parquet "${OUT_DIR}/redist_${W_ID}.parquet"
        echo "[worker ${W_ID}] DONE"
    } > "${OUT_DIR}/redist_${W_ID}.log" 2>&1 &
    PIDS+=($!)
    echo "  worker $W_ID -> cuda:$GPU_ID  (pid $!)"
done

echo ""
echo "Logs: tail -f $OUT_DIR/redist_${BASE_W}.log"
echo ""

while true; do
    ALIVE=0
    for pid in "${PIDS[@]}"; do
        kill -0 "$pid" 2>/dev/null && ALIVE=$((ALIVE + 1))
    done
    [[ $ALIVE -eq 0 ]] && break
    echo "[$(date +%H:%M:%S)] node=${NODE_ID} running=$ALIVE/${#PIDS[@]}"
# Historical resource-allocation detail omitted.
        W_ID=$((BASE_W + GPU_ID))
        PROG=$(grep 'Extracting:' "${OUT_DIR}/redist_${W_ID}.log" 2>/dev/null | tail -1 || true)
        [[ -n "$PROG" ]] && echo "  worker${W_ID}: $PROG"
    done
    sleep 60
done

wait
echo "[node ${NODE_ID}] All redistribution workers done."
