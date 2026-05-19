#!/usr/bin/env bash
# Historical resource-allocation detail omitted.
# Runs 8 parallel shards (one per GPU) with resume support.
#
# Usage:
#   cd /mnt/beegfs/heng/DreamZero-private
#   bash scripts/data/submit_lam_extraction_beegfs.sh

set -euo pipefail

PROJECT=/mnt/beegfs/heng/DreamZero-private
PYTHON=/mnt/beegfs/heng/envs/dreamzero/bin/python

INDEX_JSONL=data/egoverse/index/egoverse_index.jsonl
FRAME_SOURCE=egoverse_zarr
LAM_ROOT=./external/lam_project
LAM_CKPT=/mnt/beegfs/heng/DreamDojo/checkpoints/LAM_400k.ckpt
BATCH_SIZE=256
# Historical resource-allocation detail omitted.
SHARD_DIR=data/egoverse/manifests/lam_shards_30hz_8
TOTAL_SHARDS=${NUM_GPUS}

cd "$PROJECT"
mkdir -p "$SHARD_DIR"

echo "[lam_extract] Using $TOTAL_SHARDS shards on $NUM_GPUS GPUs"
echo "[lam_extract] index: $INDEX_JSONL"
echo "[lam_extract] shards: $SHARD_DIR"
echo "[lam_extract] ckpt:   $LAM_CKPT"
echo ""

PIDS=()
for SHARD_ID in $(seq 0 $((TOTAL_SHARDS - 1))); do
    GPU_ID=$((SHARD_ID % NUM_GPUS))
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
echo "Logs: $SHARD_DIR/shard_*.log"
echo "Monitor:  tail -f $SHARD_DIR/shard_0.log"
echo "Watching for completion..."
echo ""

while true; do
    ALIVE=0
    for pid in "${PIDS[@]}"; do
        kill -0 "$pid" 2>/dev/null && ALIVE=$((ALIVE + 1))
    done
    [[ $ALIVE -eq 0 ]] && break
    echo "[$(date +%H:%M:%S)] running=$ALIVE/$TOTAL_SHARDS"
    for i in $(seq 0 $((TOTAL_SHARDS - 1))); do
        PROG=$(grep '\[progress\]' "${SHARD_DIR}/shard_${i}.log" 2>/dev/null | tail -1 | sed 's/.*\[progress\] //' || true)
        [[ -n "$PROG" ]] && echo "  shard$i: $PROG"
    done
    sleep 60
done

wait
echo ""
echo "[lam_extract] All shards done.  Merging..."

MERGED=data/egoverse/manifests/dreamdojo_latent_actions.parquet

"$PYTHON" - <<EOF
import pyarrow.parquet as pq
from pathlib import Path

files = sorted(Path('${SHARD_DIR}').glob('shard_*.parquet'))
files = [f for f in files if f.stat().st_size > 0]
out = '${MERGED}'

writer = None
total = 0
for i, f in enumerate(files):
    t = pq.read_table(f)
    if writer is None:
        writer = pq.ParquetWriter(out, t.schema)
    writer.write_table(t)
    total += len(t)
    del t
    print(f'[{i+1}/{len(files)}] {f.name}  cumulative={total:,}', flush=True)

if writer:
    writer.close()
print(f'Done. Total rows: {total:,}  ->  {out}')
EOF

echo "[lam_extract] Merged -> $MERGED"
