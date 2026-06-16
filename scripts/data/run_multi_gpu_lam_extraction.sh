#!/bin/bash
# Multi-GPU parallel LAM extraction with resume support.
#
# Usage:
#   # From index (auto-generates frame pairs):
#   bash scripts/data/run_multi_gpu_lam_extraction.sh \
#       --index_jsonl data/egodex/index/egodex_index.jsonl \
#       --frame_source mp4 --stride 6
#
#   # From existing manifest:
#   bash scripts/data/run_multi_gpu_lam_extraction.sh \
#       --manifest data/egodex/manifests/egodex_5hz_frames.parquet \
#       --frame_source mp4
#
# Resume: just re-run the same command. Each shard auto-skips completed episodes.

set -uo pipefail

# Defaults
INDEX_JSONL=""
MANIFEST=""
FRAME_SOURCE=""
OUTPUT_DIR=""
# Historical resource-allocation detail omitted.
PROCS_PER_GPU=${PROCS_PER_GPU:-1}
BATCH_SIZE=${BATCH_SIZE:-256}
STRIDE=${STRIDE:-1}
LAM_ROOT=${LAM_ROOT:-"./external/lam_project"}
LAM_CKPT=${LAM_CKPT:-"/mnt/beegfs/scratch/boqianli/DreamDojo/checkpoints/LAM_400k.ckpt"}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --index_jsonl)    INDEX_JSONL="$2"; shift 2 ;;
        --manifest)       MANIFEST="$2"; shift 2 ;;
        --frame_source)   FRAME_SOURCE="$2"; shift 2 ;;
        --output_dir)     OUTPUT_DIR="$2"; shift 2 ;;
# Historical resource-allocation detail omitted.
        --batch_size)     BATCH_SIZE="$2"; shift 2 ;;
        --procs_per_gpu)  PROCS_PER_GPU="$2"; shift 2 ;;
        --stride)         STRIDE="$2"; shift 2 ;;
        --lam_root)       LAM_ROOT="$2"; shift 2 ;;
        --lam_ckpt)       LAM_CKPT="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if [[ -z "$INDEX_JSONL" && -z "$MANIFEST" ]]; then
    echo "ERROR: --index_jsonl or --manifest required"; exit 1
fi
if [[ -z "$FRAME_SOURCE" ]]; then echo "ERROR: --frame_source required"; exit 1; fi

# Build source arg for extract script.
if [[ -n "$INDEX_JSONL" ]]; then
    SOURCE_ARG="--index_jsonl $INDEX_JSONL --stride $STRIDE"
    if [[ -z "$OUTPUT_DIR" ]]; then
        OUTPUT_DIR="$(dirname "$(dirname "$INDEX_JSONL")")/manifests"
    fi
else
    SOURCE_ARG="--manifest $MANIFEST"
    if [[ -z "$OUTPUT_DIR" ]]; then
        OUTPUT_DIR="$(dirname "$MANIFEST")"
    fi
fi

SHARD_DIR="${OUTPUT_DIR}/lam_shards"
mkdir -p "$SHARD_DIR"
TOTAL_SHARDS=$((NUM_GPUS * PROCS_PER_GPU))

echo "Launching $TOTAL_SHARDS shards ($PROCS_PER_GPU per GPU, $NUM_GPUS GPUs, resume enabled)..."
echo "  output: $OUTPUT_DIR"
echo "  shards: $SHARD_DIR"
echo "  stride: $STRIDE"
echo ""

PIDS=()
for i in $(seq 0 $((TOTAL_SHARDS - 1))); do
    GPU_ID=$((i % NUM_GPUS))
    CUDA_VISIBLE_DEVICES=$GPU_ID python scripts/data/extract_dreamdojo_latent_actions.py \
        $SOURCE_ARG \
        --frame_source "$FRAME_SOURCE" \
        --lam_root "$LAM_ROOT" \
        --lam_ckpt "$LAM_CKPT" \
        --device "cuda:0" \
        --batch_size "$BATCH_SIZE" \
        --shard_idx "$i" --num_shards "$TOTAL_SHARDS" \
        --resume \
        --output_parquet "${SHARD_DIR}/shard_${i}.parquet" \
        > "${SHARD_DIR}/shard_${i}.log" 2>&1 &
    PIDS+=($!)
    echo "  shard $i -> cuda:$GPU_ID (pid $!)"
done

echo ""
echo "Logs: ${SHARD_DIR}/shard_*.log"
echo "Monitoring progress every 30s..."
echo ""

while true; do
    ALIVE=0
    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            ALIVE=$((ALIVE + 1))
        fi
    done
    if [[ $ALIVE -eq 0 ]]; then break; fi

    echo "[$(date +%H:%M:%S)] running=$ALIVE/$TOTAL_SHARDS"
    for i in $(seq 0 $((TOTAL_SHARDS - 1))); do
        PROG=$(grep '\[progress\]' "${SHARD_DIR}/shard_${i}.log" 2>/dev/null | tail -1 | sed 's/.*\[progress\] //' || true)
        if [[ -n "$PROG" ]]; then
            echo "  shard$i: $PROG"
        fi
    done
    echo ""
    sleep 30
done

wait
echo "All shards done. Merging..."

MERGED="${OUTPUT_DIR}/dreamdojo_latent_actions.parquet"

python -c "
import pyarrow.parquet as pq, pyarrow as pa
from pathlib import Path
files = sorted(Path('${SHARD_DIR}').glob('shard_*.parquet'))
tables = [pq.read_table(f) for f in files if f.stat().st_size > 0]
if tables:
    pq.write_table(pa.concat_tables(tables), '${MERGED}')
    print('Merged', sum(len(t) for t in tables), 'rows ->', '${MERGED}')
else:
    print('ERROR: no shard files with data')
"

echo "Done! Output: $MERGED"
