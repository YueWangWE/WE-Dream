#!/usr/bin/env bash
# Multi-node multi-GPU LAM latent extraction for the v25 delivery.
#
# Same structure as submit_worldengine_lam_slurm_new.sh, but every path in that
# one still points at /mnt/beegfs, which no longer exists after the storage
# rebuild -- including its #SBATCH --output, which would make the job die with
# no log at all. This is the v25 copy with live paths; the old script is left
# untouched for the previous delivery.
#
# Historical resource-allocation detail omitted.
# writing its own shard_<id>.parquet into the shared SHARD_DIR. --resume skips
# episodes already in a shard's output, so restarts are idempotent.
#
# Safe to stop and continue later, including on another machine, as long as
# NUM_SHARDS is unchanged (see below) and shard_<id>_parts/ comes along: a part
# file is written whole at each episode boundary, so nothing half-done is ever
# mistaken for finished. --drop_corrupt_parts clears the one part that a kill
# can truncate; --resume has already redone that episode by then.
#
# ⚠ NUM_SHARDS = NUM_NODES x GPUS_PER_NODE is baked into the episode->shard
# assignment. Changing either after a partial run re-shuffles every episode and
# invalidates the work done so far. Decide before starting.
#
# Submit:
#   sbatch scripts/data/submit_worldengine_v25_lam.sh
# Historical resource-allocation detail omitted.
#     ^ if you change the array length you MUST also export NUM_NODES to match.
#
# Monitor:
#   tail -f data/worldengine_v25/manifests/lam_shards/shard_0.log
#
#SBATCH --job-name=we25_lam
#SBATCH --partition=gpu
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --time=48:00:00
#SBATCH --output=/mnt/cachefs/boqianli/slurm_logs/we25_lam-%A_%a.log

# No -e: one failing GPU shard must not kill the other seven on this node.
set -uo pipefail

# ---- CONFIG (override by exporting these before sbatch) -------------------
PROJECT=${PROJECT:-/mnt/cachefs/boqianli/projects/psi-brain/code/DreamZero-private}
PYTHON=${PYTHON:-/mnt/cachefs/boqianli/miniforge3/envs/dreamzero/bin/python}
INDEX_JSONL=${INDEX_JSONL:-data/worldengine_v25/index/mp4_index.jsonl}
SHARD_DIR=${SHARD_DIR:-data/worldengine_v25/manifests/lam_shards}
LAM_ROOT=${LAM_ROOT:-./external/lam_project}
LAM_CKPT=${LAM_CKPT:-/mnt/cachefs/boqianli/checkpoints/LAM_400k.ckpt}
BATCH_SIZE=${BATCH_SIZE:-256}
STRIDE=${STRIDE:-1}
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
# ---------------------------------------------------------------------------

# decord's default EOF retry budget is below our episode lengths and runs out
# under load on perfectly good files. See PSI_BRAIN_SCALE_UP_NEW_NEW.md Step 0.0.
export DECORD_EOF_RETRY_MAX=${DECORD_EOF_RETRY_MAX:-40960}

NUM_SHARDS=$((NUM_NODES * GPUS_PER_NODE))
NODE_ID=${SLURM_ARRAY_TASK_ID:-0}
BASE=$((NODE_ID * GPUS_PER_NODE))

cd "$PROJECT" || { echo "ERROR: cannot cd to PROJECT=$PROJECT"; exit 1; }
umask 000
mkdir -p "$SHARD_DIR"

# Check once here rather than letting all GPUS_PER_NODE background jobs fail
# separately with the same error buried in eight per-shard logs.
if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: PYTHON not executable: $PYTHON"
    exit 1
fi
if [[ ! -f "$LAM_CKPT" ]]; then
    echo "ERROR: LAM checkpoint not found: $LAM_CKPT"
    echo "Fetch it with: bash scripts/data/download_lam_checkpoint.sh"
    exit 1
fi
if [[ ! -f "$INDEX_JSONL" ]]; then
    echo "ERROR: index not found: $INDEX_JSONL"
    echo "Step 2 writes one index per batch; merge them first:"
    echo "  python scripts/data/merge_worldengine_v25_index.py \\"
    echo "    --index_dir <work_root>/index --output ${INDEX_JSONL}"
    exit 1
fi

# A stale array length silently halves (or doubles) the shard space and every
# --resume check then looks at the wrong shard's output.
if [[ -n "${SLURM_ARRAY_TASK_COUNT:-}" && "${SLURM_ARRAY_TASK_COUNT}" != "${NUM_NODES}" ]]; then
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
    exit 1
fi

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
        --resume --drop_corrupt_parts \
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
