#!/usr/bin/env bash
# Multi-node multi-GPU DreamDojo LAM latent extraction (NEW delivery format).
#
# NUM_NODES x GPUS_PER_NODE shards. Episodes are split by the same stable
# md5(episode_uid) % NUM_SHARDS hash the convert step uses, so shards are
# DISJOINT and each writes its own shard_<id>.parquet into the shared SHARD_DIR.
# --resume skips episodes already present in a shard's output, so restarts and
# preemptions are idempotent.
#
# Reads the mp4 index from Step 2 with --frame_source mp4 --stride 1 (30 Hz
# direct). Latent = z_rep (32-D).
#
# ---------------------------------------------------------------------------
# PORTING TO ANOTHER CLUSTER -- edit these two places:
#   1. The #SBATCH block below (partition, array size, gres, time, log path).
#      SBATCH directives cannot read shell variables, so edit them literally.
#   2. The CONFIG block (or export the same names before calling sbatch).
# Keep NUM_NODES equal to the array length and GPUS_PER_NODE equal to --gres.
# NUM_SHARDS is derived from them; changing it after a partial run would
# re-shuffle episode->shard assignment, so fix it before starting.
# ---------------------------------------------------------------------------
#
# Submit:
#   mkdir -p data/worldengine_new/manifests/lam_shards
#   sbatch scripts/data/submit_worldengine_lam_slurm_new.sh
#
# Monitor:
#   squeue -u "$USER"
#   tail -f data/worldengine_new/manifests/lam_shards/shard_0.log
#
# After ALL shards finish the convert step reads the shard dir directly
# (--latent_file data/worldengine_new/manifests/lam_shards); no manual merge.
#
#SBATCH --job-name=we_lam_new
#SBATCH --partition=gpu
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --time=24:00:00
#SBATCH --output=/mnt/beegfs/datasets/gt_wam_data/code/DreamZero-private/data/worldengine_new/manifests/lam_shards/_node_%a.log

# No -e: one failing GPU shard must not kill the other seven on this node.
set -uo pipefail

# ---- CONFIG (override by exporting these before sbatch) -------------------
PROJECT=${PROJECT:-/mnt/beegfs/datasets/gt_wam_data/code/DreamZero-private}
PYTHON=${PYTHON:-/mnt/beegfs/shared/miniforge3/envs/dreamzero/bin/python}
INDEX_JSONL=${INDEX_JSONL:-data/worldengine_new/index/worldengine_index_mp4.jsonl}
SHARD_DIR=${SHARD_DIR:-data/worldengine_new/manifests/lam_shards}
LAM_ROOT=${LAM_ROOT:-./external/lam_project}
LAM_CKPT=${LAM_CKPT:-/mnt/beegfs/scratch/boqianli/DreamDojo/checkpoints/LAM_400k.ckpt}
BATCH_SIZE=${BATCH_SIZE:-256}
STRIDE=${STRIDE:-1}
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
# ---------------------------------------------------------------------------

NUM_SHARDS=$((NUM_NODES * GPUS_PER_NODE))
NODE_ID=${SLURM_ARRAY_TASK_ID:-0}
BASE=$((NODE_ID * GPUS_PER_NODE))

cd "$PROJECT"
umask 000
mkdir -p "$SHARD_DIR"

# Check once here rather than letting all GPUS_PER_NODE background jobs fail
# separately with the same error buried in eight per-shard logs.
if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: PYTHON not executable: $PYTHON"
    echo "Set it for your cluster: PYTHON=/your/env/bin/python sbatch $0"
    exit 1
fi

if [[ ! -f "$LAM_CKPT" ]]; then
    echo "ERROR: LAM checkpoint not found: $LAM_CKPT"
    echo "Fetch it with: bash scripts/data/download_lam_checkpoint.sh"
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
