#!/usr/bin/env bash
# Redistributed LAM extraction for the v25 delivery -- the "node count no longer
# matches the original run" path.
#
# Historical resource-allocation detail omitted.
# already done, living in shard_<n>_parts/. The node count has since changed
# repeatedly (20 -> 14 -> 17 -> 16, the last one because fluence4 went out for
# maintenance), and no such count divides 160 evenly, so
# submit_worldengine_v25_lam.sh cannot be reused: its NUM_SHARDS would follow
# the node count and md5(uid) % NUM_SHARDS reshuffles every episode,
# invalidating everything already finished.
#
# Instead redistribute_lam_remaining.py replays the 160-shard assignment,
# subtracts what the parts dirs already hold, and splits the backlog into one
# even list per worker. --episode_list makes the extractor ignore
# --shard_idx/--num_shards entirely, which is what decouples worker count from
# the shard count. Each worker writes its own redist_<k>.parquet, so nothing
# ever touches another worker's output -- or the original shard_<n>_parts/.
#
# Because the count can change again, re-run the prereq before every submit:
# it now also subtracts what earlier redistribute rounds finished (which live
# in redist_shards/, invisible to the shard_<n>_parts/ scan), so a round can be
# cancelled and re-split at any width without redoing work.
#
#   python scripts/data/redistribute_lam_remaining.py \
#     --index_jsonl data/worldengine_v25/index/mp4_index.jsonl \
#     --shard_dir   data/worldengine_v25/manifests/lam_shards \
#     --num_shards 160 --incomplete_shards $(seq -s, 0 159) \
#     --total_workers 128 --frame_source mp4 --min_frames 50
#
# Narrowing the width also leaves stale list_<k>.txt above the new range; delete
# them, or a later reader mistakes them for live work.
#
# Historical resource-allocation detail omitted.
#   sbatch scripts/data/submit_worldengine_v25_lam_redist.sh
#
# Monitor:
#   scripts/data/lam_redist_progress.py
#
# Worker k keeps writing to redist_<k>_parts/ across rounds, so a re-split at a
# smaller width never orphans data -- but only if the merge is told about the
# Historical resource-allocation detail omitted.
# hold 6,979 episodes that no current worker will ever touch again. They are
# reachable only when --total_workers covers the highest k ever used.
#
# So: --total_workers here tracks the CURRENT width, while --total_workers at
# merge time must be the MAXIMUM width across all rounds. Passing the current
# 128 to the merge silently drops those 6,979 episodes -- silently, because
# every other check still passes.
#
# When all workers finish, the latents live in two places (finished shards never
# merged, because no shard ever completed under the 160 split), so Step 4 must
# NOT point at lam_shards/ directly -- see Step 3.4. Merge first:
#   python scripts/data/merge_lam_final.py \
#     --shard_dir      data/worldengine_v25/manifests/lam_shards \
#     --output_parquet data/worldengine_v25/manifests/dreamdojo_latent_actions.parquet \
#     --num_shards 160 --total_workers 136   # 136 = max width, NOT the current 128
#
#SBATCH --job-name=we25_redist
#SBATCH --partition=gpu
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#SBATCH --gres=gpu:8
#SBATCH --exclusive
# Historical resource-allocation detail omitted.
#SBATCH --time=96:00:00
#SBATCH --output=/mnt/cachefs/boqianli/slurm_logs/we25_redist-%A_%a.log

# No -e: one failing GPU worker must not kill the other seven on this node.
set -uo pipefail

# ---- CONFIG (override by exporting these before sbatch) -------------------
PROJECT=${PROJECT:-/mnt/cachefs/boqianli/projects/psi-brain/code/DreamZero-private}
PYTHON=${PYTHON:-/mnt/cachefs/boqianli/miniforge3/envs/dreamzero/bin/python}
INDEX_JSONL=${INDEX_JSONL:-data/worldengine_v25/index/mp4_index.jsonl}
SHARD_DIR=${SHARD_DIR:-data/worldengine_v25/manifests/lam_shards}
LAM_ROOT=${LAM_ROOT:-./external/lam_project}
LAM_CKPT=${LAM_CKPT:-/mnt/cachefs/boqianli/checkpoints/LAM_400k.ckpt}
BATCH_SIZE=${BATCH_SIZE:-256}
# STRIDE and MIN_FRAMES must match the original run, or the latents this pass
# produces are not comparable to the 55,522 episodes already on disk.
STRIDE=${STRIDE:-1}
MIN_FRAMES=${MIN_FRAMES:-50}
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
# ---------------------------------------------------------------------------

# decord's default EOF retry budget is below our episode lengths and runs out
# under load on perfectly good files. See PSI_BRAIN_SCALE_UP_NEW_NEW.md Step 0.0.
export DECORD_EOF_RETRY_MAX=${DECORD_EOF_RETRY_MAX:-40960}

TOTAL_WORKERS=$((NUM_NODES * GPUS_PER_NODE))
NODE_ID=${SLURM_ARRAY_TASK_ID:-0}
BASE=$((NODE_ID * GPUS_PER_NODE))

cd "$PROJECT" || { echo "ERROR: cannot cd to PROJECT=$PROJECT"; exit 1; }
umask 000

LIST_DIR="${SHARD_DIR}/redist_lists"
OUT_DIR="${SHARD_DIR}/redist_shards"
mkdir -p "$OUT_DIR"

if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: PYTHON not executable: $PYTHON"
    exit 1
fi
if [[ ! -f "$LAM_CKPT" ]]; then
    echo "ERROR: LAM checkpoint not found: $LAM_CKPT"
    exit 1
fi
if [[ ! -f "$INDEX_JSONL" ]]; then
    echo "ERROR: index not found: $INDEX_JSONL"
    exit 1
fi

# A stale array length would leave part of the backlog with no worker assigned,
# and the run would look successful while silently dropping those episodes.
# Re-running only the nodes that died is the one legitimate exception: NUM_NODES
# still describes the full run (it sets TOTAL_WORKERS, hence which list files
# exist), while the array covers a subset. That has to be stated explicitly,
# because it is indistinguishable from the mistake above.
if [[ -n "${SLURM_ARRAY_TASK_COUNT:-}" && "${SLURM_ARRAY_TASK_COUNT}" != "${NUM_NODES}" ]]; then
    if [[ "${ALLOW_PARTIAL_ARRAY:-0}" != "1" ]]; then
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
        echo "To resume specific nodes after a crash, keep NUM_NODES=${NUM_NODES} and"
# Historical resource-allocation detail omitted.
        exit 1
    fi
    echo "[node ${NODE_ID}] partial re-run: array covers ${SLURM_ARRAY_TASK_COUNT}" \
         "task(s) of the ${NUM_NODES}-node run; --resume skips finished episodes"
fi

# The lists were generated for an exact worker count. Using a different one here
# means some list_<k>.txt is never read -- again a silent partial run.
N_LISTS=$(find "$LIST_DIR" -maxdepth 1 -name 'list_*.txt' 2>/dev/null | wc -l)
if [[ "$N_LISTS" -ne "$TOTAL_WORKERS" ]]; then
    echo "ERROR: found ${N_LISTS} list files in ${LIST_DIR}, expected ${TOTAL_WORKERS}."
    echo "Re-run redistribute_lam_remaining.py with --total_workers ${TOTAL_WORKERS}."
    exit 1
fi

# Historical resource-allocation detail omitted.

PIDS=()
# Historical resource-allocation detail omitted.
    WID=$((BASE + g))
    LIST_FILE="${LIST_DIR}/list_${WID}.txt"
    if [[ ! -s "$LIST_FILE" ]]; then
        echo "  worker ${WID} -> SKIP (missing/empty ${LIST_FILE})"
        continue
    fi
    CUDA_VISIBLE_DEVICES=$g PYTHONUNBUFFERED=1 \
    "$PYTHON" scripts/data/extract_dreamdojo_latent_actions.py \
        --index_jsonl "${INDEX_JSONL}" \
        --frame_source mp4 \
        --stride "${STRIDE}" \
        --min_frames "${MIN_FRAMES}" \
        --lam_root "${LAM_ROOT}" \
        --lam_ckpt "${LAM_CKPT}" \
        --device cuda:0 \
        --batch_size "${BATCH_SIZE}" \
        --episode_list "${LIST_FILE}" \
        --resume --drop_corrupt_parts \
        --output_parquet "${OUT_DIR}/redist_${WID}.parquet" \
        > "${OUT_DIR}/redist_${WID}.log" 2>&1 &
    PIDS+=($!)
    echo "  worker ${WID} -> cuda:${g} (pid $!)  $(wc -l < "$LIST_FILE") episodes"
done

FAIL=0
for pid in "${PIDS[@]}"; do
    wait "$pid" || FAIL=$((FAIL + 1))
done
echo "[node ${NODE_ID}] DONE end=$(date -u) failed_workers=${FAIL}"
exit "$FAIL"
