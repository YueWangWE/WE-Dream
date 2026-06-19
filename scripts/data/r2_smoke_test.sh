#!/usr/bin/env bash
# Small end-to-end smoke test for the WorldEngine R2 pipeline.
#
# Runs the EXACT same chain as a production CPU+GPU worker, but on a handful of
# real mcap objects from R2, into an ISOLATED root, and times every stage. It
# never touches the production $ROOT state/outputs, so it is safe to run while
# the big job (e.g. 547) is going.
#
# Usage (inside the container, on a node with a GPU):
#   source scripts/data/r2_env.sh   # not required; the script sources it itself
#   SMOKE_N=6 bash scripts/data/r2_smoke_test.sh
#
# Historical resource-allocation detail omitted.
#   srun --jobid=<JID> --overlap -N1 -n1 --gres=gpu:1 \
#     --container-image=/mnt/beegfs/containers/nvidia-pytorch-25.06-py3-cuda12.9.sqsh \
#     --container-mounts=/mnt/beegfs:/mnt/beegfs \
#     --container-workdir=/mnt/beegfs/datasets/gt_wam_data/code/DreamZero-private \
#     bash -lc 'source /mnt/beegfs/scratch/boqianli/container_env.sh && \
#               conda activate /mnt/beegfs/scratch/boqianli/envs/dreamzero && \
#               bash scripts/data/r2_smoke_test.sh'

set -uo pipefail

# ----- config --------------------------------------------------------------
SMOKE_N="${SMOKE_N:-6}"                       # number of mcap objects to test
MAIN_ROOT="${MAIN_ROOT:-/mnt/beegfs/datasets/gt_wam_data/worldengine_r2}"
SRC_LST="${SRC_LST:-${MAIN_ROOT}/shards/shard_0000.lst}"  # where to take keys from
KEEP="${KEEP:-1}"                            # 1 = keep outputs for inspection

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Isolated root so we never collide with the production pipeline state/outputs.
export ROOT="${SMOKE_ROOT:-/mnt/beegfs/datasets/gt_wam_data/worldengine_r2_smoke}"
# Small so it finishes fast and uses ~all cores for the export step.
export CPU_LOOPS=1
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/r2_env.sh"
r2_mkdirs
r2_sanity || exit 1
cd "${PROJECT_DIR}"

SUM="${ROOT}/SUMMARY.txt"
: > "${SUM}"
say() { echo "$*" | tee -a "${SUM}"; }

say "================ R2 PIPELINE SMOKE TEST ================"
say "host          : $(hostname)"
say "smoke root    : ${ROOT}"
say "samples (N)   : ${SMOKE_N}"
say "src key list  : ${SRC_LST}"
say "rclone        : transfers=${RCLONE_TRANSFERS} checkers=${RCLONE_CHECKERS}"
say "export        : ${SCALE_WIDTH}w preset=${PRESET} crf=${CRF} workers=${EXPORT_WORKERS} threads=${FFMPEG_THREADS}"
say "hand          : min_conf=${MIN_CONFIDENCE}"
say "latent        : ckpt=$(basename "${LAM_CKPT}") batch=${LAM_BATCH_SIZE} stride=${LAM_STRIDE}"
say "======================================================="

[ -f "${SRC_LST}" ] || { say "ERROR: key list not found: ${SRC_LST} (run r2_make_shards.py first)"; exit 1; }

# ----- pick N keys ---------------------------------------------------------
KEYS="${ROOT}/smoke_keys.lst"
grep '\.mcap$' "${SRC_LST}" | head -n "${SMOKE_N}" > "${KEYS}"
NKEYS=$(wc -l < "${KEYS}")
[ "${NKEYS}" -gt 0 ] || { say "ERROR: no mcap keys selected"; exit 1; }
say "selected ${NKEYS} keys:"; sed 's/^/   /' "${KEYS}" | tee -a "${SUM}"

stage="${ROOT}/stage/smoke"
native="${ROOT}/index/native/smoke.jsonl"
mp4idx="${ROOT}/index/mp4/smoke.jsonl"
hand_out="${ROOT}/hand/smoke"
latent_out="${ROOT}/latent/smoke.parquet"
plog="${ROOT}/logs/smoke.log"
mkdir -p "${stage}" "${hand_out}"
: > "${plog}"

# timing helper: run_stage <label> <metric-cmd-or-empty> -- <command...>
declare -A TSEC
run_stage() {
    local label="$1"; shift
    say ""; say ">>> [${label}] starting ..."
    local t0 t1
    t0=$(date +%s)
    "$@" >>"${plog}" 2>&1
    local rc=$?
    t1=$(date +%s)
    TSEC["${label}"]=$(( t1 - t0 ))
    if [ "${rc}" -ne 0 ]; then
        say ">>> [${label}] FAILED rc=${rc} after ${TSEC[$label]}s  (see ${plog})"
        say "----- last 25 lines of log -----"; tail -25 "${plog}" | tee -a "${SUM}"
        exit "${rc}"
    fi
    say ">>> [${label}] OK in ${TSEC[$label]}s"
}

# ----- 1. download ---------------------------------------------------------
run_stage download \
    "${RCLONE}" copy --files-from "${KEYS}" "${R2_REMOTE}" "${stage}" \
        --transfers "${RCLONE_TRANSFERS}" --checkers "${RCLONE_CHECKERS}" \
        --multi-thread-streams 4 --retries 5 --low-level-retries 10
DL_BYTES=$(du -sb "${stage}" 2>/dev/null | cut -f1)
NDL=$(find "${stage}" -name '*.mcap' | wc -l)

# ----- 2. index ------------------------------------------------------------
run_stage index \
    python scripts/data/index_worldengine_mcap.py \
        --mcap_root "${stage}" \
        --output_jsonl "${native}.tmp" --output_json "${native}.json.tmp" \
        --mp4_root "${VIDEO_DIR}" --num_workers "${INDEX_WORKERS}"
mv -f "${native}.tmp" "${native}"; rm -f "${native}.json.tmp"
NEP=$(wc -l < "${native}" 2>/dev/null || echo 0)

# ----- 3. export mp4 -------------------------------------------------------
run_stage export_mp4 \
    python scripts/data/export_worldengine_videos.py \
        --index_jsonl "${native}" --output_dir "${VIDEO_DIR}" \
        --output_index_jsonl "${mp4idx}" \
        --scale_width "${SCALE_WIDTH}" --preset "${PRESET}" --crf "${CRF}" \
        --fps "${FPS}" --threads "${FFMPEG_THREADS}" --num_workers "${EXPORT_WORKERS}" \
        --min_frames "${MIN_FRAMES}" --resume
NMP4=$(find "${VIDEO_DIR}" -name '*.mp4' | wc -l)
MP4_BYTES=$(find "${VIDEO_DIR}" -name '*.mp4' -printf '%s\n' 2>/dev/null | awk '{s+=$1} END{print s+0}')

# ----- 4. hand extract -----------------------------------------------------
run_stage hand_extract \
    python scripts/data/extract_worldengine_hand_actions.py \
        --index_jsonl "${native}" --output_dir "${hand_out}" \
        --shard_idx 0 --num_shards 1 --min_confidence "${MIN_CONFIDENCE}" --resume

# ----- 5. latent (GPU) -----------------------------------------------------
HAVE_GPU=$(python -c 'import torch;print(1 if torch.cuda.is_available() else 0)' 2>/dev/null || echo 0)
if [ "${HAVE_GPU}" = "1" ]; then
    run_stage latent_gpu \
        python scripts/data/extract_dreamdojo_latent_actions.py \
            --index_jsonl "${mp4idx}" --frame_source mp4 \
            --lam_root "${LAM_ROOT}" --lam_ckpt "${LAM_CKPT}" \
            --device cuda:0 --batch_size "${LAM_BATCH_SIZE}" \
            --shard_idx 0 --num_shards 1 --stride "${LAM_STRIDE}" --resume \
            --output_parquet "${latent_out}"
else
    say ""; say ">>> [latent_gpu] SKIPPED (no GPU visible on $(hostname))"
fi

# ----- summary -------------------------------------------------------------
mb() { awk -v b="${1:-0}" 'BEGIN{printf "%.1f", b/1048576}'; }
rate() { awk -v b="${1:-0}" -v s="${2:-1}" 'BEGIN{if(s<1)s=1; printf "%.1f", b/1048576/s}'; }

say ""
say "==================== SMOKE TEST RESULT ===================="
say "downloaded   : ${NDL}/${NKEYS} mcap, $(mb "${DL_BYTES}") MB"
say "episodes     : ${NEP} indexed"
say "mp4 exported : ${NMP4} files, $(mb "${MP4_BYTES}") MB total (480p)"
say "latent       : $( [ -f "${latent_out}" ] && echo "$(mb "$(stat -c%s "${latent_out}" 2>/dev/null||echo 0)") MB parquet" || echo "n/a" )"
say "----------------------------------------------------------"
printf "%-14s %8s %14s\n" "stage" "wall(s)" "throughput" | tee -a "${SUM}"
[ -n "${TSEC[download]:-}" ]     && printf "%-14s %8s %14s\n" "download"    "${TSEC[download]}"    "$(rate "${DL_BYTES}" "${TSEC[download]}") MB/s" | tee -a "${SUM}"
[ -n "${TSEC[index]:-}" ]        && printf "%-14s %8s %14s\n" "index"       "${TSEC[index]}"       "$(awk -v e="${NEP}" -v s="${TSEC[index]:-1}" 'BEGIN{if(s<1)s=1;printf "%.2f", e/s}') ep/s" | tee -a "${SUM}"
[ -n "${TSEC[export_mp4]:-}" ]   && printf "%-14s %8s %14s\n" "export_mp4"  "${TSEC[export_mp4]}"  "$(awk -v e="${NMP4}" -v s="${TSEC[export_mp4]:-1}" 'BEGIN{if(s<1)s=1;printf "%.2f", e/s}') ep/s" | tee -a "${SUM}"
[ -n "${TSEC[hand_extract]:-}" ] && printf "%-14s %8s %14s\n" "hand_extract" "${TSEC[hand_extract]}" "$(awk -v e="${NEP}" -v s="${TSEC[hand_extract]:-1}" 'BEGIN{if(s<1)s=1;printf "%.2f", e/s}') ep/s" | tee -a "${SUM}"
[ -n "${TSEC[latent_gpu]:-}" ]   && printf "%-14s %8s %14s\n" "latent_gpu"  "${TSEC[latent_gpu]}"  "$(awk -v e="${NEP}" -v s="${TSEC[latent_gpu]:-1}" 'BEGIN{if(s<1)s=1;printf "%.2f", e/s}') ep/s" | tee -a "${SUM}"
say "=========================================================="

# extrapolate full-run CPU compute time per shard (~650 ep/shard assumed from 40GB)
if [ "${NEP}" -gt 0 ]; then
    EPSHARD="${EPSHARD:-650}"
    say ""
    say "extrapolation (per ~40GB shard, ~${EPSHARD} ep, compute only, ignoring net):"
    for k in index export_mp4 hand_extract latent_gpu; do
        [ -n "${TSEC[$k]:-}" ] || continue
        say "   ${k}: $(awk -v t="${TSEC[$k]}" -v e="${NEP}" -v E="${EPSHARD}" 'BEGIN{printf "%.1f", t/e*E/60}') min/shard"
    done
fi

if [ "${KEEP}" != "1" ]; then
    rm -rf "${ROOT}"
    echo "cleaned ${ROOT}"
else
    say ""
    say "outputs kept under ${ROOT} (set KEEP=0 to auto-clean). full log: ${plog}"
fi
