#!/usr/bin/env bash
# One R2 pipeline worker loop. Claims shards, processes them, repeats.
#
#   --role cpu : download -> index -> export mp4 (480p) -> hand-extract -> delete mcap
#   --role gpu : LAM latent extraction from the exported mp4 (needs cpu stage done)
#
# Many of these run concurrently (across nodes and within a node). Coordination
# is via atomic lock dirs + heartbeat + done markers under $STATE_DIR, all on the
# shared BeeGFS FS, so it is safe under requeue, mid-run kills and node loss:
#   * every step is idempotent (rclone skips existing, --resume, .tmp->rename),
#   * raw mcaps are deleted and the shard marked done only after ALL outputs are
#     written, so a kill never leaves a "done" shard with missing outputs,
#   * a crashed worker's lock goes stale (heartbeat) and is stolen + retried.
#
# Usage (env must already be active; see submit_r2_pipeline.sh):
#   source scripts/data/r2_env.sh
#   bash scripts/data/r2_worker.sh --role cpu --rank 0
#   CUDA_VISIBLE_DEVICES=3 bash scripts/data/r2_worker.sh --role gpu --rank 3

set -uo pipefail

ROLE=""
RANK="0"
MAX_FAILS="${MAX_FAILS:-3}"
IDLE_RETRY_SEC="${IDLE_RETRY_SEC:-30}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --role) ROLE="$2"; shift 2 ;;
        --rank) RANK="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done
[[ "$ROLE" == "cpu" || "$ROLE" == "gpu" ]] || { echo "ERROR: --role must be cpu|gpu"; exit 1; }

# Always source the config: this runs as a child process of the submit script,
# which only exports ROOT (not the derived SHARD_DIR/RCLONE/EXPORT_WORKERS/...),
# so we must (re)compute them here. Sourcing respects any env overrides via the
# ${VAR:-default} pattern inside r2_env.sh.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/r2_env.sh"
r2_mkdirs
r2_sanity || exit 1
cd "${PROJECT_DIR}"

WHO="$(hostname)/${ROLE}${RANK}/$$"
STOP=0
on_stop() { echo "[$(date +%T)] ${WHO} caught signal -> finishing current shard then exiting" >&2; STOP=1; }
trap on_stop TERM USR1 INT

# IMPORTANT: log to stderr, never stdout. acquire()'s shard id is captured via
# sid="$(acquire)", and try_lock() calls log() on the steal path; if log went to
# stdout it would be captured into $sid and corrupt it (garbage shard ids ->
# garbage stage dirs, failed fail-writes, cascading stale-lock steals).
log() { echo "[$(date +%T)] ${WHO} $*" >&2; }

now() { date +%s; }
mtime() { stat -c %Y "$1" 2>/dev/null || echo 0; }

shard_ids() {
    # Print every shard id (zero-padded 4-digit) that has a .lst file.
    for f in "${SHARD_DIR}"/shard_*.lst; do
        [ -e "$f" ] || continue
        b="$(basename "$f")"; b="${b#shard_}"; echo "${b%.lst}"
    done
}

eligible() {
    # eligible <sid> : 0 if this role still has work to do on the shard.
    local sid="$1"
    local fail="${STATE_DIR}/shard_${sid}.${ROLE}.fail"
    if [ -f "$fail" ] && [ "$(cat "$fail" 2>/dev/null || echo 0)" -ge "${MAX_FAILS}" ]; then
        return 1
    fi
    if [ "$ROLE" = "cpu" ]; then
        [ -f "${STATE_DIR}/shard_${sid}.cpu.done" ] && return 1
    else
        [ -f "${STATE_DIR}/shard_${sid}.cpu.done" ] || return 1   # needs mp4 first
        [ -f "${STATE_DIR}/shard_${sid}.gpu.done" ] && return 1
    fi
    return 0
}

try_lock() {
    # try_lock <sid> : echo sid + return 0 if we now hold the lock.
    local sid="$1"
    local lock="${STATE_DIR}/shard_${sid}.${ROLE}.lock"
    if mkdir "$lock" 2>/dev/null; then
        echo "${WHO} $(now)" > "$lock/owner"
        : > "$lock/heartbeat"
        return 0
    fi
    # Lock exists: steal only if heartbeat is stale (worker likely died).
    local hb="$lock/heartbeat"
    [ -f "$hb" ] || return 1
    local age=$(( $(now) - $(mtime "$hb") ))
    if [ "$age" -gt "${STALE_SEC}" ]; then
        log "stealing stale lock shard_${sid} (age=${age}s)"
        rm -rf "$lock"
        if mkdir "$lock" 2>/dev/null; then
            echo "${WHO} $(now)" > "$lock/owner"
            : > "$lock/heartbeat"
            return 0
        fi
    fi
    return 1
}

acquire() {
    # Print a claimed shard id, or nothing. Randomized order to cut contention.
    local ids
    ids=$(shard_ids | shuf --random-source=<(yes "${WHO}${RANK}"))
    local sid
    for sid in $ids; do
        eligible "$sid" || continue
        if try_lock "$sid"; then echo "$sid"; return 0; fi
    done
    return 1
}

all_role_done() {
    local sid
    for sid in $(shard_ids); do
        [ -f "${STATE_DIR}/shard_${sid}.${ROLE}.done" ] && continue
        # treat permanently-failed shards as "done" so we don't spin forever
        local fail="${STATE_DIR}/shard_${sid}.${ROLE}.fail"
        if [ -f "$fail" ] && [ "$(cat "$fail" 2>/dev/null || echo 0)" -ge "${MAX_FAILS}" ]; then continue; fi
        return 1
    done
    return 0
}

bump_fail() {
    local sid="$1" fail="${STATE_DIR}/shard_${1}.${ROLE}.fail"
    local n=0; [ -f "$fail" ] && n="$(cat "$fail" 2>/dev/null || echo 0)"
    echo $(( n + 1 )) > "$fail"
}

start_heartbeat() {
    local lock="$1"
    # Refresh the lock's heartbeat every 60s while we hold it. IMPORTANT: never
    # exit on a single failed write -- a transient BeeGFS hiccup (e.g. under heavy
    # rclone IO at startup) must NOT permanently kill the heartbeat, otherwise a
    # still-alive worker's lock goes stale and gets stolen mid-download. Use touch
    # (mtime bump) and just keep looping; the loop ends naturally when the lock
    # dir is removed by the owner.
    ( while [ -d "$lock" ]; do touch "$lock/heartbeat" 2>/dev/null; sleep 60; done ) &
    HB_PID=$!
}
stop_heartbeat() { [ -n "${HB_PID:-}" ] && kill "${HB_PID}" 2>/dev/null; HB_PID=""; }

# ----------------------------------------------------------------------------
process_cpu() {
    local sid="$1"
    local keys="${SHARD_DIR}/shard_${sid}.lst"
    local stage="${STAGE_DIR}/shard_${sid}"
    local native="${NATIVE_IDX_DIR}/shard_${sid}.jsonl"
    local mp4idx="${MP4_IDX_DIR}/shard_${sid}.jsonl"
    local hand_out="${HAND_DIR}/shard_${sid}"
    local plog="${LOG_DIR}/cpu_shard_${sid}.log"
    mkdir -p "$stage" "$hand_out"

    log "CPU shard_${sid}: rclone copy ($(wc -l < "$keys") objects)"
    "${RCLONE}" copy --files-from "$keys" "${R2_REMOTE}" "$stage" \
        --transfers "${RCLONE_TRANSFERS}" --checkers "${RCLONE_CHECKERS}" \
        --multi-thread-streams 4 --retries 5 --low-level-retries 10 \
        >>"$plog" 2>&1 || { log "rclone failed shard_${sid}"; return 1; }

    local ndl nexp
    ndl=$(find "$stage" -name '*.mcap' | wc -l)
    nexp=$(grep -c '\.mcap$' "$keys")
    if [ "$ndl" -lt "$nexp" ]; then
        log "incomplete download shard_${sid} ($ndl/$nexp)"; return 1
    fi

    log "CPU shard_${sid}: index"
    python scripts/data/index_worldengine_mcap.py \
        --mcap_root "$stage" \
        --output_jsonl "${native}.tmp" --output_json "${native}.json.tmp" \
        --mp4_root "${VIDEO_DIR}" --num_workers "${INDEX_WORKERS}" \
        >>"$plog" 2>&1 || { log "index failed shard_${sid}"; return 1; }
    mv -f "${native}.tmp" "${native}"
    rm -f "${native}.json.tmp"

    # Recompute export parallelism from the CURRENT core count every shard. The value
    # in r2_env.sh is frozen at worker startup; if this worker launched during a requeue
    # before Slurm finished binding the full cpuset, nproc read low (~28) and froze
    # EXPORT_WORKERS at ~14 for its whole life -> 4x-slow export. Re-reading nproc here
    # self-heals once the cpuset is fully bound. Take the max so we never go below the
    # frozen value, and never exceed nproc/CPU_LOOPS (so concurrent CPU loops don't
    # oversubscribe cores).
    _ew_now=$(( $(nproc 2>/dev/null || echo 8) / ${CPU_LOOPS:-1} ))
    [ "${_ew_now}" -lt 1 ] && _ew_now=1
    _ew=$(( _ew_now > EXPORT_WORKERS ? _ew_now : EXPORT_WORKERS ))
    log "CPU shard_${sid}: export mp4 (${SCALE_WIDTH}w ${PRESET}, workers=${_ew})"
    python scripts/data/export_worldengine_videos.py \
        --index_jsonl "${native}" --output_dir "${VIDEO_DIR}" \
        --output_index_jsonl "${mp4idx}" \
        --scale_width "${SCALE_WIDTH}" --preset "${PRESET}" --crf "${CRF}" \
        --fps "${FPS}" --threads "${FFMPEG_THREADS}" --num_workers "${_ew}" \
        --min_frames "${MIN_FRAMES}" --resume \
        >>"$plog" 2>&1 || { log "export failed shard_${sid}"; return 1; }

    log "CPU shard_${sid}: hand-extract (conf<${MIN_CONFIDENCE})"
    python scripts/data/extract_worldengine_hand_actions.py \
        --index_jsonl "${native}" --output_dir "${hand_out}" \
        --shard_idx 0 --num_shards 1 --min_confidence "${MIN_CONFIDENCE}" --resume \
        >>"$plog" 2>&1 || { log "hand-extract failed shard_${sid}"; return 1; }

    # All outputs persisted -> safe to drop raw mcap and mark done.
    rm -rf "$stage"
    : > "${STATE_DIR}/shard_${sid}.cpu.done"
    # Clear any stale fail marker from earlier interrupted attempts (e.g. a requeue
    # killed this shard mid-process). Otherwise requeue-induced fails accumulate and
    # could eventually (wrongly) hit MAX_FAILS on a shard that actually completes.
    rm -f "${STATE_DIR}/shard_${sid}.cpu.fail"
    log "CPU shard_${sid}: DONE"
    return 0
}

process_gpu() {
    local sid="$1"
    local mp4idx="${MP4_IDX_DIR}/shard_${sid}.jsonl"
    local out="${LATENT_DIR}/shard_${sid}.parquet"
    local plog="${LOG_DIR}/gpu_shard_${sid}.log"
    [ -f "$mp4idx" ] || { log "GPU shard_${sid}: missing mp4 index"; return 1; }

    log "GPU shard_${sid}: LAM latent (gpu rank ${RANK})"
    python scripts/data/extract_dreamdojo_latent_actions.py \
        --index_jsonl "${mp4idx}" --frame_source mp4 \
        --lam_root "${LAM_ROOT}" --lam_ckpt "${LAM_CKPT}" \
        --device cuda:0 --batch_size "${LAM_BATCH_SIZE}" \
        --shard_idx 0 --num_shards 1 --stride "${LAM_STRIDE}" --resume \
        --output_parquet "${out}" \
        >>"$plog" 2>&1 || { log "latent failed shard_${sid}"; return 1; }

    : > "${STATE_DIR}/shard_${sid}.gpu.done"
    rm -f "${STATE_DIR}/shard_${sid}.gpu.fail"   # clear stale fail from interrupted attempts
    log "GPU shard_${sid}: DONE"
    return 0
}

# ----------------------------------------------------------------------------
log "worker start (role=${ROLE} rank=${RANK} root=${ROOT})"
HB_PID=""
while [ "$STOP" -eq 0 ]; do
    sid="$(acquire || true)"
    if [ -z "$sid" ]; then
        if all_role_done; then log "no work left for role=${ROLE}; exiting"; break; fi
        # Either everything is locked/in-progress (cpu) or waiting on cpu (gpu).
        sleep "${IDLE_RETRY_SEC}"
        continue
    fi
    lock="${STATE_DIR}/shard_${sid}.${ROLE}.lock"
    start_heartbeat "$lock"
    if [ "$ROLE" = "cpu" ]; then process_cpu "$sid"; rc=$?; else process_gpu "$sid"; rc=$?; fi
    stop_heartbeat
    [ "$rc" -ne 0 ] && bump_fail "$sid"
    rm -rf "$lock"
done
log "worker exit"
