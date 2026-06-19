#!/usr/bin/env bash
# Shared config for the WorldEngine R2 streaming pipeline (pull -> process -> delete).
#
# Source this at the top of every R2 pipeline script:
#   source scripts/data/r2_env.sh
#
# Every value below can be overridden by exporting it BEFORE sourcing, e.g.:
#   ROOT=/some/other/path TARGET_SHARD_GB=60 source scripts/data/r2_env.sh
#
# Layout under $ROOT (all on BeeGFS so it is shared across nodes and survives
# requeue / node loss):
#   $ROOT/shards/shard_XXXX.lst    one object key per line (relative to R2 prefix)
#   $ROOT/shards/manifest.json     totals + per-shard sizes (made once)
#   $ROOT/state/shard_XXXX.lock/   atomic claim dir (heartbeat file inside)
#   $ROOT/state/shard_XXXX.cpu.done    CPU stage finished (mp4 + hand + native idx ready, mcap deleted)
#   $ROOT/state/shard_XXXX.gpu.done    GPU stage finished (latent parquet ready)
#   $ROOT/stage/shard_XXXX/        transient raw mcap (deleted right after CPU stage)
#   $ROOT/videos/<uid>.mp4         PERMANENT 480p video store (~1.8 TB) -- LeRobot symlinks here
#   $ROOT/index/native/shard_XXXX.jsonl   native index (mcap_path) used by hand-extract
#   $ROOT/index/mp4/shard_XXXX.jsonl      mp4 index used by latent + convert
#   $ROOT/hand/shard_XXXX/shard_0000.parquet   per-shard hand 48-D
#   $ROOT/latent/shard_XXXX.parquet            per-shard LAM latent
#   $ROOT/lerobot_hand/  $ROOT/lerobot_latent/  final datasets (stage B)
#   $ROOT/logs/                    worker logs

# ----- Project / env -------------------------------------------------------
PROJECT_DIR="${PROJECT_DIR:-/mnt/beegfs/datasets/gt_wam_data/code/DreamZero-private}"
CONTAINER_ENV="${CONTAINER_ENV:-/mnt/beegfs/scratch/boqianli/container_env.sh}"
CONDA_ENV="${CONDA_ENV:-/mnt/beegfs/scratch/boqianli/envs/dreamzero}"
IMAGE="${IMAGE:-/mnt/beegfs/containers/nvidia-pytorch-25.06-py3-cuda12.9.sqsh}"

# ----- Output / staging root (everything on BeeGFS) ------------------------
ROOT="${ROOT:-/mnt/beegfs/datasets/gt_wam_data/worldengine_r2}"

# ----- R2 source -----------------------------------------------------------
R2_BUCKET="${R2_BUCKET:-YOUR_DATA_BUCKET}"
R2_PREFIX="${R2_PREFIX:-batch_0605}"
R2_CRED_FILE="${R2_CRED_FILE:-${PROJECT_DIR}/docs/r2.txt}"
RCLONE="${RCLONE:-/mnt/beegfs/scratch/boqianli/bin/rclone}"

# Parse access_key_id / secret_access_key / endpoint_url out of docs/r2.txt
# (lines look like:  "access_key_id": "....",). Keeps creds out of this script.
if [ -f "${R2_CRED_FILE}" ]; then
    _r2_get() { grep -oP "\"$1\"\s*:\s*\"\K[^\"]+" "${R2_CRED_FILE}" | head -n1; }
    export RCLONE_S3_ACCESS_KEY_ID="${RCLONE_S3_ACCESS_KEY_ID:-$(_r2_get access_key_id)}"
    export RCLONE_S3_SECRET_ACCESS_KEY="${RCLONE_S3_SECRET_ACCESS_KEY:-$(_r2_get secret_access_key)}"
    export RCLONE_S3_ENDPOINT="${RCLONE_S3_ENDPOINT:-$(_r2_get endpoint_url)}"
fi
export RCLONE_S3_PROVIDER="${RCLONE_S3_PROVIDER:-Cloudflare}"
# Connection-string remote: no rclone.conf needed; backend reads RCLONE_S3_* env.
R2_REMOTE=":s3:${R2_BUCKET}/${R2_PREFIX}"

# ----- rclone transfer tuning ---------------------------------------------
RCLONE_TRANSFERS="${RCLONE_TRANSFERS:-16}"
RCLONE_CHECKERS="${RCLONE_CHECKERS:-16}"

# ----- Sharding ------------------------------------------------------------
# Each shard is a pull/process/delete unit. ~40 GB keeps concurrent staging
# small (K loops x N nodes x ~40GB) and makes resume granular.
TARGET_SHARD_GB="${TARGET_SHARD_GB:-40}"

# ----- Video export (480p to fit BeeGFS; matches EgoVerse_*_480) -----------
SCALE_WIDTH="${SCALE_WIDTH:-854}"   # 854x480 (16:9). 0 = keep native 1280x720.
PRESET="${PRESET:-veryfast}"
CRF="${CRF:-23}"
FPS="${FPS:-30}"
FFMPEG_THREADS="${FFMPEG_THREADS:-1}"      # per-process; parallelism is across episodes
# 0 = auto = nproc / CPU_LOOPS (so the concurrent CPU loops together use ~all
# cores instead of each grabbing every core and oversubscribing). See derived.
EXPORT_WORKERS="${EXPORT_WORKERS:-0}"
MIN_FRAMES="${MIN_FRAMES:-50}"

# ----- Hand-action extraction ---------------------------------------------
MIN_CONFIDENCE="${MIN_CONFIDENCE:-0.3}"

# ----- LAM latent extraction ----------------------------------------------
LAM_ROOT="${LAM_ROOT:-./external/lam_project}"
LAM_CKPT="${LAM_CKPT:-/mnt/beegfs/scratch/boqianli/DreamDojo/checkpoints/LAM_400k.ckpt}"
LAM_BATCH_SIZE="${LAM_BATCH_SIZE:-256}"
LAM_STRIDE="${LAM_STRIDE:-1}"

# ----- Worker / locking ----------------------------------------------------
CPU_LOOPS="${CPU_LOOPS:-4}"          # CPU worker loops per node (overlap net + encode)
GPU_LOOPS="${GPU_LOOPS:-8}"          # GPU worker loops per node (1 per GPU)
STALE_SEC="${STALE_SEC:-3600}"       # steal a lock whose heartbeat is older than this
                                     # (>> 60s heartbeat interval; large enough that a
                                     #  brief heartbeat gap under heavy IO never causes
                                     #  a false steal of a live, slow-downloading shard)
INDEX_WORKERS="${INDEX_WORKERS:-16}" # cores for the lightweight per-shard indexer

# ----- Derived paths -------------------------------------------------------
SHARD_DIR="${ROOT}/shards"
STATE_DIR="${ROOT}/state"
STAGE_DIR="${ROOT}/stage"
VIDEO_DIR="${ROOT}/videos"
NATIVE_IDX_DIR="${ROOT}/index/native"
MP4_IDX_DIR="${ROOT}/index/mp4"
HAND_DIR="${ROOT}/hand"
LATENT_DIR="${ROOT}/latent"
LOG_DIR="${ROOT}/logs"
LEROBOT_HAND="${ROOT}/lerobot_hand"
LEROBOT_LATENT="${ROOT}/lerobot_latent"

# Auto-share cores across the concurrent CPU loops for video export.
if [ "${EXPORT_WORKERS}" = "0" ]; then
    _nc="$(nproc 2>/dev/null || echo 8)"
    _cl="${CPU_LOOPS:-1}"; case "${_cl}" in ''|*[!0-9]*) _cl=1 ;; esac
    [ "${_cl}" -lt 1 ] && _cl=1
    EXPORT_WORKERS=$(( _nc / _cl ))
    [ "${EXPORT_WORKERS}" -lt 1 ] && EXPORT_WORKERS=1
fi

# Export the values the Python helpers (r2_make_shards.py) read from the env, so
# they survive into child processes even when only a subset of vars was exported.
export ROOT RCLONE R2_REMOTE TARGET_SHARD_GB
export RCLONE_S3_ACCESS_KEY_ID RCLONE_S3_SECRET_ACCESS_KEY RCLONE_S3_ENDPOINT RCLONE_S3_PROVIDER

r2_mkdirs() {
    mkdir -p "${SHARD_DIR}" "${STATE_DIR}" "${STAGE_DIR}" "${VIDEO_DIR}" \
             "${NATIVE_IDX_DIR}" "${MP4_IDX_DIR}" "${HAND_DIR}" "${LATENT_DIR}" \
             "${LOG_DIR}"
}

r2_sanity() {
    [ -x "${RCLONE}" ] || { echo "ERROR: rclone not found/executable at ${RCLONE}"; return 1; }
    [ -n "${RCLONE_S3_ACCESS_KEY_ID:-}" ] || { echo "ERROR: missing R2 access key (check ${R2_CRED_FILE})"; return 1; }
    [ -n "${RCLONE_S3_ENDPOINT:-}" ] || { echo "ERROR: missing R2 endpoint (check ${R2_CRED_FILE})"; return 1; }
    return 0
}
