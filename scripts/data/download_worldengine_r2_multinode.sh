#!/usr/bin/env bash
# Multi-node parallel mirror of WorldEngine R2 -> shared DEST.
#
# Node 0 lists the remote once and splits keys into SLURM_NNODES shards.
# Every node then rclone-copies only its shard with --files-from --no-traverse
# into the same DEST (disjoint keys => no write conflicts).
#
# Submit (few nodes + low concurrency; shared internet egress is the bottleneck):
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#     --output=/mnt/cachefs/boqianli/slurm_logs/we_dl-%j.out \
#     --error=/mnt/cachefs/boqianli/slurm_logs/we_dl-%j.err \
#     --job-name=we-r2-dl \
#     --export=ALL,DEST=/mnt/cachefs/boqianli/projects/psi-brain/datasets/worldengine-v2,TRANSFERS=4,CHECKERS=8,MULTI_THREAD=4 \
#     scripts/data/download_worldengine_r2_multinode.sh
#
# Resume: re-sbatch the same command; rclone skips already-complete files.
set -uo pipefail

# ---- Slurm prologue (ignored when run under plain bash for debugging) -----
#SBATCH --job-name=we-r2-dl
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#SBATCH --cpus-per-task=16
#SBATCH --partition=gpu
# Historical resource-allocation detail omitted.
#SBATCH --time=0
#SBATCH --output=/mnt/cachefs/boqianli/slurm_logs/we_dl-%j.out
#SBATCH --error=/mnt/cachefs/boqianli/slurm_logs/we_dl-%j.err

# Historical resource-allocation detail omitted.
# per-node spool copy which other nodes cannot see. Re-exec from the stable
# cachefs path under srun so every allocated node gets SLURM_NODEID.
_SELF="/mnt/cachefs/boqianli/projects/psi-brain/code/DreamZero-private/scripts/data/download_worldengine_r2_multinode.sh"
if [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${SLURM_STEP_ID:-}" ]; then
    echo "[batch] launching ${SLURM_NNODES} tasks via srun from ${_SELF}..."
    exec srun --export=ALL --kill-on-bad-exit=0 bash "${_SELF}" "$@"
fi

DEST="${DEST:-/mnt/cachefs/boqianli/projects/psi-brain/datasets/worldengine-v2}"
R2_BUCKET="${R2_BUCKET:-YOUR_DATA_BUCKET}"
R2_PREFIX="${R2_PREFIX:-batch_0605}"
R2_REMOTE=":s3:${R2_BUCKET}/${R2_PREFIX}"

TRANSFERS="${TRANSFERS:-4}"
CHECKERS="${CHECKERS:-8}"
MULTI_THREAD="${MULTI_THREAD:-4}"
BUFFER_SIZE="${BUFFER_SIZE:-64M}"
# NOTE: do NOT --bind to a local IPv4 here. On this cluster it left rclone
# ESTAB-but-idle (0 B transferred). Happy-eyeballs already picks IPv4 in
# practice; broken IPv6 is a separate landmine, not fixed by --bind.

# /home is NOT mounted on compute nodes on this cluster -- keep rclone on cachefs.
RCLONE="${RCLONE:-/mnt/cachefs/boqianli/bin/rclone}"
[ ! -x "${RCLONE}" ] && RCLONE="$(command -v rclone 2>/dev/null || true)"
[ -z "${RCLONE}" ] && [ -x "$HOME/.local/bin/rclone" ] && RCLONE="$HOME/.local/bin/rclone"
if [ -z "${RCLONE}" ] || [ ! -x "${RCLONE}" ]; then
    echo "ERROR: rclone not found (expected /mnt/cachefs/boqianli/bin/rclone)" >&2
    exit 1
fi

# Credentials (same as download_worldengine_r2.sh)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R2_CRED_FILE="${R2_CRED_FILE:-${SCRIPT_DIR}/../../docs/r2.txt}"
if [ -f "${R2_CRED_FILE}" ]; then
    _r2_get() { grep -oP "\"$1\"\s*:\s*\"\K[^\"]+" "${R2_CRED_FILE}" | head -n1; }
    : "${RCLONE_S3_ACCESS_KEY_ID:=$(_r2_get access_key_id)}"
    : "${RCLONE_S3_SECRET_ACCESS_KEY:=$(_r2_get secret_access_key)}"
    : "${RCLONE_S3_ENDPOINT:=$(_r2_get endpoint_url)}"
fi
: "${RCLONE_S3_ACCESS_KEY_ID:=REDACTED}"
: "${RCLONE_S3_SECRET_ACCESS_KEY:=REDACTED}"
: "${RCLONE_S3_ENDPOINT:=https://YOUR_R2_ACCOUNT_ID.r2.cloudflarestorage.com}"
export RCLONE_S3_PROVIDER="${RCLONE_S3_PROVIDER:-Cloudflare}"
export RCLONE_S3_ACCESS_KEY_ID RCLONE_S3_SECRET_ACCESS_KEY RCLONE_S3_ENDPOINT

# Historical resource-allocation detail omitted.
NODEID="${SLURM_NODEID:-0}"
JOBID="${SLURM_JOB_ID:-local}"

SHARD_ROOT="${SHARD_ROOT:-${DEST}/.shards_${JOBID}}"
LISTING="${SHARD_ROOT}/listing.txt"
READY="${SHARD_ROOT}/ready"
DONE_FLAG="${SHARD_ROOT}/node_${NODEID}.done"

mkdir -p "${DEST}" "${SHARD_ROOT}" /mnt/cachefs/boqianli/slurm_logs

echo "[node ${NODEID}/${NNODES}] host=$(hostname) dest=${DEST} transfers=${TRANSFERS}"

# ---- node 0: list + split -------------------------------------------------
if [ "${NODEID}" = "0" ]; then
    echo "[node 0] listing ${R2_REMOTE} (one-time, a few minutes)..."
    "${RCLONE}" lsf -R --files-only "${R2_REMOTE}" > "${LISTING}.tmp"
    mv "${LISTING}.tmp" "${LISTING}"
    nfiles=$(wc -l < "${LISTING}")
    echo "[node 0] ${nfiles} keys; splitting into ${NNODES} shards..."
    # Round-robin split keeps sizes roughly balanced without needing sizes.
    awk -v n="${NNODES}" -v dir="${SHARD_ROOT}" '
        { print > sprintf("%s/shard_%04d.lst", dir, (NR-1) % n) }
    ' "${LISTING}"
# Historical resource-allocation detail omitted.
        f=$(printf "%s/shard_%04d.lst" "${SHARD_ROOT}" "${i}")
        [ -f "${f}" ] || : > "${f}"
        echo "[node 0]   shard_$(printf '%04d' "${i}"): $(wc -l < "${f}") keys"
    done
    sync
    touch "${READY}"
    echo "[node 0] shard plan ready."
else
    echo "[node ${NODEID}] waiting for shard plan..."
    for _ in $(seq 1 360); do
        [ -f "${READY}" ] && break
        sleep 5
    done
    [ -f "${READY}" ] || { echo "[node ${NODEID}] timed out waiting for listing"; exit 1; }
fi

SHARD=$(printf "%s/shard_%04d.lst" "${SHARD_ROOT}" "${NODEID}")
nkeys=$(wc -l < "${SHARD}")
echo "[node ${NODEID}] downloading ${nkeys} keys from ${SHARD}"

if [ "${nkeys}" -eq 0 ]; then
    echo "[node ${NODEID}] empty shard, nothing to do."
    touch "${DONE_FLAG}"
    exit 0
fi

# Retry loop: rclone copy is idempotent (size+mtime skip).
MAX_RETRIES="${MAX_RETRIES:-50}"
attempt=0
while :; do
    attempt=$((attempt + 1))
    echo "[node ${NODEID}] pass ${attempt}/${MAX_RETRIES} $(date '+%F %T')"
    "${RCLONE}" copy "${R2_REMOTE}" "${DEST}" \
        --files-from "${SHARD}" \
        --no-traverse \
        --transfers "${TRANSFERS}" \
        --checkers "${CHECKERS}" \
        --multi-thread-streams "${MULTI_THREAD}" \
        --buffer-size "${BUFFER_SIZE}" \
        --retries 5 --low-level-retries 20 \
        --stats 30s --stats-one-line --stats-log-level NOTICE
    rc=$?
    if [ "${rc}" -eq 0 ]; then
        echo "[node ${NODEID}] done cleanly on pass ${attempt}."
        break
    fi
    if [ "${attempt}" -ge "${MAX_RETRIES}" ]; then
        echo "[node ${NODEID}] giving up after ${MAX_RETRIES} passes (rc=${rc})" >&2
        exit "${rc}"
    fi
    echo "[node ${NODEID}] rclone rc=${rc}; retry in 20s..." >&2
    sleep 20
done

touch "${DONE_FLAG}"
echo "[node ${NODEID}] local size so far: $(du -sh "${DEST}" 2>/dev/null | cut -f1)"
