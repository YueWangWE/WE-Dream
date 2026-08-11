#!/usr/bin/env bash
# Standalone full-dataset downloader for the WorldEngine R2 bucket.
#
# This is the "bare rclone copy" path: it just mirrors the raw mcap objects from
# R2 to a local directory. NO processing pipeline, no sharding, no beegfs layout
# -- meant to be scp'd to ANY server that just wants the raw dataset.
#
# rclone copy is idempotent: if the run dies (network drop, OOM, ctrl-C), just
# re-run the exact same command -- already-downloaded files (matching size+mtime)
# are skipped and only the missing ones are fetched. This script wraps it in a
# retry loop so a flaky link recovers on its own.
#
# Usage (on the target server):
#   DEST=/data/worldengine bash download_worldengine_r2.sh
#
# Tunables (env, all optional):
#   DEST            local destination dir (REQUIRED).            no default
#   R2_BUCKET       bucket name.                                 YOUR_DATA_BUCKET
#   R2_PREFIX       prefix/sub-path inside the bucket.           batch_0605
#                   (set R2_PREFIX="" to mirror the WHOLE bucket)
#   TRANSFERS       parallel file transfers (= TCP streams).     64
#   CHECKERS        parallel existence/size checks.              64
#   MIN_FREE_TB     abort before a pass if free space < this.    1
#   MAX_RETRIES     retry passes on non-zero rclone exit.        100
#   SKIP_PROBE      1 = skip the slow up-front 'rclone size'.    0
#   RCLONE          path to rclone binary (auto-detected).       which rclone
#   R2_CRED_FILE    json with access_key_id/secret/endpoint.     ./docs/r2.txt if present
#
# Credentials: read from R2_CRED_FILE if it exists, else from the inline
# fallbacks below (same values as docs/r2.txt). Override by exporting
# RCLONE_S3_* yourself before running.
set -uo pipefail

# ---- destination ----------------------------------------------------------
DEST="${DEST:-}"
if [ -z "${DEST}" ]; then
    echo "ERROR: set DEST, e.g.  DEST=/data/worldengine bash $0" >&2
    exit 1
fi
mkdir -p "${DEST}" || { echo "ERROR: cannot create DEST=${DEST}" >&2; exit 1; }

# ---- source ---------------------------------------------------------------
R2_BUCKET="${R2_BUCKET:-YOUR_DATA_BUCKET}"
R2_PREFIX="${R2_PREFIX-batch_0605}"          # note: '-' not ':-' so "" stays ""
if [ -n "${R2_PREFIX}" ]; then
    R2_REMOTE=":s3:${R2_BUCKET}/${R2_PREFIX}"
else
    R2_REMOTE=":s3:${R2_BUCKET}"
fi

# ---- rclone binary --------------------------------------------------------
RCLONE="${RCLONE:-$(command -v rclone 2>/dev/null)}"
# Fall back to a per-user install that may not be on PATH (non-login shells).
[ -z "${RCLONE}" ] && [ -x "$HOME/.local/bin/rclone" ] \
    && RCLONE="$HOME/.local/bin/rclone"
if [ -z "${RCLONE}" ] || [ ! -x "${RCLONE}" ]; then
    echo "ERROR: rclone not found. Install it:  curl https://rclone.org/install.sh | sudo bash" >&2
    echo "       or download a static build from https://rclone.org/downloads/ and set RCLONE=/path/to/rclone" >&2
    exit 1
fi

# ---- credentials ----------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R2_CRED_FILE="${R2_CRED_FILE:-${SCRIPT_DIR}/../../docs/r2.txt}"
if [ -f "${R2_CRED_FILE}" ]; then
    _r2_get() { grep -oP "\"$1\"\s*:\s*\"\K[^\"]+" "${R2_CRED_FILE}" | head -n1; }
    : "${RCLONE_S3_ACCESS_KEY_ID:=$(_r2_get access_key_id)}"
    : "${RCLONE_S3_SECRET_ACCESS_KEY:=$(_r2_get secret_access_key)}"
    : "${RCLONE_S3_ENDPOINT:=$(_r2_get endpoint_url)}"
fi
# Inline fallback (same as docs/r2.txt) so the script works standalone on a
# server that does NOT have the repo / beegfs.
: "${RCLONE_S3_ACCESS_KEY_ID:=REDACTED}"
: "${RCLONE_S3_SECRET_ACCESS_KEY:=REDACTED}"
: "${RCLONE_S3_ENDPOINT:=https://YOUR_R2_ACCOUNT_ID.r2.cloudflarestorage.com}"
export RCLONE_S3_PROVIDER="${RCLONE_S3_PROVIDER:-Cloudflare}"
export RCLONE_S3_ACCESS_KEY_ID RCLONE_S3_SECRET_ACCESS_KEY RCLONE_S3_ENDPOINT

# ---- tunables -------------------------------------------------------------
TRANSFERS="${TRANSFERS:-64}"
CHECKERS="${CHECKERS:-64}"
MIN_FREE_TB="${MIN_FREE_TB:-1}"
MAX_RETRIES="${MAX_RETRIES:-100}"
# Extra rclone flags for experimentation, e.g.
#   EXTRA_ARGS="--fast-list --s3-list-chunk 1000"
# Word-split intentionally so multiple flags can be passed in one string.
EXTRA_ARGS="${EXTRA_ARGS:-}"

free_tb() { df -B1 --output=avail "${DEST}" | tail -1 | awk '{printf "%.2f", $1/1099511627776}'; }

echo "==================== WorldEngine R2 downloader ===================="
echo "remote   : ${R2_REMOTE}"
echo "dest     : ${DEST}"
echo "rclone   : ${RCLONE}  ($(${RCLONE} version 2>/dev/null | head -1))"
echo "transfers: ${TRANSFERS}  checkers: ${CHECKERS}"
echo "free now : $(free_tb) TB   (abort floor ${MIN_FREE_TB} TB)"
echo "==================================================================="

# Reachability + size probe (non-fatal). 'rclone size' has to enumerate every
# object, which on batch_0605 takes several minutes and looks like a hang before
# a single byte is transferred -- set SKIP_PROBE=1 to go straight to the copy.
if [ "${SKIP_PROBE:-0}" = 1 ]; then
    echo "[probe] skipped (SKIP_PROBE=1)."
else
    echo "[probe] remote size (several minutes on a large prefix; SKIP_PROBE=1 to skip)..."
    "${RCLONE}" size "${R2_REMOTE}" 2>/dev/null || echo "  (size probe failed -- continuing anyway)"
fi

# ---- resumable retry loop -------------------------------------------------
attempt=0
while :; do
    attempt=$((attempt+1))
    fr=$(free_tb)
    if awk -v f="$fr" -v m="$MIN_FREE_TB" 'BEGIN{exit !(f<m)}'; then
        echo "[stop] free ${fr}TB < ${MIN_FREE_TB}TB floor -- aborting before pass ${attempt}" >&2
        exit 2
    fi
    echo "[$(date '+%F %T')] pass ${attempt}/${MAX_RETRIES}  (free ${fr}TB)"
    "${RCLONE}" copy "${R2_REMOTE}" "${DEST}" \
        --transfers "${TRANSFERS}" --checkers "${CHECKERS}" \
        --multi-thread-streams 4 \
        --retries 5 --low-level-retries 20 \
        --stats 10s --stats-one-line --stats-log-level NOTICE \
        ${EXTRA_ARGS}
    rc=$?
    if [ "${rc}" -eq 0 ]; then
        echo "[done] rclone copy finished cleanly on pass ${attempt}."
        break
    fi
    if [ "${attempt}" -ge "${MAX_RETRIES}" ]; then
        echo "[give up] still failing (rc=${rc}) after ${MAX_RETRIES} passes." >&2
        exit "${rc}"
    fi
    echo "[retry] rclone exited rc=${rc}; re-scanning + resuming in 15s..." >&2
    sleep 15
done

echo "downloaded: $(du -sh "${DEST}" 2>/dev/null | cut -f1)   free: $(free_tb)TB"
echo "tip: re-run the SAME command anytime to verify/repair -- it only fetches missing files."
