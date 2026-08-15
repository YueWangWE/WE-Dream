#!/usr/bin/env bash
# Multi-node parallel mirror of the WorldEngine v25 delivery (Aliyun OSS) -> shared DEST.
#
# Unlike the R2 script this one never lists the remote: the delivery ships a
# JSONL manifest, so the key set is known up front. Node 0 only de-duplicates it
# (59268 segment rows collapse to 49842 distinct mcaps -- 16% of the rows point
# at an mcap another row already covers) and splits it round-robin. Each node
# copies a disjoint shard, so there are no write conflicts.
#
# Submit:
# Historical resource-allocation detail omitted.
#
# Resume: re-submit the same command. rclone skips files that already match on
# size, so a re-run costs one HEAD per key and re-fetches only what is missing.
set -uo pipefail

#SBATCH --job-name=we25-dl
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#SBATCH --cpus-per-task=16
#SBATCH --partition=cpu
#SBATCH --time=0
#SBATCH --output=/mnt/cachefs/boqianli/slurm_logs/we25_dl-%j.out
#SBATCH --error=/mnt/cachefs/boqianli/slurm_logs/we25_dl-%j.err

# Historical resource-allocation detail omitted.
# that the other nodes cannot read. Re-exec from the stable cachefs path under
# srun so every allocated node gets its own SLURM_NODEID.
_SELF="/mnt/cachefs/boqianli/projects/psi-brain/code/DreamZero-private/scripts/data/download_worldengine_oss_multinode.sh"
if [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${SLURM_STEP_ID:-}" ]; then
    echo "[batch] launching ${SLURM_NNODES} tasks via srun from ${_SELF}..."
    exec srun --export=ALL --kill-on-bad-exit=0 bash "${_SELF}" "$@"
fi

DEST="${DEST:-/mnt/cachefs/boqianli/projects/psi-brain/datasets/worldengine-v25}"
MANIFEST="${MANIFEST:-/mnt/cachefs/boqianli/projects/psi-brain/work/client2_segments.jsonl}"
CRED_CSV="${CRED_CSV:-/mnt/cachefs/boqianli/projects/psi-brain/work/创建用户结果_1786675175261.csv}"
OSS_BUCKET="${OSS_BUCKET:-atlas-fpv-data-25}"
OSS_ENDPOINT="${OSS_ENDPOINT:-oss-cn-shanghai.aliyuncs.com}"

# Historical resource-allocation detail omitted.
# magnitude better than the Cloudflare R2 delivery, so concurrency is set for
# throughput rather than for nursing a congested link.
TRANSFERS="${TRANSFERS:-8}"
CHECKERS="${CHECKERS:-16}"
MULTI_THREAD="${MULTI_THREAD:-8}"
BUFFER_SIZE="${BUFFER_SIZE:-64M}"

# /home is not mounted on compute nodes here -- keep rclone on cachefs.
RCLONE="${RCLONE:-/mnt/cachefs/boqianli/bin/rclone}"
[ ! -x "${RCLONE}" ] && RCLONE="$(command -v rclone 2>/dev/null || true)"
[ -z "${RCLONE}" ] && [ -x "$HOME/.local/bin/rclone" ] && RCLONE="$HOME/.local/bin/rclone"
if [ -z "${RCLONE}" ] || [ ! -x "${RCLONE}" ]; then
    echo "ERROR: rclone not found (expected /mnt/cachefs/boqianli/bin/rclone)" >&2
    exit 1
fi

# Credentials stay in the vendor's CSV; nothing is copied or echoed.
if [ -z "${RCLONE_S3_ACCESS_KEY_ID:-}" ]; then
    if [ ! -r "${CRED_CSV}" ]; then
        echo "ERROR: cannot read credential CSV: ${CRED_CSV}" >&2
        exit 1
    fi
    RCLONE_S3_ACCESS_KEY_ID="$(awk -F, 'NR==2{print $3}' "${CRED_CSV}")"
    RCLONE_S3_SECRET_ACCESS_KEY="$(awk -F, 'NR==2{print $4}' "${CRED_CSV}")"
fi
if [ -z "${RCLONE_S3_ACCESS_KEY_ID}" ] || [ -z "${RCLONE_S3_SECRET_ACCESS_KEY}" ]; then
    echo "ERROR: empty OSS credentials" >&2
    exit 1
fi
export RCLONE_S3_PROVIDER="Alibaba"
export RCLONE_S3_ENDPOINT="${OSS_ENDPOINT}"
export RCLONE_S3_ACCESS_KEY_ID RCLONE_S3_SECRET_ACCESS_KEY
REMOTE=":s3:${OSS_BUCKET}"

# Historical resource-allocation detail omitted.
NODEID="${SLURM_NODEID:-0}"

SHARD_ROOT="${SHARD_ROOT:-${DEST}/.manifest}"
KEYS="${SHARD_ROOT}/keys.txt"
READY="${SHARD_ROOT}/shards_ready"
DONE_FLAG="${SHARD_ROOT}/node_${NODEID}.done"

mkdir -p "${DEST}" "${SHARD_ROOT}" /mnt/cachefs/boqianli/slurm_logs
rm -f "${DONE_FLAG}"

echo "[node ${NODEID}/${NNODES}] host=$(hostname) dest=${DEST} transfers=${TRANSFERS}"

# ---- node 0: de-duplicate the manifest + split ----------------------------
if [ "${NODEID}" = "0" ]; then
    if [ ! -s "${KEYS}" ]; then
        echo "[node 0] extracting distinct mcap keys from ${MANIFEST}..."
        python3 - "${MANIFEST}" "${KEYS}.tmp" <<'PY'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
seen = set()
with open(src) as f:
    for line in f:
        line = line.strip()
        if line:
            seen.add(json.loads(line)["source_mcap_key"])
with open(dst, "w") as f:
    f.write("\n".join(sorted(seen)) + "\n")
print(f"  {len(seen)} distinct keys")
PY
        mv "${KEYS}.tmp" "${KEYS}"
    fi
    nkeys=$(wc -l < "${KEYS}")
    echo "[node 0] ${nkeys} keys; splitting into ${NNODES} shards..."
    rm -f "${SHARD_ROOT}"/shard_*.lst
    awk -v n="${NNODES}" -v dir="${SHARD_ROOT}" '
        { print > sprintf("%s/shard_%04d.lst", dir, (NR-1) % n) }
    ' "${KEYS}"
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
    [ -f "${READY}" ] || { echo "[node ${NODEID}] timed out waiting for shard plan"; exit 1; }
fi

SHARD=$(printf "%s/shard_%04d.lst" "${SHARD_ROOT}" "${NODEID}")
nkeys=$(wc -l < "${SHARD}")
echo "[node ${NODEID}] downloading ${nkeys} keys from ${SHARD}"

if [ "${nkeys}" -eq 0 ]; then
    echo "[node ${NODEID}] empty shard, nothing to do."
    touch "${DONE_FLAG}"
    exit 0
fi

MAX_RETRIES="${MAX_RETRIES:-50}"
attempt=0
while :; do
    attempt=$((attempt + 1))
    echo "[node ${NODEID}] pass ${attempt}/${MAX_RETRIES} $(date '+%F %T')"
    "${RCLONE}" copy "${REMOTE}" "${DEST}" \
        --files-from "${SHARD}" \
        --no-traverse \
        --transfers "${TRANSFERS}" \
        --checkers "${CHECKERS}" \
        --multi-thread-streams "${MULTI_THREAD}" \
        --buffer-size "${BUFFER_SIZE}" \
        --retries 5 --low-level-retries 20 \
        --stats 60s --stats-one-line --stats-log-level NOTICE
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
echo "[node ${NODEID}] finished $(date '+%F %T')"
