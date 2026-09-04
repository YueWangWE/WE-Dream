#!/usr/bin/env bash
#
# Compare one local tree against its mirror under r2:<bucket>/<prefix>, file by
# file, on name and size.
#
# The backup script's own exit code cannot answer "is it all there": a copy
# whose files were every one of them removed by a filter also exits 0. That is
# how checkpoint-45000 sat on R2 with 158 of its 465 files while the log read
# rc=0 (§11.6.4). This walks both sides instead and prints the three shapes of
# gap separately, because they have different causes: missing means a filter or
# an interrupted run, size differs means a torn transfer, extra means the local
# copy was deleted or renamed after backup.
#
#   REL=code/DreamZero-private/checkpoints/dreamzero_latent_pretrain_fsdp2_we8kh \
#       bash scripts/data/compare_local_r2_inventory.sh
#
# REL is the same path the backup script uses for a unit, relative to both
# $PROJECT and the bucket prefix, so anything in units.txt can be pasted in.
set -uo pipefail

PROJECT=${PROJECT:-/mnt/cachefs/boqianli/projects/psi-brain}
BUCKET=${BUCKET:-YOUR_BACKUP_BUCKET}
PREFIX=${PREFIX:-psi-brain}
REL=${REL:?set REL to a path relative to the project root, e.g. code/DreamZero-private/checkpoints/<run>}

# $HOME is node-local here, so rclone lives on shared storage, not on PATH.
RCLONE=${RCLONE:-/mnt/cachefs/boqianli/bin/rclone}
[[ -x "${RCLONE}" ]] || RCLONE="$(command -v rclone 2>/dev/null || true)"
[[ -x "${RCLONE}" ]] || { echo "ERROR: rclone not found" >&2; exit 1; }

for v in R2_ACCESS_KEY_ID R2_SECRET_ACCESS_KEY R2_ACCOUNT_ID; do
    [[ -n "${!v:-}" ]] || { echo "ERROR: ${v} not set" >&2; exit 1; }
done
export RCLONE_CONFIG_R2_TYPE=s3
export RCLONE_CONFIG_R2_PROVIDER=Cloudflare
export RCLONE_CONFIG_R2_REGION=auto
export RCLONE_CONFIG_R2_NO_CHECK_BUCKET=true
export RCLONE_CONFIG_R2_ENDPOINT="https://${R2_ACCOUNT_ID}.r2.cloudflarestorage.com"
export RCLONE_CONFIG_R2_ACCESS_KEY_ID="${R2_ACCESS_KEY_ID}"
export RCLONE_CONFIG_R2_SECRET_ACCESS_KEY="${R2_SECRET_ACCESS_KEY}"

LOCAL="${PROJECT}/${REL}"
REMOTE="r2:${BUCKET}/${PREFIX}/${REL}"
[[ -d "${LOCAL}" ]] || { echo "ERROR: ${LOCAL} is not a directory" >&2; exit 1; }

W=$(mktemp -d); trap 'rm -rf "${W}"' EXIT

echo "本地  ${LOCAL}"
echo "远端  ${REMOTE}"
echo
"${RCLONE}" lsf -R --files-only --format sp --separator ';' --fast-list \
    "${REMOTE}" > "${W}/remote" 2>"${W}/err" \
    || { echo "ERROR: rclone lsf failed"; sed 's/^/  /' "${W}/err"; exit 1; }

# The backup uses --links, which turns a symlink into a small "<name>.rclonelink"
# object holding the target string. Normalise the local side the same way or
# every symlink shows up as a phantom gap.
( cd "${LOCAL}" && find . -type f -printf '%s;%P\n' ) > "${W}/local"
( cd "${LOCAL}" && find . -type l -printf '%P\n' ) | while read -r l; do
    [[ -n "${l}" ]] || continue
    t=$(readlink "${LOCAL}/${l}")
    echo "${#t};${l}.rclonelink"
done >> "${W}/local"

sort -t';' -k2 "${W}/local"  > "${W}/l"
sort -t';' -k2 "${W}/remote" > "${W}/r"
awk -F';' '{print $2}' "${W}/l" | sort > "${W}/ln"
awk -F';' '{print $2}' "${W}/r" | sort > "${W}/rn"
comm -23 "${W}/ln" "${W}/rn" > "${W}/missing"
comm -13 "${W}/ln" "${W}/rn" > "${W}/extra"
join -t';' -1 2 -2 2 -o 0,1.1,2.1 "${W}/l" "${W}/r" | awk -F';' '$2 != $3' > "${W}/sizediff"

gib() { awk -F';' '{s+=$1} END{printf "%.2f GiB", s/1073741824}' "$1"; }
printf '本地 %s 个文件 / %s\n' "$(wc -l < "${W}/ln")" "$(gib "${W}/l")"
printf 'R2   %s 个文件 / %s\n' "$(wc -l < "${W}/rn")" "$(gib "${W}/r")"

printf '\n%-28s %8s %8s\n' 顶层 本地 R2
cat "${W}/ln" "${W}/rn" | awk -F/ '{print $1}' | sort -u | while read -r d; do
    a=$(grep -c "^${d}\(/\|\$\)" "${W}/ln")
    b=$(grep -c "^${d}\(/\|\$\)" "${W}/rn")
    printf '%-28s %8s %8s %s\n' "${d}" "${a}" "${b}" \
        "$( [[ ${a} -eq ${b} ]] && echo OK || echo "!!! 差 $((a-b))" )"
done

show() {
    printf '\n=== %s (%s) ===\n' "$1" "$(wc -l < "$2")"
    if [[ -s "$2" ]]; then
        head -40 "$2" | sed 's/^/  /'
        [[ $(wc -l < "$2") -gt 40 ]] && echo '  ...'
    else
        echo '  无'
    fi
}
show '缺在 R2 上' "${W}/missing"
show 'R2 上多出来' "${W}/extra"
printf '\n=== 大小不一致 (%s) ===\n' "$(wc -l < "${W}/sizediff")"
if [[ -s "${W}/sizediff" ]]; then
    awk -F';' '{printf "  %-64s 本地=%s R2=%s\n", $1, $2, $3}' "${W}/sizediff" | head -40
else
    echo '  无'
fi

echo
if [[ ! -s "${W}/missing" && ! -s "${W}/sizediff" ]]; then
    echo '结论：本地每个文件在 R2 上都有，且大小一致。'
else
    echo '结论：有缺口，补传后重跑本脚本。'
    exit 1
fi
