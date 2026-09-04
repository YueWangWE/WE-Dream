#!/usr/bin/env bash
#
# Minimal reproducer for §11.6.4, against a throwaway bucket prefix the backup
# script never looks at. Proves the two halves of that failure:
#
#   1. `rclone copy --min-age` exits 0 having transferred nothing, so a rc=0 in
#      the backup log is not evidence the unit is complete
#   2. the file-count assertion the worker now runs after every upload unit does
#      catch it
#
# Run it after touching the filter or assertion logic in
# backup_psi_brain_all_to_r2.sh. Needs R2_ACCESS_KEY_ID / R2_SECRET_ACCESS_KEY /
# R2_ACCOUNT_ID in the environment; writes and then removes five 6-byte objects.
set -uo pipefail

BUCKET=${BUCKET:-YOUR_BACKUP_BUCKET}
SCRATCH_PREFIX=${SCRATCH_PREFIX:-psi-brain-selftest-minage}
MIN_AGE=${MIN_AGE:-10m}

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

SCRATCH="r2:${BUCKET}/${SCRATCH_PREFIX}"
T=$(mktemp -d); trap 'rm -rf "${T}"' EXIT
fail=0

for i in 1 2; do echo "old${i}" > "${T}/old${i}.bin"; done
touch -d '2 hours ago' "${T}"/old*.bin
for i in 1 2 3; do echo "new${i}" > "${T}/new${i}.bin"; done

count_remote() { "${RCLONE}" lsf -R --files-only "${SCRATCH}" --fast-list 2>/dev/null | wc -l; }
nl=$("${RCLONE}" lsf -R --files-only "${T}" 2>/dev/null | wc -l)

echo "本地 ${nl} 个文件：2 个两小时前写的，3 个刚写的"
"${RCLONE}" copy "${T}" "${SCRATCH}" --min-age "${MIN_AGE}" --no-traverse -q
rc=$?
nr=$(count_remote)
printf '  copy --min-age %s -> 退出码 %s，远端 %s 个\n' "${MIN_AGE}" "${rc}" "${nr}"
if [[ ${rc} -eq 0 && ${nr} -lt ${nl} ]]; then
    echo "  OK: 复现了「rc=0 但不完整」"
else
    echo "  FAIL: 没复现出来，rclone 的过滤器语义可能变了"; fail=1
fi
if [[ ${nl} -ne ${nr} ]]; then
    echo "  OK: 文件数断言会判失败（${nl} local / ${nr} on R2）"
else
    echo "  FAIL: 断言漏了"; fail=1
fi

echo "不带 --min-age 重跑（新脚本对不可变单元走的就是这条）"
"${RCLONE}" copy "${T}" "${SCRATCH}" --no-traverse -q
nr=$(count_remote)
if [[ ${nl} -eq ${nr} ]]; then
    echo "  OK: ${nl} / ${nr}，断言通过"
else
    echo "  FAIL: 仍缺 $(( nl - nr )) 个"; fail=1
fi

# Only ever removes a prefix holding exactly the objects just written.
if [[ "$(count_remote)" -eq ${nl} ]]; then
    "${RCLONE}" purge "${SCRATCH}" -q && echo "已清理 ${SCRATCH}"
else
    echo "!!! ${SCRATCH} 内容非预期，未删除，请人工检查"; fail=1
fi

exit ${fail}
