#!/usr/bin/env bash
# HuggingFace 文件并行下载（manifest + curl），与同集群 hf-wam-models 思路一致：固定 CDN IP + curl -4 + 高并行。
#
# Manifest TSV（制表符分隔）支持两种等价形式：
#   A) 四列：subdir \t rel \t size_bytes \t url   （subdir 可为空；空时该行建议以 \t 开头）
#   B) 三列：rel \t size_bytes \t url              （rel 为相对 TARGET 的路径，等价于 subdir 为空）
# 落地路径：$TARGET/$subdir/$rel（subdir 为空时为 $TARGET/$rel）
#
# 说明：若用 Excel / 某些编辑器保存时吃掉「行首空列」的 Tab，会变成只有三列；
# 若仍按四列 read，会把「路径/size/url」整体错位，日志里会出现 .../episode.parquet/数字 且大量 FAILED。
# 本脚本按列数自动选用 A/B，并纠正「subdir=整段路径、rel=纯数字」的常见错位。
#
# 环境变量：
#   TARGET, MANIFEST, MAX_PARALLEL（默认 8）, HF_TOKEN（私有库建议设置）
#
# 用法示例见仓库内 sbatch；生成清单：scripts/data/generate_hf_dataset_manifest.py

set -uo pipefail

TARGET="${TARGET:?set TARGET to download root}"
MANIFEST="${MANIFEST:?set MANIFEST to TSV path}"
MAX_PARALLEL="${MAX_PARALLEL:-8}"

mkdir -p "$(dirname "$MANIFEST")" 2>/dev/null || true

CURL_AUTH=()
if [ -n "${HF_TOKEN:-}" ]; then
  CURL_AUTH=( -H "Authorization: Bearer ${HF_TOKEN}" )
fi

# 静默进度条，避免 MAX_PARALLEL 路 curl 把 stderr 打成乱码；错误仍会通过 --show-error 打出。
CURL_COMMON=( -4 -L --fail --silent --show-error "${CURL_AUTH[@]}"
  --retry 8 --retry-all-errors --retry-delay 5
  --connect-timeout 60 --speed-time 300 --speed-limit 1024
  -C - )

ts() { date '+%F %T'; }

pick_ips() {
  case "$1" in
    cas-bridge.xethub.hf.co) echo "3.168.86.69 3.168.86.92 3.168.86.41 3.168.86.62" ;;
    cdn-lfs-us-1.hf.co) echo "18.164.174.97 18.164.174.98 18.164.174.52 18.164.174.19" ;;
    *) echo "" ;;
  esac
}

# 输入一行 TSV，设置全局：subdir rel size url
parse_manifest_line() {
  local line="$1"
  local nf c1 c2 c3 c4
  nf=$(awk -F'\t' '{print NF}' <<< "$line")
  IFS=$'\t' read -r c1 c2 c3 c4 <<< "$line"

  subdir=""
  rel=""
  size=""
  url=""

  if [[ "$nf" -eq 3 ]]; then
    rel="$c1"
    size="$c2"
    url="$c3"
  elif [[ "$nf" -ge 4 ]]; then
    subdir="$c1"
    rel="$c2"
    size="$c3"
    url="$c4"
  else
    return 1
  fi

  # 四列读入但行首没有「空 subdir」：path、纯数字、https...、空
  if [[ "$url" != https://* && "$size" == https://* && "$rel" =~ ^[0-9]+$ ]]; then
    url="$size"
    size="$rel"
    rel="$subdir"
    subdir=""
  fi

  if [[ "$url" != https://* ]]; then
    return 1
  fi
  if [[ ! "$size" =~ ^[0-9]+$ ]]; then
    return 1
  fi
  return 0
}

download_one() {
  local subdir="$1" rel="$2" size="$3" url="$4"
  local dest part dir host ips ip rc actual
  if [[ -n "$subdir" ]]; then
    dest="$TARGET/$subdir/$rel"
  else
    dest="$TARGET/$rel"
  fi
  part="$dest.part"
  dir=$(dirname "$dest")
  mkdir -p "$dir"

  if [ -f "$dest" ] && [ "$(stat -c %s "$dest" 2>/dev/null || echo -1)" = "$size" ]; then
    echo "$(ts) SKIP ${subdir:+$subdir/}$rel"
    return 0
  fi

  host=${url#https://}
  host=${host%%/*}
  ips=$(pick_ips "$host")
  [ -n "$ips" ] || ips="DNS"

  for ip in $ips; do
    echo "$(ts) START ${subdir:+$subdir/}$rel via $host $ip"
    if [ "$ip" = DNS ]; then
      curl "${CURL_COMMON[@]}" -o "$part" "$url"
    else
      curl --resolve "$host:443:$ip" "${CURL_COMMON[@]}" -o "$part" "$url"
    fi
    rc=$?
    actual=$(stat -c %s "$part" 2>/dev/null || echo 0)
    if [ "$actual" = "$size" ]; then
      mv "$part" "$dest"
      chmod a+r "$dest"
      echo "$(ts) DONE ${subdir:+$subdir/}$rel"
      return 0
    fi
    echo "$(ts) RETRY ${subdir:+$subdir/}$rel rc=$rc bytes=$actual expected=$size"
    rm -f "$part"
    sleep 3
  done

  echo "$(ts) FAILED ${subdir:+$subdir/}$rel"
  return 1
}

declare subdir rel size url
running=0
fail=0
while IFS= read -r line || [[ -n "$line" ]]; do
  if [[ "$line" =~ ^[[:space:]]*# ]]; then continue; fi
  if [[ -z "${line//[[:space:]]/}" ]]; then continue; fi
  if ! parse_manifest_line "$line"; then
    echo "$(ts) SKIP bad TSV: ${line:0:160}" >&2
    continue
  fi
  download_one "$subdir" "$rel" "$size" "$url" &
  running=$((running + 1))
  # 仅在填满并行窗口前错峰启动，避免一上来 N 路同时解析 huggingface.co 拖垮节点 DNS。
  if [ "$running" -lt "$MAX_PARALLEL" ]; then
    sleep 0.12
  fi
  if [ "$running" -ge "$MAX_PARALLEL" ]; then
    if ! wait -n; then fail=1; fi
    running=$((running - 1))
  fi
done < "$MANIFEST"

while [ "$running" -gt 0 ]; do
  if ! wait -n; then fail=1; fi
  running=$((running - 1))
done

find "$TARGET" -type d -exec chmod a+rx {} + 2>/dev/null || true
find "$TARGET" -type f ! -name '*.part' -exec chmod a+r {} + 2>/dev/null || true
exit "$fail"
