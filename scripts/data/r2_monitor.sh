#!/usr/bin/env bash
# One-shot status snapshot for the WorldEngine R2 pipeline. Meant to be wrapped
# in `watch -n 10 bash scripts/data/r2_monitor.sh` for a live dashboard.
#
# Download rate is computed against the previous invocation's snapshot (stored in
# /tmp), so there is no internal sleep -- it reflects the watch refresh interval.
set -uo pipefail
R="${ROOT:-/mnt/beegfs/datasets/gt_wam_data/worldengine_r2}"
SNAP="/tmp/r2_mon_snap.$(id -u)"

now=$(date +%s)
echo "=================== WorldEngine R2 监控  $(date '+%F %T') ==================="

# ---- job ----
printf "JOB   : "; squeue -n we_r2 -h -o "%i %T %M %D节点 %R" 2>/dev/null | head -1 || echo "未找到 we_r2 作业"

# ---- progress ----
TOTAL=$(ls "$R"/shards/shard_*.lst 2>/dev/null | wc -l)
CD=$(ls "$R"/state/*.cpu.done 2>/dev/null | wc -l)
GD=$(ls "$R"/state/*.gpu.done 2>/dev/null | wc -l)
CL=$(ls -d "$R"/state/*.cpu.lock 2>/dev/null | wc -l)
GL=$(ls -d "$R"/state/*.gpu.lock 2>/dev/null | wc -l)
FA=$(ls "$R"/state/*.fail 2>/dev/null | wc -l)
awk -v cd=$CD -v gd=$GD -v t=$TOTAL 'BEGIN{
  printf "进度  : cpu.done %d/%d (%.1f%%)   gpu.done %d/%d (%.1f%%)\n",cd,t,(t?cd/t*100:0),gd,t,(t?gd/t*100:0)}'

# ---- workers ----
fmsg=""; [ "$FA" -gt 0 ] && fmsg=" | !!fails $FA"
echo "Worker: CPU $CL/8 持锁 | GPU $GL/32 跑latent (空闲 $((32-GL)))$fmsg"

# ---- per-CPU-worker phase ----
dl=0; cp=0; line=""
for d in $(ls -d "$R"/state/*.cpu.lock 2>/dev/null); do
  sid=$(basename "$d" .cpu.lock); sid=${sid#shard_}
  nexp=$(grep -c '\.mcap$' "$R/shards/shard_${sid}.lst" 2>/dev/null)
  ndl=$(find "$R/stage/shard_${sid}" -name '*.mcap' 2>/dev/null | wc -l)
  if [ "${ndl:-0}" -lt "${nexp:-1}" ]; then dl=$((dl+1)); line="$line  ${sid}:DL(${ndl}/${nexp})"; else cp=$((cp+1)); line="$line  ${sid}:计算"; fi
done
echo "CPU阶段: 下载 $dl / 计算 $cp$line"

# ---- download rate vs last snapshot ----
cur=$(du -sb "$R/stage" 2>/dev/null | cut -f1)
if [ -f "$SNAP" ]; then read -r pt pb < "$SNAP"; dt=$((now-pt)); [ "$dt" -lt 1 ] && dt=1
  awk -v c=$cur -v p=$pb -v dt=$dt 'BEGIN{printf "下载  : %.1f MB/s (过去%ds)   ",(c-p)/1048576/dt,dt}'
else echo -n "下载  : (首次,下次刷新出速率)   "; fi
echo "$now $cur" > "$SNAP"
awk -v s=$cur 'BEGIN{printf "stage=%.0fGB\n",s/1073741824}'

# ---- outputs / disk ----
VN=$(find "$R/videos" -name '*.mp4' 2>/dev/null | wc -l)
echo "产物  : videos $VN mp4 ($(du -sh "$R/videos" 2>/dev/null|cut -f1)) | 最新latent $(find "$R/latent" -name '*.parquet' -printf '%TT\n' 2>/dev/null|sort|tail -1|cut -c1-8)"
echo "磁盘  : $(df -h /mnt/beegfs | awk 'NR==2{print $4" 可用 / "$2" ("$5"已用)"}')"
[ "$FA" -gt 0 ] && { echo "!! 失败分片:"; for f in "$R"/state/*.fail; do echo "   $(basename $f) = $(cat $f)"; done; }
exit 0
