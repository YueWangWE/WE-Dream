#!/usr/bin/env bash
# One-screen progress for a running Step 3 (LAM extraction) array job.
#
#   scripts/data/lam_progress.sh            # once
#   watch -n 300 scripts/data/lam_progress.sh
#
# Progress is counted in episodes, not in the rows= field of the logs. Each log
# line carries the shard's *cumulative* row count, so summing every match with
# grep -o inflates the total by however many lines the log has -- a mistake that
# gets worse the longer the run goes. Episodes are also what resume works on.
#
# The finish time is the slowest shard's, not the average: the job is done when
# the last shard is done. Per-shard s/ep varies ~2x because episodes differ in
# length and resolution, so a tail of a few slow shards is expected.

set -uo pipefail

JOB=${JOB:-10207}
SHARD_DIR=${SHARD_DIR:-/mnt/cachefs/boqianli/projects/psi-brain/code/DreamZero-private/data/worldengine_v25/manifests/lam_shards}
SLURM_LOGS=${SLURM_LOGS:-/mnt/cachefs/boqianli/slurm_logs}
TOTAL_EP=${TOTAL_EP:-235174}
AVG_FRAMES=${AVG_FRAMES:-8994}   # mean num_frames per episode from mp4_index.jsonl
STATE_FILE=${STATE_FILE:-/tmp/lam_progress_${JOB}.state}

hr() { printf '%s\n' "----------------------------------------------------------------"; }

# ---- slurm ----------------------------------------------------------------
run=$(squeue -j "$JOB" -h -t RUNNING 2>/dev/null | wc -l)
pend=$(squeue -j "$JOB" -h -t PENDING 2>/dev/null | wc -l)
elapsed=$(squeue -j "$JOB" -h -t RUNNING -o "%M" 2>/dev/null | head -1)
nodes=$(squeue -j "$JOB" -h -t RUNNING -o "%N" 2>/dev/null | tr '\n' ' ' | tr -s ' ')

echo "job $JOB   RUNNING $run   PENDING $pend   已跑 ${elapsed:-n/a}"
[[ -n "${nodes// /}" ]] && echo "  节点: ${nodes}"

# ---- per-shard tail parse -------------------------------------------------
# Last log line per shard: "Extracting: 10/1504 (0%) [14:51, 89.2s/ep, ETA 37h00m] rows=57475"
tails=$(for f in "$SHARD_DIR"/shard_*.log; do
    [[ -f $f ]] || continue
    id=$(basename "$f" .log); id=${id#shard_}
    line=$(tail -c 4000 "$f" 2>/dev/null | tr '\r' '\n' | grep "Extracting:" | tail -1)
    [[ -n $line ]] && echo "$id|$line"
done)

merged=$(ls -1 "$SHARD_DIR"/shard_*.parquet 2>/dev/null | wc -l)
parts=$(ls -1 "$SHARD_DIR"/shard_*_parts/*.parquet 2>/dev/null | wc -l)

hr
echo "$tails" | AVG_FRAMES=$AVG_FRAMES TOTAL_EP=$TOTAL_EP MERGED=$merged PARTS=$parts \
    STATE_FILE=$STATE_FILE python3 -c '
import os, re, sys, time, json

avg    = int(os.environ["AVG_FRAMES"])
total  = int(os.environ["TOTAL_EP"])
merged = int(os.environ["MERGED"])
parts  = int(os.environ["PARTS"])
state  = os.environ["STATE_FILE"]

pat = re.compile(r"Extracting:\s*(\d+)/(\d+).*?\[([\d:]+),\s*([\d.]+)s/ep,\s*ETA\s*(\d+)h(\d+)m")
rows_pat = re.compile(r"rows=(\d+)")
sh = []
for raw in sys.stdin:
    if "|" not in raw:
        continue
    sid, line = raw.split("|", 1)
    m = pat.search(line)
    if not m:
        continue
    r = rows_pat.search(line)
    sh.append(dict(id=int(sid), done=int(m.group(1)), tot=int(m.group(2)),
                   spep=float(m.group(4)), eta=int(m.group(5)) + int(m.group(6)) / 60,
                   rows=int(r.group(1)) if r else 0))

if not sh:
    print("  还没有 shard 写出进度行（作业刚起？）")
    raise SystemExit

done_ep = sum(s["done"] for s in sh)
# rows: one cumulative value per shard, summed across shards -- never across lines
rows = sum(s["rows"] for s in sh)
pct  = done_ep / total * 100

print(f"进度   {done_ep:,} / {total:,} episode  ({pct:.2f}%)   shard 数 {len(sh)}")
print(f"       已提取 {rows/1e8:.2f} 亿行 / 约 {total*avg/1e8:.1f} 亿  ·  part 文件 {parts:,}  ·  已合并 shard {merged}/{len(sh)}")

# ---- throughput between two invocations ----------------------------------
now = time.time()
prev = None
if os.path.exists(state):
    try:
        prev = json.load(open(state))
    except Exception:
        prev = None
json.dump(dict(t=now, ep=done_ep), open(state, "w"))

print()
if prev and now - prev["t"] > 120 and done_ep > prev["ep"]:
    dt = now - prev["t"]
    de = done_ep - prev["ep"]
    eph = de / dt * 3600
    rem = (total - done_ep) / eph
    print(f"实测   上次采样起 {dt/60:.0f} 分钟内完成 {de} 个 episode")
    print(f"       {eph:,.0f} ep/h  ·  {eph*avg/3600:,.0f} 行/s 全局  ·  {eph*avg/3600/(len(sh)):.0f} 行/s/GPU")
    print(f"       按此速度剩余 {rem:.1f} h（此估算假设各 shard 均速，实际看下面木桶）")
else:
    hint = "再跑一次本命令即可得到区间实测速度" if not prev else "两次采样间隔需 >2 分钟"
    print(f"实测   {hint}")

# ---- the number that actually matters: slowest shard ---------------------
eta  = sorted(s["eta"] for s in sh)
spep = sorted(s["spep"] for s in sh)
q = lambda a, p: a[int(p * (len(a) - 1))]
print()
print(f"剩余   木桶 = 最慢 shard {eta[-1]:.0f} h   中位 {q(eta,.5):.0f} h   最快 {eta[0]:.0f} h")
print(f"       速度 {spep[0]:.0f}~{spep[-1]:.0f} s/ep（中位 {q(spep,.5):.0f}），差异来自视频长度与分辨率")

slow = sorted(sh, key=lambda s: -s["eta"])[:5]
lag  = "  ".join("#{}({:.0f}h,{}/{})".format(s["id"], s["eta"], s["done"], s["tot"]) for s in slow)
print("       拖尾 " + lag)

stalled = [s["id"] for s in sh if s["done"] == 0]
if stalled:
    print("       !! {} 个 shard 一个 episode 都没完成: {}".format(len(stalled), stalled[:10]))
'

# ---- failures / errors ----------------------------------------------------
hr
fails=$(sacct -j "$JOB" --format=JobID,State -n 2>/dev/null | grep -icE "FAILED|TIMEOUT|OUT_OF_ME|CANCELLED" || true)
echo "异常   sacct 里 FAILED/TIMEOUT/OOM 的 task: ${fails:-0}"
errs=$(grep -lhiE "Traceback|CUDA out of memory|No such file" "$SLURM_LOGS"/we25_lam-"$JOB"_*.log 2>/dev/null | wc -l)
echo "       slurm 日志含 Traceback/OOM 的 task: $errs"
if [[ ${errs:-0} -gt 0 ]]; then
    grep -lhiE "Traceback|CUDA out of memory" "$SLURM_LOGS"/we25_lam-"$JOB"_*.log 2>/dev/null | head -3 | sed 's/^/         /'
fi
du -sh "$SHARD_DIR" 2>/dev/null | awk '{print "占用   "$1"  （parts 合并后可删，届时减半）"}'
