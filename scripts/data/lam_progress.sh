#!/usr/bin/env bash
# One-screen progress for a running Step 3 (LAM extraction) array job.
#
#   scripts/data/lam_progress.sh              # takes ~60 s (samples twice)
#   watch -n 300 scripts/data/lam_progress.sh
#   JOB=12345 SAMPLE_SEC=120 scripts/data/lam_progress.sh
#
# Speed is measured by sampling the shard logs twice within this one run. An
# earlier version kept the previous sample in a state file under /tmp, which
# broke as soon as two callers (a watch loop and an ad-hoc run) shared it: each
# reset the baseline the other was about to use. Self-contained sampling costs
# SAMPLE_SEC seconds and always reports a real interval.
#
# Progress is counted in episodes, not the rows= field: each log line carries
# that shard's *cumulative* row count, so summing every match with grep -o
# inflates the total by however many lines the log has.

set -uo pipefail

JOB=${JOB:-10207}
SHARD_DIR=${SHARD_DIR:-/mnt/cachefs/boqianli/projects/psi-brain/code/DreamZero-private/data/worldengine_v25/manifests/lam_shards}
SLURM_LOGS=${SLURM_LOGS:-/mnt/cachefs/boqianli/slurm_logs}
TOTAL_EP=${TOTAL_EP:-235174}
AVG_FRAMES=${AVG_FRAMES:-8994}   # mean num_frames per episode from mp4_index.jsonl
SAMPLE_SEC=${SAMPLE_SEC:-90}

# Last progress line of every shard, as "<id>|<line>".
# Example: "Extracting: 10/1504 (0%) [14:51, 89.2s/ep, ETA 37h00m] rows=57475"
collect() {
    for f in "$SHARD_DIR"/shard_*.log; do
        [[ -f $f ]] || continue
        local id line
        id=$(basename "$f" .log); id=${id#shard_}
        line=$(tail -c 4000 "$f" 2>/dev/null | tr '\r' '\n' | grep "Extracting:" | tail -1)
        [[ -n $line ]] && echo "${id}|${line}"
    done
}

run=$(squeue -j "$JOB" -h -t RUNNING 2>/dev/null | wc -l)
pend=$(squeue -j "$JOB" -h -t PENDING 2>/dev/null | wc -l)
elapsed=$(squeue -j "$JOB" -h -t RUNNING -o "%M" 2>/dev/null | head -1)
nodes=$(squeue -j "$JOB" -h -t RUNNING -o "%N" 2>/dev/null | tr '\n' ' ' | tr -s ' ')

echo "job $JOB   RUNNING $run   PENDING $pend   已跑 ${elapsed:-n/a}"
[[ -n "${nodes// /}" ]] && echo "  节点: ${nodes}"

# find, not a glob: shard_*_parts/*.parquet expands to >200k paths late in the
# run and blows past ARG_MAX, which silently reports zero.
count_parts() { find "$SHARD_DIR" -name "part_*.parquet" -printf . 2>/dev/null | wc -c; }

# Rate comes from the part count rather than the logs. A part file appears
# atomically when an episode finishes, whereas the tqdm line in the log is
# buffered and lags by an unpredictable amount -- over a short window that lag
# alone can understate the rate by a third.
parts0=$(count_parts)
t0=$(date +%s)
first=$(collect)
sleep "$SAMPLE_SEC"
parts=$(count_parts)
t1=$(date +%s)
second=$(collect)
dt=$(( t1 - t0 ))
dparts=$(( parts - parts0 ))

merged=$(find "$SHARD_DIR" -maxdepth 1 -name "shard_*.parquet" -printf . 2>/dev/null | wc -c)

printf '%s\n' "----------------------------------------------------------------"
printf '%s\n===\n%s\n' "$first" "$second" | \
    AVG_FRAMES=$AVG_FRAMES TOTAL_EP=$TOTAL_EP MERGED=$merged PARTS=$parts DT=$dt DPARTS=$dparts \
    python3 "$(dirname "$0")/_lam_progress_report.py"

printf '%s\n' "----------------------------------------------------------------"
fails=$(sacct -j "$JOB" --format=JobID,State -n 2>/dev/null | grep -icE "FAILED|TIMEOUT|OUT_OF_ME|CANCELLED" || true)
errs=$(grep -lhiE "Traceback|CUDA out of memory|No such file" "$SLURM_LOGS"/we25_lam-"$JOB"_*.log 2>/dev/null | wc -l)
echo "异常   FAILED/TIMEOUT/OOM 的 task: ${fails:-0}   ·   日志含 Traceback/OOM: $errs"
if [[ ${errs:-0} -gt 0 ]]; then
    grep -lhiE "Traceback|CUDA out of memory" "$SLURM_LOGS"/we25_lam-"$JOB"_*.log 2>/dev/null | head -3 | sed 's/^/         /'
fi
du -sh "$SHARD_DIR" 2>/dev/null | awk '{print "占用   "$1"  （parts 合并后可删，届时减半）"}'
