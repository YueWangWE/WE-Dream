#!/usr/bin/env bash
# Throughput benchmark for AV1-OBU -> H.264 transcode (CPU).
# KEY FIX vs v1: cap BOTH the dav1d DECODER threads and the x264 ENCODER threads
# to 1 (v1 only capped the encoder, so 112 procs x N decode-threads oversubscribed).
# Run on a COMPUTE node: bash scripts/data/_bench_export.sh
set -u

ENVPY=/mnt/beegfs/scratch/boqianli/envs/dreamzero/bin/python
OBU=/tmp/bench.obu
# Match production: prefer imageio_ffmpeg 7.x (faster than distro 4.4.2).
SYS=${FFMPEG:-$($ENVPY -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())' 2>/dev/null)}
[ -x "$SYS" ] || SYS=/usr/bin/ffmpeg

pkill -9 -f "bench.obu" 2>/dev/null; sleep 1

if [ ! -f "$OBU" ]; then
  cd /mnt/beegfs/datasets/gt_wam_data/code/DreamZero-private/scripts/data
  "$ENVPY" - <<'PY'
import glob, worldengine_mcap_utils as wu
mp=[m for m in sorted(glob.glob('/mnt/beegfs/datasets/gt_wam_data/worldengine_delivery_sample/*.mcap')) if '13276998' in m][0]
open('/tmp/bench.obu','wb').write(b''.join(wu.read_video_obus(mp)))
print('wrote /tmp/bench.obu')
PY
fi

N=$(nproc)
echo "ffmpeg=$SYS  nproc=$N   (1 decode-thread + 1 encode-thread per job)"
echo "------------------------------------------------------------------"

# Helper: run M parallel jobs of the given ffmpeg arg-array, print throughput.
bench(){ local lbl="$1" M="$2"; shift 2
  rm -f /tmp/p*.mp4; local s=$SECONDS
  for i in $(seq 1 "$M"); do
    "$SYS" -nostdin -y -hide_banner -loglevel error "$@" -f mp4 "/tmp/p$i.mp4" </dev/null &
  done; wait
  local d=$((SECONDS-s)); [ "$d" -eq 0 ] && d=1
  local sz=$(stat -c%s /tmp/p1.mp4 2>/dev/null||echo 0)
  awk "BEGIN{printf \"%-26s %d集/%ds = %.2f 集/s   单集%.1fMB\n\",\"$lbl\",$M,$d,$M/$d,$sz/1048576}"
}

# 0) pure-decode ceiling (decode to null, 1 thread, N parallel)
rm -f /tmp/p*.mp4; s=$SECONDS
for i in $(seq 1 "$N"); do
  "$SYS" -nostdin -hide_banner -loglevel error -threads 1 -c:v libdav1d -f obu -r 30 -i "$OBU" -f null - </dev/null &
done; wait
d=$((SECONDS-s)); [ "$d" -eq 0 ] && d=1
awk "BEGIN{printf \"%-26s %d集/%ds = %.2f 集/s   (decode-only ceiling)\n\",\"decode-only\",$N,$d,$N/$d}"

# 1) full transcode, decode+encode both single-thread, N parallel
for P in veryfast superfast ultrafast; do
  bench "x264 $P (N=$N)" "$N" \
    -threads 1 -c:v libdav1d -f obu -r 30 -i "$OBU" \
    -threads 1 -c:v libx264 -pix_fmt yuv420p -preset "$P" -crf 23
done

# 2) veryfast with a little headroom (N*3/4 jobs) to check if oversubscription hurts
M=$(( N*3/4 ))
bench "x264 veryfast (N=$M)" "$M" \
  -threads 1 -c:v libdav1d -f obu -r 30 -i "$OBU" \
  -threads 1 -c:v libx264 -pix_fmt yuv420p -preset veryfast -crf 23

rm -f /tmp/p*.mp4
echo "done"
