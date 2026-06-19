#!/usr/bin/env bash
# Stage B (run once, after all shards finished). Merges the per-shard outputs and
# converts them into the two final LeRobot datasets. By this point every raw
# mcap is already deleted; only the (permanent) mp4 store + small parquets remain
# on BeeGFS, which is exactly what convert needs.
#
#   merge  index/mp4/shard_*.jsonl   -> index/mp4_all.jsonl
#   merge  hand/*/shard_*.parquet    -> hand_all.parquet
#   merge  latent/shard_*.parquet    -> latent_all.parquet
#   convert (hand_all)   -> lerobot_hand/    (video_mode=symlink -> videos/)
#   convert (latent_all) -> lerobot_latent/  (video_mode=symlink -> videos/)
#
# Idempotent: re-run safely (convert uses --resume; merges rewrite atomically).
#
# Usage:
#   source scripts/data/r2_env.sh
#   bash scripts/data/r2_finalize.sh            # refuse unless all shards done
#   bash scripts/data/r2_finalize.sh --force    # finalize whatever is ready

set -uo pipefail

FORCE=0
[[ "${1:-}" == "--force" ]] && FORCE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Always source: as a child process we only inherit exported vars, not the
# derived SHARD_DIR/HAND_DIR/... . Sourcing respects ${VAR:-default} overrides.
source "${SCRIPT_DIR}/r2_env.sh"
r2_mkdirs
cd "${PROJECT_DIR}"

# ----- completeness check --------------------------------------------------
ntot=0; ncpu=0; ngpu=0
for f in "${SHARD_DIR}"/shard_*.lst; do
    [ -e "$f" ] || continue
    b="$(basename "$f")"; sid="${b#shard_}"; sid="${sid%.lst}"; ntot=$((ntot+1))
    [ -f "${STATE_DIR}/shard_${sid}.cpu.done" ] && ncpu=$((ncpu+1))
    [ -f "${STATE_DIR}/shard_${sid}.gpu.done" ] && ngpu=$((ngpu+1))
done
echo "[finalize] shards: total=${ntot} cpu_done=${ncpu} gpu_done=${ngpu}"
if [ "$ntot" -eq 0 ]; then echo "ERROR: no shards (run r2_make_shards.py first)"; exit 1; fi
if { [ "$ncpu" -lt "$ntot" ] || [ "$ngpu" -lt "$ntot" ]; } && [ "$FORCE" -ne 1 ]; then
    echo "ERROR: not all shards done. Wait, or pass --force to finalize partial data."
    exit 1
fi

# ----- merge mp4 index (atomic) -------------------------------------------
MP4_ALL="${ROOT}/index/mp4_all.jsonl"
echo "[finalize] merging mp4 index -> ${MP4_ALL}"
cat "${MP4_IDX_DIR}"/shard_*.jsonl > "${MP4_ALL}.tmp"
mv -f "${MP4_ALL}.tmp" "${MP4_ALL}"
echo "    $(wc -l < "${MP4_ALL}") episodes"

# ----- merge parquet parts -------------------------------------------------
HAND_ALL="${ROOT}/hand_all.parquet"
LATENT_ALL="${ROOT}/latent_all.parquet"
python - "$HAND_DIR" "$HAND_ALL" "$LATENT_DIR" "$LATENT_ALL" <<'PY'
import sys, glob
import pyarrow as pa, pyarrow.parquet as pq

hand_dir, hand_out, lat_dir, lat_out = sys.argv[1:5]

def merge(pattern, out, label):
    files = sorted(glob.glob(pattern))
    files = [f for f in files if __import__("os").path.getsize(f) > 0]
    if not files:
        print(f"[finalize] WARNING: no {label} parquet parts ({pattern})")
        return
    tbls = [pq.read_table(f) for f in files]
    tbl = pa.concat_tables(tbls, promote_options="default")
    tmp = out + ".tmp"
    pq.write_table(tbl, tmp)
    __import__("os").replace(tmp, out)
    print(f"[finalize] {label}: {len(files)} parts -> {out} ({tbl.num_rows} rows)")

merge(f"{hand_dir}/*/shard_*.parquet", hand_out, "hand")
merge(f"{lat_dir}/shard_*.parquet", lat_out, "latent")
PY

# ----- convert to LeRobot (symlink to the shared mp4 store) -----------------
convert_one() {
    local latent_file="$1" out_root="$2" name="$3"
    [ -f "$latent_file" ] || { echo "[finalize] skip ${name}: no ${latent_file}"; return 0; }
    echo "[finalize] convert ${name} -> ${out_root}"
    python scripts/data/convert_30hz_manifest_to_lerobot.py \
        --index_jsonl "${MP4_ALL}" \
        --latent_file "${latent_file}" \
        --frame_source mp4 \
        --output_root "${out_root}" \
        --video_mode symlink \
        --resume \
        2>&1 | stdbuf -oL tr -d '\000'
}

convert_one "${HAND_ALL}"   "${LEROBOT_HAND}"   "hand"
convert_one "${LATENT_ALL}" "${LEROBOT_LATENT}" "latent"

# ----- GEAR metadata (in-place on each LeRobot dataset) ---------------------
# Final step before training; mirrors Step 5/6 of the hand/latent docs.
gear_one() {
    local root="$1" tag="$2" action_keys="$3" name="$4"
    [ -f "${root}/meta/info.json" ] || { echo "[finalize] skip gear ${name}: ${root} not built"; return 0; }
    echo "[finalize] gear ${name} -> ${root} (tag=${tag})"
    python scripts/data/convert_lerobot_to_gear.py \
        --dataset-path "${root}" \
        --embodiment-tag "${tag}" \
        --state-keys '{"proprio":[0,1]}' \
        --action-keys "${action_keys}" \
        --task-key annotation.task \
        --force true \
        2>&1 | stdbuf -oL tr -d '\000'
}

gear_one "${LEROBOT_HAND}"   hand_pretrain_worldengine  '{"hand_pose":[0,48]}' "hand"
gear_one "${LEROBOT_LATENT}" dream_pretrain_worldengine '{"latent":[0,32]}'    "latent"

echo "[finalize] done."
echo "  hand   -> ${LEROBOT_HAND}    (LeRobot + GEAR, tag=hand_pretrain_worldengine)"
echo "  latent -> ${LEROBOT_LATENT}  (LeRobot + GEAR, tag=dream_pretrain_worldengine)"
echo "  videos -> ${VIDEO_DIR} (keep; both datasets symlink here)"
