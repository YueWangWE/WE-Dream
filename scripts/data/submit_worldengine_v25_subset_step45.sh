#!/usr/bin/env bash
# Step 4 (LeRobot) + Step 5 (GEAR) for one v25 subset, on one exclusive node.
#
#   sbatch scripts/data/submit_worldengine_v25_subset_step45.sh 3kh
#   sbatch scripts/data/submit_worldengine_v25_subset_step45.sh 8kh
#   sbatch scripts/data/submit_worldengine_v25_subset_step45.sh 18kh
#
# One subset per node, never several per node: even at the reduced batch below,
# Step 4's peak RSS is a few hundred GB on top of a 286 GB scan, and two of these
# sharing a node would swap or OOM.
#
# On --manifest_episode_batch. The doc's 5000 assumed --latent_file pointing at
# a directory of 160 shards, where every batch reopens all 160 files so small
# batches multiply that cost. We pass the single merged parquet instead, which
# takes a different code path -- _load_latent_table() streams the whole 307 GB
# file through iter_batches for EVERY batch, filtering at the Arrow level.
# Measured on a 2000-episode trial: 12 min per scan regardless of how much the
# batch keeps. That pushes toward large batches.
#
# The ceiling is memory, and 20000 was over it: all three subsets were OOM-killed
# at a 937 GB peak RSS. v25 averages ~9982 frames per episode, so 20000 episodes
# is ~200M retained rows, and to_pylist() turns each 32-dim latent into a Python
# list (~1 KB), before the DataFrame copy and the merge. Nodes report 2 TB but
# only ~1.75 TB is free, and the 286 GB scan plus 86 GB of writeback leaves the
# rest in page/dirty cache. 8000 keeps the peak near 400 GB.
#
# Step 5 is in the same job on purpose: it must re-run per subset (stats.json is
# content-dependent) and there is nothing to decide in between. `set -e` means a
# failed Step 4 never reaches it.
#
#SBATCH --job-name=we25_sub45
#SBATCH --partition=gpu
# Historical resource-allocation detail omitted.
# Neither step touches a GPU, but the scheduler rejects --exclusive on CPU-only
# jobs, and --exclusive is what reserves the node's 2 TB against a co-tenant.
#SBATCH --gres=gpu:1
#SBATCH --exclusive
# Historical resource-allocation detail omitted.
#SBATCH --time=72:00:00
#SBATCH --output=/mnt/cachefs/boqianli/slurm_logs/we25_sub45-%j.log

set -euo pipefail

TAG="${1:-}"
if [[ -z "${TAG}" ]]; then
  echo "usage: sbatch $0 <3kh|8kh|18kh>" >&2
  exit 2
fi

PROJ=/mnt/cachefs/boqianli/projects/psi-brain/code/DreamZero-private
PY=/mnt/cachefs/boqianli/miniforge3/envs/dreamzero/bin/python
SUBSET="data/worldengine_v25/index/subsets/subset_${TAG}.jsonl"
LATENT="data/worldengine_v25/manifests/dreamdojo_latent_actions.parquet"
OUT="data/we25_${TAG}_lerobot"
BATCH="${MANIFEST_EPISODE_BATCH:-8000}"
# --resume, not --overwrite: --overwrite rmtree's the output, throwing away every
# episode a previous attempt finished. Resume keys off parquet+video both
# existing per episode and drops any half-written pair, so re-running after a
# crash is safe. episode_idx comes from the index JSONL position (uid_to_idx), so
# it is identical across runs even though the batch size changed.
MODE="${STEP4_MODE:---resume}"

# GEAR spills one temp bin per latent dim to compute quantiles: ~500 GB for the
# 18kh subset. /tmp is 700 GB and shared, so pointing there could take the node
# down for everyone.
export TMPDIR=/mnt/cachefs/boqianli/tmp
mkdir -p "${TMPDIR}"

# Without this, stdout redirected to the Slurm log is block-buffered, so the
# per-batch progress lines only appear when the process exits -- a multi-hour
# run looks identical to a hung one.
export PYTHONUNBUFFERED=1

cd "${PROJ}"

echo "=============================================================="
echo " subset      ${TAG}"
echo " node        $(hostname)   $(nproc) cores   $(free -g | awk '/^Mem:/{print $2}') GB"
echo " episodes    $(wc -l < "${SUBSET}")"
echo " batch       ${BATCH}   mode ${MODE}"
echo " 已有        $(find "${OUT}/data" -name 'episode_*.parquet' 2>/dev/null | wc -l) 条 parquet"
echo " TMPDIR      ${TMPDIR}  ($(df -h "${TMPDIR}" | tail -1 | awk '{print $4}') free)"
echo " started     $(date '+%F %T')"
echo "=============================================================="

N_EXPECT=$(wc -l < "${SUBSET}")

echo
echo "### Step 4 — convert to LeRobot ($(date '+%T'))"
/usr/bin/time -v "${PY}" scripts/data/convert_30hz_manifest_to_lerobot.py \
  --index_jsonl  "${SUBSET}" \
  --latent_file  "${LATENT}" \
  --frame_source mp4 \
  --video_mode   symlink \
  --output_root  "${OUT}" \
  --video_key    front \
  --fps          30 \
  --state_dim    1 \
  --chunk_size   1000 \
  "${MODE}" \
  --manifest_episode_batch "${BATCH}"

echo
echo "### Step 4 gate — 数量断言 ($(date '+%T'))"
# The inner join drops index rows that have no latent, silently and with exit 0,
# leaving a hole in the numbering. The dataloader indexes its per-trajectory
# arrays positionally by episode_index, so a hole is a crash at startup rather
# than a warning. Fail here instead.
"${PY}" - "${OUT}" "${N_EXPECT}" <<'PYGATE'
import json, sys
from pathlib import Path

out, expect = Path(sys.argv[1]), int(sys.argv[2])
info = json.loads((out / "meta/info.json").read_text())
files = sorted(out.glob("data/chunk-*/episode_*.parquet"))
idxs = sorted(int(p.stem.split("_")[1]) for p in files)
vids = sorted(out.glob("videos/chunk-*/*/episode_*.mp4"))
vidx = sorted(int(p.stem.split("_")[1]) for p in vids)

bad = []
if info["total_episodes"] != expect:
    bad.append(f"info.total_episodes={info['total_episodes']} != subset 行数 {expect}")
if len(files) != expect:
    bad.append(f"磁盘 parquet {len(files)} != {expect}")
if idxs != list(range(expect)):
    miss = set(range(expect)) - set(idxs)
    bad.append(f"episode_index 不连续，缺 {len(miss)} 个，例 {sorted(miss)[:5]}")
if vidx != idxs:
    bad.append(f"视频编号与 parquet 不一致（视频 {len(vidx)}，parquet {len(idxs)}）")

print(f"  total_episodes {info['total_episodes']:,}   total_frames {info['total_frames']:,}")
print(f"  parquet {len(files):,}   视频 {len(vids):,}   splits {info['splits']}")
if bad:
    print("  [FAIL] " + "\n  [FAIL] ".join(bad))
    sys.exit(1)
print("  [PASS] 数量、编号连续性、视频对应 全部通过")
PYGATE

echo
echo "### Step 5 — GEAR ($(date '+%T'))"
/usr/bin/time -v "${PY}" scripts/data/convert_lerobot_to_gear.py \
  --dataset-path   "${OUT}" \
  --embodiment-tag dream_pretrain_worldengine \
  --state-keys     '{"proprio":[0,1]}' \
  --action-keys    '{"latent":[0,32]}' \
  --task-key       annotation.task \
  --force true

echo
echo "### reconcile — 用实际文件校正 info.json ($(date '+%T'))"
# A --resume run leaves info.json's total_frames too high: the fast-skip branch
# accumulates the pre-join manifest count N, while the write path uses the
# post-join N-1 (LAM yields N-1 latents from N frames). Nothing downstream reads
# total_frames -- not the dataloader, not verify_dataset_ready, not the Step 6
# consistency check -- but it does land in the delivery report, so make it true.
# Recomputes from episodes.jsonl, which GEAR just rebuilt from actual parquet
# row counts. Idempotent, and splits is train-only either way (train_ratio=1.0).
"${PY}" scripts/data/reconcile_lerobot_info.py --root "${OUT}" --video_key front

echo
echo "### Step 5 gate — meta 完整性 ($(date '+%T'))"
"${PY}" - "${OUT}" "${N_EXPECT}" <<'PYGATE2'
import json, sys
from pathlib import Path

out, expect = Path(sys.argv[1]), int(sys.argv[2])
bad = []
for f in ("info.json", "stats.json", "episodes.jsonl", "tasks.jsonl",
          "modality.json", "embodiment.json"):
    if not (out / "meta" / f).exists():
        bad.append(f"缺 meta/{f}")

ep = out / "meta/episodes.jsonl"
if ep.exists():
    rows = [json.loads(l) for l in ep.open() if l.strip()]
    idxs = sorted(int(r["episode_index"]) for r in rows)
    if idxs != list(range(expect)):
        bad.append(f"episodes.jsonl 编号不是 0..{expect-1}（{len(rows)} 行）")
    print(f"  episodes.jsonl {len(rows):,} 行，编号 0..{idxs[-1] if idxs else -1}")

st = out / "meta/stats.json"
if st.exists():
    s = json.loads(st.read_text())
    print(f"  stats.json 键: {sorted(s)[:6]}")
    for k in ("action", "observation.state"):
        if k not in s:
            bad.append(f"stats.json 缺 {k}")
    a = s.get("action", {})
    if a and "q99" in a and len(a["q99"]) != 32:
        bad.append(f"stats.action.q99 维度 {len(a['q99'])} != 32")
    elif a and "q99" in a:
        print(f"  stats.action.q99 维度 32 ✓")

if bad:
    print("  [FAIL] " + "\n  [FAIL] ".join(bad))
    sys.exit(1)
print("  [PASS] GEAR meta 齐全，编号与维度正确")
PYGATE2

echo
echo "### 最终门禁 — verify_dataset_ready.py ($(date '+%T'))"
"${PY}" scripts/data/verify_dataset_ready.py "${OUT}"

echo
echo "=============================================================="
echo " ${TAG} 完成  $(date '+%F %T')"
echo " 产物 ${PROJ}/${OUT}"
echo " 下一步 Step 6:"
echo "   python scripts/data/finalize_delivery_new.py \\"
echo "     --dataset-path ${OUT} \\"
echo "     --index-dir data/worldengine_v25/index --strict"
echo "=============================================================="
