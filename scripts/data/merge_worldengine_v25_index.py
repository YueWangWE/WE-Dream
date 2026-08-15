#!/usr/bin/env python3
"""Merge the per-batch mp4 indexes from Step 2 into the single file Step 3/4 read.

The streaming pipeline writes one index per (node, batch) -- 1,018 files for the
full run -- but the LAM extractor and the LeRobot converter each want one JSONL.
Concatenating by hand is a trap: a batch that was retried, or a run that was
resubmitted with a different node count, leaves duplicate rows behind. Two rows
with the same ``episode_uid`` would make the converter emit two episodes backed
by the same mp4, which nothing downstream flags.

So this de-duplicates on ``episode_uid`` and refuses to emit anything if the
duplicates actually disagree about where the video lives.

Usage:
  python merge_worldengine_v25_index.py \
    --index_dir  .../worldengine-v25-work/index \
    --output     data/worldengine_v25/index/mp4_index.jsonl \
    --manifest   data/worldengine_v25/index/segments_manifest.jsonl   # optional
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index_dir", required=True,
                   help="Directory holding node*_batch*_mp4_index.jsonl.")
    p.add_argument("--output", required=True)
    p.add_argument("--manifest", default="",
                   help="Step 1 manifest. If given, reports coverage against it.")
    p.add_argument("--check_files", action="store_true",
                   help="stat() every mp4. Correct but slow over 235k files.")
    p.add_argument("--report_json", default="",
                   help="Default: <output stem>_summary.json (the name Step 6 globs).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    idx_dir = Path(args.index_dir)
    parts = sorted(idx_dir.glob("node*_batch*_mp4_index.jsonl"))
    if not parts:
        raise SystemExit(f"FATAL: no node*_batch*_mp4_index.jsonl under {idx_dir}")

    rows: dict[str, dict] = {}
    n_lines = 0
    conflicts: list[str] = []
    for f in parts:
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                n_lines += 1
                r = json.loads(line)
                uid = r["episode_uid"]
                prev = rows.get(uid)
                if prev is None:
                    rows[uid] = r
                elif (prev["mp4_path"], prev["num_frames"]) != (r["mp4_path"], r["num_frames"]):
                    # Same segment, two different videos: a real problem, not a
                    # harmless retry. Never silently pick one.
                    conflicts.append(uid)

    print(f"[merge] {len(parts):,} 个分批索引 · {n_lines:,} 行 → "
          f"{len(rows):,} 个唯一 episode（去重 {n_lines - len(rows):,}）")

    if conflicts:
        print(f"\nFATAL: {len(conflicts)} 个 episode_uid 对应不同的 mp4/帧数，例如:")
        for uid in conflicts[:5]:
            print(f"  {uid}")
        raise SystemExit(1)

    missing: list[str] = []
    if args.check_files:
        for uid, r in rows.items():
            p = Path(r["mp4_path"])
            if not (p.exists() and p.stat().st_size > 0):
                missing.append(uid)
        print(f"[merge] mp4 落盘检查: 缺 {len(missing):,}")

    coverage = {}
    if args.manifest:
        want = {json.loads(l)["episode_uid"]
                for l in Path(args.manifest).open(encoding="utf-8") if l.strip()}
        got = set(rows)
        coverage = {"manifest": len(want), "indexed": len(got),
                    "missing": len(want - got), "extra": len(got - want)}
        pct = len(got & want) / len(want) if want else 0
        print(f"[merge] 对照 Step 1 清单: {len(got & want):,}/{len(want):,} = {pct:.2%}"
              f" · 清单中未产出 {len(want - got):,} · 索引中多出 {len(got - want):,}")
        if got - want:
            print("  ⚠ 多出的 episode 不在清单里，通常是换过筛选参数后的残留")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        # Sort for reproducibility; Step 3.6 shuffles before Step 4 anyway.
        for uid in sorted(rows):
            fh.write(json.dumps(rows[uid], ensure_ascii=False) + "\n")
    tmp.replace(out)
    print(f"\nmerged -> {out}")

    fps = Counter(round(r.get("native_fps", 0)) for r in rows.values())
    frames = sum(r["num_frames"] for r in rows.values())
    print(f"  {len(rows):,} 段 · {frames/1e9:.2f}e9 帧 · 原生帧率分布 {dict(fps)}")

    rp = Path(args.report_json) if args.report_json else out.with_name(
        out.stem + "_summary.json")
    rp.write_text(json.dumps(
        {"passed": not conflicts and not missing,
         "parts": len(parts), "lines": n_lines, "episodes": len(rows),
         "duplicates_dropped": n_lines - len(rows),
         "conflicts": len(conflicts), "missing_mp4": len(missing),
         "total_frames": frames, "native_fps": {str(k): v for k, v in fps.items()},
         "coverage": coverage}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"report -> {rp}")
    sys.exit(1 if (conflicts or missing) else 0)


if __name__ == "__main__":
    main()
