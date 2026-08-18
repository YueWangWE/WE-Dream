#!/usr/bin/env python3
"""Progress and health of a LAM extraction shard set, for stopping mid-run.

Step 3 splits episodes across NUM_SHARDS by md5(episode_uid), and each shard
writes one part file per finished episode into shard_<id>_parts/. That layout is
what makes the run resumable, and it is also what has to be carried to another
machine: until a shard finishes, shard_<id>.parquet does not exist yet and the
completed work lives only in parts/.

Use before backing up a partial run:

    python scripts/data/lam_shard_status.py \\
        --shard_dir   data/worldengine_v25/manifests/lam_shards \\
        --index_jsonl data/worldengine_v25/index/mp4_index.jsonl \\
        --num_shards  144

Counting part files is enough for progress because a part is written once per
episode at its boundary. Pass --check_parts to also open every part's footer,
which finds the truncated one a kill leaves behind (harmless -- Step 3 redoes
that episode on resume -- but worth knowing about before a migration).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def shard_of(uid: str, num_shards: int) -> int:
    return int(hashlib.md5(uid.encode()).hexdigest(), 16) % num_shards


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shard_dir", required=True)
    p.add_argument("--index_jsonl", required=True)
    p.add_argument("--num_shards", type=int, required=True)
    p.add_argument("--min_frames", type=int, default=50,
                   help="must match Step 3's --min_frames, or expected counts drift")
    p.add_argument("--check_parts", action="store_true",
                   help="open each part file to find truncated ones (slower)")
    p.add_argument("--exact", action="store_true",
                   help="read episode_uid from parts instead of counting files")
    p.add_argument("--report_json", default=None)
    args = p.parse_args()

    sd = Path(args.shard_dir)
    idx = Path(args.index_jsonl)
    if not idx.is_file():
        print(f"ERROR: no index: {idx}", file=sys.stderr)
        return 1

    # Expected episodes per shard, applying the same filters Step 3 applies.
    expect = [0] * args.num_shards
    n_total = 0
    with idx.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("error") or not r.get("mp4_exists", False):
                continue
            n = int(r.get("num_frames", -1))
            if n <= 0 or n < args.min_frames:
                continue
            expect[shard_of(str(r["episode_uid"]), args.num_shards)] += 1
            n_total += 1
    print(f"[index] {n_total:,} eligible episodes over {args.num_shards} shards "
          f"(expect {min(expect):,}~{max(expect):,} each)")

    if not sd.is_dir():
        print(f"[shards] {sd} does not exist yet -- nothing has run.")
        return 0

    rows = []
    truncated_total = 0
    for sid in range(args.num_shards):
        parts_dir = sd / f"shard_{sid}_parts"
        final = sd / f"shard_{sid}.parquet"
        part_files = sorted(parts_dir.glob("part_*.parquet")) if parts_dir.is_dir() else []
        done = len(part_files)
        truncated = []

        if args.exact or args.check_parts:
            import pyarrow.parquet as pq
            uids: set[str] = set()
            for pf in part_files:
                try:
                    if args.exact:
                        t = pq.read_table(pf, columns=["episode_uid"])
                        uids.update(t.column("episode_uid").to_pylist())
                    else:
                        pq.ParquetFile(pf)  # footer only
                except Exception:  # noqa: BLE001
                    truncated.append(pf.name)
            if args.exact:
                done = len(uids)
        truncated_total += len(truncated)

        rows.append({
            "shard": sid, "expected": expect[sid], "done": done,
            "parts": len(part_files), "truncated": truncated,
            "merged": final.is_file(),
            "merged_bytes": final.stat().st_size if final.is_file() else 0,
        })

    done_sum = sum(r["done"] for r in rows)
    merged_n = sum(1 for r in rows if r["merged"])
    complete = [r for r in rows if r["done"] >= r["expected"] and r["expected"] > 0]
    untouched = [r for r in rows if r["done"] == 0]

    print(f"[progress] {done_sum:,} / {n_total:,} episodes "
          f"({100.0 * done_sum / max(n_total, 1):.1f}%)")
    print(f"[shards] {len(complete)} 全部跑完 · {len(rows) - len(complete) - len(untouched)} "
          f"进行中 · {len(untouched)} 未开始 · {merged_n} 已合并出 shard_N.parquet")
    if truncated_total:
        print(f"[parts] {truncated_total} 个截断的 part（中断残留，Step 3 会重做对应 "
              f"episode；提交脚本已带 --drop_corrupt_parts）")
        for r in rows:
            for name in r["truncated"][:2]:
                print(f"    shard_{r['shard']}_parts/{name}")

    lag = sorted((r for r in rows if r["expected"]), key=lambda r: r["done"] / r["expected"])
    print("\n  最慢 5 个 shard:")
    for r in lag[:5]:
        pct = 100.0 * r["done"] / r["expected"]
        print(f"    shard_{r['shard']:<4} {r['done']:>6,} / {r['expected']:>6,} "
              f"({pct:5.1f}%){'  已合并' if r['merged'] else ''}")

    if done_sum < n_total:
        print("\n  停下来换机器的话，这些必须一起带走：")
        print(f"    {sd}/shard_*_parts/    ← 已完成的工作只在这里（未合并的 shard 没有 .parquet）")
        print(f"    {sd}/shard_*.parquet   ← 已收工的 shard")
        print(f"    {idx}")
        print(f"  新机器上 NUM_SHARDS 必须仍是 {args.num_shards}，否则 episode 重新洗牌、"
              f"已完成的全部作废。")

    if args.report_json:
        Path(args.report_json).write_text(json.dumps({
            "num_shards": args.num_shards, "episodes_total": n_total,
            "episodes_done": done_sum, "shards_complete": len(complete),
            "shards_merged": merged_n, "parts_truncated": truncated_total,
            "shards": rows,
        }, indent=2) + "\n", encoding="utf-8")
        print(f"\n[report] {args.report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
