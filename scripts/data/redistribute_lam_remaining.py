#!/usr/bin/env python3
"""Rebalance the unfinished LAM-extraction shards across all GPUs.

After the bulk of the static shards finish, a few stragglers (e.g. shards
16/17/18/20/22/23) still hold a large backlog because their hash-assigned
episodes happen to be long.  This script:

  1. Replays the exact episode filter used by extract_dreamdojo_latent_actions.py
     (`_iter_episodes`) to recover every episode_uid assigned to the unfinished
     shards (md5(uid) %% num_shards).
  2. Subtracts the episodes already completed (one part_*.parquet == one episode
     in each shard's *_parts dir, plus a merged final parquet if present).
  3. Pools the remaining episodes and splits them into `total_workers` even
     lists, written as redist_lists/list_<k>.txt.

Each worker then runs extract_dreamdojo_latent_actions.py with
`--episode_list redist_lists/list_<k>.txt`, writing redist_shards/redist_<k>.parquet.
No shard owns another shard's parts dir, so there is no write contention.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pool unfinished LAM shards' remaining episodes and split evenly.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--index_jsonl", required=True, help="Same index JSONL used for extraction.")
    p.add_argument(
        "--shard_dir",
        required=True,
        help="Directory holding shard_<n>.parquet and shard_<n>_parts/.",
    )
    p.add_argument("--num_shards", type=int, default=24, help="num_shards used by the original run.")
    p.add_argument(
        "--incomplete_shards",
        default="16,17,18,20,22,23",
        help="Comma-separated shard ids that were killed before finishing.",
    )
    p.add_argument(
        "--total_workers",
        type=int,
        default=24,
        help="Number of redistribution workers (GPUs) to split the backlog across.",
    )
    p.add_argument(
        "--frame_source",
        choices=["mp4", "egoverse_zarr"],
        default="egoverse_zarr",
    )
    p.add_argument(
        "--min_frames",
        type=int,
        default=50,
        help="Must match the extraction run's --min_frames (default 50).",
    )
    p.add_argument(
        "--out_dir",
        default=None,
        help="Where to write list files. Default: <shard_dir>/redist_lists",
    )
    return p.parse_args()


def _md5_shard(ep: str, num_shards: int) -> int:
    return int(hashlib.md5(ep.encode()).hexdigest(), 16) % num_shards


def _assigned_episodes(
    index_jsonl: Path,
    frame_source: str,
    min_frames: int,
    num_shards: int,
    target_shards: set[int],
) -> dict[int, list[str]]:
    """Episodes assigned to each target shard, in index file order."""
    by_shard: dict[int, list[str]] = {s: [] for s in target_shards}
    with index_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error"):
                continue
            n = int(rec.get("num_frames", -1))
            if n <= 0 or n < min_frames:
                continue
            if frame_source == "mp4" and not rec.get("mp4_exists", False):
                continue
            if frame_source == "egoverse_zarr" and not rec.get("has_front_camera", False):
                continue
            ep_uid = str(rec["episode_uid"])
            s = _md5_shard(ep_uid, num_shards)
            if s in target_shards:
                by_shard[s].append(ep_uid)
    return by_shard


def _done_episodes(shard_dir: Path, shard_id: int) -> set[str]:
    """episode_uids already extracted for a shard (parts dir + final parquet)."""
    import pyarrow.dataset as ds  # type: ignore
    import pyarrow.parquet as pq  # type: ignore

    done: set[str] = set()
    parts_dir = shard_dir / f"shard_{shard_id}_parts"
    if parts_dir.exists() and any(parts_dir.glob("part_*.parquet")):
        table = ds.dataset(str(parts_dir), format="parquet").to_table(columns=["episode_uid"])
        done.update(table.column("episode_uid").to_pylist())
    final_pq = shard_dir / f"shard_{shard_id}.parquet"
    if final_pq.exists():
        t = pq.read_table(final_pq, columns=["episode_uid"])
        done.update(t.column("episode_uid").to_pylist())
    return done


def _redist_done_episodes(shard_dir: Path) -> set[str]:
    """episode_uids a previous redistribute round already extracted.

    _done_episodes only reads shard_<n>_parts/, where the original static-shard
    run wrote. Work done by an earlier redistribute round lives in
    redist_shards/ instead, and is invisible there -- so re-running this script
    to change the worker count (e.g. when nodes are added mid-run) would hand
    that work out a second time.
    """
    import pyarrow.dataset as ds  # type: ignore
    import pyarrow.parquet as pq  # type: ignore

    done: set[str] = set()
    redist_dir = shard_dir / "redist_shards"
    if not redist_dir.is_dir():
        return done
    for parts_dir in sorted(redist_dir.glob("redist_*_parts")):
        if any(parts_dir.glob("part_*.parquet")):
            table = ds.dataset(str(parts_dir), format="parquet").to_table(
                columns=["episode_uid"]
            )
            done.update(table.column("episode_uid").to_pylist())
    for final_pq in sorted(redist_dir.glob("redist_*.parquet")):
        t = pq.read_table(final_pq, columns=["episode_uid"])
        done.update(t.column("episode_uid").to_pylist())
    return done


def main() -> None:
    args = parse_args()
    index_jsonl = Path(args.index_jsonl)
    shard_dir = Path(args.shard_dir)
    out_dir = Path(args.out_dir) if args.out_dir else shard_dir / "redist_lists"
    target_shards = {int(x) for x in args.incomplete_shards.split(",") if x.strip() != ""}

    print(f"[redistribute] index:      {index_jsonl}")
    print(f"[redistribute] shard_dir:  {shard_dir}")
    print(f"[redistribute] num_shards: {args.num_shards}")
    print(f"[redistribute] incomplete: {sorted(target_shards)}")
    print(f"[redistribute] workers:    {args.total_workers}")
    print("")

    assigned = _assigned_episodes(
        index_jsonl, args.frame_source, args.min_frames, args.num_shards, target_shards
    )

    redist_done = _redist_done_episodes(shard_dir)
    if redist_done:
        print(f"[redistribute] earlier redistribute round already did "
              f"{len(redist_done):,} episodes; excluding them")
        print("")

    pool: list[str] = []
    seen: set[str] = set()
    for s in sorted(target_shards):
        done = _done_episodes(shard_dir, s) | redist_done
        a = assigned[s]
        remaining = [e for e in a if e not in done]
        print(
            f"  shard{s}: assigned={len(a)}  done={len(done & set(a))}  "
            f"remaining={len(remaining)}"
        )
        for e in remaining:
            if e not in seen:
                seen.add(e)
                pool.append(e)

    print("")
    print(f"[redistribute] total remaining episodes: {len(pool)}")
    if not pool:
        print("[redistribute] nothing to redistribute; all done.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    # Round-robin split keeps long/short episodes evenly mixed across workers.
    buckets: list[list[str]] = [[] for _ in range(args.total_workers)]
    for i, ep in enumerate(pool):
        buckets[i % args.total_workers].append(ep)

    for k, b in enumerate(buckets):
        lp = out_dir / f"list_{k}.txt"
        lp.write_text("\n".join(b) + ("\n" if b else ""), encoding="utf-8")
    sizes = [len(b) for b in buckets]
    print(f"[redistribute] wrote {args.total_workers} lists to {out_dir}")
    print(f"[redistribute] per-worker episodes: min={min(sizes)} max={max(sizes)}")
    print("")
    print("Next: run scripts/data/submit_lam_redistribute_multinode.sh <node_id> on each node.")


if __name__ == "__main__":
    main()
