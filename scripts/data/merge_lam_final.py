#!/usr/bin/env python3
"""Merge the full LAM latent set after a redistribute run.

Sources, in priority order (an episode is taken from the first source it
appears in; later duplicates are dropped at episode granularity):

  1. shard_<n>.parquet            -- the shards that finished normally
  2. shard_<n>_parts/part_*.parquet  -- killed shards' completed episodes
  3. redist_shards/redist_<k>.parquet (or redist_<k>_parts/) -- rebalanced backlog

Output: a single parquet consumable by convert_30hz_manifest_to_lerobot.py.
Writing is streamed (one file/table at a time) to bound memory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow as pa  # type: ignore
import pyarrow.compute as pc  # type: ignore
import pyarrow.parquet as pq  # type: ignore


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Merge done shards + killed shards' parts + redistribution output.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--shard_dir",
        default="data/egoverse/manifests/lam_shards_30hz_24",
        help="Directory with shard_<n>.parquet, shard_<n>_parts/, redist_shards/.",
    )
    p.add_argument(
        "--output_parquet",
        default="data/egoverse/manifests/dreamdojo_latent_actions.parquet",
        help="Merged output parquet.",
    )
    p.add_argument("--num_shards", type=int, default=24)
    p.add_argument("--total_workers", type=int, default=24)
    return p.parse_args()


def _iter_source_files(shard_dir: Path, num_shards: int, total_workers: int):
    """Yield (label, parquet_path) for every source file, in priority order."""
    # 1 + 2: each shard either has a final parquet or a parts dir.
    for n in range(num_shards):
        final_pq = shard_dir / f"shard_{n}.parquet"
        parts_dir = shard_dir / f"shard_{n}_parts"
        if final_pq.exists():
            yield f"shard_{n}", final_pq
        elif parts_dir.exists():
            for pf in sorted(parts_dir.glob("part_*.parquet")):
                yield f"shard_{n}_parts", pf
    # 3: redistribution outputs.
    redist_dir = shard_dir / "redist_shards"
    if redist_dir.exists():
        for k in range(total_workers):
            final_pq = redist_dir / f"redist_{k}.parquet"
            parts_dir = redist_dir / f"redist_{k}_parts"
            if final_pq.exists():
                yield f"redist_{k}", final_pq
            elif parts_dir.exists():
                for pf in sorted(parts_dir.glob("part_*.parquet")):
                    yield f"redist_{k}_parts", pf


def main() -> None:
    args = parse_args()
    shard_dir = Path(args.shard_dir)
    out_pq = Path(args.output_parquet)
    out_pq.parent.mkdir(parents=True, exist_ok=True)

    files = list(_iter_source_files(shard_dir, args.num_shards, args.total_workers))
    if not files:
        raise SystemExit(f"No source parquet files found under {shard_dir}")

    print(f"[merge] {len(files)} source files")
    seen_eps: set[str] = set()
    writer: pq.ParquetWriter | None = None
    total_rows = 0
    total_eps = 0
    dropped_dup_eps = 0

    for i, (label, pf) in enumerate(files):
        table = pq.read_table(pf)
        uids = table.column("episode_uid")
        file_eps = set(uids.to_pylist())
        dup = file_eps & seen_eps
        if dup:
            # Keep only rows whose episode_uid was not already written.
            mask = pc.invert(pc.is_in(uids, value_set=pa.array(sorted(dup))))
            table = table.filter(mask)
            dropped_dup_eps += len(dup)
            file_eps -= dup
        if table.num_rows == 0:
            continue
        if writer is None:
            writer = pq.ParquetWriter(str(out_pq), table.schema)
        writer.write_table(table)
        seen_eps |= file_eps
        total_rows += table.num_rows
        total_eps += len(file_eps)
        if (i + 1) % 500 == 0 or i + 1 == len(files):
            print(
                f"  [{i + 1}/{len(files)}] {label}  "
                f"episodes={total_eps:,}  rows={total_rows:,}",
                flush=True,
            )

    if writer is not None:
        writer.close()

    print("[merge] done")
    print(f"  episodes:        {total_eps:,}")
    print(f"  rows:            {total_rows:,}")
    print(f"  dup_eps_dropped: {dropped_dup_eps}")
    print(f"  output:          {out_pq}")


if __name__ == "__main__":
    main()
