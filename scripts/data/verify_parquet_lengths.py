#!/usr/bin/env python3
"""Check every episode parquet's row count against meta/episodes.jsonl.

The dataloader asserts `len(traj_data) == trajectory_length` while caching a
shard, so any disagreement between a parquet and the length declared in
episodes.jsonl aborts training rather than degrading it. Row counts come from the
parquet footer, so a full sweep is cheap -- no column data is read.

Also flags episodes whose parquet is missing entirely.

Usage:
  python verify_parquet_lengths.py <dataset_root> [<dataset_root> ...] [--jobs N]
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--report", default=None)
    return ap.parse_args()


def rows_of(batch: list[tuple[int, str, int]]) -> list[tuple[int, int, int, str]]:
    """Read footer row counts for a batch of parquet files."""
    import pyarrow.parquet as pq

    out = []
    for ep, path, want in batch:
        try:
            out.append((ep, pq.ParquetFile(path).metadata.num_rows, want, ""))
        except Exception as e:  # noqa: BLE001
            out.append((ep, -1, want, f"{type(e).__name__}: {e}"))
    return out


def main() -> None:
    args = parse_args()
    all_problems: list[str] = []

    for rs in args.roots:
        root = Path(rs)
        info = json.loads((root / "meta/info.json").read_text())
        ch = info["chunks_size"]
        tpl = info["data_path"]

        expected: list[tuple[int, str, int]] = []
        missing: list[int] = []
        with (root / "meta/episodes.jsonl").open() as fh:
            for line in fh:
                d = json.loads(line)
                ep = d["episode_index"]
                p = root / tpl.format(episode_chunk=ep // ch, episode_index=ep)
                if p.is_file():
                    expected.append((ep, str(p), d["length"]))
                else:
                    missing.append(ep)

        print(f"\n########## {root.name} ##########")
        print(f"episodes    : {len(expected) + len(missing)}")
        print(f"parquet missing: {len(missing)}")

        # Batch so each worker amortises process overhead over many small reads.
        batches = [expected[i : i + 200] for i in range(0, len(expected), 200)]
        bad: list[str] = []
        errs: list[str] = []
        total_rows = 0
        done = 0
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futs = [ex.submit(rows_of, b) for b in batches]
            for fut in as_completed(futs):
                for ep, rows, want, err in fut.result():
                    if err:
                        errs.append(f"{root.name} episode {ep}: {err}")
                    elif rows != want:
                        bad.append(f"{root.name} episode {ep}: parquet {rows} rows != declared {want}")
                    else:
                        total_rows += rows
                done += 1
                if done % 200 == 0 or done == len(batches):
                    print(f"  {done}/{len(batches)} batches, {len(bad)} mismatched", flush=True)

        print(f"rows total  : {total_rows:,}")
        print(f"mismatched  : {len(bad)}")
        print(f"errors      : {len(errs)}")
        for x in (bad + errs)[:10]:
            print(f"  ! {x}")
        all_problems.extend(bad + errs + [f"{root.name}: missing parquet for episode {m}" for m in missing])

    print(f"\nTOTAL PROBLEMS: {len(all_problems)}")
    if args.report and all_problems:
        Path(args.report).write_text("\n".join(all_problems) + "\n")
        print(f"report -> {args.report}")
    sys.exit(1 if all_problems else 0)


if __name__ == "__main__":
    main()
