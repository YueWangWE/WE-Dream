#!/usr/bin/env python3
"""Check that a LeRobot dataset directory is ready for the training dataloader.

This is the last gate before training: it re-derives every path the dataloader
will ask for from `meta/info.json` + `meta/modality.json` and confirms it exists.
Beyond plain presence it enforces the two implicit contracts that make the
dataloader abort mid-run rather than at startup:

  * `episode_index` must be contiguous 0..N-1, because the dataloader indexes
    its per-trajectory arrays positionally.
  * each episode parquet must have exactly as many rows as `episodes.jsonl`
    claims (sampled, since reading every parquet costs hours).

Usage:
  python verify_dataset_ready.py <dataset_root> [--sample N] [--jobs N]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REQUIRED_META = [
    "info.json",
    "modality.json",
    "episodes.jsonl",
    "tasks.jsonl",
    "stats.json",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("dataset_root")
    p.add_argument("--sample", type=int, default=200, help="Parquet rows to spot-check.")
    p.add_argument("--jobs", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:  # noqa: PLR0912, PLR0915 - a linear checklist reads better flat
    args = parse_args()
    root = Path(args.dataset_root)
    problems: list[str] = []

    print(f"dataset: {root}")

    for sub in ("data", "meta", "videos"):
        if not (root / sub).is_dir():
            print(f"  FATAL missing top-level {sub}/ -- is the nesting layer stripped?")
            sys.exit(1)

    missing_meta = [m for m in REQUIRED_META if not (root / "meta" / m).is_file()]
    if missing_meta:
        problems.append(f"meta files absent: {missing_meta}")
    print(f"  meta files       : {len(REQUIRED_META) - len(missing_meta)}/{len(REQUIRED_META)}")

    info = json.loads((root / "meta/info.json").read_text())
    modality = json.loads((root / "meta/modality.json").read_text())
    chunk_size = info["chunks_size"]
    data_tpl = info["data_path"]
    video_tpl = info["video_path"]

    video_keys = [
        spec.get("original_key") or name for name, spec in modality.get("video", {}).items()
    ]
    if not video_keys:
        problems.append("modality.json declares no video keys")
    action_dims = {n: s["end"] - s["start"] for n, s in modality.get("action", {}).items()}
    print(f"  video keys       : {video_keys}")
    print(f"  action dims      : {action_dims}")

    # Leftover archives mean unpacking never finished. Shards only ever sit at
    # the top of data/ and videos/, so avoid walking the whole tree.
    stray = sorted(
        p.name for sub in ("data", "videos") for p in (root / sub).glob("chunk-*.tar")
    )
    if stray:
        problems.append(f"{len(stray)} tar shards still present, e.g. {stray[:3]}")
    print(f"  leftover tars    : {len(stray)}")

    episodes = [json.loads(line) for line in (root / "meta/episodes.jsonl").open()]
    idxs = [e["episode_index"] for e in episodes]
    lengths = {e["episode_index"]: e["length"] for e in episodes}
    n = len(idxs)
    print(f"  episodes.jsonl   : {n}")

    if info.get("total_episodes") != n:
        problems.append(f"info.total_episodes={info.get('total_episodes')} != jsonl rows {n}")
    if sorted(idxs) != list(range(n)):
        lo, hi, uniq = min(idxs), max(idxs), len(set(idxs))
        problems.append(
            f"episode_index not contiguous 0..{n - 1} (min={lo} max={hi} unique={uniq}); "
            "the dataloader indexes trajectory arrays positionally and will crash"
        )

    def probe(ep: int) -> list[str]:
        bad = []
        q = root / data_tpl.format(episode_chunk=ep // chunk_size, episode_index=ep)
        if not q.is_file():
            bad.append(f"missing parquet ep={ep}")
        for vk in video_keys:
            v = root / video_tpl.format(
                episode_chunk=ep // chunk_size, episode_index=ep, video_key=vk
            )
            # Follows symlinks on purpose: a dangling link must count as missing.
            if not v.is_file():
                bad.append(f"missing video ep={ep} key={vk}")
        return bad

    missing: list[str] = []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(probe, ep) for ep in idxs]
        for done, fut in enumerate(as_completed(futs), 1):
            missing.extend(fut.result())
            if done % 50000 == 0:
                print(f"    probed {done}/{n} episodes", flush=True)
    print(f"  file presence    : {n - len({m.split('ep=')[1].split()[0] for m in missing})}"
          f"/{n} episodes complete")
    if missing:
        problems.append(f"{len(missing)} missing files, e.g. {missing[:3]}")

    # Row-count mismatch triggers an assert deep inside training, so spot-check it.
    if args.sample > 0 and not missing:
        try:
            import pyarrow.parquet as pq

            random.seed(args.seed)
            picks = random.sample(idxs, min(args.sample, n))

            def rows(ep: int) -> tuple[int, int, int]:
                q = root / data_tpl.format(episode_chunk=ep // chunk_size, episode_index=ep)
                return ep, pq.ParquetFile(q).metadata.num_rows, lengths[ep]

            bad_rows = []
            with ThreadPoolExecutor(max_workers=args.jobs) as ex:
                for fut in as_completed([ex.submit(rows, e) for e in picks]):
                    ep, got, want = fut.result()
                    if got != want:
                        bad_rows.append(f"ep={ep} parquet_rows={got} jsonl_length={want}")
            print(f"  parquet rows     : {len(picks)} sampled, {len(bad_rows)} mismatched")
            if bad_rows:
                problems.append(f"row-count mismatch, e.g. {bad_rows[:3]}")
        except ImportError:
            print("  parquet rows     : skipped (pyarrow unavailable)")

    print()
    if problems:
        print(f"NOT READY -- {len(problems)} problem(s):")
        for p in problems:
            print(f"  ! {p}")
        sys.exit(1)
    print(f"READY -- {n} episodes, all data/video present, indices contiguous")


if __name__ == "__main__":
    main()
