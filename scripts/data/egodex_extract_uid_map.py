#!/usr/bin/env python3
"""Extract episode_index -> source_episode_uid for an EgoDex LeRobot dataset.

Each episode parquet carries a constant `source_episode_uid` column such as
`extra/basic_pick_place/1033`, which locates the original recording at
`<egodex_root>/<uid>.mp4`. That mapping is the only link back to the source
videos (meta/ does not record it), so it must be read from the parquet data.

Handles both tar-packed shards (`data/chunk-NNN.tar`) and extracted trees
(`data/chunk-NNN/episode_MMMMMM.parquet`).

Usage:
  python egodex_extract_uid_map.py <dataset_root> -o uid_map.tsv [--jobs N]

Output: TSV of `episode_index<TAB>source_episode_uid`, sorted by index.
"""

from __future__ import annotations

import argparse
import io
import re
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyarrow.parquet as pq

EP_RE = re.compile(r"episode_(\d+)\.parquet$")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_root")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--jobs", type=int, default=24)
    return ap.parse_args()


def _uid_from_bytes(raw: bytes) -> str:
    table = pq.read_table(io.BytesIO(raw), columns=["source_episode_uid"])
    col = table.column("source_episode_uid")
    if len(col) == 0:
        raise ValueError("empty parquet")
    # Constant within an episode; first row is enough.
    return col[0].as_py()


def scan_tar(tar_path: str) -> tuple[str, list[tuple[int, str]], str]:
    out: list[tuple[int, str]] = []
    try:
        with tarfile.open(tar_path, "r|") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                mt = EP_RE.search(m.name)
                if not mt:
                    continue
                fh = tf.extractfile(m)
                if fh is None:
                    continue
                out.append((int(mt.group(1)), _uid_from_bytes(fh.read())))
    except Exception as e:  # noqa: BLE001
        return tar_path, out, f"{type(e).__name__}: {e}"
    return tar_path, out, ""


def scan_dir(chunk_dir: str) -> tuple[str, list[tuple[int, str]], str]:
    out: list[tuple[int, str]] = []
    try:
        for p in sorted(Path(chunk_dir).glob("episode_*.parquet")):
            mt = EP_RE.search(p.name)
            if not mt:
                continue
            out.append((int(mt.group(1)), _uid_from_bytes(p.read_bytes())))
    except Exception as e:  # noqa: BLE001
        return chunk_dir, out, f"{type(e).__name__}: {e}"
    return chunk_dir, out, ""


def main() -> None:
    args = parse_args()
    data = Path(args.dataset_root) / "data"

    tars = sorted(str(p) for p in data.glob("chunk-*.tar"))
    dirs = sorted(str(p) for p in data.glob("chunk-*") if p.is_dir())
    if tars:
        units, fn, kind = tars, scan_tar, "tar"
    else:
        units, fn, kind = dirs, scan_dir, "dir"
    print(f"scanning {len(units)} {kind} shards under {data}", flush=True)

    mapping: dict[int, str] = {}
    errors: list[str] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(fn, u) for u in units]
        for fut in as_completed(futs):
            unit, pairs, err = fut.result()
            done += 1
            if err:
                errors.append(f"{Path(unit).name}: {err}")
                print(f"  FAIL {Path(unit).name}: {err}", flush=True)
            for idx, uid in pairs:
                if idx in mapping and mapping[idx] != uid:
                    errors.append(f"conflicting uid for episode {idx}")
                mapping[idx] = uid
            if done % 25 == 0 or done == len(units):
                print(f"  {done}/{len(units)} shards, {len(mapping)} episodes", flush=True)

    with open(args.output, "w") as fh:
        for idx in sorted(mapping):
            fh.write(f"{idx}\t{mapping[idx]}\n")

    uniq = len(set(mapping.values()))
    print(f"episodes  : {len(mapping)}")
    print(f"unique uid: {uniq}")
    print(f"errors    : {len(errors)}")
    for e in errors[:10]:
        print(f"  ! {e}")
    if uniq != len(mapping):
        print("WARNING: uid is not one-to-one with episode_index")
    print(f"wrote {args.output}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
