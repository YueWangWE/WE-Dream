#!/usr/bin/env python3
"""List the WorldEngine R2 delivery bucket once and split it into fixed-size
shards for the streaming pull -> process -> delete pipeline.

A *shard* is the atomic unit of work: a worker downloads exactly its object
keys, processes them, deletes the raw mcaps, then marks the shard done. Shards
are sized by total bytes (``--target_shard_gb``) and keep each top-level uuid
directory contiguous so related segments land together.

This script is idempotent and safe to re-run:
  * The (slow) recursive bucket listing is cached to ``shards/listing.tsv``;
    pass ``--refresh`` to rebuild it.
  * Shard ``.lst`` files are only (re)written when missing or ``--refresh``.

It also enforces the invariant the whole pipeline relies on: the episode uid is
``Path(mcap).stem`` and mp4s are written flat by uid, so **stems must be globally
unique**. If two object keys share a stem the script aborts (otherwise mp4s
would silently overwrite each other).

Usage (after `source scripts/data/r2_env.sh` exported the rclone env, or just
let this script source it):
    python scripts/data/r2_make_shards.py
    python scripts/data/r2_make_shards.py --refresh --target_shard_gb 40
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=_env("ROOT", "/mnt/beegfs/datasets/gt_wam_data/worldengine_r2"))
    p.add_argument("--rclone", default=_env("RCLONE", "/mnt/beegfs/scratch/boqianli/bin/rclone"))
    p.add_argument("--remote", default=_env("R2_REMOTE", ":s3:YOUR_DATA_BUCKET/batch_0605"))
    p.add_argument("--target_shard_gb", type=float, default=float(_env("TARGET_SHARD_GB", "40")))
    p.add_argument("--refresh", action="store_true",
                   help="Rebuild the cached bucket listing and overwrite shard files.")
    return p.parse_args()


def list_bucket(rclone: str, remote: str, cache: Path, refresh: bool) -> list[tuple[int, str]]:
    """Return [(size_bytes, relpath)] for every *.mcap under the remote.

    Caches the raw `rclone lsf` output to `cache` (size<TAB>path per line)."""
    if cache.exists() and not refresh:
        print(f"[make_shards] using cached listing {cache}", flush=True)
    else:
        print(f"[make_shards] listing {remote} (recursive, may take a few minutes)...", flush=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tsv.tmp")
        with tmp.open("w") as fh:
            proc = subprocess.run(
                [rclone, "lsf", "-R", "--files-only", "--format", "sp",
                 "--separator", "\t", remote],
                stdout=fh, stderr=subprocess.PIPE, text=True, check=False,
            )
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr)
            raise SystemExit(f"rclone lsf failed (rc={proc.returncode})")
        os.replace(tmp, cache)
        print(f"[make_shards] cached listing -> {cache}", flush=True)

    out: list[tuple[int, str]] = []
    with cache.open() as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            size_s, _, rel = line.partition("\t")
            if not rel.endswith(".mcap"):
                continue
            try:
                out.append((int(size_s), rel))
            except ValueError:
                continue
    return out


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    shard_dir = root / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    cache = shard_dir / "listing.tsv"

    files = list_bucket(args.rclone, args.remote, cache, args.refresh)
    if not files:
        raise SystemExit("No *.mcap objects found; check creds/remote.")

    total_bytes = sum(s for s, _ in files)
    print(f"[make_shards] objects={len(files)} total={total_bytes / 1e12:.2f} TB", flush=True)

    # --- global stem-uniqueness guard (mp4s are flat by uid=stem) ----------
    stem_owner: dict[str, str] = {}
    dups: list[tuple[str, str, str]] = []
    for _, rel in files:
        stem = Path(rel).stem
        if stem in stem_owner:
            dups.append((stem, stem_owner[stem], rel))
        else:
            stem_owner[stem] = rel
    if dups:
        print("ERROR: duplicate episode stems would overwrite each other:", flush=True)
        for stem, a, b in dups[:20]:
            print(f"  {stem}\n    {a}\n    {b}", flush=True)
        raise SystemExit(f"{len(dups)} duplicate stems; refusing to shard. "
                         "Make uids unique (e.g. include the uuid dir) before proceeding.")

    # --- group by top-level uuid dir, keep dirs contiguous -----------------
    by_dir: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for s, rel in files:
        top = rel.split("/", 1)[0]
        by_dir[top].append((s, rel))

    target = args.target_shard_gb * (1024 ** 3)
    shards: list[list[str]] = []
    cur: list[str] = []
    cur_bytes = 0
    for top in sorted(by_dir):
        for s, rel in sorted(by_dir[top], key=lambda x: x[1]):
            cur.append(rel)
            cur_bytes += s
            if cur_bytes >= target:
                shards.append(cur)
                cur, cur_bytes = [], 0
    if cur:
        shards.append(cur)

    # --- write shard files (idempotent) ------------------------------------
    written = 0
    size_by_rel = {rel: s for s, rel in files}
    per_shard_bytes: list[int] = []
    for i, keys in enumerate(shards):
        lst = shard_dir / f"shard_{i:04d}.lst"
        sb = sum(size_by_rel[k] for k in keys)
        per_shard_bytes.append(sb)
        if lst.exists() and not args.refresh:
            continue
        tmp = lst.with_suffix(".lst.tmp")
        tmp.write_text("\n".join(keys) + "\n")
        os.replace(tmp, lst)
        written += 1

    manifest = {
        "remote": args.remote,
        "num_objects": len(files),
        "total_bytes": total_bytes,
        "total_tb": round(total_bytes / 1e12, 3),
        "target_shard_gb": args.target_shard_gb,
        "num_shards": len(shards),
        "shard_bytes_min_gb": round(min(per_shard_bytes) / 1e9, 2) if per_shard_bytes else 0,
        "shard_bytes_max_gb": round(max(per_shard_bytes) / 1e9, 2) if per_shard_bytes else 0,
    }
    (shard_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"[make_shards] shards={len(shards)} (wrote {written} new) "
          f"target={args.target_shard_gb}GB "
          f"size range {manifest['shard_bytes_min_gb']}-{manifest['shard_bytes_max_gb']}GB",
          flush=True)
    print(f"[make_shards] manifest -> {shard_dir / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
