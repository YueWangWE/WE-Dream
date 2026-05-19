#!/usr/bin/env python3
"""Recreate missing videos/ symlinks for an EgoDex LeRobot dataset.

For each episode parquet in data/, reads source_episode_uid, looks it up in
egodex_index.jsonl to find the original mp4_path, then creates a symlink at
the expected videos/ path.

Usage:
    python scripts/data/relink_egodex_videos.py \
        --root /path/to/egodex_lerobot_dataset \
        --index_jsonl /path/to/egodex_index.jsonl \
        --video_key front \
        --apply
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="LeRobot dataset root (has data/ and meta/)")
    p.add_argument("--index_jsonl", required=True, help="egodex_index.jsonl path")
    p.add_argument("--video_key", default="front", help="Video key, e.g. front")
    p.add_argument("--apply", action="store_true", help="Actually create symlinks (default: dry-run)")
    return p.parse_args()


def main():
    args = parse_args()
    root = Path(args.root)
    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"[relink] root={root}  mode={mode}")

    # 1. Build uid -> mp4_path from index JSONL
    print("[relink] loading egodex_index.jsonl ...")
    uid_to_mp4: dict[str, str] = {}
    with open(args.index_jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            uid = str(rec.get("episode_uid", ""))
            mp4 = str(rec.get("mp4_path", ""))
            if uid and mp4:
                uid_to_mp4[uid] = mp4
    print(f"[relink]   {len(uid_to_mp4)} entries in index")

    # 2. Scan parquets to get episode_idx -> source_episode_uid
    video_dir = root / "videos"
    data_dir = root / "data"
    parquets = sorted(data_dir.rglob("episode_*.parquet"))
    print(f"[relink] scanning {len(parquets)} parquets ...")

    missing_uid = 0
    missing_mp4 = 0
    already_ok = 0
    created = 0
    errors = 0

    for pp in parquets:
        try:
            t = pq.read_table(pp, columns=["source_episode_uid"])
            uid = str(t.column("source_episode_uid")[0].as_py())
        except Exception as e:
            print(f"[relink] WARN: cannot read {pp.name}: {e}")
            errors += 1
            continue

        if uid not in uid_to_mp4:
            print(f"[relink] WARN: uid {uid} not in index ({pp.name})")
            missing_uid += 1
            continue

        mp4_src = Path(uid_to_mp4[uid])
        if not mp4_src.exists():
            print(f"[relink] WARN: source mp4 not found: {mp4_src} ({pp.name})")
            missing_mp4 += 1
            continue

        # Determine symlink destination path
        chunk_dir = pp.parent.name   # e.g. chunk-000
        ep_stem = pp.stem            # e.g. episode_000042
        link = video_dir / chunk_dir / f"observation.images.{args.video_key}" / f"{ep_stem}.mp4"

        if link.exists() or link.is_symlink():
            already_ok += 1
            continue

        if args.apply:
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(mp4_src)
            created += 1
        else:
            print(f"  would link: {link.relative_to(root)}  ->  {mp4_src}")
            created += 1

    print(f"\n[relink] summary:")
    print(f"  already present : {already_ok}")
    print(f"  {'created' if args.apply else 'would create'} : {created}")
    print(f"  missing uid     : {missing_uid}")
    print(f"  missing mp4     : {missing_mp4}")
    print(f"  errors          : {errors}")
    if not args.apply and created > 0:
        print("\n[relink] dry-run only. Re-run with --apply to create symlinks.")


if __name__ == "__main__":
    main()
