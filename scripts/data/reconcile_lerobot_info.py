#!/usr/bin/env python3
"""Make a LeRobot dataset's meta/info.json truthful against its actual files.

Run this once per dataset dir AFTER split + compact + GEAR. It fixes the two
metadata bugs that no earlier step owns:

  * features.<video>.shape  -- split copied ONE resolution's value into every
    resolution dir; compact/GEAR never touch it and GEAR trusts it without
    probing the mp4. We read an actual mp4 and write the real [h, w, c].
  * total_tasks             -- stays at the global pre-split value; GEAR rebuilds
    meta/tasks.jsonl per dir but (without --fps) never rewrites info.json.
    We set it to len(tasks.jsonl).

Also re-syncs total_episodes / total_frames / splits from the actual parquet +
episodes.jsonl so the file is fully consistent regardless of how it was built.
Idempotent; --dry-run prints the diff without writing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2 as cv


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Reconcile meta/info.json with the dataset's actual files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--root", required=True, help="LeRobot dataset root dir.")
    p.add_argument("--video_key", default="front")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print intended changes without writing info.json.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    info_p = root / "meta" / "info.json"
    if not info_p.exists():
        raise FileNotFoundError(f"info.json not found: {info_p}")
    info = json.loads(info_p.read_text())
    before = json.dumps(info, sort_keys=True)

    # 1. Video shape from an actual mp4 (authoritative; GEAR won't probe it).
    vids = sorted(
        (root / "videos").rglob(f"observation.images.{args.video_key}/episode_*.mp4")
    )
    if vids:
        cap = cv.VideoCapture(str(vids[0]))
        w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        for name, feat in info.get("features", {}).items():
            if feat.get("dtype") == "video":
                old = feat.get("shape")
                ch = old[2] if isinstance(old, list) and len(old) >= 3 else 3
                new = [h, w, ch]
                if old != new:
                    print(f"  features.{name}.shape: {old} -> {new}")
                feat["shape"] = new
    else:
        print("  [warn] no mp4 found; leaving video shape untouched")

    # 2. total_tasks from the GEAR-rebuilt tasks.jsonl.
    tasks_p = root / "meta" / "tasks.jsonl"
    if tasks_p.exists():
        n_tasks = sum(1 for ln in tasks_p.open() if ln.strip())
        if info.get("total_tasks") != n_tasks:
            print(f"  total_tasks: {info.get('total_tasks')} -> {n_tasks}")
        info["total_tasks"] = n_tasks
    else:
        print("  [warn] tasks.jsonl missing; leaving total_tasks untouched")

    # 3. total_episodes / total_frames / splits from actual files.
    parquets = sorted((root / "data").rglob("episode_*.parquet"))
    n_ep = len(parquets)
    eps_p = root / "meta" / "episodes.jsonl"
    n_frames = None
    if eps_p.exists():
        total = 0
        ok = True
        for ln in eps_p.open():
            ln = ln.strip()
            if not ln:
                continue
            rec = json.loads(ln)
            if "length" not in rec:
                ok = False
                break
            total += int(rec["length"])
        if ok:
            n_frames = total
    if info.get("total_episodes") != n_ep:
        print(f"  total_episodes: {info.get('total_episodes')} -> {n_ep}")
    info["total_episodes"] = n_ep
    if n_frames is not None and info.get("total_frames") != n_frames:
        print(f"  total_frames: {info.get('total_frames')} -> {n_frames}")
    if n_frames is not None:
        info["total_frames"] = n_frames
    new_split = {"train": f"0:{n_ep}"}
    if info.get("splits") != new_split:
        print(f"  splits: {info.get('splits')} -> {new_split}")
    info["splits"] = new_split

    if json.dumps(info, sort_keys=True) == before:
        print(f"[reconcile] {root.name}: already consistent, nothing to change.")
        return
    if args.dry_run:
        print(f"[reconcile] {root.name}: dry-run, info.json NOT written.")
        return
    info_p.write_text(json.dumps(info, indent=2))
    print(f"[reconcile] {root.name}: info.json updated.")


if __name__ == "__main__":
    main()
