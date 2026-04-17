"""Migrate existing egoverse LeRobot dataset to deterministic episode_idx.

What it does:
1. Build uid_to_idx map from index JSONL (same as new convert script)
2. Scan all existing parquet+video files
3. For each file, read source_episode_uid and compute its CORRECT episode_idx
4. Plan renames: rename files to their correct idx-based filename
5. Delete duplicates (multiple parquets with same uid → keep one, delete rest)
6. Print a summary; only apply changes with --apply
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq


def build_uid_to_idx_map(index_path: Path) -> dict[str, int]:
    uid_to_idx: dict[str, int] = {}
    with index_path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error"):
                continue
            n = int(rec.get("num_frames", -1))
            if n <= 0 or n < 50:
                continue
            if not rec.get("has_front_camera", False):
                continue
            uid = str(rec["episode_uid"])
            if uid not in uid_to_idx:
                uid_to_idx[uid] = len(uid_to_idx)
    return uid_to_idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="LeRobot dataset root")
    parser.add_argument("--index_jsonl", required=True)
    parser.add_argument("--video_key", default="front")
    parser.add_argument("--chunk_size", type=int, default=1000)
    parser.add_argument("--apply", action="store_true", help="Actually rename/delete (default: dry-run)")
    args = parser.parse_args()

    root = Path(args.root)
    print(f"[migrate] root: {root}")
    print(f"[migrate] mode: {'APPLY' if args.apply else 'DRY-RUN'}")

    print("[migrate] building uid_to_idx map...")
    uid_to_idx = build_uid_to_idx_map(Path(args.index_jsonl))
    print(f"[migrate] map size: {len(uid_to_idx)}")

    def parquet_path(idx: int) -> Path:
        chunk = idx // args.chunk_size
        return root / f"data/chunk-{chunk:03d}/episode_{idx:06d}.parquet"

    def video_path(idx: int) -> Path:
        chunk = idx // args.chunk_size
        return (
            root
            / f"videos/chunk-{chunk:03d}/observation.images.{args.video_key}/episode_{idx:06d}.mp4"
        )

    # Scan all existing parquets
    print("[migrate] scanning existing parquets...")
    uid_to_existing: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    n_scanned = 0
    n_unreadable = 0
    for pp in sorted((root / "data").rglob("episode_*.parquet")):
        n_scanned += 1
        try:
            t = pq.read_table(pp, columns=["source_episode_uid"])
            uid = t.column("source_episode_uid")[0].as_py()
        except Exception as e:
            n_unreadable += 1
            print(f"[migrate]   unreadable {pp}: {e}")
            continue
        # Extract idx from filename
        idx = int(pp.stem.split("_")[-1])
        uid_to_existing[uid].append((idx, pp))
        if n_scanned % 5000 == 0:
            print(f"[migrate]   scanned {n_scanned}...", flush=True)
    print(f"[migrate] scanned {n_scanned} parquets, {n_unreadable} unreadable, {len(uid_to_existing)} unique uids")

    # Plan: for each uid, decide which file to keep (the one with correct idx, or just first)
    plan_renames: list[tuple[Path, Path]] = []   # (src_parquet, dst_parquet)
    plan_video_renames: list[tuple[Path, Path]] = []
    plan_deletes: list[Path] = []  # extra parquets/videos to delete

    correct_uid = 0
    wrong_uid_renamed = 0
    duplicate_files_deleted = 0
    missing_in_index = 0

    for uid, existing in uid_to_existing.items():
        if uid not in uid_to_idx:
            # This uid isn't in the index (filtered out or extra) - delete all
            missing_in_index += 1
            for idx, pp in existing:
                plan_deletes.append(pp)
                vp = video_path(idx)
                if vp.exists():
                    plan_deletes.append(vp)
            continue

        correct_idx = uid_to_idx[uid]
        correct_pp = parquet_path(correct_idx)
        correct_vp = video_path(correct_idx)

        # Find if any existing file is already at correct idx
        kept = None
        for idx, pp in existing:
            if idx == correct_idx:
                kept = (idx, pp)
                break
        # Otherwise pick the first one to rename
        if kept is None:
            kept = existing[0]

        # Plan: rename `kept` to correct path, delete all others
        for idx, pp in existing:
            if pp == kept[1]:
                if idx == correct_idx:
                    correct_uid += 1
                else:
                    # Rename
                    plan_renames.append((pp, correct_pp))
                    vp = video_path(idx)
                    if vp.exists():
                        plan_video_renames.append((vp, correct_vp))
                    wrong_uid_renamed += 1
            else:
                # Duplicate, delete
                plan_deletes.append(pp)
                vp = video_path(idx)
                if vp.exists():
                    plan_deletes.append(vp)
                duplicate_files_deleted += 1

    # Detect rename conflicts: dst already exists from another uid
    # (shouldn't happen if uid_to_idx is unique, but safety check)
    rename_dsts = set()
    conflicts = []
    for src, dst in plan_renames:
        if dst in rename_dsts:
            conflicts.append((src, dst))
        rename_dsts.add(dst)

    print(f"\n[migrate] === Plan summary ===")
    print(f"  unique uids in output: {len(uid_to_existing)}")
    print(f"  uids correct (no action): {correct_uid}")
    print(f"  uids to rename: {wrong_uid_renamed}")
    print(f"  duplicate files to delete: {duplicate_files_deleted}")
    print(f"  uids not in index (full delete): {missing_in_index}")
    print(f"  rename conflicts: {len(conflicts)}")
    print(f"  unique uids missing from output: {len(uid_to_idx) - correct_uid - wrong_uid_renamed}")

    if conflicts:
        print(f"\n[migrate] WARNING: rename conflicts:")
        for src, dst in conflicts[:10]:
            print(f"  {src} -> {dst}")
        sys.exit(1)

    if not args.apply:
        print(f"\n[migrate] dry-run only. Re-run with --apply to make changes.")
        return

    # Apply changes. To avoid rename conflicts, do all renames via .tmp first.
    print(f"\n[migrate] APPLYING changes...")

    # Step 1: delete duplicates and out-of-index files
    for p in plan_deletes:
        try:
            p.unlink()
        except FileNotFoundError:
            pass
    print(f"[migrate]   deleted {len(plan_deletes)} files")

    # Step 2: rename via two-phase to avoid src/dst overlap
    # Phase A: src -> .migrating
    for src, dst in plan_renames:
        if src.exists():
            tmp = src.with_suffix(src.suffix + ".migrating")
            os.replace(src, tmp)
    for src, dst in plan_video_renames:
        if src.exists():
            tmp = src.with_suffix(src.suffix + ".migrating")
            os.replace(src, tmp)
    # Phase B: .migrating -> dst (with parent dir creation)
    for src, dst in plan_renames:
        tmp = src.with_suffix(src.suffix + ".migrating")
        if tmp.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp, dst)
    for src, dst in plan_video_renames:
        tmp = src.with_suffix(src.suffix + ".migrating")
        if tmp.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp, dst)
    print(f"[migrate]   renamed {len(plan_renames)} parquets and {len(plan_video_renames)} videos")

    print("[migrate] done.")


if __name__ == "__main__":
    main()
