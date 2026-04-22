"""Compact LeRobot dataset to contiguous episode_idx (0..N-1).

Removes holes in episode_idx numbering so the training code can use
trajectory_id as a direct index into trajectory_lengths array.

Does in-place renaming/rewriting:
  - Renames episode_NNNNNN.parquet and episode_NNNNNN.mp4 to contiguous indices
  - Updates episode_index column inside each parquet
  - Rewrites meta/episodes.jsonl with new indices
  - Updates meta/info.json splits range
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pyarrow.parquet as pq
import pyarrow as pa


def parse_idx(path: Path) -> int:
    return int(path.stem.split("_")[-1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--video_key", default="front")
    p.add_argument("--chunk_size", type=int, default=1000)
    p.add_argument("--apply", action="store_true", help="Actually apply changes (default: dry-run)")
    args = p.parse_args()

    root = Path(args.root)
    print(f"[compact] root: {root}, mode: {'APPLY' if args.apply else 'DRY-RUN'}")

    # Collect (old_idx, parquet_path, video_path) sorted by old_idx
    data_dir = root / "data"
    videos_dir = root / "videos"
    items = []
    for pp in sorted(data_dir.rglob("episode_*.parquet")):
        old_idx = parse_idx(pp)
        chunk = old_idx // args.chunk_size
        vp = videos_dir / f"chunk-{chunk:03d}/observation.images.{args.video_key}/episode_{old_idx:06d}.mp4"
        if not vp.exists():
            print(f"[compact] WARNING: missing video for {pp.name}, skipping")
            continue
        items.append((old_idx, pp, vp))
    items.sort(key=lambda x: x[0])

    print(f"[compact] found {len(items)} complete parquet+video pairs")
    print(f"[compact] old idx range: {items[0][0]}..{items[-1][0]}")
    holes = items[-1][0] + 1 - len(items)
    print(f"[compact] holes to be removed: {holes}")

    if not args.apply:
        # Show sample renames
        remaps = [(old, new) for new, (old, _, _) in enumerate(items) if old != new]
        print(f"[compact] DRY-RUN. Would rename {len(remaps)} files. First 10:")
        for old, new in remaps[:10]:
            print(f"  {old} -> {new}")
        print("Re-run with --apply to perform changes.")
        return

    # Phase 1: move all to .compacting tmp names to avoid src/dst collisions
    print("[compact] phase 1: move all to .compacting tmp...")
    tmp_items = []  # (new_idx, tmp_parquet, tmp_video, old_idx)
    for new_idx, (old_idx, pp, vp) in enumerate(items):
        tmp_pp = pp.with_name(pp.name + ".compacting")
        tmp_vp = vp.with_name(vp.name + ".compacting")
        os.replace(pp, tmp_pp)
        os.replace(vp, tmp_vp)
        tmp_items.append((new_idx, tmp_pp, tmp_vp, old_idx))
        if (new_idx + 1) % 5000 == 0:
            print(f"  moved {new_idx + 1}/{len(items)}", flush=True)

    # Phase 2: rewrite parquet (update episode_index column) + rename to final names
    print("[compact] phase 2: rewrite parquet + move to final names...")
    for new_idx, tmp_pp, tmp_vp, old_idx in tmp_items:
        new_chunk = new_idx // args.chunk_size
        final_pp = data_dir / f"chunk-{new_chunk:03d}/episode_{new_idx:06d}.parquet"
        final_vp = videos_dir / f"chunk-{new_chunk:03d}/observation.images.{args.video_key}/episode_{new_idx:06d}.mp4"
        final_pp.parent.mkdir(parents=True, exist_ok=True)
        final_vp.parent.mkdir(parents=True, exist_ok=True)

        # Rewrite parquet with updated episode_index column
        if new_idx != old_idx:
            t = pq.read_table(tmp_pp)
            cols = t.column_names
            if "episode_index" in cols:
                n = len(t)
                new_col = pa.array([new_idx] * n, type=t.column("episode_index").type)
                idx = t.schema.get_field_index("episode_index")
                t = t.set_column(idx, "episode_index", new_col)
            # Write directly to final location
            pq.write_table(t, final_pp)
            tmp_pp.unlink()
        else:
            os.replace(tmp_pp, final_pp)

        # Video: just rename (no content change)
        os.replace(tmp_vp, final_vp)

        if (new_idx + 1) % 5000 == 0:
            print(f"  processed {new_idx + 1}/{len(tmp_items)}", flush=True)

    # Phase 3: rewrite or build episodes.jsonl
    print("[compact] phase 3: rewrite meta files...")
    eps_path = root / "meta" / "episodes.jsonl"
    old_to_new = {old_idx: new_idx for new_idx, (old_idx, _, _) in enumerate(items)}
    if eps_path.exists():
        old_episodes = []
        with open(eps_path) as f:
            for line in f:
                old_episodes.append(json.loads(line))
        new_episodes = []
        for ep in old_episodes:
            old_idx = ep["episode_index"]
            if old_idx not in old_to_new:
                continue
            ep["episode_index"] = old_to_new[old_idx]
            new_episodes.append(ep)
    else:
        # Episodes.jsonl missing (e.g., after split). Build from parquet contents.
        print("[compact] episodes.jsonl missing, building from parquet...")
        new_episodes = []
        for new_idx, _, _, _ in tmp_items:
            new_chunk = new_idx // args.chunk_size
            final_pp = data_dir / f"chunk-{new_chunk:03d}/episode_{new_idx:06d}.parquet"
            t = pq.read_table(final_pp, columns=["annotation.task"])
            length = len(t)
            task_text = t.column("annotation.task")[0].as_py() if length > 0 else ""
            new_episodes.append({
                "episode_index": new_idx,
                "tasks": [task_text] if task_text else [""],
                "length": length,
            })
    new_episodes.sort(key=lambda e: e["episode_index"])
    eps_path.parent.mkdir(parents=True, exist_ok=True)
    with open(eps_path, "w") as f:
        for ep in new_episodes:
            f.write(json.dumps(ep) + "\n")

    # Phase 4: update info.json
    info_path = root / "meta" / "info.json"
    info = json.load(open(info_path))
    n = len(new_episodes)
    info["total_episodes"] = n
    info["total_frames"] = int(sum(ep["length"] for ep in new_episodes))
    info["splits"] = {"train": f"0:{n}"}
    json.dump(info, open(info_path, "w"), indent=2)

    # Phase 5: remove now-empty chunk dirs that may remain
    for d in sorted(data_dir.glob("chunk-*"), reverse=True):
        if not any(d.iterdir()):
            d.rmdir()
    for d in sorted(videos_dir.glob("chunk-*"), reverse=True):
        # Delete empty subdirs first
        for sub in d.iterdir():
            if sub.is_dir() and not any(sub.iterdir()):
                sub.rmdir()
        if not any(d.iterdir()):
            d.rmdir()

    print(f"[compact] done. total_episodes: {n}")


if __name__ == "__main__":
    main()
