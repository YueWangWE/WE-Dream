"""Delete episodes whose annotation.task matches bad patterns (test, debug, N/A, empty).

Run compact_egoverse_lerobot_idx.py afterwards to close holes, then
convert_lerobot_to_gear.py to regenerate stats/episodes/tasks.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow.parquet as pq


BAD_TASKS = {"", "n/a", "test", "debug", "unknown"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--video_key", default="front")
    p.add_argument("--apply", action="store_true", help="Actually delete (default: dry-run)")
    args = p.parse_args()

    root = Path(args.root)
    print(f"[filter] root={root}, mode={'APPLY' if args.apply else 'DRY-RUN'}")

    bad_hits: list[tuple[Path, Path, str]] = []
    total = 0
    for pp in sorted((root / "data").rglob("episode_*.parquet")):
        total += 1
        try:
            t = pq.read_table(pp, columns=["annotation.task"])
            task = t.column("annotation.task")[0].as_py()
        except Exception as e:
            print(f"[filter] WARN: cannot read {pp}: {e}")
            continue
        if task.strip().lower() in BAD_TASKS:
            chunk = pp.parent.name
            vp = root / "videos" / chunk / f"observation.images.{args.video_key}" / f"{pp.stem}.mp4"
            bad_hits.append((pp, vp, task))
        if total % 5000 == 0:
            print(f"  scanned {total}, bad so far {len(bad_hits)}", flush=True)

    print(f"[filter] scanned {total}, bad: {len(bad_hits)}")
    # Show sample
    from collections import Counter
    task_counter = Counter(t for _, _, t in bad_hits)
    print("[filter] bad task distribution:")
    for task, n in task_counter.most_common():
        print(f"  {task!r}: {n}")

    if not args.apply:
        print("\n[filter] dry-run only. Re-run with --apply to delete.")
        return

    deleted = 0
    for pp, vp, _ in bad_hits:
        pp.unlink(missing_ok=True)
        vp.unlink(missing_ok=True)
        deleted += 1
    print(f"[filter] deleted {deleted} (parquet+video pairs)")
    print("[filter] next: run compact_egoverse_lerobot_idx.py --apply then convert_lerobot_to_gear.py")


if __name__ == "__main__":
    main()
