#!/usr/bin/env python3
"""Pick a small set of source mcaps to re-download for source-side auditing.

The point of the selection is coverage of the two axes that change how a file is
cut and timed, because a sample that misses either proves less than it appears
to:

* **segment count.** Only a file with ``start_frame > 0`` somewhere can falsify a
  cut offset at all -- on a single-segment file the check is trivially true. The
  multi-segment end also exercises the ``split`` + N-way ``trim`` filter graph,
  which is a different code path from the single-output shortcut.
* **frame-rate cluster.** 30.006 vs 31.001 Hz decide whether the fixed
  ``idx / 30`` timestamp is safe, so both must appear.

Emits a JSON the downstream audit scripts consume, carrying each segment's
``oss_key``, frame range, caption and local ``mp4_path`` so they need neither the
manifest nor the index again.

Example:
    python scripts/data/select_worldengine_v25_probe_mcaps.py \
      --manifest_jsonl data/worldengine_v25/index/segments_manifest.jsonl \
      --index_jsonl    data/worldengine_v25/index/mp4_index.jsonl \
      --output_json    /tmp/probe_selection.json \
      --output_keys    /tmp/probe_keys.txt

Then, with the vendor's OSS credentials:
    rclone copy :s3:atlas-fpv-data-25 <dst> --files-from /tmp/probe_keys.txt --no-traverse
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

# (segment count, fps cluster) pairs to look for, in the order they are tried.
# Deliberately spans the extremes rather than sampling uniformly: the rare
# many-segment files are where the filter graph is most likely to go wrong, and
# there is only one 13-segment file in the whole delivery.
DEFAULT_WANT = [
    (13, "31"), (13, "30"), (5, "31"), (5, "30"),
    (2, "31"), (2, "30"), (1, "31"), (1, "30"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Select representative source mcaps for source-side audits.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--manifest_jsonl", required=True)
    p.add_argument("--index_jsonl", required=True)
    p.add_argument("--output_json", required=True)
    p.add_argument("--output_keys", default="",
                   help="Newline-separated oss_key list for rclone --files-from.")
    p.add_argument("--fps_split", type=float, default=30.5,
                   help="Boundary between the two known fps clusters.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    idx: dict[str, dict] = {}
    with open(args.index_jsonl, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                r = json.loads(ln)
                idx[r["episode_uid"]] = r

    man: dict[str, list[dict]] = defaultdict(list)
    with open(args.manifest_jsonl, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                r = json.loads(ln)
                man[r["mcap_stem"]].append(r)

    def fps_of(stem: str) -> float | None:
        for s in man[stem]:
            r = idx.get(s["episode_uid"])
            if r:
                return r["native_fps"]
        return None

    groups: dict[tuple[int, str], list[str]] = defaultdict(list)
    for stem, segs in man.items():
        f = fps_of(stem)
        if f is None:
            continue
        groups[(len(segs), "31" if f > args.fps_split else "30")].append(stem)

    print("按 (段数, fps簇) 的 mcap 数量分布（段数最多的前 16 组）")
    for k in sorted(groups, key=lambda k: (-k[0], k[1]))[:16]:
        print(f"  {k[0]:>3} 段 / {k[1]} Hz :  {len(groups[k]):>7,}")

    sel: list[dict] = []
    for nseg, fc in DEFAULT_WANT:
        cands = groups.get((nseg, fc))
        if not cands:
            print(f"\n  [跳过] 没有 {nseg} 段 / {fc} Hz 的文件")
            continue
        # Deterministic pick so reruns audit the same files.
        stem = sorted(cands)[0]
        segs = sorted(man[stem], key=lambda s: s["start_frame"])
        f = fps_of(stem)
        print(f"\n  [{nseg} 段 / {fc} Hz  native_fps={f}]  {stem}")
        print(f"    oss_key: {segs[0]['oss_key']}")
        for s in segs:
            print(f"      [{s['start_frame']:>6},{s['end_frame']:>6}) "
                  f"{s['num_frames']:>6}帧  {s['task_text'][:64]}")
        sel.append({
            "stem": stem, "nseg": nseg, "fps_cluster": fc, "native_fps": f,
            "oss_key": segs[0]["oss_key"],
            "segments": [{
                "episode_uid": s["episode_uid"],
                "start_frame": s["start_frame"],
                "end_frame": s["end_frame"],
                "num_frames": s["num_frames"],
                "task_text": s["task_text"],
                "describer_version": s["describer_version"],
                "mp4_path": idx[s["episode_uid"]]["mp4_path"],
                "native_fps": idx[s["episode_uid"]]["native_fps"],
            } for s in segs],
        })

    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sel, indent=2, ensure_ascii=False), encoding="utf-8")
    n_cut = sum(1 for m in sel for s in m["segments"] if s["start_frame"] > 0)
    print(f"\n共 {len(sel)} 个 mcap，{sum(m['nseg'] for m in sel)} 个段，"
          f"其中 start_frame>0 的段 {n_cut} 个")
    if n_cut == 0:
        print("  ⚠ 没有切过的段，裁剪偏移检查在这批样本上恒真、无意义")
    print(f"  -> {out}")

    if args.output_keys:
        kp = Path(args.output_keys)
        kp.parent.mkdir(parents=True, exist_ok=True)
        kp.write_text("\n".join(m["oss_key"] for m in sel) + "\n", encoding="utf-8")
        print(f"  -> {kp}")


if __name__ == "__main__":
    main()
