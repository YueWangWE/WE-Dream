#!/usr/bin/env python3
"""Build frame-level 5Hz manifest from EgoDex index.

Input:
  JSON created by scripts/data/index_egodex_dataset.py

Output:
  - frame manifest (JSONL + optional Parquet)
  - episode manifest (JSON)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build 5Hz frame manifest from EgoDex index.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--index_json",
        default="data/egodex/index/egodex_index.json",
        help="Index JSON produced by index_egodex_dataset.py",
    )
    parser.add_argument(
        "--output_jsonl",
        default="data/egodex/manifests/egodex_5hz_frames.jsonl",
        help="Frame-level output JSONL path.",
    )
    parser.add_argument(
        "--output_parquet",
        default="data/egodex/manifests/egodex_5hz_frames.parquet",
        help="Frame-level output Parquet path (requires pandas+pyarrow).",
    )
    parser.add_argument(
        "--output_episode_json",
        default="data/egodex/manifests/egodex_episodes.json",
        help="Episode-level summary output JSON path.",
    )
    parser.add_argument("--source_fps", type=float, default=30.0, help="Original EgoDex FPS.")
    parser.add_argument("--target_fps", type=float, default=5.0, help="Target sampling FPS.")
    parser.add_argument(
        "--split_allowlist",
        type=str,
        default="",
        help="Comma separated split names to keep, e.g. test,part2 . Empty means all.",
    )
    return parser.parse_args()


def _load_records(index_json: Path) -> list[dict[str, Any]]:
    with index_json.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload.get("records", [])


def main() -> None:
    args = parse_args()
    idx_path = Path(args.index_json)
    if not idx_path.exists():
        raise FileNotFoundError(f"index_json not found: {idx_path}")

    if args.source_fps <= 0 or args.target_fps <= 0:
        raise ValueError("source_fps and target_fps must be > 0")

    stride_float = args.source_fps / args.target_fps
    stride = int(round(stride_float))
    if stride <= 0:
        raise ValueError(f"Invalid stride computed from source_fps/target_fps={stride_float}")

    records = _load_records(idx_path)
    allow = {s.strip() for s in args.split_allowlist.split(",") if s.strip()}

    frame_rows: list[dict[str, Any]] = []
    ep_rows: list[dict[str, Any]] = []

    for rec in records:
        split = str(rec.get("split", ""))
        if allow and split not in allow:
            continue
        if rec.get("error"):
            continue
        if not rec.get("mp4_exists", False):
            continue

        n = int(rec.get("num_frames", -1))
        if n <= 0:
            continue

        sampled = np.arange(0, n, stride, dtype=np.int64)
        if sampled.size == 0:
            continue

        ep_rows.append(
            {
                "episode_uid": rec["episode_uid"],
                "split": split,
                "task": rec.get("task", ""),
                "hdf5_path": rec.get("hdf5_path", ""),
                "mp4_path": rec.get("mp4_path", ""),
                "num_frames_src": n,
                "num_frames_target": int(sampled.size),
                "source_fps": float(args.source_fps),
                "target_fps": float(args.target_fps),
                "stride": stride,
                "active_prompt": rec.get("active_prompt", ""),
            }
        )

        for local_i, src_fid in enumerate(sampled.tolist()):
            frame_rows.append(
                {
                    "episode_uid": rec["episode_uid"],
                    "split": split,
                    "task": rec.get("task", ""),
                    "hdf5_path": rec.get("hdf5_path", ""),
                    "mp4_path": rec.get("mp4_path", ""),
                    "source_fps": float(args.source_fps),
                    "target_fps": float(args.target_fps),
                    "stride": stride,
                    "src_frame_idx": int(src_fid),
                    "target_frame_idx": int(local_i),
                    "timestamp_sec": float(src_fid / args.source_fps),
                    "active_prompt": rec.get("active_prompt", ""),
                }
            )

    out_jsonl = Path(args.output_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for row in frame_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    out_ep = Path(args.output_episode_json)
    out_ep.parent.mkdir(parents=True, exist_ok=True)
    with out_ep.open("w", encoding="utf-8") as f:
        json.dump({"episodes": ep_rows}, f, ensure_ascii=False, indent=2)

    parquet_written = False
    out_parquet = Path(args.output_parquet)
    try:
        import pandas as pd  # type: ignore

        out_parquet.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(frame_rows).to_parquet(out_parquet, index=False)
        parquet_written = True
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] parquet export skipped: {type(exc).__name__}: {exc}")

    print("[build_egodex_5hz_manifest] done")
    print(f"  index: {idx_path}")
    print(f"  episodes: {len(ep_rows)}")
    print(f"  frame_rows: {len(frame_rows)}")
    print(f"  stride: {stride} ({args.source_fps}Hz -> {args.target_fps}Hz)")
    print(f"  output_jsonl: {out_jsonl}")
    print(f"  output_episode_json: {out_ep}")
    if parquet_written:
        print(f"  output_parquet: {out_parquet}")


if __name__ == "__main__":
    main()
