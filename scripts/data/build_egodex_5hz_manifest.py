#!/usr/bin/env python3
"""Build frame-level 5Hz manifest from EgoDex index.

Memory-aware behavior:
- Stream records from index jsonl when available
- Stream frame rows to JSONL output
- Write parquet in chunks (pyarrow) to avoid huge in-memory DataFrame
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build 5Hz frame manifest from EgoDex index.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--index_json",
        default="data/egodex/index/egodex_index.json",
        help="Index JSON produced by index_egodex_dataset.py (higher memory).",
    )
    parser.add_argument(
        "--index_jsonl",
        default="data/egodex/index/egodex_index.jsonl",
        help="Index JSONL produced by index_egodex_dataset.py (preferred, low memory).",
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
    parser.add_argument(
        "--parquet_chunk_rows",
        type=int,
        default=200000,
        help="Rows per parquet write chunk.",
    )
    parser.add_argument(
        "--jsonl_flush_every",
        type=int,
        default=10000,
        help="Flush JSONL file every N rows. Use 0 to disable explicit flush.",
    )
    return parser.parse_args()


def _iter_records(index_json: Path, index_jsonl: Path) -> Iterator[dict[str, Any]]:
    if index_jsonl.exists():
        with index_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)
        return

    if not index_json.exists():
        raise FileNotFoundError(
            f"Neither index_jsonl nor index_json exists: {index_jsonl}, {index_json}"
        )

    with index_json.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    for rec in payload.get("records", []):
        if isinstance(rec, dict):
            yield rec


def main() -> None:
    args = parse_args()
    idx_path = Path(args.index_json)
    idx_jsonl_path = Path(args.index_jsonl)

    if args.source_fps <= 0 or args.target_fps <= 0:
        raise ValueError("source_fps and target_fps must be > 0")
    if args.parquet_chunk_rows <= 0:
        raise ValueError("parquet_chunk_rows must be > 0")

    stride_float = args.source_fps / args.target_fps
    stride = int(round(stride_float))
    if stride <= 0:
        raise ValueError(f"Invalid stride computed from source_fps/target_fps={stride_float}")

    allow = {s.strip() for s in args.split_allowlist.split(",") if s.strip()}

    ep_rows: list[dict[str, Any]] = []
    input_records_total = 0
    frame_rows_total = 0

    out_jsonl = Path(args.output_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_ep = Path(args.output_episode_json)
    out_ep.parent.mkdir(parents=True, exist_ok=True)
    out_parquet = Path(args.output_parquet)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)

    parquet_writer = None
    parquet_written = False
    parquet_available = True
    parquet_buffer: list[dict[str, Any]] = []

    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore
    except ImportError as exc:
        parquet_available = False
        print(f"[WARN] parquet export unavailable (pyarrow import failed): {type(exc).__name__}: {exc}")

    def flush_parquet_buffer() -> None:
        nonlocal parquet_writer, parquet_written, parquet_buffer
        if not parquet_buffer or not parquet_available:
            return
        table = pa.Table.from_pylist(parquet_buffer)
        if parquet_writer is None:
            parquet_writer = pq.ParquetWriter(str(out_parquet), table.schema)
        parquet_writer.write_table(table)
        parquet_buffer = []
        parquet_written = True

    with out_jsonl.open("w", encoding="utf-8") as jf:
        for rec in _iter_records(idx_path, idx_jsonl_path):
            input_records_total += 1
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
                row = {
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
                jf.write(json.dumps(row, ensure_ascii=False) + "\n")
                frame_rows_total += 1
                if args.jsonl_flush_every > 0 and (frame_rows_total % args.jsonl_flush_every == 0):
                    jf.flush()

                if parquet_available:
                    parquet_buffer.append(row)
                    if len(parquet_buffer) >= args.parquet_chunk_rows:
                        flush_parquet_buffer()

        if parquet_available and parquet_buffer:
            flush_parquet_buffer()

    if parquet_writer is not None:
        parquet_writer.close()

    with out_ep.open("w", encoding="utf-8") as f:
        json.dump({"episodes": ep_rows}, f, ensure_ascii=False, indent=2)

    print("[build_egodex_5hz_manifest] done")
    print(f"  index_json: {idx_path}")
    print(f"  index_jsonl: {idx_jsonl_path}")
    print(f"  input_records: {input_records_total}")
    print(f"  episodes: {len(ep_rows)}")
    print(f"  frame_rows: {frame_rows_total}")
    print(f"  stride: {stride} ({args.source_fps}Hz -> {args.target_fps}Hz)")
    print(f"  output_jsonl: {out_jsonl}")
    print(f"  output_episode_json: {out_ep}")
    if parquet_written:
        print(f"  output_parquet: {out_parquet}")
    elif not parquet_available:
        print("  output_parquet: skipped (pyarrow unavailable)")


if __name__ == "__main__":
    main()
