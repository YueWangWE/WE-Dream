#!/usr/bin/env python3
"""Scan local EgoVerse zarr episodes and emit a structured index."""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scan EgoVerse zarr root and build episode index.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--egoverse_root",
        required=True,
        help="Local EgoVerse zarr root directory.",
    )
    parser.add_argument(
        "--output_json",
        default="data/egoverse/index/egoverse_index.json",
        help="Output JSON index path.",
    )
    parser.add_argument(
        "--output_jsonl",
        default="data/egoverse/index/egoverse_index.jsonl",
        help="Output JSONL index path.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search zarr.json recursively under root. Default scans direct children only.",
    )
    parser.add_argument(
        "--progress_every",
        type=int,
        default=100,
        help="Refresh tqdm postfix every N episodes. Use 0 to disable postfix updates.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Number of parallel workers for reading zarr metadata. "
        "0 = auto (use all CPU cores), 1 = serial (no multiprocessing).",
    )
    parser.add_argument(
        "--filter_bad_tasks",
        action="store_true",
        default=True,
        help="Exclude episodes whose task_text is empty or matches bad patterns "
        "(n/a, test, debug, unknown). Enabled by default.",
    )
    parser.add_argument(
        "--no_filter_bad_tasks",
        dest="filter_bad_tasks",
        action="store_false",
        help="Disable bad-task filtering (include all episodes regardless of task_text).",
    )
    return parser.parse_args()


def _safe_str(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    return str(v)


def _as_int(v: Any, default: int = -1) -> int:
    try:
        return int(v)
    except Exception:  # noqa: BLE001
        return default


def _collect_zarr_jsons(root: Path, recursive: bool) -> list[Path]:
    if recursive:
        return sorted(root.rglob("zarr.json"))

    out: list[Path] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        zarr_meta = child / "zarr.json"
        if zarr_meta.exists():
            out.append(zarr_meta)
    return out


def _read_episode_meta(zarr_json_path: Path) -> tuple[dict[str, Any], str]:
    try:
        payload = json.loads(zarr_json_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {}, f"{type(exc).__name__}: {exc}"

    attrs = payload.get("attributes", {})
    if not isinstance(attrs, dict):
        return {}, "ValueError: zarr.json missing object attributes"

    features = attrs.get("features", {})
    if isinstance(features, dict):
        feature_keys = sorted(features.keys())
    else:
        feature_keys = []

    num_frames = _as_int(attrs.get("total_frames", -1), default=-1)
    if num_frames < 0:
        num_frames = _as_int(attrs.get("source_common_frames", -1), default=-1)

    meta = {
        "embodiment": _safe_str(attrs.get("embodiment", "")),
        "fps": float(attrs.get("fps", -1.0)) if attrs.get("fps", None) is not None else -1.0,
        "num_frames": num_frames,
        "task_name": _safe_str(attrs.get("task_name", "")),
        "task_description": _safe_str(attrs.get("task_description", "")),
        "task": _safe_str(attrs.get("task", "")),
        "feature_keys": feature_keys,
        "has_front_camera": "images.front_1" in feature_keys,
    }
    return meta, ""


def _zstd_decompress(data: bytes) -> bytes:
    """Decompress zstd data, trying python zstandard first, then CLI fallback."""
    try:
        import zstandard  # noqa: PLC0415

        return zstandard.ZstdDecompressor().decompress(data)
    except ImportError:
        pass

    with tempfile.NamedTemporaryFile(suffix=".zst", delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    out_path = tmp_path + ".raw"
    try:
        subprocess.run(["zstd", "-d", tmp_path, "-o", out_path, "-f", "-q"], check=True)  # noqa: S603, S607
        return Path(out_path).read_bytes()
    finally:
        for p in (tmp_path, out_path):
            try:
                os.unlink(p)
            except OSError:
                pass


def _read_annotations_zarr(episode_dir: Path) -> list[dict[str, Any]]:
    """Read annotations from zarr v3 sharding_indexed array (vlen-bytes + zstd)."""
    ann_zarr_json = episode_dir / "annotations" / "zarr.json"
    if not ann_zarr_json.exists():
        return []
    try:
        meta = json.loads(ann_zarr_json.read_text(encoding="utf-8"))
        shape = meta.get("shape", [0])
        if not shape or shape[0] == 0:
            return []
    except Exception:  # noqa: BLE001
        return []

    chunk_file = episode_dir / "annotations" / "c" / "0"
    if not chunk_file.exists():
        return []

    try:
        data = chunk_file.read_bytes()
        # sharding_indexed: index at end = (n_subchunks * 2) uint64 + 4 bytes CRC32C
        # single sub-chunk: 2 uint64 (offset, length) + 4 bytes CRC32C = 20 bytes
        offset, length = struct.unpack("<QQ", data[-20 : -4])
        raw = _zstd_decompress(data[offset : offset + length])
        # vlen-bytes: 4-byte item count, then (4-byte length + payload) per item
        n_items = struct.unpack("<I", raw[:4])[0]
        pos = 4
        items: list[dict[str, Any]] = []
        for _ in range(n_items):
            item_len = struct.unpack("<I", raw[pos : pos + 4])[0]
            pos += 4
            item_bytes = raw[pos : pos + item_len]
            pos += item_len
            try:
                items.append(json.loads(item_bytes.decode("utf-8")))
            except Exception:  # noqa: BLE001
                pass
        return items
    except Exception:  # noqa: BLE001
        return []


def _annotations_to_summary(annotations: list[dict[str, Any]]) -> str:
    """Join annotation text entries into a semicolon-separated summary string."""
    texts = [a["text"] for a in annotations if isinstance(a, dict) and a.get("text")]
    return "; ".join(texts) if texts else ""


_ANNOTATION_ENRICH_EMBODIMENTS = frozenset({"scale"})


def _pick_task_text(
    task_description: str,
    task_name: str,
    task: str,
    annotation_summary: str = "",
    embodiment: str = "",
) -> str:
    base = ""
    for t in (task_description, task_name, task):
        if t and t.strip():
            base = t.strip()
            break
    if annotation_summary and embodiment in _ANNOTATION_ENRICH_EMBODIMENTS:
        return f"{base}: {annotation_summary}" if base else annotation_summary
    return base


def _process_single_zarr(zarr_json_path_str: str) -> dict[str, Any]:
    """Worker function: process one zarr episode and return a record dict."""
    zarr_json_path = Path(zarr_json_path_str)
    episode_dir = zarr_json_path.parent
    episode_uid = episode_dir.name

    meta, error = _read_episode_meta(zarr_json_path)
    if error:
        meta = {
            "embodiment": "",
            "fps": -1.0,
            "num_frames": -1,
            "task_name": "",
            "task_description": "",
            "task": "",
            "feature_keys": [],
            "has_front_camera": False,
        }

    annotations = _read_annotations_zarr(episode_dir)
    annotation_summary = _annotations_to_summary(annotations)

    task_text = _pick_task_text(
        task_description=str(meta.get("task_description", "")),
        task_name=str(meta.get("task_name", "")),
        task=str(meta.get("task", "")),
        annotation_summary=annotation_summary,
        embodiment=str(meta.get("embodiment", "")),
    )

    return {
        "episode_uid": episode_uid,
        "episode_dir": str(episode_dir),
        "zarr_json_path": zarr_json_path_str,
        "error": error,
        "task_text": task_text,
        "annotation_summary": annotation_summary,
        "num_annotations": len(annotations),
        **meta,
    }


def main() -> None:
    args = parse_args()
    root = Path(args.egoverse_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"egoverse_root not found: {root}")

    zarr_jsons = _collect_zarr_jsons(root, recursive=args.recursive)
    total = len(zarr_jsons)
    start_time = time.perf_counter()

    num_workers = args.num_workers
    if num_workers == 0:
        num_workers = os.cpu_count() or 4

    print("[index_egoverse_zarr_dataset] start", flush=True)
    print(f"  root: {root}", flush=True)
    print(f"  total_zarr_episodes: {total}", flush=True)
    print(f"  num_workers: {num_workers}", flush=True)

    records: list[dict[str, Any]] = []
    embodiment_counts: dict[str, int] = {}
    has_front_count = 0
    bad_count = 0

    if num_workers == 1:
        # Serial mode (original behavior)
        progress = tqdm(zarr_jsons, total=total, desc="Indexing EgoVerse zarr", unit="episode", dynamic_ncols=True)
        for idx, zarr_json_path in enumerate(progress, start=1):
            rec = _process_single_zarr(str(zarr_json_path))
            records.append(rec)
            if rec["error"]:
                bad_count += 1
            embodiment = str(rec.get("embodiment", ""))
            embodiment_counts[embodiment] = embodiment_counts.get(embodiment, 0) + 1
            if bool(rec.get("has_front_camera", False)):
                has_front_count += 1
            if args.progress_every > 0 and (idx % args.progress_every == 0 or idx == total):
                progress.set_postfix(bad=bad_count, no_front=(idx - has_front_count), refresh=False)
        progress.close()
    else:
        # Parallel mode
        zarr_path_strs = [str(p) for p in zarr_jsons]
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(_process_single_zarr, p): i
                for i, p in enumerate(zarr_path_strs)
            }
            results_by_index: dict[int, dict[str, Any]] = {}
            completed_count = 0
            progress = tqdm(
                as_completed(futures), total=total, desc="Indexing EgoVerse zarr (parallel)", unit="episode", dynamic_ncols=True
            )
            for future in progress:
                idx = futures[future]
                rec = future.result()
                results_by_index[idx] = rec
                completed_count += 1
                if rec["error"]:
                    bad_count += 1
                if bool(rec.get("has_front_camera", False)):
                    has_front_count += 1
                if args.progress_every > 0:
                    progress.set_postfix(bad=bad_count, no_front=(completed_count - has_front_count), refresh=False)
            progress.close()

        # Restore original sorted order
        records = [results_by_index[i] for i in range(total)]
        for rec in records:
            embodiment = str(rec.get("embodiment", ""))
            embodiment_counts[embodiment] = embodiment_counts.get(embodiment, 0) + 1

    _BAD_TASK_PATTERNS: frozenset[str] = frozenset({"", "n/a", "test", "debug", "unknown", "null", "none"})

    filtered_count = 0
    if args.filter_bad_tasks:
        kept: list[dict[str, Any]] = []
        for rec in records:
            task_text = str(rec.get("task_text", "")).strip().lower()
            if task_text in _BAD_TASK_PATTERNS:
                filtered_count += 1
            else:
                kept.append(rec)
        records = kept
        _pat_display = ", ".join(sorted(p if p else "<empty>" for p in _BAD_TASK_PATTERNS))
        print(f"[index_egoverse_zarr_dataset] filtered {filtered_count} bad-task episodes "
              f"({_pat_display}); keeping {len(records)}")

    summary = {
        "egoverse_root": str(root),
        "num_episodes": total,
        "num_records": len(records),
        "num_filtered_bad_task": filtered_count,
        "num_error_records": bad_count,
        "num_has_front_camera": has_front_count,
        "embodiment_counts": dict(sorted(embodiment_counts.items())),
        "recursive": bool(args.recursive),
        "filter_bad_tasks": bool(args.filter_bad_tasks),
    }

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f, ensure_ascii=False, indent=2)

    out_jsonl = Path(args.output_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    elapsed = int(max(0, time.perf_counter() - start_time))
    print("[index_egoverse_zarr_dataset] done")
    print(f"  episodes: {total}")
    print(f"  elapsed_sec: {elapsed}")
    print(f"  output_json: {out_json}")
    print(f"  output_jsonl: {out_jsonl}")


if __name__ == "__main__":
    main()
