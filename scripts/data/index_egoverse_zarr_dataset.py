#!/usr/bin/env python3
"""Scan local EgoVerse zarr episodes and emit a structured index."""

from __future__ import annotations

import argparse
import json
import time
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


def _pick_task_text(task_description: str, task_name: str, task: str) -> str:
    for t in (task_description, task_name, task):
        if t and t.strip():
            return t.strip()
    return ""


def main() -> None:
    args = parse_args()
    root = Path(args.egoverse_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"egoverse_root not found: {root}")

    zarr_jsons = _collect_zarr_jsons(root, recursive=args.recursive)
    total = len(zarr_jsons)
    records: list[dict[str, Any]] = []
    embodiment_counts: dict[str, int] = {}
    has_front_count = 0
    bad_count = 0
    start_time = time.perf_counter()

    print("[index_egoverse_zarr_dataset] start", flush=True)
    print(f"  root: {root}", flush=True)
    print(f"  total_zarr_episodes: {total}", flush=True)

    progress = tqdm(
        zarr_jsons,
        total=total,
        desc="Indexing EgoVerse zarr",
        unit="episode",
        dynamic_ncols=True,
        miniters=max(args.progress_every, 1),
    )
    for idx, zarr_json_path in enumerate(progress, start=1):
        episode_dir = zarr_json_path.parent
        episode_uid = episode_dir.name
        meta, error = _read_episode_meta(zarr_json_path)
        if error:
            bad_count += 1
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

        task_text = _pick_task_text(
            task_description=str(meta.get("task_description", "")),
            task_name=str(meta.get("task_name", "")),
            task=str(meta.get("task", "")),
        )

        embodiment = str(meta.get("embodiment", ""))
        embodiment_counts[embodiment] = embodiment_counts.get(embodiment, 0) + 1
        if bool(meta.get("has_front_camera", False)):
            has_front_count += 1

        records.append(
            {
                "episode_uid": episode_uid,
                "episode_dir": str(episode_dir),
                "zarr_json_path": str(zarr_json_path),
                "error": error,
                "task_text": task_text,
                **meta,
            }
        )

        if args.progress_every > 0 and (idx % args.progress_every == 0 or idx == total):
            progress.set_postfix(bad=bad_count, no_front=(idx - has_front_count), refresh=False)
    progress.close()

    summary = {
        "egoverse_root": str(root),
        "num_episodes": total,
        "num_records": len(records),
        "num_error_records": bad_count,
        "num_has_front_camera": has_front_count,
        "embodiment_counts": dict(sorted(embodiment_counts.items())),
        "recursive": bool(args.recursive),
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
