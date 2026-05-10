#!/usr/bin/env python3
"""Scan EgoDex directory and emit structured episode index.

Expected EgoDex layout (from official README):
  <root>/<split_or_part>/<task>/<episode_id>.hdf5
  <root>/<split_or_part>/<task>/<episode_id>.mp4
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import h5py
from tqdm.auto import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scan EgoDex root and build episode index.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--egodex_root", required=True, help="EgoDex extracted root directory.")
    parser.add_argument(
        "--output_json",
        default="data/egodex/index/egodex_index.json",
        help="Output JSON index path.",
    )
    parser.add_argument(
        "--output_jsonl",
        default="data/egodex/index/egodex_index.jsonl",
        help="Output JSONL index path.",
    )
    parser.add_argument(
        "--strict_pair",
        action="store_true",
        help="Fail if a .hdf5 file has no paired .mp4 file.",
    )
    parser.add_argument(
        "--progress_every",
        type=int,
        default=100,
        help="Refresh tqdm postfix every N processed hdf5 files. Use 0 to disable postfix updates.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Number of parallel workers for reading HDF5 metadata. "
        "0 = auto (use all CPU cores), 1 = serial (no multiprocessing).",
    )
    return parser.parse_args()


def _safe_attr_to_str(v: Any) -> str:
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    return str(v)


def _format_duration(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _read_hdf5_meta(h5_path: Path) -> dict[str, Any]:
    with h5py.File(h5_path, "r") as f:
        if "/transforms/camera" not in f:
            raise KeyError(f"{h5_path} missing /transforms/camera")

        n = int(f["/transforms/camera"].shape[0])
        has_conf = "confidences" in f
        tf_keys = sorted(list(f["/transforms"].keys())) if "transforms" in f else []

        llm_type = _safe_attr_to_str(f.attrs["llm_type"]) if "llm_type" in f.attrs else ""
        llm_desc = _safe_attr_to_str(f.attrs["llm_description"]) if "llm_description" in f.attrs else ""
        llm_desc2 = _safe_attr_to_str(f.attrs["llm_description2"]) if "llm_description2" in f.attrs else ""
        which_desc = (
            _safe_attr_to_str(f.attrs["which_llm_description"])
            if "which_llm_description" in f.attrs
            else ""
        )

    if llm_type == "reversible" and which_desc == "2" and llm_desc2:
        active_prompt = llm_desc2
    else:
        active_prompt = llm_desc

    return {
        "num_frames": n,
        "has_confidences": has_conf,
        "num_transform_keys": len(tf_keys),
        "llm_type": llm_type,
        "which_llm_description": which_desc,
        "llm_description": llm_desc,
        "llm_description2": llm_desc2,
        "active_prompt": active_prompt,
    }


def _process_single_h5(h5_path_str: str, root_str: str) -> dict[str, Any]:
    """Worker function: process one HDF5 file and return a record dict."""
    h5_path = Path(h5_path_str)
    root = Path(root_str)

    rel = h5_path.relative_to(root)
    parts = rel.parts
    split = parts[0] if len(parts) >= 1 else "unknown_split"
    task = parts[1] if len(parts) >= 2 else "unknown_task"
    episode_stem = h5_path.stem

    mp4_path = h5_path.with_suffix(".mp4")
    has_mp4 = mp4_path.exists()

    try:
        meta = _read_hdf5_meta(h5_path)
        error = ""
    except Exception as exc:  # noqa: BLE001
        meta = {
            "num_frames": -1,
            "has_confidences": False,
            "num_transform_keys": 0,
            "llm_type": "",
            "which_llm_description": "",
            "llm_description": "",
            "llm_description2": "",
            "active_prompt": "",
        }
        error = f"{type(exc).__name__}: {exc}"

    episode_uid = f"{split}/{task}/{episode_stem}"
    return {
        "episode_uid": episode_uid,
        "split": split,
        "task": task,
        "episode_stem": episode_stem,
        "hdf5_path": h5_path_str,
        "mp4_path": str(mp4_path),
        "mp4_exists": has_mp4,
        "error": error,
        **meta,
    }


def main() -> None:
    args = parse_args()
    root = Path(args.egodex_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"egodex_root not found: {root}")

    h5_files = sorted(root.rglob("*.hdf5"))
    total_h5 = len(h5_files)
    start_time = time.perf_counter()

    num_workers = args.num_workers
    if num_workers == 0:
        num_workers = os.cpu_count() or 4

    print("[index_egodex_dataset] start", flush=True)
    print(f"  root: {root}", flush=True)
    print(f"  total_hdf5: {total_h5}", flush=True)
    print(f"  num_workers: {num_workers}", flush=True)

    records: list[dict[str, Any]] = []
    split_counter: dict[str, int] = {}
    task_counter: dict[str, int] = {}
    missing_mp4 = 0

    if num_workers == 1:
        # Serial mode (original behavior)
        progress = tqdm(h5_files, total=total_h5, desc="Indexing EgoDex", unit="file", dynamic_ncols=True)
        for idx, h5_path in enumerate(progress, start=1):
            rec = _process_single_h5(str(h5_path), str(root))
            records.append(rec)
            if not rec["mp4_exists"]:
                missing_mp4 += 1
                if args.strict_pair:
                    raise FileNotFoundError(f"Paired mp4 not found for {rec['hdf5_path']}")
            split_counter[rec["split"]] = split_counter.get(rec["split"], 0) + 1
            task_counter[rec["task"]] = task_counter.get(rec["task"], 0) + 1
            if args.progress_every > 0 and (idx % args.progress_every == 0 or idx == total_h5):
                progress.set_postfix(missing_mp4=missing_mp4, refresh=False)
        progress.close()
    else:
        # Parallel mode
        h5_path_strs = [str(p) for p in h5_files]
        root_str = str(root)
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(_process_single_h5, p, root_str): i
                for i, p in enumerate(h5_path_strs)
            }
            results_by_index: dict[int, dict[str, Any]] = {}
            progress = tqdm(
                as_completed(futures), total=total_h5, desc="Indexing EgoDex (parallel)", unit="file", dynamic_ncols=True
            )
            for future in progress:
                idx = futures[future]
                rec = future.result()
                results_by_index[idx] = rec
                if not rec["mp4_exists"]:
                    missing_mp4 += 1
                if args.progress_every > 0:
                    progress.set_postfix(missing_mp4=missing_mp4, refresh=False)
            progress.close()

        # Restore original sorted order
        records = [results_by_index[i] for i in range(total_h5)]
        for rec in records:
            split_counter[rec["split"]] = split_counter.get(rec["split"], 0) + 1
            task_counter[rec["task"]] = task_counter.get(rec["task"], 0) + 1

        if args.strict_pair and missing_mp4 > 0:
            for rec in records:
                if not rec["mp4_exists"]:
                    raise FileNotFoundError(f"Paired mp4 not found for {rec['hdf5_path']}")

    summary = {
        "egodex_root": str(root),
        "num_hdf5": total_h5,
        "num_records": len(records),
        "missing_mp4_count": missing_mp4,
        "split_counts": dict(sorted(split_counter.items())),
        "task_counts_top20": dict(
            sorted(task_counter.items(), key=lambda kv: kv[1], reverse=True)[:20]
        ),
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

    print("[index_egodex_dataset] done")
    print(f"  root: {root}")
    print(f"  hdf5: {total_h5}")
    print(f"  elapsed: {_format_duration(time.perf_counter() - start_time)}")
    print(f"  missing_mp4: {missing_mp4}")
    print(f"  output_json: {out_json}")
    print(f"  output_jsonl: {out_jsonl}")


if __name__ == "__main__":
    main()
