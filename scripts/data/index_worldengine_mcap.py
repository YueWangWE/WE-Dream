#!/usr/bin/env python3
"""Scan a directory of WorldEngine (Safari "Ara") ``*.mcap`` files and build an
episode index (one mcap == one episode).

Output records carry both the native ``mcap_path`` (used by the hand-action
extractor, which reads the mcap directly) and the planned ``mp4_path`` /
``mp4_exists`` fields (filled by ``export_worldengine_videos.py``). This lets the
downstream LAM-latent + LeRobot-convert scripts treat WorldEngine exactly like
EgoDex (``--frame_source mp4``).

Example:
    python scripts/data/index_worldengine_mcap.py \
      --mcap_root /mnt/beegfs/datasets/gt_wam_data/worldengine_data_sample \
      --output_json data/worldengine/index/worldengine_index.json \
      --output_jsonl data/worldengine/index/worldengine_index.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

import worldengine_mcap_utils as wu


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Scan WorldEngine mcap root and build episode index.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mcap_root", required=True, help="Directory containing *.mcap files.")
    p.add_argument(
        "--output_json", default="data/worldengine/index/worldengine_index.json",
        help="Output JSON index path.",
    )
    p.add_argument(
        "--output_jsonl", default="data/worldengine/index/worldengine_index.jsonl",
        help="Output JSONL index path.",
    )
    p.add_argument(
        "--video_topic", default=wu.DEFAULT_VIDEO_TOPIC,
        help="Egocentric video topic that defines the frame timeline.",
    )
    p.add_argument(
        "--mp4_root", default="",
        help="If set, planned mp4_path = <mp4_root>/<episode_uid>.mp4 (export target).",
    )
    p.add_argument(
        "--num_workers", type=int, default=0,
        help="Parallel workers. 0 = all CPU cores, 1 = serial.",
    )
    return p.parse_args()


def _process_one(mcap_path: str, video_topic: str, mp4_root: str) -> dict[str, Any]:
    try:
        rec = wu.read_episode_meta(mcap_path, video_topic=video_topic)
    except Exception as exc:  # noqa: BLE001
        rec = {
            "episode_uid": wu.stable_episode_uid(mcap_path),
            "mcap_path": mcap_path,
            "video_topic": video_topic,
            "embodiment": wu.EMBODIMENT,
            "has_front_camera": False,
            "num_frames": -1,
            "error": f"{type(exc).__name__}: {exc}",
        }
    uid = rec["episode_uid"]
    if mp4_root:
        rec["mp4_path"] = str(Path(mp4_root) / f"{uid}.mp4")
    else:
        rec["mp4_path"] = ""
    rec["mp4_exists"] = bool(rec["mp4_path"]) and os.path.exists(rec["mp4_path"])
    rec.setdefault("task_text", "")
    return rec


def main() -> None:
    args = parse_args()
    root = Path(args.mcap_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"mcap_root not found: {root}")

    mcaps = sorted(str(p) for p in root.rglob("*.mcap"))
    total = len(mcaps)
    print(f"[index_worldengine_mcap] root={root} total_mcap={total}", flush=True)
    if total == 0:
        raise RuntimeError(f"No *.mcap found under {root}")

    num_workers = args.num_workers or (os.cpu_count() or 4)
    records: list[dict[str, Any]] = []

    if num_workers == 1:
        for mp in tqdm(mcaps, desc="Indexing WorldEngine", unit="file"):
            records.append(_process_one(mp, args.video_topic, args.mp4_root))
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as ex:
            futs = {ex.submit(_process_one, mp, args.video_topic, args.mp4_root): i
                    for i, mp in enumerate(mcaps)}
            by_idx: dict[int, dict[str, Any]] = {}
            for fut in tqdm(as_completed(futs), total=total, desc="Indexing WorldEngine", unit="file"):
                by_idx[futs[fut]] = fut.result()
            records = [by_idx[i] for i in range(total)]

    n_ok = sum(1 for r in records if not r.get("error") and r.get("num_frames", 0) > 0)
    n_err = sum(1 for r in records if r.get("error"))
    total_frames = sum(int(r.get("num_frames", 0)) for r in records if r.get("num_frames", 0) > 0)
    devices: dict[str, int] = {}
    for r in records:
        devices[r.get("device_type", "")] = devices.get(r.get("device_type", ""), 0) + 1

    summary = {
        "mcap_root": str(root),
        "num_mcap": total,
        "num_ok": n_ok,
        "num_error": n_err,
        "total_frames": total_frames,
        "video_topic": args.video_topic,
        "device_types": devices,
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

    print("[index_worldengine_mcap] done")
    print(f"  ok={n_ok} error={n_err} total_frames={total_frames}")
    print(f"  device_types={devices}")
    print(f"  output_json={out_json}")
    print(f"  output_jsonl={out_jsonl}")


if __name__ == "__main__":
    main()
