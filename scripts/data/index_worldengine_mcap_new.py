#!/usr/bin/env python3
"""Scan a directory of **new-format** WorldEngine ``*.mcap`` files and build an
episode index (one mcap == one episode).

Differences from ``index_worldengine_mcap.py`` (the old-delivery version):

* Language comes from the new per-second ``/description`` topic instead of the
  ``/session`` label ``task_description`` (which the new delivery leaves empty).
  The old label is still used as a fallback, so this script reads both formats.
* ``episode_uid`` strips the new ``_video`` filename suffix, making it equal to
  the vendor's ``external_session_id``. Collisions after stripping are a hard
  error rather than a silent overwrite.
* Records carry QC extras from the new ``seg_eval_metrics`` mcap metadata
  (``seg_passed``, ``seg_violation_rate``, ...); ``--drop_failed_segments``
  marks the vendor-failed ones so they never reach the GPU steps.

Output records keep the same field contract as before -- native ``mcap_path``
plus planned ``mp4_path`` / ``mp4_exists`` -- so the downstream export / LAM /
LeRobot scripts are reused unchanged.

Example:
    python scripts/data/index_worldengine_mcap_new.py \
      --mcap_root /mnt/beegfs/datasets/gt_wam_data/worldengine_newversion_sample \
      --output_jsonl data/worldengine_new/index/worldengine_index.jsonl \
      --mp4_root     data/worldengine_new/videos_down_lview \
      --num_workers 0
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

import worldengine_mcap_utils_new as wu


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Scan new-format WorldEngine mcap root and build an episode index.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mcap_root", required=True, help="Directory containing *.mcap files.")
    p.add_argument(
        "--output_jsonl", default="data/worldengine_new/index/worldengine_index.jsonl",
        help="Output JSONL index path (this is what every downstream step reads).",
    )
    p.add_argument(
        "--output_json", default="",
        help="Optional JSON copy of the same content (summary + records). Unused "
        "downstream; skip it on large runs, it just doubles the write.",
    )
    p.add_argument(
        "--summary_json", default="",
        help="Where to write the run statistics. Default: alongside --output_jsonl as "
        "'<stem>_summary.json'. This is the file to read when you cannot see the "
        "console output of the run (e.g. someone else processed the data).",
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
        "--task_text_mode", default="dominant", choices=list(wu.TASK_TEXT_MODES),
        help="How to collapse the per-second /description track into one episode "
        "string. 'dominant' = most frequent (ties broken by earliest).",
    )
    p.add_argument(
        "--uid_strip_suffix", default="_video",
        help="Filename-stem suffix stripped to form episode_uid. Empty string keeps "
        "the raw stem.",
    )
    p.add_argument(
        "--drop_failed_segments", action="store_true",
        help="Mark episodes whose seg_eval_metrics says passed!=1 with an error so "
        "the export/LAM steps skip them.",
    )
    p.add_argument(
        "--no_seg_metrics", action="store_true",
        help="Skip reading the seg_eval_metrics metadata record.",
    )
    p.add_argument(
        "--num_workers", type=int, default=0,
        help="Parallel workers. 0 = all CPU cores, 1 = serial.",
    )
    return p.parse_args()


def _process_one(
    mcap_path: str, video_topic: str, mp4_root: str, task_text_mode: str,
    strip_suffixes: tuple[str, ...], read_metrics: bool, drop_failed: bool,
) -> dict[str, Any]:
    try:
        rec = wu.read_episode_meta_new(
            mcap_path, video_topic=video_topic, task_text_mode=task_text_mode,
            strip_suffixes=strip_suffixes, read_metrics=read_metrics,
        )
    except Exception as exc:  # noqa: BLE001  -- one broken mcap must not abort the scan
        rec = {
            "episode_uid": wu.stable_episode_uid_new(mcap_path, strip_suffixes),
            "mcap_path": mcap_path,
            "video_topic": video_topic,
            "embodiment": wu.EMBODIMENT,
            "has_front_camera": False,
            "num_frames": -1,
            "error": f"{type(exc).__name__}: {exc}",
        }

    if drop_failed and not rec.get("error") and not rec.get("seg_passed", True):
        rec["error"] = "seg_eval_metrics: passed=0"

    uid = rec["episode_uid"]
    rec["mp4_path"] = str(Path(mp4_root) / f"{uid}.mp4") if mp4_root else ""
    rec["mp4_exists"] = bool(rec["mp4_path"]) and os.path.exists(rec["mp4_path"])
    rec.setdefault("task_text", "")
    return rec


def main() -> None:
    args = parse_args()
    root = Path(args.mcap_root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"mcap_root not found: {root}")

    strip_suffixes = (args.uid_strip_suffix,) if args.uid_strip_suffix else ()

    mcaps = sorted(str(p) for p in root.rglob("*.mcap"))
    total = len(mcaps)
    print(f"[index_worldengine_mcap_new] root={root} total_mcap={total}", flush=True)
    if total == 0:
        raise RuntimeError(f"No *.mcap found under {root}")

    num_workers = args.num_workers or (os.cpu_count() or 4)
    job = (args.video_topic, args.mp4_root, args.task_text_mode, strip_suffixes,
           not args.no_seg_metrics, args.drop_failed_segments)
    records: list[dict[str, Any]] = []

    if num_workers == 1:
        for mp in tqdm(mcaps, desc="Indexing WorldEngine(new)", unit="file"):
            records.append(_process_one(mp, *job))
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as ex:
            futs = {ex.submit(_process_one, mp, *job): i for i, mp in enumerate(mcaps)}
            by_idx: dict[int, dict[str, Any]] = {}
            for fut in tqdm(as_completed(futs), total=total,
                            desc="Indexing WorldEngine(new)", unit="file"):
                by_idx[futs[fut]] = fut.result()
            records = [by_idx[i] for i in range(total)]

    # episode_uid must be globally unique: it names the mp4, keys the latent
    # parquet and becomes source_episode_uid. Stripping "_video" could in
    # principle collide with a sibling non-video mcap, so fail loudly instead of
    # letting two episodes overwrite each other's mp4.
    by_uid: dict[str, list[str]] = defaultdict(list)
    for r in records:
        by_uid[r["episode_uid"]].append(r["mcap_path"])
    dupes = {u: paths for u, paths in by_uid.items() if len(paths) > 1}
    if dupes:
        preview = list(dupes.items())[:5]
        raise RuntimeError(
            f"episode_uid collision on {len(dupes)} uid(s) after stripping "
            f"{strip_suffixes!r}. Re-run with --uid_strip_suffix '' to keep raw "
            f"stems. Examples: {preview}"
        )

    ok_recs = [r for r in records if not r.get("error") and r.get("num_frames", 0) > 0]
    n_ok = len(ok_recs)
    n_err = sum(1 for r in records if r.get("error"))
    total_frames = sum(int(r["num_frames"]) for r in ok_recs)
    no_task = [r["episode_uid"] for r in records
               if not r.get("error") and not r.get("task_text", "")]
    multi_task = [r["episode_uid"] for r in records
                  if int(r.get("task_text_num_unique", 0)) > 1]
    seg_failed = [r["episode_uid"] for r in records if not r.get("seg_passed", True)]
    devices = Counter(r.get("device_type", "") for r in records)
    task_sources = Counter(r.get("task_text_source", "") for r in records)
    resolutions = Counter(f"{r.get('image_width')}x{r.get('image_height')}" for r in ok_recs)
    # Group errors by exception type so a systemic failure stands out from noise.
    err_kinds = Counter(str(r.get("error", "")).split(":")[0] for r in records if r.get("error"))
    err_examples = [{"episode_uid": r["episode_uid"], "error": r["error"]}
                    for r in records if r.get("error")][:20]

    frames = sorted(int(r["num_frames"]) for r in ok_recs)
    frame_stats: dict[str, Any] = {}
    if frames:
        import statistics

        def _pct(p: float) -> int:
            return frames[min(int(len(frames) * p), len(frames) - 1)]

        frame_stats = {
            "min": frames[0], "max": frames[-1],
            "mean": round(statistics.fmean(frames), 1), "median": _pct(0.5),
            "p01": _pct(0.01), "p99": _pct(0.99),
            # Episodes past this length are where the decord random-seek bug lived.
            "num_ge_11000_frames": sum(1 for n in frames if n >= 11000),
        }
    fps_vals = [float(r.get("fps", 0)) for r in ok_recs if r.get("fps")]
    fps_off = [r["episode_uid"] for r in ok_recs if abs(float(r.get("fps", 0)) - 30.0) > 1.0]

    summary = {
        "step": "1_index",
        "mcap_root": str(root),
        "output_jsonl": str(Path(args.output_jsonl).resolve()),
        "num_mcap": total,
        "num_ok": n_ok,
        "num_error": n_err,
        "total_frames": total_frames,
        "video_topic": args.video_topic,
        "task_text_mode": args.task_text_mode,
        "uid_strip_suffix": args.uid_strip_suffix,
        "drop_failed_segments": bool(args.drop_failed_segments),
        "num_missing_task_text": len(no_task),
        "num_multi_description": len(multi_task),
        "num_seg_eval_failed": len(seg_failed),
        "num_unique_task_text": len({r.get("task_text", "") for r in ok_recs}),
        "task_text_sources": dict(task_sources),
        "device_types": dict(devices),
        "resolutions": dict(resolutions),
        "frame_stats": frame_stats,
        "fps_mean": round(sum(fps_vals) / len(fps_vals), 4) if fps_vals else 0.0,
        "num_fps_off_30hz": len(fps_off),
        "error_kinds": dict(err_kinds),
        "examples": {
            "errors": err_examples,
            "missing_task_text": no_task[:20],
            "multi_description": multi_task[:20],
            "seg_eval_failed": seg_failed[:20],
            "fps_off_30hz": fps_off[:20],
        },
    }

    out_jsonl = Path(args.output_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_jsonl.with_suffix(out_jsonl.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, out_jsonl)

    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with out_json.open("w", encoding="utf-8") as f:
            json.dump({"summary": summary, "records": records}, f, ensure_ascii=False, indent=2)

    # Always persist the stats: whoever runs this may not be whoever reads the log.
    summary_path = (Path(args.summary_json) if args.summary_json
                    else out_jsonl.with_name(out_jsonl.stem + "_summary.json"))
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("[index_worldengine_mcap_new] done")
    print(f"  ok={n_ok} error={n_err} total_frames={total_frames}")
    print(f"  task_text_sources={dict(task_sources)} missing_task_text={len(no_task)} "
          f"multi_description={len(multi_task)}")
    print(f"  seg_eval_failed={len(seg_failed)} device_types={dict(devices)}")
    print(f"  frames: {frame_stats}")
    print(f"  output_jsonl={out_jsonl}")
    print(f"  summary_json={summary_path}")
    if no_task:
        print(f"  WARNING: {len(no_task)} episode(s) have no task text; they will fall back to "
              f"--task_text_fallback at the LeRobot step.")
    if multi_task:
        print(f"  WARNING: {len(multi_task)} episode(s) have a time-varying /description; "
              f"the vendor states this should not happen -- inspect them.")


if __name__ == "__main__":
    main()
