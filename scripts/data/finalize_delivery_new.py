#!/usr/bin/env python3
"""Make a converted WorldEngine dataset self-contained and self-documenting.

Run this as the LAST step, after ``convert_lerobot_to_gear.py``. It solves the
two things that break when someone else runs the pipeline and ships you the
result:

1. **Symlinked videos.** Step 4 runs with ``--video_mode symlink``, so every
   ``videos/**/episode_*.mp4`` is a link into ``videos_down_lview/`` rather than
   a real file. Packaging tools disagree about what to do with those:

   | tool | default behaviour | self-contained? |
   |---|---|---|
   | ``tar -czf`` | stores the link itself | NO -- dangling on arrival |
   | ``tar -czhf`` | follows the link | yes |
   | ``rsync -a`` | preserves the link | NO |
   | ``rsync -aL`` | follows the link | yes |
   | ``rclone copy`` | **skips symlinks with a warning** | NO -- silently no videos |
   | ``zip -r`` | stores file contents | yes |

   ``--materialize`` replaces each symlink with a real copy so the directory is
   safe to ship with any tool. ``--check`` only reports.

2. **Diagnostics you cannot see.** The per-step reports live next to the index
   on the machine that did the processing. This script copies them into
   ``<dataset>/meta/pipeline_report/`` and writes a combined
   ``pipeline_report.json`` + human-readable ``PIPELINE_REPORT.md``, so the
   statistics travel with the data.

Examples:
    # Inspect before shipping (no writes to the video tree)
    python scripts/data/finalize_delivery_new.py \
      --dataset-path data/worldengine_new_latent_pretrain_lerobot \
      --index-dir data/worldengine_new/index --check

    # Make it self-contained and embed the reports
    python scripts/data/finalize_delivery_new.py \
      --dataset-path data/worldengine_new_latent_pretrain_lerobot \
      --index-dir data/worldengine_new/index --materialize
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Materialize symlinked videos and embed pipeline diagnostics.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dataset-path", required=True,
                   help="The LeRobot/GEAR dataset directory (Step 4/5 output).")
    p.add_argument("--index-dir", default="",
                   help="Directory holding the index + *_summary.json / *_verify_*.json "
                        "reports. Omit to skip report collection.")
    p.add_argument("--materialize", action="store_true",
                   help="Replace symlinked videos with real copies (makes the dataset "
                        "safe to package with any tool).")
    p.add_argument("--check", action="store_true",
                   help="Report only; never modify the video tree. Default when "
                        "--materialize is absent.")
    p.add_argument("--skip-report", action="store_true",
                   help="Skip collecting the diagnostics into meta/.")
    p.add_argument("--strict", action="store_true",
                   help="Exit non-zero if any step report is missing or reports "
                        "passed=false. Use this in the delivery gate.")
    return p.parse_args()


def _scan_videos(dataset: Path) -> dict[str, Any]:
    """Classify every episode video as real file / good symlink / dangling symlink."""
    videos_root = dataset / "videos"
    real: list[Path] = []
    links: list[Path] = []
    dangling: list[str] = []
    link_bytes = 0
    real_bytes = 0

    if videos_root.exists():
        for vp in sorted(videos_root.rglob("episode_*.mp4")):
            if vp.is_symlink():
                target = vp.resolve()
                if not target.exists():
                    dangling.append(f"{vp} -> {os.readlink(vp)}")
                    continue
                links.append(vp)
                link_bytes += target.stat().st_size
            elif vp.is_file():
                real.append(vp)
                real_bytes += vp.stat().st_size

    return {
        "num_real": len(real), "num_symlink": len(links), "num_dangling": len(dangling),
        "symlink_bytes": link_bytes, "real_bytes": real_bytes,
        "dangling_examples": dangling[:20],
        "_links": links, "_dangling": dangling,
    }


def _materialize(links: list[Path]) -> tuple[int, int]:
    """Replace each symlink with a real copy. Atomic per file, restartable."""
    done = 0
    copied_bytes = 0
    for i, vp in enumerate(links, start=1):
        target = vp.resolve()
        tmp = vp.with_suffix(vp.suffix + ".tmp")
        if tmp.exists():
            tmp.unlink()
        shutil.copy2(target, tmp)
        # os.replace over the symlink swaps in the real file atomically, so an
        # interrupted run never leaves a half-written episode in place.
        os.replace(tmp, vp)
        copied_bytes += vp.stat().st_size
        done += 1
        if i % 200 == 0 or i == len(links):
            print(f"  materialized {i}/{len(links)} ({copied_bytes / 2**30:.1f} GiB)",
                  flush=True)
    return done, copied_bytes


def _read_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:  # noqa: BLE001
        return {"_read_error": f"{type(exc).__name__}: {exc}"}


STEP_PATTERNS = {
    "step1_index": "*_summary.json",
    "step2_5_verify_mp4": "*_verify_mp4.json",
    "step3_5_verify_lam": "*_verify_lam.json",
}


def _collect_reports(dataset: Path, index_dir: Path) -> dict[str, Any]:
    """Copy the per-step reports into meta/pipeline_report/ and summarize them.

    A step whose report is absent is recorded as ``status: MISSING`` rather than
    omitted. Silently shipping a report that only covers 2 of the 3 steps is the
    exact failure this file exists to prevent: the reader cannot tell "step was
    clean" apart from "step was never reported".
    """
    dest = dataset / "meta" / "pipeline_report"
    dest.mkdir(parents=True, exist_ok=True)

    collected: dict[str, Any] = {}
    for key, pat in STEP_PATTERNS.items():
        srcs = sorted(index_dir.glob(pat))
        if not srcs:
            collected[key] = {
                "status": "MISSING",
                "expected_pattern": f"{index_dir}/{pat}",
            }
            continue
        entries = []
        for src in srcs:
            shutil.copy2(src, dest / src.name)
            payload = _read_json(dest / src.name)
            # The verify reports carry big per-episode lists; keep only the summary
            # in the combined file (the full copy sits next to it either way).
            summary = payload.get("summary", payload) if isinstance(payload, dict) else payload
            entries.append({"file": f"meta/pipeline_report/{src.name}", "summary": summary})
        # Only the verify steps carry a pass/fail verdict; the index summary is
        # pure statistics and has no `passed` key.
        status = "FAILED" if any(
            isinstance(e["summary"], dict) and e["summary"].get("passed") is False
            for e in entries
        ) else "OK"
        # Sharded runs legitimately produce several reports per step; keep every
        # one of them instead of letting the last glob hit overwrite the rest.
        collected[key] = dict(entries[0], status=status) if len(entries) == 1 else {
            "status": status, "num_files": len(entries), "files": entries,
        }
    return collected


def _step_verdicts(steps: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return (missing_steps, failed_steps) from the collected step reports."""
    missing: list[str] = []
    failed: list[str] = []
    for key, blob in steps.items():
        if not isinstance(blob, dict):
            continue
        if blob.get("status") == "MISSING":
            missing.append(key)
        elif blob.get("status") == "FAILED":
            failed.append(key)
    return missing, failed


def _episode_indices(root: Path, pattern: str) -> set[int]:
    out: set[int] = set()
    if root.exists():
        for p in root.rglob(pattern):
            stem = p.name.split(".")[0]
            tail = stem.rsplit("_", 1)[-1]
            if tail.isdigit():
                out.add(int(tail))
    return out


def _dataset_consistency(dataset: Path) -> list[str]:
    """Check that episode numbering is a contiguous 0..N-1 with no holes.

    Step 4 joins the index against the latent table with an inner join, so an
    episode whose latents are missing is dropped *silently* while every other
    episode keeps the index it was assigned from the input JSONL. That leaves a
    hole: `info.json` says N episodes but the files on disk are numbered around
    the gap, and a loader trusting `total_episodes` opens a file that is not
    there. Steps 4, 5 and 6 all exit 0 in that state, so this is the only place
    it gets caught.
    """
    issues: list[str] = []
    info = _read_json(dataset / "meta" / "info.json")
    data_idx = _episode_indices(dataset / "data", "episode_*.parquet")
    video_idx = _episode_indices(dataset / "videos", "episode_*.mp4")

    if not data_idx:
        return ["no episode_*.parquet found under data/"]

    expected = set(range(len(data_idx)))
    if data_idx != expected:
        holes = sorted(expected - data_idx)[:10]
        extra = sorted(data_idx - expected)[:10]
        issues.append(
            f"episode numbering is not contiguous 0..{len(data_idx) - 1}: "
            f"{len(expected - data_idx)} missing (e.g. {holes}), "
            f"{len(data_idx - expected)} out of range (e.g. {extra})"
        )

    if isinstance(info, dict):
        declared = info.get("total_episodes")
        if isinstance(declared, int) and declared != len(data_idx):
            issues.append(
                f"info.json total_episodes={declared} but {len(data_idx)} "
                f"episode parquet(s) on disk")

    missing_video = sorted(data_idx - video_idx)[:10]
    if missing_video:
        issues.append(f"{len(data_idx - video_idx)} episode(s) have no video "
                      f"(e.g. {missing_video})")

    ep_path = dataset / "meta" / "episodes.jsonl"
    if ep_path.exists():
        jsonl_idx: set[int] = set()
        with ep_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    jsonl_idx.add(int(json.loads(line).get("episode_index", -1)))
        if jsonl_idx != data_idx:
            issues.append(
                f"episodes.jsonl indices do not match the parquet files "
                f"({len(jsonl_idx - data_idx)} only in jsonl, "
                f"{len(data_idx - jsonl_idx)} only on disk)")
    return issues


def _dataset_stats(dataset: Path) -> dict[str, Any]:
    info = _read_json(dataset / "meta" / "info.json")
    stats: dict[str, Any] = {}
    if isinstance(info, dict) and "_read_error" not in info:
        feats = info.get("features", {})
        stats = {
            "total_episodes": info.get("total_episodes"),
            "total_frames": info.get("total_frames"),
            "fps": info.get("fps"),
            "splits": info.get("splits"),
            "action_shape": feats.get("action", {}).get("shape"),
            "state_shape": feats.get("observation.state", {}).get("shape"),
            "video_shape": next((v.get("shape") for k, v in feats.items()
                                 if k.startswith("observation.images.")), None),
        }

    ep_path = dataset / "meta" / "episodes.jsonl"
    if ep_path.exists():
        lengths: list[int] = []
        n_empty_task = 0
        tasks: set[str] = set()
        with ep_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                lengths.append(int(rec.get("length", 0)))
                ep_tasks = rec.get("tasks") or []
                if not ep_tasks or not str(ep_tasks[0]).strip():
                    n_empty_task += 1
                tasks.update(str(t) for t in ep_tasks)
        if lengths:
            import statistics
            stats["episodes_in_episodes_jsonl"] = len(lengths)
            stats["length_min"] = min(lengths)
            stats["length_max"] = max(lengths)
            stats["length_mean"] = round(statistics.fmean(lengths), 1)
            stats["sum_length"] = sum(lengths)
        stats["num_unique_tasks"] = len(tasks)
        stats["num_episodes_without_task"] = n_empty_task
        stats["example_tasks"] = sorted(tasks)[:10]

    for name in ("stats.json", "modality.json", "embodiment.json", "tasks.jsonl"):
        stats[f"has_{name}"] = (dataset / "meta" / name).exists()
    return stats


def _git_commit(project: Path) -> str:
    try:
        out = subprocess.run(["git", "-C", str(project), "rev-parse", "HEAD"],
                             capture_output=True, timeout=30)
        if out.returncode == 0:
            return out.stdout.decode().strip()
    except Exception:  # noqa: BLE001
        pass
    return "unknown"


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    v = report["videos"]
    d = report["dataset"]
    lines = [
        "# WorldEngine (new format) pipeline report",
        "",
        f"- generated: `{report['generated_utc']}`",
        f"- host: `{report['host']}`",
        f"- dataset: `{report['dataset_path']}`",
        f"- code commit: `{report['git_commit']}`",
        "",
    ]
    verdict = report.get("verdict")
    if verdict:
        lines += [
            "## Verdict",
            "",
            f"**{'OK' if verdict['ok'] else 'NOT OK'}**",
            "",
        ]
        if verdict["missing_steps"]:
            lines += [
                f"- MISSING step report(s): `{'`, `'.join(verdict['missing_steps'])}` "
                "-- these steps are unverified, not verified-clean.",
            ]
        if verdict["failed_steps"]:
            lines += [f"- FAILED step(s): `{'`, `'.join(verdict['failed_steps'])}`"]
        for msg in verdict.get("dataset_issues", []):
            lines += [f"- DATASET INCONSISTENCY: {msg}"]
        if verdict["ok"]:
            lines += ["- all expected step reports present and passing"]
        lines += [""]
    lines += [
        "## Dataset",
        "",
        "| field | value |",
        "|---|---|",
    ]
    for k in ("total_episodes", "total_frames", "fps", "action_shape", "state_shape",
              "video_shape", "length_min", "length_max", "length_mean",
              "num_unique_tasks", "num_episodes_without_task"):
        if k in d:
            lines.append(f"| {k} | {d[k]} |")
    lines += [
        "",
        "## Videos",
        "",
        "| field | value |",
        "|---|---|",
        f"| real files | {v['num_real']} |",
        f"| symlinks | {v['num_symlink']} |",
        f"| dangling symlinks | {v['num_dangling']} |",
        f"| self-contained | {'YES' if v['num_symlink'] == 0 and v['num_dangling'] == 0 else 'NO'} |",
        "",
    ]
    if v["num_symlink"]:
        lines += [
            "> This dataset still contains symlinked videos. Package it with a tool that",
            "> dereferences links (`tar -czhf`, `rsync -aL`, `zip -r`) or re-run this",
            "> script with `--materialize`. Plain `tar -czf` and `rclone copy` will NOT",
            "> carry the video content.",
            "",
        ]
    for key, blob in report.get("steps", {}).items():
        lines += [f"## {key}", ""]
        if blob.get("status") == "MISSING":
            lines += [f"**MISSING** -- no report matched `{blob.get('expected_pattern')}`.",
                      "This step was never reported; do not read it as passing.", ""]
            continue
        for ent in (blob.get("files") or [blob]):
            if blob.get("files"):
                lines += [f"`{ent.get('file')}`", ""]
            lines += ["```json",
                      json.dumps(ent.get("summary", {}), ensure_ascii=False, indent=2),
                      "```", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    dataset = Path(args.dataset_path).expanduser().resolve()
    if not dataset.exists():
        raise FileNotFoundError(f"dataset-path not found: {dataset}")

    print(f"[finalize] dataset={dataset}")
    vids = _scan_videos(dataset)
    print(f"  videos: real={vids['num_real']} symlink={vids['num_symlink']} "
          f"dangling={vids['num_dangling']}")
    if vids["num_dangling"]:
        print("  DANGLING symlinks (their targets are gone):")
        for ex in vids["dangling_examples"]:
            print(f"    {ex}")

    if args.materialize and vids["_links"]:
        need_gib = vids["symlink_bytes"] / 2**30
        free_gib = shutil.disk_usage(dataset).free / 2**30
        print(f"  materializing {vids['num_symlink']} symlink(s): "
              f"need ~{need_gib:.1f} GiB, free {free_gib:.1f} GiB")
        if free_gib < need_gib * 1.05:
            raise RuntimeError(
                f"not enough free space: need ~{need_gib:.1f} GiB, have {free_gib:.1f} GiB")
        done, copied = _materialize(vids["_links"])
        print(f"  materialized {done} file(s), {copied / 2**30:.1f} GiB")
        vids = _scan_videos(dataset)
        print(f"  re-scan: real={vids['num_real']} symlink={vids['num_symlink']} "
              f"dangling={vids['num_dangling']}")
    elif args.materialize:
        print("  nothing to materialize (no symlinks found)")

    report: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(),
        "python": platform.python_version(),
        "dataset_path": str(dataset),
        "git_commit": _git_commit(Path(__file__).resolve().parents[2]),
        "videos": {k: v for k, v in vids.items() if not k.startswith("_")},
        "dataset": _dataset_stats(dataset),
    }

    dataset_issues = _dataset_consistency(dataset)
    report["dataset_issues"] = dataset_issues
    for msg in dataset_issues:
        print(f"  DATASET INCONSISTENCY: {msg}")

    missing_steps: list[str] = []
    failed_steps: list[str] = []
    if not args.skip_report and args.index_dir:
        index_dir = Path(args.index_dir).expanduser().resolve()
        if index_dir.exists():
            steps = _collect_reports(dataset, index_dir)
            report["steps"] = steps
            missing_steps, failed_steps = _step_verdicts(steps)
            n_ok = len(steps) - len(missing_steps)
            print(f"  collected {n_ok}/{len(steps)} step report(s) from {index_dir}")
            for key in missing_steps:
                print(f"  WARNING: no report for {key} "
                      f"(expected {steps[key]['expected_pattern']}) -- "
                      f"this step is UNVERIFIED, not verified-clean")
            for key in failed_steps:
                print(f"  WARNING: {key} reports passed=false")
        else:
            missing_steps = list(STEP_PATTERNS)
            print(f"  WARNING: index-dir not found, skipping report collection: {index_dir}")
    report["verdict"] = {
        "ok": not missing_steps and not failed_steps and not dataset_issues,
        "missing_steps": missing_steps,
        "failed_steps": failed_steps,
        "dataset_issues": dataset_issues,
    }

    meta = dataset / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    out_json = meta / "pipeline_report.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    out_md = meta / "PIPELINE_REPORT.md"
    _write_markdown(out_md, report)

    print(f"  report -> {out_json}")
    print(f"  report -> {out_md}")

    self_contained = vids["num_symlink"] == 0 and vids["num_dangling"] == 0
    steps_ok = not missing_steps and not failed_steps
    print(f"\n[finalize] self_contained={self_contained} steps_ok={steps_ok} "
          f"dataset_consistent={not dataset_issues}")
    if missing_steps:
        print(f"  unverified step(s): {', '.join(missing_steps)}")
    if failed_steps:
        print(f"  failing step(s): {', '.join(failed_steps)}")
    if dataset_issues:
        print("  dataset issue(s):")
        for msg in dataset_issues:
            print(f"    {msg}")
    if args.strict and (not steps_ok or dataset_issues):
        raise SystemExit(1)
    if not self_contained:
        print("  Package with a dereferencing tool, or re-run with --materialize:")
        print(f"    tar -czhf dataset.tar.gz -C {dataset.parent} {dataset.name}   # note the 'h'")
        print(f"    rsync -aL {dataset}/ user@host:/dest/")
        print("  Plain 'tar -czf' / 'rsync -a' / 'rclone copy' will NOT carry video content.")
        if vids["num_dangling"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
