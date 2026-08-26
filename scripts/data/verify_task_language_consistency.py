#!/usr/bin/env python3
"""Cross-check task language between the handaction and latentaction builds of each data source.

The two representations of a source were produced independently, so `episode_index` is not a
reliable join key (the filtering differs). The parquet files carry `source_episode_uid`, which
identifies the original video; that is what we align on.

For every dataset we also verify internal consistency:
  * one `source_episode_uid` / `annotation.task` / `task_index` per episode parquet
  * `annotation.task` matches `meta/episodes.jsonl`
  * `task_index` resolves to the same string in `meta/tasks.jsonl`
  * `source_episode_uid` is unique across episodes

Usage:
    python scripts/data/verify_task_language_consistency.py [--root DIR] [--workers N]
                                                           [--cache DIR] [--pairs egodex,480,360]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

COLUMNS = ["source_episode_uid", "annotation.task", "task_index", "episode_index"]

PAIRS = {
    "egodex": ("egodex_handaction", "egodex_latentaction"),
    "480": ("egoverse_aria_scale_480_handaction", "egoverse_480_latentaction"),
    "360": ("egoverse_mecka_bimanual_360_handaction", "egoverse_360_latentaction"),
}


def scan_one(path: str) -> dict:
    """Extract per-episode fields from one parquet, flagging any within-episode variation."""
    try:
        table = pq.ParquetFile(path).read(columns=COLUMNS)
    except Exception as exc:  # noqa: BLE001 - want the path in the report, not a traceback
        return {"path": path, "error": f"{type(exc).__name__}: {exc}"}

    out = {"path": path, "n_rows": table.num_rows}
    for col in COLUMNS:
        values = table.column(col).to_pylist()
        uniq = set(values)
        out[col] = values[0] if values else None
        if len(uniq) != 1:
            out.setdefault("varying", {})[col] = sorted(uniq)[:4]
    return out


def scan_dataset(root: Path, name: str, workers: int, cache_dir: Path | None) -> dict:
    cache = cache_dir / f"{name}.json" if cache_dir else None
    if cache and cache.exists():
        print(f"[{name}] loading cache {cache}", flush=True)
        return json.loads(cache.read_text())

    files = sorted(str(p) for p in (root / name / "data").glob("chunk-*/episode_*.parquet"))
    print(f"[{name}] scanning {len(files)} parquet files with {workers} workers", flush=True)

    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, rec in enumerate(pool.map(scan_one, files, chunksize=64), 1):
            records.append(rec)
            if i % 25000 == 0:
                print(f"[{name}]   {i}/{len(files)}", flush=True)

    result = {"name": name, "records": records}
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(result))
        print(f"[{name}] cached to {cache}", flush=True)
    return result


def load_meta(root: Path, name: str) -> tuple[dict, dict, dict]:
    meta = root / name / "meta"
    info = json.loads((meta / "info.json").read_text())

    episodes = {}
    with open(meta / "episodes.jsonl") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                episodes[rec["episode_index"]] = rec

    tasks = {}
    with open(meta / "tasks.jsonl") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                tasks[rec["task_index"]] = rec["task"]

    return info, episodes, tasks


def audit_dataset(root: Path, name: str, scan: dict) -> dict:
    """Internal consistency of one dataset; returns uid -> task and episode_index -> task maps."""
    info, episodes, tasks = load_meta(root, name)
    records = scan["records"]

    problems: dict[str, list] = defaultdict(list)
    by_uid: dict[str, dict] = {}
    by_ep: dict[int, dict] = {}
    uid_dupes: dict[str, list] = defaultdict(list)

    for rec in records:
        if "error" in rec:
            problems["unreadable_parquet"].append(rec)
            continue
        if "varying" in rec:
            problems["varying_within_episode"].append(
                {"path": rec["path"], "varying": rec["varying"]}
            )

        ep = rec["episode_index"]
        uid = rec["source_episode_uid"]
        task = rec["annotation.task"]
        tidx = rec["task_index"]

        stem = Path(rec["path"]).stem  # episode_000123
        if ep != int(stem.split("_")[-1]):
            problems["episode_index_vs_filename"].append({"path": rec["path"], "field": ep})

        if uid is None:
            problems["missing_uid"].append(rec["path"])
        elif uid in by_uid:
            uid_dupes[uid].append(ep)
        else:
            by_uid[uid] = {"episode_index": ep, "task": task, "task_index": tidx}

        by_ep[ep] = {"uid": uid, "task": task, "task_index": tidx, "n_rows": rec["n_rows"]}

        meta_ep = episodes.get(ep)
        if meta_ep is None:
            problems["episode_missing_in_meta"].append(ep)
        else:
            if meta_ep["tasks"][0] != task:
                problems["parquet_task_vs_episodes_jsonl"].append(
                    {"episode_index": ep, "parquet": task, "episodes_jsonl": meta_ep["tasks"][0]}
                )
            if meta_ep["length"] != rec["n_rows"]:
                problems["length_vs_episodes_jsonl"].append(
                    {"episode_index": ep, "parquet": rec["n_rows"], "meta": meta_ep["length"]}
                )

        resolved = tasks.get(tidx)
        if resolved is None:
            problems["task_index_out_of_range"].append({"episode_index": ep, "task_index": tidx})
        elif resolved != task:
            problems["task_index_points_elsewhere"].append(
                {"episode_index": ep, "task_index": tidx, "resolved": resolved, "annotation": task}
            )

    for uid, eps in uid_dupes.items():
        problems["duplicate_uid"].append({"uid": uid, "extra_episodes": eps[:5]})

    return {
        "name": name,
        "info": info,
        "n_episodes_meta": len(episodes),
        "n_episodes_parquet": len(records),
        "n_tasks_jsonl": len(tasks),
        "by_uid": by_uid,
        "by_ep": by_ep,
        "problems": problems,
    }


def print_dataset_report(audit: dict) -> None:
    info = audit["info"]
    print(f"\n--- {audit['name']} ---")
    print(
        f"  info.json: total_episodes={info['total_episodes']} total_tasks={info['total_tasks']} "
        f"robot_type={info['robot_type']} action_dim={info['features']['action']['shape']}"
    )
    print(
        f"  episodes: parquet={audit['n_episodes_parquet']} meta={audit['n_episodes_meta']}  "
        f"tasks.jsonl rows={audit['n_tasks_jsonl']}  unique uid={len(audit['by_uid'])}"
    )
    if info["total_tasks"] != audit["n_tasks_jsonl"]:
        print(
            f"  NOTE  info.json total_tasks ({info['total_tasks']}) != rows in tasks.jsonl "
            f"({audit['n_tasks_jsonl']})"
        )

    problems = audit["problems"]
    if not problems:
        print("  OK  no internal inconsistencies")
        return
    for kind, items in sorted(problems.items()):
        print(f"  ISSUE  {kind}: {len(items)}")
        for item in items[:3]:
            print(f"           {item}")


def compare_pair(a: dict, b: dict) -> None:
    print("\n" + "=" * 100)
    print(f"PAIR  {a['name']}  vs  {b['name']}")
    print("=" * 100)

    ua, ub = set(a["by_uid"]), set(b["by_uid"])
    shared = ua & ub
    print(
        f"  source_episode_uid: A={len(ua)} B={len(ub)} shared={len(shared)} "
        f"A_only={len(ua - ub)} B_only={len(ub - ua)}"
    )

    if not shared:
        print("  WARNING  no shared source_episode_uid; the two builds cannot be aligned by uid")
        print(f"           sample A uid: {sorted(ua)[:3]}")
        print(f"           sample B uid: {sorted(ub)[:3]}")
        return

    mismatch = []
    ep_shift = Counter()
    tidx_delta = Counter()
    for uid in shared:
        ra, rb = a["by_uid"][uid], b["by_uid"][uid]
        if ra["task"] != rb["task"]:
            mismatch.append((uid, ra, rb))
        ep_shift[ra["episode_index"] == rb["episode_index"]] += 1
        tidx_delta[rb["task_index"] - ra["task_index"]] += 1

    print(
        f"  TASK LANGUAGE on shared uid: match={len(shared) - len(mismatch)} "
        f"mismatch={len(mismatch)} ({len(mismatch) / len(shared) * 100:.4f}%)"
    )
    for uid, ra, rb in mismatch[:5]:
        print(f"    uid={uid}")
        print(f"      A ep{ra['episode_index']}: {ra['task']!r}")
        print(f"      B ep{rb['episode_index']}: {rb['task']!r}")

    print(
        f"  episode_index agrees on shared uid: {ep_shift[True]} / {len(shared)}"
        f"  (differs on {ep_shift[False]})"
    )
    print(f"  task_index delta (B - A) top: {tidx_delta.most_common(5)}")

    # Naive episode_index join, for contrast with the uid join above.
    common_ep = set(a["by_ep"]) & set(b["by_ep"])
    ep_mismatch = sum(1 for e in common_ep if a["by_ep"][e]["task"] != b["by_ep"][e]["task"])
    print(
        f"  [contrast] naive episode_index join: common={len(common_ep)} "
        f"mismatch={ep_mismatch} ({ep_mismatch / max(1, len(common_ep)) * 100:.4f}%)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/mnt/cachefs/boqianli/projects/psi-brain/datasets"))
    parser.add_argument("--workers", type=int, default=min(64, os.cpu_count() or 8))
    parser.add_argument("--cache", type=Path, default=None, help="directory for per-dataset scan cache")
    parser.add_argument("--pairs", default="egodex,480,360", help=f"subset of {list(PAIRS)}")
    args = parser.parse_args()

    selected = [p.strip() for p in args.pairs.split(",") if p.strip()]
    unknown = [p for p in selected if p not in PAIRS]
    if unknown:
        parser.error(f"unknown pair(s) {unknown}; choose from {list(PAIRS)}")

    audits: dict[str, dict] = {}
    for key in selected:
        for name in PAIRS[key]:
            if name in audits:
                continue
            scan = scan_dataset(args.root, name, args.workers, args.cache)
            audits[name] = audit_dataset(args.root, name, scan)
            print_dataset_report(audits[name])

    for key in selected:
        a, b = PAIRS[key]
        compare_pair(audits[a], audits[b])

    total_mismatch = 0
    for key in selected:
        a, b = (audits[n] for n in PAIRS[key])
        shared = set(a["by_uid"]) & set(b["by_uid"])
        total_mismatch += sum(
            1 for uid in shared if a["by_uid"][uid]["task"] != b["by_uid"][uid]["task"]
        )

    print("\n" + "=" * 100)
    print(
        "RESULT: task language consistent across all shared source videos"
        if total_mismatch == 0
        else f"RESULT: {total_mismatch} shared source videos disagree on task language"
    )
    return 0 if total_mismatch == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
