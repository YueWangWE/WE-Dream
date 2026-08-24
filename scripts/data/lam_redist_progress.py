#!/usr/bin/env python3
"""One-screen progress for the redistributed Step 3 run (submit_worldengine_v25_lam_redist.sh).

lam_progress.sh and lam_shard_status.py both only look at shard_<id>_parts/, so
against a redistribute run they report a frozen 55,522 / 23.6% forever -- the new
work lands in redist_shards/redist_<k>_parts/ instead. This is the same report
for that layout.

    scripts/data/lam_redist_progress.py                 # ~90 s (samples twice)
    watch -n 600 scripts/data/lam_redist_progress.py
    JOB=362 SAMPLE_SEC=120 scripts/data/lam_redist_progress.py

Re-splitting the backlog after changing the worker allocation
means ROUND_BASE must be reset to the redist part count at that moment, or this
round's percentage starts wherever the previous one ended.

Rate comes from counting part files twice, not from the rows= field: each log
line carries that worker's *cumulative* row count, so summing matches inflates
the total by however many lines the log has. A part file also appears atomically
when an episode finishes, whereas the tqdm line is buffered and lags.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

SHARD_DIR = Path(os.environ.get(
    "SHARD_DIR",
    "/mnt/cachefs/boqianli/projects/psi-brain/code/DreamZero-private"
    "/data/worldengine_v25/manifests/lam_shards",
))
JOB = os.environ.get("JOB", "362")
SAMPLE_SEC = int(os.environ.get("SAMPLE_SEC", "90"))
SLURM_LOGS = Path(os.environ.get("SLURM_LOGS", "/mnt/cachefs/boqianli/slurm_logs"))
# Episodes finished before any redistribute round, living in shard_<id>_parts/.
PRIOR_DONE = int(os.environ.get("PRIOR_DONE", "55522"))
# Parts already in redist_shards/ when *this* round started. The 112-worker
# round left 35,499 there, and they stay (worker k keeps its parts dir across
# rounds), so without subtracting them this round reads as instantly 25% done.
ROUND_BASE = int(os.environ.get("ROUND_BASE", "35499"))
TOTAL_EP = int(os.environ.get("TOTAL_EP", "235174"))
# Mean num_frames over the episodes still to do. Measured, not estimated: the
# 35,499 episodes the 112-worker round produced hold 354,360,826 rows.
AVG_FRAMES = int(os.environ.get("AVG_FRAMES", "9982"))

OUT_DIR = SHARD_DIR / "redist_shards"
LIST_DIR = SHARD_DIR / "redist_lists"

LINE_RE = re.compile(
    r"Extracting:\s*(\d+)/(\d+).*?\[([\d:]+),\s*([\d.]+)s/ep,\s*ETA\s*(\d+)h(\d+)m",
)


def sq(*args: str) -> str:
    try:
        return subprocess.run(["squeue", *args], capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def count_parts() -> int:
    """Total part files under redist_shards/, via scandir (fast on 180k files)."""
    n = 0
    try:
        for entry in os.scandir(OUT_DIR):
            if entry.is_dir() and entry.name.endswith("_parts"):
                with os.scandir(entry.path) as it:
                    n += sum(1 for e in it if e.name.startswith("part_"))
    except FileNotFoundError:
        return 0
    return n


def worker_lines() -> dict[int, tuple[int, int, float, int]]:
    """{worker: (done, total, sec_per_ep, tqdm_eta_min)} from each log's last line."""
    out: dict[int, tuple[int, int, float, int]] = {}
    if not OUT_DIR.is_dir():
        return out
    for lp in OUT_DIR.glob("redist_*.log"):
        stem = lp.stem[len("redist_"):]
        if not stem.isdigit():
            continue
        try:
            with lp.open("rb") as fh:
                fh.seek(0, os.SEEK_END)
                fh.seek(max(0, fh.tell() - 4000))
                tail = fh.read().decode("utf-8", "replace")
        except OSError:
            continue
        m = None
        for chunk in tail.replace("\r", "\n").split("\n"):
            got = LINE_RE.search(chunk)
            if got:
                m = got
        if m:
            out[int(stem)] = (int(m.group(1)), int(m.group(2)),
                              float(m.group(4)),
                              int(m.group(5)) * 60 + int(m.group(6)))
    return out


def fmt_h(minutes: float) -> str:
    return f"{minutes / 60:.0f} h"


def main() -> int:
    running = len([x for x in sq("-j", JOB, "-h", "-t", "RUNNING").splitlines() if x])
    pending = len([x for x in sq("-j", JOB, "-h", "-t", "PENDING").splitlines() if x])
    elapsed = (sq("-j", JOB, "-h", "-t", "RUNNING", "-o", "%M").splitlines() or ["n/a"])[0]
    nodes = " ".join(sorted(set(sq("-j", JOB, "-h", "-t", "RUNNING", "-o", "%N").split())))

    n_lists = len(list(LIST_DIR.glob("list_*.txt"))) if LIST_DIR.is_dir() else 0
    round_total = 0
    if LIST_DIR.is_dir():
        for lp in LIST_DIR.glob("list_*.txt"):
            with lp.open() as fh:
                round_total += sum(1 for line in fh if line.strip())

    print(f"job {JOB}   RUNNING {running}   PENDING {pending}   已跑 {elapsed}")
    if nodes:
        print(f"  节点: {nodes}")

    p0 = count_parts()
    t0 = time.time()
    time.sleep(SAMPLE_SEC)
    p1 = count_parts()
    dt = time.time() - t0
    dp = p1 - p0

    merged = len(list(OUT_DIR.glob("redist_*.parquet"))) if OUT_DIR.is_dir() else 0
    wl = worker_lines()

    print("-" * 64)
    # p1 counts every part in redist_shards/, including whatever earlier rounds
    # left behind; only p1 - ROUND_BASE belongs to the list files this round got.
    this_round = p1 - ROUND_BASE
    pct = 100.0 * this_round / max(round_total, 1)
    print(f"本轮   {this_round:,} / {round_total:,} episode  ({pct:.2f}%)   "
          f"{n_lists} worker  ·  已收工 {merged}/{n_lists}")
    tot = PRIOR_DONE + p1
    print(f"总体   {tot:,} / {TOTAL_EP:,}  ({100.0 * tot / TOTAL_EP:.2f}%)   "
          f"← 含 shard_parts {PRIOR_DONE:,} + 上轮 {ROUND_BASE:,}")
    print()

    if dp > 0:
        eph = dp / dt * 3600
        rows_s = eph * AVG_FRAMES / 3600
        alive = max(running * 8, 1)
        print(f"实测   {dt:.0f}s 内完成 {dp} 个 episode")
        print(f"       {eph:,.0f} ep/h  ·  {rows_s:,.0f} 帧/s 全局  ·  "
              f"{rows_s / alive:,.1f} 帧/s/GPU  ·  {alive * dt / dp:,.0f} s/ep/GPU")
        left = round_total - this_round
        print(f"       按此速度剩余 {left / eph:.1f} h（均速，实际看下面木桶）")
    else:
        print(f"实测   {dt:.0f}s 内无新增 episode（单个 episode 约 2-3 分钟，"
              f"把 SAMPLE_SEC 调大些）")
    print()

    if wl:
        etas = sorted(wl.items(), key=lambda kv: -kv[1][3])
        spe = sorted(v[2] for v in wl.values())
        mid = spe[len(spe) // 2]
        print(f"剩余   木桶 = 最慢 worker {fmt_h(etas[0][1][3])}   "
              f"中位 {fmt_h(etas[len(etas) // 2][1][3])}   "
              f"最快 {fmt_h(etas[-1][1][3])}   (tqdm 自报，基于各自累计均速)")
        print(f"       累计 {spe[0]:.0f}~{spe[-1]:.0f} s/ep（中位 {mid:.0f}），"
              f"差异来自 episode 时长")
        tail = "  ".join(
            f"#{k}({v[3] / 60:.0f}h,{v[0]}/{v[1]})" for k, v in etas[:5]
        )
        print(f"       拖尾 {tail}")
        if len(wl) != n_lists:
            print(f"       ⚠ 只有 {len(wl)}/{n_lists} 个 worker 在打进度行")
    print("-" * 64)

    # A worker that dies leaves no redist_<k>.parquet, and merge_lam_final.py then
    # silently falls back to its parts dir -- so surface failures loudly here.
    fails = 0
    try:
        sa = subprocess.run(["sacct", "-j", JOB, "--format=JobID,State", "-n"],
                            capture_output=True, text=True, timeout=30).stdout
        fails = len(re.findall(r"FAILED|TIMEOUT|OUT_OF_ME|CANCELLED", sa, re.I))
    except Exception:  # noqa: BLE001
        pass
    novid = tb = 0
    if OUT_DIR.is_dir():
        for lp in OUT_DIR.glob("redist_*.log"):
            try:
                txt = lp.read_text("utf-8", "replace")
            except OSError:
                continue
            novid += txt.count("cannot open video")
            tb += len(re.findall(r"Traceback|CUDA out of memory", txt))
    print(f"异常   FAILED/TIMEOUT/OOM 的 task: {fails}  ·  Traceback/OOM: {tb}  "
          f"·  cannot open video: {novid}")
    if novid or tb:
        print("       ↑ 非零就去 grep 具体是哪些 worker；丢的 episode 只有 Step 3.5 能查出来")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
