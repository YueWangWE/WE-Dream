#!/usr/bin/env python3
"""One-screen progress for the redistributed Step 3 run (submit_worldengine_v25_lam_redist.sh).

lam_progress.sh and lam_shard_status.py both only look at shard_<id>_parts/, so
against a redistribute run they report a frozen 55,522 / 23.6% forever -- the new
work lands in redist_shards/redist_<k>_parts/ instead. This is the same report
for that layout.

    scripts/data/lam_redist_progress.py                 # ~90 s (samples twice)
    watch -n 600 scripts/data/lam_redist_progress.py
    JOB=423 SAMPLE_SEC=120 scripts/data/lam_redist_progress.py   # 只看某个作业

Workers are matched by job *name*, so a node resumed under a new array id still
shows up. Counting 100k+ part files twice takes ~80 s on cachefs on top of
SAMPLE_SEC, so `watch -n 30` effectively refreshes every ~3-4 min, not 30 s.

Re-splitting the backlog after changing the worker allocation means ROUND_BASE must be reset to the redist part count at that moment, or
this round's percentage starts wherever the previous one ended.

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
# Select by job name, not job id: resuming a node that died (see
# ALLOW_PARTIAL_ARRAY in submit_worldengine_v25_lam_redist.sh) puts it under a
# fresh array id, so a hardcoded id silently under-reports RUNNING and drops
# that node from the list. Set JOB=<id[,id]> to narrow it back down.
JOB_NAME = os.environ.get("JOB_NAME", "we25_redist")
JOB = os.environ.get("JOB", "")
SAMPLE_SEC = int(os.environ.get("SAMPLE_SEC", "90"))
SLURM_LOGS = Path(os.environ.get("SLURM_LOGS", "/mnt/cachefs/boqianli/slurm_logs"))
# Episodes finished before any redistribute round, living in shard_<id>_parts/.
PRIOR_DONE = int(os.environ.get("PRIOR_DONE", "55522"))
# Parts already in redist_shards/ when *this* round started. Worker k keeps its
# parts dir across rounds, so these stay put; without subtracting them the round
# reads as instantly ~85% done. The 112- and 136-worker rounds left 154,055.
ROUND_BASE = int(os.environ.get("ROUND_BASE", "154055"))
TOTAL_EP = int(os.environ.get("TOTAL_EP", "235174"))
# Minutes of log silence after which a worker counts as dead rather than slow.
STALE_MIN = float(os.environ.get("STALE_MIN", "20"))
# Mean num_frames over the episodes still to do. Measured, not estimated: the
# 35,499 episodes the 112-worker round produced hold 354,360,826 rows.
AVG_FRAMES = int(os.environ.get("AVG_FRAMES", "9982"))

OUT_DIR = SHARD_DIR / "redist_shards"
LIST_DIR = SHARD_DIR / "redist_lists"

LINE_RE = re.compile(
    r"Extracting:\s*(\d+)/(\d+).*?\[([\d:]+),\s*([\d.]+)s/ep,\s*ETA\s*(\d+)h(\d+)m",
)


SELECT = ["-j", JOB] if JOB else ["--name", JOB_NAME]


def sq(*args: str) -> str:
    try:
        return subprocess.run(["squeue", *SELECT, *args], capture_output=True,
                              text=True, timeout=30).stdout.strip()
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


def worker_lines() -> tuple[dict[int, tuple[int, int, float, int]],
                            dict[int, tuple[float, int, int]]]:
    """({alive: (done, total, s/ep, eta_min)}, {dead: (idle_min, done, total)}).

    A worker whose node dies leaves its log frozen mid-progress, and its last
    tqdm line keeps reporting whatever ETA it had at that moment -- which then
    pins the "slowest worker" figure forever. Split them out by log mtime: an
    episode takes 2-3 min, so nothing alive stays silent for STALE_MIN.
    """
    out: dict[int, tuple[int, int, float, int]] = {}
    dead: dict[int, tuple[float, int, int]] = {}
    if not OUT_DIR.is_dir():
        return out, dead
    # Narrowing the width (136 -> 128 when fluence4 went out for maintenance)
    # leaves the retired workers' logs behind, frozen at their last line. They
    # are not stalled -- their backlog was handed to the surviving workers by
    # the re-split -- so counting them would invent a permanent phantom debt.
    width = len(list(LIST_DIR.glob("list_*.txt"))) if LIST_DIR.is_dir() else 0
    now = time.time()
    for lp in OUT_DIR.glob("redist_*.log"):
        stem = lp.stem[len("redist_"):]
        if not stem.isdigit():
            continue
        if width and int(stem) >= width:
            continue
        try:
            idle_min = (now - lp.stat().st_mtime) / 60.0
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
        if not m:
            continue
        if idle_min > STALE_MIN:
            dead[int(stem)] = (idle_min, int(m.group(1)), int(m.group(2)))
        else:
            out[int(stem)] = (int(m.group(1)), int(m.group(2)),
                              float(m.group(4)),
                              int(m.group(5)) * 60 + int(m.group(6)))
    return out, dead


def fmt_h(minutes: float) -> str:
    return f"{minutes / 60:.0f} h"


def _secs(t: str) -> int:
    """squeue %M ([days-]HH:MM:SS or MM:SS) to seconds; 0 if unparsable."""
    try:
        days, _, rest = t.rpartition("-")
        parts = [int(x) for x in rest.split(":")]
        while len(parts) < 3:
            parts.insert(0, 0)
        return (int(days or 0) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2])
    except Exception:  # noqa: BLE001
        return 0


def main() -> int:
    running = len([x for x in sq("-h", "-t", "RUNNING").splitlines() if x])
    pending = len([x for x in sq("-h", "-t", "PENDING").splitlines() if x])
    times = [x for x in sq("-h", "-t", "RUNNING", "-o", "%M").split() if x]
    elapsed = max(times, key=_secs) if times else "n/a"
    nodes = " ".join(sorted(set(sq("-h", "-t", "RUNNING", "-o", "%N").split())))
    # Resumed nodes live under their own array id; show every one in play.
    ids = sorted({x.split("_")[0] for x in
                  sq("-h", "-t", "RUNNING", "-o", "%i").split() if x})
    label = JOB if JOB else ",".join(ids) if ids else JOB_NAME

    n_lists = len(list(LIST_DIR.glob("list_*.txt"))) if LIST_DIR.is_dir() else 0
    round_total = 0
    if LIST_DIR.is_dir():
        for lp in LIST_DIR.glob("list_*.txt"):
            with lp.open() as fh:
                round_total += sum(1 for line in fh if line.strip())

    print(f"job {label}   RUNNING {running}   PENDING {pending}   已跑 {elapsed}")
    if nodes:
        print(f"  节点: {nodes}")

    p0 = count_parts()
    t0 = time.time()
    time.sleep(SAMPLE_SEC)
    p1 = count_parts()
    dt = time.time() - t0
    dp = p1 - p0

    merged = len(list(OUT_DIR.glob("redist_*.parquet"))) if OUT_DIR.is_dir() else 0
    wl, dead = worker_lines()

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
        print(f"       拖尾 {tail}   (仅统计存活的 {len(wl)} 个)")
    if dead:
        ks = sorted(dead)
        span = f"#{ks[0]}~#{ks[-1]}" if len(ks) > 3 else " ".join(f"#{k}" for k in ks)
        backlog = sum(tot - done for _, done, tot in dead.values())
        quiet = min(v[0] for v in dead.values())
        print(f"停滞   {len(dead)} 个 worker 已静默 >{quiet:.0f} 分钟："
              f"{span}   欠 {backlog:,} 个 episode")
        print(f"       这些不在上面的木桶里。已落盘部分安全，重跑时 --resume 会跳过；"
              f"补跑见 ALLOW_PARTIAL_ARRAY=1")
    elif wl and len(wl) != n_lists:
        print(f"       ⚠ 只有 {len(wl)}/{n_lists} 个 worker 在打进度行")
    print("-" * 64)

    # A worker that dies leaves no redist_<k>.parquet, and merge_lam_final.py then
    # silently falls back to its parts dir -- so surface failures loudly here.
    fails = 0
    try:
        sa = subprocess.run(["sacct", "-j", JOB or ",".join(ids),
                             "--format=JobID,State", "-n"],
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
