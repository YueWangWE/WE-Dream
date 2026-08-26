#!/usr/bin/env python3
"""Progress for the three v25 subset Step 4+5 jobs.

    watch -n 30 python scripts/data/subset_step45_progress.py

Step 4 alternates between two very different phases and they need telling apart,
because one of them looks identical to a hang:

  prepare  Streams the whole 286 GB merged latent parquet through iter_batches
           (the single-file path has no row-group skipping), then does a pandas
           inner join. No files appear, no progress lines. 12 min alone, 21 min
           with three subsets running -- read bandwidth, not CPU.
  write    ~11.6 ep/s. Parquet + symlink per episode.

So "nothing happening" is only alarming if the newest parquet has also stopped
aging, which is what the phase column is derived from.

Batches whose episodes are all already on disk (a --resume run) fast-skip in a
couple of minutes without touching the latent file, so early progress after a
restart is much faster than the prepare rate suggests.

ETA assumes those two measured rates; it is a projection, not a promise.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

PROJ = Path("/mnt/cachefs/boqianli/projects/psi-brain/code/DreamZero-private")
LOGS = Path("/mnt/cachefs/boqianli/slurm_logs")
BATCH = 8000             # 20000 was OOM-killed at 937 GB RSS
# One 286 GB scan takes 12 min alone but only ~21 min with three running, i.e. a
# lone job gets 397 MB/s while three together get 680 MB/s. A single stream does
# not saturate the link, so the cost per scan is whichever binds: the single
# stream floor, or the shared bandwidth once k jobs contend for it.
SCAN_SOLO_S = 12 * 60    # measured: floor for one job, k=1
SCAN_BW_S = 7 * 60       # measured: 286 GB per job at the saturated ~680 MB/s
WRITE_EPS = 11.6         # measured over 3kh's full 16,521 newly written episodes

C = {"g": "\033[32m", "y": "\033[33m", "r": "\033[31m", "d": "\033[2m", "0": "\033[0m"}


def hms(sec: float) -> str:
    sec = max(0, int(sec))
    h, m = divmod(sec // 60, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m"


def squeue() -> dict[str, tuple[str, str, str]]:
    try:
        out = subprocess.run(
            ["squeue", "-u", os.environ.get("USER", ""), "-h",
             "-o", "%i|%j|%T|%M|%R"],
            capture_output=True, text=True, timeout=10).stdout
    except Exception:  # noqa: BLE001
        return {}
    d = {}
    for line in out.splitlines():
        p = line.split("|")
        if len(p) >= 5:
            d[p[0].strip()] = (p[2].strip(), p[3].strip(), p[4].strip())
    return d


def main() -> None:
    q = squeue()
    print(f"{time.strftime('%F %T')}")
    for jid, (st, el, nd) in sorted(q.items()):
        name = "训练" if "hand" in nd or jid == "465" else ""
        print(f"  {jid:>5}  {st:<8} {el:>9}  {nd}  {C['d']}{name}{C['0']}")
    print("-" * 76)

    # A cancelled-and-resubmitted subset leaves an older log behind; showing it
    # next to the live one just invites reading the wrong row. Keep, per subset,
    # whichever log is running, else the newest.
    keep: dict[str, Path] = {}
    for log in sorted(LOGS.glob("we25_sub45-*.log")):
        t = re.search(r"^ subset\s+(\S+)", log.read_text(errors="replace"), re.M)
        if not t:
            continue
        tag = t.group(1)
        prev = keep.get(tag)
        live = log.stem.split("-")[-1] in q
        if prev is None or live or (prev.stem.split("-")[-1] not in q
                                    and log.stat().st_mtime > prev.stat().st_mtime):
            keep[tag] = log

    rows = []
    for log in keep.values():
        jid = log.stem.split("-")[-1]
        txt = log.read_text(errors="replace")
        m = re.search(r"^ subset\s+(\S+)", txt, re.M)
        if not m:
            continue
        tag = m.group(1)
        n = int(re.search(r"^ episodes\s+(\d+)", txt, re.M).group(1))
        node = (re.search(r"^ node\s+(\S+)", txt, re.M) or [None, "?"])[1]

        out = PROJ / f"data/we25_{tag}_lerobot"
        data = out / "data"
        done = 0
        newest = 0.0
        if data.exists():
            chunks = sorted(c for c in data.iterdir() if c.is_dir())
            for i, ch in enumerate(chunks):
                last = i == len(chunks) - 1
                with os.scandir(ch) as it:
                    for e in it:
                        if not e.name.endswith(".parquet"):
                            continue
                        done += 1
                        # stat() on cachefs is slow enough to matter at 200k
                        # files; only the newest chunk can hold the newest file.
                        if last:
                            t = e.stat().st_mtime
                            if t > newest:
                                newest = t

        # Phase: writing only if a parquet was touched in the last 90 s.
        age = time.time() - newest if newest else 1e9
        stage = re.findall(r"^### ([^(]+)", txt, re.M)
        stage = stage[-1].strip() if stage else "-"
        alive = jid in q
        if not alive:
            ph = f"{C['g']}完成{C['0']}" if "Step 5" in stage or "门禁" in stage \
                 else f"{C['r']}已退出{C['0']}"
        elif "Step 5" in stage or "门禁" in stage:
            ph = f"{C['y']}{stage[:14]}{C['0']}"
        elif age < 90:
            ph = f"{C['g']}写入{C['0']}"
        else:
            ph = f"{C['y']}准备(扫描/join){C['0']}"

        pg = re.findall(r"batch (\d+): (\d+)/(\d+) \(([\d.]+) ep/s\)", txt)
        cur_b, rate = (int(pg[-1][0]), float(pg[-1][3])) if pg else (0, 0.0)
        nb = -(-n // BATCH)

        # Scans still owed: batches not yet started, plus half of one in flight.
        scans = (nb - min(cur_b + 1, nb)) + (0.5 if age >= 90 else 0.0)
        rows.append([tag, jid, node, done, n, cur_b + 1, nb, rate, ph, alive,
                     scans, max(0, n - done) / WRITE_EPS,
                     [l for l in txt.splitlines()
                      if re.search(r"FAIL|Traceback|MemoryError|oom-kill", l)]])

    # ETA has to look at all three jobs at once, because the scan is a shared
    # resource: a subset speeds up every time a smaller one finishes, so a fixed
    # per-batch cost overestimates the big one badly. Writes don't compete for
    # read bandwidth, so they overlap across jobs (still serial with the job's
    # own scans). Contention job j sees, averaged over its remaining scans: each
    # other job i overlaps for min(r_i, r_j) of them.
    live = [r for r in rows if r[9] and r[10] > 0]
    for r in rows:
        rj = r[10]
        if not (r[9] and r[3] < r[4]):
            r.append("")
            continue
        k = 1.0 + sum(min(o[10], rj) / rj for o in live if o is not r) if rj else 1.0
        r.append(hms(rj * max(SCAN_SOLO_S, k * SCAN_BW_S) + r[11]))

    order = {"3kh": 0, "8kh": 1, "18kh": 2}
    rows.sort(key=lambda r: order.get(r[0], 9))
    print(f"  {'子集':<6}{'节点':<10}{'进度':>18}{'':>3}{'批':>7}{'ep/s':>7}"
          f"  {'阶段':<16}{'剩余':>7}")
    for tag, jid, node, done, n, cb, nb, rate, ph, _al, _sc, _w, errs, eta in rows:
        pct = done / n * 100 if n else 0
        bar = "#" * int(pct / 5) + "." * (20 - int(pct / 5))
        print(f"  {tag:<6}{node:<10}{done:>8,}/{n:<8,}{pct:>5.1f}%"
              f"{cb:>4}/{nb:<3}{rate:>7.1f}  {ph:<16}{eta:>7}")
        print(f"  {C['d']}      [{bar}]{C['0']}")
        for e in errs[-2:]:
            print(f"  {C['r']}      ! {e.strip()[:88]}{C['0']}")

    print("-" * 76)
    print(f"  {C['d']}扫一遍 286 GB：独占 12 分钟（单流上限 397 MB/s），"
          f"k 档并发 max(12, 7k) 分钟（合计 680 MB/s）+ 写入 11.6 ep/s{C['0']}")


if __name__ == "__main__":
    main()
