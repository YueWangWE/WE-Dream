#!/usr/bin/env python3
"""Format the progress body for lam_progress.sh.

Reads two samples of "<shard_id>|<log line>" separated by a line of "===", taken
DT seconds apart, and prints the progress block.

Kept in its own file rather than inlined into the shell script: the report text
is full of apostrophes and quotes, and embedding it in python3 -c '...' silently
truncates the program at the first one.
"""

from __future__ import annotations

import os
import re
import sys

AVG    = int(os.environ.get("AVG_FRAMES", "8994"))
TOTAL  = int(os.environ.get("TOTAL_EP", "235174"))
MERGED = int(os.environ.get("MERGED", "0"))
PARTS  = int(os.environ.get("PARTS", "0"))
DT     = float(os.environ.get("DT", "0"))
DPARTS = int(os.environ.get("DPARTS", "-1"))  # episodes finished in the window

LINE = re.compile(
    r"Extracting:\s*(\d+)/(\d+).*?\[([\d:]+),\s*([\d.]+)s/ep,\s*ETA\s*(\d+)h(\d+)m"
)
ROWS = re.compile(r"rows=(\d+)")


def parse(block: list[str]) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for raw in block:
        if "|" not in raw:
            continue
        sid, line = raw.split("|", 1)
        m = LINE.search(line)
        if not m:
            continue
        r = ROWS.search(line)
        out[int(sid)] = dict(
            done=int(m.group(1)),
            tot=int(m.group(2)),
            spep=float(m.group(4)),
            eta=int(m.group(5)) + int(m.group(6)) / 60,
            rows=int(r.group(1)) if r else 0,
        )
    return out


def main() -> None:
    raw = sys.stdin.read().split("\n===\n")
    first = parse(raw[0].splitlines())
    second = parse(raw[1].splitlines()) if len(raw) > 1 else {}
    cur = second or first
    if not cur:
        print("  还没有 shard 写出进度行（作业刚起？）")
        return

    n = len(cur)
    done_ep = sum(s["done"] for s in cur.values())
    # One cumulative value per shard, summed across shards -- never across lines.
    rows = sum(s["rows"] for s in cur.values())

    print(f"进度   {done_ep:,} / {TOTAL:,} episode  ({done_ep/TOTAL*100:.2f}%)   shard 数 {n}")
    print(f"       已提取 {rows/1e8:.2f} 亿行 / 约 {TOTAL*AVG/1e8:.1f} 亿"
          f"  ·  part 文件 {PARTS:,}  ·  已合并 shard {MERGED}/{n}")

    # Prefer the part-file delta; fall back to the log delta if unavailable.
    de = DPARTS if DPARTS >= 0 else (
        done_ep - sum(s["done"] for s in first.values()) if second else 0)
    usable = DT > 0 and de > 0

    print()
    if usable:
        eph = de / DT * 3600
        print(f"实测   {DT:.0f} 秒采样窗口内完成 {de:,} 个 episode")
        print(f"       {eph:,.0f} ep/h  ·  {eph*AVG/3600:,.0f} 行/s 全局  ·  {eph*AVG/3600/n:.0f} 行/s/GPU")
        print(f"       均速剩余 {(TOTAL-done_ep)/eph:.1f} h")
    else:
        print("实测   采样窗口内无 episode 完成，加大 SAMPLE_SEC 再看")

    # Two ingredients for a per-shard ETA. The interval rate says how fast the
    # cluster is going *now* -- the s/ep each shard prints is an average since
    # its own start, so it still carries model load and cold cache and reads
    # pessimistic for hours. The ratio of a shard's s/ep to the median says how
    # heavy its episodes are, a stable property of the data. Using each shard's
    # own interval rate would be far too noisy: in a minute a shard finishes
    # about one episode.
    spep_med = sorted(s["spep"] for s in cur.values())[n // 2]
    if usable:
        live = DT * n / de          # seconds per episode, per shard, right now
        for s in cur.values():
            s["eta_live"] = (s["tot"] - s["done"]) * live * (s["spep"] / spep_med) / 3600
    key = "eta_live" if usable else "eta"

    eta = sorted(s[key] for s in cur.values())
    spep = sorted(s["spep"] for s in cur.values())
    q = lambda a, p: a[int(p * (len(a) - 1))]  # noqa: E731

    print()
    src = "实测速度 × 各 shard 相对难度" if usable else "各 shard 累积均速，偏保守"
    print(f"剩余   木桶 = 最慢 shard {eta[-1]:.0f} h   中位 {q(eta,.5):.0f} h"
          f"   最快 {eta[0]:.0f} h   （{src}）")
    print(f"       累积均速 {spep[0]:.0f}~{spep[-1]:.0f} s/ep（中位 {q(spep,.5):.0f}），"
          f"差异来自视频长度与分辨率")

    slow = sorted(cur.items(), key=lambda kv: -kv[1][key])[:5]
    print("       拖尾 " + "  ".join(
        f"#{i}({s[key]:.0f}h,{s['done']}/{s['tot']})" for i, s in slow))

    stalled = [i for i, s in cur.items() if s["done"] == 0]
    if stalled:
        print(f"       !! {len(stalled)} 个 shard 一个 episode 都没完成: {sorted(stalled)[:10]}")


if __name__ == "__main__":
    main()
