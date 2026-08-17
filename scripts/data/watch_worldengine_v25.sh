#!/usr/bin/env bash
# One-screen status for the v25 streaming pipeline (Step 2).
#
#   watch -c -n 120 scripts/data/watch_worldengine_v25.sh
#
# Nodes wedge silently: the task stays alive, Slurm keeps reporting RUNNING,
# and nothing lands in any log -- see PSI_BRAIN_SCALE_UP_NEW_NEW.md Step 2.
# The two symptoms together are the giveaway, so both are on screen: how long
# since that node last wrote a file, and its CPU load. Either one alone lies --
# load sits at 1-3 during the download phase of a perfectly healthy batch.
#
# Deliberately never walks the mp4 tree (~235k files at the end); segment
# counts come from the per-batch done-flags instead, which is both quicker and
# the same number.
set -uo pipefail

WORK="${WORK_ROOT:-/mnt/cachefs/boqianli/projects/psi-brain/datasets/worldengine-v25-work}"
STALE_MIN="${STALE_MIN:-150}"   # 无写入超过这么久 + 负载近 0 = 判定卡死
JOB="${JOB:-$(squeue -u "$USER" -h -n we25-pipe -o '%i' 2>/dev/null | head -1)}"

python3 - "$WORK" "$STALE_MIN" "$JOB" <<'PY'
import json, os, subprocess, sys, time
from pathlib import Path

work, stale_min, job = Path(sys.argv[1]), float(sys.argv[2]), sys.argv[3].strip()
TOTAL_BATCHES, TOTAL_SEGS = 1026, 235174
C = {"r": "\033[31m", "y": "\033[33m", "g": "\033[32m", "d": "\033[2m", "0": "\033[0m"}


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return ""


print(f"{C['d']}WorldEngine v25 · Step 2 流水线 · "
      f"{time.strftime('%F %T')} {time.tzname[0]}{C['0']}")

if not job:
    print(f"{C['r']}没有正在运行的 we25-pipe 作业{C['0']}")
else:
    q = sh(["squeue", "-j", job, "-h", "-o", "%T %D %M %N"]).split(None, 3)
    if q:
        st, nodes, el, hosts = (q + ["", "", "", ""])[:4]
        col = C["g"] if st == "RUNNING" else C["y"]
        print(f"作业 {job}  {col}{st}{C['0']}  {nodes} 节点  已运行 {el}  {C['d']}{hosts.strip()}{C['0']}")
    else:
        print(f"{C['r']}作业 {job} 已不在队列中{C['0']}")

# --- 每节点：完成批次、最后写入时间、导出段数 ---------------------------------
nodes, done_tot, seg_tot, newest = {}, 0, 0, 0.0
for d in sorted((work / "state").glob("node*")):
    n_done, last, segs = 0, 0.0, 0
    for f in d.iterdir():
        try:
            m = f.stat().st_mtime
        except OSError:
            continue
        last = max(last, m)
        if f.name.endswith(".done"):
            n_done += 1
            try:
                segs += json.loads(f.read_text()).get("segments_exported", 0)
            except (ValueError, OSError):
                pass
    nodes[d.name] = [n_done, last, segs]
    done_tot += n_done
    seg_tot += segs
    newest = max(newest, last)

# --- 物理主机与 CPU 负载（卡死判据的另一半）-----------------------------------
hostname, load, total_by_node, finished = {}, {}, {}, set()
if job:
    # 每节点的总批数只有作业自己知道（取决于分片），从它的启动行里取。
    # 少了这个就会把**干完活的节点**判成卡死：它不再写文件、负载归零，
    # 和真卡死一模一样。跑到收尾阶段会满屏误报。
    slog = Path(f"/mnt/cachefs/boqianli/slurm_logs/we25_pipe-{job}.out")
    if slog.exists():
        import re
        try:
            for ln in slog.read_text(errors="replace").splitlines():
                m = re.search(r"node (\d+)/\d+:.*?(\d+) batches", ln)
                if m:
                    total_by_node[f"node{int(m.group(1)):03d}"] = int(m.group(2))
                m = re.search(r"node (\d+) finished", ln)
                if m:
                    finished.add(f"node{int(m.group(1)):03d}")
        except OSError:
            pass
    hl = sh(["scontrol", "show", "hostnames",
             sh(["squeue", "-j", job, "-h", "-o", "%N"]).strip()]).split()
    for i, h in enumerate(hl):
        hostname[f"node{i:03d}"] = h
    if hl:
        for ln in sh(["sinfo", "-n", ",".join(hl), "-h", "-o", "%n %O"]).splitlines():
            p = ln.split()
            if len(p) == 2:
                try:
                    load[p[0]] = float(p[1])
                except ValueError:
                    pass

pct = 100.0 * done_tot / TOTAL_BATCHES
print(f"\n进度  {C['g']}{done_tot}/{TOTAL_BATCHES}{C['0']} 批 ({pct:.1f}%)"
      f"   已导出 {seg_tot:,} / {TOTAL_SEGS:,} 段 ({100.0*seg_tot/TOTAL_SEGS:.1f}%)")

now = time.time()
# 速率取最近一小时真正完成的批次数。作业重启过好几次，拿累计量除以墙钟时间
# 会把历次停机也算进去，越算越慢；只看近况才反映当前实际吞吐。
WINDOW_S = 3600.0
recent, oldest_done = 0, now
for f in (work / "state").glob("node*/*.done"):
    try:
        m = f.stat().st_mtime
    except OSError:
        continue
    oldest_done = min(oldest_done, m)
    if now - m < WINDOW_S:
        recent += 1
span_h = min(WINDOW_S, max(now - oldest_done, 1.0)) / 3600
if recent:
    rate = recent / span_h
    left = TOTAL_BATCHES - done_tot
    print(f"速率  {rate:.1f} 批/小时{C['d']}(近1h){C['0']}   剩余 {left} 批"
          f"   {C['y']}ETA ≈ {left / rate:.1f} 小时{C['0']}")

print(f"\n{'节点':<8}{'主机':<11}{'完成':>7}{'最后写入':>11}{'负载':>8}  状态")
stuck = []
for name, (n_done, last, _segs) in nodes.items():
    h = hostname.get(name, "-")
    ld = load.get(h)
    quiet = (now - last) / 60 if last else 9e9
    ago = f"{quiet:.0f}分钟前" if quiet < 90 else f"{quiet/60:.1f}小时前"
    tot = total_by_node.get(name)
    n_txt = f"{n_done}/{tot}" if tot else str(n_done)
    if h == "-":                      # 不在当前作业里（历史遗留目录）
        tag, col = "不在本作业", C["d"]
    elif name in finished or (tot and n_done >= tot):
        # 干完了就会安静下来，负载也归零 —— 这不是卡死。
        tag, col = "✓ 收工", C["g"]
    elif quiet > stale_min and (ld is not None and ld < 1.0):
        tag, col = "⚠ 卡死", C["r"]
        stuck.append((name, h, quiet))
    elif quiet > stale_min:
        tag, col = "? 安静但有负载", C["y"]
    else:
        tag, col = "OK", C["g"]
    lds = f"{ld:.1f}" if ld is not None else "-"
    print(f"{col}{name:<8}{h:<11}{n_txt:>7}{ago:>11}{lds:>8}  {tag}{C['0']}")

# --- 需要人工处理的东西 -------------------------------------------------------
failed = list((work / "state").glob("node*/*.failed"))
print()
if failed:
    print(f"{C['r']}失败批次 {len(failed)} 个（重试两次仍卡/出错，数据缺失，需补跑）{C['0']}")
    for f in failed[:5]:
        print(f"  {C['d']}{f.parent.name}/{f.name}: {f.read_text().strip()}{C['0']}")
else:
    print(f"失败批次 {C['g']}0{C['0']}")

if stuck:
    ids = ",".join(str(int(n[4:])) for n, _, _ in stuck)
    print(f"{C['r']}卡死 {len(stuck)} 个节点。补跑：{C['0']}")
# Historical resource-allocation detail omitted.
    print(f"  {C['y']}  scripts/data/submit_worldengine_v25_pipeline.sh{C['0']}")

buf = sh(["df", "-h", "/mnt/cachefs"]).splitlines()
if len(buf) > 1:
    p = buf[-1].split()
    print(f"\n磁盘  已用 {p[2]} / 可用 {C['g']}{p[3]}{C['0']}"
          f"   mcap 缓冲 {sh(['du','-sh','--',str(work/'mcaps')]).split(chr(9))[0] or '?'}")
PY
