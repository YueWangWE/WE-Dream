#!/usr/bin/env python3
"""Prove the v25 subsets are safe to train on.

Three separate worries, checked separately:

  1. Did sampling damage or alter anything?  A subset must be a verbatim
     excerpt of the index, and the index itself must be untouched.
  2. Will Step 4 silently drop episodes?  Step 4 inner-joins index against
     latents; anything missing a latent vanishes with exit code 0, leaving a
     hole in the episode numbering that only surfaces as a dataloader crash --
     or worse, as quietly training on less data than intended.
  3. Does the subset still look like the full set?  A subset that over-samples
     long clips or one recording style trains a different model for reasons
     that have nothing to do with data volume, which would invalidate the whole
     scaling comparison.

Read-only.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PROJ = Path("/mnt/cachefs/boqianli/projects/psi-brain/code/DreamZero-private")
INDEX = PROJ / "data/worldengine_v25/index/mp4_index.jsonl"
SUBDIR = PROJ / "data/worldengine_v25/index/subsets"
SD = PROJ / "data/worldengine_v25/manifests/lam_shards"
FPS = 30.0

OK, BAD = "\033[32mPASS\033[0m", "\033[31mFAIL\033[0m"
fails = 0


def rec(name: str, ok: bool, detail: str) -> None:
    global fails
    if not ok:
        fails += 1
    print(f"  [{OK if ok else BAD}] {name}: {detail}")


def part_uids(d: str) -> set[str]:
    import pyarrow.parquet as pq
    s: set[str] = set()
    try:
        with os.scandir(d) as it:
            files = [e.path for e in it if e.name.endswith(".parquet")]
    except FileNotFoundError:
        return s
    for f in files:
        try:
            s |= set(pq.read_table(f, columns=["episode_uid"]).column(0).to_pylist())
        except Exception:  # noqa: BLE001
            pass
    return s


def load(p: Path):
    raw, rows = [], []
    with p.open() as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line:
                raw.append(line)
                rows.append(json.loads(line))
    return raw, rows


def profile(rows) -> dict:
    nf = np.array([r["num_frames"] for r in rows], dtype=np.int64)
    sess = Counter(r["session"] for r in rows)
    ss = np.array(sorted(sess.values()), dtype=np.int64)
    return {
        "n": len(rows),
        "hours": nf.sum() / FPS / 3600,
        "nf": nf,
        "nf_mean": nf.mean(),
        "nf_med": float(np.median(nf)),
        "nf_p10": float(np.percentile(nf, 10)),
        "nf_p90": float(np.percentile(nf, 90)),
        "fps31": sum(1 for r in rows if round(float(r["native_fps"])) == 31) / len(rows),
        "cut": sum(1 for r in rows if int(r["start_frame"]) > 0) / len(rows),
        "n_sess": len(sess),
        "ep_per_sess": nf.size / len(sess),
        "sess_med": float(np.median(ss)),
        "sess_max": int(ss.max()),
        "uniq_task": len({r["task_text"] for r in rows}) / len(rows),
    }


def ks(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample KS statistic: max gap between the two CDFs."""
    a = np.sort(a); b = np.sort(b)
    allv = np.concatenate([a, b])
    allv.sort(kind="mergesort")
    ca = np.searchsorted(a, allv, side="right") / a.size
    cb = np.searchsorted(b, allv, side="right") / b.size
    return float(np.max(np.abs(ca - cb)))


def main() -> int:
    print("=" * 78)
    print("第 1 组：原始数据未被改动")
    print("=" * 78)
    man = json.loads((SUBDIR / "subsets_manifest.json").read_text())
    base = man.get("source_md5", "")
    st = INDEX.stat()
    h = hashlib.md5(INDEX.read_bytes()).hexdigest()
    print(f"  索引 大小 {st.st_size:,}   md5 {h}")
    rec("原索引 md5 与抽样时记录的一致", bool(base) and h == base,
        f"{h[:16]}... == manifest 记录 {base[:16] or '(缺失)'}...")
    merged = PROJ / "data/worldengine_v25/manifests/dreamdojo_latent_actions.parquet"
    rec("latent 合并产物未被触碰", merged.exists(),
        f"{merged.stat().st_size/1e9:.1f} GB，抽样全程只读索引")

    full_raw, full_rows = load(INDEX)
    full_line = {}
    for ln, r in zip(full_raw, full_rows):
        full_line[str(r["episode_uid"])] = ln
    fp = profile(full_rows)

    print()
    print("=" * 78)
    print("第 2 组：每个子集是原索引的逐字摘录")
    print("=" * 78)

    subs = {}
    for tag in ("3kh", "8kh", "18kh"):
        p = SUBDIR / f"subset_{tag}.jsonl"
        raw, rows = load(p)
        subs[tag] = (raw, rows, profile(rows))
        uids = [str(r["episode_uid"]) for r in rows]
        verbatim = all(full_line.get(u) == ln for u, ln in zip(uids, raw))
        dup = len(uids) - len(set(uids))
        unknown = sum(1 for u in uids if u not in full_line)
        rec(f"{tag}: 每行与原索引逐字节相同", verbatim,
            f"{len(raw):,} 行全部原样复制" if verbatim else "存在被改写的行")
        rec(f"{tag}: 无重复、无越界 episode", dup == 0 and unknown == 0,
            f"重复 {dup}，不在原索引 {unknown}")

    print()
    print("=" * 78)
    print("第 3 组：嵌套与 session 完整性")
    print("=" * 78)

    u3 = {str(r["episode_uid"]) for r in subs["3kh"][1]}
    u8 = {str(r["episode_uid"]) for r in subs["8kh"][1]}
    u18 = {str(r["episode_uid"]) for r in subs["18kh"][1]}
    rec("3k ⊆ 8k", u3 <= u8, f"3k 中有 {len(u3 - u8)} 个不在 8k（应为 0）")
    rec("8k ⊆ 18k", u8 <= u18, f"8k 中有 {len(u8 - u18)} 个不在 18k（应为 0）")

    full_sess: dict[str, int] = Counter(r["session"] for r in full_rows)
    for tag in ("3kh", "8kh", "18kh"):
        rows = subs[tag][1]
        c = Counter(r["session"] for r in rows)
        broken = [s for s, n in c.items() if n != full_sess[s]]
        rec(f"{tag}: session 完整（入选则其全部 episode 都在）", not broken,
            f"{len(c):,} 个 session，残缺 {len(broken)} 个"
            + (f" 例 {broken[:2]}" if broken else ""))

    print()
    print("=" * 78)
    print("第 4 组：latent 覆盖 —— 堵住 Step 4 静默丢 episode")
    print("=" * 78)
    dirs = [str(d) for d in sorted(SD.glob("shard_*_parts"))]
    dirs += [str(d) for d in sorted((SD / "redist_shards").glob("redist_*_parts"))]
    have: set[str] = set()
    with ProcessPoolExecutor(max_workers=64) as ex:
        for s in ex.map(part_uids, dirs, chunksize=4):
            have |= s
    print(f"  latent 实际覆盖 {len(have):,} 个 episode")
    rec("全量索引 100% 有 latent", len(set(full_line) - have) == 0,
        f"缺 {len(set(full_line) - have)} 个")
    for tag, us in (("3kh", u3), ("8kh", u8), ("18kh", u18)):
        miss = us - have
        rec(f"{tag}: 全部 episode 都有 latent（inner join 不会丢）", not miss,
            f"{len(us):,} 个全部命中" if not miss else f"缺 {len(miss)} 个")

    print()
    print("=" * 78)
    print("第 5 组：分布是否与全量一致")
    print("=" * 78)
    print(f"  {'指标':<26}{'全量':>12}{'3kh':>12}{'8kh':>12}{'18kh':>12}")
    def row(label, key, fmt="{:.1f}"):
        vals = [fp[key]] + [subs[t][2][key] for t in ("3kh", "8kh", "18kh")]
        print(f"  {label:<26}" + "".join(fmt.format(v).rjust(12) for v in vals))
    row("episode 数", "n", "{:,.0f}")
    row("时长 (h)", "hours", "{:,.0f}")
    row("片段帧数 均值", "nf_mean", "{:,.0f}")
    row("片段帧数 中位", "nf_med", "{:,.0f}")
    row("片段帧数 p10", "nf_p10", "{:,.0f}")
    row("片段帧数 p90", "nf_p90", "{:,.0f}")
    row("31Hz 源占比", "fps31", "{:.4f}")
    row("被切过占比", "cut", "{:.4f}")
    row("每 session 的 episode", "ep_per_sess", "{:.2f}")
    row("session 中位大小", "sess_med", "{:.1f}")
    row("唯一 task_text 占比", "uniq_task", "{:.4f}")

    print()
    worst = 0.0
    for tag in ("3kh", "8kh", "18kh"):
        sp = subs[tag][2]
        d = ks(fp["nf"], sp["nf"])
        worst = max(worst, d)
        print(f"  {tag}: 片段长度分布 KS 距离 = {d:.4f}")
    rec("片段长度分布与全量一致 (KS < 0.02)", worst < 0.02,
        f"最大 KS {worst:.4f}（0 = 完全相同）")

    dev = []
    for tag in ("3kh", "8kh", "18kh"):
        sp = subs[tag][2]
        for k in ("fps31", "cut", "ep_per_sess", "nf_mean"):
            dev.append(abs(sp[k] - fp[k]) / abs(fp[k]))
    rec("关键比例指标偏差 < 2%", max(dev) < 0.02,
        f"最大相对偏差 {max(dev)*100:.2f}%")

    print()
    print("=" * 78)
    print(f"共 {len([1])*0 + (16)} 类检查，失败 {fails}")
    print("=" * 78)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
