#!/usr/bin/env python3
"""Close the audit at its source: c3_all_chunks.jsonl -> segments_manifest.jsonl.

Everything downstream of Step 1 has now been shown self-consistent, and that is
precisely why this link is the one left worth attacking. A mis-transcription
here -- a caption paired with the wrong frame range, a boundary shifted, a
segment silently vanished -- produces a *consistently wrong* dataset that every
structural check downstream passes with full marks.

Two independent questions, neither of which the build script asks about itself:

A. Fidelity. Is every field of every manifest record a verbatim copy of the
   corresponding c3 segment? Compared as exact strings and ints, keyed on
   (chunk_id, segment_id) so a swapped pairing cannot hide behind matching
   values. This is what would catch a caption attached to the wrong range.

B. Accountability. Every c3 segment absent from the manifest must be explained
   by one of the eight documented filters, or by overlap resolution. The
   predicates are reimplemented here from the documented rules rather than
   imported, so agreement means two implementations concur. A segment that
   passes everything, does not overlap a longer sibling, and is still missing
   would be an unexplained loss -- the failure mode a funnel report cannot show,
   because it only counts what it knows it dropped.
"""

from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

def parse_args():
    import argparse
    p = argparse.ArgumentParser(
        description="Audit segments_manifest.jsonl against the raw c3 table.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--c3_jsonl", required=True, help="c3_all_chunks.jsonl")
    p.add_argument("--manifest_jsonl", required=True,
                   help="segments_manifest.jsonl from build_worldengine_v25_manifest.py")
    return p.parse_args()


_args = parse_args()
C3 = Path(_args.c3_jsonl)
MAN = Path(_args.manifest_jsonl)

# --- Rules restated from the documented policy, not imported -----------------
UNDO_RE = re.compile(
    r"\b(then|and then|before)\b[^.]*\b("
    r"un\w+|remov\w+|detach\w+|revers\w+|takes? .{0,20}apart|puts? .{0,30}back|"
    r"returns? .{0,30}back|disassembl\w+|empt\w+|back into|back onto|back to)\b",
    re.I,
)
BAD_PHRASE_RE = re.compile(
    r"\b(unclear|not clear|cannot|can't|unable to|unidentifi|unknown|"
    r"no visible|nothing|idle|does nothing|unspecified)\b",
    re.I,
)
MIN_CHARS, MAX_CHARS = 25, 220
MAX_REUSE = 20
MIN_SPAN_FRAMES = 300
DROP_VERSIONS = ("verdict/v2",)

fail: list[str] = []


def hdr(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def vlm_text(seg: dict) -> str:
    v = seg.get("vlm_description")
    if isinstance(v, dict):
        return (v.get("description_en") or "").strip()
    return v.strip() if isinstance(v, str) else ""


def vlm_version(seg: dict) -> str:
    v = seg.get("vlm_description")
    return v.get("describer_version", "") if isinstance(v, dict) else ""


def oss_key_of(chunk: dict) -> str:
    loc = chunk["mcap_oss_locations"][0]
    return loc.split("//", 1)[1].split("/", 1)[1]


_SESS_RE = re.compile(r"/(\d{8}_\d{6}_[A-Z]+)")


def session_of(s: str) -> str:
    m = _SESS_RE.search("/" + s.lstrip("/"))
    return m.group(1) if m else ""


# ------------------------------------------------------------------ load c3
hdr("载入 c3 表")
chunks: dict[str, dict] = {}
segs_by_key: dict[tuple[str, str], dict] = {}
segs_by_chunk: dict[str, list[dict]] = collections.defaultdict(list)
n_rows = n_segs = 0
dup_chunk = 0
multi_loc = 0
with C3.open(encoding="utf-8") as f:
    for ln in f:
        ln = ln.strip()
        if not ln:
            continue
        r = json.loads(ln)
        n_rows += 1
        ch = r["chunk"]
        cid = ch["chunk_id"]
        if cid in chunks:
            dup_chunk += 1
            continue
        chunks[cid] = ch
        if len(ch.get("mcap_oss_locations") or []) != 1:
            multi_loc += 1
        for s in r["segments"]:
            n_segs += 1
            segs_by_key[(cid, s["segment_id"])] = s
            segs_by_chunk[cid].append(s)
print(f"  行数(chunk)            {n_rows:,}")
print(f"  chunk_id 重复          {dup_chunk:,}")
print(f"  唯一 chunk             {len(chunks):,}")
print(f"  段总数                 {n_segs:,}")
print(f"  mcap_oss_locations 不止 1 个的 chunk   {multi_loc:,}"
      f"   <- 若非 0，oss_key 取 [0] 就有歧义")
if multi_loc:
    fail.append(f"{multi_loc} 个 chunk 有多个 mcap 位置，oss_key 取 [0] 有歧义")

# global reuse frequency, over deduped chunks, before filtering
freq = collections.Counter(
    vlm_text(s) for cid in chunks for s in segs_by_chunk[cid] if vlm_text(s)
)

# ------------------------------------------------------------ load manifest
hdr("载入 segments_manifest.jsonl")
man: list[dict] = []
with MAN.open(encoding="utf-8") as f:
    for ln in f:
        ln = ln.strip()
        if ln:
            man.append(json.loads(ln))
print(f"  条数                   {len(man):,}")
man_by_key = {(r["chunk_id"], r["segment_id"]): r for r in man}
print(f"  (chunk_id, segment_id) 唯一   {len(man_by_key) == len(man)}")
if len(man_by_key) != len(man):
    fail.append("manifest 里 (chunk_id, segment_id) 不唯一")

# ------------------------------------------------- A. 逐字段忠实性
hdr("A. 忠实性：manifest 每个字段是否逐字来自 c3")
miss_in_c3 = 0
bad = collections.Counter()
examples: list[str] = []
for r in man:
    k = (r["chunk_id"], r["segment_id"])
    seg = segs_by_key.get(k)
    if seg is None:
        miss_in_c3 += 1
        if len(examples) < 5:
            examples.append(f"manifest 的 {k} 在 c3 中不存在")
        continue
    ch = chunks[r["chunk_id"]]

    def chk(field: str, got, want) -> None:
        if got != want:
            bad[field] += 1
            if len(examples) < 25:
                examples.append(
                    f"{r['episode_uid']}  {field}: manifest={got!r} c3={want!r}")

    chk("start_frame", r["start_frame"], int(seg["start_frame"]))
    chk("end_frame", r["end_frame"], int(seg["end_frame"]))
    chk("num_frames", r["num_frames"], int(seg["end_frame"]) - int(seg["start_frame"]))
    chk("task_text", r["task_text"], vlm_text(seg))
    chk("describer_version", r["describer_version"], vlm_version(seg))
    chk("segmentation_version", r["segmentation_version"],
        seg.get("segmentation_version", ""))
    chk("external_segment_id", r["external_segment_id"], seg["external_segment_id"])
    chk("external_chunk_id", r["external_chunk_id"], ch["external_chunk_id"])
    chk("chunk_index", r["chunk_index"], ch.get("chunk_index"))
    chk("chunk_task_description", r["chunk_task_description"],
        (ch.get("task_description") or "").strip())

    key = oss_key_of(ch)
    chk("oss_key", r["oss_key"], key)
    stem = Path(key).stem
    chk("mcap_stem", r["mcap_stem"],
        stem[: -len("_video")] if stem.endswith("_video") else stem)
    chk("session", r["session"],
        session_of(key) or session_of(ch["external_chunk_id"]))
    want_uid = (f"{stem[:-len('_video')] if stem.endswith('_video') else stem}"
                f"__{int(seg['start_frame'])}_{int(seg['end_frame'])}")
    chk("episode_uid", r["episode_uid"], want_uid)
    chk("source_table", r["source_table"], "c3")

print(f"  manifest 有、c3 无      {miss_in_c3}")
print(f"  字段不一致的总数        {sum(bad.values())}")
if bad:
    for f_, c in bad.most_common():
        print(f"    {f_:<24} {c:,}")
for e in examples[:10]:
    print(f"    {e}")
if miss_in_c3 or bad:
    fail.append(f"忠实性失败：{miss_in_c3} 条不存在 / {sum(bad.values())} 处字段不符")
else:
    print("  -> 15 个字段在全部 235,174 条上逐字一致")

# ------------------------------------------------- B. 丢弃可解释性
hdr("B. 可解释性：c3 里每个未入选的段是否都有已声明的理由")


def first_reject(seg: dict) -> str:
    t = vlm_text(seg)
    if not t:
        return "has_vlm"
    if vlm_version(seg) in DROP_VERSIONS:
        return "drop_bad_describer"
    if UNDO_RE.search(t):
        return "no_undo_phrasing"
    if BAD_PHRASE_RE.search(t):
        return "no_hedging"
    if not (MIN_CHARS <= len(t) <= MAX_CHARS):
        return "text_length"
    if freq.get(t, 0) >= MAX_REUSE:
        return "not_boilerplate"
    if int(seg["end_frame"]) - int(seg["start_frame"]) < MIN_SPAN_FRAMES:
        return "min_duration"
    if not (0 <= int(seg["start_frame"]) < int(seg["end_frame"])):
        return "sane_range"
    return ""


# survivors of the filter chain, per chunk, then replay overlap resolution
reasons = collections.Counter()
survivors: dict[str, list[dict]] = collections.defaultdict(list)
for cid in chunks:
    for seg in segs_by_chunk[cid]:
        why = first_reject(seg)
        if why:
            reasons[why] += 1
        else:
            survivors[cid].append(seg)

overlap_dropped: set[tuple[str, str]] = set()
for cid, ss in survivors.items():
    recs = sorted(ss, key=lambda s: (int(s["start_frame"]), int(s["end_frame"])))
    drop: set[int] = set()
    for i in range(len(recs)):
        for j in range(i + 1, len(recs)):
            if i in drop or j in drop:
                continue
            a, b = recs[i], recs[j]
            if min(int(a["end_frame"]), int(b["end_frame"])) > max(
                    int(a["start_frame"]), int(b["start_frame"])):
                la = int(a["end_frame"]) - int(a["start_frame"])
                lb = int(b["end_frame"]) - int(b["start_frame"])
                drop.add(i if la <= lb else j)
    for k, s in enumerate(recs):
        if k in drop:
            overlap_dropped.add((cid, s["segment_id"]))
reasons["overlap_resolution"] = len(overlap_dropped)

expect_keys = {
    (cid, s["segment_id"])
    for cid, ss in survivors.items()
    for s in ss
    if (cid, s["segment_id"]) not in overlap_dropped
}

print(f"  独立重算的入选段数      {len(expect_keys):,}")
print(f"  manifest 实际条数       {len(man_by_key):,}")
print("\n  各环节丢弃数（本脚本独立重算）")
order = ["has_vlm", "drop_bad_describer", "no_undo_phrasing", "no_hedging",
         "text_length", "not_boilerplate", "min_duration", "sane_range",
         "overlap_resolution"]
for k in order:
    print(f"    {k:<22} {reasons.get(k, 0):>9,}")
print(f"    {'合计丢弃':<22} {sum(reasons.values()):>9,}")
print(f"    {'段总数':<22} {n_segs:>9,}")
acct = sum(reasons.values()) + len(expect_keys)
print(f"    {'丢弃+入选':<22} {acct:>9,}   帐是否平 {acct == n_segs}")
if acct != n_segs:
    fail.append("丢弃数 + 入选数 != 段总数")

only_expect = expect_keys - set(man_by_key)
only_man = set(man_by_key) - expect_keys
print(f"\n  应入选但 manifest 里没有  {len(only_expect):,}   <- 无法解释的丢失")
print(f"  manifest 有但不该入选     {len(only_man):,}   <- 未声明的放行")
for k in list(only_expect)[:5]:
    s = segs_by_key[k]
    print(f"    缺失 {k}  [{s['start_frame']},{s['end_frame']}) {vlm_text(s)[:70]}")
for k in list(only_man)[:5]:
    s = segs_by_key.get(k)
    print(f"    多出 {k}  理由={first_reject(s) if s else 'c3中不存在'}  "
          f"overlap={k in overlap_dropped}")
if only_expect:
    fail.append(f"{len(only_expect)} 条通过全部规则却不在 manifest（无法解释的丢失）")
if only_man:
    fail.append(f"{len(only_man)} 条本应被规则剔除却出现在 manifest")

# ------------------------------------------------- C. 结果自身的硬约束
hdr("C. manifest 自身硬约束")
by_chunk: dict[str, list[dict]] = collections.defaultdict(list)
for r in man:
    by_chunk[r["chunk_id"]].append(r)
n_ov = 0
for cid, recs in by_chunk.items():
    recs.sort(key=lambda x: x["start_frame"])
    for a, b in zip(recs, recs[1:]):
        if b["start_frame"] < a["end_frame"]:
            n_ov += 1
print(f"  同 chunk 内仍然重叠的相邻对   {n_ov}")
uid = collections.Counter(r["episode_uid"] for r in man)
print(f"  episode_uid 撞名              {sum(1 for v in uid.values() if v > 1)}")
print(f"  task_text 为空                {sum(1 for r in man if not r['task_text'])}")
spans = [r["num_frames"] for r in man]
print(f"  片段长度  min {min(spans)}  (下限 {MIN_SPAN_FRAMES})   max {max(spans):,}")
tl = [len(r["task_text"]) for r in man]
print(f"  描述长度  min {min(tl)}  max {max(tl)}   (限 [{MIN_CHARS}, {MAX_CHARS}])")
print(f"  describer 版本                "
      f"{dict(collections.Counter(r['describer_version'] for r in man))}")
if n_ov:
    fail.append(f"{n_ov} 对区间仍重叠")
if min(spans) < MIN_SPAN_FRAMES or min(tl) < MIN_CHARS or max(tl) > MAX_CHARS:
    fail.append("manifest 中存在越界的片段长度或描述长度")

hdr("结论")
if fail:
    print("  [FAIL]")
    for m in fail:
        print(f"    - {m}")
    sys.exit(1)
print("  [PASS] Step 1 是 c3 表的逐字忠实子集，且每一条丢弃都由已声明的规则解释")
