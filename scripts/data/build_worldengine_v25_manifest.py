#!/usr/bin/env python3
"""Turn the vendor's chunk tables into a quality-filtered segment manifest.

One output row == one future training episode == one mp4. Every filter lives in
:data:`FILTERS` so the whole selection policy can be read, audited and replayed
from a single place; the run writes a funnel report showing exactly how many
segments and hours each filter removed.

Why a segment-level manifest at all: in this delivery the language annotation
sits on the *segment* (a half-open frame range inside a chunk), not on the mcap.
91.6% of mcaps carry exactly one segment covering the whole file, but the
remaining 8.4% carry 2..13 of them, each with its own description. Cutting on
those ranges is the only way to keep language and pixels in sync.

Example:
    python scripts/data/build_worldengine_v25_manifest.py \
      --tables_dir /mnt/cachefs/boqianli/projects/psi-brain/datasets/worldengine-8_15_2026 \
      --use_tables c3 \
      --output_jsonl data/worldengine_v25/index/segments_manifest.jsonl \
      --output_keys  data/worldengine_v25/index/mcap_keys.txt
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

from worldengine_mcap_utils_new_new import episode_uid, session_of, strip_video_suffix

# --- Filter definitions -----------------------------------------------------
# Each is (name, predicate, rationale). Predicates see a dict with the parsed
# segment plus `_text`, `_ver`, `_span`, `_freq` helpers filled in by the caller.

# "do X, then undo X" phrasing. Isolated to describer_version=verdict/v2 (19.5%
# of its lines vs <=0.1% everywhere else), i.e. a different annotation task that
# captured reversible operations. Such sequences teach the latent action model
# contradictory motions.
UNDO_RE = re.compile(
    r"\b(then|and then|before)\b[^.]*\b("
    r"un\w+|remov\w+|detach\w+|revers\w+|takes? .{0,20}apart|puts? .{0,30}back|"
    r"returns? .{0,30}back|disassembl\w+|empt\w+|back into|back onto|back to)\b",
    re.I,
)

# Hedging / non-answers from the captioner. Zero hits on the current tables, but
# kept as a guard for future deliveries.
BAD_PHRASE_RE = re.compile(
    r"\b(unclear|not clear|cannot|can't|unable to|unidentifi|unknown|"
    r"no visible|nothing|idle|does nothing|unspecified)\b",
    re.I,
)

MIN_CHARS, MAX_CHARS = 25, 220
MAX_REUSE = 20          # a line repeated this often is a fallback, not a description
MIN_SPAN_FRAMES = 300   # 10 s at 30 fps; shorter is too little motion to learn from
DROP_VERSIONS = ("verdict/v2",)

FILTERS: list[tuple[str, Callable[[dict], bool], str]] = [
    ("has_vlm",
     lambda s: bool(s["_text"]),
     "只保留有 VLM 描述的片段；chunk 级 task_description 高度模板化，弃用"),
    ("drop_bad_describer",
     lambda s: s["_ver"] not in DROP_VERSIONS,
     "剔除 verdict/v2：19.5% 的文案在描述「做完又撤销」"),
    ("no_undo_phrasing",
     lambda s: not UNDO_RE.search(s["_text"]),
     "剔除其余版本残留的回撤句式"),
    ("no_hedging",
     lambda s: not BAD_PHRASE_RE.search(s["_text"]),
     "剔除 unclear / unknown / idle 等无效表述"),
    ("text_length",
     lambda s: MIN_CHARS <= len(s["_text"]) <= MAX_CHARS,
     f"描述长度须在 [{MIN_CHARS}, {MAX_CHARS}] 字符"),
    ("not_boilerplate",
     lambda s: s["_freq"] < MAX_REUSE,
     f"同一句被复用 >= {MAX_REUSE} 次的视为兜底文案"),
    ("min_duration",
     lambda s: s["_span"] >= MIN_SPAN_FRAMES,
     f"片段至少 {MIN_SPAN_FRAMES} 帧（{MIN_SPAN_FRAMES/30:.0f} 秒）"),
    ("sane_range",
     lambda s: 0 <= s["start_frame"] < s["end_frame"],
     "帧区间必须是合法的半开区间"),
]


def vlm_text(seg: dict) -> str:
    v = seg.get("vlm_description")
    if isinstance(v, dict):
        return (v.get("description_en") or "").strip()
    return v.strip() if isinstance(v, str) else ""


def vlm_version(seg: dict) -> str:
    v = seg.get("vlm_description")
    return v.get("describer_version", "") if isinstance(v, dict) else ""


def oss_key(chunk: dict) -> str:
    """``oss://bucket/a/b/c.mcap`` -> ``a/b/c.mcap``."""
    loc = chunk["mcap_oss_locations"][0]
    return loc.split("//", 1)[1].split("/", 1)[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build the quality-filtered v25 segment manifest.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--tables_dir", required=True,
                   help="Directory holding c2_all_chunks.jsonl / c3_all_chunks.jsonl.")
    p.add_argument("--use_tables", default="c3",
                   help="Comma-separated tables to include. Default c3 only: the vendor "
                        "states c3 is generally higher quality, and c2 shares no mcap "
                        "with it, so dropping c2 loses nothing from c3.")
    p.add_argument("--output_jsonl", required=True, help="Segment manifest JSONL.")
    p.add_argument("--output_keys", default="",
                   help="Optional newline-separated list of distinct OSS keys to download.")
    p.add_argument("--report_json", default="",
                   help="Funnel report path. Default: <output_jsonl stem>_summary.json, "
                        "which is the name finalize_delivery_new.py globs for step 1.")
    p.add_argument("--assumed_fps", type=float, default=30.0,
                   help="Only used to convert frame counts to hours in the report.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    tables = [t.strip() for t in args.use_tables.split(",") if t.strip()]
    tdir = Path(args.tables_dir)

    rows: list[tuple[str, dict]] = []
    for t in tables:
        f = tdir / f"{t}_all_chunks.jsonl"
        if not f.exists():
            raise SystemExit(f"missing table: {f}")
        n = 0
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append((t, json.loads(line)))
                    n += 1
        print(f"[load] {t}: {n:,} chunks", flush=True)

    # Chunks can repeat across tables (1,593 identical pairs between c2 and c3).
    # Dedupe on chunk_id so a mcap is never processed twice.
    seen_chunk: set[str] = set()
    uniq: list[tuple[str, dict]] = []
    dup = 0
    for t, r in rows:
        cid = r["chunk"]["chunk_id"]
        if cid in seen_chunk:
            dup += 1
            continue
        seen_chunk.add(cid)
        uniq.append((t, r))
    if dup:
        print(f"[dedupe] dropped {dup:,} chunks already seen in an earlier table", flush=True)

    # Reuse counts must be global: a line repeated across chunks is what makes it
    # boilerplate, so this has to be computed before filtering.
    freq = collections.Counter(
        vlm_text(s) for _, r in uniq for s in r["segments"] if vlm_text(s)
    )

    # --- funnel -------------------------------------------------------------
    counts = collections.Counter()
    frames = collections.Counter()
    total_seg = total_frames = 0
    kept: list[dict[str, Any]] = []
    per_chunk_kept: dict[str, list[dict]] = collections.defaultdict(list)

    for table, r in uniq:
        chunk = r["chunk"]
        key = oss_key(chunk)
        stem = Path(key).stem
        sess = session_of(key) or session_of(chunk["external_chunk_id"])
        for seg in r["segments"]:
            total_seg += 1
            span = int(seg["end_frame"]) - int(seg["start_frame"])
            total_frames += max(span, 0)
            s = dict(seg)
            s["_text"] = vlm_text(seg)
            s["_ver"] = vlm_version(seg)
            s["_span"] = span
            s["_freq"] = freq.get(s["_text"], 0)

            dropped_by = ""
            for name, pred, _why in FILTERS:
                if not pred(s):
                    dropped_by = name
                    break
            if dropped_by:
                counts[dropped_by] += 1
                frames[dropped_by] += max(span, 0)
                continue

            rec = {
                "episode_uid": episode_uid(stem, s["start_frame"], s["end_frame"]),
                "source_table": table,
                "session": sess,
                "chunk_id": chunk["chunk_id"],
                "external_chunk_id": chunk["external_chunk_id"],
                "chunk_index": chunk.get("chunk_index"),
                "segment_id": seg["segment_id"],
                "external_segment_id": seg["external_segment_id"],
                "oss_key": key,
                "mcap_stem": strip_video_suffix(stem),
                "start_frame": int(s["start_frame"]),
                "end_frame": int(s["end_frame"]),
                "num_frames": span,
                "task_text": s["_text"],
                "describer_version": s["_ver"],
                "segmentation_version": seg.get("segmentation_version", ""),
                "chunk_task_description": (chunk.get("task_description") or "").strip(),
            }
            per_chunk_kept[chunk["chunk_id"]].append(rec)

    # --- overlap resolution -------------------------------------------------
    # Within one chunk two annotated ranges can overlap (0.9% of c3 chunks, and
    # most of those disappear with verdict/v2 already gone). Keeping both would
    # feed the same pixels twice under different captions, so drop the shorter.
    n_overlap_dropped = 0
    frames_overlap_dropped = 0
    for cid, recs in per_chunk_kept.items():
        recs.sort(key=lambda x: (x["start_frame"], x["end_frame"]))
        drop: set[int] = set()
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                if i in drop or j in drop:
                    continue
                a, b = recs[i], recs[j]
                if min(a["end_frame"], b["end_frame"]) > max(a["start_frame"], b["start_frame"]):
                    loser = i if a["num_frames"] <= b["num_frames"] else j
                    drop.add(loser)
        for k, rec in enumerate(recs):
            if k in drop:
                n_overlap_dropped += 1
                frames_overlap_dropped += rec["num_frames"]
            else:
                kept.append(rec)
    counts["overlap_resolution"] = n_overlap_dropped
    frames["overlap_resolution"] = frames_overlap_dropped

    # --- hard invariants ----------------------------------------------------
    uids = collections.Counter(r["episode_uid"] for r in kept)
    clashes = [u for u, n in uids.items() if n > 1]
    if clashes:
        raise SystemExit(
            f"FATAL: {len(clashes)} duplicate episode_uid, e.g. {clashes[:3]}. "
            "Two segments would write the same mp4 and silently overwrite each other."
        )
    for r in kept:
        if not r["task_text"]:
            raise SystemExit(f"FATAL: empty task_text survived filtering: {r['episode_uid']}")

    kept.sort(key=lambda r: (r["oss_key"], r["start_frame"]))

    # --- write --------------------------------------------------------------
    out = Path(args.output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    keys = sorted({r["oss_key"] for r in kept})
    if args.output_keys:
        kp = Path(args.output_keys)
        kp.parent.mkdir(parents=True, exist_ok=True)
        kp.write_text("\n".join(keys) + "\n", encoding="utf-8")

    # --- report -------------------------------------------------------------
    hrs = lambda fr: fr / args.assumed_fps / 3600
    per_mcap = collections.Counter(r["oss_key"] for r in kept)
    seg_hist = collections.Counter(per_mcap.values())
    kept_frames = sum(r["num_frames"] for r in kept)

    report = {
        "tables": tables,
        "chunks_loaded": len(rows),
        "chunks_after_dedupe": len(uniq),
        "segments_seen": total_seg,
        "segments_kept": len(kept),
        "hours_seen": round(hrs(total_frames), 1),
        "hours_kept": round(hrs(kept_frames), 1),
        "mcaps_needed": len(keys),
        "sessions": len({r["session"] for r in kept}),
        "funnel": [
            {"filter": name, "why": why,
             "dropped_segments": counts[name], "dropped_hours": round(hrs(frames[name]), 1)}
            for name, _p, why in FILTERS
        ] + [{"filter": "overlap_resolution",
              "why": "同 chunk 内区间重叠时只保留较长的一条",
              "dropped_segments": n_overlap_dropped,
              "dropped_hours": round(hrs(frames_overlap_dropped), 1)}],
        "segments_per_mcap": {str(k): v for k, v in sorted(seg_hist.items())},
        "describer_versions": dict(collections.Counter(r["describer_version"] for r in kept)),
        "long_episodes_ge_11000_frames": sum(1 for r in kept if r["num_frames"] >= 11000),
    }
    rp = Path(args.report_json) if args.report_json else out.with_name(
        out.stem + "_summary.json")
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- console ------------------------------------------------------------
    print(f"\n{'过滤器':<24} {'砍掉片段':>10} {'砍掉小时':>10}")
    print("-" * 48)
    for item in report["funnel"]:
        print(f"{item['filter']:<24} {item['dropped_segments']:>10,} {item['dropped_hours']:>10,.0f}")
    print("-" * 48)
    print(f"{'保留':<24} {len(kept):>10,} {hrs(kept_frames):>10,.0f}")
    print(f"\n涉及 mcap {len(keys):,} 个 · 录制场次 {report['sessions']:,} 个")
    print(f"每个 mcap 切出的段数分布: {report['segments_per_mcap']}")
    print(f">=11000 帧的长片段: {report['long_episodes_ge_11000_frames']:,}（必须 -g 30 重编码）")
    print(f"\nmanifest -> {out}")
    if args.output_keys:
        print(f"keys     -> {args.output_keys}")
    print(f"report   -> {rp}")


if __name__ == "__main__":
    main()
