#!/usr/bin/env python3
"""Probe downloaded v25 mcaps and hard-check them against the segment manifest.

Runs between download and export. Reading only the mcap summary section makes
this cheap enough (~ms per file) to cover every file rather than a sample, which
matters because the export step trusts these numbers: a segment whose
``end_frame`` exceeds the real frame count would otherwise produce a short mp4
that still *looks* fine while being misaligned against its caption.

Checks performed per file:
  * the file opens and has a summary section
  * ``/image/camera/vst/lview/image`` exists and is non-empty
  * measured fps falls into one of the two known device clusters
  * every manifest segment for this file satisfies ``end_frame <= num_frames``

Segments failing the last check are written to a rejects file and excluded from
the per-batch export manifest, rather than being clamped: a wrong boundary means
the vendor's table disagrees with the pixels, and silently trimming would hide
that.

Example:
    python scripts/data/index_worldengine_v25.py \
      --manifest data/worldengine_v25/index/segments_manifest.jsonl \
      --mcap_root /mnt/cachefs/.../worldengine-v25 \
      --output_dir data/worldengine_v25/index --num_workers 32
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from worldengine_mcap_utils_new_new import KNOWN_FPS, probe_mcap


def _probe(args: tuple[str, str]) -> dict:
    key, path = args
    p = probe_mcap(path)
    d = p.to_dict()
    d["oss_key"] = key
    return d


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Probe v25 mcaps and validate manifest frame bounds.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--manifest", required=True, help="Segment manifest JSONL.")
    p.add_argument("--mcap_root", required=True, help="Local root mirroring the OSS key layout.")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--keys_file", default="",
                   help="Restrict to these OSS keys (one per line). Use for batch runs.")
    p.add_argument("--num_workers", type=int, default=32)
    p.add_argument("--prefix", default="", help="Filename prefix, e.g. batch_0007_.")
    p.add_argument("--allow_missing", action="store_true",
                   help="Skip keys with no local file instead of failing.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    segs: list[dict] = []
    with open(args.manifest, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                segs.append(json.loads(line))

    wanted: set[str] | None = None
    if args.keys_file:
        wanted = {l.strip() for l in Path(args.keys_file).read_text().splitlines() if l.strip()}
        segs = [s for s in segs if s["oss_key"] in wanted]

    by_key: dict[str, list[dict]] = collections.defaultdict(list)
    for s in segs:
        by_key[s["oss_key"]].append(s)

    root = Path(args.mcap_root)
    todo, missing = [], []
    for key in sorted(by_key):
        p = root / key
        (todo if p.exists() else missing).append((key, str(p)))
    if missing and not args.allow_missing:
        raise SystemExit(
            f"{len(missing):,} mcap 未在本地找到，例如 {missing[0][1]}。"
            " 先补下载，或加 --allow_missing 跳过。"
        )
    print(f"[index] {len(todo):,} 个 mcap 待探查"
          f"{f'（缺失 {len(missing):,} 个已跳过）' if missing else ''}", flush=True)

    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
        futs = [ex.submit(_probe, t) for t in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if i % 5000 == 0 or i == len(futs):
                print(f"  {i:,}/{len(futs):,}", flush=True)

    ok_index: dict[str, dict] = {}
    bad_files: list[dict] = []
    fps_hist: collections.Counter = collections.Counter()
    for r in results:
        if r["error"]:
            bad_files.append({"oss_key": r["oss_key"], "reason": r["error"]})
            continue
        if r["num_frames"] <= 0:
            bad_files.append({"oss_key": r["oss_key"], "reason": "zero frames"})
            continue
        if not r["fps_known"]:
            bad_files.append({"oss_key": r["oss_key"],
                              "reason": f"unexpected fps {r['fps']} (known {KNOWN_FPS})"})
            continue
        ok_index[r["oss_key"]] = r
        fps_hist[round(r["fps"], 1)] += 1

    good_segs, rejects = [], []
    for key, rows in by_key.items():
        meta = ok_index.get(key)
        if meta is None:
            for s in rows:
                rejects.append({**s, "reject_reason": "mcap unusable or missing"})
            continue
        n = meta["num_frames"]
        for s in rows:
            if s["end_frame"] > n:
                rejects.append({**s, "reject_reason":
                                f"end_frame {s['end_frame']} > num_frames {n}"})
                continue
            good_segs.append({**s, "mcap_num_frames": n, "native_fps": meta["fps"]})

    pre = args.prefix
    idx_p = outdir / f"{pre}mcap_index.jsonl"
    seg_p = outdir / f"{pre}segments_validated.jsonl"
    rej_p = outdir / f"{pre}segments_rejected.jsonl"
    bad_p = outdir / f"{pre}mcap_bad.jsonl"
    for path, rows in ((idx_p, ok_index.values()), (seg_p, good_segs),
                       (rej_p, rejects), (bad_p, bad_files)):
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    hours = sum(s["num_frames"] for s in good_segs) / 30 / 3600
    print(f"\n可用 mcap    : {len(ok_index):,} / {len(todo):,}")
    print(f"坏 mcap      : {len(bad_files):,}" + (f"（详见 {bad_p.name}）" if bad_files else ""))
    print(f"通过的片段   : {len(good_segs):,}（{hours:,.0f} 小时）")
    print(f"越界被拒     : {len(rejects):,}" + (f"（详见 {rej_p.name}）" if rejects else ""))
    print(f"帧率分布     : {dict(sorted(fps_hist.items()))}")
    print(f"\n索引 -> {idx_p}\n待导出 -> {seg_p}")


if __name__ == "__main__":
    main()
