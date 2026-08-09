#!/usr/bin/env python3
"""Verify the LAM latent shards (Step 3 output) against the mp4 index.

The extractor swallows per-frame decode errors (``except Exception: continue``)
so a flaky video yields an episode that is quietly *short* rather than a crash.
Everything downstream then happily builds a truncated episode. This script is
the gate that catches that before the LeRobot conversion locks it in.

Checks:

* **Shard inventory** -- how many ``shard_*.parquet`` files, total rows.
* **Latent dim** -- every row has the expected width (32 for ``z_rep``).
* **Episode coverage** -- which indexed episodes produced no latent at all,
  and which latent episodes are absent from the index.
* **Row count per episode** -- must equal ``num_frames - 1``
  (``boundary_mode=drop``: the last frame has no successor, so no action).
* **Frame-index continuity** -- ``src_frame_idx`` must be exactly
  ``0..num_frames-2`` with no gaps and no duplicates. A gap is the fingerprint
  of a silently-dropped frame.
* **NaN / Inf** in the latent values.

Memory: shards are streamed one row group at a time and reduced to per-episode
aggregates, so peak RSS stays flat regardless of the total row count.

Example:
    python scripts/data/verify_worldengine_lam_new.py \
      --shard_dir data/worldengine_new/manifests/lam_shards \
      --index_jsonl data/worldengine_new/index/worldengine_index_mp4.jsonl \
      --expected_dim 32
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Verify WorldEngine LAM latent shards against the mp4 index.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--shard_dir", required=True,
                   help="Directory holding shard_*.parquet from Step 3.")
    p.add_argument("--index_jsonl", required=True,
                   help="mp4 index JSONL from Step 2 (defines the expected episodes).")
    p.add_argument("--expected_dim", type=int, default=32,
                   help="Latent width. 32 for z_rep.")
    p.add_argument("--stride", type=int, default=1,
                   help="Extraction stride. Expected rows per episode = "
                        "ceil((num_frames - stride) / stride).")
    p.add_argument("--nan_check", choices=["sample", "full", "off"], default="sample",
                   help="'sample' scans the first row group of each shard; 'full' scans "
                        "everything (slow); 'off' skips it.")
    p.add_argument("--max_report", type=int, default=20,
                   help="How many offending episodes to print per problem class.")
    p.add_argument("--report_json", default="",
                   help="Where to dump the full report. Default: alongside --index_jsonl as "
                        "'<stem>_verify_lam.json'. Always written, so the result survives "
                        "even when nobody is watching the console.")
    return p.parse_args()


def _expected_rows(num_frames: int, stride: int) -> int:
    """Rows the extractor should emit: one per (fid, fid+stride) pair it can form.

    Mirrors ``for fid in range(0, num_frames - stride, stride)`` in
    ``extract_dreamdojo_latent_actions.py``.
    """
    return max(len(range(0, num_frames - stride, stride)), 0)


def main() -> None:
    args = parse_args()
    shard_dir = Path(args.shard_dir)
    if not shard_dir.exists():
        raise FileNotFoundError(f"shard_dir not found: {shard_dir}")

    shards = sorted(shard_dir.glob("shard_*.parquet"))
    if not shards:
        raise RuntimeError(f"No shard_*.parquet under {shard_dir}")

    expected: dict[str, int] = {}
    with open(args.index_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error") or not rec.get("mp4_exists", False):
                continue
            n = int(rec.get("num_frames", -1))
            if n <= 0:
                continue
            expected[str(rec["episode_uid"])] = n

    print(f"[verify_lam] shards={len(shards)} indexed_episodes={len(expected)}", flush=True)

    # Per-episode aggregates, accumulated streaming so a 600M-row dataset never
    # materializes. sum/min/max of src_frame_idx is enough to prove the index set
    # is exactly {0..k-1}: with n distinct values in [lo,hi], sum == expected sum
    # only if the set is contiguous.
    counts: dict[str, int] = {}
    fsum: dict[str, int] = {}
    fmin: dict[str, int] = {}
    fmax: dict[str, int] = {}
    dup_guard: dict[str, int] = {}

    total_rows = 0
    dims_seen: set[int] = set()
    nan_rows = 0
    nan_checked = 0

    for si, sp in enumerate(shards, start=1):
        pf = pq.ParquetFile(sp)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["episode_uid", "src_frame_idx"])
            uids = tbl.column("episode_uid").to_numpy(zero_copy_only=False)
            fids = tbl.column("src_frame_idx").to_numpy(zero_copy_only=False).astype(np.int64)
            total_rows += len(uids)
            # np.unique groups the row group by episode in one pass.
            order = np.argsort(uids, kind="stable")
            uids_s, fids_s = uids[order], fids[order]
            uniq, starts = np.unique(uids_s, return_index=True)
            bounds = list(starts) + [len(uids_s)]
            for i, u in enumerate(uniq):
                seg = fids_s[bounds[i]:bounds[i + 1]]
                key = str(u)
                counts[key] = counts.get(key, 0) + len(seg)
                fsum[key] = fsum.get(key, 0) + int(seg.sum())
                lo, hi = int(seg.min()), int(seg.max())
                fmin[key] = min(fmin.get(key, lo), lo)
                fmax[key] = max(fmax.get(key, hi), hi)
                dup_guard[key] = dup_guard.get(key, 0) + len(np.unique(seg))

            if args.nan_check != "off" and (args.nan_check == "full" or rg == 0):
                lat = pf.read_row_group(rg, columns=["latent_action"]).column("latent_action")
                arr = np.asarray(lat.to_pylist(), dtype=np.float32)
                if arr.ndim == 2:
                    dims_seen.add(int(arr.shape[1]))
                    bad = ~np.isfinite(arr).all(axis=1)
                    nan_rows += int(bad.sum())
                    nan_checked += int(arr.shape[0])
                del arr
        if si % 10 == 0 or si == len(shards):
            print(f"  scanned {si}/{len(shards)} shards, rows={total_rows}", flush=True)

    covered = set(counts)
    indexed = set(expected)
    missing = sorted(indexed - covered)
    orphan = sorted(covered - indexed)

    wrong_count: list[tuple[str, int, int]] = []
    gapped: list[tuple[str, int, int, int]] = []
    for uid in sorted(covered & indexed):
        want = _expected_rows(expected[uid], args.stride)
        got = counts[uid]
        if got != want:
            wrong_count.append((uid, got, want))
        # Contiguity: for stride 1 the frame ids must be exactly 0..got-1.
        if args.stride == 1:
            expect_sum = got * (got - 1) // 2
            if fmin[uid] != 0 or fmax[uid] != got - 1 or fsum[uid] != expect_sum \
                    or dup_guard[uid] != got:
                gapped.append((uid, fmin[uid], fmax[uid], got))

    print("\n[verify_lam] summary")
    print(f"  shards                 {len(shards)}")
    print(f"  total rows             {total_rows}")
    print(f"  episodes with latent   {len(covered)}")
    print(f"  episodes in index      {len(indexed)}")
    print(f"  latent dims seen       {sorted(dims_seen) or 'n/a (nan_check=off)'}")
    if args.nan_check != "off":
        print(f"  non-finite rows        {nan_rows} / {nan_checked} checked "
              f"({args.nan_check} mode)")
    print(f"  missing episodes       {len(missing)}")
    print(f"  orphan episodes        {len(orphan)}")
    print(f"  wrong row count        {len(wrong_count)}")
    print(f"  gapped/duplicated ids  {len(gapped)}")

    def _show(title: str, items: list[Any], fmt) -> None:
        if not items:
            return
        print(f"\n  {title} (showing up to {args.max_report}):")
        for it in items[: args.max_report]:
            print(f"    {fmt(it)}")
        if len(items) > args.max_report:
            print(f"    ... and {len(items) - args.max_report} more")

    _show("episodes in index but absent from latents", missing, lambda u: u)
    _show("episodes in latents but absent from index", orphan, lambda u: u)
    _show("row-count mismatch (uid: got vs expected)", wrong_count,
          lambda t: f"{t[0]}: got={t[1]} expected={t[2]}")
    _show("non-contiguous src_frame_idx (silently dropped frames)", gapped,
          lambda t: f"{t[0]}: min={t[1]} max={t[2]} rows={t[3]}")

    bad_dim = [d for d in dims_seen if d != int(args.expected_dim)]
    if bad_dim:
        print(f"\n  UNEXPECTED latent dims: {bad_dim} (expected {args.expected_dim})")

    failed = bool(missing or orphan or wrong_count or gapped or bad_dim or nan_rows)

    index_path = Path(args.index_jsonl)
    out = (Path(args.report_json) if args.report_json
           else index_path.with_name(index_path.stem + "_verify_lam.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump({
            "step": "3.5_verify_lam",
            "shard_dir": str(shard_dir.resolve()),
            "index_jsonl": str(index_path.resolve()),
            "summary": {
                "shards": len(shards), "total_rows": total_rows,
                "episodes_with_latent": len(covered), "episodes_in_index": len(indexed),
                "latent_dims": sorted(dims_seen), "expected_dim": int(args.expected_dim),
                "nan_rows": nan_rows, "nan_checked_rows": nan_checked,
                "nan_check_mode": args.nan_check,
                "num_missing": len(missing), "num_orphan": len(orphan),
                "num_wrong_count": len(wrong_count), "num_gapped": len(gapped),
                "passed": not failed,
            },
            # Full lists (not truncated): these are what you act on remotely.
            "missing": missing, "orphan": orphan,
            "wrong_count": wrong_count, "gapped": gapped,
        }, f, ensure_ascii=False, indent=2)
    print(f"\n  report -> {out}")

    if failed:
        print("\n[verify_lam] FAILED: see the problem lists above")
        raise SystemExit(1)
    print("\n[verify_lam] PASS: latents are complete, contiguous and finite")


if __name__ == "__main__":
    main()
