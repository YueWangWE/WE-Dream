#!/usr/bin/env python3
"""Carve nested, distribution-matched training subsets from the v25 index.

Step 3.5.5 sampling. This writes new subset_*.jsonl files and nothing else --
latents, videos and meta/ are never opened. Step 4 routes latents by
episode_uid and symlinks only the videos a subset names, so sampling cannot
change what any episode looks like to the trainer; it only changes which ones
are present.

Targets are HOURS of footage, not episode counts (19,586 h total, ~5 min per
episode). Three properties the sampling has to hold, none of which anything
downstream re-checks:

  session-atomic  A session is one person doing one thing in one place, cut
                  into chunks and then episodes. The pieces never overlap --
                  every episode owns a distinct mp4 -- but they share the
                  background, actor and task, so they are visually near-
                  duplicates. Keeping a session whole is what lets a held-out
                  split be carved later without leaking; splitting one now is
                  not recoverable afterwards.

  nested          3k subset of 8k subset of 18k, so a scaling comparison varies
                  volume and nothing else. Each subset extends the previous one
                  rather than re-drawing, so this holds by construction.

  distribution-   Sessions range from 1 to 181 episodes and from minutes to
  matched         hours. Drawing sessions uniformly would hit the target hours
                  while skewing which *kind* of session got in -- a few giant
                  ones, or many tiny ones, depending on the draw. Instead
                  sessions are binned by total duration and every bin
                  contributes the same fraction of its hours, which pins the
                  duration profile and carries the correlated fields
                  (num_frames, episodes per session, native_fps) along with it.

Targets are aimed at slightly above the nominal figure (--overshoot_hours), so
that anything dropped later still leaves the subset at or over its name.

    python scripts/data/make_worldengine_v25_subsets.py \
      --index_jsonl data/worldengine_v25/index/mp4_index.jsonl \
      --target_hours 3000,8000,18000 --overshoot_hours 50 --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

FPS = 30.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index_jsonl", required=True)
    p.add_argument("--out_dir", default="", help="Default: <index dir>/subsets")
    p.add_argument("--target_hours", default="3000,8000,18000")
    p.add_argument("--overshoot_hours", type=float, default=50.0,
                   help="Aim this far above each target; the subset must never "
                        "come in under its nominal size.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--strata", type=int, default=20,
                   help="Equal-frequency duration bins over sessions.")
    p.add_argument("--tolerance", type=float, default=0.005,
                   help="Allowed relative deviation from target hours.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    index_path = Path(args.index_jsonl)
    out_dir = Path(args.out_dir) if args.out_dir else index_path.parent / "subsets"
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = sorted(float(x) for x in args.target_hours.split(","))

    # Keep raw lines: a subset must be a verbatim excerpt, so fields this
    # script never looks at still survive into Step 4.
    lines: list[str] = []
    sess_rows: dict[str, list[int]] = defaultdict(list)
    sess_frames: dict[str, int] = defaultdict(int)
    frames: list[int] = []
    with index_path.open() as fh:
        for i, line in enumerate(fh):
            line = line.rstrip("\n")
            if not line:
                continue
            r = json.loads(line)
            lines.append(line)
            s = str(r["session"])
            nf = int(r["num_frames"])
            sess_rows[s].append(i)
            sess_frames[s] += nf
            frames.append(nf)

    total_h = sum(frames) / FPS / 3600
    print(f"[subsets] index    {index_path}")
    print(f"[subsets] episodes {len(lines):,}   sessions {len(sess_rows):,}   "
          f"总时长 {total_h:,.0f} h")
    print(f"[subsets] seed {args.seed}   strata {args.strata}   "
          f"targets {[f'{t:,.0f}h' for t in targets]}   "
          f"overshoot +{args.overshoot_hours:,.0f}h")
    print()

    import random
    rng = random.Random(args.seed)

    # Equal-frequency bins by session duration. Sort by (duration, name) so the
    # boundaries do not depend on dict insertion order.
    by_dur = sorted(sess_rows, key=lambda s: (sess_frames[s], s))
    n_str = max(1, args.strata)
    strata: list[list[str]] = []
    step = len(by_dur) / n_str
    for k in range(n_str):
        lo, hi = int(k * step), int((k + 1) * step) if k < n_str - 1 else len(by_dur)
        block = by_dur[lo:hi]
        rng.shuffle(block)          # order within a stratum = draw order
        strata.append(block)
    stratum_h = [sum(sess_frames[s] for s in b) / FPS / 3600 for b in strata]

    print(f"  分层（按 session 时长等频分 {n_str} 层）")
    print(f"    每层 session 数 {len(strata[0]):,}~{len(strata[-1]):,}   "
          f"每层时长 {min(stratum_h):,.0f}~{max(stratum_h):,.0f} h")
    print()

    # Each stratum hands out the same fraction of its own hours, so the
    # duration profile of the subset matches the full set by construction.
    # cursor[k] = how many sessions of stratum k are already spoken for; it only
    # moves forward, which is what makes the subsets nested.
    cursor = [0] * n_str
    taken_h = [0.0] * n_str
    results: dict[float, tuple[list[str], float]] = {}
    chosen: list[str] = []

    for target in targets:
        aim = target + args.overshoot_hours
        frac = aim / total_h
        for k in range(n_str):
            want = stratum_h[k] * frac
            b = strata[k]
            while cursor[k] < len(b):
                s = b[cursor[k]]
                h = sess_frames[s] / FPS / 3600
                # Stop before overshooting this stratum's quota, unless taking
                # it lands closer to the quota than stopping does.
                if taken_h[k] + h > want and abs(taken_h[k] + h - want) > abs(taken_h[k] - want):
                    break
                chosen.append(s)
                taken_h[k] += h
                cursor[k] += 1
        got = sum(taken_h)
        results[target] = (list(chosen), got)

    print(f"{'名义':>9}  {'瞄准':>9}  {'实际':>9}  {'超出':>8}  "
          f"{'距瞄准':>8}  {'session':>9}  {'episode':>9}")
    ok = True
    for t in targets:
        sess, got = results[t]
        aim = t + args.overshoot_hours
        n_ep = sum(len(sess_rows[s]) for s in sess)
        dev = (got - aim) / aim
        if got < t or abs(dev) > args.tolerance:
            ok = False
        print(f"{t:>8,.0f}h  {aim:>8,.0f}h  {got:>8,.0f}h  {got-t:>+7,.0f}h  "
              f"{dev*100:>+7.3f}%  {len(sess):>9,}  {n_ep:>9,}")
    if not ok:
        print(f"\n  WARN: 有子集低于名义值，或距瞄准值偏差超过 "
              f"{args.tolerance*100:.1f}%")
    print()

    written: dict[float, Path] = {}
    for t in targets:
        sess, got = results[t]
        rows = sorted(i for s in sess for i in sess_rows[s])
        out = out_dir / f"subset_{int(t/1000)}kh.jsonl"
        with out.open("w") as fh:
            for i in rows:
                fh.write(lines[i] + "\n")
        h = hashlib.md5(out.read_bytes()).hexdigest()
        written[t] = out
        print(f"  {out}   {len(rows):,} 行   {out.stat().st_size/1e6:.1f} MB   "
              f"md5 {h[:12]}")

    # Recorded so verification can later prove the index was never rewritten.
    src_md5 = hashlib.md5(index_path.read_bytes()).hexdigest()
    meta = {
        "source_index": str(index_path),
        "source_md5": src_md5,
        "source_size": index_path.stat().st_size,
        "source_episodes": len(lines),
        "source_sessions": len(sess_rows),
        "source_hours": round(total_h, 2),
        "seed": args.seed,
        "strata": n_str,
        "overshoot_hours": args.overshoot_hours,
        "session_atomic": True,
        "nested": True,
        "subsets": {
            f"{int(t/1000)}kh": {
                "path": str(written[t]),
                "nominal_hours": t,
                "aim_hours": t + args.overshoot_hours,
                "actual_hours": round(results[t][1], 2),
                "sessions": len(results[t][0]),
                "episodes": sum(len(sess_rows[s]) for s in results[t][0]),
            } for t in targets
        },
    }
    mp = out_dir / "subsets_manifest.json"
    mp.write_text(json.dumps(meta, indent=2))
    print(f"\n  {mp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
