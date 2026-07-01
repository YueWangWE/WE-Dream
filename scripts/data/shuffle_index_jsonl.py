#!/usr/bin/env python3
"""Globally shuffle the LINE ORDER of a per-line JSONL file with a fixed seed.

Two uses:

  (A) Pre-convert: shuffle the per-episode mp4 index (worldengine_index_mp4.jsonl)
      BEFORE running convert_30hz_manifest_to_lerobot.py. convert assigns
      episode_index in the order episodes appear in the index, so shuffling the
      index de-correlates same-session episodes across training shards
      (shards are contiguous-episode groups) -> much better batch diversity.
      Latent rows are matched by episode_uid (order-independent), so this is safe.

  (B) Post-convert (already have a LeRobot/GEAR dataset): shuffle
      meta/episodes.jsonl. Training shards are cut along the row order of
      episodes.jsonl, while parquet/video are located by episode_index VALUE
      (episode_index // chunk_size). So reordering the rows alone re-groups the
      training shards WITHOUT touching parquet/video/stats and WITHOUT changing
      any episode_index value. split ranges in info.json filter by episode_index
      value too, so they are unaffected.

Writes atomically (.tmp -> os.replace). Optionally keeps a .bak backup.
Verifies the line count is preserved.
"""
import argparse
import json
import os
import random
import shutil


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Path to the JSONL file to shuffle.")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for reproducibility (default: 42).")
    ap.add_argument("--output", default=None, help="Output path (default: overwrite --input in place).")
    ap.add_argument("--backup", action="store_true", help="Save <input>.bak before overwriting in place.")
    ap.add_argument("--validate-json", action="store_true",
                    help="Parse every line as JSON to catch corruption before writing (slower).")
    args = ap.parse_args()

    with open(args.input, "r") as f:
        lines = [ln for ln in f if ln.strip()]
    n = len(lines)
    if n == 0:
        raise SystemExit(f"[error] {args.input} has no non-empty lines")

    if args.validate_json:
        for i, ln in enumerate(lines):
            try:
                json.loads(ln)
            except json.JSONDecodeError as e:
                raise SystemExit(f"[error] line {i} is not valid JSON: {e}")

    rng = random.Random(args.seed)
    rng.shuffle(lines)
    assert len(lines) == n, "line count changed during shuffle (should be impossible)"

    out = args.output or args.input
    if args.output is None and args.backup:
        bak = args.input + ".bak"
        shutil.copy2(args.input, bak)
        print(f"[backup] {bak}")

    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        f.writelines(lines)
    os.replace(tmp, out)

    # Sanity: re-count written lines.
    with open(out, "r") as f:
        written = sum(1 for ln in f if ln.strip())
    assert written == n, f"written line count {written} != original {n}"
    print(f"[ok] shuffled {n} lines (seed={args.seed}) -> {out}")


if __name__ == "__main__":
    main()
