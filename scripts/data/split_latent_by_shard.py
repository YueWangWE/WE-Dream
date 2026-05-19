#!/usr/bin/env python3
"""Split the merged LAM latent parquet into N per-shard files.

Multi-node convert assigns each episode a deterministic global episode_idx
(position in the filtered index JSONL, see _build_uid_to_idx_map in
convert_30hz_manifest_to_lerobot.py).  Node k only converts episodes where
episode_idx %% num_shards == k.  If every node points --latent_file at the
single 18 GB merged parquet, all N nodes re-scan the whole file every batch
(N x beegfs read amplification + contention).

This script pre-routes rows so node k reads only its ~1/N slice:

  dreamdojo_latent_actions.parquet
    -> dreamdojo_latent_actions_shard0of3.parquet
       dreamdojo_latent_actions_shard1of3.parquet
       dreamdojo_latent_actions_shard2of3.parquet

The uid_to_idx logic here is kept byte-for-byte identical to
_build_uid_to_idx_map so shard ids match what convert computes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow as pa  # type: ignore
import pyarrow.compute as pc  # type: ignore
import pyarrow.parquet as pq  # type: ignore


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pre-split merged latent parquet by deterministic episode_idx %% num_shards.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--index_jsonl", required=True, help="Same index JSONL convert uses.")
    p.add_argument("--latent_file", required=True, help="Merged latent parquet to split.")
    p.add_argument("--num_shards", type=int, default=3, help="Number of nodes/shards.")
    p.add_argument(
        "--frame_source",
        choices=["mp4", "egoverse_zarr"],
        default="egoverse_zarr",
    )
    p.add_argument(
        "--read_batch_rows",
        type=int,
        default=1_000_000,
        help="Streaming read batch size (rows).",
    )
    return p.parse_args()


def _build_uid_to_idx_map(index_path: Path, frame_source_is_mp4: bool) -> dict[str, int]:
    """Identical filter/order to convert_30hz_manifest_to_lerobot._build_uid_to_idx_map."""
    uid_to_idx: dict[str, int] = {}
    with index_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error"):
                continue
            n = int(rec.get("num_frames", -1))
            if n <= 0 or n < 50:
                continue
            if frame_source_is_mp4 and not rec.get("mp4_exists", False):
                continue
            if not frame_source_is_mp4 and not rec.get("has_front_camera", False):
                continue
            ep_uid = str(rec["episode_uid"])
            if ep_uid not in uid_to_idx:
                uid_to_idx[ep_uid] = len(uid_to_idx)
    return uid_to_idx


def main() -> None:
    args = parse_args()
    index_path = Path(args.index_jsonl)
    latent_path = Path(args.latent_file)
    n = int(args.num_shards)
    frame_source_is_mp4 = args.frame_source == "mp4"

    print(f"[split] index:      {index_path}")
    print(f"[split] latent:     {latent_path}")
    print(f"[split] num_shards: {n}")

    uid_to_idx = _build_uid_to_idx_map(index_path, frame_source_is_mp4)
    print(f"[split] uid_to_idx: {len(uid_to_idx)} episodes")

    # uid -> shard id; -1 for uids absent from the map (defensive, expect 0).
    uid_to_shard = {u: (i % n) for u, i in uid_to_idx.items()}

    out_paths = [
        latent_path.with_name(f"{latent_path.stem}_shard{k}of{n}.parquet")
        for k in range(n)
    ]
    writers: list[pq.ParquetWriter | None] = [None] * n
    counts = [0] * n
    orphan_rows = 0

    pf = pq.ParquetFile(str(latent_path))
    schema = pf.schema_arrow
    total = pf.metadata.num_rows
    seen = 0

    for rb in pf.iter_batches(batch_size=int(args.read_batch_rows)):
        tbl = pa.Table.from_batches([rb], schema=schema)
        uids = tbl.column("episode_uid").to_pylist()
        shard_ids = [uid_to_shard.get(u, -1) for u in uids]
        orphan_rows += sum(1 for s in shard_ids if s < 0)
        sid_arr = pa.array(shard_ids, type=pa.int32())
        for k in range(n):
            mask = pc.equal(sid_arr, k)
            sub = tbl.filter(mask)
            if sub.num_rows == 0:
                continue
            if writers[k] is None:
                writers[k] = pq.ParquetWriter(str(out_paths[k]), schema)
            writers[k].write_table(sub)
            counts[k] += sub.num_rows
        seen += tbl.num_rows
        print(f"  scanned {seen:,}/{total:,}  shard_rows={counts}", flush=True)

    for w in writers:
        if w is not None:
            w.close()

    print("[split] done")
    for k in range(n):
        print(f"  shard{k}: rows={counts[k]:,}  -> {out_paths[k]}")
    if orphan_rows:
        print(f"[split] WARNING: {orphan_rows} rows had episode_uid not in index map (dropped)")


if __name__ == "__main__":
    main()
