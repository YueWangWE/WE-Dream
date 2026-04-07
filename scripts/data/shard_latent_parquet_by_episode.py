#!/usr/bin/env python3
"""Shard latent table by episode_uid hash for faster selective loading.

Input latent table must contain:
- episode_uid
- src_frame_idx
- latent vector column (latent_action / latent / z_rep / z_mu / element)

Output:
- output_dir/shard_0000.parquet ... shard_{N-1}.parquet
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa  # type: ignore
import pyarrow.parquet as pq  # type: ignore
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Shard latent parquet/jsonl by episode_uid hash.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--latent_file", required=True, help="Input latent parquet/jsonl path.")
    parser.add_argument("--output_dir", required=True, help="Output shard directory.")
    parser.add_argument("--num_shards", type=int, default=64, help="Number of shards.")
    parser.add_argument("--chunk_rows", type=int, default=50000, help="Read chunk size.")
    parser.add_argument(
        "--max_rows",
        type=int,
        default=None,
        help="Debug option: process at most N rows.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output directory.")
    return parser.parse_args()


def _stable_shard_id(uid: str, num_shards: int) -> int:
    h = hashlib.md5(uid.encode("utf-8")).hexdigest()
    return int(h, 16) % num_shards


def _detect_latent_col(cols: list[str]) -> str:
    candidates = ("latent_action", "latent", "z_rep", "z_mu", "element")
    for c in candidates:
        if c in cols:
            return c
    rest = [c for c in cols if c not in ("episode_uid", "src_frame_idx")]
    if not rest:
        raise KeyError("No latent vector column found.")
    return rest[0]


def _iter_batches(path: Path, chunk_rows: int):
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        pf = pq.ParquetFile(path)
        cols = pf.schema_arrow.names
        latent_col = _detect_latent_col(cols)
        need = {"episode_uid", "src_frame_idx", latent_col}
        miss = need - set(cols)
        if miss:
            raise KeyError(f"latent table missing columns: {sorted(miss)}")
        for rb in pf.iter_batches(
            batch_size=int(chunk_rows), columns=["episode_uid", "src_frame_idx", latent_col]
        ):
            t = pa.Table.from_batches([rb])
            eps = [str(x) for x in t.column("episode_uid").to_pylist()]
            srcs = t.column("src_frame_idx").to_pylist()
            lats = t.column(latent_col).to_pylist()
            yield eps, [int(x) for x in srcs], lats
        return
    if suffix == ".jsonl":
        eps_buf: list[str] = []
        src_buf: list[int] = []
        lat_buf: list[Any] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                cols = list(row.keys())
                latent_col = _detect_latent_col(cols)
                eps_buf.append(str(row["episode_uid"]))
                src_buf.append(int(row["src_frame_idx"]))
                lat_buf.append(row[latent_col])
                if len(eps_buf) >= int(chunk_rows):
                    yield eps_buf, src_buf, lat_buf
                    eps_buf, src_buf, lat_buf = [], [], []
        if eps_buf:
            yield eps_buf, src_buf, lat_buf
        return
    raise ValueError(f"Unsupported latent_file suffix: {suffix}")


def _infer_total_rows(path: Path, max_rows: int | None) -> int | None:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        pf = pq.ParquetFile(path)
        total = int(pf.metadata.num_rows)
        if max_rows is not None:
            total = min(total, int(max_rows))
        return total
    return int(max_rows) if max_rows is not None else None


def main() -> None:
    args = parse_args()
    if args.num_shards <= 0:
        raise ValueError("num_shards must be > 0")
    if args.chunk_rows <= 0:
        raise ValueError("chunk_rows must be > 0")
    if args.max_rows is not None and args.max_rows <= 0:
        raise ValueError("max_rows must be > 0")

    in_path = Path(args.latent_file)
    if not in_path.exists():
        raise FileNotFoundError(f"latent_file not found: {in_path}")
    out_dir = Path(args.output_dir)
    if out_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{out_dir} exists; pass --overwrite")
        for p in out_dir.glob("*.parquet"):
            p.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    writers: dict[int, pq.ParquetWriter] = {}
    rows_per_shard = [0] * int(args.num_shards)
    total = 0
    total_rows_hint = _infer_total_rows(in_path, args.max_rows)

    def _write_batch(shard_id: int, eps: list[str], srcs: list[int], lats: list[Any]) -> None:
        if not eps:
            return
        table = pa.Table.from_pydict(
            {
                "episode_uid": eps,
                "src_frame_idx": srcs,
                "latent_action": lats,
            }
        )
        if shard_id not in writers:
            out_path = out_dir / f"shard_{shard_id:04d}.parquet"
            writers[shard_id] = pq.ParquetWriter(str(out_path), table.schema)
        writers[shard_id].write_table(table)

    try:
        pbar = tqdm(total=total_rows_hint, desc="Sharding latent rows", unit="rows")
        for eps, srcs, lats in _iter_batches(in_path, int(args.chunk_rows)):
            if args.max_rows is not None and total >= int(args.max_rows):
                break

            if args.max_rows is not None:
                remain = int(args.max_rows) - total
                if remain <= 0:
                    break
                if len(eps) > remain:
                    eps = eps[:remain]
                    srcs = srcs[:remain]
                    lats = lats[:remain]

            bucket_idx: dict[int, list[int]] = {}
            for i, ep in enumerate(eps):
                sid = _stable_shard_id(ep, int(args.num_shards))
                bucket_idx.setdefault(sid, []).append(i)

            for sid, idxs in bucket_idx.items():
                sub_eps = [eps[i] for i in idxs]
                sub_src = [srcs[i] for i in idxs]
                sub_lat = [lats[i] for i in idxs]
                _write_batch(sid, sub_eps, sub_src, sub_lat)
                rows_per_shard[sid] += len(idxs)
                total += len(idxs)
                pbar.update(len(idxs))
        pbar.close()
    finally:
        for w in writers.values():
            w.close()

    non_empty = sum(1 for n in rows_per_shard if n > 0)
    print("[shard_latent_parquet_by_episode] done")
    print(f"  input: {in_path}")
    print(f"  output_dir: {out_dir}")
    print(f"  num_shards: {args.num_shards}")
    print(f"  non_empty_shards: {non_empty}")
    print(f"  total_rows: {total}")


if __name__ == "__main__":
    main()

