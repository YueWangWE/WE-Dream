#!/usr/bin/env python3
"""Generate random latent_action file with the same key schema as extractor output.

This is useful for profiling pretraining throughput before real LAM extraction.
Inputs:
  - manifest parquet/jsonl (must contain episode_uid, src_frame_idx)
Outputs:
  - parquet/jsonl/npz with columns: episode_uid, src_frame_idx, latent_action(list[float])
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate random latent_action vectors from a frame manifest.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--manifest",
        required=True,
        help="Input frame manifest parquet/jsonl path (typically 30Hz).",
    )
    parser.add_argument(
        "--output_parquet",
        required=True,
        help="Output parquet path.",
    )
    parser.add_argument(
        "--output_jsonl",
        default="",
        help="Optional output jsonl path. Empty means skip.",
    )
    parser.add_argument(
        "--output_npz",
        default="",
        help="Optional output npz path. Empty means skip.",
    )
    parser.add_argument(
        "--latent_dim",
        type=int,
        default=32,
        help="Latent action dimension.",
    )
    parser.add_argument(
        "--dist",
        choices=["normal", "uniform"],
        default="normal",
        help="Random distribution for latent vectors.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--max_rows",
        type=int,
        default=None,
        help="Optional debug limit for number of rows.",
    )
    parser.add_argument(
        "--disable_tqdm",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    parser.add_argument(
        "--chunk_rows",
        type=int,
        default=200000,
        help="Rows per chunk for streaming read/write.",
    )
    parser.add_argument(
        "--npz_max_rows",
        type=int,
        default=5000000,
        help="Safety guard: refuse npz export when rows exceed this threshold.",
    )
    return parser.parse_args()


def _load_manifest(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return pd.DataFrame(rows)
    raise ValueError(f"Unsupported manifest suffix: {suffix}")


def _count_manifest_rows(path: Path) -> int | None:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pyarrow.parquet as pq  # type: ignore

        return int(pq.ParquetFile(path).metadata.num_rows)
    return None


def _iter_manifest_chunks(path: Path, chunk_rows: int):
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be > 0")

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore

        pf = pq.ParquetFile(path)
        names = set(pf.schema.names)
        required = {"episode_uid", "src_frame_idx"}
        missing = required - names
        if missing:
            raise KeyError(f"Manifest missing columns: {sorted(missing)}")

        for rb in pf.iter_batches(
            batch_size=int(chunk_rows), columns=["episode_uid", "src_frame_idx"]
        ):
            t = pa.Table.from_batches([rb])
            eps = [str(x) for x in t.column("episode_uid").to_pylist()]
            src = np.asarray(t.column("src_frame_idx").to_pylist(), dtype=np.int64)
            yield eps, src
        return

    if suffix == ".jsonl":
        eps_buf: list[str] = []
        src_buf: list[int] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                eps_buf.append(str(row["episode_uid"]))
                src_buf.append(int(row["src_frame_idx"]))
                if len(eps_buf) >= int(chunk_rows):
                    yield eps_buf, np.asarray(src_buf, dtype=np.int64)
                    eps_buf = []
                    src_buf = []
        if eps_buf:
            yield eps_buf, np.asarray(src_buf, dtype=np.int64)
        return

    raise ValueError(f"Unsupported manifest suffix: {suffix}")


def main() -> None:
    args = parse_args()

    if args.latent_dim <= 0:
        raise ValueError("latent_dim must be > 0")
    if args.chunk_rows <= 0:
        raise ValueError("chunk_rows must be > 0")

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")

    total_rows = _count_manifest_rows(manifest_path)
    if args.max_rows is not None:
        total_target_rows = min(int(args.max_rows), total_rows) if total_rows is not None else int(args.max_rows)
    else:
        total_target_rows = total_rows

    if args.output_npz and (total_target_rows is None or total_target_rows > int(args.npz_max_rows)):
        raise RuntimeError(
            "Refuse large npz export to avoid OOM. "
            f"rows={total_target_rows}, npz_max_rows={args.npz_max_rows}. "
            "Please remove --output_npz for full-scale run, or set a smaller --max_rows."
        )

    rng = np.random.default_rng(args.seed)

    out_pq = Path(args.output_parquet)
    out_pq.parent.mkdir(parents=True, exist_ok=True)

    import pyarrow as pa  # type: ignore
    import pyarrow.parquet as pq  # type: ignore

    parquet_writer: pq.ParquetWriter | None = None
    out_jsonl_handle = None
    if args.output_jsonl:
        out_jsonl = Path(args.output_jsonl)
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        out_jsonl_handle = out_jsonl.open("w", encoding="utf-8")

    npz_eps: list[np.ndarray] = []
    npz_src: list[np.ndarray] = []
    npz_lat: list[np.ndarray] = []

    written_rows = 0
    pbar = tqdm(
        total=total_target_rows,
        desc="Generating random latent actions",
        disable=args.disable_tqdm,
    )

    try:
        for eps, src in _iter_manifest_chunks(manifest_path, int(args.chunk_rows)):
            if args.max_rows is not None and written_rows >= int(args.max_rows):
                break
            if args.max_rows is not None:
                remain = int(args.max_rows) - written_rows
                if remain <= 0:
                    break
                if len(eps) > remain:
                    eps = eps[:remain]
                    src = src[:remain]

            n = len(eps)
            if n == 0:
                continue

            if args.dist == "normal":
                lat = rng.standard_normal((n, int(args.latent_dim)), dtype=np.float32)
            else:
                lat = rng.uniform(-1.0, 1.0, size=(n, int(args.latent_dim))).astype(np.float32)

            lat_list = lat.tolist()
            table = pa.Table.from_pydict(
                {
                    "episode_uid": eps,
                    "src_frame_idx": src.tolist(),
                    "latent_action": lat_list,
                }
            )
            if parquet_writer is None:
                parquet_writer = pq.ParquetWriter(str(out_pq), table.schema)
            parquet_writer.write_table(table)

            if out_jsonl_handle is not None:
                for e, s, z in zip(eps, src.tolist(), lat_list):
                    out_jsonl_handle.write(
                        json.dumps(
                            {
                                "episode_uid": e,
                                "src_frame_idx": int(s),
                                "latent_action": z,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

            if args.output_npz:
                npz_eps.append(np.asarray(eps, dtype=str))
                npz_src.append(src.astype(np.int64, copy=False))
                npz_lat.append(lat.astype(np.float32, copy=False))

            written_rows += n
            pbar.update(n)
    finally:
        pbar.close()
        if parquet_writer is not None:
            parquet_writer.close()
        if out_jsonl_handle is not None:
            out_jsonl_handle.close()

    if args.output_npz and written_rows > 0:
        out_npz = Path(args.output_npz)
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out_npz,
            episode_uid=np.concatenate(npz_eps, axis=0),
            src_frame_idx=np.concatenate(npz_src, axis=0),
            latent_action=np.concatenate(npz_lat, axis=0),
        )

    print("[generate_random_latent_actions] done")
    print(f"  manifest_rows: {total_rows if total_rows is not None else 'unknown'}")
    print(f"  output_rows: {written_rows}")
    print(f"  latent_dim: {args.latent_dim}")
    print(f"  dist: {args.dist}")
    print(f"  output_parquet: {out_pq}")
    if args.output_jsonl:
        print(f"  output_jsonl: {args.output_jsonl}")
    if args.output_npz:
        print(f"  output_npz: {args.output_npz}")


if __name__ == "__main__":
    main()

