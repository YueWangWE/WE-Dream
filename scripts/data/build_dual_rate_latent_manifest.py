#!/usr/bin/env python3
"""Build dual-rate training manifest: 5Hz video chunk + 30Hz latent action chunk.

This script merges:
- video manifest rows (typically sampled at 5Hz)
- frame-level latent actions (typically sampled at 30Hz)

For each anchor video row, it constructs:
- a video frame index chunk (e.g. 8 frames at 5Hz)
- a latent action chunk (e.g. 48 steps at 30Hz)
starting from the same src_frame_idx in source frame units.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build dual-rate manifest with latent action chunks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--video_manifest",
        required=True,
        help="Video manifest parquet/jsonl (e.g. 5Hz frame manifest).",
    )
    parser.add_argument(
        "--latent_file",
        required=True,
        help="Frame-level latent file (parquet/csv/npz/jsonl).",
    )
    parser.add_argument(
        "--output_parquet",
        default="data/egoverse/manifests/egoverse_5hz_with_30hz_latent_h48.parquet",
        help="Output parquet path.",
    )
    parser.add_argument(
        "--output_jsonl",
        default="data/egoverse/manifests/egoverse_5hz_with_30hz_latent_h48.jsonl",
        help="Output jsonl path.",
    )
    parser.add_argument(
        "--output_missing_jsonl",
        default="data/egoverse/manifests/egoverse_5hz_missing_30hz_latent_h48.jsonl",
        help="Rows that fail to construct a complete action chunk.",
    )
    parser.add_argument(
        "--action_horizon",
        type=int,
        default=48,
        help="Number of 30Hz latent steps per training sample.",
    )
    parser.add_argument(
        "--action_stride",
        type=int,
        default=1,
        help="Stride between latent steps inside each chunk (in latent frame index units).",
    )
    parser.add_argument(
        "--video_fps",
        type=float,
        default=5.0,
        help="Video sampling FPS metadata saved to output.",
    )
    parser.add_argument(
        "--action_fps",
        type=float,
        default=30.0,
        help="Action sampling FPS metadata saved to output.",
    )
    parser.add_argument(
        "--video_horizon",
        type=int,
        default=8,
        help="Number of video frames per training sample.",
    )
    parser.add_argument(
        "--video_stride",
        type=int,
        default=0,
        help=(
            "Stride between video frames in source frame units. "
            "Use 0 to auto-compute from round(action_fps/video_fps)."
        ),
    )
    parser.add_argument(
        "--boundary_mode",
        choices=["drop", "repeat_last", "pad_zero"],
        default="drop",
        help="How to handle missing tail latent steps.",
    )
    parser.add_argument(
        "--parquet_chunk_rows",
        type=int,
        default=50000,
        help="Rows per parquet write chunk.",
    )
    parser.add_argument(
        "--max_rows",
        type=int,
        default=None,
        help="Debug option: process at most N video rows.",
    )
    return parser.parse_args()


def _load_video_manifest(path: Path):
    import pandas as pd  # type: ignore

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
    raise ValueError(f"Unsupported video_manifest suffix: {suffix}")


def _parse_latent_cell(v: Any) -> list[float]:
    if isinstance(v, list):
        return [float(x) for x in v]
    if isinstance(v, np.ndarray):
        return [float(x) for x in v.tolist()]
    if isinstance(v, str):
        vv = v.strip()
        if not vv:
            return []
        try:
            arr = json.loads(vv)
        except json.JSONDecodeError:
            arr = ast.literal_eval(vv)
        if not isinstance(arr, list):
            raise ValueError(f"latent_action string does not decode to list: {v}")
        return [float(x) for x in arr]
    raise ValueError(f"Unsupported latent_action cell type: {type(v)}")


def _load_latent_table(path: Path):
    import pandas as pd  # type: ignore

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        df = pd.DataFrame(rows)
    elif suffix == ".npz":
        data = np.load(path, allow_pickle=True)
        for key in ("episode_uid", "src_frame_idx", "latent_action"):
            if key not in data:
                raise KeyError(f"npz missing key: {key}")
        ep = np.asarray(data["episode_uid"]).astype(str)
        fid = np.asarray(data["src_frame_idx"]).astype(int)
        lat = np.asarray(data["latent_action"])
        if lat.ndim != 2:
            raise ValueError(f"npz latent_action must be [N, D], got {lat.shape}")
        df = pd.DataFrame(
            {
                "episode_uid": ep.tolist(),
                "src_frame_idx": fid.tolist(),
                "latent_action": lat.tolist(),
            }
        )
    else:
        raise ValueError(f"Unsupported latent_file suffix: {suffix}")

    need = {"episode_uid", "src_frame_idx", "latent_action"}
    miss = need - set(df.columns)
    if miss:
        raise KeyError(f"latent table missing required columns: {sorted(miss)}")
    df = df.copy()
    df["episode_uid"] = df["episode_uid"].astype(str)
    df["src_frame_idx"] = df["src_frame_idx"].astype(int)
    df["latent_action"] = df["latent_action"].map(_parse_latent_cell)
    return df


def _build_latent_lookup(df) -> tuple[dict[str, dict[int, list[float]]], int]:
    lookup: dict[str, dict[int, list[float]]] = {}
    latent_dim = -1
    for row in df.itertuples(index=False):
        ep = str(getattr(row, "episode_uid"))
        fid = int(getattr(row, "src_frame_idx"))
        lat = list(getattr(row, "latent_action"))
        if latent_dim < 0 and len(lat) > 0:
            latent_dim = len(lat)
        lookup.setdefault(ep, {})[fid] = lat
    return lookup, latent_dim


def _construct_chunk(
    *,
    latent_map: dict[int, list[float]],
    start_idx: int,
    action_horizon: int,
    action_stride: int,
    latent_dim: int,
    boundary_mode: str,
) -> tuple[list[list[float]] | None, str]:
    out: list[list[float]] = []
    for k in range(action_horizon):
        fid = start_idx + k * action_stride
        lat = latent_map.get(fid)
        if lat is None:
            if boundary_mode == "drop":
                return None, f"missing_fid:{fid}"
            if boundary_mode == "repeat_last":
                if out:
                    lat = out[-1]
                else:
                    return None, f"missing_fid:{fid}"
            elif boundary_mode == "pad_zero":
                if latent_dim <= 0:
                    return None, "latent_dim_unknown"
                lat = [0.0] * latent_dim
            else:
                return None, f"unsupported_boundary_mode:{boundary_mode}"
        out.append([float(x) for x in lat])
    return out, ""


def _construct_video_idx_chunk(
    *,
    video_idx_set: set[int],
    start_idx: int,
    video_horizon: int,
    video_stride: int,
    boundary_mode: str,
) -> tuple[list[int] | None, str]:
    out: list[int] = []
    for k in range(video_horizon):
        fid = start_idx + k * video_stride
        if fid not in video_idx_set:
            if boundary_mode == "drop":
                return None, f"missing_video_fid:{fid}"
            if boundary_mode == "repeat_last":
                if out:
                    fid = out[-1]
                else:
                    return None, f"missing_video_fid:{fid}"
            elif boundary_mode == "pad_zero":
                if out:
                    fid = out[-1]
                else:
                    return None, f"missing_video_fid:{fid}"
            else:
                return None, f"unsupported_boundary_mode:{boundary_mode}"
        out.append(int(fid))
    return out, ""


def main() -> None:
    args = parse_args()
    video_manifest_path = Path(args.video_manifest)
    latent_path = Path(args.latent_file)
    if not video_manifest_path.exists():
        raise FileNotFoundError(f"video_manifest not found: {video_manifest_path}")
    if not latent_path.exists():
        raise FileNotFoundError(f"latent_file not found: {latent_path}")
    if args.action_horizon <= 0:
        raise ValueError("action_horizon must be > 0")
    if args.action_stride <= 0:
        raise ValueError("action_stride must be > 0")
    if args.video_horizon <= 0:
        raise ValueError("video_horizon must be > 0")
    if args.parquet_chunk_rows <= 0:
        raise ValueError("parquet_chunk_rows must be > 0")
    if args.video_stride < 0:
        raise ValueError("video_stride must be >= 0")

    if args.video_stride == 0:
        ratio = args.action_fps / args.video_fps
        video_stride = int(round(ratio))
        if video_stride <= 0:
            raise ValueError(
                f"Invalid auto video_stride from action_fps/video_fps={ratio}. "
                "Please pass --video_stride explicitly."
            )
    else:
        video_stride = int(args.video_stride)

    video_df = _load_video_manifest(video_manifest_path)
    if args.max_rows is not None:
        video_df = video_df.head(int(args.max_rows)).copy()
    for c in ("episode_uid", "src_frame_idx"):
        if c not in video_df.columns:
            raise KeyError(f"video_manifest missing required column: {c}")
    video_df = video_df.copy()
    video_df["episode_uid"] = video_df["episode_uid"].astype(str)
    video_df["src_frame_idx"] = video_df["src_frame_idx"].astype(int)
    video_idx_lookup: dict[str, set[int]] = (
        video_df.groupby("episode_uid")["src_frame_idx"].apply(lambda s: set(int(x) for x in s)).to_dict()
    )

    latent_df = _load_latent_table(latent_path)
    latent_lookup, latent_dim = _build_latent_lookup(latent_df)
    if latent_dim <= 0:
        raise RuntimeError("Cannot infer latent dimension from latent file.")

    out_parquet = Path(args.output_parquet)
    out_jsonl = Path(args.output_jsonl)
    out_missing = Path(args.output_missing_jsonl)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_missing.parent.mkdir(parents=True, exist_ok=True)

    import pyarrow as pa  # type: ignore
    import pyarrow.parquet as pq  # type: ignore

    parquet_writer = None
    chunk_rows: list[dict[str, Any]] = []
    out_count = 0
    missing_count = 0

    def flush_chunk() -> None:
        nonlocal parquet_writer
        if not chunk_rows:
            return
        table = pa.Table.from_pylist(chunk_rows)
        if parquet_writer is None:
            parquet_writer = pq.ParquetWriter(str(out_parquet), table.schema)
        parquet_writer.write_table(table)
        chunk_rows.clear()

    with out_jsonl.open("w", encoding="utf-8") as f_out, out_missing.open("w", encoding="utf-8") as f_miss:
        for row in video_df.to_dict(orient="records"):
            ep = str(row["episode_uid"])
            start_idx = int(row["src_frame_idx"])
            lat_map = latent_lookup.get(ep, {})
            if not lat_map:
                miss_row = dict(row)
                miss_row["missing_reason"] = "episode_not_in_latent"
                f_miss.write(json.dumps(miss_row, ensure_ascii=False) + "\n")
                missing_count += 1
                continue

            chunk, reason = _construct_chunk(
                latent_map=lat_map,
                start_idx=start_idx,
                action_horizon=int(args.action_horizon),
                action_stride=int(args.action_stride),
                latent_dim=int(latent_dim),
                boundary_mode=args.boundary_mode,
            )
            if chunk is None:
                miss_row = dict(row)
                miss_row["missing_reason"] = reason
                f_miss.write(json.dumps(miss_row, ensure_ascii=False) + "\n")
                missing_count += 1
                continue

            vchunk, v_reason = _construct_video_idx_chunk(
                video_idx_set=video_idx_lookup.get(ep, set()),
                start_idx=start_idx,
                video_horizon=int(args.video_horizon),
                video_stride=int(video_stride),
                boundary_mode=args.boundary_mode,
            )
            if vchunk is None:
                miss_row = dict(row)
                miss_row["missing_reason"] = v_reason
                f_miss.write(json.dumps(miss_row, ensure_ascii=False) + "\n")
                missing_count += 1
                continue

            out_row = dict(row)
            out_row["video_fps"] = float(args.video_fps)
            out_row["action_fps"] = float(args.action_fps)
            out_row["video_horizon"] = int(args.video_horizon)
            out_row["video_stride"] = int(video_stride)
            out_row["action_horizon"] = int(args.action_horizon)
            out_row["action_stride"] = int(args.action_stride)
            out_row["latent_dim"] = int(latent_dim)
            out_row["video_src_frame_idxs"] = vchunk
            out_row["latent_action_chunk"] = chunk

            chunk_rows.append(out_row)
            f_out.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            out_count += 1

            if len(chunk_rows) >= int(args.parquet_chunk_rows):
                flush_chunk()

    flush_chunk()
    if parquet_writer is not None:
        parquet_writer.close()

    print("[build_dual_rate_latent_manifest] done")
    print(f"  video_manifest_rows: {len(video_df)}")
    print(f"  latent_rows: {len(latent_df)}")
    print(f"  output_rows: {out_count}")
    print(f"  missing_rows: {missing_count}")
    print(f"  video_horizon: {args.video_horizon}")
    print(f"  video_stride: {video_stride}")
    print(f"  action_horizon: {args.action_horizon}")
    print(f"  action_stride: {args.action_stride}")
    print(f"  latent_dim: {latent_dim}")
    print(f"  output_parquet: {out_parquet}")
    print(f"  output_jsonl: {out_jsonl}")
    print(f"  output_missing_jsonl: {out_missing}")


if __name__ == "__main__":
    main()
