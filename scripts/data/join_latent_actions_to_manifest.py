#!/usr/bin/env python3
"""Join DreamDojo latent actions onto EgoDex 5Hz frame manifest.

Expected join keys:
  - episode_uid
  - src_frame_idx

Latent file can be:
  1) parquet/csv with columns:
     episode_uid, src_frame_idx, latent_action
     (latent_action can be JSON string like "[0.1, ...]" or list type)
  2) npz with arrays:
     episode_uid (N,), src_frame_idx (N,), latent_action (N, D)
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
        description="Join latent actions to frame manifest.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--manifest",
        default="data/egodex/manifests/egodex_5hz_frames.parquet",
        help="Frame manifest parquet/jsonl path.",
    )
    parser.add_argument("--latent_file", required=True, help="DreamDojo latent file path.")
    parser.add_argument(
        "--output_parquet",
        default="data/egodex/manifests/egodex_5hz_with_latent.parquet",
        help="Joined parquet output path.",
    )
    parser.add_argument(
        "--output_missing_jsonl",
        default="data/egodex/manifests/egodex_5hz_missing_latent.jsonl",
        help="Rows with missing latent labels.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail when any frame has no matched latent label.",
    )
    return parser.parse_args()


def _load_manifest(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pandas as pd  # type: ignore

        return pd.read_parquet(path)
    if suffix == ".jsonl":
        import pandas as pd  # type: ignore

        rows = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return pd.DataFrame(rows)
    raise ValueError(f"Unsupported manifest file suffix: {suffix}")


def _parse_latent_cell(v: Any) -> list[float]:
    if isinstance(v, list):
        return [float(x) for x in v]
    if isinstance(v, np.ndarray):
        return [float(x) for x in v.tolist()]
    if isinstance(v, str):
        vv = v.strip()
        if not vv:
            return []
        # Try JSON first, then Python literal.
        try:
            arr = json.loads(vv)
        except json.JSONDecodeError:
            arr = ast.literal_eval(vv)
        if not isinstance(arr, list):
            raise ValueError(f"latent_action string does not decode to list: {v}")
        return [float(x) for x in arr]
    raise ValueError(f"Unsupported latent_action cell type: {type(v)}")


def _load_latent(path: Path):
    suffix = path.suffix.lower()
    if suffix in (".parquet", ".csv"):
        import pandas as pd  # type: ignore

        if suffix == ".parquet":
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path)
        need = {"episode_uid", "src_frame_idx", "latent_action"}
        miss = need - set(df.columns)
        if miss:
            raise KeyError(f"latent table missing required columns: {sorted(miss)}")
        df = df.copy()
        df["episode_uid"] = df["episode_uid"].astype(str)
        df["src_frame_idx"] = df["src_frame_idx"].astype(int)
        df["latent_action"] = df["latent_action"].map(_parse_latent_cell)
        return df

    if suffix == ".npz":
        import pandas as pd  # type: ignore

        data = np.load(path, allow_pickle=True)
        for key in ("episode_uid", "src_frame_idx", "latent_action"):
            if key not in data:
                raise KeyError(f"npz missing key: {key}")
        ep = np.asarray(data["episode_uid"]).astype(str)
        fid = np.asarray(data["src_frame_idx"]).astype(int)
        lat = np.asarray(data["latent_action"])
        if lat.ndim != 2:
            raise ValueError(f"npz latent_action must be [N, D], got {lat.shape}")
        if not (len(ep) == len(fid) == lat.shape[0]):
            raise ValueError("npz keys length mismatch")
        return pd.DataFrame(
            {
                "episode_uid": ep.tolist(),
                "src_frame_idx": fid.tolist(),
                "latent_action": lat.tolist(),
            }
        )

    raise ValueError(f"Unsupported latent_file suffix: {suffix}")


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest)
    latent_path = Path(args.latent_file)
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")
    if not latent_path.exists():
        raise FileNotFoundError(f"latent_file not found: {latent_path}")

    manifest_df = _load_manifest(manifest_path)
    latent_df = _load_latent(latent_path)

    for c in ("episode_uid", "src_frame_idx"):
        if c not in manifest_df.columns:
            raise KeyError(f"manifest missing join key column: {c}")
    manifest_df = manifest_df.copy()
    manifest_df["episode_uid"] = manifest_df["episode_uid"].astype(str)
    manifest_df["src_frame_idx"] = manifest_df["src_frame_idx"].astype(int)

    merged = manifest_df.merge(
        latent_df[["episode_uid", "src_frame_idx", "latent_action"]],
        on=["episode_uid", "src_frame_idx"],
        how="left",
    )
    missing_mask = merged["latent_action"].isna()
    missing = merged[missing_mask]
    missing_count = int(missing_mask.sum())

    out_missing = Path(args.output_missing_jsonl)
    out_missing.parent.mkdir(parents=True, exist_ok=True)
    with out_missing.open("w", encoding="utf-8") as f:
        for row in missing.to_dict(orient="records"):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if args.strict and missing_count > 0:
        raise RuntimeError(f"Found {missing_count} rows without latent_action, see {out_missing}")

    out_pq = Path(args.output_parquet)
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(out_pq, index=False)

    print("[join_latent_actions_to_manifest] done")
    print(f"  manifest_rows: {len(manifest_df)}")
    print(f"  latent_rows: {len(latent_df)}")
    print(f"  missing_latent_rows: {missing_count}")
    print(f"  output_parquet: {out_pq}")
    print(f"  missing_jsonl: {out_missing}")


if __name__ == "__main__":
    main()
