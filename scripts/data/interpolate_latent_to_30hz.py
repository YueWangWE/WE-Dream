#!/usr/bin/env python3
"""Interpolate 5Hz (or any low-rate) latent actions to 30Hz via linear interpolation.

Input:  parquet with (episode_uid, src_frame_idx, latent_action) at source_fps (e.g. 5Hz, stride=6)
Output: parquet with (episode_uid, src_frame_idx, latent_action) at 30Hz (stride=1)

For each episode, linearly interpolates between consecutive latent vectors to fill in
the intermediate 30Hz frame indices.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interpolate low-rate latent actions to 30Hz.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="Input parquet (e.g. 5Hz latent actions).")
    parser.add_argument("--output", required=True, help="Output parquet (30Hz interpolated).")
    parser.add_argument(
        "--source_stride",
        type=int,
        default=6,
        help="Stride used during extraction (e.g. 6 for 5Hz from 30Hz).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    print(f"[interpolate] reading {args.input} ...")
    df = pd.read_parquet(args.input)
    print(f"[interpolate] input rows: {len(df)}")

    stride = int(args.source_stride)
    out_rows: list[dict] = []
    total_interp = 0

    for ep_uid, ep_df in df.groupby("episode_uid", sort=True):
        ep_df = ep_df.sort_values("src_frame_idx").reset_index(drop=True)
        frame_idxs = ep_df["src_frame_idx"].tolist()
        latents = [np.array(x, dtype=np.float32) for x in ep_df["latent_action"]]

        for i in range(len(frame_idxs)):
            fid = frame_idxs[i]
            lat = latents[i]
            # Write the original keyframe.
            out_rows.append(
                {"episode_uid": str(ep_uid), "src_frame_idx": fid, "latent_action": lat.tolist()}
            )

            # Interpolate between this keyframe and the next.
            if i + 1 < len(frame_idxs):
                next_fid = frame_idxs[i + 1]
                next_lat = latents[i + 1]
                gap = next_fid - fid
                for j in range(1, gap):
                    alpha = j / gap
                    interp_lat = (1.0 - alpha) * lat + alpha * next_lat
                    out_rows.append(
                        {
                            "episode_uid": str(ep_uid),
                            "src_frame_idx": fid + j,
                            "latent_action": interp_lat.tolist(),
                        }
                    )
                    total_interp += 1

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            pa.field("episode_uid", pa.string()),
            pa.field("src_frame_idx", pa.int64()),
            pa.field("latent_action", pa.list_(pa.float32())),
        ]
    )
    table = pa.table(
        {
            "episode_uid": [r["episode_uid"] for r in out_rows],
            "src_frame_idx": [r["src_frame_idx"] for r in out_rows],
            "latent_action": [r["latent_action"] for r in out_rows],
        },
        schema=schema,
    )
    pq.write_table(table, str(out_path))

    print(f"[interpolate] done")
    print(f"  input_rows: {len(df)}")
    print(f"  output_rows: {len(out_rows)} (interpolated: {total_interp})")
    print(f"  output: {out_path}")


if __name__ == "__main__":
    main()
