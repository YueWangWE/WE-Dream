#!/usr/bin/env python3
"""Extract latent actions with DreamDojo LAM from EgoDex frame manifest.

This script reads the 5Hz frame manifest (produced by build_egodex_5hz_manifest.py),
loads a DreamDojo LAM checkpoint, and writes latent actions keyed by:
  - episode_uid
  - src_frame_idx

Output can be consumed by join_latent_actions_to_manifest.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract DreamDojo latent actions from frame manifest.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--manifest",
        default="data/egodex/manifests/egodex_5hz_frames.parquet",
        help="Frame manifest parquet/jsonl path.",
    )
    parser.add_argument(
        "--dreamdojo_root",
        default="DreamDojo",
        help="DreamDojo repository root (contains external/lam).",
    )
    parser.add_argument("--lam_ckpt", required=True, help="LAM checkpoint path (.ckpt).")
    parser.add_argument("--device", default="cuda:0", help="Torch device, e.g. cuda:0 or cpu.")
    parser.add_argument("--batch_size", type=int, default=64, help="Inference batch size.")
    parser.add_argument(
        "--output_parquet",
        default="data/egodex/manifests/dreamdojo_latent_actions.parquet",
        help="Output latent action parquet.",
    )
    parser.add_argument(
        "--output_npz",
        default="data/egodex/manifests/dreamdojo_latent_actions.npz",
        help="Optional output npz with episode_uid/src_frame_idx/latent_action.",
    )
    parser.add_argument(
        "--boundary_mode",
        choices=["drop", "repeat_last"],
        default="drop",
        help="How to handle rows whose next frame is out of range.",
    )
    parser.add_argument(
        "--max_rows",
        type=int,
        default=None,
        help="Debug option: process at most N manifest rows.",
    )
    parser.add_argument(
        "--save_jsonl",
        default="data/egodex/manifests/dreamdojo_latent_actions.jsonl",
        help="Output JSONL for easy inspection.",
    )
    return parser.parse_args()


@dataclass
class FrameReq:
    row_idx: int
    episode_uid: str
    src_frame_idx: int
    next_frame_idx: int
    mp4_path: str


def _center_crop_ratio(frame_rgb: np.ndarray, ratio: float = 640.0 / 480.0) -> np.ndarray:
    h, w = frame_rgb.shape[:2]
    cur = w / max(h, 1)
    if cur > ratio:
        target_h = h
        target_w = int(round(h * ratio))
    elif cur < ratio:
        target_w = w
        target_h = int(round(w / ratio))
    else:
        return frame_rgb
    y0 = max((h - target_h) // 2, 0)
    x0 = max((w - target_w) // 2, 0)
    return frame_rgb[y0 : y0 + target_h, x0 : x0 + target_w]


def _preprocess_frame(frame_bgr: np.ndarray) -> np.ndarray:
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame_rgb = _center_crop_ratio(frame_rgb)
    frame_rgb = cv2.resize(frame_rgb, (320, 240), interpolation=cv2.INTER_LINEAR)
    return frame_rgb.astype(np.float32) / 255.0


def _read_frame(cap: cv2.VideoCapture, frame_idx: int) -> np.ndarray:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to decode frame {frame_idx}")
    return frame


def _load_manifest(path: Path):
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
    raise ValueError(f"Unsupported manifest suffix: {suffix}")


def _prepare_requests(df, boundary_mode: str) -> list[FrameReq]:
    reqs: list[FrameReq] = []
    need_cols = {"episode_uid", "src_frame_idx", "stride", "mp4_path"}
    miss = need_cols - set(df.columns)
    if miss:
        raise KeyError(f"Manifest missing columns: {sorted(miss)}")

    # Precompute max source frame index per episode from manifest itself.
    ep_max = df.groupby("episode_uid")["src_frame_idx"].max().to_dict()
    for i, row in enumerate(df.itertuples(index=False)):
        ep = str(getattr(row, "episode_uid"))
        src = int(getattr(row, "src_frame_idx"))
        stride = int(getattr(row, "stride"))
        max_src = int(ep_max[ep])
        nxt = src + stride
        if nxt > max_src:
            if boundary_mode == "drop":
                continue
            nxt = max_src
        reqs.append(
            FrameReq(
                row_idx=i,
                episode_uid=ep,
                src_frame_idx=src,
                next_frame_idx=nxt,
                mp4_path=str(getattr(row, "mp4_path")),
            )
        )
    return reqs


def _load_lam(dreamdojo_root: Path, ckpt_path: Path, device: str):
    import torch

    if not dreamdojo_root.exists():
        raise FileNotFoundError(f"dreamdojo_root not found: {dreamdojo_root}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"lam_ckpt not found: {ckpt_path}")

    sys.path.insert(0, str(dreamdojo_root.resolve()))
    from external.lam.model import LAM  # type: ignore

    lam_wrapper = LAM(
        image_channels=3,
        lam_model_dim=1024,
        lam_latent_dim=32,
        lam_patch_size=16,
        lam_enc_blocks=24,
        lam_dec_blocks=24,
        lam_num_heads=16,
        ckpt_path=str(ckpt_path),
    )
    lam_wrapper.eval()
    lam_wrapper.to(device)
    # We call lam_wrapper.lam(...) to mirror DreamDojo training code path.
    return lam_wrapper, torch


def main() -> None:
    args = parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")

    manifest_df = _load_manifest(manifest_path)
    if args.max_rows is not None:
        manifest_df = manifest_df.head(int(args.max_rows)).copy()

    reqs = _prepare_requests(manifest_df, boundary_mode=args.boundary_mode)
    if not reqs:
        print("[extract_dreamdojo_latent_actions] no valid requests (empty output).")
        out_pq = Path(args.output_parquet)
        out_pq.parent.mkdir(parents=True, exist_ok=True)
        try:
            import pandas as pd  # type: ignore

            pd.DataFrame(columns=["episode_uid", "src_frame_idx", "latent_action"]).to_parquet(
                out_pq, index=False
            )
        except Exception:
            pass
        return

    lam_wrapper, torch = _load_lam(
        dreamdojo_root=Path(args.dreamdojo_root),
        ckpt_path=Path(args.lam_ckpt),
        device=args.device,
    )

    # Group by video path to reduce repeated decoder open/close.
    by_mp4: dict[str, list[FrameReq]] = {}
    for r in reqs:
        by_mp4.setdefault(r.mp4_path, []).append(r)
    for k in by_mp4:
        by_mp4[k].sort(key=lambda x: (x.src_frame_idx, x.next_frame_idx))

    output_rows: list[dict[str, Any]] = []
    from tqdm import tqdm  # type: ignore

    for mp4_path, sub_reqs in tqdm(by_mp4.items(), desc="Extracting latent actions by video"):
        cap = cv2.VideoCapture(mp4_path)
        if not cap.isOpened():
            print(f"[WARN] cannot open video: {mp4_path}, skip {len(sub_reqs)} rows")
            continue

        clip_buf: list[np.ndarray] = []
        meta_buf: list[FrameReq] = []

        def flush_batch() -> None:
            if not clip_buf:
                return
            x = np.stack(clip_buf, axis=0)  # [B, 2, H, W, C]
            x_t = torch.from_numpy(x).to(args.device, non_blocking=True)
            with torch.no_grad():
                out = lam_wrapper.lam({"videos": x_t})
                z_mu = out["z_mu"].detach().float().cpu().numpy()  # [B, D] for T=2
            for rr, z in zip(meta_buf, z_mu):
                output_rows.append(
                    {
                        "episode_uid": rr.episode_uid,
                        "src_frame_idx": int(rr.src_frame_idx),
                        "latent_action": z.tolist(),
                    }
                )
            clip_buf.clear()
            meta_buf.clear()

        for rr in sub_reqs:
            try:
                f0 = _read_frame(cap, rr.src_frame_idx)
                f1 = _read_frame(cap, rr.next_frame_idx)
                p0 = _preprocess_frame(f0)
                p1 = _preprocess_frame(f1)
                clip = np.stack([p0, p1], axis=0)
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[WARN] decode/preprocess failed: {mp4_path} "
                    f"({rr.src_frame_idx}->{rr.next_frame_idx}) {type(exc).__name__}: {exc}"
                )
                continue

            clip_buf.append(clip)
            meta_buf.append(rr)
            if len(clip_buf) >= int(args.batch_size):
                flush_batch()

        flush_batch()
        cap.release()

    # Persist outputs.
    import pandas as pd  # type: ignore

    out_df = pd.DataFrame(output_rows)
    out_df = out_df.sort_values(["episode_uid", "src_frame_idx"]).reset_index(drop=True)

    out_pq = Path(args.output_parquet)
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_pq, index=False)

    out_jsonl = Path(args.save_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for row in out_df.to_dict(orient="records"):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    out_npz = Path(args.output_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        episode_uid=out_df["episode_uid"].astype(str).to_numpy(),
        src_frame_idx=out_df["src_frame_idx"].astype(np.int64).to_numpy(),
        latent_action=np.asarray(out_df["latent_action"].tolist(), dtype=np.float32),
    )

    print("[extract_dreamdojo_latent_actions] done")
    print(f"  manifest_rows: {len(manifest_df)}")
    print(f"  valid_requests: {len(reqs)}")
    print(f"  extracted_rows: {len(out_df)}")
    print(f"  output_parquet: {out_pq}")
    print(f"  output_jsonl: {out_jsonl}")
    print(f"  output_npz: {out_npz}")


if __name__ == "__main__":
    main()
