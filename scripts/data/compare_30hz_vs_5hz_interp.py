#!/usr/bin/env python3
"""Compare 30Hz LAM latent actions vs 5Hz-extracted + linearly interpolated.

Usage:
    python scripts/data/compare_30hz_vs_5hz_interp.py \
        --video 0.mp4 \
        --dreamdojo_root ./DreamDojo \
        --lam_ckpt ./DreamDojo/checkpoints/LAM_400k.ckpt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--dreamdojo_root", default="./DreamDojo")
    parser.add_argument("--lam_ckpt", default="./DreamDojo/checkpoints/LAM_400k.ckpt")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stride", type=int, default=6, help="Stride for low-rate extraction")
    parser.add_argument("--batch_size", type=int, default=64)
    return parser.parse_args()


def _center_crop_ratio(frame_rgb, ratio=640.0 / 480.0):
    h, w = frame_rgb.shape[:2]
    cur = w / max(h, 1)
    if cur > ratio:
        tw = int(round(h * ratio))
        x0 = (w - tw) // 2
        return frame_rgb[:, x0 : x0 + tw]
    elif cur < ratio:
        th = int(round(w / ratio))
        y0 = (h - th) // 2
        return frame_rgb[y0 : y0 + th, :]
    return frame_rgb


def preprocess(frame_bgr):
    f = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    f = _center_crop_ratio(f)
    f = cv2.resize(f, (320, 240), interpolation=cv2.INTER_LINEAR)
    return f.astype(np.float32) / 255.0


def read_all_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def extract_latents(frames, lam_wrapper, torch, device, batch_size, stride):
    """Extract latent actions for frame pairs (t, t+stride)."""
    pairs = []
    for t in range(0, len(frames) - stride, stride if stride > 1 else 1):
        # For 30Hz (stride=1): every consecutive pair
        # For 5Hz (stride=6): every 6th pair
        pass

    # Actually build pairs based on stride meaning:
    # stride=1: pairs (0,1),(1,2),(2,3),...
    # stride=6: pairs (0,6),(6,12),(12,18),...
    src_indices = list(range(0, len(frames) - stride, stride))

    results = {}  # src_frame_idx -> latent_vector
    clips = []
    idxs = []

    for src in src_indices:
        nxt = src + stride
        if nxt >= len(frames):
            break
        p0 = preprocess(frames[src])
        p1 = preprocess(frames[nxt])
        clips.append(np.stack([p0, p1], axis=0))
        idxs.append(src)

        if len(clips) >= batch_size:
            x = np.stack(clips, axis=0)
            x_t = torch.from_numpy(x).to(device, non_blocking=True)
            with torch.no_grad():
                out = lam_wrapper.lam({"videos": x_t})
                lat = out["z_rep"].detach().float().cpu().numpy()
            for idx, z in zip(idxs, lat):
                results[idx] = z.flatten()
            clips.clear()
            idxs.clear()

    if clips:
        x = np.stack(clips, axis=0)
        x_t = torch.from_numpy(x).to(device, non_blocking=True)
        with torch.no_grad():
            out = lam_wrapper.lam({"videos": x_t})
            lat = out["z_rep"].detach().float().cpu().numpy()
        for idx, z in zip(idxs, lat):
            results[idx] = z.flatten()

    return results


def interpolate_to_30hz(latents_5hz, stride):
    """Linearly interpolate 5Hz latents to 30Hz grid."""
    keys = sorted(latents_5hz.keys())
    result = {}
    for i, k in enumerate(keys):
        result[k] = latents_5hz[k]
        if i + 1 < len(keys):
            nk = keys[i + 1]
            gap = nk - k
            for j in range(1, gap):
                alpha = j / gap
                result[k + j] = (1 - alpha) * latents_5hz[k] + alpha * latents_5hz[nk]
    return result


def main():
    args = parse_args()

    print(f"Loading video: {args.video}")
    frames = read_all_frames(args.video)
    print(f"  frames: {len(frames)}")

    # Load LAM
    print("Loading LAM...")
    sys.path.insert(0, str(Path(args.dreamdojo_root).resolve()))
    import torch
    from external.lam.model import LAM

    lam = LAM(
        image_channels=3, lam_model_dim=1024, lam_latent_dim=32,
        lam_patch_size=16, lam_enc_blocks=24, lam_dec_blocks=24,
        lam_num_heads=16, ckpt_path=args.lam_ckpt,
    )
    lam.eval().to(args.device)

    # 1. Extract 30Hz latents (stride=1, every consecutive pair)
    print("\n=== Extracting 30Hz latents (stride=1) ===")
    lat_30hz = extract_latents(frames, lam, torch, args.device, args.batch_size, stride=1)
    print(f"  extracted: {len(lat_30hz)} latent vectors")

    # 2. Extract 5Hz latents (stride=6)
    print(f"\n=== Extracting {30 // args.stride}Hz latents (stride={args.stride}) ===")
    lat_5hz = extract_latents(frames, lam, torch, args.device, args.batch_size, stride=args.stride)
    print(f"  extracted: {len(lat_5hz)} latent vectors")

    # 3. Scale-and-repeat: divide stride=6 latent by 6, repeat for each sub-frame
    print(f"\n=== Scale-and-repeat: divide by {args.stride}, repeat ===")
    lat_interp: dict[int, np.ndarray] = {}
    keys_5hz = sorted(lat_5hz.keys())
    for k in keys_5hz:
        scaled = lat_5hz[k] / args.stride
        for j in range(args.stride):
            lat_interp[k + j] = scaled
    print(f"  generated: {len(lat_interp)} latent vectors")

    # 4. Compare at shared frame indices
    shared_keys = sorted(set(lat_30hz.keys()) & set(lat_interp.keys()))
    if not shared_keys:
        print("ERROR: no overlapping frame indices to compare")
        return

    print(f"\n=== Comparison at {len(shared_keys)} shared frame indices ===")

    diffs = []
    cosines = []
    for k in shared_keys:
        a = lat_30hz[k]
        b = lat_interp[k]
        diffs.append(np.linalg.norm(a - b))
        cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)
        cosines.append(cos)

    diffs = np.array(diffs)
    cosines = np.array(cosines)

    # Also compute stats for the 30Hz latents themselves (to contextualize the error)
    lat_norms = np.array([np.linalg.norm(lat_30hz[k]) for k in shared_keys])

    print(f"\n  L2 norm of 30Hz latents:")
    print(f"    mean: {lat_norms.mean():.4f}  std: {lat_norms.std():.4f}")

    print(f"\n  L2 distance (30Hz vs interpolated):")
    print(f"    mean: {diffs.mean():.4f}  std: {diffs.std():.4f}")
    print(f"    min:  {diffs.min():.4f}  max: {diffs.max():.4f}")
    print(f"    median: {np.median(diffs):.4f}")

    print(f"\n  Relative error (L2_diff / L2_norm):")
    rel = diffs / (lat_norms + 1e-8)
    print(f"    mean: {rel.mean():.4f}  std: {rel.std():.4f}")
    print(f"    median: {np.median(rel):.4f}")

    print(f"\n  Cosine similarity:")
    print(f"    mean: {cosines.mean():.4f}  std: {cosines.std():.4f}")
    print(f"    min:  {cosines.min():.4f}  max: {cosines.max():.4f}")
    print(f"    median: {np.median(cosines):.4f}")

    # Breakdown: keyframes (exact match expected) vs interpolated frames
    keyframe_keys = sorted(set(lat_5hz.keys()) & set(lat_30hz.keys()))
    interp_keys = sorted(set(shared_keys) - set(keyframe_keys))

    if keyframe_keys:
        kf_diffs = [np.linalg.norm(lat_30hz[k] - lat_interp[k]) for k in keyframe_keys]
        print(f"\n  Keyframe positions ({len(keyframe_keys)} frames, should be ~0):")
        print(f"    mean L2: {np.mean(kf_diffs):.6f}")

    if interp_keys:
        ip_diffs = [np.linalg.norm(lat_30hz[k] - lat_interp[k]) for k in interp_keys]
        ip_cos = [
            np.dot(lat_30hz[k], lat_interp[k])
            / (np.linalg.norm(lat_30hz[k]) * np.linalg.norm(lat_interp[k]) + 1e-8)
            for k in interp_keys
        ]
        print(f"\n  Interpolated positions ({len(interp_keys)} frames):")
        print(f"    mean L2: {np.mean(ip_diffs):.4f}")
        print(f"    mean cosine: {np.mean(ip_cos):.4f}")

    # Verdict
    print("\n=== Verdict ===")
    if cosines.mean() > 0.95:
        print(f"  GOOD: mean cosine={cosines.mean():.4f} > 0.95, interpolation is a strong approximation")
    elif cosines.mean() > 0.85:
        print(f"  OK: mean cosine={cosines.mean():.4f}, interpolation is reasonable for pretraining")
    else:
        print(f"  WARN: mean cosine={cosines.mean():.4f} < 0.85, interpolation may lose important detail")


if __name__ == "__main__":
    main()
