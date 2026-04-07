"""
LAM inference script.

Usage:
    python inference.py --ckpt /path/to/model.ckpt --video /path/to/video.mp4
    python inference.py --ckpt /path/to/model.ckpt --video /path/to/video.mp4 --downsample 2
    python inference.py --ckpt /path/to/model.ckpt --video /path/to/video.mp4 --output result.mp4 --fps 10
"""

import argparse
import sys
from pathlib import Path
import os

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from lam.model import LAM


# ──────────────────────────────────────────────
# Video I/O
# ──────────────────────────────────────────────

def load_video(video_path: str, downsample: int = 1) -> torch.Tensor:
    """
    Load video from file, apply optional temporal downsampling.

    Returns:
        frames: (T, H, W, C) float32 tensor, values in [0, 1]
    """
    cap = cv.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    frames = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % downsample == 0:
            frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            frames.append(torch.from_numpy(frame))
        frame_idx += 1
    cap.release()

    if len(frames) < 2:
        raise ValueError(f"Video has fewer than 2 frames after downsampling (downsample={downsample})")

    video = torch.stack(frames).float() / 255.0  # (T, H, W, C)
    return video


def resize_to_model_input(video: torch.Tensor, patch_size: int = 16) -> torch.Tensor:
    """
    Crop to 4:3 ratio then resize so H and W are multiples of patch_size.
    Mirrors the preprocessing in dataset.py.
    """
    T, H, W, C = video.shape
    target_ratio = 640 / 480  # ~4:3

    if W / H > target_ratio:
        tgt_h, tgt_w = H, int(H * target_ratio)
    elif W / H < target_ratio:
        tgt_h, tgt_w = int(W / target_ratio), W
    else:
        tgt_h, tgt_w = H, W

    h_crop = (H - tgt_h) // 2
    w_crop = (W - tgt_w) // 2
    video = video[:, h_crop:h_crop + tgt_h, w_crop:w_crop + tgt_w]

    # Round down to nearest multiple of patch_size
    out_h = (240 // patch_size) * patch_size
    out_w = (320 // patch_size) * patch_size

    video = rearrange(video, "t h w c -> c t h w")
    video = F.interpolate(video, (out_h, out_w), mode="bilinear", align_corners=False)
    video = rearrange(video, "c t h w -> t h w c")
    return video


# ──────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────

@torch.no_grad()
def run_inference(model: LAM, video: torch.Tensor, device: torch.device, batch_size: int = 8):
    """
    For every consecutive pair (frame_i, frame_{i+1}):
      1. Encode pair → latent action z
      2. Decode frame_i + z → reconstructed frame_{i+1}

    Returns:
        gt_frames:   list of (H, W, C) uint8 arrays  – ground-truth frame_{i+1}
        pred_frames: list of (H, W, C) uint8 arrays  – reconstructed frame_{i+1}
    """
    model.eval()
    T = video.shape[0]
    gt_frames, pred_frames = [], []

    pairs = [(i, i + 1) for i in range(T - 1)]

    for start in tqdm(range(0, len(pairs), batch_size), desc="Inferencing"):
        batch_pairs = pairs[start: start + batch_size]
        B = len(batch_pairs)

        # Build (B, 2, H, W, C) batch
        clips = torch.stack([
            torch.stack([video[i], video[j]])
            for i, j in batch_pairs
        ]).to(device)  # (B, 2, H, W, C)

        outputs = model.lam({"videos": clips})
        recon = outputs["recon"]  # (B, 1, H, W, C)
        z_rep = outputs["z_rep"]  # (B, 1, 1, 32)

        for b in range(B):
            _, j = batch_pairs[b]
            gt = (video[j].clamp(0, 1).numpy() * 255).astype(np.uint8)
            pred = (recon[b, 0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            gt_frames.append(gt)
            pred_frames.append(pred)

    return gt_frames, pred_frames


# ──────────────────────────────────────────────
# Output
# ──────────────────────────────────────────────

def save_comparison_video(
    gt_frames,
    pred_frames,
    output_path: str,
    fps: float = 10.0
):
    """Save side-by-side comparison video (gt left, pred right)."""
    H, W, C = gt_frames[0].shape
    out_w = W * 2

    fourcc = cv.VideoWriter_fourcc(*"mp4v")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    writer = cv.VideoWriter(output_path, fourcc, fps, (out_w, H))

    for gt, pred in zip(gt_frames, pred_frames):
        assert gt.shape == pred.shape
        side_by_side = np.concatenate([gt, pred], axis=1)  # (H, 2W, C)
        frame_bgr = cv.cvtColor(side_by_side, cv.COLOR_RGB2BGR)
        writer.write(frame_bgr)

    writer.release()
    print(f"Saved comparison video to: {output_path}")


def save_comparison_frames(gt_frames, pred_frames, output_dir: str):
    """Save individual comparison frames as PNG images."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for i, (gt, pred) in enumerate(zip(gt_frames, pred_frames)):
        side_by_side = np.concatenate([gt, pred], axis=1)
        img_bgr = cv.cvtColor(side_by_side, cv.COLOR_RGB2BGR)
        cv.imwrite(str(out / f"frame_{i:04d}.png"), img_bgr)

    print(f"Saved {len(gt_frames)} comparison frames to: {output_dir}")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="LAM inference: encode adjacent frames → latent action → decode")
    parser.add_argument("--ckpt",       required=True,          help="Path to LAM checkpoint (.ckpt)")
    parser.add_argument("--video",      required=True,          help="Path to input video file")
    parser.add_argument("--output",     default="comparison.mp4", help="Output video path (default: comparison.mp4)")
    parser.add_argument("--downsample", type=int, default=1,    help="Temporal downsample factor (e.g. 2 = keep every 2nd frame)")
    parser.add_argument("--fps",        type=float, default=10.0, help="Output video FPS (default: 10)")
    parser.add_argument("--batch_size", type=int, default=8,    help="Inference batch size (number of frame pairs per batch)")
    parser.add_argument("--device",     default="cuda",         help="Device: cuda / cpu (default: cuda)")
    parser.add_argument("--save_frames", action="store_true",   help="Also save individual frames to --frames_dir")
    parser.add_argument("--frames_dir", default="comparison_frames", help="Directory to save individual frames")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print(f"Loading model from: {args.ckpt}")
    model = LAM.load_from_checkpoint(args.ckpt, map_location="cpu")
    model = model.to(device)
    model.eval()
    patch_size = model.lam.patch_size

    print(f"Loading video from: {args.video}  (downsample={args.downsample})")
    video = load_video(args.video, downsample=args.downsample)
    print(f"  Raw video shape (downsampled): {tuple(video.shape)}  (T, H, W, C)")

    video = resize_to_model_input(video, patch_size=patch_size)
    print(f"  Preprocessed shape: {tuple(video.shape)}")

    gt_frames, pred_frames = run_inference(model, video, device, batch_size=args.batch_size)
    print(f"  Processed {len(gt_frames)} frame pairs")

    save_comparison_video(gt_frames, pred_frames, args.output, fps=args.fps)

    if args.save_frames:
        save_comparison_frames(gt_frames, pred_frames, args.frames_dir)


if __name__ == "__main__":
    main()
