"""Visualize a single LeRobot episode: original video + LAM-reconstructed video + prompt.

Takes an episode_idx from either egodex or egoverse LeRobot dataset, loads:
  - original video (from LeRobot videos dir)
  - stored latent actions (from LeRobot parquet)
  - task text (from parquet annotation.task)

Then runs LAM encode+decode on the original video (the stored latents were
produced by the same LAM checkpoint, so reconstruction is equivalent).

Output: single side-by-side mp4 with prompt overlay.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from einops import rearrange
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "external" / "lam_project"))
from lam.model import LAM


def _datasets():
    return {
        "egodex": Path("data/egodex_latent_pretrain_lerobot"),
        "egoverse": Path("data/egoverse_latent_pretrain_lerobot"),
    }


def load_episode(dataset: str, idx: int, video_key: str = "front"):
    root = _datasets()[dataset]
    chunk = idx // 1000
    pp = root / f"data/chunk-{chunk:03d}/episode_{idx:06d}.parquet"
    vp = root / f"videos/chunk-{chunk:03d}/observation.images.{video_key}/episode_{idx:06d}.mp4"
    if not pp.exists():
        raise FileNotFoundError(f"parquet not found: {pp}")
    if not vp.exists():
        raise FileNotFoundError(f"video not found: {vp}")
    t = pq.read_table(pp)
    task = t.column("annotation.task")[0].as_py()
    src_uid = t.column("source_episode_uid")[0].as_py()
    latents = np.stack(t.column("action").to_pylist()).astype(np.float32)  # (T, 32)
    return vp, task, src_uid, latents


def load_video(video_path: Path, max_frames: int | None = None, resize_h: int = 240, resize_w: int = 320) -> torch.Tensor:
    """Read frames, resize to target size immediately to keep memory bounded."""
    cap = cv.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # Resize + RGB convert in-place (uint8) before stacking.
        frame = cv.resize(frame, (resize_w, resize_h), interpolation=cv.INTER_LINEAR)
        frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        frames.append(torch.from_numpy(frame))
        if max_frames is not None and len(frames) >= max_frames:
            break
    cap.release()
    video = torch.stack(frames).float() / 255.0  # (T, H, W, C)
    return video


def resize_for_model(video: torch.Tensor, patch_size: int = 16) -> torch.Tensor:
    """No-op now — load_video already resizes to (240, 320). Kept for compatibility."""
    T, H, W, C = video.shape
    out_h = (240 // patch_size) * patch_size
    out_w = (320 // patch_size) * patch_size
    if (H, W) == (out_h, out_w):
        return video
    video = rearrange(video, "t h w c -> c t h w")
    video = F.interpolate(video, (out_h, out_w), mode="bilinear", align_corners=False)
    video = rearrange(video, "c t h w -> t h w c")
    return video


@torch.no_grad()
def run_decode(model, video: torch.Tensor, device, batch_size: int = 8):
    model.eval()
    T = video.shape[0]
    gt_frames, pred_frames = [], []
    pairs = [(i, i + 1) for i in range(T - 1)]
    for start in tqdm(range(0, len(pairs), batch_size), desc="decode"):
        bp = pairs[start:start + batch_size]
        clips = torch.stack([torch.stack([video[i], video[j]]) for i, j in bp]).to(device)
        outputs = model.lam({"videos": clips})
        recon = outputs["recon"]
        for b in range(len(bp)):
            _, j = bp[b]
            gt_frames.append((video[j].clamp(0, 1).numpy() * 255).astype(np.uint8))
            pred_frames.append((recon[b, 0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
    return gt_frames, pred_frames


def wrap_text(text: str, width: int, font, font_scale: float, thickness: int) -> list[str]:
    words = text.split()
    lines = []
    cur = ""
    for w in words:
        test = (cur + " " + w).strip()
        (tw, _), _ = cv.getTextSize(test, font, font_scale, thickness)
        if tw > width - 20 and cur:
            lines.append(cur)
            cur = w
        else:
            cur = test
    if cur:
        lines.append(cur)
    return lines


def compose_with_prompt(
    gt_frames: list[np.ndarray],
    pred_frames: list[np.ndarray],
    prompt: str,
    output_path: Path,
    fps: float,
):
    H, W, _ = gt_frames[0].shape
    # prompt bar above
    font = cv.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.4, W * 2 / 1000)
    thickness = max(1, int(font_scale * 2))
    lines = wrap_text(prompt, W * 2, font, font_scale, thickness)
    (_, line_h), _ = cv.getTextSize("Ag", font, font_scale, thickness)
    line_spacing = int(line_h * 1.5)
    bar_h = line_spacing * len(lines) + 20

    out_h = H + bar_h
    out_w = W * 2

    fourcc = cv.VideoWriter_fourcc(*"mp4v")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv.VideoWriter(str(output_path), fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open writer: {output_path}")

    # Pre-render prompt bar
    bar = np.full((bar_h, out_w, 3), 40, dtype=np.uint8)
    y = 10 + line_h
    for line in lines:
        (tw, _), _ = cv.getTextSize(line, font, font_scale, thickness)
        x = (out_w - tw) // 2
        cv.putText(bar, line, (x, y), font, font_scale, (230, 230, 230), thickness, cv.LINE_AA)
        y += line_spacing

    for gt, pred in zip(gt_frames, pred_frames):
        sbs = np.concatenate([gt, pred], axis=1)  # (H, 2W, 3) RGB
        # Labels
        cv.putText(sbs, "GT", (10, 30), font, 0.9, (255, 255, 255), 2, cv.LINE_AA)
        cv.putText(sbs, "LAM recon", (W + 10, 30), font, 0.9, (255, 255, 255), 2, cv.LINE_AA)
        frame = np.concatenate([bar, sbs], axis=0)
        frame_bgr = cv.cvtColor(frame, cv.COLOR_RGB2BGR)
        writer.write(frame_bgr)
    writer.release()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["egodex", "egoverse"])
    p.add_argument("--idx", type=int, required=True, help="Episode index (decides filename episode_NNNNNN)")
    p.add_argument("--ckpt", default="./DreamDojo/checkpoints/LAM_400k.ckpt")
    p.add_argument("--video_key", default="front")
    p.add_argument("--output", default=None, help="Output mp4 (default: vis/<dataset>_<idx>.mp4)")
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--max_frames", type=int, default=None, help="Limit frames for fast preview")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch_size", type=int, default=8)
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Loading episode idx={args.idx} from {args.dataset}...")
    vp, task, src_uid, latents = load_episode(args.dataset, args.idx, args.video_key)
    print(f"  video: {vp}")
    print(f"  source_episode_uid: {src_uid}")
    print(f"  latent frames: {latents.shape}")
    print(f"  task: {task[:200]}")

    print(f"Loading video...")
    video = load_video(vp, max_frames=args.max_frames)
    print(f"  raw shape: {tuple(video.shape)}")
    video = resize_for_model(video)
    print(f"  resized: {tuple(video.shape)}")

    print(f"Loading LAM from {args.ckpt}...")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    hp = ckpt.get("hyper_parameters", {})
    state = ckpt.get("state_dict", {})
    # Drop optimizer/scheduler/other state from ckpt to free memory.
    del ckpt
    import gc; gc.collect()
    model = LAM(
        image_channels=hp.get("image_channels", 3),
        lam_model_dim=hp.get("lam_model_dim", 512),
        lam_latent_dim=hp.get("lam_latent_dim", 32),
        lam_patch_size=hp.get("lam_patch_size", 16),
        lam_enc_blocks=hp.get("lam_enc_blocks", 8),
        lam_dec_blocks=hp.get("lam_dec_blocks", 8),
        lam_num_heads=hp.get("lam_num_heads", 8),
    )
    model.load_state_dict(state, strict=False)
    del state
    gc.collect()
    model = model.to(device).eval()

    gt, pred = run_decode(model, video, device, batch_size=args.batch_size)
    print(f"  generated {len(gt)} gt + {len(pred)} pred frames")

    out = Path(args.output) if args.output else Path(f"vis/{args.dataset}_ep{args.idx:06d}.mp4")
    compose_with_prompt(gt, pred, task, out, args.fps)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
