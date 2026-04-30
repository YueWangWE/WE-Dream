#!/usr/bin/env python3
"""Generate one-chunk FastWAM future videos on raw G1 SONIC sequences."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import hydra
from hydra.utils import instantiate
import numpy as np
from omegaconf import OmegaConf
from PIL import Image, ImageDraw
import torch

from fastwam.datasets.g1_sonic_raw_dataset import G1SonicRawDataset
from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from fastwam.utils.config_resolvers import register_default_resolvers
from fastwam.utils.video_io import save_mp4
from fastwam.utils.video_metrics import pil_frames_to_video_tensor, video_psnr, video_ssim


ACTION_HORIZON = 24


def parse_sequence(value: str) -> tuple[str, int, int]:
    parts = value.split(":")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            "--sequence must be TASK:EPISODE_INDEX:START_FRAME, e.g. pick_place_1:6:192"
        )
    task, ep_s, start_s = parts
    try:
        episode_index = int(ep_s)
        start_frame = int(start_s)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid sequence `{value}`: {exc}") from exc
    if episode_index < 0 or start_frame < 0:
        raise argparse.ArgumentTypeError(f"Invalid negative episode/start in `{value}`")
    return task, episode_index, start_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="FastWAM .pt weights checkpoint.")
    parser.add_argument("--dataset-stats", required=True, help="Training run dataset_stats.json.")
    parser.add_argument(
        "--raw-dataset-root",
        default=os.environ.get("FASTWAM_G1_SONIC_RAW_ROOT"),
        help="Raw 0422 root containing per-task dirs.",
    )
    parser.add_argument(
        "--task-mapping-json",
        default=os.environ.get("FASTWAM_G1_SONIC_MAPPING_JSON"),
        help="G1 SONIC task mapping JSON.",
    )
    parser.add_argument(
        "--sequence",
        action="append",
        type=parse_sequence,
        required=True,
        help="Sequence spec TASK:EPISODE_INDEX:START_FRAME. Can be repeated.",
    )
    parser.add_argument("--task-config", default="g1_sonic_raw_1cam_320x192_24a")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mixed-precision", choices=["no", "fp16", "bf16"], default="bf16")
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rand-device", default="cpu")
    parser.add_argument("--fps", type=int, default=4)
    parser.add_argument("--repeat-frames", type=int, default=1, help="Repeat output frames for easier viewing.")
    parser.add_argument("--tiled", action="store_true")
    return parser.parse_args()


def mixed_precision_to_dtype(name: str) -> torch.dtype:
    if name == "no":
        return torch.float32
    if name == "fp16":
        return torch.float16
    return torch.bfloat16


def compose_cfg(task_config: str):
    register_default_resolvers()
    config_dir = str(PROJECT_ROOT / "configs")
    overrides = [
        f"task={task_config}",
        "model.load_text_encoder=false",
        "model.skip_dit_load_from_pretrain=true",
        "model.action_dit_pretrained_path=null",
    ]
    with hydra.initialize_config_dir(config_dir=config_dir, version_base="1.3"):
        return hydra.compose(config_name="train", overrides=overrides)


def build_dataset(cfg, args: argparse.Namespace) -> G1SonicRawDataset:
    if not args.raw_dataset_root:
        raise ValueError("--raw-dataset-root or FASTWAM_G1_SONIC_RAW_ROOT is required.")
    if not args.task_mapping_json:
        raise ValueError("--task-mapping-json or FASTWAM_G1_SONIC_MAPPING_JSON is required.")
    root = Path(args.raw_dataset_root).expanduser().resolve()
    mapping = Path(args.task_mapping_json).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Raw dataset root not found: {root}")
    if not mapping.is_file():
        raise FileNotFoundError(f"Task mapping JSON not found: {mapping}")
    stats = Path(args.dataset_stats).expanduser().resolve()
    if not stats.is_file():
        raise FileNotFoundError(f"Dataset stats not found: {stats}")

    return instantiate(
        cfg.data.train,
        dataset_dirs=[str(root)],
        task_mapping_json=str(mapping),
        pretrained_norm_stats=str(stats),
        is_training_set=True,
        val_set_proportion=0.0,
    )


def find_sample_index(dataset: G1SonicRawDataset, task: str, episode_index: int, start_frame: int) -> tuple[int, int]:
    episode_name = f"episode_{episode_index}"
    matched_ep_idx = None
    for ep_idx, episode in enumerate(dataset.episodes):
        if episode.task_name == task and episode.episode_dir.name == episode_name:
            matched_ep_idx = ep_idx
            break
    if matched_ep_idx is None:
        available = [
            f"{ep.task_name}/{ep.episode_dir.name}"
            for ep in dataset.episodes
            if ep.task_name == task
        ][:20]
        raise KeyError(f"Could not find {task}/{episode_name}. Available for task: {available}")

    episode = dataset.episodes[matched_ep_idx]
    if start_frame + ACTION_HORIZON >= episode.length:
        raise ValueError(
            f"{task}/{episode_name} start={start_frame} does not contain a full chunk: "
            f"length={episode.length}, horizon={ACTION_HORIZON}"
        )
    for sample_idx, pair in enumerate(dataset.samples):
        if pair == (matched_ep_idx, start_frame):
            return sample_idx, matched_ep_idx
    raise RuntimeError(f"Could not locate sample pair ({matched_ep_idx}, {start_frame}) in dataset.samples")


def video_tensor_to_pil(video: torch.Tensor) -> list[Image.Image]:
    if video.ndim != 4 or video.shape[0] != 3:
        raise ValueError(f"Expected video [3,T,H,W], got {tuple(video.shape)}")
    video_u8 = ((video.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8)
    frames: list[Image.Image] = []
    for t in range(video_u8.shape[1]):
        arr = video_u8[:, t].permute(1, 2, 0).numpy()
        frames.append(Image.fromarray(arr, mode="RGB"))
    return frames


def add_label(frame: Image.Image, label: str) -> Image.Image:
    out = frame.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    draw.rectangle((0, 0, min(out.width, 210), 24), fill=(0, 0, 0))
    draw.text((6, 5), label, fill=(255, 255, 255))
    return out


def stitch_frames(columns: list[tuple[str, list[Image.Image]]]) -> list[Image.Image]:
    if not columns:
        raise ValueError("No columns to stitch.")
    lengths = {len(frames) for _, frames in columns}
    if len(lengths) != 1:
        raise ValueError(f"All frame columns must have equal lengths, got {sorted(lengths)}")
    stitched: list[Image.Image] = []
    for frames_at_t in zip(*[frames for _, frames in columns], strict=True):
        labeled = [
            add_label(frame, columns[col_i][0])
            for col_i, frame in enumerate(frames_at_t)
        ]
        width = sum(frame.width for frame in labeled)
        height = max(frame.height for frame in labeled)
        canvas = Image.new("RGB", (width, height), color=(0, 0, 0))
        x = 0
        for frame in labeled:
            canvas.paste(frame, (x, 0))
            x += frame.width
        stitched.append(canvas)
    return stitched


def repeated(frames: list[Image.Image], repeat: int) -> list[Image.Image]:
    repeat = max(int(repeat), 1)
    if repeat == 1:
        return frames
    out: list[Image.Image] = []
    for frame in frames:
        out.extend([frame] * repeat)
    return out


def infer_sequence(
    args: argparse.Namespace,
    cfg,
    model,
    dataset: G1SonicRawDataset,
    sequence: tuple[str, int, int],
    output_root: Path,
) -> dict[str, Any]:
    task, episode_index, start_frame = sequence
    sample_idx, episode_list_idx = find_sample_index(dataset, task, episode_index, start_frame)
    sample = dataset[sample_idx]
    episode = dataset.episodes[episode_list_idx]

    video = sample["video"]  # [3, T, H, W] in [-1, 1]
    action = sample["action"]
    proprio = sample["proprio"][0]
    context = sample["context"]
    context_mask = sample["context_mask"]
    if action.shape[0] != ACTION_HORIZON:
        raise ValueError(f"Expected action horizon {ACTION_HORIZON}, got {tuple(action.shape)}")

    input_image = video[:, 0].unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
    prompt_text = DEFAULT_PROMPT.format(task=episode.task)
    seq_name = f"{task}_ep{episode_index:03d}_start{start_frame:06d}"
    seq_dir = output_root / seq_name
    seq_dir.mkdir(parents=True, exist_ok=True)

    torch.cuda.empty_cache()
    t0 = time.perf_counter()
    with torch.inference_mode():
        pred = model.infer_joint(
            prompt=None,
            input_image=input_image,
            num_video_frames=int(video.shape[1]),
            action_horizon=int(action.shape[0]),
            action=action.to(device=model.device, dtype=model.torch_dtype),
            proprio=proprio.to(device=model.device, dtype=model.torch_dtype),
            context=context.to(device=model.device, dtype=model.torch_dtype),
            context_mask=context_mask.to(device=model.device, dtype=torch.bool),
            text_cfg_scale=1.0,
            num_inference_steps=args.num_inference_steps,
            seed=args.seed,
            rand_device=args.rand_device,
            tiled=args.tiled,
            test_action_with_infer_action=False,
        )
    elapsed = time.perf_counter() - t0

    pred_frames = [frame.convert("RGB") for frame in pred["video"]]
    gt_frames = video_tensor_to_pil(video)
    if len(pred_frames) != len(gt_frames):
        raise ValueError(f"Pred/GT frame count mismatch: {len(pred_frames)} vs {len(gt_frames)}")

    with torch.inference_mode():
        gt_batch = video.unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
        vae_latents = model._encode_video_latents(gt_batch, tiled=args.tiled)
        vae_frames = [frame.convert("RGB") for frame in model._decode_latents(vae_latents, tiled=args.tiled)]

    pred_tensor = pil_frames_to_video_tensor(pred_frames)
    gt_tensor = ((video.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5).contiguous()
    vae_tensor = pil_frames_to_video_tensor(vae_frames)

    metrics = {
        "sequence": {
            "task": task,
            "episode_index": episode_index,
            "start_frame": start_frame,
            "sample_idx": int(sample_idx),
            "episode_dir": str(episode.episode_dir),
            "prompt": prompt_text,
        },
        "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
        "num_video_frames": int(video.shape[1]),
        "action_horizon": int(action.shape[0]),
        "num_inference_steps": int(args.num_inference_steps),
        "seed": args.seed,
        "elapsed_s": float(elapsed),
        "pred_vs_gt": {
            "psnr": video_psnr(pred_tensor, gt_tensor),
            "ssim": video_ssim(pred_tensor, gt_tensor),
        },
        "pred_vs_vae_recon": {
            "psnr": video_psnr(pred_tensor, vae_tensor),
            "ssim": video_ssim(pred_tensor, vae_tensor),
        },
        "vae_recon_vs_gt": {
            "psnr": video_psnr(vae_tensor, gt_tensor),
            "ssim": video_ssim(vae_tensor, gt_tensor),
        },
    }

    save_mp4(repeated(pred_frames, args.repeat_frames), str(seq_dir / "pred.mp4"), fps=args.fps)
    save_mp4(repeated(gt_frames, args.repeat_frames), str(seq_dir / "gt.mp4"), fps=args.fps)
    save_mp4(repeated(vae_frames, args.repeat_frames), str(seq_dir / "vae_recon.mp4"), fps=args.fps)
    compare_frames = stitch_frames(
        [
            ("pred", pred_frames),
            ("vae_recon", vae_frames),
            ("gt", gt_frames),
        ]
    )
    save_mp4(repeated(compare_frames, args.repeat_frames), str(seq_dir / "compare_pred_vae_gt.mp4"), fps=args.fps)
    pred_frames[0].save(seq_dir / "pred_first.png")
    gt_frames[0].save(seq_dir / "gt_first.png")

    with (seq_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return {**metrics, "output_dir": str(seq_dir)}


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    cfg = compose_cfg(args.task_config)
    model_dtype = mixed_precision_to_dtype(args.mixed_precision)
    model = instantiate(cfg.model, model_dtype=model_dtype, device=args.device)
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    print(f"[video-gen] loading checkpoint: {checkpoint}")
    model.load_checkpoint(str(checkpoint))
    model.eval()

    print("[video-gen] loading raw dataset")
    dataset = build_dataset(cfg, args)
    print(f"[video-gen] dataset episodes={len(dataset.episodes)} samples={len(dataset.samples)}")

    results = []
    for sequence in args.sequence:
        print(f"[video-gen] generating {sequence[0]} episode={sequence[1]} start={sequence[2]}")
        result = infer_sequence(args, cfg, model, dataset, sequence, output_root)
        results.append(result)
        print(
            "[video-gen] done: "
            f"psnr={result['pred_vs_gt']['psnr']:.3f} "
            f"ssim={result['pred_vs_gt']['ssim']:.4f} "
            f"elapsed={result['elapsed_s']:.2f}s "
            f"output={result['output_dir']}"
        )

    summary = {
        "checkpoint": str(checkpoint),
        "dataset_stats": str(Path(args.dataset_stats).expanduser().resolve()),
        "num_sequences": len(results),
        "results": results,
    }
    with (output_root / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[video-gen] wrote summary: {output_root / 'summary.json'}")


if __name__ == "__main__":
    main()
