#!/usr/bin/env python3
"""Create a compact MP4 diagnostic for G1 SONIC action chunks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


ACTION_HORIZON = 24
ACTION_DIM = 78
HAND_DIM = 14


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--pred-chunks", required=True, help="Path to pred_chunks.npy with shape [N, 24, 78].")
    parser.add_argument("--gt-chunks", default=None, help="Optional gt_chunks.npy with shape [N, 24, 78].")
    parser.add_argument("--output-video", required=True, help="Output MP4 path. A GIF fallback is written on MP4 failure.")
    parser.add_argument("--output-png", default=None, help="Optional static PNG summary path.")
    parser.add_argument("--horizon", type=int, default=ACTION_HORIZON)
    parser.add_argument("--action-dim", type=int, default=ACTION_DIM)
    parser.add_argument("--hand-dim", type=int, default=HAND_DIM)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--max-frames", type=int, default=240, help="Cap rendered animation frames.")
    parser.add_argument("--dpi", type=int, default=120)
    return parser.parse_args()


def _load_chunks(path: str | Path, name: str, horizon: int, action_dim: int) -> np.ndarray:
    chunks = np.load(Path(path).expanduser())
    if chunks.ndim != 3 or chunks.shape[1:] != (horizon, action_dim):
        raise ValueError(f"{name} must have shape [N, {horizon}, {action_dim}], got {chunks.shape}")
    if not np.isfinite(chunks).all():
        raise ValueError(f"{name} contains non-finite values")
    return chunks.astype(np.float64, copy=False)


def _series(chunks: np.ndarray, hand_dim: int) -> dict[str, np.ndarray]:
    seq = chunks.reshape(-1, chunks.shape[-1])
    step_delta = np.zeros(seq.shape[0], dtype=np.float64)
    if seq.shape[0] > 1:
        step_delta[1:] = np.linalg.norm(seq[1:] - seq[:-1], axis=-1)
    return {
        "seq": seq,
        "hand_l2": np.linalg.norm(seq[:, :hand_dim], axis=-1),
        "token_l2": np.linalg.norm(seq[:, hand_dim:], axis=-1),
        "step_delta": step_delta,
    }


def _frame_indices(total_steps: int, max_frames: int) -> np.ndarray:
    if total_steps <= max_frames:
        return np.arange(total_steps)
    return np.unique(np.linspace(0, total_steps - 1, max_frames).round().astype(np.int64))


def _plot_frame(fig, axes, pred_s, gt_s, step: int, horizon: int, hand_dim: int, title_suffix: str) -> None:
    for ax in axes.ravel():
        ax.clear()
    total_steps = pred_s["seq"].shape[0]
    x = np.arange(total_steps)
    boundaries = np.arange(horizon, total_steps, horizon)

    ax = axes[0, 0]
    ax.plot(x, pred_s["hand_l2"], label="pred", color="#1f77b4", lw=1.5)
    if gt_s is not None:
        ax.plot(x, gt_s["hand_l2"], label="gt", color="#2ca02c", lw=1.0, alpha=0.8)
    for b in boundaries:
        ax.axvline(b, color="#d62728", alpha=0.18, lw=0.8)
    ax.axvline(step, color="black", lw=1.2)
    ax.set_title("hand_joints L2")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[0, 1]
    ax.plot(x, pred_s["token_l2"], label="pred", color="#9467bd", lw=1.5)
    if gt_s is not None:
        ax.plot(x, gt_s["token_l2"], label="gt", color="#8c564b", lw=1.0, alpha=0.8)
    for b in boundaries:
        ax.axvline(b, color="#d62728", alpha=0.18, lw=0.8)
    ax.axvline(step, color="black", lw=1.2)
    ax.set_title("token L2")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[1, 0]
    ax.plot(x, pred_s["step_delta"], label="pred step delta", color="#ff7f0e", lw=1.5)
    if gt_s is not None:
        ax.plot(x, gt_s["step_delta"], label="gt step delta", color="#17becf", lw=1.0, alpha=0.85)
    for b in boundaries:
        ax.axvline(b, color="#d62728", alpha=0.25, lw=1.0)
    ax.axvline(step, color="black", lw=1.2)
    ax.set_title("executed-sequence adjacent action jump")
    ax.set_xlabel("executed action step")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right", fontsize=8)

    ax = axes[1, 1]
    chunk_idx = min(step // horizon, pred_s["seq"].shape[0] // horizon - 1)
    chunk_start = chunk_idx * horizon
    chunk_end = min(chunk_start + horizon, total_steps)
    pred_chunk = pred_s["seq"][chunk_start:chunk_end]
    if gt_s is not None:
        values = np.abs(pred_chunk - gt_s["seq"][chunk_start:chunk_end])
        label = "|pred - gt|"
    else:
        values = pred_chunk
        label = "pred action"
    vmax = float(np.percentile(np.abs(values), 98)) if values.size else 1.0
    vmax = max(vmax, 1e-6)
    im = ax.imshow(values.T, aspect="auto", interpolation="nearest", cmap="magma", vmin=0.0, vmax=vmax)
    local_step = step - chunk_start
    ax.axvline(local_step, color="white", lw=1.2)
    ax.axhline(hand_dim - 0.5, color="cyan", lw=0.8, alpha=0.8)
    ax.set_title(f"{label} heatmap, chunk {chunk_idx}")
    ax.set_xlabel("action index inside chunk")
    ax.set_ylabel("action dim")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"G1 SONIC chunk debug: step {step}/{total_steps - 1}{title_suffix}", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])


def _fig_to_rgb(fig) -> np.ndarray:
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return rgba[..., :3].copy()


def _write_video(frames: list[np.ndarray], output_path: Path, fps: int) -> Path:
    import imageio.v2 as imageio

    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with imageio.get_writer(str(output_path), format="FFMPEG", fps=fps, codec="libx264", quality=8) as writer:
            for frame in frames:
                writer.append_data(frame)
        return output_path
    except Exception as exc:
        if output_path.exists() and output_path.stat().st_size < 1024:
            output_path.unlink()
        print(f"[visualize] imageio/FFMPEG MP4 write failed ({exc}); trying OpenCV mp4v")

    try:
        import cv2

        height, width = frames[0].shape[:2]
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
        if not writer.isOpened():
            raise RuntimeError("cv2.VideoWriter did not open")
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        if not output_path.exists() or output_path.stat().st_size < 1024:
            raise RuntimeError("OpenCV writer produced an empty MP4")
        return output_path
    except Exception as exc:
        if output_path.exists() and output_path.stat().st_size < 1024:
            output_path.unlink()
        fallback = output_path.with_suffix(".gif")
        print(f"[visualize] OpenCV MP4 write failed ({exc}); writing GIF fallback: {fallback}")
        imageio.mimsave(str(fallback), frames, fps=fps)
        return fallback


def main() -> None:
    args = parse_args()
    pred = _load_chunks(args.pred_chunks, "pred_chunks", args.horizon, args.action_dim)
    gt = None
    if args.gt_chunks:
        gt = _load_chunks(args.gt_chunks, "gt_chunks", args.horizon, args.action_dim)
        if gt.shape != pred.shape:
            raise ValueError(f"gt_chunks shape {gt.shape} does not match pred_chunks shape {pred.shape}")
    if args.hand_dim <= 0 or args.hand_dim >= args.action_dim:
        raise ValueError(f"--hand-dim must be in (0, action_dim), got {args.hand_dim}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pred_s = _series(pred, args.hand_dim)
    gt_s = _series(gt, args.hand_dim) if gt is not None else None
    indices = _frame_indices(pred_s["seq"].shape[0], args.max_frames)
    frames: list[np.ndarray] = []
    title_suffix = f" ({pred.shape[0]} chunks x {args.horizon}, {args.action_dim} dims)"

    for step in indices:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), dpi=args.dpi)
        _plot_frame(fig, axes, pred_s, gt_s, int(step), args.horizon, args.hand_dim, title_suffix)
        frames.append(_fig_to_rgb(fig))
        plt.close(fig)

    written = _write_video(frames, Path(args.output_video).expanduser(), args.fps)
    if args.output_png:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), dpi=args.dpi)
        _plot_frame(fig, axes, pred_s, gt_s, int(indices[-1]), args.horizon, args.hand_dim, title_suffix)
        png_path = Path(args.output_png).expanduser()
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path)
        plt.close(fig)
        print(f"[visualize] wrote summary PNG: {png_path}")
    print(f"[visualize] wrote video: {written}")


if __name__ == "__main__":
    main()
