#!/usr/bin/env python3
"""Offline open-loop evaluation for DreamZero on g1_head_single data.

Loads a model checkpoint directly (no server needed), reads LeRobot-style dataset
(parquet + MP4), runs inference, and compares predicted vs ground-truth actions.

Usage:
    python scripts/open_loop_g1.py \
        --model_path ./checkpoints/DreamZero-AgiBot \
        --dataset_path ./data/g1_head_single_lerobot_debug \
        --device cuda:1 \
        --num_samples 20
"""

import torch._dynamo

torch._dynamo.config.disable = True

import argparse
import glob
import json
import os
import random
import sys
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from tianshou.data import Batch

from groot.vla.data.schema import EmbodimentTag
from groot.vla.model.n1_5.sim_policy import GrootSimPolicy


VIDEO_CAMERAS = {
    "video.head": "observation.images.head",
}

STATE_SLICES = {
    "state.body_core": (0, 31),
    "state.wuji_hand_left": (31, 51),
    "state.wuji_hand_right": (51, 71),
}

ACTION_SLICES = {
    "action.body": (0, 35),
    "action.wuji_hand_left": (35, 55),
    "action.wuji_hand_right": (55, 75),
}

ACTION_KEY_ORDER = [
    "action.body",
    "action.wuji_hand_left",
    "action.wuji_hand_right",
]


class G1Dataset:
    """Reads LeRobot-style chunked parquet + MP4 for g1_head_single."""

    def __init__(self, dataset_path: str):
        self.root = dataset_path
        self.info = None
        info_path = os.path.join(dataset_path, "meta", "info.json")
        if os.path.exists(info_path):
            with open(info_path, "r") as f:
                self.info = json.load(f)

        data_dir = os.path.join(dataset_path, "data")
        parquet_files = sorted(
            glob.glob(os.path.join(data_dir, "**", "episode_*.parquet"), recursive=True)
        )
        if not parquet_files:
            raise FileNotFoundError(f"No episode_*.parquet found under {data_dir}")

        self.episodes = []
        self.cum_lengths = [0]
        self.episode_ids = []
        for pf in parquet_files:
            table = pq.read_table(pf)
            self.episodes.append(table)
            self.cum_lengths.append(self.cum_lengths[-1] + table.num_rows)
            base = os.path.splitext(os.path.basename(pf))[0]
            ep_id = int(base.split("_")[-1])
            self.episode_ids.append(ep_id)
        self.total_rows = self.cum_lengths[-1]

        videos_root = os.path.join(dataset_path, "videos")
        self.video_dirs = {}
        for server_key, folder_name in VIDEO_CAMERAS.items():
            candidates = sorted(glob.glob(os.path.join(videos_root, "**", folder_name), recursive=True))
            if candidates:
                self.video_dirs[server_key] = candidates[0]
            else:
                raise FileNotFoundError(f"Video folder not found for {folder_name} under {videos_root}")

        print(
            f"G1Dataset: {len(self.episodes)} episodes, "
            f"{self.total_rows} rows, {len(self.video_dirs)} cameras"
        )

    def get_split_row_range(self, split_name: str) -> tuple[int, int]:
        if self.info is None or "splits" not in self.info:
            raise ValueError("Dataset info.json has no splits field")
        if split_name not in self.info["splits"]:
            raise ValueError(f"Split {split_name!r} not found in info.json")

        split_range = self.info["splits"][split_name]
        ep_start, ep_end = [int(x) for x in split_range.split(":")]
        if ep_start >= ep_end:
            return 0, 0

        ep_to_pos = {int(ep_id): i for i, ep_id in enumerate(self.episode_ids)}
        if ep_start not in ep_to_pos:
            raise ValueError(f"Episode start {ep_start} from split {split_name} not found in parquet list")
        if (ep_end - 1) not in ep_to_pos:
            raise ValueError(f"Episode end {ep_end - 1} from split {split_name} not found in parquet list")

        pos_start = ep_to_pos[ep_start]
        pos_end = ep_to_pos[ep_end - 1] + 1
        return self.cum_lengths[pos_start], self.cum_lengths[pos_end]

    def __len__(self):
        return self.total_rows

    def _locate(self, idx):
        for ep in range(len(self.episodes)):
            if idx < self.cum_lengths[ep + 1]:
                return ep, idx - self.cum_lengths[ep]
        raise IndexError(f"Index {idx} out of range ({self.total_rows})")

    def get_state(self, idx) -> np.ndarray:
        ep, row = self._locate(idx)
        return np.array(self.episodes[ep].column("observation.state")[row].as_py(), dtype=np.float64)

    def get_action(self, idx) -> np.ndarray:
        ep, row = self._locate(idx)
        return np.array(self.episodes[ep].column("action")[row].as_py(), dtype=np.float64)

    def get_task(self, idx) -> str:
        ep, row = self._locate(idx)
        try:
            return str(self.episodes[ep].column("annotation.task")[row].as_py())
        except Exception:
            return ""

    def get_frame(self, idx, server_key) -> np.ndarray:
        """Read one video frame -> (H, W, 3) uint8 RGB."""
        ep, row = self._locate(idx)
        ep_id = self.episode_ids[ep]
        mp4 = os.path.join(self.video_dirs[server_key], f"episode_{ep_id:06d}.mp4")
        cap = cv2.VideoCapture(mp4)
        cap.set(cv2.CAP_PROP_POS_FRAMES, row)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            raise RuntimeError(f"Failed to read frame {row} from {mp4}")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def get_frame_sequence(self, idx: int, server_key: str, num_frames: int) -> list[np.ndarray]:
        """Read a sequence of frames starting at idx, clamped to episode end."""
        ep, row = self._locate(idx)
        ep_id = self.episode_ids[ep]
        mp4 = os.path.join(self.video_dirs[server_key], f"episode_{ep_id:06d}.mp4")
        episode_len = int(self.episodes[ep].num_rows)
        if num_frames <= 0:
            return []
        end_row = min(row + num_frames, episode_len)
        frames = []
        cap = cv2.VideoCapture(mp4)
        cap.set(cv2.CAP_PROP_POS_FRAMES, row)
        for _ in range(row, end_row):
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        return frames

    def get_episode_global_range(self, episode_id: int) -> tuple[int, int]:
        """Return [start, end) global row range for a given episode id."""
        try:
            ep_pos = self.episode_ids.index(int(episode_id))
        except ValueError as e:
            raise ValueError(f"Episode id {episode_id} not found in dataset.") from e
        return self.cum_lengths[ep_pos], self.cum_lengths[ep_pos + 1]

    def get_episode_states(self, episode_id: int) -> np.ndarray:
        """Return all observation.state rows for one episode with shape [T, 71]."""
        try:
            ep_pos = self.episode_ids.index(int(episode_id))
        except ValueError as e:
            raise ValueError(f"Episode id {episode_id} not found in dataset.") from e
        col = self.episodes[ep_pos].column("observation.state")
        return np.asarray([np.asarray(v.as_py(), dtype=np.float64) for v in col], dtype=np.float64)


def _pad_frames_to_length(frames: list[np.ndarray], target_len: int) -> list[np.ndarray]:
    """Repeat the last frame so all samples share the same temporal length."""
    if target_len <= 0:
        return []
    if len(frames) == 0:
        return frames
    if len(frames) >= target_len:
        return frames[:target_len]
    pad = [frames[-1]] * (target_len - len(frames))
    return frames + pad


def build_obs(dataset: G1Dataset, idx: int, prompt: str, obs_frames: int = 1) -> dict:
    """Build an observation dict matching GrootSimPolicy.forward() expectations."""
    obs = {}

    for server_key in dataset.video_dirs:
        if obs_frames <= 1:
            frame = dataset.get_frame(idx, server_key)
            obs[server_key] = frame[np.newaxis, ...].astype(np.uint8)
        else:
            frames = dataset.get_frame_sequence(idx, server_key=server_key, num_frames=obs_frames)
            if len(frames) == 0:
                frame = dataset.get_frame(idx, server_key)
                frames = [frame]
            frames = _pad_frames_to_length(frames, obs_frames)
            obs[server_key] = np.stack(frames, axis=0).astype(np.uint8)

    state = dataset.get_state(idx)
    for key, (start, end) in STATE_SLICES.items():
        obs[key] = state[start:end].reshape(1, -1).astype(np.float64)

    obs["annotation.task"] = prompt
    return obs


def get_gt_action_dict(dataset: G1Dataset, idx: int) -> dict:
    action_flat = dataset.get_action(idx)
    gt = {}
    for key in ACTION_KEY_ORDER:
        s, e = ACTION_SLICES[key]
        gt[key] = action_flat[s:e]
    return gt


def _extract_first_action_step(pred_val: np.ndarray) -> np.ndarray:
    """Normalize prediction tensor to one action vector for MSE comparison."""
    arr = np.asarray(pred_val)
    if arr.ndim == 3:
        # (B, H, D) -> take first batch first horizon
        return arr[0, 0]
    if arr.ndim == 2:
        # (B, D)
        return arr[0]
    if arr.ndim == 1:
        return arr
    return np.atleast_1d(arr).flatten()


def _extract_action_step(pred_val: np.ndarray, step_idx: int, mode: str) -> np.ndarray:
    """Pick one action step from prediction according to mode."""
    arr = np.asarray(pred_val)
    if mode == "first":
        return _extract_first_action_step(arr)

    if mode in ["sequential", "sequential_cached"]:
        if arr.ndim == 3:
            # (B, H, D): use first batch and cycle horizon index
            horizon = max(1, int(arr.shape[1]))
            h = int(step_idx) % horizon
            return arr[0, h]
        if arr.ndim == 2:
            # Unbatched path is usually (H, D) after squeeze; support chunk-wise indexing.
            horizon = max(1, int(arr.shape[0]))
            h = int(step_idx) % horizon
            return arr[h]
        if arr.ndim == 1:
            return arr
        return np.atleast_1d(arr).flatten()

    raise ValueError(f"Unsupported action pick mode: {mode}")


def _infer_action_horizon(result) -> int:
    """Infer action horizon H from model output result.act."""
    try:
        sample = result.act["action.body"]
    except Exception:
        return 1
    arr = sample.detach().cpu().numpy() if isinstance(sample, torch.Tensor) else np.asarray(sample)
    if arr.ndim == 3:
        return max(1, int(arr.shape[1]))
    if arr.ndim == 2:
        # Unbatched output after squeeze: (H, D)
        return max(1, int(arr.shape[0]))
    return 1


def _extract_body29_from_action(action_body: np.ndarray) -> np.ndarray:
    """Extract 29-DoF body joints from 35D action body vector (use trailing 29 dims)."""
    arr = np.asarray(action_body, dtype=np.float64).reshape(-1)
    if arr.shape[0] < 29:
        raise ValueError(f"action.body dim too small for body29 extraction: {arr.shape[0]}")
    return arr[-29:]


def _extract_body29_from_state71(state71: np.ndarray) -> np.ndarray:
    """Extract 29-DoF body joints from 71D state vector via state.body_core trailing 29 dims."""
    arr = np.asarray(state71, dtype=np.float64).reshape(-1)
    if arr.shape[0] < 31:
        raise ValueError(f"state dim too small for body_core extraction: {arr.shape[0]}")
    body_core31 = arr[:31]
    return body_core31[-29:]


def save_plots(all_preds, all_gts, key_names, output_dir):
    pred_flat = np.concatenate([all_preds[k] for k in key_names], axis=-1)
    gt_flat = np.concatenate([all_gts[k] for k in key_names], axis=-1)
    mse_dim = np.mean((pred_flat - gt_flat) ** 2, axis=0)

    ncols = 6
    d = pred_flat.shape[1]
    nrows = (d + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
    overall_mse = float(np.mean(mse_dim))
    fig.suptitle(f"G1 action dims (overall MSE={overall_mse:.6f})", fontsize=14)

    for i in range(d):
        ax = axes[i // ncols][i % ncols]
        ax.plot(gt_flat[:, i], label="gt", alpha=0.7, lw=0.8)
        ax.plot(pred_flat[:, i], label="pred", alpha=0.7, lw=0.8)
        ax.set_title(f"dim {i} (MSE={mse_dim[i]:.4f})", fontsize=8)
        ax.grid(True, alpha=0.2)
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.legend(fontsize=7)

    for i in range(d, nrows * ncols):
        axes[i // ncols][i % ncols].set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(output_dir, "all_action_dims.png"), dpi=180)
    plt.close(fig)

    return mse_dim, overall_mse


def save_video_prediction(policy: GrootSimPolicy, video_pred: torch.Tensor, output_dir: str, sample_idx: int, fps: int) -> int:
    """Decode latent video prediction and save it as mp4. Returns saved frame count."""
    import imageio.v2 as imageio

    action_head = policy.trained_model.action_head
    with torch.inference_mode():
        frames = action_head.vae.decode(
            video_pred,
            tiled=action_head.tiled,
            tile_size=(action_head.tile_size_height, action_head.tile_size_width),
            tile_stride=(action_head.tile_stride_height, action_head.tile_stride_width),
        )
    # B,C,T,H,W -> T,H,W,C
    frames = frames[0].permute(1, 2, 3, 0)
    frames = ((frames.float() + 1.0) * 127.5).clamp(0, 255).to(torch.uint8).cpu().numpy()
    out_path = os.path.join(output_dir, f"pred_video_{sample_idx:06d}.mp4")
    imageio.mimsave(out_path, list(frames), fps=fps, codec="libx264")
    return int(frames.shape[0])


def decode_video_prediction(policy: GrootSimPolicy, video_pred: torch.Tensor) -> np.ndarray:
    """Decode latent video prediction to uint8 frames with shape [T, H, W, C]."""
    action_head = policy.trained_model.action_head
    with torch.inference_mode():
        frames = action_head.vae.decode(
            video_pred,
            tiled=action_head.tiled,
            tile_size=(action_head.tile_size_height, action_head.tile_size_width),
            tile_stride=(action_head.tile_stride_height, action_head.tile_stride_width),
        )
    frames = frames[0].permute(1, 2, 3, 0)
    return ((frames.float() + 1.0) * 127.5).clamp(0, 255).to(torch.uint8).cpu().numpy()


def _pick_video_frame(
    pred_frames: np.ndarray,
    step_idx: int,
    pick: str,
    mode: str,
    action_horizon: int | None = None,
) -> np.ndarray:
    """Pick one RGB frame from decoded predicted video frames [T, H, W, C]."""
    if pred_frames.ndim != 4 or pred_frames.shape[0] == 0:
        raise ValueError(f"Expected decoded video frames [T,H,W,C], got shape={pred_frames.shape}")
    if mode == "sequential":
        # Map action-step progress to video-frame progress within one chunk,
        # e.g. action_horizon=24, video_len=8 -> 0,0,0,1,1,1,...,7,7,7 (no wraparound).
        video_len = int(pred_frames.shape[0])
        if action_horizon is not None and int(action_horizon) > 0:
            ah = int(action_horizon)
            local = int(step_idx) % ah
            t = min(video_len - 1, int(np.floor(local * video_len / ah)))
        else:
            t = int(step_idx) % video_len
        return pred_frames[t]
    # static mode: existing behavior controlled by first/last.
    return pred_frames[-1] if pick == "last" else pred_frames[0]


def save_gt_video(dataset: G1Dataset, idx: int, output_dir: str, sample_idx: int, fps: int, num_frames: int) -> None:
    """Save GT video clip aligned to the predicted frame count."""
    import imageio.v2 as imageio

    if not dataset.video_dirs:
        return
    # g1_head_single has one camera; use first available key.
    server_key = next(iter(dataset.video_dirs.keys()))
    frames = dataset.get_frame_sequence(idx, server_key=server_key, num_frames=num_frames)
    if len(frames) == 0:
        return
    out_path = os.path.join(output_dir, f"gt_video_{sample_idx:06d}.mp4")
    imageio.mimsave(out_path, frames, fps=fps, codec="libx264")


def _overlay_text(frame_rgb: np.ndarray, text: str, tag: str = "") -> np.ndarray:
    """Overlay tag + instruction text on top-left corner."""
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    label = text.strip() if text and text.strip() else "(empty instruction)"
    if len(label) > 80:
        label = label[:77] + "..."
    if tag:
        label = f"{tag} | {label}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)
    cv2.rectangle(frame_bgr, (8, 8), (16 + tw, 18 + th + baseline), (0, 0, 0), -1)
    cv2.putText(frame_bgr, label, (12, 14 + th), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def _load_humdex_visualizers(sim_viz_root: str):
    """Lazy-load HumDex MuJoCo visualizers from a user-provided path."""
    abs_root = os.path.abspath(sim_viz_root)
    if not os.path.isdir(abs_root):
        raise FileNotFoundError(f"sim_viz_root does not exist: {abs_root}")
    if abs_root not in sys.path:
        sys.path.insert(0, abs_root)
    from visualizers import HandVisualizer, HumanoidVisualizer, get_default_paths

    return HandVisualizer, HumanoidVisualizer, get_default_paths


def export_episode_quad_video(policy: GrootSimPolicy, dataset: G1Dataset, args) -> None:
    """Export one full episode as 2x2 video: GT / PRED / G1 sim / Wuji sim."""
    import imageio.v2 as imageio

    if args.export_episode_id is None:
        raise ValueError("--export_episode_id must be provided for quad export mode.")

    ep_start, ep_end = dataset.get_episode_global_range(args.export_episode_id)
    total = ep_end - ep_start
    if total <= 0:
        raise ValueError(f"Episode {args.export_episode_id} has no frames.")
    if args.episode_max_frames > 0:
        total = min(total, args.episode_max_frames)

    HandVisualizer, HumanoidVisualizer, get_default_paths = _load_humdex_visualizers(args.sim_viz_root)
    paths = get_default_paths()
    body_viz = HumanoidVisualizer(paths["body_xml"], paths["body_policy"])
    left_hand_viz = None
    right_hand_viz = None
    if args.wuji_hand_side in ["left", "both"]:
        left_hand_viz = HandVisualizer(paths["left_hand_xml"], hand_side="left")
    if args.wuji_hand_side in ["right", "both"]:
        right_hand_viz = HandVisualizer(paths["right_hand_xml"], hand_side="right")

    # Reset cached causal state so episode export starts from clean context.
    action_head = policy.trained_model.action_head
    action_head.current_start_frame = 0
    action_head.language = None

    # g1_head_single has one camera.
    server_key = next(iter(dataset.video_dirs.keys()))
    quad_frames = []
    cached_result = None
    cached_video_pred = None
    cached_horizon = 1
    episode_states = None
    if args.next_obs_mode == "state_match":
        if args.action_pick_mode != "sequential_cached":
            raise ValueError("--next_obs_mode state_match requires --action_pick_mode sequential_cached")
        episode_states = dataset.get_episode_states(args.export_episode_id)
        if len(episode_states) != (ep_end - ep_start):
            raise RuntimeError("Episode state length mismatch for state_match mode")

    chunk_start_step = 0
    chunk_start_local = 0
    next_chunk_start_local = 0
    print(f"Exporting 2x2 quad episode {args.export_episode_id}: {total} frames ...")
    stop_export_early = False
    stop_reason = ""

    for i in range(total):
        if stop_export_early:
            break
        if args.action_pick_mode == "sequential_cached":
            if i == 0:
                chunk_start_step = 0
                chunk_start_local = 0
                next_chunk_start_local = 0
            elif (i - chunk_start_step) >= cached_horizon:
                chunk_start_step = i
                if args.next_obs_mode == "state_match":
                    chunk_start_local = int(np.clip(next_chunk_start_local, 0, total - 1))
                else:
                    chunk_start_local = int(np.clip(chunk_start_local + cached_horizon, 0, total - 1))
            local_idx = int(np.clip(chunk_start_local + (i - chunk_start_step), 0, total - 1))
            local_step = i - chunk_start_step
        else:
            local_idx = i
            local_step = i
        idx = ep_start + local_idx
        prompt = args.prompt
        if args.use_dataset_prompt:
            task = dataset.get_task(idx)
            if task:
                prompt = task

        obs = build_obs(dataset, idx, prompt, obs_frames=args.obs_frames)
        use_cached_chunk = (
            args.action_pick_mode == "sequential_cached"
            and cached_result is not None
            and (local_step > 0)
        )
        if use_cached_chunk:
            result, video_pred = cached_result, cached_video_pred
        else:
            with torch.inference_mode():
                result, video_pred = policy.lazy_joint_forward_causal(Batch(obs=obs))
            cached_result = result
            cached_video_pred = video_pred
            cached_horizon = _infer_action_horizon(result)
            if args.next_obs_mode == "state_match":
                body_last = _extract_action_step(
                    result.act["action.body"], step_idx=cached_horizon - 1, mode="sequential_cached"
                )
                target_body29 = _extract_body29_from_action(body_last)
                min_advance = int(args.state_match_min_advance)
                if min_advance <= 0:
                    min_advance = int(cached_horizon)
                search_start = min(total - 1, chunk_start_local + max(1, min_advance))
                search_end = min(total, search_start + max(1, args.state_match_lookahead))
                if search_start < search_end:
                    cand_full = episode_states[search_start:search_end]
                    cand_body29 = np.asarray([_extract_body29_from_state71(s) for s in cand_full], dtype=np.float64)
                    dists = np.mean((cand_body29 - target_body29[None, :]) ** 2, axis=1)
                    min_dist = float(np.min(dists))
                    tie_eps = float(max(0.0, args.state_match_tie_eps))
                    tie_mask = dists <= (min_dist + tie_eps)
                    # Prefer earlier frame when distances are close.
                    tie_indices = np.flatnonzero(tie_mask)
                    best_rel = int(tie_indices[0]) if tie_indices.size > 0 else int(np.argmin(dists))
                    next_chunk_start_local = int(search_start + best_rel)
                    if next_chunk_start_local <= chunk_start_local:
                        stop_export_early = True
                        stop_reason = (
                            f"state_match cannot advance at chunk_start={chunk_start_local}, "
                            f"matched next_start={next_chunk_start_local}, search=[{search_start},{search_end})"
                        )
                        if args.print_chunk_meta:
                            print(f"[STATE_MATCH][STOP] {stop_reason}")
                    if args.print_chunk_meta:
                        print(
                            f"[STATE_MATCH] chunk_start={chunk_start_local} -> next_start={next_chunk_start_local} "
                            f"search=[{search_start},{search_end}) min_advance={min_advance} "
                            f"min_mse={min_dist:.6f} tie_eps={tie_eps}"
                        )
                else:
                    next_chunk_start_local = chunk_start_local

        # Top-left/top-right: GT + predicted decoded video frame.
        pred_frames = decode_video_prediction(policy, video_pred)
        if pred_frames.shape[0] == 0:
            continue
        if args.print_chunk_meta and (not use_cached_chunk):
            print(
                f"[CHUNK] i={i} idx={idx} action_horizon={cached_horizon} "
                f"decoded_video_frames={int(pred_frames.shape[0])}"
            )
        action_horizon_curr = cached_horizon if args.action_pick_mode == "sequential_cached" else _infer_action_horizon(result)
        pred_frame = _pick_video_frame(
            pred_frames,
            step_idx=local_step,
            pick=args.episode_pred_pick,
            mode=args.video_pick_mode,
            action_horizon=action_horizon_curr,
        )
        gt_frame = dataset.get_frame(idx, server_key=server_key)

        # Bottom row: MuJoCo sim frames driven by predicted actions.
        body_action = _extract_action_step(
            result.act["action.body"].detach().cpu().numpy() if isinstance(result.act["action.body"], torch.Tensor) else result.act["action.body"]
            ,
            step_idx=local_step,
            mode=args.action_pick_mode,
        ).astype(np.float32)
        left_action = _extract_action_step(
            result.act["action.wuji_hand_left"].detach().cpu().numpy()
            if isinstance(result.act["action.wuji_hand_left"], torch.Tensor)
            else result.act["action.wuji_hand_left"]
            ,
            step_idx=local_step,
            mode=args.action_pick_mode,
        ).astype(np.float32)
        right_action = _extract_action_step(
            result.act["action.wuji_hand_right"].detach().cpu().numpy()
            if isinstance(result.act["action.wuji_hand_right"], torch.Tensor)
            else result.act["action.wuji_hand_right"]
            ,
            step_idx=local_step,
            mode=args.action_pick_mode,
        ).astype(np.float32)

        if i == 0 and args.sim_warmup_steps > 0:
            for _ in range(args.sim_warmup_steps):
                _ = body_viz.step(body_action)
                if left_hand_viz is not None:
                    _ = left_hand_viz.step(left_action)
                if right_hand_viz is not None:
                    _ = right_hand_viz.step(right_action)

        g1_sim_frame = body_viz.step(body_action)

        if args.wuji_hand_side == "left":
            if left_hand_viz is None:
                raise RuntimeError("Left hand visualizer is not initialized.")
            wuji_sim_frame = left_hand_viz.step(left_action)
        elif args.wuji_hand_side == "right":
            if right_hand_viz is None:
                raise RuntimeError("Right hand visualizer is not initialized.")
            wuji_sim_frame = right_hand_viz.step(right_action)
        else:
            if left_hand_viz is None or right_hand_viz is None:
                raise RuntimeError("Both-hand visualizers are not initialized.")
            left_frame = left_hand_viz.step(left_action)
            right_frame = right_hand_viz.step(right_action)
            wuji_sim_frame = np.concatenate([left_frame, right_frame], axis=1)

        tile_h, tile_w = gt_frame.shape[:2]
        if pred_frame.shape[:2] != (tile_h, tile_w):
            pred_frame = cv2.resize(pred_frame, (tile_w, tile_h), interpolation=cv2.INTER_LINEAR)
        if g1_sim_frame.shape[:2] != (tile_h, tile_w):
            g1_sim_frame = cv2.resize(g1_sim_frame, (tile_w, tile_h), interpolation=cv2.INTER_LINEAR)
        if wuji_sim_frame.shape[:2] != (tile_h, tile_w):
            wuji_sim_frame = cv2.resize(wuji_sim_frame, (tile_w, tile_h), interpolation=cv2.INTER_LINEAR)

        top_row = np.concatenate(
            [
                _overlay_text(gt_frame, prompt, tag="GT"),
                _overlay_text(pred_frame, prompt, tag="PRED"),
            ],
            axis=1,
        )
        bottom_row = np.concatenate(
            [
                _overlay_text(g1_sim_frame, prompt, tag="G1_SIM"),
                _overlay_text(wuji_sim_frame, prompt, tag=f"WUJI_SIM({args.wuji_hand_side})"),
            ],
            axis=1,
        )
        quad_frames.append(np.concatenate([top_row, bottom_row], axis=0))

        if i % max(1, args.log_every) == 0:
            print(f"  [{i:>4d}/{total}] idx={idx} local={local_idx} prompt={prompt!r:.50}")

    if len(quad_frames) == 0:
        raise RuntimeError("No frames generated for quad export.")
    if stop_export_early:
        print(f"Episode export stopped early: {stop_reason}")
    os.makedirs(args.output_dir, exist_ok=True)
    out_name = args.episode_output_name or f"episode_{int(args.export_episode_id):06d}_quad_gt_pred_g1_wuji.mp4"
    out_path = os.path.join(args.output_dir, out_name)
    imageio.mimsave(out_path, quad_frames, fps=args.video_pred_fps, codec="libx264")
    print(f"Episode 2x2 quad video saved to {out_path}")


def export_episode_comparison_video(policy: GrootSimPolicy, dataset: G1Dataset, args) -> None:
    """Export one full episode as side-by-side GT|PRED video with instruction overlay."""
    import imageio.v2 as imageio

    if args.export_episode_id is None:
        raise ValueError("--export_episode_id must be provided for episode export mode.")

    ep_start, ep_end = dataset.get_episode_global_range(args.export_episode_id)
    total = ep_end - ep_start
    if total <= 0:
        raise ValueError(f"Episode {args.export_episode_id} has no frames.")
    if args.episode_max_frames > 0:
        total = min(total, args.episode_max_frames)

    # Reset cached causal state so episode export starts from clean context.
    action_head = policy.trained_model.action_head
    action_head.current_start_frame = 0
    action_head.language = None

    # g1_head_single has one camera.
    server_key = next(iter(dataset.video_dirs.keys()))
    side_by_side_frames = []
    print(f"Exporting episode {args.export_episode_id}: {total} frames ...")
    for i in range(total):
        idx = ep_start + i
        prompt = args.prompt
        if args.use_dataset_prompt:
            task = dataset.get_task(idx)
            if task:
                prompt = task
        obs = build_obs(dataset, idx, prompt, obs_frames=args.obs_frames)
        with torch.inference_mode():
            result, video_pred = policy.lazy_joint_forward_causal(Batch(obs=obs))
        pred_frames = decode_video_prediction(policy, video_pred)
        if pred_frames.shape[0] == 0:
            continue
        action_horizon_curr = _infer_action_horizon(result)
        pred_frame = _pick_video_frame(
            pred_frames,
            step_idx=i,
            pick=args.episode_pred_pick,
            mode=args.video_pick_mode,
            action_horizon=action_horizon_curr,
        )
        gt_frame = dataset.get_frame(idx, server_key=server_key)
        if pred_frame.shape[:2] != gt_frame.shape[:2]:
            pred_frame = cv2.resize(pred_frame, (gt_frame.shape[1], gt_frame.shape[0]), interpolation=cv2.INTER_LINEAR)
        side = np.concatenate(
            [
                _overlay_text(gt_frame, prompt, tag="GT"),
                _overlay_text(pred_frame, prompt, tag="PRED"),
            ],
            axis=1,
        )
        side_by_side_frames.append(side)
        if i % max(1, args.log_every) == 0:
            print(f"  [{i:>4d}/{total}] idx={idx} prompt={prompt!r:.50}")

    if len(side_by_side_frames) == 0:
        raise RuntimeError("No frames generated for episode export.")
    os.makedirs(args.output_dir, exist_ok=True)
    out_name = args.episode_output_name or f"episode_{int(args.export_episode_id):06d}_gt_pred_sidebyside.mp4"
    out_path = os.path.join(args.output_dir, out_name)
    imageio.mimsave(out_path, side_by_side_frames, fps=args.video_pred_fps, codec="libx264")
    print(f"Episode side-by-side video saved to {out_path}")


def evaluate(args):
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", "29500")
        dist.init_process_group(backend="gloo", world_size=1, rank=0)

    print(f"Loading model from {args.model_path} ...")
    policy = GrootSimPolicy(
        embodiment_tag=EmbodimentTag.G1_HEAD_SINGLE,
        model_path=args.model_path,
        device=args.device,
    )
    print("Model loaded.")

    dataset = G1Dataset(args.dataset_path)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.export_episode_id is not None:
        if args.export_episode_quad:
            export_episode_quad_video(policy, dataset, args)
            return
        export_episode_comparison_video(policy, dataset, args)
        return

    split_start = 0
    split_end = len(dataset)
    if args.split != "all":
        split_start, split_end = dataset.get_split_row_range(args.split)

    start_idx = split_start + args.start_idx
    available = max(0, split_end - start_idx)
    num = min(args.num_samples, available)
    if num <= 0:
        print(f"No samples available for split={args.split}, start_idx={args.start_idx}")
        return
    preds_per_key = {k: [] for k in ACTION_KEY_ORDER}
    gts_per_key = {k: [] for k in ACTION_KEY_ORDER}
    times = []

    candidate_indices = list(range(start_idx, split_end))
    if args.random_sample:
        rng = random.Random(args.random_seed)
        if num < len(candidate_indices):
            selected_indices = rng.sample(candidate_indices, num)
        else:
            selected_indices = candidate_indices
            rng.shuffle(selected_indices)
        sampling_desc = f"random(seed={args.random_seed})"
    else:
        selected_indices = candidate_indices[:num]
        sampling_desc = "sequential"

    print(
        f"\nEvaluating {num} samples (split={args.split}, sampling={sampling_desc}, "
        f"global_start={start_idx}, obs_frames={args.obs_frames}) ..."
    )
    print("-" * 60)
    cached_result = None
    cached_video_pred = None
    cached_horizon = 1

    for i, idx in enumerate(selected_indices):

        prompt = args.prompt
        if args.use_dataset_prompt:
            task = dataset.get_task(idx)
            if task:
                prompt = task

        obs = build_obs(dataset, idx, prompt, obs_frames=args.obs_frames)
        if args.print_prompt_each_sample:
            print(f"[PROMPT] idx={idx} text={prompt!r}")

        local_step = i
        use_cached_chunk = (
            args.action_pick_mode == "sequential_cached"
            and cached_result is not None
            and (local_step % max(1, cached_horizon) != 0)
        )
        t0 = time.perf_counter()
        if use_cached_chunk:
            result, video_pred = cached_result, cached_video_pred
        else:
            with torch.inference_mode():
                result, video_pred = policy.lazy_joint_forward_causal(Batch(obs=obs))
            cached_result = result
            cached_video_pred = video_pred
            cached_horizon = _infer_action_horizon(result)
            if args.print_chunk_meta and args.action_pick_mode == "sequential_cached":
                try:
                    pred_frames_dbg = decode_video_prediction(policy, video_pred)
                    video_len_dbg = int(pred_frames_dbg.shape[0])
                except Exception:
                    video_len_dbg = -1
                print(
                    f"[CHUNK] i={i} idx={idx} action_horizon={cached_horizon} "
                    f"decoded_video_frames={video_len_dbg}"
                )
        elapsed = time.perf_counter() - t0
        times.append(elapsed)

        if args.save_video_pred:
            try:
                pred_n = save_video_prediction(policy, video_pred, args.output_dir, idx, args.video_pred_fps)
                if args.save_gt_video:
                    save_gt_video(dataset, idx, args.output_dir, idx, args.video_pred_fps, pred_n)
            except Exception as e:
                print(f"[WARN] Failed to save predicted/gt video for idx={idx}: {e}")

        gt = get_gt_action_dict(dataset, idx)
        for k in ACTION_KEY_ORDER:
            if k not in result.act:
                raise KeyError(f"Model output missing action key: {k}. Found keys: {list(result.act.keys())}")
            pred_val = result.act[k]
            if isinstance(pred_val, torch.Tensor):
                pred_val = pred_val.detach().cpu().numpy()
            pred_val = _extract_action_step(pred_val, step_idx=i, mode=args.action_pick_mode).flatten()
            preds_per_key[k].append(pred_val)
            gts_per_key[k].append(gt[k])

        if i % args.log_every == 0:
            print(f"  [{i:>4d}/{num}] idx={idx} infer={elapsed:.3f}s prompt={prompt!r:.50}")

    valid_keys = [k for k in ACTION_KEY_ORDER if len(preds_per_key[k]) > 0]
    if not valid_keys:
        print("No predictions.")
        return

    stacked_preds = {k: np.stack(preds_per_key[k]) for k in valid_keys}
    stacked_gts = {k: np.stack(gts_per_key[k]) for k in valid_keys}
    pred_all = np.concatenate([stacked_preds[k] for k in valid_keys], axis=-1)
    gt_all = np.concatenate([stacked_gts[k] for k in valid_keys], axis=-1)
    overall_mse = float(np.mean((pred_all - gt_all) ** 2))

    print(f"\n{'=' * 60}")
    print(f"Overall MSE: {overall_mse:.6f}  |  Avg inference time: {np.mean(times):.4f}s")
    for k in valid_keys:
        key_mse = float(np.mean((stacked_preds[k] - stacked_gts[k]) ** 2))
        print(f"  {k}: MSE={key_mse:.6f}")
    print(f"{'=' * 60}")

    mse_dim, _ = save_plots(stacked_preds, stacked_gts, valid_keys, args.output_dir)

    with open(os.path.join(args.output_dir, "mse.txt"), "w") as f:
        f.write(f"overall_mse,{overall_mse}\n")
        for k in valid_keys:
            key_mse = float(np.mean((stacked_preds[k] - stacked_gts[k]) ** 2))
            f.write(f"{k},{key_mse}\n")
        for i, v in enumerate(mse_dim):
            f.write(f"dim_{i},{v}\n")

    print(f"Results saved to {os.path.abspath(args.output_dir)}/")


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model_path", required=True, help="Path to model checkpoint directory")
    p.add_argument(
        "--dataset_path",
        required=True,
        help="Root of converted g1_head_single dataset (contains data/, videos/, meta/)",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--prompt", default="pick up the object")
    p.add_argument("--use_dataset_prompt", action="store_true")
    p.add_argument("--num_samples", type=int, default=50)
    p.add_argument("--start_idx", type=int, default=0)
    p.add_argument("--split", choices=["all", "train", "val", "test"], default="all")
    p.add_argument("--output_dir", default="results_g1_head_single")
    p.add_argument("--log_every", type=int, default=5)
    p.add_argument(
        "--print_prompt_each_sample",
        action="store_true",
        help="Print raw prompt text for every sample before inference",
    )
    p.add_argument(
        "--obs_frames",
        type=int,
        default=1,
        help="Number of observation frames fed to policy per sample (e.g., 1/9/33)",
    )
    p.add_argument(
        "--random_sample",
        action="store_true",
        help="Randomly sample indices within the selected split range",
    )
    p.add_argument(
        "--random_seed",
        type=int,
        default=42,
        help="Random seed used when --random_sample is enabled",
    )
    p.add_argument(
        "--action_pick_mode",
        choices=["first", "sequential", "sequential_cached"],
        default="first",
        help="How to select one action from predicted horizon for each timestep",
    )
    p.add_argument("--save_video_pred", action="store_true", help="Decode and save predicted videos as mp4")
    p.add_argument("--save_gt_video", action="store_true", help="Save GT video clips aligned to predicted videos")
    p.add_argument("--video_pred_fps", type=int, default=5, help="FPS for saved predicted videos")
    p.add_argument(
        "--export_episode_id",
        type=int,
        default=None,
        help="If set, export one full episode as a side-by-side GT|PRED video and skip MSE evaluation",
    )
    p.add_argument(
        "--episode_max_frames",
        type=int,
        default=-1,
        help="Optional max frames to export for episode mode (-1 means full episode)",
    )
    p.add_argument(
        "--episode_pred_pick",
        choices=["first", "last"],
        default="last",
        help="Which decoded predicted frame to align with each GT frame in episode mode",
    )
    p.add_argument(
        "--video_pick_mode",
        choices=["static", "sequential"],
        default="static",
        help="How to pick a decoded video frame per timestep in episode mode",
    )
    p.add_argument(
        "--print_chunk_meta",
        action="store_true",
        help="Print action horizon and decoded video frame count on each new prediction chunk",
    )
    p.add_argument(
        "--next_obs_mode",
        choices=["sequential", "state_match"],
        default="sequential",
        help="How to choose the next chunk start observation in episode quad mode",
    )
    p.add_argument(
        "--state_match_lookahead",
        type=int,
        default=120,
        help="Lookahead window size for nearest-state matching in state_match mode",
    )
    p.add_argument(
        "--state_match_min_advance",
        type=int,
        default=-1,
        help="Minimum forward steps before state-match search starts (-1 means use action_horizon)",
    )
    p.add_argument(
        "--state_match_tie_eps",
        type=float,
        default=1e-4,
        help="When state-match distances are within this epsilon of minimum, prefer earlier frame",
    )
    p.add_argument(
        "--episode_output_name",
        default="",
        help="Optional output filename for episode side-by-side mp4",
    )
    p.add_argument(
        "--export_episode_quad",
        action="store_true",
        help="Export one full episode as 2x2 video: GT / PRED / G1 sim / Wuji sim",
    )
    p.add_argument(
        "--sim_viz_root",
        default="./humdex/act/sim_viz",
        help="Path to HumDex sim_viz folder (contains visualizers.py and assets/)",
    )
    p.add_argument(
        "--wuji_hand_side",
        choices=["left", "right", "both"],
        default="both",
        help="Which Wuji hand visualization to render in the quad video",
    )
    p.add_argument(
        "--sim_warmup_steps",
        type=int,
        default=80,
        help="Warmup steps for MuJoCo sim before recording first frame in quad mode",
    )
    args = p.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
