#!/usr/bin/env python3
"""FastWAM websocket server for the G1 SONIC real-world client protocol.

The wire protocol matches the lightweight roboarena-style server used by the
DreamZero G1 SONIC scripts:

Request observation keys:
  observation/head:        uint8[H,W,3] RGB or uint8[T,H,W,3] RGB
  observation/qpos:        float[29]
  observation/hand_joints: float[14]
  prompt:                  str
  session_id:              str, optional

Response:
  float32[24,78] = hand_joints[14] + token[64]
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
import dataclasses
import datetime
import http
import json
import logging
from pathlib import Path
import re
import sys
import threading
import time
import traceback
from typing import Any

import imageio

FASTWAM_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = FASTWAM_ROOT / "scripts"
SRC_ROOT = FASTWAM_ROOT / "src"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np
from openpi_client import msgpack_numpy
import torch
import websockets.asyncio.server as _server
import websockets.frames

from hydra.utils import instantiate

from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from open_loop_g1_sonic import (
    ACTION_DIM,
    ACTION_HORIZON,
    STATE_DIM,
    compose_cfg,
    denormalize_action,
    image_to_model_tensor,
    mixed_precision_to_dtype,
    normalize_state,
)


LOGGER = logging.getLogger("fastwam_g1_sonic_server")
FSQ_MIN = -0.625
FSQ_MAX = 0.625
FSQ_STEP = 0.0625
TOKEN_SLICE = slice(14, ACTION_DIM)


@dataclasses.dataclass
class Args:
    checkpoint: str
    dataset_stats: str
    task_config: str = "g1_sonic_raw_1cam_320x192_24a"
    host: str = "0.0.0.0"
    port: int = 5000
    device: str = "cuda:0"
    mixed_precision: str = "bf16"
    action_horizon: int = ACTION_HORIZON
    num_inference_steps: int = 10
    seed: int | None = None
    rand_device: str = "cpu"
    tiled: bool = False
    warmup_prompt: str | None = None
    warmup_calls: int = 3
    output_dir: str | None = None
    log_every: int = 1
    smooth_boundary_steps: int = 0
    smooth_boundary_dims: str = "all"
    dump_every: int = 1
    dump_images: bool = False
    dump_session_video: bool = False
    dump_video_fps: int = 5
    enable_rtc: bool = False
    rtc_prediction_horizon: int = 30
    rtc_min_exec_horizon: int = 15
    rtc_delay_buffer_size: int = 6
    rtc_init_delay: int = 6
    rtc_max_delay: int = 8
    rtc_control_hz: float = 30.0
    rtc_num_inference_steps: int = 8
    rtc_reset_idle_sec: float = 30.0
    allow_rtc_with_boundary_smoothing: bool = False


@dataclasses.dataclass
class PolicyServerConfig:
    image_resolution: tuple[int, int] | None = (192, 320)
    needs_wrist_camera: bool = False
    n_external_cameras: int = 0
    needs_stereo_camera: bool = False
    needs_session_id: bool = True
    action_space: str = "joint_position"


def _parse_args() -> Args:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="FastWAM .pt weights checkpoint.")
    parser.add_argument("--dataset-stats", required=True, help="Matching FastWAM dataset_stats.json.")
    parser.add_argument("--task-config", default=Args.task_config)
    parser.add_argument("--host", default=Args.host)
    parser.add_argument("--port", type=int, default=Args.port)
    parser.add_argument("--device", default=Args.device)
    parser.add_argument("--mixed-precision", choices=["no", "fp16", "bf16"], default=Args.mixed_precision)
    parser.add_argument("--action-horizon", type=int, default=Args.action_horizon)
    parser.add_argument("--num-inference-steps", type=int, default=Args.num_inference_steps)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--rand-device", default=Args.rand_device)
    parser.add_argument("--tiled", action="store_true")
    parser.add_argument(
        "--warmup-prompt",
        default=None,
        help="Optional prompt to pre-encode and run once on zero obs before accepting clients.",
    )
    parser.add_argument(
        "--warmup-calls",
        type=int,
        default=Args.warmup_calls,
        help="Number of zero-observation warmup inferences to run before serving.",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--log-every", type=int, default=Args.log_every)
    parser.add_argument(
        "--smooth-boundary-steps",
        type=int,
        default=Args.smooth_boundary_steps,
        help="Blend this many first actions of a new chunk toward the previous chunk tail. 0 disables.",
    )
    parser.add_argument(
        "--smooth-boundary-dims",
        choices=["all", "hand", "token"],
        default=Args.smooth_boundary_dims,
        help="Action dimensions affected by --smooth-boundary-steps.",
    )
    parser.add_argument(
        "--dump-every",
        type=int,
        default=Args.dump_every,
        help="Write detailed per-chunk files every N chunks. 0 disables chunk directories.",
    )
    parser.add_argument(
        "--dump-images",
        action="store_true",
        help="Also write per-frame PNGs in chunk directories. Disabled by default to avoid serving stalls.",
    )
    parser.add_argument(
        "--dump-session-video",
        action="store_true",
        help="Write input_video.mp4 on reset/session change. Disabled by default to avoid long reset stalls.",
    )
    parser.add_argument(
        "--dump-video-fps",
        type=int,
        default=Args.dump_video_fps,
        help="FPS for saved input_video.mp4.",
    )
    parser.add_argument(
        "--enable-rtc",
        action="store_true",
        help="Enable experimental inference-only hard-prefix RTC.",
    )
    parser.add_argument("--rtc-prediction-horizon", type=int, default=Args.rtc_prediction_horizon)
    parser.add_argument("--rtc-min-exec-horizon", type=int, default=Args.rtc_min_exec_horizon)
    parser.add_argument("--rtc-delay-buffer-size", type=int, default=Args.rtc_delay_buffer_size)
    parser.add_argument("--rtc-init-delay", type=int, default=Args.rtc_init_delay)
    parser.add_argument("--rtc-max-delay", type=int, default=Args.rtc_max_delay)
    parser.add_argument("--rtc-control-hz", type=float, default=Args.rtc_control_hz)
    parser.add_argument("--rtc-num-inference-steps", type=int, default=Args.rtc_num_inference_steps)
    parser.add_argument("--rtc-reset-idle-sec", type=float, default=Args.rtc_reset_idle_sec)
    parser.add_argument(
        "--allow-rtc-with-boundary-smoothing",
        action="store_true",
        help="Allow experimental RTC and output boundary smoothing to both run. Disabled by default.",
    )
    ns = parser.parse_args()
    return Args(**vars(ns))


def _format_prompt(prompt: str) -> str:
    prompt = str(prompt or "").strip()
    prefix = DEFAULT_PROMPT.split("{task}", 1)[0]
    if prompt.startswith(prefix):
        return prompt
    return DEFAULT_PROMPT.format(task=prompt)


def _as_numpy(obs: dict[str, Any], key: str) -> np.ndarray:
    if key not in obs:
        raise KeyError(f"Missing required observation key: {key}")
    return np.asarray(obs[key])


def _rgb_image_frames(obs: dict[str, Any]) -> np.ndarray:
    image = _as_numpy(obs, "observation/head")
    if image.ndim == 4:
        if image.shape[0] <= 0:
            raise ValueError("observation/head has zero frames")
        frames = image
    elif image.ndim == 3:
        frames = image[None, ...]
    else:
        raise ValueError(f"observation/head must be [H,W,3] or [T,H,W,3], got {image.shape}")
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"observation/head must be [H,W,3] or [T,H,W,3], got {image.shape}")
    if frames.dtype != np.uint8:
        frames = np.clip(frames, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(frames)


def _latest_rgb_image(obs: dict[str, Any]) -> np.ndarray:
    return np.ascontiguousarray(_rgb_image_frames(obs)[-1])


def _state_vector(obs: dict[str, Any]) -> np.ndarray:
    qpos = _as_numpy(obs, "observation/qpos").astype(np.float32).reshape(-1)
    hand = _as_numpy(obs, "observation/hand_joints").astype(np.float32).reshape(-1)
    if qpos.shape != (29,):
        raise ValueError(f"observation/qpos must have shape (29,), got {qpos.shape}")
    if hand.shape != (14,):
        raise ValueError(f"observation/hand_joints must have shape (14,), got {hand.shape}")
    state = np.concatenate([qpos, hand], axis=0)
    if state.shape != (STATE_DIM,):
        raise ValueError(f"state must have shape ({STATE_DIM},), got {state.shape}")
    return state


def _action_dim_slice(name: str) -> slice:
    if name == "all":
        return slice(0, ACTION_DIM)
    if name == "hand":
        return slice(0, 14)
    if name == "token":
        return slice(14, ACTION_DIM)
    raise ValueError(f"Unsupported smoothing dims: {name}")


def _fsq_quantize_token(action: np.ndarray) -> np.ndarray:
    quantized = np.asarray(action, dtype=np.float32).copy()
    token = np.clip(quantized[..., TOKEN_SLICE], FSQ_MIN, FSQ_MAX)
    quantized[..., TOKEN_SLICE] = np.clip(np.round(token / FSQ_STEP) * FSQ_STEP, FSQ_MIN, FSQ_MAX)
    return quantized


class FastWAMG1SonicPolicy:
    def __init__(self, args: Args) -> None:
        self.args = args
        # Reduce cold-start kernel selection overhead on the first real client request.
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.cfg = compose_cfg(args.task_config)
        model_dtype = mixed_precision_to_dtype(args.mixed_precision)
        self.model = instantiate(self.cfg.model, model_dtype=model_dtype, device=args.device)
        checkpoint = Path(args.checkpoint).expanduser()
        if checkpoint.is_dir():
            raise ValueError(f"FastWAM serving expects a .pt weights checkpoint, got directory: {checkpoint}")
        LOGGER.info("Loading FastWAM checkpoint: %s", checkpoint)
        self.model.load_checkpoint(str(checkpoint))
        self.model.eval()

        self.processor = instantiate(self.cfg.data.train.processor).eval()
        stats = load_dataset_stats_from_json(args.dataset_stats)
        self.processor.set_normalizer_from_stats(stats)
        if args.enable_rtc and bool(getattr(self.processor, "use_stepwise_action_norm", False)):
            raise ValueError(
                "Inference RTC requires global action normalization. "
                "Disable RTC or use a processor config with use_stepwise_action_norm=false."
            )

        image_h, image_w = self.cfg.data.train.video_size
        self.image_height = int(image_h)
        self.image_width = int(image_w)
        self._prompt_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._lock = threading.Lock()
        self._call_count = 0
        self._current_session_id: str | None = None
        self._session_start_time = time.time()
        self._last_action_chunk: np.ndarray | None = None
        self._last_boundary_raw_l2: float | None = None
        self._last_boundary_smoothed_l2: float | None = None
        self._last_boundary_cont_l2: float | None = None
        self._last_boundary_fsq_l2: float | None = None
        self._output_dir = None if args.output_dir is None else Path(args.output_dir).expanduser()
        if self._output_dir is not None:
            self._output_dir.mkdir(parents=True, exist_ok=True)
        self._rtc_prev_action_norm: np.ndarray | None = None
        self._rtc_delay_buffer: deque[int] = deque(
            [int(args.rtc_init_delay)],
            maxlen=max(1, int(args.rtc_delay_buffer_size)),
        )
        self._rtc_prompt: str | None = None
        self._rtc_last_request_time: float | None = None
        self._rtc_reset_reason: str | None = None
        self._last_rtc_info: dict[str, Any] = {}

        # Per-chunk dump state (mirrors dreamzero g1_sonic_server.py).
        self._session_dir: Path | None = None
        self._chunk_idx: int = 0
        self._input_frames_per_chunk: list[np.ndarray] = []
        self._actions_per_chunk: list[np.ndarray] = []
        LOGGER.info(
            "Ready: image=%dx%d action_horizon=%d action_dim=%d device=%s",
            self.image_width,
            self.image_height,
            args.action_horizon,
            ACTION_DIM,
            args.device,
        )
        if args.enable_rtc:
            LOGGER.info(
                "Experimental RTC enabled: H=%d return_horizon=%d s_min=%d d_init=%d max_delay=%d buffer=%d steps=%d",
                args.rtc_prediction_horizon,
                args.action_horizon,
                args.rtc_min_exec_horizon,
                args.rtc_init_delay,
                args.rtc_max_delay,
                args.rtc_delay_buffer_size,
                args.rtc_num_inference_steps,
            )
        if args.smooth_boundary_steps > 0:
            LOGGER.info(
                "Chunk boundary smoothing enabled: first %d steps, dims=%s",
                args.smooth_boundary_steps,
                args.smooth_boundary_dims,
            )
        if args.warmup_prompt:
            self._warmup(args.warmup_prompt)

    def _warmup(self, prompt: str) -> None:
        LOGGER.info("Running warmup inference for prompt: %r", prompt)
        obs = {
            "observation/head": np.zeros((self.image_height, self.image_width, 3), dtype=np.uint8),
            "observation/qpos": np.zeros(29, dtype=np.float32),
            "observation/hand_joints": np.zeros(14, dtype=np.float32),
            "prompt": prompt,
            "session_id": "warmup",
        }
        # Run multiple warmup iterations so cuDNN/TF32 kernel selection and the
        # diffusion scheduler buffers are fully primed before the first real call.
        n_warmup = max(0, int(self.args.warmup_calls))
        if n_warmup == 0:
            self._context_for_prompt(prompt)
            return
        output_dir = self._output_dir
        self._output_dir = None
        try:
            for i in range(n_warmup):
                t0 = time.perf_counter()
                self.infer(obs)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                LOGGER.info("Warmup %d/%d finished in %.3fs", i + 1, n_warmup, time.perf_counter() - t0)
        finally:
            self._output_dir = output_dir
            self.reset({"session_id": "warmup"})

    def reset(self, reset_info: dict[str, Any] | None = None) -> None:
        reset_info = reset_info or {}
        LOGGER.info("Reset requested: %s", reset_info)
        try:
            self._save_session_videos()
        except Exception as e:
            LOGGER.warning("Session video save failed on reset: %s", e)
        self._session_dir = None
        self._chunk_idx = 0
        self._input_frames_per_chunk = []
        self._actions_per_chunk = []
        self._current_session_id = None
        self._session_start_time = time.time()
        self._last_action_chunk = None
        self._last_boundary_raw_l2 = None
        self._last_boundary_smoothed_l2 = None
        self._last_boundary_cont_l2 = None
        self._last_boundary_fsq_l2 = None
        self._reset_rtc_state("reset")

    def _reset_rtc_state(self, reason: str) -> None:
        self._rtc_prev_action_norm = None
        self._rtc_delay_buffer = deque(
            [int(self.args.rtc_init_delay)],
            maxlen=max(1, int(self.args.rtc_delay_buffer_size)),
        )
        self._rtc_prompt = None
        self._rtc_last_request_time = None
        self._rtc_reset_reason = reason
        self._last_rtc_info = {}
        if self.args.enable_rtc:
            LOGGER.info("RTC state reset: %s", reason)

    def _context_for_prompt(self, prompt: str) -> tuple[str, torch.Tensor, torch.Tensor]:
        full_prompt = _format_prompt(prompt)
        cached = self._prompt_cache.get(full_prompt)
        if cached is None:
            LOGGER.info("Encoding new prompt: %r", full_prompt)
            with torch.inference_mode():
                context, context_mask = self.model.encode_prompt(full_prompt)
            cached = (context.detach(), context_mask.detach())
            self._prompt_cache[full_prompt] = cached
        context, context_mask = cached
        return full_prompt, context, context_mask

    # ---- per-chunk dump helpers (mirrors dreamzero g1_sonic_server.py) ----

    def _start_session_dir(self, session_id: str | None) -> None:
        if self._output_dir is None:
            return
        ts = datetime.datetime.now().strftime("%m_%d_%H_%M_%S")
        short = (str(session_id)[:8] if session_id else "nosession")
        short = re.sub(r"[^A-Za-z0-9_.-]+", "_", short)
        self._session_dir = self._output_dir / f"session_{ts}_{short}"
        self._session_dir.mkdir(parents=True, exist_ok=True)
        self._chunk_idx = 0
        self._input_frames_per_chunk = []
        self._actions_per_chunk = []
        LOGGER.info("Session log dir: %s", self._session_dir)

    def _build_converted_obs(
        self, image_or_frames: np.ndarray, state: np.ndarray, prompt: str
    ) -> dict[str, Any]:
        """Pack the post-validation observation into a dreamzero-style dict for dumping."""
        frames = np.asarray(image_or_frames)
        if frames.ndim == 3:
            frames = frames[None, ...]
        if frames.ndim != 4 or frames.shape[-1] != 3:
            raise ValueError(f"Dump video.head must be [T,H,W,3], got {frames.shape}")
        return {
            "video.head": np.ascontiguousarray(frames),          # (T, H, W, 3) uint8
            "state.qpos": state[:29].reshape(1, -1).astype(np.float64),
            "state.hand_joints": state[29:].reshape(1, -1).astype(np.float64),
            "annotation.task": prompt,
        }

    def _smooth_action_boundary(self, action: np.ndarray) -> np.ndarray:
        self._last_boundary_raw_l2 = None
        self._last_boundary_smoothed_l2 = None
        steps = max(0, int(self.args.smooth_boundary_steps))
        if steps == 0 or self._last_action_chunk is None:
            return action
        steps = min(steps, action.shape[0])
        if steps <= 0:
            return action

        dim_slice = _action_dim_slice(self.args.smooth_boundary_dims)
        prev_tail = self._last_action_chunk[-1]
        raw_jump = action[0, dim_slice] - prev_tail[dim_slice]
        smoothed = action.copy()
        weights = np.linspace(1.0 / (steps + 1), steps / (steps + 1), steps, dtype=np.float32)
        smoothed[:steps, dim_slice] = (
            (1.0 - weights[:, None]) * prev_tail[None, dim_slice]
            + weights[:, None] * action[:steps, dim_slice]
        )
        smooth_jump = smoothed[0, dim_slice] - prev_tail[dim_slice]
        self._last_boundary_raw_l2 = float(np.linalg.norm(raw_jump))
        self._last_boundary_smoothed_l2 = float(np.linalg.norm(smooth_jump))
        LOGGER.info(
            "boundary smooth chunk=%d steps=%d dims=%s jump_l2=%.4f->%.4f",
            self._chunk_idx,
            steps,
            self.args.smooth_boundary_dims,
            self._last_boundary_raw_l2,
            self._last_boundary_smoothed_l2,
        )
        return smoothed

    def _record_boundary_metrics(self, action: np.ndarray) -> None:
        self._last_boundary_cont_l2 = None
        self._last_boundary_fsq_l2 = None
        if self._last_action_chunk is None or action.shape[0] == 0:
            return
        prev_tail = self._last_action_chunk[-1]
        curr_head = action[0]
        self._last_boundary_cont_l2 = float(np.linalg.norm(curr_head - prev_tail))
        prev_fsq = _fsq_quantize_token(prev_tail)
        curr_fsq = _fsq_quantize_token(curr_head)
        self._last_boundary_fsq_l2 = float(np.linalg.norm(curr_fsq - prev_fsq))

    def _append_rtc_delay(self, delay_steps: int | None) -> None:
        if delay_steps is None:
            return
        delay_steps = int(delay_steps)
        if delay_steps <= 0:
            return
        delay_steps = min(delay_steps, int(self.args.rtc_max_delay))
        self._rtc_delay_buffer.append(delay_steps)

    def _rtc_exec_steps_from_obs(self, obs: dict[str, Any]) -> int:
        if "rtc_exec_steps" in obs:
            exec_steps = int(obs["rtc_exec_steps"])
        elif obs.get("rtc_prefetch", False):
            exec_steps = int(self.args.rtc_min_exec_horizon)
        else:
            exec_steps = int(self.args.action_horizon)
        if exec_steps <= 0 or exec_steps > int(self.args.rtc_prediction_horizon):
            raise ValueError(
                f"rtc_exec_steps must be in [1, {self.args.rtc_prediction_horizon}], got {exec_steps}"
            )
        return exec_steps

    def _build_rtc_prev_actions(self, exec_steps: int) -> torch.Tensor:
        if self._rtc_prev_action_norm is None:
            raise RuntimeError("RTC previous action state is not initialized.")
        prev = np.asarray(self._rtc_prev_action_norm, dtype=np.float32)
        expected = (int(self.args.rtc_prediction_horizon), ACTION_DIM)
        if prev.shape != expected:
            self._reset_rtc_state("prev_action_shape_mismatch")
            raise ValueError(f"RTC previous action shape must be {expected}, got {prev.shape}")
        tail = prev[exec_steps:]
        zeros = np.zeros((exec_steps, ACTION_DIM), dtype=np.float32)
        stitched = np.concatenate([tail, zeros], axis=0)
        if stitched.shape != expected:
            raise ValueError(f"RTC stitched previous action shape must be {expected}, got {stitched.shape}")
        return torch.from_numpy(stitched).unsqueeze(0)

    def _dump_chunk(self, converted_obs: dict, action: np.ndarray) -> None:
        if self._session_dir is None:
            return
        input_frames = converted_obs.get("video.head")
        if input_frames is not None:
            input_frames = np.asarray(input_frames)
            if self.args.dump_session_video:
                self._input_frames_per_chunk.append(input_frames.copy())

        action_arr = np.asarray(action)
        self._actions_per_chunk.append(action_arr.copy())

        dump_every = int(self.args.dump_every)
        if dump_every <= 0 or self._chunk_idx % dump_every != 0:
            self._chunk_idx += 1
            return

        chunk_dir = self._session_dir / f"chunk_{self._chunk_idx:06d}"
        chunk_dir.mkdir(parents=True, exist_ok=True)

        # Input frames (what the model saw this chunk)
        if input_frames is not None:
            np.save(chunk_dir / "input_images.npy", input_frames)
            if self.args.dump_images:
                for t, img in enumerate(input_frames):
                    try:
                        imageio.imwrite(chunk_dir / f"input_{t:02d}.png", img)
                    except Exception as e:
                        LOGGER.warning("Chunk %d input png save failed: %s", self._chunk_idx, e)

        # Instruction
        task = converted_obs.get("annotation.task", "")
        with (chunk_dir / "instruction.txt").open("w") as f:
            f.write(str(task))

        # State
        state_data = {}
        for key in ("state.qpos", "state.hand_joints"):
            val = converted_obs.get(key)
            if val is not None:
                state_data[key.replace(".", "_")] = np.asarray(val)
        if state_data:
            np.savez(chunk_dir / "state.npz", **state_data)

        np.save(chunk_dir / "action.npy", action_arr)

        self._chunk_idx += 1

    def _save_session_videos(self) -> None:
        if self._session_dir is None:
            return
        if self._actions_per_chunk:
            try:
                all_actions = np.concatenate(self._actions_per_chunk, axis=0)
                np.save(self._session_dir / "actions.npy", all_actions)
            except Exception as e:
                LOGGER.warning("Session actions save failed: %s", e)
        if self.args.dump_session_video and self._input_frames_per_chunk:
            try:
                all_in = np.concatenate(self._input_frames_per_chunk, axis=0)
                imageio.mimsave(
                    self._session_dir / "input_video.mp4",
                    list(all_in), fps=max(1, int(self.args.dump_video_fps)), codec="libx264",
                )
            except Exception as e:
                LOGGER.warning("Session input video save failed: %s", e)

    def _append_timing_log(
        self,
        session_id: str | None,
        prompt: str,
        image_shape: tuple[int, ...],
        action: np.ndarray,
        elapsed: float,
    ) -> None:
        if self._session_dir is None:
            return
        summary = {
            "call_index": self._call_count,
            "chunk_index": self._chunk_idx - 1,  # _dump_chunk has just incremented it
            "session_id": session_id,
            "prompt": prompt,
            "image_shape": list(image_shape),
            "action_shape": list(action.shape),
            "action_min": float(action.min()),
            "action_max": float(action.max()),
            "elapsed_s": float(elapsed),
            "timestamp": time.time(),
        }
        if self._last_boundary_raw_l2 is not None:
            summary["boundary_raw_l2"] = self._last_boundary_raw_l2
            summary["boundary_smoothed_l2"] = self._last_boundary_smoothed_l2
        if self._last_boundary_cont_l2 is not None:
            summary["boundary_cont_l2"] = self._last_boundary_cont_l2
        if self._last_boundary_fsq_l2 is not None:
            summary["boundary_fsq_l2"] = self._last_boundary_fsq_l2
        if self.args.enable_rtc:
            summary.update(self._last_rtc_info)
        with (self._session_dir / "requests.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary, ensure_ascii=True) + "\n")

    def infer(self, obs: dict[str, Any]) -> np.ndarray:
        with self._lock:
            session_id = obs.get("session_id")
            if session_id != self._current_session_id:
                LOGGER.info("Session changed: %r -> %r", self._current_session_id, session_id)
                # Flush previous session to disk before opening a new dir.
                if self._current_session_id is not None:
                    try:
                        self._save_session_videos()
                    except Exception as e:
                        LOGGER.warning("Session video save failed on session change: %s", e)
                self._current_session_id = None if session_id is None else str(session_id)
                self._session_start_time = time.time()
                self._session_dir = None
                self._chunk_idx = 0
                self._input_frames_per_chunk = []
                self._actions_per_chunk = []
                self._last_action_chunk = None
                self._last_boundary_raw_l2 = None
                self._last_boundary_smoothed_l2 = None
                self._last_boundary_cont_l2 = None
                self._last_boundary_fsq_l2 = None
                self._reset_rtc_state("session_change")

            if self._session_dir is None:
                self._start_session_dir(session_id)

            t0 = time.perf_counter()
            prompt = str(obs.get("prompt", ""))
            full_prompt, context, context_mask = self._context_for_prompt(prompt)
            now = time.time()
            if self.args.enable_rtc:
                if self._rtc_prompt is not None and self._rtc_prompt != full_prompt:
                    self._reset_rtc_state("prompt_change")
                if (
                    self._rtc_last_request_time is not None
                    and float(self.args.rtc_reset_idle_sec) > 0
                    and now - self._rtc_last_request_time > float(self.args.rtc_reset_idle_sec)
                ):
                    self._reset_rtc_state("idle_timeout")
                self._rtc_prompt = full_prompt
                self._rtc_last_request_time = now
                client_delay = obs.get("rtc_client_elapsed_ticks")
                if client_delay is not None:
                    self._append_rtc_delay(int(round(float(client_delay))))

            image_frames = _rgb_image_frames(obs)
            image = image_frames[-1]
            state = _state_vector(obs)

            input_image = image_to_model_tensor(
                image,
                self.model,
                width=self.image_width,
                height=self.image_height,
            )
            proprio = normalize_state(self.processor, state)

            rtc_enabled = bool(self.args.enable_rtc)
            rtc_exec_steps = None
            rtc_prefix_steps = 0
            rtc_active = False
            rtc_prev_actions = None
            rtc_reset_reason = self._rtc_reset_reason
            infer_horizon = int(self.args.action_horizon)
            infer_steps = int(self.args.num_inference_steps)

            if rtc_enabled:
                infer_horizon = int(self.args.rtc_prediction_horizon)
                infer_steps = int(self.args.rtc_num_inference_steps)
                rtc_exec_steps = self._rtc_exec_steps_from_obs(obs)
                max_prefix = max(0, infer_horizon - rtc_exec_steps)
                rtc_prefix_steps = min(
                    max(int(v) for v in self._rtc_delay_buffer),
                    int(self.args.rtc_max_delay),
                    max_prefix,
                )
                rtc_active = self._rtc_prev_action_norm is not None and rtc_prefix_steps > 0
                if rtc_active:
                    rtc_prev_actions = self._build_rtc_prev_actions(rtc_exec_steps)
                self._last_rtc_info = {
                    "rtc_enabled": True,
                    "rtc_active": bool(rtc_active),
                    "rtc_prediction_horizon": infer_horizon,
                    "rtc_return_horizon": int(self.args.action_horizon),
                    "rtc_exec_steps": int(rtc_exec_steps),
                    "rtc_prefix_steps": int(rtc_prefix_steps if rtc_active else 0),
                    "rtc_delay_buffer": list(int(v) for v in self._rtc_delay_buffer),
                    "rtc_reset_reason": rtc_reset_reason,
                    "rtc_prefetch": bool(obs.get("rtc_prefetch", False)),
                    "rtc_request_step": None if obs.get("rtc_request_step") is None else int(obs["rtc_request_step"]),
                    "rtc_client_elapsed_ticks": None if client_delay is None else int(round(float(client_delay))),
                }
                self._rtc_reset_reason = None
            else:
                self._last_rtc_info = {"rtc_enabled": False}

            with torch.inference_mode():
                pred = self.model.infer_action(
                    prompt=None,
                    input_image=input_image,
                    action_horizon=infer_horizon,
                    proprio=proprio,
                    context=context,
                    context_mask=context_mask,
                    num_inference_steps=infer_steps,
                    seed=self.args.seed,
                    rand_device=self.args.rand_device,
                    tiled=self.args.tiled,
                    rtc_prev_actions=rtc_prev_actions,
                    rtc_prefix_steps=rtc_prefix_steps if rtc_active else 0,
                )
            action_norm = pred["action"].detach().to(device="cpu", dtype=torch.float32)
            if rtc_enabled:
                expected_norm_shape = (infer_horizon, ACTION_DIM)
                if tuple(action_norm.shape) != expected_norm_shape:
                    self._reset_rtc_state("model_action_shape_mismatch")
                    raise ValueError(
                        f"Expected RTC normalized action shape {expected_norm_shape}, got {tuple(action_norm.shape)}"
                    )
                self._rtc_prev_action_norm = action_norm.numpy().astype(np.float32, copy=True)
                action_for_return = action_norm[: self.args.action_horizon]
            else:
                action_for_return = action_norm
            action = denormalize_action(self.processor, action_for_return).astype(np.float32, copy=False)
            if action.shape != (self.args.action_horizon, ACTION_DIM):
                if rtc_enabled:
                    self._reset_rtc_state("return_action_shape_mismatch")
                raise ValueError(
                    f"Expected action shape ({self.args.action_horizon}, {ACTION_DIM}), got {action.shape}"
                )
            action = self._smooth_action_boundary(action)
            if not np.isfinite(action).all():
                if rtc_enabled:
                    self._reset_rtc_state("nonfinite_action")
                raise FloatingPointError("FastWAM action contains non-finite values")
            self._record_boundary_metrics(action)
            self._last_action_chunk = action.copy()

            self._call_count += 1
            elapsed = time.perf_counter() - t0
            if rtc_enabled:
                if client_delay is None:
                    estimated_delay = int(np.ceil(elapsed * float(self.args.rtc_control_hz)))
                    self._last_rtc_info["rtc_estimated_delay_ticks"] = estimated_delay
                self._last_rtc_info["rtc_delay_buffer"] = list(int(v) for v in self._rtc_delay_buffer)
            if self._call_count % max(1, self.args.log_every) == 0:
                LOGGER.info(
                    "infer call=%d session=%r image=%s action=%s range=[%.4f, %.4f] elapsed=%.3fs rtc=%s",
                    self._call_count,
                    session_id,
                    tuple(image.shape),
                    tuple(action.shape),
                    float(action.min()),
                    float(action.max()),
                    elapsed,
                    self._last_rtc_info.get("rtc_active", False),
                )

            try:
                converted_obs = self._build_converted_obs(image_frames, state, full_prompt)
                self._dump_chunk(converted_obs, action)
            except Exception as e:
                LOGGER.warning("Chunk dump failed: %s", e)
            self._append_timing_log(session_id, full_prompt, tuple(image.shape), action, elapsed)
            return action


class WebsocketPolicyServer:
    def __init__(
        self,
        policy: FastWAMG1SonicPolicy,
        host: str,
        port: int,
        server_config: PolicyServerConfig,
    ) -> None:
        self.policy = policy
        self.host = host
        self.port = int(port)
        self.server_config = server_config

    async def run(self) -> None:
        LOGGER.info("Serving FastWAM G1 SONIC policy on ws://%s:%d", self.host, self.port)
        async with _server.serve(
            self._handler,
            self.host,
            self.port,
            compression=None,
            max_size=None,
            process_request=_health_check,
        ) as server:
            await server.serve_forever()

    async def _handler(self, websocket: _server.ServerConnection) -> None:
        LOGGER.info("Connection opened: %s", websocket.remote_address)
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(dataclasses.asdict(self.server_config)))
        while True:
            try:
                obs = msgpack_numpy.unpackb(await websocket.recv())
                endpoint = obs.pop("endpoint", "infer")
                if endpoint == "reset":
                    self.policy.reset(obs)
                    await websocket.send("reset successful")
                    continue
                if endpoint != "infer":
                    raise ValueError(f"Unsupported endpoint: {endpoint}")
                action = self.policy.infer(obs)
                await websocket.send(packer.pack(action))
            except websockets.ConnectionClosed:
                LOGGER.info("Connection closed: %s", websocket.remote_address)
                break
            except Exception:
                tb = traceback.format_exc()
                LOGGER.error("Inference server error:\n%s", tb)
                await websocket.send(tb)
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise


def _health_check(connection: _server.ServerConnection, request: _server.Request) -> _server.Response | None:
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    args = _parse_args()
    if args.action_horizon != ACTION_HORIZON:
        LOGGER.warning("Serving with non-default action horizon: %d", args.action_horizon)
    if args.action_horizon <= 0:
        raise ValueError("--action-horizon must be positive")
    if args.warmup_calls < 0:
        raise ValueError("--warmup-calls must be non-negative")
    if args.smooth_boundary_steps < 0:
        raise ValueError("--smooth-boundary-steps must be non-negative")
    if args.dump_video_fps <= 0:
        raise ValueError("--dump-video-fps must be positive")
    if args.enable_rtc:
        if args.smooth_boundary_steps > 0 and not args.allow_rtc_with_boundary_smoothing:
            raise ValueError(
                "RTC and boundary smoothing both rewrite chunk boundaries. "
                "Set --smooth-boundary-steps 0, or pass --allow-rtc-with-boundary-smoothing explicitly."
            )
        if args.rtc_prediction_horizon <= args.action_horizon:
            raise ValueError("--rtc-prediction-horizon must be larger than --action-horizon")
        if args.rtc_min_exec_horizon <= 0 or args.rtc_min_exec_horizon >= args.rtc_prediction_horizon:
            raise ValueError("--rtc-min-exec-horizon must be in [1, rtc_prediction_horizon)")
        if args.rtc_delay_buffer_size <= 0:
            raise ValueError("--rtc-delay-buffer-size must be positive")
        if args.rtc_init_delay <= 0:
            raise ValueError("--rtc-init-delay must be positive")
        if args.rtc_max_delay <= 0:
            raise ValueError("--rtc-max-delay must be positive")
        if args.rtc_init_delay > args.rtc_max_delay:
            raise ValueError("--rtc-init-delay must be <= --rtc-max-delay")
        if args.rtc_control_hz <= 0:
            raise ValueError("--rtc-control-hz must be positive")
        if args.rtc_num_inference_steps <= 0:
            raise ValueError("--rtc-num-inference-steps must be positive")
        if args.rtc_reset_idle_sec < 0:
            raise ValueError("--rtc-reset-idle-sec must be non-negative")
    policy = FastWAMG1SonicPolicy(args)
    config = PolicyServerConfig(image_resolution=(policy.image_height, policy.image_width))
    server = WebsocketPolicyServer(policy=policy, host=args.host, port=args.port, server_config=config)
    try:
        asyncio.run(server.run())
    except KeyboardInterrupt:
        LOGGER.info("KeyboardInterrupt received, flushing session videos...")
    finally:
        try:
            policy.reset({"reason": "server_exit"})
        except Exception as e:
            LOGGER.warning("Flush on exit failed: %s", e)


if __name__ == "__main__":
    main()
