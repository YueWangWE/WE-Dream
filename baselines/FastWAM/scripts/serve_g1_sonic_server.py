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
import dataclasses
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
    output_dir: str | None = None
    log_every: int = 1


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
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--log-every", type=int, default=Args.log_every)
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


def _latest_rgb_image(obs: dict[str, Any]) -> np.ndarray:
    image = _as_numpy(obs, "observation/head")
    if image.ndim == 4:
        if image.shape[0] <= 0:
            raise ValueError("observation/head has zero frames")
        image = image[-1]
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"observation/head must be [H,W,3] or [T,H,W,3], got {image.shape}")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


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


class FastWAMG1SonicPolicy:
    def __init__(self, args: Args) -> None:
        self.args = args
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

        image_h, image_w = self.cfg.data.train.video_size
        self.image_height = int(image_h)
        self.image_width = int(image_w)
        self._prompt_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._lock = threading.Lock()
        self._call_count = 0
        self._current_session_id: str | None = None
        self._session_start_time = time.time()
        self._output_dir = None if args.output_dir is None else Path(args.output_dir).expanduser()
        if self._output_dir is not None:
            self._output_dir.mkdir(parents=True, exist_ok=True)
        LOGGER.info(
            "Ready: image=%dx%d action_horizon=%d action_dim=%d device=%s",
            self.image_width,
            self.image_height,
            args.action_horizon,
            ACTION_DIM,
            args.device,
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
        t0 = time.perf_counter()
        self.infer(obs)
        LOGGER.info("Warmup finished in %.3fs", time.perf_counter() - t0)
        self.reset({"session_id": "warmup"})

    def reset(self, reset_info: dict[str, Any] | None = None) -> None:
        reset_info = reset_info or {}
        LOGGER.info("Reset requested: %s", reset_info)
        self._current_session_id = None
        self._session_start_time = time.time()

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

    def _save_call_summary(
        self,
        session_id: str | None,
        prompt: str,
        obs: dict[str, Any],
        action: np.ndarray,
        elapsed: float,
    ) -> None:
        if self._output_dir is None:
            return
        safe_session = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(session_id or "nosession"))
        session_dir = self._output_dir / safe_session
        session_dir.mkdir(parents=True, exist_ok=True)
        call_idx = self._call_count
        np.save(session_dir / f"action_{call_idx:06d}.npy", action)
        image = np.asarray(obs.get("observation/head"))
        summary = {
            "call_index": call_idx,
            "session_id": session_id,
            "prompt": prompt,
            "image_shape": list(image.shape) if image.size else None,
            "action_shape": list(action.shape),
            "action_min": float(action.min()),
            "action_max": float(action.max()),
            "elapsed_s": float(elapsed),
            "timestamp": time.time(),
        }
        with (session_dir / "requests.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary, ensure_ascii=True) + "\n")

    def infer(self, obs: dict[str, Any]) -> np.ndarray:
        with self._lock:
            session_id = obs.get("session_id")
            if session_id != self._current_session_id:
                LOGGER.info("Session changed: %r -> %r", self._current_session_id, session_id)
                self._current_session_id = None if session_id is None else str(session_id)
                self._session_start_time = time.time()

            t0 = time.perf_counter()
            prompt = str(obs.get("prompt", ""))
            full_prompt, context, context_mask = self._context_for_prompt(prompt)
            image = _latest_rgb_image(obs)
            state = _state_vector(obs)

            input_image = image_to_model_tensor(
                image,
                self.model,
                width=self.image_width,
                height=self.image_height,
            )
            proprio = normalize_state(self.processor, state)

            with torch.inference_mode():
                pred = self.model.infer_action(
                    prompt=None,
                    input_image=input_image,
                    action_horizon=self.args.action_horizon,
                    proprio=proprio,
                    context=context,
                    context_mask=context_mask,
                    num_inference_steps=self.args.num_inference_steps,
                    seed=self.args.seed,
                    rand_device=self.args.rand_device,
                    tiled=self.args.tiled,
                )
            action = denormalize_action(self.processor, pred["action"]).astype(np.float32, copy=False)
            if action.shape != (self.args.action_horizon, ACTION_DIM):
                raise ValueError(
                    f"Expected action shape ({self.args.action_horizon}, {ACTION_DIM}), got {action.shape}"
                )
            if not np.isfinite(action).all():
                raise FloatingPointError("FastWAM action contains non-finite values")

            self._call_count += 1
            elapsed = time.perf_counter() - t0
            if self._call_count % max(1, self.args.log_every) == 0:
                LOGGER.info(
                    "infer call=%d session=%r image=%s action=%s range=[%.4f, %.4f] elapsed=%.3fs",
                    self._call_count,
                    session_id,
                    tuple(image.shape),
                    tuple(action.shape),
                    float(action.min()),
                    float(action.max()),
                    elapsed,
                )
            self._save_call_summary(session_id, full_prompt, obs, action, elapsed)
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
    policy = FastWAMG1SonicPolicy(args)
    config = PolicyServerConfig(image_resolution=(policy.image_height, policy.image_width))
    server = WebsocketPolicyServer(policy=policy, host=args.host, port=args.port, server_config=config)
    asyncio.run(server.run())


if __name__ == "__main__":
    main()
