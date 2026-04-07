#!/usr/bin/env python3
"""G1 online inference websocket server for real-world testing.

Protocol (msgpack payload dict):
  - infer:
      {
        "endpoint": "infer",
        "session_id": "...",
        "prompt": "...",
        "obs": {
          "video.head": uint8[T,H,W,3],
          "state.body_core": float64[1,31],
          "state.wuji_hand_left": float64[1,20],
          "state.wuji_hand_right": float64[1,20],
          "annotation.task": str
        }
      }
    response:
      {
        "ok": True,
        "chunk_id": int,
        "action_chunk": float32[H,75],
        "action_horizon": int,
        "pred_video_frames": int
      }

  - log_chunk:
      {
        "endpoint": "log_chunk",
        "session_id": "...",
        "chunk_id": int,
        "vision_frames": uint8[N,H,W,3],
        "executed_actions": float32[N,75]  # optional, fallback to chunk actions
      }

  - reset / end:
      {"endpoint": "reset"|"end", "session_id": "..."}
"""

from __future__ import annotations

import argparse
import asyncio
import http
import json
import os
import socket
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio
import numpy as np
import torch
import torch._dynamo
import torch.distributed as dist

torch._dynamo.config.recompile_limit = 800
# torch._dynamo.config.disable = True  # uncomment to skip torch.compile (slower but no compilation delay)
import websockets.asyncio.server as _server
import websockets.frames as _frames
from openpi_client import msgpack_numpy
from tianshou.data import Batch

from groot.vla.data.schema import EmbodimentTag
from groot.vla.model.n1_5.sim_policy import GrootSimPolicy


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _normalize_action_chunk(x) -> np.ndarray:
    arr = _to_numpy(x)
    if arr.ndim == 3:
        return arr[0]
    if arr.ndim == 2:
        return arr
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    return np.atleast_2d(arr)


def _decode_video_pred(policy: GrootSimPolicy, video_pred: torch.Tensor) -> np.ndarray:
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
    return ((frames.float() + 1.0) * 127.5).clamp(0, 255).to(torch.uint8).cpu().numpy()


def _overlay_top_right(frame_rgb: np.ndarray, text: str) -> np.ndarray:
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    label = text.strip() if text and text.strip() else "(empty instruction)"
    if len(label) > 90:
        label = label[:87] + "..."
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)
    x2 = frame_bgr.shape[1] - 8
    x1 = max(8, x2 - (tw + 12))
    y1 = 8
    y2 = 18 + th + baseline
    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 0, 0), -1)
    cv2.putText(frame_bgr, label, (x1 + 6, y1 + 6 + th), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def _health_check(connection: _server.ServerConnection, request: _server.Request) -> _server.Response | None:
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None


def _reset_policy_causal_state(policy: GrootSimPolicy) -> None:
    action_head = policy.trained_model.action_head
    action_head.current_start_frame = 0
    action_head.language = None


@dataclass
class PendingChunk:
    chunk_id: int
    prompt: str
    action_chunk: np.ndarray  # [H,75]
    pred_frames: np.ndarray  # [Tv,H,W,C]


class SessionRecorder:
    def __init__(self, root: Path, session_id: str, prompt: str, fps: int) -> None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.session_dir = root / f"{ts}_{session_id}"
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_dir = self.session_dir / "chunks"
        self.chunks_dir.mkdir(parents=True, exist_ok=True)
        self.prompt = prompt
        self.fps = int(fps)
        self.step_idx = 0
        self.actions: list[np.ndarray] = []
        self.steps_fp = open(self.session_dir / "steps.jsonl", "w", encoding="utf-8")
        self.realtime_writer: cv2.VideoWriter | None = None
        self.pred_writer: cv2.VideoWriter | None = None
        self.merged_writer: cv2.VideoWriter | None = None

    def _save_chunk_videos(self, pending: PendingChunk, vision_frames: np.ndarray, pred_frames: np.ndarray) -> None:
        """Save per-inference mini pred video for quick inspection."""
        pred_path = self.chunks_dir / f"chunk_{pending.chunk_id:06d}_pred.mp4"
        imageio.mimsave(str(pred_path), list(pred_frames), fps=self.fps, codec="libx264")

    def _ensure_writers(self, h: int, w: int) -> None:
        if self.realtime_writer is not None:
            return
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.realtime_writer = cv2.VideoWriter(str(self.session_dir / "realtime_vision.mp4"), fourcc, self.fps, (w, h))
        self.pred_writer = cv2.VideoWriter(str(self.session_dir / "pred_video.mp4"), fourcc, self.fps, (w, h))
        self.merged_writer = cv2.VideoWriter(str(self.session_dir / "merged_vision_pred.mp4"), fourcc, self.fps, (w * 2, h))
        if not self.realtime_writer.isOpened() or not self.pred_writer.isOpened() or not self.merged_writer.isOpened():
            raise RuntimeError("Failed to open video writers in session dir")

    def log_chunk(self, pending: PendingChunk, vision_frames: np.ndarray, executed_actions: np.ndarray | None) -> int:
        if vision_frames.ndim != 4:
            raise ValueError(f"vision_frames must be [N,H,W,C], got {vision_frames.shape}")
        n = int(vision_frames.shape[0])
        if n <= 0:
            return 0
        if executed_actions is None:
            exec_actions = pending.action_chunk
        else:
            exec_actions = _normalize_action_chunk(executed_actions)
        if exec_actions.shape[0] < n:
            pad = np.repeat(exec_actions[-1:, :], n - exec_actions.shape[0], axis=0)
            exec_actions = np.concatenate([exec_actions, pad], axis=0)

        pred_frames = pending.pred_frames
        tv = int(pred_frames.shape[0])
        h, w = int(vision_frames.shape[1]), int(vision_frames.shape[2])
        self._ensure_writers(h, w)
        self._save_chunk_videos(pending, vision_frames, pred_frames)

        written = 0
        for i in range(n):
            vision = np.asarray(vision_frames[i], dtype=np.uint8)
            pred_idx = min(tv - 1, int(np.floor(i * tv / max(1, n))))
            pred = np.asarray(pred_frames[pred_idx], dtype=np.uint8)
            if pred.shape[:2] != (h, w):
                pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)

            merged = np.concatenate([vision, pred], axis=1)
            merged = _overlay_top_right(merged, self.prompt)

            now_ms = int(time.time() * 1000)
            action = np.asarray(exec_actions[i], dtype=np.float32).reshape(-1)
            record = {
                "step_idx": self.step_idx,
                "timestamp_ms": now_ms,
                "chunk_id": pending.chunk_id,
                "chunk_step": i,
                "action": action.tolist(),
            }
            self.steps_fp.write(json.dumps(record, ensure_ascii=True) + "\n")

            self.actions.append(action)
            self.realtime_writer.write(cv2.cvtColor(vision, cv2.COLOR_RGB2BGR))
            self.pred_writer.write(cv2.cvtColor(pred, cv2.COLOR_RGB2BGR))
            self.merged_writer.write(cv2.cvtColor(merged, cv2.COLOR_RGB2BGR))
            self.step_idx += 1
            written += 1
        self.steps_fp.flush()
        return written

    def close(self) -> dict:
        if self.realtime_writer is not None:
            self.realtime_writer.release()
        if self.pred_writer is not None:
            self.pred_writer.release()
        if self.merged_writer is not None:
            self.merged_writer.release()
        self.steps_fp.close()

        actions_arr = np.stack(self.actions) if self.actions else np.zeros((0, 75), dtype=np.float32)
        np.savez_compressed(self.session_dir / "actions.npz", action=actions_arr)
        with open(self.session_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "prompt": self.prompt,
                    "fps": self.fps,
                    "num_steps": int(actions_arr.shape[0]),
                    "session_dir": str(self.session_dir),
                },
                f,
                indent=2,
            )
        return {"session_dir": str(self.session_dir), "num_steps": int(actions_arr.shape[0])}


class G1WsServer:
    def __init__(
        self,
        policy: GrootSimPolicy,
        host: str,
        port: int,
        output_root: Path,
        fps: int,
        heartbeat_sec: int,
    ) -> None:
        self.policy = policy
        self.host = host
        self.port = int(port)
        self.output_root = output_root
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.fps = int(fps)
        self.heartbeat_sec = max(1, int(heartbeat_sec))
        self.start_ts = time.time()
        self.last_request_ts = 0.0
        self.request_count = 0

    async def _heartbeat_loop(self) -> None:
        while True:
            uptime = int(time.time() - self.start_ts)
            idle_sec = time.time() - self.last_request_ts if self.last_request_ts > 0 else 1e9
            if idle_sec <= self.heartbeat_sec * 2:
                print(
                    f"[SERVER] alive | listen={self.host}:{self.port} "
                    f"| uptime={uptime}s | active | requests={self.request_count}"
                )
            else:
                print(
                    f"[SERVER] alive | listen={self.host}:{self.port} "
                    f"| uptime={uptime}s | waiting for client..."
                )
            await asyncio.sleep(self.heartbeat_sec)

    async def run(self) -> None:
        print(f"[SERVER] websocket listening on ws://{self.host}:{self.port}")
        heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        try:
            async with _server.serve(
                self._handler,
                self.host,
                self.port,
                compression=None,
                max_size=None,
                process_request=_health_check,
                ping_interval=None,
            ) as server:
                await server.serve_forever()
        finally:
            heartbeat_task.cancel()

    async def _handler(self, websocket: _server.ServerConnection) -> None:
        packer = msgpack_numpy.Packer()
        await websocket.send(
            packer.pack(
                {
                    "protocol": "g1_ws_v1",
                    "action_dim": 75,
                    "state_dim": 71,
                    "video_key": "video.head",
                    "server_fps": self.fps,
                }
            )
        )
        pending: dict[int, PendingChunk] = {}
        next_chunk_id = 0
        recorder: SessionRecorder | None = None
        active_session = None
        try:
            while True:
                data = await websocket.recv()
                msg = msgpack_numpy.unpackb(data)
                self.last_request_ts = time.time()
                self.request_count += 1
                endpoint = msg.get("endpoint", "")
                session_id = str(msg.get("session_id", "default"))
                prompt = str(msg.get("prompt", ""))

                if endpoint == "infer":
                    if recorder is None or active_session != session_id:
                        if recorder is not None:
                            recorder.close()
                        recorder = SessionRecorder(self.output_root, session_id=session_id, prompt=prompt, fps=self.fps)
                        active_session = session_id
                        pending.clear()
                        _reset_policy_causal_state(self.policy)

                    obs = msg["obs"]
                    t0 = time.time()
                    with torch.inference_mode():
                        result_batch, video_pred = self.policy.lazy_joint_forward_causal(Batch(obs=obs))
                    infer_s = time.time() - t0

                    act_body = _normalize_action_chunk(result_batch.act["action.body"])
                    act_left = _normalize_action_chunk(result_batch.act["action.wuji_hand_left"])
                    act_right = _normalize_action_chunk(result_batch.act["action.wuji_hand_right"])
                    H = min(act_body.shape[0], act_left.shape[0], act_right.shape[0])
                    action_chunk = np.concatenate([act_body[:H], act_left[:H], act_right[:H]], axis=-1).astype(np.float32)
                    pred_frames = _decode_video_pred(self.policy, video_pred)

                    chunk_id = next_chunk_id
                    next_chunk_id += 1
                    pending[chunk_id] = PendingChunk(
                        chunk_id=chunk_id,
                        prompt=prompt,
                        action_chunk=action_chunk,
                        pred_frames=pred_frames,
                    )
                    await websocket.send(
                        packer.pack(
                            {
                                "ok": True,
                                "chunk_id": chunk_id,
                                "action_chunk": action_chunk,
                                "action_horizon": int(action_chunk.shape[0]),
                                "pred_video_frames": int(pred_frames.shape[0]),
                                "infer_sec": float(infer_s),
                            }
                        )
                    )
                elif endpoint == "log_chunk":
                    if recorder is None:
                        await websocket.send(packer.pack({"ok": False, "error": "no active session"}))
                        continue
                    chunk_id = int(msg["chunk_id"])
                    if chunk_id not in pending:
                        await websocket.send(packer.pack({"ok": False, "error": f"unknown chunk_id={chunk_id}"}))
                        continue
                    vision_frames = np.asarray(msg["vision_frames"], dtype=np.uint8)
                    executed_actions = msg.get("executed_actions", None)
                    if executed_actions is not None:
                        executed_actions = np.asarray(executed_actions, dtype=np.float32)
                    written = recorder.log_chunk(pending[chunk_id], vision_frames, executed_actions)
                    del pending[chunk_id]
                    await websocket.send(packer.pack({"ok": True, "written_steps": int(written)}))
                elif endpoint in ("reset", "end"):
                    summary = {"ok": True, "session_id": session_id}
                    if recorder is not None:
                        summary.update(recorder.close())
                        recorder = None
                    pending.clear()
                    _reset_policy_causal_state(self.policy)
                    await websocket.send(packer.pack(summary))
                else:
                    await websocket.send(packer.pack({"ok": False, "error": f"unknown endpoint={endpoint}"}))
        except Exception:
            tb = traceback.format_exc()
            await websocket.send(tb)
            await websocket.close(
                code=_frames.CloseCode.INTERNAL_ERROR,
                reason="Internal server error. Traceback included in previous frame.",
            )
            raise
        finally:
            if recorder is not None:
                recorder.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="G1 DreamZero websocket inference server")
    p.add_argument("--model_path", required=True, help="Path to checkpoint directory")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output_root", default="./results_g1_real_world")
    p.add_argument("--video_fps", type=int, default=30)
    p.add_argument("--master_port", type=int, default=0, help="torch.distributed master port (0 means auto-pick)")
    p.add_argument("--heartbeat_sec", type=int, default=5, help="Server heartbeat print interval in seconds")
    return p.parse_args()


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> None:
    args = parse_args()
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "localhost")
        if args.master_port > 0:
            os.environ["MASTER_PORT"] = str(args.master_port)
        else:
            os.environ["MASTER_PORT"] = str(_pick_free_port())
        dist.init_process_group(backend="gloo", world_size=1, rank=0)
    policy = GrootSimPolicy(
        embodiment_tag=EmbodimentTag.G1_HEAD_SINGLE,
        model_path=args.model_path,
        device=args.device,
    )
    _reset_policy_causal_state(policy)
    server = G1WsServer(
        policy=policy,
        host=args.host,
        port=args.port,
        output_root=Path(args.output_root),
        fps=args.video_fps,
        heartbeat_sec=args.heartbeat_sec,
    )
    asyncio.run(server.run())


if __name__ == "__main__":
    main()
