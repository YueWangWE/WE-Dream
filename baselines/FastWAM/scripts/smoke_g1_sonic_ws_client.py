#!/usr/bin/env python3
"""Synthetic websocket smoke test for FastWAM G1 SONIC serving."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
from openpi_client import msgpack_numpy
import websockets.sync.client


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--prompt", default="pick up the object and place it")
    parser.add_argument("--session-id", default="fastwam-smoke")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--expected-horizon", type=int, default=24)
    parser.add_argument("--expected-dim", type=int, default=78)
    parser.add_argument("--timeout", type=float, default=600.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    uri = f"ws://{args.host}:{args.port}"
    packer = msgpack_numpy.Packer()
    obs = {
        "endpoint": "infer",
        "observation/head": np.zeros((args.height, args.width, 3), dtype=np.uint8),
        "observation/qpos": np.zeros(29, dtype=np.float32),
        "observation/hand_joints": np.zeros(14, dtype=np.float32),
        "prompt": args.prompt,
        "session_id": args.session_id,
    }
    t0 = time.perf_counter()
    with websockets.sync.client.connect(
        uri,
        compression=None,
        max_size=None,
        ping_interval=60,
        ping_timeout=args.timeout,
        close_timeout=10,
    ) as conn:
        metadata = msgpack_numpy.unpackb(conn.recv())
        conn.send(packer.pack(obs))
        response = conn.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Server returned error string:\n{response}")
        action = msgpack_numpy.unpackb(response)
        conn.send(packer.pack({"endpoint": "reset", "session_id": args.session_id}))
        reset_response = conn.recv()

    elapsed = time.perf_counter() - t0
    action = np.asarray(action)
    expected_shape = (args.expected_horizon, args.expected_dim)
    if action.shape != expected_shape:
        raise AssertionError(f"Expected action shape {expected_shape}, got {action.shape}")
    if not np.issubdtype(action.dtype, np.floating):
        raise AssertionError(f"Expected floating action dtype, got {action.dtype}")
    if not np.isfinite(action).all():
        raise AssertionError("Action contains non-finite values")

    print(
        json.dumps(
            {
                "ok": True,
                "uri": uri,
                "metadata": metadata,
                "action_shape": list(action.shape),
                "action_dtype": str(action.dtype),
                "action_min": float(action.min()),
                "action_max": float(action.max()),
                "elapsed_s": elapsed,
                "reset_response": reset_response,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
