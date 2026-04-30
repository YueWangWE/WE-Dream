#!/usr/bin/env python3
"""Analyze G1 SONIC action chunk smoothness without robot hardware."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


ACTION_HORIZON = 24
ACTION_DIM = 78
HAND_DIM = 14
FSQ_MIN = -0.625
FSQ_MAX = 0.625
FSQ_STEP = 0.0625


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--pred-chunks", required=True, help="Path to pred_chunks.npy with shape [N, 24, 78].")
    parser.add_argument("--gt-chunks", default=None, help="Optional gt_chunks.npy with shape [N, 24, 78].")
    parser.add_argument("--horizon", type=int, default=ACTION_HORIZON)
    parser.add_argument("--action-dim", type=int, default=ACTION_DIM)
    parser.add_argument("--hand-dim", type=int, default=HAND_DIM)
    parser.add_argument("--fsq-min", type=float, default=FSQ_MIN)
    parser.add_argument("--fsq-max", type=float, default=FSQ_MAX)
    parser.add_argument("--fsq-step", type=float, default=FSQ_STEP)
    parser.add_argument("--no-fsq", action="store_true", help="Skip token quantization diagnostics.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of worst transitions to print.")
    parser.add_argument("--output-json", default=None, help="Optional path to save the full summary JSON.")
    return parser.parse_args()


def _load_chunks(path: str | Path, name: str, horizon: int, action_dim: int) -> np.ndarray:
    chunks = np.load(Path(path).expanduser())
    if chunks.ndim != 3:
        raise ValueError(f"{name} must have shape [N, H, D], got {chunks.shape}")
    if chunks.shape[1] != horizon:
        raise ValueError(f"{name} horizon must be {horizon}, got {chunks.shape[1]}")
    if chunks.shape[2] != action_dim:
        raise ValueError(f"{name} action dim must be {action_dim}, got {chunks.shape[2]}")
    if not np.isfinite(chunks).all():
        raise ValueError(f"{name} contains non-finite values")
    return chunks.astype(np.float64, copy=False)


def _slice_for(name: str, hand_dim: int, action_dim: int) -> slice:
    if name == "all":
        return slice(0, action_dim)
    if name == "hand":
        return slice(0, hand_dim)
    if name == "token":
        return slice(hand_dim, action_dim)
    raise KeyError(name)


def _percentile(values: np.ndarray, q: float) -> float:
    if values.size == 0:
        return 0.0
    return float(np.percentile(values, q))


def _transition_stats(diff: np.ndarray, hand_dim: int, action_dim: int) -> dict[str, Any]:
    stats: dict[str, Any] = {"count": int(np.prod(diff.shape[:-1])) if diff.ndim >= 2 else 0}
    for name in ("all", "hand", "token"):
        sl = _slice_for(name, hand_dim, action_dim)
        part = diff[..., sl]
        flat = part.reshape(-1, part.shape[-1]) if part.size else part.reshape(0, part.shape[-1])
        if flat.size == 0:
            stats[name] = {
                "mean_abs": 0.0,
                "mean_l2": 0.0,
                "p95_l2": 0.0,
                "max_l2": 0.0,
                "mean_linf": 0.0,
                "p95_linf": 0.0,
                "max_linf": 0.0,
            }
            continue
        abs_part = np.abs(flat)
        l2 = np.linalg.norm(flat, axis=-1)
        linf = np.max(abs_part, axis=-1)
        stats[name] = {
            "mean_abs": float(np.mean(abs_part)),
            "mean_l2": float(np.mean(l2)),
            "p95_l2": _percentile(l2, 95),
            "max_l2": float(np.max(l2)),
            "mean_linf": float(np.mean(linf)),
            "p95_linf": _percentile(linf, 95),
            "max_linf": float(np.max(linf)),
        }
    return stats


def _ratio(num: float, den: float) -> float | None:
    if den <= 1e-12:
        return None
    return float(num / den)


def _smoothness_summary(chunks: np.ndarray, hand_dim: int, action_dim: int) -> dict[str, Any]:
    intra = chunks[:, 1:, :] - chunks[:, :-1, :]
    boundary = chunks[1:, 0, :] - chunks[:-1, -1, :]
    flat = chunks.reshape(-1, action_dim)
    executed = flat[1:, :] - flat[:-1, :]

    intra_stats = _transition_stats(intra, hand_dim, action_dim)
    boundary_stats = _transition_stats(boundary, hand_dim, action_dim)
    executed_stats = _transition_stats(executed, hand_dim, action_dim)
    ratios: dict[str, Any] = {}
    for name in ("all", "hand", "token"):
        ratios[name] = {
            "boundary_mean_l2_over_intra": _ratio(
                boundary_stats[name]["mean_l2"], intra_stats[name]["mean_l2"]
            ),
            "boundary_p95_l2_over_intra": _ratio(boundary_stats[name]["p95_l2"], intra_stats[name]["p95_l2"]),
            "boundary_max_l2_over_intra": _ratio(boundary_stats[name]["max_l2"], intra_stats[name]["max_l2"]),
        }
    return {
        "shape": list(chunks.shape),
        "intra_chunk": intra_stats,
        "chunk_boundary": boundary_stats,
        "executed_sequence": executed_stats,
        "boundary_over_intra": ratios,
    }


def _fsq_quantize_token(chunks: np.ndarray, hand_dim: int, fsq_min: float, fsq_max: float, fsq_step: float) -> np.ndarray:
    quantized = chunks.copy()
    token = np.clip(quantized[..., hand_dim:], fsq_min, fsq_max)
    quantized[..., hand_dim:] = np.clip(np.round(token / fsq_step) * fsq_step, fsq_min, fsq_max)
    return quantized


def _prediction_error(pred: np.ndarray, gt: np.ndarray, hand_dim: int, action_dim: int) -> dict[str, Any]:
    diff = pred - gt
    out: dict[str, Any] = {}
    for name in ("all", "hand", "token"):
        sl = _slice_for(name, hand_dim, action_dim)
        part = diff[..., sl]
        out[name] = {
            "mae": float(np.mean(np.abs(part))),
            "mse": float(np.mean(part**2)),
            "max_abs": float(np.max(np.abs(part))),
        }
    return out


def _worst_boundaries(chunks: np.ndarray, hand_dim: int, action_dim: int, top_k: int) -> list[dict[str, Any]]:
    if chunks.shape[0] <= 1 or top_k <= 0:
        return []
    diff = chunks[1:, 0, :] - chunks[:-1, -1, :]
    all_l2 = np.linalg.norm(diff, axis=-1)
    order = np.argsort(-all_l2)[:top_k]
    rows = []
    for idx in order:
        hand = diff[idx, :hand_dim]
        token = diff[idx, hand_dim:action_dim]
        rows.append(
            {
                "from_chunk": int(idx),
                "to_chunk": int(idx + 1),
                "all_l2": float(all_l2[idx]),
                "hand_l2": float(np.linalg.norm(hand)),
                "token_l2": float(np.linalg.norm(token)),
                "all_linf": float(np.max(np.abs(diff[idx]))),
                "hand_linf": float(np.max(np.abs(hand))) if hand.size else 0.0,
                "token_linf": float(np.max(np.abs(token))) if token.size else 0.0,
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    pred = _load_chunks(args.pred_chunks, "pred_chunks", args.horizon, args.action_dim)
    if args.hand_dim <= 0 or args.hand_dim >= args.action_dim:
        raise ValueError(f"--hand-dim must be in (0, action_dim), got {args.hand_dim}")

    summary: dict[str, Any] = {
        "pred_chunks": str(Path(args.pred_chunks).expanduser()),
        "pred": _smoothness_summary(pred, args.hand_dim, args.action_dim),
        "worst_pred_boundaries": _worst_boundaries(pred, args.hand_dim, args.action_dim, args.top_k),
    }

    gt = None
    if args.gt_chunks:
        gt = _load_chunks(args.gt_chunks, "gt_chunks", args.horizon, args.action_dim)
        if gt.shape != pred.shape:
            raise ValueError(f"gt_chunks shape {gt.shape} does not match pred_chunks shape {pred.shape}")
        summary["gt_chunks"] = str(Path(args.gt_chunks).expanduser())
        summary["gt"] = _smoothness_summary(gt, args.hand_dim, args.action_dim)
        summary["pred_error"] = _prediction_error(pred, gt, args.hand_dim, args.action_dim)
        summary["pred_boundary_over_gt_boundary"] = {
            name: _ratio(
                summary["pred"]["chunk_boundary"][name]["mean_l2"],
                summary["gt"]["chunk_boundary"][name]["mean_l2"],
            )
            for name in ("all", "hand", "token")
        }

    if not args.no_fsq:
        pred_fsq = _fsq_quantize_token(pred, args.hand_dim, args.fsq_min, args.fsq_max, args.fsq_step)
        summary["fsq"] = {
            "min": args.fsq_min,
            "max": args.fsq_max,
            "step": args.fsq_step,
            "token_delta": _prediction_error(pred_fsq, pred, args.hand_dim, args.action_dim)["token"],
            "pred_after_fsq": _smoothness_summary(pred_fsq, args.hand_dim, args.action_dim),
            "worst_boundaries_after_fsq": _worst_boundaries(pred_fsq, args.hand_dim, args.action_dim, args.top_k),
        }
        if gt is not None:
            summary["fsq"]["pred_error_after_fsq"] = _prediction_error(pred_fsq, gt, args.hand_dim, args.action_dim)

    text = json.dumps(summary, indent=2, sort_keys=True)
    print(text)
    if args.output_json:
        output_path = Path(args.output_json).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
