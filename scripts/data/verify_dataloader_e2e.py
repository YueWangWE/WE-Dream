#!/usr/bin/env python3
"""Load real samples through the training dataset class as a final gate.

The other verifiers answer "are the bytes right" and "are the files where the
loader will look". This one answers the question that actually matters before
launching a run: does `LeRobotSingleDataset` hand back usable tensors? It
decodes video with the same decord backend training uses, so codec-level
problems that a file listing cannot see show up here.

Modality keys and the embodiment tag are read from the dataset's own `meta/`
rather than hardcoded, so the same invocation works for both the 32-dim
latentaction and the hand-action datasets.

Usage:
  python verify_dataloader_e2e.py <dataset_root> [--samples N] [--video-len N]
        [--action-horizon N] [--split all|train] [--backend decord]
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("dataset_root")
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--video-len", type=int, default=25)
    p.add_argument("--action-horizon", type=int, default=24)
    p.add_argument("--split", default="all")
    p.add_argument("--backend", default="decord")
    p.add_argument("--fps", type=float, default=30.0)
    return p.parse_args()


def build_modality_configs(modality_json: dict, video_len: int, horizon: int):
    """Mirror the yaml configs, but take the key names from the dataset itself."""
    from groot.vla.data.dataset import ModalityConfig

    cfgs = {}
    if vids := list(modality_json.get("video", {})):
        cfgs["video"] = ModalityConfig(
            delta_indices=list(range(video_len)),
            eval_delta_indices=[0],
            modality_keys=[f"video.{k}" for k in vids],
        )
    if states := list(modality_json.get("state", {})):
        cfgs["state"] = ModalityConfig(
            delta_indices=[0], modality_keys=[f"state.{k}" for k in states]
        )
    if actions := list(modality_json.get("action", {})):
        cfgs["action"] = ModalityConfig(
            delta_indices=list(range(horizon)),
            modality_keys=[f"action.{k}" for k in actions],
        )
    if anns := list(modality_json.get("annotation", {})):
        cfgs["language"] = ModalityConfig(
            delta_indices=[0], modality_keys=[f"annotation.{k}" for k in anns]
        )
    return cfgs


def describe(val) -> str:
    if isinstance(val, np.ndarray):
        s = f"ndarray{list(val.shape)} {val.dtype}"
        if val.dtype.kind == "f":
            bad = int(np.isnan(val).sum()) + int(np.isinf(val).sum())
            s += f" range[{np.nanmin(val):.3g},{np.nanmax(val):.3g}]"
            if bad:
                s += f" !!{bad} nan/inf"
        return s
    if isinstance(val, list):
        head = repr(val[0])[:60] if val else ""
        return f"list[{len(val)}] {head}"
    return f"{type(val).__name__}"


def main() -> int:  # noqa: PLR0912, PLR0915 - linear checklist
    args = parse_args()
    root = Path(args.dataset_root)
    print(f"=== {root.name} ===")

    modality = json.loads((root / "meta/modality.json").read_text())
    emb_path = root / "meta/embodiment.json"
    if not emb_path.is_file():
        print("  FAIL: meta/embodiment.json missing -- cannot resolve embodiment tag")
        return 1
    tag_str = json.loads(emb_path.read_text())["embodiment_tag"]

    from groot.vla.data.dataset.lerobot import LeRobotSingleDataset
    from groot.vla.data.schema import EmbodimentTag

    try:
        tag = EmbodimentTag(tag_str)
    except ValueError:
        print(f"  FAIL: embodiment_tag {tag_str!r} is not in the EmbodimentTag enum")
        return 1

    cfgs = build_modality_configs(modality, args.video_len, args.action_horizon)
    print(f"  tag      : {tag.value}")
    print(f"  modality : {[(k, v.modality_keys) for k, v in cfgs.items()]}")

    ds = LeRobotSingleDataset(
        dataset_path=root,
        modality_configs=cfgs,
        embodiment_tag=tag,
        split=args.split,
        use_global_metadata=False,
        video_backend=args.backend,
        fps=args.fps,
    )
    traj_ids = getattr(ds, "trajectory_ids", None)
    n_traj = 0 if traj_ids is None else len(traj_ids)
    print(f"  steps    : {len(ds)}   trajectories: {n_traj}   backend: {args.backend}")

    if len(ds) == 0:
        print("  FAIL: dataset is empty")
        return 1

    rng = np.random.default_rng(0)
    idxs = rng.choice(len(ds), size=min(args.samples, len(ds)), replace=False)
    failures = 0
    for n, i in enumerate(sorted(int(x) for x in idxs)):
        try:
            sample = ds[i]
        except Exception:  # noqa: BLE001 - want the traceback, not a crash
            failures += 1
            print(f"  sample[{i}] RAISED:")
            traceback.print_exc(limit=4)
            continue
        if n == 0:
            for k in sorted(sample):
                print(f"    {k:32} {describe(sample[k])}")
        nanflag = any(
            isinstance(v, np.ndarray)
            and v.dtype.kind == "f"
            and (np.isnan(v).any() or np.isinf(v).any())
            for v in sample.values()
        )
        if nanflag:
            failures += 1
            print(f"  sample[{i}]: contains nan/inf")
    print(f"  loaded {len(idxs) - failures}/{len(idxs)} samples cleanly")

    if failures:
        print("  RESULT: FAIL")
        return 1
    print("  RESULT: OK -- training code can read this dataset")
    return 0


if __name__ == "__main__":
    sys.exit(main())
