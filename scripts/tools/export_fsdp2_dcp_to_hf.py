#!/usr/bin/env python3
"""Export an FSDP2 sharded (DCP) checkpoint to HuggingFace safetensors.

Training writes sharded checkpoints so that every rank only stores what it
owns, which keeps ``save_steps`` cheap.  Inference and ``pretrained_model_path``
still expect ``model-*.safetensors`` + ``model.safetensors.index.json``, so run
this once on whichever checkpoint you actually want to use.

Runs in a single process on a host with sufficient RAM — no GPUs or torchrun required.

Usage:
    python scripts/tools/export_fsdp2_dcp_to_hf.py \
        --checkpoint-dir checkpoints/we_dream_hand_pretrain_fsdp2/checkpoint-50000

    # write elsewhere and keep bf16 to halve the size
    python scripts/tools/export_fsdp2_dcp_to_hf.py \
        --checkpoint-dir .../checkpoint-50000 \
        --output-dir checkpoints/exported --dtype bf16
"""

import argparse
import json
import os
import shutil
import sys

import torch
from safetensors.torch import save_file

MODEL_DCP_DIR = "model_dcp"
INDEX_NAME = "model.safetensors.index.json"
META_NAME = "fsdp2_export_meta.json"

DTYPES = {"keep": None, "fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def load_dcp_state_dict(dcp_dir: str) -> dict:
    """Read a DCP checkpoint into a plain state dict without distributed init."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.format_utils import _EmptyStateDictLoadPlanner
    from torch.distributed.checkpoint.state_dict_loader import _load_state_dict

    state_dict = {}
    _load_state_dict(
        state_dict,
        storage_reader=dcp.FileSystemReader(dcp_dir),
        planner=_EmptyStateDictLoadPlanner(),
        no_dist=True,
    )
    if "model" in state_dict and isinstance(state_dict["model"], dict):
        state_dict = state_dict["model"]
    return state_dict


def shard_by_size(state_dict, max_shard_bytes):
    """Split tensors into shards of at most *max_shard_bytes*, in insertion order."""
    shards, current, current_bytes = [], {}, 0
    for name, tensor in state_dict.items():
        size = tensor.numel() * tensor.element_size()
        if current and current_bytes + size > max_shard_bytes:
            shards.append(current)
            current, current_bytes = {}, 0
        current[name] = tensor
        current_bytes += size
    if current:
        shards.append(current)
    return shards


def main():
    ap = argparse.ArgumentParser(description="Export an FSDP2 DCP checkpoint to safetensors")
    ap.add_argument("--checkpoint-dir", required=True,
                    help="Checkpoint directory containing model_dcp/")
    ap.add_argument("--output-dir", default=None,
                    help="Where to write safetensors (default: --checkpoint-dir)")
    ap.add_argument("--dtype", choices=tuple(DTYPES), default="keep",
                    help="Cast weights on export (default: keep training dtype)")
    ap.add_argument("--max-shard-size-gb", type=float, default=4.7,
                    help="Target size per safetensors shard")
    args = ap.parse_args()

    ckpt_dir = os.path.abspath(args.checkpoint_dir)
    out_dir = os.path.abspath(args.output_dir or ckpt_dir)
    dcp_dir = os.path.join(ckpt_dir, MODEL_DCP_DIR)

    if not os.path.isfile(os.path.join(dcp_dir, ".metadata")):
        sys.exit(f"ERROR: no DCP checkpoint at {dcp_dir}")

    print(f"Reading {dcp_dir} …")
    state_dict = load_dcp_state_dict(dcp_dir)
    print(f"  {len(state_dict)} tensors, "
          f"{sum(t.numel() for t in state_dict.values()):,} elements")

    meta_path = os.path.join(ckpt_dir, META_NAME)
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            promoted = json.load(f).get("promoted_scalar_params", [])
        squeezed = 0
        for name in promoted:
            tensor = state_dict.get(name)
            if tensor is not None and tensor.shape == torch.Size([1]):
                state_dict[name] = tensor.squeeze(0)
                squeezed += 1
        print(f"  Restored {squeezed} promoted scalar params to 0-d")
    else:
        print(f"  WARNING: {META_NAME} missing — scalar params stay 1-d, which "
              "inference code may reject")

    target = DTYPES[args.dtype]
    if target is not None:
        state_dict = {k: (v.to(target) if v.is_floating_point() else v)
                      for k, v in state_dict.items()}
        print(f"  Cast floating-point tensors to {target}")

    os.makedirs(out_dir, exist_ok=True)
    shards = shard_by_size(state_dict, int(args.max_shard_size_gb * 1024**3))
    total_shards = len(shards)

    weight_map, total_size = {}, 0
    for i, shard in enumerate(shards, start=1):
        filename = f"model-{i:05d}-of-{total_shards:05d}.safetensors"
        save_file({k: v.contiguous() for k, v in shard.items()},
                  os.path.join(out_dir, filename), metadata={"format": "pt"})
        for name, tensor in shard.items():
            weight_map[name] = filename
            total_size += tensor.numel() * tensor.element_size()
        print(f"  Wrote {filename} ({len(shard)} tensors)")

    with open(os.path.join(out_dir, INDEX_NAME), "w") as f:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": weight_map}, f, indent=2)

    if out_dir != ckpt_dir:
        for name in ("config.json", "generation_config.json"):
            src = os.path.join(ckpt_dir, name)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(out_dir, name))

    if out_dir != ckpt_dir:
        src_cfg = os.path.join(ckpt_dir, "experiment_cfg")
        if os.path.isdir(src_cfg):
            shutil.copytree(src_cfg, os.path.join(out_dir, "experiment_cfg"), dirs_exist_ok=True)

    if not os.path.isfile(os.path.join(out_dir, "config.json")):
        print("  WARNING: no config.json — from_pretrained will not work on this directory")

    print(f"\nExported {total_shards} shards ({total_size / 1024**3:.1f} GB) to {out_dir}")


if __name__ == "__main__":
    main()
