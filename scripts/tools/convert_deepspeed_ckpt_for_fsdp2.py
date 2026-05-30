#!/usr/bin/env python3
"""Convert a DeepSpeed ZeRO-3 (BF16) checkpoint to FSDP2-compatible format.

This script extracts the Adam optimizer state (exp_avg, exp_avg_sq) from
DeepSpeed's sharded checkpoint format and saves it as a standard PyTorch
optimizer.pt that FSDP2VLATrainer can load via DCP set_optimizer_state_dict.

Usage:
    python scripts/tools/convert_deepspeed_ckpt_for_fsdp2.py \
        --ds-ckpt-dir checkpoints/dreamzero_hand_pretrain/checkpoint-22900 \
        --output-dir checkpoints/dreamzero_hand_pretrain_fsdp2/checkpoint-22900

It will:
  1. Symlink model safetensors (no copy, saves disk)
  2. Copy trainer_state.json, scheduler.pt, rng_state_*.pth, config.json
  3. Reconstruct full optimizer state from ZeRO-3 shards -> optimizer.pt
"""

import argparse
import glob
import json
import os
import re
import shutil
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


def natural_keys(text):
    return [int(c) if c.isdigit() else c for c in re.split(r'(\d+)', text)]


def zero3_partitioned_param_info(unpartitioned_numel, world_size):
    remainder = unpartitioned_numel % world_size
    padding_numel = (world_size - remainder) if remainder else 0
    partitioned_numel = (unpartitioned_numel + padding_numel) // world_size
    return partitioned_numel, padding_numel


def get_param_shapes_from_model_state(ds_dir):
    """Load param_shapes from the rank-0 model state file."""
    model_file = os.path.join(ds_dir, "zero_pp_rank_0_mp_rank_00_model_states.pt")
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"Model state file not found: {model_file}")

    state = torch.load(model_file, map_location="cpu", weights_only=False)

    param_shapes = state.get("param_shapes", None)
    if param_shapes is None:
        param_shapes = state.get("module", {}).get("param_shapes", None)
    if param_shapes is None:
        raise ValueError("Cannot find param_shapes in model state file")

    # param_shapes can be a list of dicts (one per param_group) or a flat dict
    if isinstance(param_shapes, list):
        merged = OrderedDict()
        for d in param_shapes:
            if isinstance(d, dict):
                merged.update(d)
            else:
                for name, shape in d:
                    merged[name] = shape
        param_shapes = merged
    elif isinstance(param_shapes, dict):
        param_shapes = OrderedDict(param_shapes)
    else:
        raise ValueError(f"Unexpected param_shapes type: {type(param_shapes)}")

    result = OrderedDict()
    for name, shape in param_shapes.items():
        if isinstance(shape, torch.Size):
            result[name] = shape
        elif isinstance(shape, (list, tuple)):
            result[name] = torch.Size(shape)
        else:
            result[name] = shape
    return result


def get_frozen_param_shapes(ds_dir):
    """Load frozen parameter shapes from model state (these have no optimizer state)."""
    model_file = os.path.join(ds_dir, "zero_pp_rank_0_mp_rank_00_model_states.pt")
    state = torch.load(model_file, map_location="cpu", weights_only=False)
    frozen = state.get("frozen_param_shapes", None)
    if frozen is None:
        return set()
    if isinstance(frozen, dict):
        return set(frozen.keys())
    return set()


def load_optim_state_dicts_full(ds_dir):
    """Load all bf16 optimizer state files WITHOUT discarding Adam states."""
    pattern = os.path.join(ds_dir, "bf16_zero_pp_rank_*_optim_states.pt")
    files = sorted(glob.glob(pattern), key=natural_keys)
    if not files:
        raise FileNotFoundError(f"No bf16 optim state files found in {ds_dir}")

    print(f"Found {len(files)} optimizer state files")
    state_dicts = []
    for f in tqdm(files, desc="Loading optimizer shards"):
        sd = torch.load(f, map_location="cpu", weights_only=False)
        state_dicts.append(sd)
    return state_dicts


def reconstruct_optimizer_state(state_dicts, param_shapes, world_size):
    """Reconstruct full Adam optimizer state from ZeRO-3 BF16 sharded partitions.

    DeepSpeed ZeRO-3 BF16 optimizer stores:
    - fp32_flat_groups: FP32 master copies of parameters (flat, partitioned per rank)
    - optimizer_state_dict: nested dict with Adam states (exp_avg, exp_avg_sq)
      partitioned in the SAME layout as fp32_flat_groups

    Returns an FQN-keyed optimizer state dict suitable for DCP set_optimizer_state_dict:
    {
        'state': {
            'param.name.weight': {'step': T, 'exp_avg': T, 'exp_avg_sq': T},
            ...
        },
        'param_groups': [{...}]
    }
    """
    outer_key = "optimizer_state_dict"
    sample = state_dicts[0][outer_key]

    # Extract fp32_flat_groups (needed for the partitioning layout)
    FP32_KEY = "fp32_flat_groups"
    SINGLE_KEY = "single_partition_of_fp32_groups"
    if FP32_KEY in sample:
        fp32_groups_key = FP32_KEY
    elif SINGLE_KEY in sample:
        fp32_groups_key = SINGLE_KEY
    else:
        raise ValueError(f"Cannot find fp32 groups key. Available: {list(sample.keys())}")

    # fp32_flat_groups[rank] is a list of flat tensors (one per param group) or a single tensor
    fp32_flat_groups = [sd[outer_key][fp32_groups_key] for sd in state_dicts]

    # For ZeRO-3, fp32_flat_groups per rank is typically a single flat tensor
    # (all param groups concatenated), OR a list of tensors (one per group)
    if isinstance(fp32_flat_groups[0], (list, tuple)):
        # Multiple groups: concatenate into one flat tensor per rank
        fp32_per_rank = [torch.cat(groups) for groups in fp32_flat_groups]
    else:
        fp32_per_rank = fp32_flat_groups

    partition_size = fp32_per_rank[0].numel()
    total_fp32_numel = partition_size * world_size
    print(f"  FP32 partition size per rank: {partition_size:,}")
    print(f"  Total FP32 elements: {total_fp32_numel:,}")

    # Now handle optimizer_state_dict (Adam states)
    # Try to find the nested optimizer state with exp_avg/exp_avg_sq
    if "optimizer_state_dict" in sample:
        inner_osd = [sd[outer_key]["optimizer_state_dict"] for sd in state_dicts]
    elif "state" in sample:
        inner_osd = [sd[outer_key] for sd in state_dicts]
    else:
        print("WARNING: No nested optimizer_state_dict found — constructing optimizer.pt with weights only")
        inner_osd = None

    param_groups_meta = None
    has_adam_state = False

    if inner_osd is not None and "state" in inner_osd[0]:
        rank0_state = inner_osd[0]["state"]
        state_keys = sorted(rank0_state.keys())
        if state_keys and "exp_avg" in rank0_state[state_keys[0]]:
            has_adam_state = True
            print(f"  Found Adam state with {len(state_keys)} entries")

        if "param_groups" in inner_osd[0]:
            param_groups_meta = inner_osd[0]["param_groups"]

    param_names = list(param_shapes.keys())
    print(f"  Model has {len(param_names)} trainable parameters")

    # Reconstruct per-parameter optimizer state using the same algorithm
    # as zero_to_fp32.py's _zero3_merge_trainable_params
    full_state = OrderedDict()
    offset = 0

    if has_adam_state:
        # The Adam states follow the SAME partitioning as fp32_flat_groups.
        # Each state entry (per group or per param) is a flat tensor partitioned
        # across ranks with the same layout.
        #
        # Strategy: For each param, compute its partition layout, then gather
        # the corresponding exp_avg/exp_avg_sq slices from all ranks.

        # Check if Adam states are per-group-flat (few entries) or per-parameter (many entries)
        rank0_state = inner_osd[0]["state"]
        state_keys = sorted(rank0_state.keys())

        if len(state_keys) <= 10 and len(state_keys) < len(param_names):
            # Per-group flat layout: build exp_avg/exp_avg_sq flat vectors then slice
            print(f"  Detected per-group flat optimizer state ({len(state_keys)} groups)")
            full_state = _reconstruct_from_flat_groups(
                inner_osd, state_keys, fp32_per_rank, param_shapes, world_size
            )
        else:
            # Per-parameter layout
            print(f"  Detected per-parameter optimizer state ({len(state_keys)} entries)")
            full_state = _reconstruct_per_parameter(
                inner_osd, state_keys, param_shapes, world_size
            )
    else:
        print("  No Adam state found — optimizer.pt will have empty state")
        for name in param_names:
            full_state[name] = {}

    # Build param_groups with FQN keys
    fqn_param_groups = _build_fqn_param_groups(param_groups_meta, param_names)

    return {"state": full_state, "param_groups": fqn_param_groups}


def _reconstruct_from_flat_groups(inner_osd, state_keys, fp32_per_rank, param_shapes, world_size):
    """Reconstruct Adam state from per-group flat tensors (ZeRO-3 layout)."""
    param_names = list(param_shapes.keys())
    full_state = OrderedDict()

    # Gather all group flat tensors for exp_avg and exp_avg_sq
    all_exp_avg_flat = []
    all_exp_avg_sq_flat = []
    step_val = None

    for gk in state_keys:
        # exp_avg: concatenate partitions from all ranks
        parts = [inner_osd[r]["state"][gk]["exp_avg"] for r in range(world_size)]
        all_exp_avg_flat.append(torch.cat(parts, dim=0))

        if "exp_avg_sq" in inner_osd[0]["state"][gk]:
            parts_sq = [inner_osd[r]["state"][gk]["exp_avg_sq"] for r in range(world_size)]
            all_exp_avg_sq_flat.append(torch.cat(parts_sq, dim=0))

        if step_val is None and "step" in inner_osd[0]["state"][gk]:
            sv = inner_osd[0]["state"][gk]["step"]
            step_val = sv if isinstance(sv, torch.Tensor) else torch.tensor(sv)

    exp_avg_full = torch.cat(all_exp_avg_flat, dim=0) if all_exp_avg_flat else None
    exp_avg_sq_full = torch.cat(all_exp_avg_sq_flat, dim=0) if all_exp_avg_sq_flat else None

    # Slice per parameter (same layout as _zero3_merge_trainable_params)
    offset = 0
    for name, shape in tqdm(param_shapes.items(), desc="Reconstructing optimizer state"):
        numel = shape.numel()
        partitioned_numel, _ = zero3_partitioned_param_info(numel, world_size)
        flat_numel = partitioned_numel * world_size

        entry = {}
        if step_val is not None:
            entry["step"] = step_val.clone()

        if exp_avg_full is not None:
            entry["exp_avg"] = exp_avg_full[offset:offset + numel].reshape(shape).clone()
        if exp_avg_sq_full is not None:
            entry["exp_avg_sq"] = exp_avg_sq_full[offset:offset + numel].reshape(shape).clone()

        full_state[name] = entry
        offset += partitioned_numel

    offset *= world_size
    print(f"  Consumed {offset:,} elements (total available: {exp_avg_full.numel() if exp_avg_full is not None else 0:,})")
    return full_state


def _reconstruct_per_parameter(inner_osd, state_keys, param_shapes, world_size):
    """Reconstruct Adam state from per-parameter partitions."""
    param_names = list(param_shapes.keys())
    full_state = OrderedDict()

    for idx, key in enumerate(tqdm(state_keys, desc="Reconstructing per-param optimizer state")):
        if idx >= len(param_names):
            break

        name = param_names[idx]
        shape = param_shapes[name]
        numel = shape.numel()
        entry = {}

        if "step" in inner_osd[0]["state"][key]:
            sv = inner_osd[0]["state"][key]["step"]
            entry["step"] = sv.clone() if isinstance(sv, torch.Tensor) else torch.tensor(sv)

        if "exp_avg" in inner_osd[0]["state"][key]:
            parts = [inner_osd[r]["state"][key]["exp_avg"] for r in range(world_size)]
            full_flat = torch.cat(parts, dim=0)[:numel]
            entry["exp_avg"] = full_flat.reshape(shape)

        if "exp_avg_sq" in inner_osd[0]["state"][key]:
            parts = [inner_osd[r]["state"][key]["exp_avg_sq"] for r in range(world_size)]
            full_flat = torch.cat(parts, dim=0)[:numel]
            entry["exp_avg_sq"] = full_flat.reshape(shape)

        full_state[name] = entry

    return full_state


def _build_fqn_param_groups(ds_param_groups, param_names):
    """Build param_groups with FQN-style parameter references.

    DCP set_optimizer_state_dict expects param_groups where 'params'
    lists FQNs (parameter names) rather than integer indices.
    """
    if ds_param_groups is None:
        return [{"params": list(param_names)}]

    fqn_groups = []
    global_idx = 0
    for pg in ds_param_groups:
        group = {k: v for k, v in pg.items() if k != "params"}
        n_params = len(pg.get("params", []))
        group["params"] = param_names[global_idx:global_idx + n_params]
        global_idx += n_params
        fqn_groups.append(group)

    # If DeepSpeed groups didn't cover all params, add remaining
    if global_idx < len(param_names):
        if fqn_groups:
            fqn_groups[-1]["params"].extend(param_names[global_idx:])
        else:
            fqn_groups.append({"params": list(param_names)})

    return fqn_groups


def copy_checkpoint_files(ds_dir, out_dir, no_symlink=False):
    """Copy/symlink model weights and metadata files."""
    os.makedirs(out_dir, exist_ok=True)

    # Model safetensors
    print("\n=== Step 1: Model weights ===")
    for f in sorted(glob.glob(os.path.join(ds_dir, "model-*.safetensors"))):
        dst = os.path.join(out_dir, os.path.basename(f))
        if not os.path.exists(dst):
            if no_symlink:
                shutil.copy2(f, dst)
            else:
                os.symlink(os.path.abspath(f), dst)
            print(f"  {'Copied' if no_symlink else 'Linked'}: {os.path.basename(f)}")

    for fname in ["model.safetensors.index.json", "model.safetensors"]:
        src = os.path.join(ds_dir, fname)
        if os.path.exists(src):
            dst = os.path.join(out_dir, fname)
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
                print(f"  Copied: {fname}")

    # Trainer state, scheduler, config, experiment cfg
    print("\n=== Step 2: Trainer state & metadata ===")
    for fname in ["trainer_state.json", "scheduler.pt", "config.json"]:
        src = os.path.join(ds_dir, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, fname))
            print(f"  Copied: {fname}")

    # Experiment config dir
    exp_cfg_src = os.path.join(ds_dir, "experiment_cfg")
    exp_cfg_dst = os.path.join(out_dir, "experiment_cfg")
    if os.path.isdir(exp_cfg_src) and not os.path.exists(exp_cfg_dst):
        shutil.copytree(exp_cfg_src, exp_cfg_dst)
        print(f"  Copied: experiment_cfg/")

    # RNG states
    rng_count = 0
    for f in glob.glob(os.path.join(ds_dir, "rng_state_*.pth")):
        shutil.copy2(f, os.path.join(out_dir, os.path.basename(f)))
        rng_count += 1
    if rng_count:
        print(f"  Copied: {rng_count} rng_state files")


def main():
    parser = argparse.ArgumentParser(description="Convert DeepSpeed ZeRO-3 checkpoint for FSDP2")
    parser.add_argument("--ds-ckpt-dir", required=True,
                        help="Path to DeepSpeed checkpoint (e.g. checkpoint-22900)")
    parser.add_argument("--output-dir", required=True,
                        help="Output directory for FSDP2-compatible checkpoint")
    parser.add_argument("--no-symlink", action="store_true",
                        help="Copy safetensors instead of symlink")
    parser.add_argument("--skip-optimizer", action="store_true",
                        help="Skip optimizer conversion (only copy weights + metadata)")
    args = parser.parse_args()

    ds_dir = os.path.abspath(args.ds_ckpt_dir)
    out_dir = os.path.abspath(args.output_dir)

    if not os.path.isdir(ds_dir):
        print(f"ERROR: DeepSpeed checkpoint not found: {ds_dir}")
        sys.exit(1)

    # Find the global_step subdirectory (contains DS optimizer shards)
    global_step_dirs = glob.glob(os.path.join(ds_dir, "global_step*"))
    if not global_step_dirs:
        print(f"ERROR: No global_step* directory found in {ds_dir}")
        sys.exit(1)
    ds_optim_dir = global_step_dirs[0]

    print("=" * 60)
    print("DeepSpeed ZeRO-3 → FSDP2 Checkpoint Conversion")
    print("=" * 60)
    print(f"  Source:  {ds_dir}")
    print(f"  DS dir:  {ds_optim_dir}")
    print(f"  Output:  {out_dir}")

    # Step 1-2: Copy/link checkpoint files
    copy_checkpoint_files(ds_dir, out_dir, no_symlink=args.no_symlink)

    if args.skip_optimizer:
        print("\n=== Skipping optimizer conversion ===")
        print("Done.")
        return

    # Step 3: Reconstruct optimizer state
    print("\n=== Step 3: Reconstructing optimizer state ===")

    param_shapes = get_param_shapes_from_model_state(ds_optim_dir)
    print(f"  Found {len(param_shapes)} trainable parameters")
    total_numel = sum(s.numel() for s in param_shapes.values())
    print(f"  Total parameter elements: {total_numel:,}")

    frozen = get_frozen_param_shapes(ds_optim_dir)
    if frozen:
        print(f"  Found {len(frozen)} frozen parameters (no optimizer state)")

    state_dicts = load_optim_state_dicts_full(ds_optim_dir)
    world_size = len(state_dicts)
    print(f"  World size: {world_size}")

    optimizer_state_dict = reconstruct_optimizer_state(state_dicts, param_shapes, world_size)

    n_with_state = sum(1 for v in optimizer_state_dict["state"].values() if "exp_avg" in v)
    print(f"  Parameters with Adam state: {n_with_state}")

    # Save
    optim_path = os.path.join(out_dir, "optimizer.pt")
    print(f"\n  Saving to {optim_path} ...")
    torch.save(optimizer_state_dict, optim_path)
    optim_size_gb = os.path.getsize(optim_path) / (1024**3)
    print(f"  Saved: optimizer.pt ({optim_size_gb:.2f} GB)")

    del state_dicts, optimizer_state_dict

    # Summary
    print("\n" + "=" * 60)
    print("Conversion complete!")
    print("=" * 60)
    print(f"  Output: {out_dir}")
    print(f"  Contents:")
    for f in sorted(os.listdir(out_dir)):
        fpath = os.path.join(out_dir, f)
        if os.path.isfile(fpath):
            size = os.path.getsize(fpath)
            if size > 1024**3:
                print(f"    {f} ({size / 1024**3:.2f} GB)")
            elif size > 1024**2:
                print(f"    {f} ({size / 1024**2:.1f} MB)")
            else:
                print(f"    {f} ({size / 1024:.1f} KB)")
        elif os.path.isdir(fpath):
            print(f"    {f}/")

    print(f"\n  To resume with FSDP2, use:")
    print(f"    OUTPUT_DIR={out_dir} sbatch scripts/train/submit_hand_pretrain_fsdp2.sh")


if __name__ == "__main__":
    main()
