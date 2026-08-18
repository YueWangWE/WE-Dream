#!/usr/bin/env python3
"""Convert a DeepSpeed ZeRO-3 (BF16) checkpoint to FSDP2-compatible format.

Rebuilds the FP32 master weights and the Adam moments (``exp_avg`` /
``exp_avg_sq``) from DeepSpeed's per-rank shards and writes them in the layout
``FSDP2VLATrainer`` expects (``model-*.safetensors`` + ``optimizer.pt``, both
loaded through the DCP ``set_*_state_dict`` APIs).

Usage:
    python scripts/tools/convert_deepspeed_ckpt_for_fsdp2.py \
        --ds-ckpt-dir checkpoints/dreamzero_hand_pretrain/checkpoint-STEP \
        --output-dir checkpoints/dreamzero_hand_pretrain_fsdp2/checkpoint-STEP

ZeRO-3 partitioning
-------------------
Every trainable parameter is padded to a multiple of ``world_size`` and split
into ``world_size`` contiguous chunks; rank *r* owns chunk *r*.  Each rank's
flat buffer is the concatenation of its own chunks, one per parameter, in
param-group order.  Reconstructing parameter *p* therefore means gathering the
slice at *p*'s offset from **every** rank and concatenating them in rank order
-- the same algorithm as ``zero_to_fp32.py::_zero3_merge_trainable_params``.
Offsets restart at zero for each param group, because each group has its own
flat buffer.

The conversion is self-checking: reconstructed FP32 weights are rounded to
BF16 and compared against the BF16 weights DeepSpeed already saved in
``model-*.safetensors``.  A layout mistake makes that comparison fail loudly
instead of silently producing a corrupted optimizer state.
"""

import argparse
import glob
import json
import os
import random
import re
import shutil
import sys
from collections import OrderedDict

import torch
from safetensors.torch import load_file, safe_open, save_file
from tqdm import tqdm

MODEL_STATES = "zero_pp_rank_0_mp_rank_00_model_states.pt"
OPTIM_PATTERN = "bf16_zero_pp_rank_*_optim_states.pt"
INDEX_NAME = "model.safetensors.index.json"
SINGLE_NAME = "model.safetensors"


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------

def load_torch(path):
    """Load a checkpoint file, memory-mapped when possible."""
    try:
        return torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def partitioned_numel(numel: int, world_size: int) -> int:
    """Per-rank chunk size after ZeRO-3 pads *numel* up to a multiple of world_size."""
    remainder = numel % world_size
    padding = (world_size - remainder) if remainder else 0
    return (numel + padding) // world_size


def read_param_groups_shapes(ds_dir: str) -> list[OrderedDict]:
    """Return one ``{fqn: torch.Size}`` mapping per DeepSpeed param group."""
    model_file = os.path.join(ds_dir, MODEL_STATES)
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"Model state file not found: {model_file}")

    state = load_torch(model_file)
    param_shapes = state.get("param_shapes")
    if param_shapes is None:
        param_shapes = state.get("module", {}).get("param_shapes")
    if param_shapes is None:
        raise ValueError(f"Cannot find param_shapes in {model_file}")

    if isinstance(param_shapes, dict):
        param_shapes = [param_shapes]

    groups = []
    for entry in param_shapes:
        group = OrderedDict()
        items = entry.items() if isinstance(entry, dict) else entry
        for name, shape in items:
            group[name] = shape if isinstance(shape, torch.Size) else torch.Size(tuple(shape))
        groups.append(group)
    return groups


def load_optim_shards(ds_dir: str):
    """Load every ZeRO-3 optimizer shard, ordered by rank."""
    files = glob.glob(os.path.join(ds_dir, OPTIM_PATTERN))
    if not files:
        raise FileNotFoundError(f"No files matching {OPTIM_PATTERN} in {ds_dir}")

    by_rank = {}
    for path in files:
        match = re.search(r"bf16_zero_pp_rank_(\d+)_", os.path.basename(path))
        if match is None:
            raise ValueError(f"Cannot parse rank from {path}")
        by_rank[int(match.group(1))] = path

    world_size = len(by_rank)
    missing = set(range(world_size)) - set(by_rank)
    if missing:
        raise ValueError(f"Optimizer shards are not contiguous, missing ranks: {sorted(missing)}")

    shards = [load_torch(by_rank[r]) for r in tqdm(range(world_size), desc="Opening shards")]

    declared = shards[0]["optimizer_state_dict"].get("partition_count")
    if isinstance(declared, (list, tuple)):
        declared = declared[0] if declared else None
    if declared is not None and int(declared) != world_size:
        raise ValueError(
            f"partition_count={declared} disagrees with {world_size} shard files. "
            "Refusing to guess the partition layout."
        )
    return shards, world_size


def flat_groups_of(shard, num_groups: int) -> list[torch.Tensor]:
    """Per-rank FP32 master buffers, one flat tensor per param group."""
    osd = shard["optimizer_state_dict"]
    for key in ("fp32_flat_groups", "single_partition_of_fp32_groups"):
        if key in osd:
            groups = osd[key]
            break
    else:
        raise ValueError(f"No FP32 flat groups in shard. Available keys: {list(osd)}")

    if torch.is_tensor(groups):
        groups = [groups]
    groups = list(groups)
    if len(groups) != num_groups:
        raise ValueError(
            f"Got {len(groups)} FP32 flat groups but param_shapes declares {num_groups} groups."
        )
    return groups


def inner_optim_state(shard):
    """The nested Adam state dict (``{'state': ..., 'param_groups': ...}``)."""
    osd = shard["optimizer_state_dict"]
    inner = osd.get("optimizer_state_dict")
    if inner is None and "state" in osd:
        inner = osd
    if inner is None or "state" not in inner:
        raise ValueError(
            "Shard has no nested Adam state. This converter only supports ZeRO-3 "
            "checkpoints produced by DeepSpeed's BF16_Optimizer."
        )
    return inner


# ---------------------------------------------------------------------------
# Core reconstruction
# ---------------------------------------------------------------------------

def merge_group(per_rank_flats, shapes: OrderedDict, world_size: int, desc: str):
    """Un-shard one param group's flat buffers into per-parameter tensors."""
    expected = per_rank_flats[0].numel()
    for rank, flat in enumerate(per_rank_flats):
        if flat.numel() != expected:
            raise ValueError(
                f"Rank {rank} holds {flat.numel()} elements but rank 0 holds {expected}."
            )

    merged = OrderedDict()
    offset = 0
    for name, shape in tqdm(shapes.items(), desc=desc, leave=False):
        numel = shape.numel()
        chunk = partitioned_numel(numel, world_size)
        merged[name] = torch.cat(
            [per_rank_flats[r].narrow(0, offset, chunk) for r in range(world_size)]
        )[:numel].reshape(shape)
        offset += chunk

    if offset != expected:
        raise ValueError(
            f"Group layout mismatch: consumed {offset} elements per rank but the "
            f"shard holds {expected}. The param_shapes ordering does not match the "
            "flat buffer."
        )
    return merged


def rebuild_fp32_weights(shards, group_shapes, world_size):
    weights = OrderedDict()
    for gi, shapes in enumerate(group_shapes):
        flats = [flat_groups_of(s, len(group_shapes))[gi] for s in shards]
        weights.update(merge_group(flats, shapes, world_size, f"FP32 weights (group {gi})"))
    return weights


def rebuild_adam_state(shards, group_shapes, world_size):
    """Reconstruct ``{fqn: {step, exp_avg, exp_avg_sq}}`` for every trainable param."""
    inner_per_rank = [inner_optim_state(s) for s in shards]
    state_keys = sorted(inner_per_rank[0]["state"].keys())
    if len(state_keys) != len(group_shapes):
        raise ValueError(
            f"Adam state has {len(state_keys)} entries but param_shapes declares "
            f"{len(group_shapes)} param groups. This converter expects DeepSpeed's "
            "per-group flat layout."
        )

    full_state = OrderedDict()
    for gi, shapes in enumerate(group_shapes):
        key = state_keys[gi]
        rank0 = inner_per_rank[0]["state"][key]
        if "exp_avg" not in rank0:
            raise ValueError(f"Adam state entry {key} has no exp_avg; cannot convert.")

        step = rank0.get("step")
        if step is not None and not torch.is_tensor(step):
            step = torch.tensor(step, dtype=torch.float32)

        moments = {}
        for buf in ("exp_avg", "exp_avg_sq"):
            if buf not in rank0:
                continue
            flats = [inner_per_rank[r]["state"][key][buf] for r in range(world_size)]
            moments[buf] = merge_group(flats, shapes, world_size, f"{buf} (group {gi})")

        for name in shapes:
            entry = {buf: tensors[name] for buf, tensors in moments.items()}
            if step is not None:
                entry["step"] = step.clone()
            full_state[name] = entry

    return full_state, inner_per_rank[0].get("param_groups")


def build_param_groups(ds_param_groups, group_shapes):
    """Map DeepSpeed's flat-buffer param groups onto FQN lists.

    DeepSpeed stores ``params: [<flat buffer index>]``, so group membership has
    to come from ``param_shapes`` (which is already grouped) rather than from
    the length of that list.
    """
    groups = []
    for gi, shapes in enumerate(group_shapes):
        hyper = {}
        if ds_param_groups is not None and gi < len(ds_param_groups):
            hyper = {k: v for k, v in ds_param_groups[gi].items() if k != "params"}
        hyper["params"] = list(shapes.keys())
        groups.append(hyper)
    return groups


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_against_saved_weights(ds_dir, fp32_weights, num_samples, min_match):
    """Round reconstructed FP32 masters to BF16 and compare with the saved weights.

    DeepSpeed keeps BF16 params that are a rounded copy of the FP32 masters, so
    a correct reconstruction round-trips to the saved tensors almost exactly.
    """
    index_path = os.path.join(ds_dir, INDEX_NAME)
    single_path = os.path.join(ds_dir, SINGLE_NAME)
    if os.path.isfile(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
    elif os.path.isfile(single_path):
        weight_map = {name: SINGLE_NAME for name in fp32_weights}
    else:
        print("  WARNING: no safetensors found — skipping verification")
        return

    candidates = [n for n in fp32_weights if n in weight_map]
    if not candidates:
        print("  WARNING: no overlapping tensor names — skipping verification")
        return

    rng = random.Random(0)
    sample = rng.sample(candidates, min(num_samples, len(candidates)))
    handles, worst = {}, (float("inf"), None)

    for name in sample:
        shard = weight_map[name]
        if shard not in handles:
            handles[shard] = safe_open(os.path.join(ds_dir, shard), framework="pt")
        reference = handles[shard].get_tensor(name)
        rebuilt = fp32_weights[name].to(reference.dtype)
        match = (rebuilt == reference).float().mean().item()
        if match < worst[0]:
            worst = (match, name)

    print(f"  Verified {len(sample)} sampled tensors; worst BF16 round-trip match: "
          f"{worst[0]:.4%} ({worst[1]})")
    if worst[0] < min_match:
        raise SystemExit(
            f"\nVERIFICATION FAILED: '{worst[1]}' only matches the saved weights for "
            f"{worst[0]:.2%} of its elements (threshold {min_match:.2%}).\n"
            "The reconstructed shard layout is wrong — the optimizer state would be "
            "corrupted. Aborting instead of writing a bad checkpoint."
        )


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def write_metadata(ds_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for name in ("trainer_state.json", "scheduler.pt", "config.json",
                 "generation_config.json", "wandb_config.json"):
        src = os.path.join(ds_dir, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, name))
            print(f"  Copied: {name}")

    exp_cfg = os.path.join(ds_dir, "experiment_cfg")
    dst_cfg = os.path.join(out_dir, "experiment_cfg")
    if os.path.isdir(exp_cfg) and not os.path.exists(dst_cfg):
        shutil.copytree(exp_cfg, dst_cfg)
        print("  Copied: experiment_cfg/")

    rng = glob.glob(os.path.join(ds_dir, "rng_state*.pth"))
    for path in rng:
        shutil.copy2(path, os.path.join(out_dir, os.path.basename(path)))
    if rng:
        print(f"  Copied: {len(rng)} rng_state files")


def link_bf16_weights(ds_dir, out_dir, copy_instead):
    for src in sorted(glob.glob(os.path.join(ds_dir, "model-*.safetensors"))):
        dst = os.path.join(out_dir, os.path.basename(src))
        if os.path.exists(dst):
            continue
        if copy_instead:
            shutil.copy2(src, dst)
        else:
            os.symlink(os.path.abspath(src), dst)
    for name in (INDEX_NAME, SINGLE_NAME):
        src = os.path.join(ds_dir, name)
        if os.path.exists(src) and not os.path.exists(os.path.join(out_dir, name)):
            shutil.copy2(src, os.path.join(out_dir, name))
    print(f"  {'Copied' if copy_instead else 'Linked'} BF16 weights from the DeepSpeed checkpoint")


def write_fp32_weights(ds_dir, out_dir, fp32_weights):
    """Rewrite the safetensors shards with FP32 masters for trainable params.

    Frozen parameters and buffers have no FP32 master, so they are carried over
    from the DeepSpeed checkpoint untouched.
    """
    index_path = os.path.join(ds_dir, INDEX_NAME)
    if os.path.isfile(index_path):
        with open(index_path) as f:
            index = json.load(f)
        weight_map = index["weight_map"]
    elif os.path.isfile(os.path.join(ds_dir, SINGLE_NAME)):
        index, weight_map = None, {n: SINGLE_NAME for n in load_file(
            os.path.join(ds_dir, SINGLE_NAME)).keys()}
    else:
        raise FileNotFoundError(f"No safetensors to rewrite in {ds_dir}")

    shards = OrderedDict()
    for name, shard in weight_map.items():
        shards.setdefault(shard, []).append(name)

    total_size, replaced = 0, 0
    for shard, names in tqdm(shards.items(), desc="Writing FP32 weights"):
        tensors = load_file(os.path.join(ds_dir, shard))
        for name in names:
            if name in fp32_weights:
                tensors[name] = fp32_weights[name].contiguous()
                replaced += 1
        total_size += sum(t.numel() * t.element_size() for t in tensors.values())
        save_file(tensors, os.path.join(out_dir, shard), metadata={"format": "pt"})
        del tensors

    if index is not None:
        index = dict(index)
        index["metadata"] = {**index.get("metadata", {}), "total_size": total_size}
        with open(os.path.join(out_dir, INDEX_NAME), "w") as f:
            json.dump(index, f, indent=2)

    print(f"  Wrote {len(shards)} shards, {replaced} tensors upgraded to FP32 "
          f"({total_size / 1024**3:.1f} GB total)")


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Convert a DeepSpeed ZeRO-3 checkpoint for FSDP2")
    parser.add_argument("--ds-ckpt-dir", required=True,
                        help="DeepSpeed checkpoint directory (e.g. checkpoint-STEP)")
    parser.add_argument("--output-dir", required=True,
                        help="Destination for the FSDP2-compatible checkpoint")
    parser.add_argument("--weights", choices=("fp32", "link", "copy"), default="fp32",
                        help="fp32: rewrite safetensors from the FP32 masters (exact resume, 2x "
                             "disk). link/copy: reuse DeepSpeed's BF16 weights.")
    parser.add_argument("--skip-optimizer", action="store_true",
                        help="Only write weights and metadata")
    parser.add_argument("--verify-samples", type=int, default=32,
                        help="How many tensors to check against the saved weights (0 disables)")
    parser.add_argument("--min-match", type=float, default=0.98,
                        help="Minimum BF16 round-trip agreement required to accept the layout")
    args = parser.parse_args()

    ds_dir = os.path.abspath(args.ds_ckpt_dir)
    out_dir = os.path.abspath(args.output_dir)
    if not os.path.isdir(ds_dir):
        sys.exit(f"ERROR: DeepSpeed checkpoint not found: {ds_dir}")

    step_dirs = sorted(glob.glob(os.path.join(ds_dir, "global_step*")))
    if not step_dirs:
        sys.exit(f"ERROR: no global_step* directory inside {ds_dir}")
    ds_optim_dir = step_dirs[-1]

    print("=" * 72)
    print("DeepSpeed ZeRO-3 → FSDP2 checkpoint conversion")
    print("=" * 72)
    print(f"  Source: {ds_dir}")
    print(f"  Shards: {ds_optim_dir}")
    print(f"  Output: {out_dir}")

    print("\n=== Step 1: metadata ===")
    write_metadata(ds_dir, out_dir)

    print("\n=== Step 2: reading DeepSpeed shards ===")
    group_shapes = read_param_groups_shapes(ds_optim_dir)
    total_params = sum(len(g) for g in group_shapes)
    total_numel = sum(s.numel() for g in group_shapes for s in g.values())
    print(f"  Param groups: {len(group_shapes)} "
          f"({', '.join(str(len(g)) for g in group_shapes)} params)")
    print(f"  Trainable parameters: {total_params} ({total_numel:,} elements)")

    shards, world_size = load_optim_shards(ds_optim_dir)
    print(f"  World size: {world_size}")

    print("\n=== Step 3: rebuilding FP32 master weights ===")
    fp32_weights = rebuild_fp32_weights(shards, group_shapes, world_size)
    print(f"  Rebuilt {len(fp32_weights)} tensors")

    if args.verify_samples > 0:
        print("\n=== Step 4: verifying shard layout ===")
        verify_against_saved_weights(ds_dir, fp32_weights, args.verify_samples, args.min_match)
    else:
        print("\n=== Step 4: verification skipped ===")

    print("\n=== Step 5: writing model weights ===")
    if args.weights == "fp32":
        write_fp32_weights(ds_dir, out_dir, fp32_weights)
    else:
        link_bf16_weights(ds_dir, out_dir, copy_instead=args.weights == "copy")
    del fp32_weights

    if args.skip_optimizer:
        print("\n=== Optimizer conversion skipped ===")
        return

    print("\n=== Step 6: rebuilding Adam optimizer state ===")
    full_state, ds_param_groups = rebuild_adam_state(shards, group_shapes, world_size)
    param_groups = build_param_groups(ds_param_groups, group_shapes)
    with_moments = sum(1 for v in full_state.values() if "exp_avg" in v)
    print(f"  Parameters with Adam moments: {with_moments}/{total_params}")
    for gi, group in enumerate(param_groups):
        extras = {k: v for k, v in group.items() if k in ("lr", "weight_decay", "betas")}
        print(f"  Group {gi}: {len(group['params'])} params, {extras}")

    optim_path = os.path.join(out_dir, "optimizer.pt")
    print(f"  Saving {optim_path} …")
    torch.save({"state": full_state, "param_groups": param_groups}, optim_path)
    print(f"  Saved optimizer.pt ({os.path.getsize(optim_path) / 1024**3:.2f} GB)")

    print("\n" + "=" * 72)
    print("Conversion complete.")
    print(f"  Resume with: OUTPUT_DIR={os.path.dirname(out_dir)} "
          "sbatch scripts/train/submit_hand_pretrain_fsdp2.sh")


if __name__ == "__main__":
    main()
