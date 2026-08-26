#!/usr/bin/env python3
"""Sanity-check a directory produced by export_fsdp2_dcp_to_hf.py.

The structural pass reads only safetensors headers (mmap, no tensor data), so it
stays cheap even on an 86 GB export. It verifies that the index and the shards
agree, that every shard opens, and that scalar params listed in
fsdp2_export_meta.json came back as 0-d -- inference code rejects them if they
stay 1-d.

--against-dcp adds the check the export script itself does not do: reload the
source DCP checkpoint and compare every tensor element-wise. With --dtype keep
the export is a pure repackaging, so the bar is bit-exact equality. This needs
roughly the size of the model in RAM (~90 GB), so run it on a compute node.

Usage:
    python scripts/tools/verify_exported_hf_ckpt.py <export_dir>
    python scripts/tools/verify_exported_hf_ckpt.py <export_dir> --meta <checkpoint_dir>
    python scripts/tools/verify_exported_hf_ckpt.py <ckpt_dir> --against-dcp
"""

import argparse
import glob
import json
import os
import sys

from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_fsdp2_dcp_to_hf import load_dcp_state_dict  # noqa: E402

INDEX_NAME = "model.safetensors.index.json"
META_NAME = "fsdp2_export_meta.json"


def compare_against_dcp(ckpt_dir, weight_map, meta_dir):
    """Compare every exported tensor with the DCP checkpoint it came from."""
    import torch

    dcp_dir = os.path.join(ckpt_dir, "model_dcp")
    if not os.path.isfile(os.path.join(dcp_dir, ".metadata")):
        return [f"--against-dcp: no DCP checkpoint at {dcp_dir}"]

    print()
    print(f"comparing against {dcp_dir} (loading ~90 GB, takes a few minutes) …")
    reference = load_dcp_state_dict(dcp_dir)
    print(f"  DCP holds {len(reference)} tensors")

    meta_path = os.path.join(meta_dir, META_NAME)
    promoted = set()
    if os.path.isfile(meta_path):
        promoted = set(json.load(open(meta_path)).get("promoted_scalar_params", []))

    problems = []
    identical = squeezed = 0
    worst_key, worst_diff = None, 0.0

    # Group by shard so each file is opened once rather than per tensor.
    by_shard = {}
    for key, filename in weight_map.items():
        by_shard.setdefault(filename, []).append(key)

    for filename in sorted(by_shard):
        with safe_open(filename, framework="pt") as f:
            for key in by_shard[filename]:
                if key not in reference:
                    problems.append(f"exported key absent from DCP: {key}")
                    continue
                got = f.get_tensor(key)
                want = reference[key]
                if key in promoted and want.shape == torch.Size([1]):
                    want = want.squeeze(0)
                    squeezed += 1
                if got.shape != want.shape:
                    problems.append(f"{key}: shape {tuple(got.shape)} != DCP {tuple(want.shape)}")
                    continue
                if got.dtype != want.dtype:
                    problems.append(f"{key}: dtype {got.dtype} != DCP {want.dtype}")
                    continue
                if torch.equal(got, want):
                    identical += 1
                else:
                    diff = (got.float() - want.float()).abs().max().item()
                    worst_diff, worst_key = max((worst_diff, worst_key), (diff, key))
                    problems.append(f"{key}: values differ, max |delta| = {diff:g}")

    only_in_dcp = set(reference) - set(weight_map)
    if only_in_dcp:
        problems.append(f"{len(only_in_dcp)} DCP tensors missing from the export, "
                        f"e.g. {sorted(only_in_dcp)[:3]}")

    print(f"  bit-exact  : {identical}/{len(weight_map)} tensors")
    print(f"  0-d restored: {squeezed} promoted scalars")
    if worst_key:
        print(f"  worst diff : {worst_key} max |delta| = {worst_diff:g}")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export_dir")
    ap.add_argument("--meta", default=None,
                    help=f"Directory holding {META_NAME} (default: export_dir)")
    ap.add_argument("--against-dcp", default=None, nargs="?", const="",
                    metavar="CKPT_DIR",
                    help="Also compare every tensor against the source DCP checkpoint. "
                         "Defaults to export_dir (in-place export); pass a directory "
                         "if model_dcp/ lives elsewhere. Needs ~90 GB RAM.")
    args = ap.parse_args()

    # Resolve before chdir, otherwise relative paths would be read as relative to
    # export_dir.
    meta_dir = os.path.abspath(args.meta or args.export_dir)
    dcp_source = (os.path.abspath(args.against_dcp or args.export_dir)
                  if args.against_dcp is not None else None)
    os.chdir(args.export_dir)
    problems = []

    index = json.load(open(INDEX_NAME))
    weight_map = index["weight_map"]
    claimed_size = index["metadata"]["total_size"]
    print(f"index      : {len(weight_map)} keys, total_size {claimed_size / 1024**3:.1f} GiB")

    shards = sorted(glob.glob("model-*.safetensors"))
    on_disk_bytes = sum(os.path.getsize(f) for f in shards)
    keys, dtypes = set(), {}
    for filename in shards:
        with safe_open(filename, framework="pt") as f:
            for key in f.keys():
                keys.add(key)
                dtypes[str(f.get_slice(key).get_dtype())] = dtypes.get(
                    str(f.get_slice(key).get_dtype()), 0) + 1
    print(f"shards     : {len(shards)} files, {len(keys)} tensors, "
          f"{on_disk_bytes / 1024**3:.1f} GiB on disk")
    print(f"dtypes     : {dtypes}")

    missing = set(weight_map) - keys
    extra = keys - set(weight_map)
    if missing:
        problems.append(f"{len(missing)} keys in index but not in any shard, e.g. {sorted(missing)[:3]}")
    if extra:
        problems.append(f"{len(extra)} keys in shards but not in index, e.g. {sorted(extra)[:3]}")
    if not missing and not extra:
        print("index/shard: consistent, no missing or orphan keys")

    for key, filename in weight_map.items():
        if not os.path.isfile(filename):
            problems.append(f"index points at missing file {filename} (key {key})")
            break
    else:
        print("index/files: every weight_map target exists")

    meta_path = os.path.join(meta_dir, META_NAME)
    if os.path.isfile(meta_path):
        promoted = json.load(open(meta_path)).get("promoted_scalar_params", [])
        for name in promoted:
            filename = weight_map.get(name)
            if filename is None:
                problems.append(f"promoted scalar {name} absent from export")
                continue
            with safe_open(filename, framework="pt") as f:
                tensor = f.get_tensor(name)
            status = "ok" if tensor.ndim == 0 else "STILL 1-D"
            print(f"scalar     : {name} ndim={tensor.ndim} value={tensor.item():.6f} [{status}]")
            if tensor.ndim != 0:
                problems.append(f"{name} was not restored to 0-d")
    else:
        print(f"scalar     : no {META_NAME} found, skipping 0-d check")

    if os.path.isfile("config.json"):
        config = json.load(open("config.json"))
        print(f"config.json: {len(config)} top-level keys")
    else:
        problems.append("no config.json — from_pretrained will not work here")

    if dcp_source is not None:
        problems.extend(compare_against_dcp(dcp_source, weight_map, meta_dir))

    print()
    if problems:
        for p in problems:
            print(f"FAIL: {p}")
        sys.exit(1)
    print("VERIFY OK")


if __name__ == "__main__":
    main()
