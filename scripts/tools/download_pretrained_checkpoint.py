#!/usr/bin/env python3
"""Download one of the four WE-Dream pretraining mirrors on ModelScope.

For the complete release, including action-free pretraining and the G1 model,
use the Hugging Face download commands in docs/CHECKPOINTS.md.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path, PurePosixPath
import re
import struct


# Pin audited releases so later repository edits cannot change this download.
CHECKPOINTS = {
    "we-dream-hand-2kh": "beab56bbc0aaf0652a34ea300b37bba62bd622c9",
    "we-dream-latent-2kh": "049654c08c8c4c41eaec29ca9b404a247de1d504",
    "we-dream-latent-5kh": "c0b6945469da5c8d3d8b08c47247cecd6871bd07",
    "we-dream-latent-10kh": "96e98e44574e1f502104236cd4dd2a938136316e",
}
REQUIRED = {
    "config.json",
    "model.safetensors.index.json",
    "experiment_cfg/conf.yaml",
    "experiment_cfg/metadata.json",
}
SHARD = re.compile(r"model-\d{5}-of-\d{5}\.safetensors\Z")


def safe_path(root, relative):
    relative = PurePosixPath(relative)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"Unsafe checkpoint path: {relative}")
    target = root.joinpath(*relative.parts)
    for parent in (target, *target.parents):
        if parent == root:
            break
        if parent.is_symlink():
            raise ValueError(f"Checkpoint path contains a symlink: {parent}")
    return target


def read_index(root):
    index = json.loads(safe_path(root, "model.safetensors.index.json").read_text())
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Checkpoint index has no tensor mapping")
    for shard in weight_map.values():
        if not isinstance(shard, str) or not SHARD.fullmatch(shard):
            raise ValueError(f"Unexpected weight shard: {shard}")
        safe_path(root, shard)
    return index


def validate_checkpoint(root):
    """Check index/header agreement without allocating model tensors."""
    for relative in REQUIRED:
        if not safe_path(root, relative).is_file():
            raise FileNotFoundError(f"Missing checkpoint file: {relative}")
    for relative in ["config.json", "experiment_cfg/metadata.json"]:
        if not json.loads(safe_path(root, relative).read_text()):
            raise ValueError(f"Empty checkpoint configuration: {relative}")
    if not safe_path(root, "experiment_cfg/conf.yaml").read_text().strip():
        raise ValueError("Empty experiment configuration")
    index = read_index(root)
    seen = {}
    total_bytes = 0
    for name in sorted(set(index["weight_map"].values())):
        path = safe_path(root, name)
        with path.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ValueError(f"Truncated safetensors file: {name}")
            header_size = struct.unpack("<Q", prefix)[0]
            if not 0 < header_size <= 16 * 1024 * 1024:
                raise ValueError(f"Invalid safetensors header: {name}")
            header = json.loads(stream.read(header_size))
        spans = []
        for key, tensor in header.items():
            if key == "__metadata__":
                continue
            if key in seen or index["weight_map"].get(key) != name:
                raise ValueError(f"Tensor/index mismatch: {key}")
            seen[key] = name
            start, end = tensor["data_offsets"]
            if start < 0 or end < start:
                raise ValueError(f"Invalid tensor offsets: {key}")
            spans.append((start, end))
        end_of_data = 0
        for start, end in sorted(spans):
            if start != end_of_data:
                raise ValueError(f"Noncontiguous tensor data: {name}")
            end_of_data = end
        if path.stat().st_size != 8 + header_size + end_of_data:
            raise ValueError(f"Incomplete safetensors file: {name}")
        total_bytes += end_of_data
    if seen != index["weight_map"]:
        raise ValueError("Checkpoint index references missing tensors")
    if index.get("metadata", {}).get("total_size") != total_bytes:
        raise ValueError("Checkpoint index total size does not match its weights")
    return len(seen)


def download_entry(api, repo_id, revision, root, entry):
    target = safe_path(root, entry["Path"])
    path = Path(api.download_file(
        repo_id,
        repo_type="model",
        file_path=entry["Path"],
        revision=revision,
        local_dir=root,
        expected_sha256=entry["Sha256"],
    ))
    if path.resolve() != target or path.stat().st_size != entry["Size"]:
        raise ValueError(f"Incomplete or misplaced download: {entry['Path']}")


def run(args, api):
    root = Path(args.checkpoint_root).expanduser() / args.checkpoint
    if root.is_symlink():
        raise ValueError(f"Checkpoint destination is a symlink: {root}")
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve()
    marker = safe_path(root, ".download/release.json")
    # A failed rerun must not leave a stale success marker.
    marker.unlink(missing_ok=True)
    repo_id = "Boqian_Li/" + args.checkpoint
    revision = CHECKPOINTS[args.checkpoint]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Checkpoint release is not pinned to a verified commit")
    print(f"Listing {repo_id}@{revision[:8]} ...", flush=True)
    entries = api.legacy.list_repo_files(repo_id, "model", revision=revision, recursive=True)
    selected = {}
    for entry in entries:
        if entry["Type"] != "blob":
            continue
        relative = entry["Path"]
        if relative not in REQUIRED | {"README.md"} and not SHARD.fullmatch(relative):
            continue
        safe_path(root, relative)
        if (relative in selected or not re.fullmatch(r"[0-9a-f]{64}", entry.get("Sha256", ""))
                or not isinstance(entry.get("Size"), int) or entry["Size"] <= 0):
            raise ValueError(f"Invalid checkpoint listing: {relative}")
        selected[relative] = entry
    if not REQUIRED.issubset(selected):
        raise ValueError("Incomplete checkpoint listing; check access approval and token")
    print(f"Downloading {sum(e['Size'] for e in selected.values()) / 1e9:.1f} GB to {root}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        try:
            for _ in pool.map(
                lambda entry: download_entry(api, repo_id, revision, root, entry),
                [selected[name] for name in sorted(REQUIRED)],
            ):
                pass
            index = read_index(root)
            shards = set(index["weight_map"].values())
            available = {name for name in selected if SHARD.fullmatch(name)}
            if shards != available:
                raise ValueError("Checkpoint index and remote shard listing disagree")
            remaining = [entry for name, entry in selected.items() if name not in REQUIRED]
            for _ in pool.map(lambda entry: download_entry(api, repo_id, revision, root, entry), remaining):
                pass
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    tensors = validate_checkpoint(root)
    marker.parent.mkdir(parents=True, exist_ok=True)
    temporary = safe_path(root, ".download/release.json.tmp")
    temporary.write_text(json.dumps({"repo_id": repo_id, "revision": revision, "step": 50000}, indent=2) + "\n")
    temporary.replace(marker)
    print(f"Ready: {root} ({tensors:,} tensors)", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", choices=["all", *CHECKPOINTS])
    parser.add_argument("--checkpoint-root", default="checkpoints", help="Parent directory (default: checkpoints)")
    parser.add_argument("--workers", type=int, default=os.environ.get("MAX_WORKERS", "128"),
                        help="Concurrent file downloads (default: MAX_WORKERS or 128)")
    parser.add_argument("--endpoint", default=os.environ.get("MODELSCOPE_ENDPOINT", "https://modelscope.ai"))
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers / MAX_WORKERS must be positive")
    return args


def run_selected(args, api):
    names = CHECKPOINTS if args.checkpoint == "all" else [args.checkpoint]
    for name in names:
        run(argparse.Namespace(**{**vars(args), "checkpoint": name}), api)


def main():
    args = parse_args()
    try:
        from modelscope_hub import HubApi
    except ImportError:
        raise SystemExit("Install the download dependency: python -m pip install modelscope-hub==0.4.6") from None
    run_selected(args, HubApi(endpoint=args.endpoint, token=os.environ.get("MODELSCOPE_API_TOKEN")))


if __name__ == "__main__":
    main()
