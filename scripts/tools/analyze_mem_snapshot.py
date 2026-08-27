"""Summarise a torch CUDA memory snapshot by allocation call site.

An OOM traceback gives one number -- "76.17 GiB is allocated by PyTorch" -- and
no way to act on it. The snapshot written by ``_dump_snapshot`` carries every
live block together with the Python stack that allocated it, so grouping live
bytes by the deepest frame inside this repo turns that one number into a
ranked list of what to attack.

    python scripts/tools/analyze_mem_snapshot.py <snapshot.pickle> [--top N]
"""

import argparse
import pickle
from collections import defaultdict

GIB = 1024 ** 3
MIB = 1024 ** 2

# Frames from torch, dynamo-generated code and the stdlib say "an allocation
# happened during backward", which is true of nearly everything here; the
# interesting attribution is the innermost frame we actually own.
SKIP_MARKERS = (
    "site-packages/torch/",
    "<eval_with_key>",
    "/torch/_dynamo/",
    "/torch/_inductor/",
)


def owning_frame(frames: list[dict]) -> str:
    for frame in frames:
        filename = frame.get("filename", "")
        if not any(marker in filename for marker in SKIP_MARKERS):
            short = filename.split("DreamZero-private/")[-1]
            return f"{short}:{frame.get('line')} in {frame.get('name')}"
    if frames:
        head = frames[0]
        return f"{head.get('filename', '?').split('/')[-1]}:{head.get('line')} in {head.get('name')}"
    return "<no stack>"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot")
    parser.add_argument("--top", type=int, default=25)
    args = parser.parse_args()

    with open(args.snapshot, "rb") as handle:
        snapshot = pickle.load(handle)

    by_site: dict[str, list[int]] = defaultdict(list)
    total_active = 0
    total_reserved = 0
    pool_reserved = 0

    for segment in snapshot["segments"]:
        total_reserved += segment["total_size"]
        # (0, 0) is the general allocator; any other pool id is a CUDA Graph
        # private pool, reserved for the whole run and never handed back.
        if tuple(segment.get("segment_pool_id") or (0, 0)) != (0, 0):
            pool_reserved += segment["total_size"]
        for block in segment["blocks"]:
            if block["state"] != "active_allocated":
                continue
            total_active += block["size"]
            frames = block.get("frames") or []
            by_site[owning_frame(frames)].append(block["size"])

    print(f"snapshot: {args.snapshot}")
    print(f"reserved total : {total_reserved / GIB:7.2f} GiB")
    print(f"  of which in private (CUDA Graph) pools: {pool_reserved / GIB:6.2f} GiB")
    print(f"live allocated : {total_active / GIB:7.2f} GiB")
    print(f"distinct call sites: {len(by_site)}")
    print()
    print(f"{'GiB':>8} {'blocks':>8}  {'largest MiB':>11}  call site")

    ranked = sorted(by_site.items(), key=lambda kv: -sum(kv[1]))
    for site, sizes in ranked[: args.top]:
        print(
            f"{sum(sizes) / GIB:8.2f} {len(sizes):8d}  {max(sizes) / MIB:11.1f}  {site}"
        )


if __name__ == "__main__":
    main()
