#!/usr/bin/env python3
"""Merge per-task LeRobot/GEAR datasets into one shuffled multi-task dataset.

The input root is expected to contain one LeRobot dataset per child directory.
This script creates a real merged dataset: episode/frame/task indices are made
globally unique, parquet files are rewritten, and videos are renamed into the
merged layout. Source datasets are never modified.

Episode ordering is stratified by instruction before merged episode indices are
assigned. Consequently, sorting by episode_index later (for example when GEAR
metadata is regenerated) preserves the cross-task ordering.

By default, q01/q99 normalization bounds preserve the effective behavior of the
original multi-root loader: q01 is the minimum source q01 and q99 is the maximum
source q99. Use --quantile-mode global to keep quantiles recomputed over the
physically merged rows instead.

Example:

  python \\
    scripts/data/merge_lerobot_multitask.py \\
    --input-root data/g1/tasks \\
    --output-root data/g1_sonic_lerobot_we-dream-release \\
    --mapping-json data/g1/task_mapping.json \\
    --seed 42 --video-mode hardlink
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


@dataclass(frozen=True)
class EpisodeRef:
    dataset_name: str
    dataset_path: Path
    source_episode_index: int
    length: int
    task: str
    parquet_path: Path
    video_paths: dict[str, Path]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--mapping-json",
        type=Path,
        default=None,
        help="Optional subdirectory-to-instruction mapping. When set, only its keys are merged.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--ordering",
        choices=("stratified", "random", "sequential"),
        default="stratified",
        help="Episode ordering before merged episode indices are assigned.",
    )
    parser.add_argument(
        "--video-mode",
        choices=("hardlink", "copy"),
        default="hardlink",
        help="Hardlink avoids duplicating local video storage; copy also works across filesystems.",
    )
    parser.add_argument("--chunk-size", type=int, default=None, help="Default: use the source chunk size.")
    parser.add_argument(
        "--num-steps-per-shard",
        type=int,
        default=10_000,
        help="Used only to report expected training-shard task diversity.",
    )
    parser.add_argument("--parquet-compression", default="snappy")
    parser.add_argument(
        "--quantile-mode",
        choices=("mixture-minmax", "global"),
        default="mixture-minmax",
        help=(
            "Normalization bounds. 'mixture-minmax' preserves the existing multi-root "
            "loader semantics; 'global' uses quantiles recomputed over all merged rows."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and preview ordering only.")
    return parser.parse_args()


def read_json(path: Path) -> Any:
    with path.open() as f:
        return json.load(f)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(value, f, indent=2)


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def source_dataset_names(input_root: Path, mapping_path: Path | None) -> tuple[list[str], dict[str, str] | None]:
    if mapping_path is not None:
        mapping = read_json(mapping_path)
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"Mapping must be a non-empty JSON object: {mapping_path}")
        if not all(isinstance(k, str) and isinstance(v, str) and v for k, v in mapping.items()):
            raise ValueError(f"Mapping keys and values must be non-empty strings: {mapping_path}")
        return list(mapping), mapping

    names = sorted(
        path.name
        for path in input_root.iterdir()
        if path.is_dir() and (path / "meta/info.json").is_file()
    )
    if not names:
        raise ValueError(f"No child LeRobot datasets found under {input_root}")
    return names, None


def format_episode_path(template: str, episode_index: int, chunk_size: int, **kwargs: Any) -> str:
    return template.format(
        episode_chunk=episode_index // chunk_size,
        episode_index=episode_index,
        **kwargs,
    )


def load_sources(
    input_root: Path,
    names: list[str],
    expected_mapping: dict[str, str] | None,
) -> tuple[list[EpisodeRef], dict[str, Any]]:
    episodes: list[EpisodeRef] = []
    reference: dict[str, Any] | None = None
    compatibility_keys = ("codebase_version", "robot_type", "fps", "data_path", "video_path", "features")

    for position, name in enumerate(names, 1):
        dataset_path = input_root / name
        meta = dataset_path / "meta"
        if not dataset_path.is_dir():
            raise FileNotFoundError(f"Mapped source dataset does not exist: {dataset_path}")

        required = (
            meta / "info.json",
            meta / "episodes.jsonl",
            meta / "tasks.jsonl",
            meta / "modality.json",
            meta / "embodiment.json",
            meta / "g1_sonic_mapping.json",
        )
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"{name} is missing metadata files: {missing}")

        info = read_json(meta / "info.json")
        modality = read_json(meta / "modality.json")
        embodiment = read_json(meta / "embodiment.json")
        source_mapping = read_json(meta / "g1_sonic_mapping.json")
        ep_meta = read_jsonl(meta / "episodes.jsonl")
        chunk_size = int(info.get("chunks_size", 1000))
        video_keys = [key for key, feature in info["features"].items() if feature.get("dtype") == "video"]
        if not video_keys:
            raise ValueError(f"{name} has no video features")

        current_reference = {
            "info": {key: info.get(key) for key in compatibility_keys},
            "chunks_size": chunk_size,
            "modality": modality,
            "embodiment": embodiment,
            "source_mapping": source_mapping,
            "source_info": info,
            "source_dataset": dataset_path,
        }
        if reference is None:
            reference = current_reference
        else:
            for key in ("info", "modality", "embodiment", "source_mapping"):
                if canonical(current_reference[key]) != canonical(reference[key]):
                    raise ValueError(f"Incompatible {key} metadata between {names[0]} and {name}")

        seen_indices: set[int] = set()
        for ep in ep_meta:
            ep_idx = int(ep["episode_index"])
            if ep_idx in seen_indices:
                raise ValueError(f"Duplicate episode_index={ep_idx} in {name}/meta/episodes.jsonl")
            seen_indices.add(ep_idx)
            tasks = [str(task) for task in ep.get("tasks", []) if str(task)]
            if len(tasks) != 1:
                raise ValueError(f"Expected exactly one task for {name}/episode_{ep_idx:06d}, got {tasks}")
            task = tasks[0]
            if expected_mapping is not None and task != expected_mapping[name]:
                raise ValueError(
                    f"Task mismatch for {name}: episodes.jsonl has {task!r}, "
                    f"mapping has {expected_mapping[name]!r}"
                )

            parquet_path = dataset_path / format_episode_path(
                info["data_path"], ep_idx, chunk_size
            )
            videos = {
                key: dataset_path
                / format_episode_path(info["video_path"], ep_idx, chunk_size, video_key=key)
                for key in video_keys
            }
            missing_payload = [str(parquet_path)] if not parquet_path.is_file() else []
            missing_payload.extend(str(path) for path in videos.values() if not path.is_file())
            if missing_payload:
                raise FileNotFoundError(f"Missing payload for {name}/episode_{ep_idx:06d}: {missing_payload}")

            episodes.append(
                EpisodeRef(
                    dataset_name=name,
                    dataset_path=dataset_path,
                    source_episode_index=ep_idx,
                    length=int(ep["length"]),
                    task=task,
                    parquet_path=parquet_path,
                    video_paths=videos,
                )
            )

        if len(ep_meta) != int(info["total_episodes"]):
            raise ValueError(
                f"Episode count mismatch for {name}: episodes.jsonl={len(ep_meta)}, "
                f"info.json={info['total_episodes']}"
            )
        print(f"[source {position:02d}/{len(names)}] {name}: {len(ep_meta)} episodes")

    if reference is None or not episodes:
        raise ValueError("No episodes found")
    return episodes, reference


def order_episodes(episodes: list[EpisodeRef], ordering: str, seed: int) -> list[EpisodeRef]:
    rng = random.Random(seed)
    if ordering == "sequential":
        return list(episodes)
    if ordering == "random":
        result = list(episodes)
        rng.shuffle(result)
        return result

    by_task: dict[str, list[EpisodeRef]] = {}
    for episode in episodes:
        by_task.setdefault(episode.task, []).append(episode)

    scored: list[tuple[float, float, EpisodeRef]] = []
    for task in sorted(by_task):
        task_episodes = by_task[task]
        rng.shuffle(task_episodes)
        count = len(task_episodes)
        # Spread each task approximately uniformly over [0, 1). The jitter makes
        # the order random while avoiding the long same-task tail of naive rounds.
        for index, episode in enumerate(task_episodes):
            score = (index + rng.random()) / count
            scored.append((score, rng.random(), episode))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [episode for _, _, episode in scored]


def task_indices_for_order(episodes: list[EpisodeRef]) -> dict[str, int]:
    result: dict[str, int] = {}
    for episode in episodes:
        result.setdefault(episode.task, len(result))
    return result


def simulated_shards(episodes: list[EpisodeRef], num_steps_per_shard: int) -> list[list[EpisodeRef]]:
    total_steps = sum(episode.length for episode in episodes)
    num_shards = math.ceil(total_steps / num_steps_per_shard)
    cutoffs = np.linspace(0, total_steps, num_shards + 1)[1:]
    shards: list[list[EpisodeRef]] = [[]]
    current_steps = 0
    cutoff_index = 0
    for episode in episodes:
        shards[-1].append(episode)
        current_steps += episode.length
        if cutoff_index < num_shards - 1 and current_steps > cutoffs[cutoff_index]:
            shards.append([])
            cutoff_index += 1
    return shards


def report_order(episodes: list[EpisodeRef], num_steps_per_shard: int) -> None:
    tasks = {episode.task for episode in episodes}
    total_steps = sum(episode.length for episode in episodes)
    shards = simulated_shards(episodes, num_steps_per_shard)
    unique_tasks = [len({episode.task for episode in shard}) for shard in shards]
    episodes_per_shard = [len(shard) for shard in shards]
    print("\n[preview]")
    print(f"  episodes: {len(episodes)}")
    print(f"  unique tasks: {len(tasks)}")
    print(f"  frames: {total_steps}")
    print(f"  expected shards at {num_steps_per_shard} steps: {len(shards)}")
    print(
        "  unique tasks/shard min/mean/max: "
        f"{min(unique_tasks)}/{np.mean(unique_tasks):.2f}/{max(unique_tasks)}"
    )
    print(
        "  episodes/shard min/mean/max: "
        f"{min(episodes_per_shard)}/{np.mean(episodes_per_shard):.2f}/{max(episodes_per_shard)}"
    )


def replace_int64_column(table: pa.Table, name: str, values: np.ndarray) -> pa.Table:
    if name not in table.column_names:
        raise ValueError(f"Missing required parquet column: {name}")
    field_index = table.schema.get_field_index(name)
    return table.set_column(field_index, name, pa.array(values, type=pa.int64()))


def link_or_copy(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copy2(source, destination)
        return
    try:
        os.link(source, destination)
    except OSError as error:
        print(f"[warn] hardlink failed ({error}); copying {source}")
        shutil.copy2(source, destination)


def rewrite_episode(
    episode: EpisodeRef,
    destination: Path,
    merged_episode_index: int,
    merged_frame_offset: int,
    task_index: int,
    chunk_size: int,
    video_mode: str,
    compression: str,
    info: dict[str, Any],
) -> None:
    table = pq.read_table(episode.parquet_path)
    if table.num_rows != episode.length:
        raise ValueError(
            f"Length mismatch for {episode.parquet_path}: parquet={table.num_rows}, "
            f"episodes.jsonl={episode.length}"
        )
    if "annotation.task" not in table.column_names:
        raise ValueError(f"Missing annotation.task in {episode.parquet_path}")
    parquet_tasks = [value.as_py() for value in pc.unique(table["annotation.task"])]
    if parquet_tasks != [episode.task]:
        raise ValueError(
            f"Task mismatch in {episode.parquet_path}: parquet={parquet_tasks}, metadata={episode.task!r}"
        )

    length = table.num_rows
    table = replace_int64_column(
        table, "episode_index", np.full(length, merged_episode_index, dtype=np.int64)
    )
    table = replace_int64_column(table, "frame_index", np.arange(length, dtype=np.int64))
    table = replace_int64_column(
        table,
        "index",
        np.arange(merged_frame_offset, merged_frame_offset + length, dtype=np.int64),
    )
    table = replace_int64_column(table, "task_index", np.full(length, task_index, dtype=np.int64))

    chunk = merged_episode_index // chunk_size
    parquet_out = destination / format_episode_path(
        info["data_path"], merged_episode_index, chunk_size
    )
    parquet_out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, parquet_out, compression=compression)

    for video_key, source_video in episode.video_paths.items():
        video_out = destination / format_episode_path(
            info["video_path"], merged_episode_index, chunk_size, video_key=video_key
        )
        link_or_copy(source_video, video_out, video_mode)


def build_info(
    reference_info: dict[str, Any],
    total_episodes: int,
    total_frames: int,
    total_tasks: int,
    chunk_size: int,
) -> dict[str, Any]:
    info = copy.deepcopy(reference_info)
    info["total_episodes"] = total_episodes
    info["total_frames"] = total_frames
    info["total_tasks"] = total_tasks
    info["chunks_size"] = chunk_size
    info["splits"] = {"train": f"0:{total_episodes}"}
    return info


def run_gear_conversion(destination: Path, reference: dict[str, Any]) -> None:
    modality = reference["modality"]
    embodiment = reference["embodiment"]
    state_keys = {
        name: [int(value["start"]), int(value["end"])]
        for name, value in modality["state"].items()
    }
    action_keys = {
        name: [int(value["start"]), int(value["end"])]
        for name, value in modality["action"].items()
    }
    non_absolute = [
        name
        for section in ("state", "action")
        for name, value in modality[section].items()
        if not value.get("absolute", True)
    ]
    annotation_values = list(modality.get("annotation", {}).values())
    task_key = annotation_values[0]["original_key"] if annotation_values else None
    relative_keys = list(reference["source_mapping"].get("relative_action_keys", []))

    gear_script = Path(__file__).resolve().with_name("convert_lerobot_to_gear.py")
    command = [
        sys.executable,
        str(gear_script),
        "--dataset-path",
        str(destination),
        "--embodiment-tag",
        embodiment["embodiment_tag"],
        "--state-keys",
        json.dumps(state_keys, separators=(",", ":")),
        "--action-keys",
        json.dumps(action_keys, separators=(",", ":")),
        "--force",
        "true",
    ]
    if task_key:
        command.extend(("--task-key", task_key))
    if non_absolute:
        command.append("--non-absolute-feature-keys")
        command.extend(non_absolute)
    if relative_keys:
        command.append("--relative-action-keys")
        command.extend(relative_keys)

    print("\n[gear] recomputing merged metadata and statistics")
    subprocess.run(command, check=True)


def preserve_mixture_quantiles(destination: Path, source_paths: list[Path]) -> None:
    """Match LeRobotMixtureDataset's default min/max percentile aggregation."""
    destination_stats_path = destination / "meta/stats.json"
    destination_stats = read_json(destination_stats_path)
    source_stats = [read_json(path / "meta/stats.json") for path in source_paths]

    if any(set(stats) != set(destination_stats) for stats in source_stats):
        raise ValueError("Source stats.json feature keys are incompatible")

    for feature_name, merged_feature_stats in destination_stats.items():
        q01_values = np.asarray([stats[feature_name]["q01"] for stats in source_stats])
        q99_values = np.asarray([stats[feature_name]["q99"] for stats in source_stats])
        if q01_values.ndim < 2 or q99_values.shape != q01_values.shape:
            raise ValueError(f"Incompatible quantile shapes for {feature_name}")
        merged_feature_stats["q01"] = np.min(q01_values, axis=0).tolist()
        merged_feature_stats["q99"] = np.max(q99_values, axis=0).tolist()

    write_json(destination_stats_path, destination_stats)
    print("[stats] preserved multi-root min(q01)/max(q99) normalization bounds")


def validate_output(
    destination: Path,
    episodes: list[EpisodeRef],
    task_to_index: dict[str, int],
) -> None:
    info = read_json(destination / "meta/info.json")
    output_episodes = read_jsonl(destination / "meta/episodes.jsonl")
    output_tasks = read_jsonl(destination / "meta/tasks.jsonl")
    expected_tasks = [
        {"task_index": index, "task": task}
        for task, index in sorted(task_to_index.items(), key=lambda item: item[1])
    ]
    if output_tasks != expected_tasks:
        raise ValueError("Merged tasks.jsonl does not match parquet task_index assignment")
    if len(output_episodes) != len(episodes):
        raise ValueError("Merged episodes.jsonl count mismatch")
    if [ep["tasks"] for ep in output_episodes] != [[episode.task] for episode in episodes]:
        raise ValueError("Merged episodes.jsonl lost the stratified task ordering")
    if sum(ep["length"] for ep in output_episodes) != sum(ep.length for ep in episodes):
        raise ValueError("Merged frame count mismatch")
    if info["total_episodes"] != len(episodes) or info["total_tasks"] != len(task_to_index):
        raise ValueError("Merged info.json totals are inconsistent")


def main() -> None:
    args = parse_args()
    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    mapping_path = args.mapping_json.resolve() if args.mapping_json else None
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input root does not exist: {input_root}")
    if output_root == input_root or input_root in output_root.parents:
        raise ValueError("Output root must not be the input root or a child of it")
    if args.num_steps_per_shard <= 0:
        raise ValueError("--num-steps-per-shard must be positive")

    names, expected_mapping = source_dataset_names(input_root, mapping_path)
    episodes, reference = load_sources(input_root, names, expected_mapping)
    ordered = order_episodes(episodes, args.ordering, args.seed)
    task_to_index = task_indices_for_order(ordered)
    report_order(ordered, args.num_steps_per_shard)
    if args.dry_run:
        print("[dry-run] no files written")
        return

    if output_root.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite to replace it: {output_root}")
    stage = output_root.parent / f".{output_root.name}.partial"
    if stage.exists():
        if not args.overwrite:
            raise FileExistsError(f"Partial output exists; pass --overwrite to replace it: {stage}")
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    source_chunk_size = int(reference["chunks_size"])
    chunk_size = int(args.chunk_size or source_chunk_size)
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")
    total_frames = sum(episode.length for episode in ordered)
    merged_info = build_info(
        reference["source_info"], len(ordered), total_frames, len(task_to_index), chunk_size
    )
    write_json(stage / "meta/info.json", merged_info)
    shutil.copy2(
        reference["source_dataset"] / "meta/g1_sonic_mapping.json",
        stage / "meta/g1_sonic_mapping.json",
    )

    manifest_entries: list[dict[str, Any]] = []
    frame_offset = 0
    for merged_index, episode in enumerate(ordered):
        rewrite_episode(
            episode=episode,
            destination=stage,
            merged_episode_index=merged_index,
            merged_frame_offset=frame_offset,
            task_index=task_to_index[episode.task],
            chunk_size=chunk_size,
            video_mode=args.video_mode,
            compression=args.parquet_compression,
            info=merged_info,
        )
        manifest_entries.append(
            {
                "episode_index": merged_index,
                "source_dataset": episode.dataset_name,
                "source_episode_index": episode.source_episode_index,
                "task_index": task_to_index[episode.task],
                "task": episode.task,
                "length": episode.length,
            }
        )
        frame_offset += episode.length
        if (merged_index + 1) % 25 == 0 or merged_index + 1 == len(ordered):
            print(f"[merge] {merged_index + 1}/{len(ordered)} episodes")

    write_json(
        stage / "meta/merge_manifest.json",
        {
            "input_root": os.path.relpath(input_root, output_root),
            "input_root_relative_to": "dataset_root",
            "source_datasets": names,
            "ordering": args.ordering,
            "seed": args.seed,
            "num_steps_per_shard_preview": args.num_steps_per_shard,
            "video_mode": args.video_mode,
            "quantile_mode": args.quantile_mode,
            "episodes": manifest_entries,
        },
    )
    run_gear_conversion(stage, reference)
    if args.quantile_mode == "mixture-minmax":
        preserve_mixture_quantiles(stage, [input_root / name for name in names])
    validate_output(stage, ordered, task_to_index)

    if output_root.exists():
        shutil.rmtree(output_root)
    os.replace(stage, output_root)
    print("\n[done]")
    print(f"  output: {output_root}")
    print(f"  source datasets: {len(names)}")
    print(f"  unique tasks: {len(task_to_index)}")
    print(f"  episodes: {len(ordered)}")
    print(f"  frames: {total_frames}")


if __name__ == "__main__":
    main()
