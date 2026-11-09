#!/usr/bin/env python3
"""Check prepared G1 data and build one CPU training batch without loading a model."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def validate_files(root: Path) -> dict:
    """Inspect every training episode, keeping only one Parquet file in memory."""
    root = Path(root)
    meta = root / 'meta'
    info, modality, stats, embodiment = [
        json.loads((meta / name).read_text())
        for name in ('info.json', 'modality.json', 'stats.json', 'embodiment.json')
    ]
    if embodiment.get('embodiment_tag') != 'g1_sonic_neck':
        raise ValueError('Expected embodiment_tag=g1_sonic_neck')
    if info.get('fps') != 30:
        raise ValueError('G1 training requires synchronized 30-Hz data')
    slices = {'state': ('observation.state', 45, {'qpos': (0, 29), 'hand_joints': (29, 43), 'neck': (43, 45)}),
              'action': ('action', 80, {'hand_joints': (0, 14), 'neck': (14, 16), 'token': (16, 80)})}
    for kind, (column, dim, fields) in slices.items():
        if info['features'][column]['shape'] != [dim]:
            raise ValueError(f'{column}: expected {dim} dimensions in info.json')
        for key, bounds in fields.items():
            entry = modality[kind][key]
            if (entry.get('original_key'), entry['start'], entry['end']) != (column, *bounds):
                raise ValueError(f'{kind}.{key}: incorrect physical column or slice')
            if not entry.get('absolute', True):
                raise ValueError(f'{kind}.{key}: G1 stores absolute values')
        for key in ('mean', 'std', 'min', 'max', 'q01', 'q99'):
            values = np.asarray(stats[column][key])
            if values.shape != (dim,) or not np.isfinite(values).all():
                raise ValueError(f'{column}: invalid {key} statistics')
        if np.any(np.asarray(stats[column]['q01']) > np.asarray(stats[column]['q99'])):
            raise ValueError(f'{column}: q01 exceeds q99')
        if np.any(np.asarray(stats[column]['std']) < 0):
            raise ValueError(f'{column}: negative standard deviation')
    if modality['video']['head']['original_key'] != 'observation.images.head':
        raise ValueError('Expected video.head -> observation.images.head')
    if modality['annotation']['task']['original_key'] != 'annotation.task':
        raise ValueError('Expected annotation.task -> annotation.task')
    video_feature = info['features']['observation.images.head']
    video_info = video_feature.get('info', video_feature.get('video_info', {}))
    if video_info.get('video.fps') != 30 or not {'height', 'width'}.issubset(video_feature.get('names', [])):
        raise ValueError('Head video metadata must specify height, width and 30 Hz')
    split = info.get('splits', {}).get('train')
    if not isinstance(split, str) or not re.fullmatch(r'[0-9]+:[0-9]+', split):
        raise ValueError('Train split must have the form start:end')
    start, end = map(int, split.split(':'))
    if start >= end:
        raise ValueError('Train split must be nonempty with start < end')
    episodes = read_jsonl(meta / 'episodes.jsonl')
    ids = [ep['episode_index'] for ep in episodes]
    if any(type(ep) is not int or ep < 0 for ep in ids) or len(set(ids)) != len(ids):
        raise ValueError('Episode metadata must contain unique nonnegative integer IDs')
    if len(ids) != info.get('total_episodes'):
        raise ValueError('Episode metadata count does not match info.json total_episodes')
    tasks = read_jsonl(meta / 'tasks.jsonl')
    task_map = {task['task_index']: task['task'] for task in tasks}
    if len(task_map) != len(tasks) or not task_map:
        raise ValueError('tasks.jsonl must contain unique task IDs')
    checked = frames = 0
    for episode in episodes:
        ep = episode['episode_index']
        if not start <= ep < end:
            continue
        fields = dict(episode_index=ep, episode_chunk=ep // info['chunks_size'], video_key='observation.images.head')
        parquet = root / info['data_path'].format(**fields)
        video = root / info['video_path'].format(**fields)
        if not parquet.is_file():
            raise ValueError(f'Episode {ep}: missing Parquet file {parquet}')
        if not video.is_file() or not video.stat().st_size:
            raise ValueError(f'Episode {ep}: missing or empty head-camera video {video}')
        data = pd.read_parquet(parquet)
        required = {'observation.state', 'action', 'annotation.task', 'task_index',
                    'timestamp', 'frame_index', 'episode_index'}
        if missing := required - set(data.columns):
            raise ValueError(f'Episode {ep}: missing Parquet columns {sorted(missing)}')
        n = len(data)
        if n != episode['length'] or n == 0:
            raise ValueError(f'Episode {ep}: expected nonempty data with matching metadata length')
        for column, dim in (('observation.state', 45), ('action', 80)):
            values = np.stack(data[column])
            if values.shape != (n, dim) or not np.isfinite(values).all():
                raise ValueError(f'Episode {ep}: {column} must contain finite [T,{dim}] values')
        prompts = data['annotation.task'].tolist()
        if any(not isinstance(t, str) or not t.strip() for t in prompts) or len(set(prompts)) != 1:
            raise ValueError(f'Episode {ep}: expected one nonempty task instruction')
        if any(marker in prompts[0] for marker in ('<DREAM>', '<LAPA>', '<COTRAIN>')):
            raise ValueError(f'Episode {ep}: task text must not contain routing markers')
        if any(task_map.get(task) != prompt for task, prompt in zip(data['task_index'], prompts)):
            raise ValueError(f'Episode {ep}: task_index does not match tasks.jsonl and annotation.task')
        if not (data['episode_index'] == ep).all():
            raise ValueError(f'Episode {ep}: Parquet episode IDs do not match metadata')
        if not np.array_equal(data['frame_index'], np.arange(n)):
            raise ValueError(f'Episode {ep}: frame_index must be contiguous from zero')
        if 'index' in data and not np.array_equal(data['index'], data['index'].iloc[0] + np.arange(n)):
            raise ValueError(f'Episode {ep}: index must be contiguous within the episode')
        timestamps = data['timestamp'].to_numpy(dtype=float)
        if not np.isfinite(timestamps).all() or not np.allclose(timestamps, np.arange(n) / 30, atol=1e-4, rtol=0):
            raise ValueError(f'Episode {ep}: timestamps must start at zero and follow 30 Hz')
        checked += 1
        frames += n
    if not checked:
        raise ValueError('No episodes in the train split')
    return {'checked_episodes': checked, 'checked_frames': frames}


def training_batch(root: Path, tokenizer_dir: Path) -> dict:
    """Use the shipped recipe, reader, transforms and collator; cache one episode."""
    if not tokenizer_dir.is_dir():
        raise ValueError(f'Local tokenizer not found: {tokenizer_dir}. Set TOKENIZER_DIR or --tokenizer-dir.')
    # All tokenizer loads below use a local directory; no weights are loaded.
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['NO_ALBUMENTATIONS_UPDATE'] = '1'
    from hydra import compose, initialize_config_dir
    from hydra.utils import get_class, instantiate
    from omegaconf import OmegaConf
    import torch
    from groot.vla.data.schema import DatasetStatisticalValues

    # The reader can recompute invalid statistics. Reject them before constructing
    # it, so this check never changes the source dataset.
    stats = json.loads((root / 'meta/stats.json').read_text())
    for key, value in stats.items():
        if key not in ('num_trajectories', 'total_trajectory_length'):
            DatasetStatisticalValues.model_validate(value)
    for name, fn in {'mult': lambda *v: np.prod(v).tolist(), 'add': lambda *v: sum(v),
                     'div': lambda a, b: a / b, 'intdiv': lambda a, b: a // b,
                     'ifelse': lambda c, a, b='': a if c else b}.items():
        if not OmegaConf.has_resolver(name):
            OmegaConf.register_new_resolver(name, fn)
    command = subprocess.check_output(
        ['bash', 'scripts/train/finetune_g1.sh'], cwd=REPO, text=True,
        env=dict(os.environ, DRY_RUN='1', REPO_ROOT=str(REPO)),
    )
    args = shlex.split(command)
    args = args[args.index('groot.vla.experiment.experiment') + 1:]
    with initialize_config_dir(config_dir=str(REPO / 'groot/vla/configs'), version_base=None):
        cfg = compose(config_name='conf', overrides=args)
    cfg.tokenizer_path = str(tokenizer_dir.resolve())
    dataset = get_class(cfg.single_dataset_cls)(
        dataset_path=root, embodiment_tag='g1_sonic_neck',
        modality_configs=instantiate(cfg.modality_configs.g1_sonic_neck),
        transforms=instantiate(cfg.transforms.g1_sonic_neck),
        fps=cfg.fps.g1_sonic_neck,
        **OmegaConf.to_container(cfg.train_dataset.dataset_kwargs, resolve=True),
    )
    try:
        eligible = []
        for ep, length in zip(dataset.trajectory_ids, dataset.trajectory_lengths):
            anchors = dataset.step_filter[ep]
            anchors = anchors[anchors + dataset.max_delta_index < length]
            if len(anchors) and ep not in dataset.lerobot_info_meta.get('discarded_episode_indices', []):
                eligible.append((int(length), int(ep), int(anchors.min())))
        if not eligible:
            raise ValueError('No episode has an unfiltered anchor covering the configured training window')
        _, ep, anchor = min(eligible)
        dataset.cached_shard, dataset.shard_start_indices, dataset.cached_df = dataset.get_shard(
            [ep], dataset.modality_keys, dataset.all_video_paths, dataset.all_parquet_paths,
            dataset.video_backend, dataset.video_backend_kwargs, dataset.fps,
        )
        raw = dataset.get_step_data(ep, {key: delta + anchor for key, delta in dataset.delta_indices.items()})
        batch = instantiate(cfg.data_collator)([dataset.transforms(raw)])
        for key, dim in (('state', 45), ('action', 80)):
            if batch[key].shape[-1] != dim or not torch.isfinite(batch[key]).all():
                raise ValueError(f'Training batch has invalid {key}: {tuple(batch[key].shape)}')
        if tuple(batch['images'].shape[-3:]) != (cfg.image_resolution_height, cfg.image_resolution_width, 3):
            raise ValueError(f'Training batch has invalid image dimensions: {tuple(batch["images"].shape)}')
        return {'sample_episode': ep, 'decoded_video_episodes': 1,
                'batch_shapes': {key: list(batch[key].shape) for key in ('state', 'action', 'images', 'text')}}
    finally:
        dataset._executor.shutdown(wait=True)


def validate(root: Path, tokenizer_dir: Path) -> dict:
    root = Path(root).resolve()
    result = validate_files(root)
    return {**result, **training_batch(root, Path(tokenizer_dir))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--tokenizer-dir', type=Path, default=os.environ.get('TOKENIZER_DIR', 'checkpoints/umt5-xxl'))
    args = parser.parse_args()
    try:
        print(json.dumps(validate(args.root, args.tokenizer_dir), indent=2))
    except (ValueError, KeyError, FileNotFoundError) as error:
        parser.exit(1, f'G1 data check failed: {error}\n')


if __name__ == '__main__':
    main()
