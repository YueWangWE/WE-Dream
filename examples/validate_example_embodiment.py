#!/usr/bin/env python3
"""Read-only checks for the shipped 8-D, 30-Hz, single-camera finetuning example."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


def validate(root: Path, relative_joints: bool = False) -> dict:
    root = Path(root)
    meta = root / 'meta'
    info = json.loads((meta / 'info.json').read_text())
    modality = json.loads((meta / 'modality.json').read_text())
    embodiment = json.loads((meta / 'embodiment.json').read_text())
    stats = json.loads((meta / 'stats.json').read_text())
    if embodiment.get('embodiment_tag') != 'example_embodiment':
        raise ValueError('Expected embodiment_tag=example_embodiment')
    if info.get('fps') != 30:
        raise ValueError('This example requires synchronized 30-Hz data; changing the FPS label is insufficient')
    for kind, column in [('state', 'observation.state'), ('action', 'action')]:
        if info['features'][column]['shape'] != [8]:
            raise ValueError(f'{column}: expected 8 dimensions')
        for key, bounds in [('joint_position', (0, 7)), ('gripper_width', (7, 8))]:
            entry = modality[kind][key]
            if (entry['original_key'], entry['start'], entry['end']) != (column, *bounds):
                raise ValueError(f'{kind}.{key}: incorrect physical column or slice')
            if not entry.get('absolute', True):
                raise ValueError(f'{kind}.{key}: keep stored values absolute; relative conversion is a reader option')
        for stat in ('q01', 'q99'):
            values = np.asarray(stats[column][stat])
            if values.shape != (8,) or not np.isfinite(values).all():
                raise ValueError(f'{column}: invalid {stat} statistics')
        if np.any(np.asarray(stats[column]['q01']) > np.asarray(stats[column]['q99'])):
            raise ValueError(f'{column}: q01 exceeds q99')
    if modality['video']['front']['original_key'] != 'observation.images.front':
        raise ValueError('Expected video.front -> observation.images.front')
    feature = info['features']['observation.images.front']
    if not {'height', 'width'}.issubset(feature.get('names', [])):
        raise ValueError('Video metadata must name its height and width dimensions')
    video_info = feature.get('info', feature.get('video_info', {}))
    if video_info.get('video.fps') != 30:
        raise ValueError('Video metadata must also specify 30 Hz')
    if modality['annotation']['task']['original_key'] != 'annotation.task':
        raise ValueError('Expected annotation.task to map to the task-text column')
    if relative_joints:
        relative = json.loads((meta / 'relative_stats_we_dream.json').read_text())
        for stat in ('q01', 'q99'):
            values = np.asarray(relative['joint_position'][stat])
            if values.shape != (7,) or not np.isfinite(values).all():
                raise ValueError(f'joint_position: invalid relative {stat} statistics')

    split = info.get('splits', {}).get('train')
    if not isinstance(split, str) or not re.fullmatch(r'[0-9]+:[0-9]+', split):
        raise ValueError('Train split must have the form start:end with nonnegative integer bounds')
    start, end = map(int, split.split(':'))
    if start >= end:
        raise ValueError('Train split must be nonempty with start < end')

    # Split bounds select episode IDs, not row offsets. IDs can be sparse, so
    # compare the full metadata count with the declared count instead of
    # assuming that every integer between start and end is an episode.
    episodes = {}
    for line in (meta / 'episodes.jsonl').read_text().splitlines():
        episode = json.loads(line)
        ep = episode['episode_index']
        if type(ep) is not int or ep < 0:
            raise ValueError(f'Invalid episode_index in metadata: {ep!r}')
        if ep in episodes:
            raise ValueError(f'Episode {ep}: duplicate metadata entry')
        episodes[ep] = episode
    total_episodes = info.get('total_episodes')
    if type(total_episodes) is not int or total_episodes < 0:
        raise ValueError('info.json total_episodes must be a nonnegative integer')
    if len(episodes) != total_episodes:
        raise ValueError(
            f'Episode metadata count mismatch: info.json declares {total_episodes} episodes, '
            f'episodes.jsonl contains {len(episodes)} unique episode IDs'
        )

    checked = frames = 0
    for ep, episode in episodes.items():
        if not start <= ep < end:
            continue
        fields = dict(episode_index=ep, episode_chunk=ep // info['chunks_size'],
                      video_key='observation.images.front')
        parquet = root / info['data_path'].format(**fields)
        video = root / info['video_path'].format(**fields)
        if not parquet.is_file():
            raise ValueError(f'Episode {ep}: missing parquet file {parquet}')
        if not video.is_file():
            raise ValueError(f'Episode {ep}: missing front-camera video')
        data = pd.read_parquet(parquet)
        n = len(data)
        if n != episode['length'] or n < 50:
            raise ValueError(f'Episode {ep}: expected matching metadata and at least 50 frames')
        for column in ('observation.state', 'action'):
            values = np.stack(data[column])
            if values.shape != (n, 8) or not np.isfinite(values).all():
                raise ValueError(f'Episode {ep}: {column} must be finite [T,8] values')
        prompts = data['annotation.task'].tolist()
        if any(not isinstance(t, str) or not t.strip() for t in prompts) or len(set(prompts)) != 1:
            raise ValueError(f'Episode {ep}: use one nonempty instruction per episode; split instruction changes first')
        if any(marker in prompts[0] for marker in ('<DREAM>', '<LAPA>', '<COTRAIN>')):
            raise ValueError(f'Episode {ep}: task text must not contain routing markers')
        if not (data['episode_index'] == ep).all():
            raise ValueError(f'Episode {ep}: parquet episode IDs do not match metadata')
        if not np.array_equal(data['frame_index'], np.arange(n)):
            raise ValueError(f'Episode {ep}: frame_index must be contiguous from zero')
        index = data['index'].to_numpy()
        if not np.array_equal(index, np.arange(index[0], index[0] + n)):
            raise ValueError(f'Episode {ep}: global index must be contiguous within each episode')
        timestamps = data['timestamp'].to_numpy(dtype=float)
        if not np.isfinite(timestamps).all() or not np.allclose(np.diff(timestamps), 1 / 30, atol=1e-4, rtol=0):
            raise ValueError(f'Episode {ep}: timestamps must represent a regular 30-Hz timebase')
        checked += 1
        frames += n
    if not checked:
        raise ValueError('No episodes in the train split')
    return {'checked_episodes': checked, 'checked_frames': frames, 'state_dim': 8, 'action_dim': 8}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--relative-joints', action='store_true', help='Also check joint_position relative statistics')
    args = parser.parse_args()
    print(json.dumps(validate(args.root, args.relative_joints), indent=2))


if __name__ == '__main__':
    main()
