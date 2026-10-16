#!/usr/bin/env python3
"""Inspect one prepared LeRobot/GEAR episode without loading a policy model."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def inspect(root: Path, state_dim=None, action_dim=None):
    import numpy as np
    import pyarrow.parquet as pq
    metadata = {}
    for name in ('info.json', 'modality.json', 'embodiment.json', 'stats.json'):
        metadata[name] = json.loads((root / 'meta' / name).read_text())
    # Locate one episode through metadata instead of listing every parquet file.
    # The human datasets can contain hundreds of thousands of episodes.
    with (root / 'meta' / 'episodes.jsonl').open() as stream:
        episode = next((json.loads(line) for line in stream if line.strip()), None)
    if episode is None:
        raise ValueError(f'No episodes in {root}/meta/episodes.jsonl')
    info = metadata['info.json']
    episode_index = episode['episode_index']
    parquet_path = root / info['data_path'].format(
        episode_index=episode_index,
        episode_chunk=episode_index // info['chunks_size'],
    )
    batch = next(pq.ParquetFile(parquet_path).iter_batches(batch_size=8))
    rows = batch.to_pydict()
    result = {'episode': str(parquet_path.relative_to(root)), 'sample_rows': batch.num_rows,
              'embodiment': metadata['embodiment.json'], 'fps': info['fps']}
    for column, expected in [('observation.state', state_dim), ('action', action_dim)]:
        values = np.asarray(rows[column], dtype=np.float32)
        if values.ndim != 2 or not np.isfinite(values).all():
            raise ValueError(f'{column} must contain finite fixed-length vectors: {values.shape}')
        if expected is not None and values.shape[1] != expected:
            raise ValueError(f'{column}: expected {expected} dimensions, got {values.shape[1]}')
        recorded = metadata['info.json']['features'][column]['shape'][0]
        if values.shape[1] != recorded:
            raise ValueError(f'{column}: metadata says {recorded}, parquet has {values.shape[1]}')
        result[column] = list(values.shape)
    result['modality'] = metadata['modality.json']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--state-dim', type=int)
    parser.add_argument('--action-dim', type=int)
    args = parser.parse_args()
    print(json.dumps(inspect(args.root, args.state_dim, args.action_dim), indent=2))


if __name__ == '__main__':
    main()
