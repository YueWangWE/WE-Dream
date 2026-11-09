"""Focused CPU regressions for shard boundaries and example metadata coverage."""
import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHARD_CLASSES = (
    'ShardedLeRobotSingleDataset',
    'ShardedLeRobotSubLangSingleActionChunkDatasetDROID',
)


def load_shard_methods():
    """Execute the production methods with real NumPy, without importing training dependencies."""
    path = ROOT / 'groot/vla/data/dataset/lerobot_sharded.py'
    tree = ast.parse(path.read_text())
    methods = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in SHARD_CLASSES:
            method = next(child for child in node.body
                          if isinstance(child, ast.FunctionDef) and child.name == 'generate_shards')
            namespace = {'np': np}
            exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
            methods[node.name] = namespace['generate_shards']
    if set(methods) != set(SHARD_CLASSES):
        raise AssertionError('Both production shard implementations must be tested')
    return methods


class ShardBoundaryTests(unittest.TestCase):
    methods = load_shard_methods()

    def check_shards(self, lengths, expected_ids, expected_lengths, *, discarded=(), discard=True):
        dataset = SimpleNamespace(
            trajectory_ids=np.arange(len(lengths)),
            step_filter={i: np.arange(n) for i, n in enumerate(lengths)},
            num_steps_per_shard=10000, discard_bad_trajectories=discard,
            _lerobot_info_meta={'discarded_episode_indices': list(discarded)},
            dataset_path=Path('/synthetic/shard-fixture'),
        )
        for name, method in self.methods.items():
            with self.subTest(reader=name), contextlib.redirect_stdout(io.StringIO()):
                shards, sizes = method(dataset)
                self.assertEqual(shards, expected_ids)
                np.testing.assert_array_equal(sizes, expected_lengths)
                self.assertTrue(all(shards))
                self.assertTrue((sizes > 0).all())
                self.assertEqual(len(shards), len(sizes))
                self.assertEqual(int(sizes.sum()), sum(expected_lengths))

    def test_single_episode_longer_than_three_target_shards(self):
        self.check_shards([30000], [[0]], [30000])

    def test_long_episode_and_short_tail_have_no_empty_shard(self):
        self.check_shards([30000, 100], [[0], [1]], [30000, 100])

    def test_mixed_long_episodes_stay_whole(self):
        self.check_shards([12000, 13000, 100, 200], [[0], [1], [2, 3]], [12000, 13000, 300])

    def test_ordinary_grouping_keeps_historical_cutoffs(self):
        self.check_shards([3000] * 10, [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9]],
                          [12000, 9000, 9000])

    def test_exact_boundary_keeps_historical_strict_comparison(self):
        self.check_shards([5000] * 4, [[0, 1, 2], [3]], [15000, 5000])

    def test_exact_boundary_at_final_episode_does_not_append_empty_shard(self):
        self.check_shards([10000, 10000], [[0, 1]], [20000])

    def test_zero_step_episodes_are_omitted(self):
        self.check_shards([0, 5000, 0, 6000], [[1, 3]], [11000])

    def test_discarded_episodes_remain_optional(self):
        self.check_shards([5000, 6000], [[1]], [6000], discarded=[0])
        self.check_shards([5000, 6000], [[0, 1]], [11000], discarded=[0], discard=False)

    def test_no_eligible_steps_fail_clearly(self):
        for name, method in self.methods.items():
            for lengths, discarded in (([], []), ([0, 0], []), ([100], [0])):
                with self.subTest(reader=name, lengths=lengths, discarded=discarded):
                    dataset = SimpleNamespace(
                        trajectory_ids=np.arange(len(lengths)),
                        step_filter={i: np.arange(n) for i, n in enumerate(lengths)},
                        num_steps_per_shard=10000, discard_bad_trajectories=True,
                        _lerobot_info_meta={'discarded_episode_indices': discarded},
                        dataset_path=Path('/synthetic/shard-fixture'),
                    )
                    with self.assertRaisesRegex(ValueError, 'No valid trajectories with eligible steps'):
                        method(dataset)

    def test_nonpositive_target_is_rejected(self):
        for name, method in self.methods.items():
            for target in (0, -1):
                with self.subTest(reader=name, target=target):
                    with self.assertRaisesRegex(ValueError, 'num_steps_per_shard must be positive'):
                        method(SimpleNamespace(num_steps_per_shard=target))


def load_validator():
    path = ROOT / 'examples/validate_example_embodiment.py'
    spec = importlib.util.spec_from_file_location('example_boundary_validator', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_validation_fixture(root, episode_ids=(0, 1), split='0:2'):
    """Write real parquet and metadata; video placeholders only satisfy the file-existence check."""
    meta = root / 'meta'
    meta.mkdir()
    info = {
        'fps': 30, 'chunks_size': 1000, 'total_episodes': len(episode_ids),
        'splits': {'train': split},
        'data_path': 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',
        'video_path': 'videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4',
        'features': {
            'observation.state': {'shape': [8]}, 'action': {'shape': [8]},
            'observation.images.front': {'names': ['height', 'width', 'channels'],
                                         'info': {'video.fps': 30}},
        },
    }
    modality = {
        kind: {
            key: {'original_key': column, 'start': start, 'end': end, 'absolute': True}
            for key, start, end in [('joint_position', 0, 7), ('gripper_width', 7, 8)]
        }
        for kind, column in [('state', 'observation.state'), ('action', 'action')]
    }
    modality.update(video={'front': {'original_key': 'observation.images.front'}},
                    annotation={'task': {'original_key': 'annotation.task'}})
    stats = {key: {'q01': [0.] * 8, 'q99': [1.] * 8}
             for key in ('observation.state', 'action')}
    for filename, content in [('info.json', info), ('modality.json', modality), ('stats.json', stats),
                              ('embodiment.json', {'embodiment_tag': 'example_embodiment'})]:
        (meta / filename).write_text(json.dumps(content))
    n = 50
    episodes = []
    for ep in episode_ids:
        fields = dict(episode_index=ep, episode_chunk=ep // 1000,
                      video_key='observation.images.front')
        parquet = root / info['data_path'].format(**fields)
        video = root / info['video_path'].format(**fields)
        parquet.parent.mkdir(parents=True, exist_ok=True)
        video.parent.mkdir(parents=True, exist_ok=True)
        video.write_bytes(b'file-existence-only fixture')
        pd.DataFrame({
            'observation.state': list(np.zeros((n, 8), dtype=np.float32)),
            'action': list(np.zeros((n, 8), dtype=np.float32)),
            'annotation.task': ['pick up the cup'] * n,
            'timestamp': np.arange(n, dtype=float) / 30,
            'episode_index': [ep] * n, 'frame_index': np.arange(n),
            'index': ep * n + np.arange(n),
        }).to_parquet(parquet)
        episodes.append({'episode_index': ep, 'length': n})
    (meta / 'episodes.jsonl').write_text(''.join(json.dumps(ep) + '\n' for ep in episodes))
    return info, episodes


class ExampleCoverageTests(unittest.TestCase):
    validator = load_validator()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.info, self.episodes = make_validation_fixture(self.root)

    def write_info(self):
        (self.root / 'meta/info.json').write_text(json.dumps(self.info))

    def write_episodes(self):
        (self.root / 'meta/episodes.jsonl').write_text(
            ''.join(json.dumps(ep) + '\n' for ep in self.episodes))

    def test_complete_train_split_passes(self):
        result = self.validator.validate(self.root)
        self.assertEqual(result['checked_episodes'], 2)
        self.assertEqual(result['checked_frames'], 100)

    def test_missing_metadata_entry_is_rejected_before_partial_success(self):
        self.episodes.pop()
        self.write_episodes()
        with self.assertRaisesRegex(ValueError, 'declares 2 episodes.*contains 1 unique episode IDs'):
            self.validator.validate(self.root)

    def test_declared_count_cannot_hide_extra_metadata(self):
        self.info['total_episodes'] = 1
        self.write_info()
        with self.assertRaisesRegex(ValueError, 'declares 1 episodes.*contains 2 unique episode IDs'):
            self.validator.validate(self.root)

    def test_sparse_nonzero_ids_remain_supported(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_validation_fixture(root, episode_ids=(10, 12), split='10:13')
            self.assertEqual(self.validator.validate(root)['checked_episodes'], 2)

    def test_split_is_id_range_and_total_count_covers_all_splits(self):
        self.info['splits']['train'] = '1:2'
        self.write_info()
        self.assertEqual(self.validator.validate(self.root)['checked_episodes'], 1)

    def test_malformed_train_splits_are_rejected(self):
        for split in (None, 2, [0, 2], '0', '0:1:2', '0:', ':2', 'a:2', '-1:2', '0:1.5'):
            with self.subTest(split=split):
                self.info['splits']['train'] = split
                self.write_info()
                with self.assertRaisesRegex(ValueError, 'Train split must have the form start:end'):
                    self.validator.validate(self.root)

    def test_empty_and_reversed_ranges_are_rejected(self):
        for split in ('0:0', '2:1'):
            with self.subTest(split=split):
                self.info['splits']['train'] = split
                self.write_info()
                with self.assertRaisesRegex(ValueError, 'start < end'):
                    self.validator.validate(self.root)

    def test_valid_range_with_no_existing_episode_is_rejected(self):
        self.info['splits']['train'] = '2:3'
        self.write_info()
        with self.assertRaisesRegex(ValueError, 'No episodes in the train split'):
            self.validator.validate(self.root)

    def test_duplicate_ids_outside_train_split_are_rejected(self):
        self.info['splits']['train'] = '1:2'
        self.write_info()
        self.episodes.append(self.episodes[0])
        self.write_episodes()
        with self.assertRaisesRegex(ValueError, 'Episode 0: duplicate metadata entry'):
            self.validator.validate(self.root)

    def test_missing_physical_episode_reports_id(self):
        (self.root / 'data/chunk-000/episode_000001.parquet').unlink()
        with self.assertRaisesRegex(ValueError, 'Episode 1: missing parquet file'):
            self.validator.validate(self.root)

    def test_invalid_declared_count_is_rejected(self):
        for count in (None, True, -1, 2.5, '2'):
            with self.subTest(count=count):
                self.info['total_episodes'] = count
                self.write_info()
                with self.assertRaisesRegex(ValueError, 'total_episodes must be a nonnegative integer'):
                    self.validator.validate(self.root)

    def test_invalid_episode_id_is_not_silently_coerced(self):
        for ep in (True, -1, 0.5, '0'):
            with self.subTest(episode_id=ep):
                self.episodes[0]['episode_index'] = ep
                self.write_episodes()
                with self.assertRaisesRegex(ValueError, 'Invalid episode_index'):
                    self.validator.validate(self.root)


if __name__ == '__main__':
    unittest.main()
