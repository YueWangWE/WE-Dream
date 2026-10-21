"""Regression checks for split IDs, small corpora, conversion safety and warm starts."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from test_example_embodiment import ROOT, compose_recipe, make_fixture


def load_file_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EmbodimentEdgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        make_fixture(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_nonzero_split_and_partial_step_filter(self):
        from hydra.utils import instantiate
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copytree(self.root / 'data', root / 'data')
            shutil.copytree(self.root / 'tokenizer', root / 'tokenizer')
            meta = root / 'data/meta'
            info = json.loads((meta / 'info.json').read_text())
            info['splits']['train'] = '1:2'
            (meta / 'info.json').write_text(json.dumps(info))
            # A dataset-wide filter file can include episodes outside this split.
            (meta / 'step_filter.jsonl').write_text(json.dumps({'episode_index': 0, 'step_indices': [0]}) + '\n')
            mixture = instantiate(compose_recipe(root).train_dataset)
            iterator = iter(mixture)
            try:
                self.assertEqual(set(mixture.datasets[0].step_filter), {1})
                self.assertEqual(len(mixture.datasets[0].step_filter[1]), 128)
                self.assertEqual(next(iterator)['action'].shape[-1], 8)
            finally:
                iterator.close()
                for dataset in mixture.datasets:
                    dataset._executor.shutdown(wait=True)
            (meta / 'step_filter.jsonl').write_text(json.dumps({'episode_index': 1, 'step_indices': [1, 5]}) + '\n')
            mixture = instantiate(compose_recipe(root).train_dataset)
            try:
                self.assertEqual(len(mixture.datasets[0].step_filter[1]), 126)
                self.assertNotIn(5, mixture.datasets[0].step_filter[1])
            finally:
                for dataset in mixture.datasets:
                    dataset._executor.shutdown(wait=True)

    def test_small_corpus_uses_distinct_reproducible_rank_streams(self):
        from hydra.utils import instantiate

        def sample(rank, independent):
            cfg = compose_recipe(self.root, **{
                'train_dataset.mixture_kwargs.independent_worker_sampling': str(independent).lower(),
                'train_dataset.mixture_kwargs.num_shards_to_sample': '8',
            })
            mixture = instantiate(cfg.train_dataset)
            mixture.rank, mixture.world_size = rank, 2
            recorded = []
            dataset = mixture.datasets[0]
            original = dataset.get_step_data
            def record(trajectory, indices):
                recorded.append((int(trajectory), int(indices['video.front'][0])))
                return original(trajectory, indices)
            dataset.get_step_data = record
            iterator = iter(mixture)
            try:
                for _ in range(6):
                    next(iterator)
            finally:
                iterator.close()
                dataset._executor.shutdown(wait=True)
            return recorded

        self.assertEqual(sample(0, False), sample(1, False))
        first = sample(0, True)
        self.assertEqual(first, sample(0, True))
        self.assertNotEqual(first, sample(1, True))

    def test_state_dimensions_reject_overflow_and_preserve_padding(self):
        from hydra.utils import instantiate
        transform = instantiate(compose_recipe(self.root).model_specific_transform)
        for max_dim in (8, 45):
            for training in (True, False):
                with self.subTest(max_dim=max_dim, training=training):
                    transform.max_state_dim = max_dim
                    transform.training = training
                    with self.assertRaisesRegex(ValueError, f'State dim {max_dim + 1}'):
                        transform._prepare_state({'state': np.zeros((1, max_dim + 1))})
                    exact = np.arange(max_dim, dtype=np.float32)[None]
                    state, mask, _ = transform._prepare_state({'state': exact})
                    np.testing.assert_array_equal(state, exact)
                    self.assertTrue(mask.all())
                    short = np.arange(max_dim - 1, dtype=np.float32)[None]
                    state, mask, _ = transform._prepare_state({'state': short})
                    np.testing.assert_array_equal(state[:, :-1], short)
                    self.assertEqual(state[0, -1], 0)
                    self.assertTrue(mask[:, :-1].all())
                    self.assertFalse(mask[0, -1])
                    state, mask, _ = transform._prepare_state({})
                    self.assertEqual(state.shape, (transform.state_horizon, max_dim))
                    self.assertFalse(state.any())
                    self.assertFalse(mask.any())

    def test_example_data_preflight_rejects_short_or_changing_tasks(self):
        import pandas as pd
        validator = load_file_module('example_validator', 'examples/validate_example_embodiment.py')
        self.assertEqual(validator.validate(self.root / 'data', True)['checked_episodes'], 2)
        with tempfile.TemporaryDirectory() as td:
            data = Path(td) / 'data'
            shutil.copytree(self.root / 'data', data)
            parquet = data / 'data/chunk-000/episode_000000.parquet'
            original = pd.read_parquet(parquet)
            changed = original.copy()
            changed.loc[64:, 'annotation.task'] = 'put down the cup'
            changed.to_parquet(parquet)
            with self.assertRaisesRegex(ValueError, 'one nonempty instruction'):
                validator.validate(data)
            original.iloc[:47].to_parquet(parquet)
            with self.assertRaisesRegex(ValueError, 'at least 50 frames'):
                validator.validate(data)

    def test_short_supported_episode_keeps_padding_and_valid_chunk_count(self):
        from hydra.utils import instantiate
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_fixture(root, frames=50)
            mixture = instantiate(compose_recipe(root).train_dataset)
            iterator = iter(mixture)
            try:
                item = next(iterator)
                self.assertEqual(item['images'].shape, (33, 176, 320, 3))
                self.assertEqual(item['action'].shape, (96, 8))
                self.assertEqual(item['state'].shape, (4, 8))
                self.assertIn(int(item['num_valid_chunks']), (1, 2))
            finally:
                iterator.close()
                for dataset in mixture.datasets:
                    dataset._executor.shutdown(wait=True)

    def test_relative_stats_reject_wrong_or_broadcastable_slices(self):
        converter = load_file_module('gear_converter_checks', 'scripts/data/convert_lerobot_to_gear.py')
        modality = json.loads((self.root / 'data/meta/modality.json').read_text())
        with self.assertRaisesRegex(ValueError, 'matching state and action keys'):
            converter.compute_relative_stats([], modality, ['not_a_key'])
        modality['state']['joint_position']['end'] = 1
        with self.assertRaisesRegex(ValueError, 'equal state/action dimensions'):
            converter.compute_relative_stats([], modality, ['joint_position'])

    def test_converter_force_is_explicit_and_paths_cannot_overlap(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / 'source'
            shutil.copytree(self.root / 'data', source)
            dest = root / 'destination'
            dest.mkdir()
            marker = dest / 'keep.txt'
            marker.write_text('preserve')
            mapping = '{"joint_position":[0,7],"gripper_width":[7,8]}'
            command = [sys.executable, 'scripts/data/convert_lerobot_to_gear.py',
                       '--dataset-path', str(source), '--embodiment-tag', 'example_embodiment',
                       '--state-keys', mapping, '--action-keys', mapping, '--task-key', 'annotation.task']
            def run(*extra):
                return subprocess.run(command + list(extra), cwd=ROOT, capture_output=True, text=True)
            result = run('--output-path', str(dest))
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(marker.read_text(), 'preserve')
            for overlap in (source / 'nested', root):
                result = run('--output-path', str(overlap), '--force')
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue((source / 'meta/info.json').exists())
                self.assertTrue(marker.exists())
            meta = source / 'meta/embodiment.json'
            meta.write_text(json.dumps({'embodiment_tag': 'g1_sonic_neck'}))
            result = run()
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('--force', result.stderr)
            result = run('--force')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(meta.read_text())['embodiment_tag'], 'example_embodiment')

    def test_warm_start_uses_actual_loader_for_single_and_sharded_weights(self):
        import torch
        from safetensors.torch import save_file
        from groot.vla.experiment.base import BaseExperiment
        from groot.vla.model.we_dream.modules.wan_video_dit_action_casual_chunk import CausalWanModel

        def model(state_dim, action_dim):
            net = torch.nn.Module()
            net.action_head = torch.nn.Module()
            net.action_head.model = CausalWanModel(
                model_type='t2v', dim=32, ffn_dim=64, freq_dim=32, text_dim=32,
                num_heads=4, num_layers=1, hidden_size=32, max_state_dim=state_dim,
                action_dim=action_dim, num_frame_per_block=2, num_action_per_block=24,
                frame_seqlen=4)
            net.config = SimpleNamespace()
            return net

        source = model(1, 32).state_dict()
        for sharded in (False, True):
            with self.subTest(sharded=sharded), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                if sharded:
                    keys = list(source)
                    weight_map = {}
                    for i, part in enumerate((keys[::2], keys[1::2])):
                        name = f'model-{i}.safetensors'
                        save_file({k: source[k] for k in part}, root / name)
                        weight_map.update({k: name for k in part})
                    (root / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weight_map}))
                else:
                    save_file(source, root / 'model.safetensors')
                target = model(8, 8)
                before = {k: v.clone() for k, v in target.state_dict().items()}
                expected_skipped = {k for k in source if source[k].shape != before[k].shape}
                self.assertEqual(len(expected_skipped), 4)
                cfg = SimpleNamespace(model=None, pretrained_model_path=str(root))
                # Replace only heavyweight construction; execute the production load path.
                with patch('groot.vla.experiment.base.instantiate', return_value=target), patch('time.sleep'), contextlib.redirect_stdout(io.StringIO()):
                    loaded = BaseExperiment.create_model(None, cfg, SimpleNamespace(output_dir=str(root / 'out')))
                for key, value in loaded.state_dict().items():
                    torch.testing.assert_close(value, before[key] if key in expected_skipped else source[key], rtol=0, atol=0)
                report = json.loads((root / 'out/experiment_cfg/skipped_mismatched_keys.json').read_text())
                self.assertEqual({row['key'] for row in report}, expected_skipped)


if __name__ == '__main__':
    unittest.main()
