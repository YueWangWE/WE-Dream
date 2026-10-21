"""CPU integration checks; temporary data fixtures are not a released robot dataset."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def compose_recipe(root, **overrides):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    for name, fn in {'mult': lambda *v: np.prod(v).tolist(), 'add': lambda *v: sum(v),
                     'div': lambda a, b: a / b, 'intdiv': lambda a, b: a // b,
                     'ifelse': lambda c, a, b='': a if c else b}.items():
        OmegaConf.register_new_resolver(name, fn, replace=True)
    env = dict(os.environ, DRY_RUN='1', EXAMPLE_DATA_ROOT=str(root / 'data'),
               TOKENIZER_DIR=str(root / 'tokenizer'))
    command = subprocess.check_output(
        ['bash', 'scripts/train/finetune_example_embodiment.sh'],
        cwd=ROOT, env=env, text=True,
    )
    args = shlex.split(command)
    args = args[args.index('groot.vla.experiment.experiment') + 1:]
    args += ['+train_dataset.mixture_kwargs.num_shards_to_sample=2']
    args += [f'{k}={v}' for k, v in overrides.items()]
    with initialize_config_dir(config_dir=str(ROOT / 'groot/vla/configs'), version_base=None):
        return compose(config_name='conf', overrides=args)


def make_fixture(root, frames=128):
    """Create a small on-disk LeRobot fixture and local tokenizer, without downloads."""
    import cv2
    import pandas as pd
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = ['[UNK]', '[PAD]', 'a', 'single', 'view', 'video', 'shows', 'that',
             'robot', 'pick', 'up', 'the', 'cup']
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token='[UNK]'))
    tokenizer.normalizer = normalizers.Lowercase()
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='[UNK]',
                           pad_token='[PAD]').save_pretrained(root / 'tokenizer')
    data = root / 'data'
    (data / 'meta').mkdir(parents=True)
    (data / 'data/chunk-000').mkdir(parents=True)
    video_dir = data / 'videos/chunk-000/observation.images.front'
    video_dir.mkdir(parents=True)
    n = frames
    for episode in range(2):
        t = np.arange(n, dtype=np.float32)
        neutral = np.array([0.0, -0.4, 0.0, -1.8, 0.0, 1.4, 0.7], np.float32)
        q = neutral + 0.02 * np.sin(t[:, None] / 12 + np.arange(7))
        width = 0.04 + 0.01 * np.sin(t[:, None] / 15)
        states = np.concatenate([q, width], axis=1).astype(np.float32)
        actions = states + np.array([0.003] * 7 + [0.001], np.float32)
        pd.DataFrame({
            'observation.state': list(states), 'action': list(actions),
            'annotation.task': ['pick up the cup'] * n, 'task_index': [0] * n,
            'timestamp': t / 30, 'frame_index': np.arange(n),
            'episode_index': [episode] * n, 'index': episode * n + np.arange(n),
        }).to_parquet(data / f'data/chunk-000/episode_{episode:06d}.parquet')
        writer = cv2.VideoWriter(str(video_dir / f'episode_{episode:06d}.mp4'),
                                 cv2.VideoWriter_fourcc(*'mp4v'), 30, (320, 192))
        if not writer.isOpened():
            raise RuntimeError('OpenCV MP4 encoding is required for this data-path check')
        for i in range(n):
            frame = np.full((192, 320, 3), 60 + i % 100, dtype=np.uint8)
            frame[:, :160, 1] = 150
            writer.write(frame)
        writer.release()
    (data / 'meta/info.json').write_text(json.dumps({
        'codebase_version': 'v2.0', 'fps': 30, 'chunks_size': 1000,
        'total_episodes': 2, 'total_frames': 2 * n, 'total_tasks': 1,
        'splits': {'train': '0:2'},
        'data_path': 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',
        'video_path': 'videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4',
        'features': {
            'observation.state': {'dtype': 'float32', 'shape': [8]},
            'action': {'dtype': 'float32', 'shape': [8]},
            'observation.images.front': {'dtype': 'video', 'shape': [192, 320, 3],
                'names': ['height', 'width', 'channels'],
                'info': {'video.fps': 30, 'video.height': 192, 'video.width': 320, 'video.channels': 3}},
        },
    }))
    mapping = '{"joint_position":[0,7],"gripper_width":[7,8]}'
    result = subprocess.run([
        sys.executable, 'scripts/data/convert_lerobot_to_gear.py',
        '--dataset-path', str(data), '--embodiment-tag', 'example_embodiment',
        '--state-keys', mapping, '--action-keys', mapping, '--task-key', 'annotation.task',
        '--relative-action-keys', 'joint_position', '--action-horizon', '24',
    ], cwd=ROOT, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)


class ExampleEmbodimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        make_fixture(cls.root)
        cls.cfg = compose_recipe(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_registration_and_prompt_compatibility(self):
        from hydra.utils import instantiate
        from groot.vla.data.schema import EmbodimentTag
        from groot.vla.model.we_dream.transform.we_dream_cotrain import collate
        import torch

        self.assertEqual(EmbodimentTag('example_embodiment').value, 'example_embodiment')
        mapping = dict(self.cfg.embodiment_tag_to_projector_index)
        example_id = mapping['example_embodiment']
        self.assertEqual([k for k, v in mapping.items() if v == example_id], ['example_embodiment'])
        collator = instantiate(self.cfg.data_collator)
        expected, _ = collator.tokenizer(
            ['A single-view video shows that a robot pick up the cup'],
            return_mask=True, add_special_tokens=True,
        )
        for text in ('pick up the cup', "['pick up the cup']"):
            batch = collate([{'text': text, 'embodiment_id': example_id}],
                            collator.tokenizer, 1, mapping)
            torch.testing.assert_close(batch['text'], expected)
        # An older checkpoint lacks the new ID; its existing prompt must still work.
        mapping.pop('example_embodiment')
        batch = collate([{'text': 'pick up the cup', 'embodiment_id': mapping['dream_pretrain_egodex']}],
                        collator.tokenizer, 1, mapping)
        self.assertEqual(tuple(batch['text'].shape), tuple(expected.shape))

    def test_sharded_reader_transforms_and_inverse(self):
        from hydra.utils import instantiate
        import torch

        mixture = instantiate(self.cfg.train_dataset)
        iterator = iter(mixture)
        try:
            item = next(iterator)
            batch = instantiate(self.cfg.data_collator)([item])
            self.assertEqual(batch['state'].shape[-1], 8)
            self.assertEqual(batch['action'].shape[-1], 8)
            self.assertEqual(batch['action'].shape[-2], 96)  # four 24-action blocks
            self.assertTrue(batch['action_mask'].all())
            self.assertTrue(batch['state_mask'].all())
            self.assertTrue(torch.isfinite(batch['action']).all())
            self.assertEqual(int(batch['embodiment_id'][0]), 45)
            dataset = mixture.datasets[0]
            self.assertFalse(dataset.relative_action)
            # Exercise the actual normalization and inverse using in-range targets.
            from groot.vla.data.transform import StateActionTransform
            normalizer = next(t for t in dataset.transforms.transforms
                              if isinstance(t, StateActionTransform) and 'action.joint_position' in t.apply_to)
            raw = {'action.joint_position': torch.tensor([[0., -.4, 0., -1.8, 0., 1.4, .7]]),
                   'action.gripper_width': torch.tensor([[.04]])}
            raw = {k: v.to(normalizer._input_dtypes[k]) for k, v in raw.items()}
            restored = normalizer.unapply(normalizer.apply({k: v.clone() for k, v in raw.items()}))
            for key in raw:
                np.testing.assert_allclose(restored[key], raw[key], atol=1e-6)
            self.assertEqual(batch['images'].shape[-3:], (176, 320, 3))
        finally:
            iterator.close()
            for dataset in mixture.datasets:
                dataset._executor.shutdown(wait=True)

    def test_relative_keys_use_block_anchor_and_matching_stats(self):
        from hydra.utils import instantiate
        import pandas as pd

        cfg = compose_recipe(self.root, relative_action='true', relative_action_keys='[joint_position]')
        mixture = instantiate(cfg.train_dataset)
        try:
            dataset = mixture.datasets[0]
            dataset.start_cache_shard(0)
            dataset.finish_cache_shard()
            frame = pd.read_parquet(self.root / 'data/data/chunk-000/episode_000000.parquet')
            actions = np.stack(frame['action'])[:48, :7]
            states = np.stack(frame['observation.state'])
            delta = dataset._convert_to_relative_action(actions, 'action.joint_position', np.arange(48), 0)
            np.testing.assert_allclose(delta[:24], actions[:24] - states[0, :7], atol=1e-6)
            np.testing.assert_allclose(delta[24:], actions[24:] - states[24, :7], atol=1e-6)
            self.assertEqual(dataset.relative_action_keys, ['joint_position'])
            stats = json.loads((self.root / 'data/meta/relative_stats_we_dream.json').read_text())
            self.assertIn('joint_position', stats)
            self.assertNotIn('gripper_width', stats)
        finally:
            for dataset in mixture.datasets:
                dataset._executor.shutdown(wait=True)

    def test_eight_dimensional_model_projections_backward(self):
        import torch
        from groot.vla.model.we_dream.modules.wan_video_dit_action_casual_chunk import CausalWanModel

        # Small instance of the production DiT: test new state/action projections on CPU.
        model = CausalWanModel(model_type='t2v', dim=32, ffn_dim=64, freq_dim=32,
                              text_dim=32, num_heads=4, num_layers=1, hidden_size=32,
                              max_state_dim=8, action_dim=8, num_frame_per_block=2,
                              num_action_per_block=24, frame_seqlen=4)
        ids = torch.zeros(1, dtype=torch.long)  # Model projector ID is always zero.
        state = torch.randn(1, 1, 8)
        action = torch.randn(1, 24, 8)
        encoded_state = model.state_encoder(state, ids)
        encoded_action = model.action_encoder(action, torch.ones(1, 24), ids)
        prediction = model.action_decoder(encoded_action + encoded_state, ids)
        self.assertEqual(tuple(prediction.shape), (1, 24, 8))
        loss = (prediction - action).square().mean()
        loss.backward()
        parameters = list(model.state_encoder.parameters()) + list(model.action_encoder.parameters()) + list(model.action_decoder.parameters())
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters))
        before = prediction.detach().clone()
        torch.optim.AdamW(parameters, lr=1e-3).step()
        after = model.action_decoder(model.action_encoder(action, torch.ones(1, 24), ids) + model.state_encoder(state, ids), ids)
        self.assertFalse(torch.equal(before, after))


if __name__ == '__main__':
    unittest.main()
