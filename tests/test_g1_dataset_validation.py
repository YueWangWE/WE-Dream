"""G1 release-data checks using small real Parquet/video files, with no downloads."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import pandas as pd

from examples.validate_g1_dataset import validate, validate_files, training_batch


def make_fixture(root):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    tokenizer = Tokenizer(models.WordLevel({'[UNK]': 0, '[PAD]': 1, 'pick': 2}, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='[UNK]', pad_token='[PAD]').save_pretrained(root / 'tokenizer')
    data = root / 'data'
    meta = data / 'meta'
    meta.mkdir(parents=True)
    n = 128
    episodes = []
    for ep in (10, 12):  # A split's ID range does not require dense episode IDs.
        parquet = data / f'data/chunk-000/episode_{ep:06d}.parquet'
        video = data / f'videos/chunk-000/observation.images.head/episode_{ep:06d}.mp4'
        parquet.parent.mkdir(parents=True, exist_ok=True)
        video.parent.mkdir(parents=True, exist_ok=True)
        t = np.arange(n, dtype=np.float32)
        pd.DataFrame({
            'observation.state': list(np.sin(t[:, None] / 15 + np.arange(45)).astype(np.float32)),
            'action': list(np.cos(t[:, None] / 15 + np.arange(80)).astype(np.float32)),
            'annotation.task': ['pick up the cup'] * n, 'task_index': [0] * n,
            'timestamp': t / 30, 'frame_index': np.arange(n),
            'episode_index': [ep] * n, 'index': (ep - 10) * n + np.arange(n),
        }).to_parquet(parquet)
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 30, (320, 192))
        if not writer.isOpened():
            raise RuntimeError('OpenCV MP4 encoder is required')
        for frame in range(n):
            writer.write(np.full((192, 320, 3), 30 + frame, np.uint8))
        writer.release()
        episodes.append({'episode_index': ep, 'length': n, 'tasks': ['pick up the cup']})
    info = {'codebase_version': 'v2.1', 'fps': 30, 'chunks_size': 1000,
            'total_episodes': 2, 'total_frames': n * 2, 'total_tasks': 1,
            'splits': {'train': '10:13'},
            'data_path': 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',
            'video_path': 'videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4',
            'features': {'observation.state': {'dtype': 'float32', 'shape': [45]},
                         'action': {'dtype': 'float32', 'shape': [80]},
                         'observation.images.head': {'dtype': 'video', 'shape': [192, 320, 3],
                             'names': ['height', 'width', 'channels'],
                             'info': {'video.fps': 30, 'video.channels': 3}}}}
    modality = {'state': {}, 'action': {}, 'video': {'head': {'original_key': 'observation.images.head'}},
                'annotation': {'task': {'original_key': 'annotation.task'}}}
    for kind, column, fields in (
        ('state', 'observation.state', {'qpos': (0, 29), 'hand_joints': (29, 43), 'neck': (43, 45)}),
        ('action', 'action', {'hand_joints': (0, 14), 'neck': (14, 16), 'token': (16, 80)}),
    ):
        for key, (start, end) in fields.items():
            modality[kind][key] = {'original_key': column, 'start': start, 'end': end,
                                   'dtype': 'float32', 'absolute': True}
    stats = {column: {key: [value] * dim for key, value in
                     [('mean', 0.), ('std', 0.5), ('min', -1.), ('max', 1.), ('q01', -1.), ('q99', 1.)]}
             for column, dim in [('observation.state', 45), ('action', 80)]}
    for name, obj in [('info', info), ('modality', modality), ('stats', stats),
                      ('embodiment', {'embodiment_tag': 'g1_sonic_neck'})]:
        (meta / f'{name}.json').write_text(json.dumps(obj))
    (meta / 'episodes.jsonl').write_text(''.join(json.dumps(ep) + '\n' for ep in episodes))
    (meta / 'tasks.jsonl').write_text(json.dumps({'task_index': 0, 'task': 'pick up the cup'}) + '\n')
    return data


class G1DatasetValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = make_fixture(self.root)

    def mutate_episode(self, fn):
        path = self.data / 'data/chunk-000/episode_000012.parquet'
        frame = pd.read_parquet(path)
        fn(frame)
        frame.to_parquet(path)

    def test_production_reader_batch_and_read_only_sparse_ids(self):
        before = {str(p.relative_to(self.data)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in self.data.rglob('*') if p.is_file()}
        summary = validate(self.data, self.root / 'tokenizer')
        self.assertEqual(summary['checked_episodes'], 2)
        self.assertEqual(summary['checked_frames'], 256)
        self.assertEqual(summary['sample_episode'], 10)
        self.assertEqual(summary['batch_shapes']['state'][-1], 45)
        self.assertEqual(summary['batch_shapes']['action'], [1, 96, 80])
        self.assertEqual(summary['batch_shapes']['images'][-3:], [176, 320, 3])
        after = {str(p.relative_to(self.data)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in self.data.rglob('*') if p.is_file()}
        self.assertEqual(before, after)

    def test_invalid_later_episode_is_checked(self):
        def corrupt(frame):
            action = frame.at[3, 'action'].copy()
            action[1] = np.nan
            frame.at[3, 'action'] = action
        self.mutate_episode(corrupt)
        with self.assertRaisesRegex(ValueError, 'Episode 12: action'):
            validate_files(self.data)

    def test_task_and_timestamp_mismatch(self):
        self.mutate_episode(lambda frame: frame.__setitem__('task_index', 4))
        with self.assertRaisesRegex(ValueError, 'Episode 12: task_index'):
            validate_files(self.data)
        self.mutate_episode(lambda frame: frame.__setitem__('task_index', 0))
        self.mutate_episode(lambda frame: frame.__setitem__('timestamp', np.arange(len(frame)) / 25))
        with self.assertRaisesRegex(ValueError, 'Episode 12: timestamps'):
            validate_files(self.data)

    def test_missing_video_and_episode_metadata(self):
        video = self.data / 'videos/chunk-000/observation.images.head/episode_000012.mp4'
        video.unlink()
        with self.assertRaisesRegex(ValueError, 'Episode 12: missing or empty'):
            validate_files(self.data)
        path = self.data / 'meta/episodes.jsonl'
        path.write_text(path.read_text().splitlines()[0] + '\n')
        with self.assertRaisesRegex(ValueError, 'metadata count'):
            validate_files(self.data)

    def test_incorrect_mapping_and_statistics(self):
        path = self.data / 'meta/modality.json'
        mapping = json.loads(path.read_text())
        mapping['action']['neck']['start'] = 15
        path.write_text(json.dumps(mapping))
        with self.assertRaisesRegex(ValueError, 'action.neck'):
            validate_files(self.data)
        mapping['action']['neck']['start'] = 14
        path.write_text(json.dumps(mapping))
        path = self.data / 'meta/stats.json'
        stats = json.loads(path.read_text())
        stats['action']['q99'][3] = float('nan')
        path.write_text(json.dumps(stats))
        with self.assertRaisesRegex(ValueError, 'invalid q99'):
            validate_files(self.data)

    def test_local_tokenizer_required(self):
        with self.assertRaisesRegex(ValueError, 'Local tokenizer not found'):
            training_batch(self.data, self.root / 'absent-tokenizer')


if __name__ == '__main__':
    unittest.main()
