"""CPU conversion tests using tiny SONIC Parquet/video recordings."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import imageio.v3 as iio
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/data/convert_sonic_lerobot_to_we_dream.py"
with mock.patch.object(sys, "path", [str(SCRIPT.parent), *sys.path]):
    spec = importlib.util.spec_from_file_location("sonic_recording_converter", SCRIPT)
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)


class SonicRecordingConversionTests(unittest.TestCase):
    def _dataset(self, root, *, fps=30, chunk_key="chunks_size", chunk_size=1000, episode=0):
        (root / "meta").mkdir(parents=True)
        (root / "meta/info.json").write_text(json.dumps({"fps": fps, chunk_key: chunk_size}))
        (root / "meta/episodes.jsonl").write_text(json.dumps({
            "episode_index": episode, "tasks": [f"pick up object {episode}"], "length": 3,
        }) + "\n")
        (root / "recording-sentinel").write_text("original recording")
        return root

    def _run(self, inputs, output, *extra):
        argv = [str(SCRIPT), "--input-dir", *map(str, inputs), "--output-root", str(output), *extra]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            converter.main()

    def _existing_output(self, root):
        root.mkdir()
        sentinel = root / "output-sentinel"
        sentinel.write_text("previous successful conversion")
        return sentinel

    def test_overwrite_rejects_overlapping_paths_and_symlinks(self):
        for case in ("same", "parent", "child", "output_symlink", "parent_symlink",
                     "input_symlink", "symlinked_child", "second_input"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as td:
                scratch = Path(td)
                source = self._dataset(scratch / "recordings")
                inputs = [source]
                if case == "same":
                    output = source
                elif case == "parent":
                    output = scratch
                elif case == "child":
                    output = source / "converted"
                elif case == "output_symlink":
                    output = scratch / "output-link"
                    output.symlink_to(source, target_is_directory=True)
                elif case == "parent_symlink":
                    output = scratch / "parent-link"
                    output.symlink_to(scratch, target_is_directory=True)
                elif case == "input_symlink":
                    alias = scratch / "input-link"
                    alias.symlink_to(source, target_is_directory=True)
                    inputs = [alias]
                    output = source
                elif case == "symlinked_child":
                    alias = scratch / "input-link"
                    alias.symlink_to(source, target_is_directory=True)
                    output = alias / "converted"
                else:
                    inputs.insert(0, self._dataset(scratch / "other-recordings"))
                    output = source

                with self.assertRaisesRegex(ValueError, "overlaps input dataset"):
                    self._run(inputs, output, "--overwrite")
                self.assertEqual((source / "recording-sentinel").read_text(), "original recording")
                self.assertTrue((source / "meta/info.json").is_file())
                self.assertFalse((source / "converted").exists())

    def test_invalid_fps_in_any_input_preserves_existing_output(self):
        for invalid in (0, -1, float("nan"), float("inf"), -float("inf"), True, None, "bad"):
            for invalid_index in (0, 1):
                with self.subTest(fps=invalid, index=invalid_index), tempfile.TemporaryDirectory() as td:
                    scratch = Path(td)
                    inputs = [self._dataset(scratch / f"source-{i}", fps=invalid if i == invalid_index else 30)
                              for i in range(2)]
                    output = scratch / "converted"
                    sentinel = self._existing_output(output)
                    with self.assertRaisesRegex(ValueError, "fps must be finite and positive"):
                        self._run(inputs, output, "--overwrite")
                    self.assertEqual(sentinel.read_text(), "previous successful conversion")
                    self.assertEqual(list(output.iterdir()), [sentinel])

    def test_mixed_fps_does_not_create_or_replace_output(self):
        with tempfile.TemporaryDirectory() as td:
            scratch = Path(td)
            inputs = [self._dataset(scratch / "first", fps=30),
                      self._dataset(scratch / "second", fps=24)]
            output = scratch / "converted"
            with self.assertRaisesRegex(ValueError, "Input FPS mismatch"):
                self._run(inputs, output)
            self.assertFalse(output.exists())
            sentinel = self._existing_output(output)
            with self.assertRaisesRegex(ValueError, "Input FPS mismatch"):
                self._run(inputs, output, "--overwrite")
            self.assertEqual(sentinel.read_text(), "previous successful conversion")

    def test_invalid_input_or_output_chunk_size_preserves_output(self):
        for source_size, output_size in ((0, 1), (-2, 1), (1.5, 1), (True, 1), ("2", 1), (2, 0), (2, -1)):
            with self.subTest(source=source_size, output=output_size), tempfile.TemporaryDirectory() as td:
                scratch = Path(td)
                source = self._dataset(scratch / "source", chunk_size=source_size)
                output = scratch / "converted"
                sentinel = self._existing_output(output)
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    self._run([source], output, "--overwrite", "--chunk-size", str(output_size))
                self.assertEqual(sentinel.read_text(), "previous successful conversion")

    def _write_episode(self, root, episode, chunk_size):
        chunk = episode // chunk_size
        parquet = root / f"data/chunk-{chunk:03d}/episode_{episode:06d}.parquet"
        video = root / f"videos/chunk-{chunk:03d}/{converter.VIDEO_KEY}/episode_{episode:06d}.mp4"
        parquet.parent.mkdir(parents=True)
        video.parent.mkdir(parents=True)
        state = np.arange(43, dtype=np.float32)
        action = state + 100
        token = np.arange(64, dtype=np.float32) + 200
        pd.DataFrame({
            "observation.state": [state] * 3,
            "action.wbc": [action] * 3,
            "action.motion_token": [token] * 3,
            "observation.neck_state": [np.array([0.1, 0.2], dtype=np.float32)] * 3,
            "action.neck": [np.array([0.3, 0.4], dtype=np.float32)] * 3,
        }).to_parquet(parquet, index=False)
        frames = [np.full((16, 32, 3), 40 + i * 20, dtype=np.uint8) for i in range(3)]
        iio.imwrite(video, frames, fps=30, codec="libx264")

    def test_conversion_uses_each_source_chunk_size_and_separate_output_layout(self):
        with tempfile.TemporaryDirectory() as td:
            scratch = Path(td)
            first = self._dataset(scratch / "first", chunk_size=2, episode=3)
            second = self._dataset(scratch / "second", chunk_key="chunk_size", chunk_size=5, episode=5)
            self._write_episode(first, 3, 2)
            self._write_episode(second, 5, 5)
            output = scratch / "converted"
            sentinel = self._existing_output(output)
            self._run([first, second], output, "--chunk-size", "1", "--include-neck", "--overwrite")
            self.assertFalse(sentinel.exists())

            info = json.loads((output / "meta/info.json").read_text())
            self.assertEqual((info["chunks_size"], info["fps"], info["total_episodes"], info["total_frames"]),
                             (1, 30, 2, 6))
            self.assertEqual(info["total_tasks"], 2)
            for episode in (0, 1):
                parquet = output / f"data/chunk-{episode:03d}/episode_{episode:06d}.parquet"
                video = output / f"videos/chunk-{episode:03d}/observation.images.head/episode_{episode:06d}.mp4"
                frame = pd.read_parquet(parquet)
                state = np.stack(frame["observation.state"])
                action = np.stack(frame["action"])
                self.assertEqual(state.shape, (3, 45))
                self.assertEqual(action.shape, (3, 80))
                np.testing.assert_allclose(state[0, :29], np.arange(43)[converter.BODY_IDX])
                np.testing.assert_allclose(action[0, :7], np.arange(43)[converter.LEFT_HAND_IDX] + 100)
                np.testing.assert_allclose(action[0, 14:16], [0.3, 0.4])
                np.testing.assert_allclose(action[0, 16:], np.arange(64) + 200)
                np.testing.assert_allclose(frame["timestamp"], np.arange(3) / 30, atol=1e-8)
                self.assertEqual(len(list(iio.imiter(video))), 3)
            for source in (first, second):
                self.assertEqual((source / "recording-sentinel").read_text(), "original recording")


if __name__ == "__main__":
    unittest.main()
