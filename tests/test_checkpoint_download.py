"""Checkpoint downloads must fail on incomplete, inconsistent or unsafe files."""

from argparse import Namespace
from contextlib import redirect_stderr
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("checkpoint_download", ROOT / "scripts/tools/download_pretrained_checkpoint.py")
download = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(download)
SHARD = "model-00001-of-00001.safetensors"


def payload():
    header = json.dumps({"weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    return {
        "config.json": b'{"model_type":"vla","action_dim":32}',
        "experiment_cfg/conf.yaml": b'model: {target: VLA}\n',
        "experiment_cfg/metadata.json": b'{"example": {"statistics": {}}}',
        "model.safetensors.index.json": json.dumps({"metadata": {"total_size": 4}, "weight_map": {"weight": SHARD}}).encode(),
        SHARD: struct.pack("<Q", len(header)) + header + struct.pack("<f", 1.5),
        "README.md": b"Example checkpoint\n",
    }


class FakeHub:
    def __init__(self, files, fail=None):
        self.files = files
        self.fail = fail
        self.requests = []
        self.legacy = SimpleNamespace(list_repo_files=self.list_repo_files)

    def list_repo_files(self, repo_id, repo_type, **kwargs):
        return [{"Path": name, "Type": "blob", "Size": len(data),
                 "Sha256": hashlib.sha256(data).hexdigest()} for name, data in self.files.items()]

    def download_file(self, repo_id, *, file_path, local_dir, expected_sha256, **kwargs):
        self.requests.append((repo_id, file_path, kwargs["revision"]))
        if file_path == self.fail:
            raise OSError("Interrupted transfer")
        data = self.files[file_path]
        if hashlib.sha256(data).hexdigest() != expected_sha256:
            raise ValueError("Checksum mismatch")
        target = Path(local_dir) / file_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return target


def args(root, checkpoint="we-dream-latent-2kh-data"):
    return Namespace(checkpoint=checkpoint, checkpoint_root=root, workers=4)


class CheckpointDownloadTests(unittest.TestCase):
    def test_all_models_use_documented_directories_and_pinned_revisions(self):
        with tempfile.TemporaryDirectory() as temporary:
            hub = FakeHub(payload())
            download.run_selected(args(temporary, "all"), hub)
            for name, revision in download.CHECKPOINTS.items():
                self.assertRegex(revision, r"^[0-9a-f]{40}$")
                root = Path(temporary) / name
                self.assertEqual(download.validate_checkpoint(root), 1)
                self.assertTrue((root / SHARD).is_file())
                self.assertFalse((root / "checkpoint-50000").exists())
                marker = json.loads((root / ".download/release.json").read_text())
                self.assertEqual(marker["revision"], revision)
            self.assertTrue(all(revision == download.CHECKPOINTS[repo.split("/")[-1]]
                                for repo, _, revision in hub.requests))

    def test_interruption_is_reported_and_rerun_completes(self):
        with tempfile.TemporaryDirectory() as temporary:
            hub = FakeHub(payload(), fail=SHARD)
            root = Path(temporary) / "we-dream-latent-2kh-data"
            with self.assertRaisesRegex(OSError, "Interrupted"):
                download.run(args(temporary), hub)
            self.assertFalse((root / ".download/release.json").exists())
            hub.fail = None
            download.run(args(temporary), hub)
            self.assertEqual(download.validate_checkpoint(root), 1)
            hub.fail = SHARD
            with self.assertRaises(OSError):
                download.run(args(temporary), hub)
            self.assertFalse((root / ".download/release.json").exists())

    def test_missing_remote_shard_fails_before_weight_download(self):
        with tempfile.TemporaryDirectory() as temporary:
            files = payload()
            del files[SHARD]
            hub = FakeHub(files)
            with self.assertRaisesRegex(ValueError, "shard listing"):
                download.run(args(temporary), hub)
            self.assertFalse(any(name.endswith(".safetensors") for _, name, _ in hub.requests))

    def test_truncation_and_tensor_mapping_corruption_fail(self):
        for mode in ["truncation", "wrong_tensor", "wrong_total"]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                files = payload()
                if mode == "truncation":
                    files[SHARD] = files[SHARD][:-1]
                else:
                    index = json.loads(files["model.safetensors.index.json"])
                    if mode == "wrong_tensor":
                        index["weight_map"] = {"absent": SHARD}
                    else:
                        index["metadata"]["total_size"] = 40
                    files["model.safetensors.index.json"] = json.dumps(index).encode()
                with self.assertRaises(ValueError):
                    download.run(args(temporary), FakeHub(files))
                self.assertFalse((Path(temporary) / "we-dream-latent-2kh-data/.download/release.json").exists())

    def test_unsafe_index_and_existing_symlink_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            files = payload()
            files["model.safetensors.index.json"] = json.dumps({"weight_map": {"w": "../outside.safetensors"}}).encode()
            with self.assertRaisesRegex(ValueError, "Unexpected weight shard"):
                download.run(args(temporary), FakeHub(files))
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            root = parent / "we-dream-latent-2kh-data"
            root.mkdir()
            (root / "experiment_cfg").symlink_to(parent, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlink"):
                download.run(args(temporary), FakeHub(payload()))
            self.assertFalse((parent / "metadata.json").exists())

    def test_download_includes_no_training_runtime_or_extra_steps(self):
        with tempfile.TemporaryDirectory() as temporary:
            files = payload()
            files.update({"trainer_state.json": b"private run", "checkpoint-1000/config.json": b"old step"})
            hub = FakeHub(files)
            download.run(args(temporary), hub)
            names = {name for _, name, _ in hub.requests}
            self.assertNotIn("trainer_state.json", names)
            self.assertNotIn("checkpoint-1000/config.json", names)

    def test_worker_defaults_and_overrides(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(download.parse_args(["all"]).workers, 128)
        with mock.patch.dict(os.environ, {"MAX_WORKERS": "12"}):
            self.assertEqual(download.parse_args(["all"]).workers, 12)
            self.assertEqual(download.parse_args(["all", "--workers", "3"]).workers, 3)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            download.parse_args(["all", "--workers", "0"])


if __name__ == "__main__":
    unittest.main()
