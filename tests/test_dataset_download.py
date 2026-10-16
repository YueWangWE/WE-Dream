"""Offline download/extraction checks, including interruption and file safety."""

from argparse import Namespace
from contextlib import redirect_stderr
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("dataset_download", ROOT / "scripts/data/download_pretrain_dataset.py")
download = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(download)


def archive_bytes(members):
    result = io.BytesIO()
    with tarfile.open(fileobj=result, mode="w") as bundle:
        for name, content, kind in members:
            member = tarfile.TarInfo(name)
            member.type = kind
            member.size = len(content) if kind == tarfile.REGTYPE else 0
            if kind == tarfile.SYMTYPE:
                member.linkname = "../../outside"
            bundle.addfile(member, io.BytesIO(content) if member.isfile() else None)
    return result.getvalue()


class FakeHub:
    def __init__(self, payload, fail=None):
        self.payload = payload
        self.fail = fail
        self.downloads = []
        self.entries = [{"Path": path, "Type": "blob", "Size": len(data),
                         "Sha256": hashlib.sha256(data).hexdigest()} for path, data in payload.items()]
        self.legacy = SimpleNamespace(list_dataset_files_paginated=lambda *args, **kwargs: self.entries)

    def download_file(self, repo_id, *, file_path, local_dir, expected_sha256, **kwargs):
        self.downloads.append(file_path)
        if file_path == self.fail:
            raise ConnectionError("Interrupted transfer")
        data = self.payload[file_path]
        assert hashlib.sha256(data).hexdigest() == expected_sha256
        target = Path(local_dir) / file_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return target


class DatasetDownloadTests(unittest.TestCase):
    def test_real_layout_for_all_six_dataset_names(self):
        info = {
            "total_episodes": 1, "chunks_size": 1000,
            "features": {"observation.images.front": {"dtype": "video"}},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        }
        for name in download.DATASETS:
            with self.subTest(dataset=name), tempfile.TemporaryDirectory() as temporary:
                payload = {
                    "meta/info.json": json.dumps(info).encode(),
                    "meta/episodes.jsonl": b'{"episode_index": 0}\n',
                    "README.md": b"This is not a training file.",
                }
                data_member = "chunk-000/episode_000000.parquet"
                video_member = "chunk-000/observation.images.front/episode_000000.mp4"
                if name.startswith("egodex"):
                    payload["data/chunk-000.tar"] = archive_bytes([(data_member, b"parquet", tarfile.REGTYPE)])
                    payload["videos/chunk-000.tar"] = archive_bytes([(video_member, b"mp4", tarfile.REGTYPE)])
                else:
                    payload["data/" + data_member] = b"parquet"
                    payload["videos/" + video_member] = b"mp4"
                hub = FakeHub(payload)
                args = Namespace(dataset=name, data_root=temporary, workers=2)
                download.run(args, hub)
                root = Path(temporary) / name
                self.assertEqual((root / "data" / data_member).read_bytes(), b"parquet")
                self.assertEqual((root / "videos" / video_member).read_bytes(), b"mp4")
                self.assertNotIn("README.md", hub.downloads)
                self.assertEqual(json.loads((root / ".download/release.json").read_text())["episodes"], 1)
                hub.downloads.clear()
                download.run(args, hub)
                self.assertFalse(any(path.endswith(".tar") for path in hub.downloads))

    def test_all_command_produces_six_separate_training_roots(self):
        info = {
            "total_episodes": 1, "chunks_size": 1000,
            "features": {"observation.images.front": {"dtype": "video"}},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        }
        hub = FakeHub({
            "meta/info.json": json.dumps(info).encode(),
            "meta/episodes.jsonl": b'{"episode_index": 0}\n',
            "data/chunk-000/episode_000000.parquet": b"parquet",
            "videos/chunk-000/observation.images.front/episode_000000.mp4": b"mp4",
        })
        with tempfile.TemporaryDirectory() as temporary, mock.patch.dict(os.environ, {}, clear=True):
            args = download.parse_args(["all", "--data-root", temporary])
            download.run_selected(args, hub)
            self.assertEqual(args.dataset, "all")
            self.assertEqual({p.name for p in Path(temporary).iterdir()}, set(download.DATASETS))
            for name, revision in download.DATASETS.items():
                root = Path(temporary) / name
                state = json.loads((root / ".download/release.json").read_text())
                self.assertEqual(state["repo_id"], "Boqian_Li/" + name)
                self.assertEqual(state["revision"], revision)
                self.assertEqual(download.validate_layout(root), 1)

    def test_worker_defaults_and_override_precedence(self):
        cases = [({}, [], 128), ({"MAX_WORKERS": "64"}, [], 64),
                 ({"MAX_WORKERS": "64"}, ["--workers", "16"], 16),
                 ({"MAX_WORKERS": "invalid"}, ["--workers", "8"], 8)]
        for environment, flags, expected in cases:
            with self.subTest(environment=environment, flags=flags):
                with mock.patch.dict(os.environ, environment, clear=True):
                    args = download.parse_args(["egodex_latentaction", *flags])
                self.assertEqual(args.workers, expected)

    def test_invalid_worker_count_fails_before_downloading(self):
        cases = [({}, ["--workers", "0"]), ({}, ["--workers", "-1"]),
                 ({"MAX_WORKERS": "0"}, []), ({"MAX_WORKERS": "invalid"}, [])]
        for environment, flags in cases:
            with self.subTest(environment=environment, flags=flags):
                with mock.patch.dict(os.environ, environment, clear=True), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as raised:
                        download.parse_args(["all", *flags])
                self.assertEqual(raised.exception.code, 2)

    def test_failed_download_does_not_report_ready_and_can_resume(self):
        payload = {"meta/info.json": b"{}", "data/episode.parquet": b"parquet"}
        with tempfile.TemporaryDirectory() as temporary:
            hub = FakeHub(payload, fail="data/episode.parquet")
            args = Namespace(dataset="egoverse_360_latentaction", data_root=temporary, workers=2)
            with self.assertRaises(ConnectionError):
                download.run(args, hub)
            root = Path(temporary) / args.dataset
            self.assertFalse((root / ".download/release.json").exists())
            self.assertTrue((root / "meta/info.json").exists())
            hub.fail = None
            entry = next(e for e in hub.entries if e["Path"].startswith("data/"))
            download.download_entry(hub, "owner/repo", "revision", root, entry)
            self.assertEqual((root / entry["Path"]).read_bytes(), b"parquet")

    def test_reject_unsafe_archive_members(self):
        bad_members = [
            ("../outside", b"bad", tarfile.REGTYPE),
            ("/outside", b"bad", tarfile.REGTYPE),
            ("chunk-000/../../outside", b"bad", tarfile.REGTYPE),
            ("chunk-000/link", b"", tarfile.SYMTYPE),
            ("chunk-000/link", b"", tarfile.LNKTYPE),
        ]
        for bad in bad_members:
            with self.subTest(member=bad), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                raw = archive_bytes([("chunk-000/safe", b"safe", tarfile.REGTYPE), bad])
                hub = FakeHub({"data/chunk-000.tar": raw})
                with self.assertRaises(ValueError):
                    download.download_entry(hub, "owner/repo", "revision", root, hub.entries[0])
                self.assertFalse((root / "data/chunk-000").exists())
                self.assertTrue((root / ".download/archives/data/chunk-000.tar").exists())

    def test_existing_conflicting_chunk_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            existing = root / "data/chunk-000/sample.parquet"
            existing.parent.mkdir(parents=True)
            existing.write_bytes(b"keep my data")
            raw = archive_bytes([("chunk-000/sample.parquet", b"remote data", tarfile.REGTYPE)])
            hub = FakeHub({"data/chunk-000.tar": raw})
            with self.assertRaises(FileExistsError):
                download.download_entry(hub, "owner/repo", "revision", root, hub.entries[0])
            self.assertEqual(existing.read_bytes(), b"keep my data")

    def test_recover_installed_chunk_without_completion_marker(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            existing = root / "data/chunk-000/sample.parquet"
            existing.parent.mkdir(parents=True)
            existing.write_bytes(b"remote data")
            before = existing.stat().st_mtime_ns
            raw = archive_bytes([("chunk-000/sample.parquet", b"remote data", tarfile.REGTYPE)])
            hub = FakeHub({"data/chunk-000.tar": raw})
            download.download_entry(hub, "owner/repo", "revision", root, hub.entries[0])
            self.assertEqual(existing.stat().st_mtime_ns, before)
            self.assertTrue(download.restored(root, hub.entries[0]))
            existing.unlink()
            self.assertFalse(download.restored(root, hub.entries[0]))
            download.download_entry(hub, "owner/repo", "revision", root, hub.entries[0])
            self.assertEqual(existing.read_bytes(), b"remote data")

    def test_reject_existing_symlink(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "root"
            root.mkdir()
            outside = Path(temporary) / "outside"
            outside.mkdir()
            (root / "data").symlink_to(outside, target_is_directory=True)
            with self.assertRaises(ValueError):
                download.safe_path(root, "data/file")
            self.assertEqual(list(outside.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
