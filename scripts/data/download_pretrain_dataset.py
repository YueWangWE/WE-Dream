#!/usr/bin/env python3
"""Download a verified WE-Dream dataset snapshot into its training-ready layout."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile


# Pin the six verified releases; repository settings can change independently.
DATASETS = {
    "egodex_latentaction": "c4791140f6faab1adbfc4bd7a1127d3a352d3d45",
    "egoverse_360_latentaction": "96d129aa20ef55f8193a0f94fc1cb3fd52930d5b",
    "egoverse_480_latentaction": "ad469bd6e4bc4caafaaf3a869181c61b374d4986",
    "egodex_handaction": "66e6ede3aafbdaa8be181c9ba0b73788433d4e89",
    "egoverse_mecka_bimanual_360_handaction": "3896228cbcaa27f47ce5e86a6d107b3efb5cf330",
    "egoverse_aria_scale_480_handaction": "79d981a26a4b84eafd91adf894fd5a19a843a97b",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_path(root, relative):
    """Reject paths and existing symlinks that could escape the chosen root."""
    relative = PurePosixPath(relative)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"Unsafe dataset path: {relative}")
    target = root.joinpath(*relative.parts)
    for parent in (target, *target.parents):
        if parent == root:
            break
        if parent.is_symlink():
            raise ValueError(f"Dataset path contains a symlink: {parent}")
    return target


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def restored(root, entry):
    marker = safe_path(root, ".download/restored/" + entry["Path"] + ".json")
    if not marker.is_file():
        return False
    state = json.loads(marker.read_text())
    if state.get("archive_sha256") != entry["Sha256"]:
        return False
    for relative, stamp in state["files"].items():
        path = safe_path(root, relative)
        if not path.is_file():
            return False
        stat = path.stat()
        if [stat.st_size, stat.st_mtime_ns] != stamp:
            return False
    return bool(state["files"])


def unpack_chunk(archive, root, entry):
    """Install one checked tar atomically; never replace a conflicting chunk."""
    relative = PurePosixPath(entry["Path"])
    if len(relative.parts) != 2 or relative.parts[0] not in {"data", "videos"}:
        raise ValueError(f"Unexpected archive location: {relative}")
    chunk = relative.stem
    if not chunk.startswith("chunk-"):
        raise ValueError(f"Unexpected archive name: {relative}")
    parent = safe_path(root, relative.parts[0])
    parent.mkdir(parents=True, exist_ok=True)
    staging_parent = safe_path(root, ".download/extract")
    staging_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=staging_parent) as temporary:
        stage = Path(temporary)
        members = {}
        with tarfile.open(archive, "r:") as bundle:
            for member in bundle:
                name = PurePosixPath(member.name)
                if not name.parts or name.parts[0] != chunk:
                    raise ValueError(f"Unexpected archive member: {member.name}")
                destination = safe_path(stage, member.name)
                if member.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile() or member.name in members:
                    raise ValueError(f"Unsupported or duplicate archive member: {member.name}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as source, destination.open("xb") as target:
                    shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
                if destination.stat().st_size != member.size:
                    raise ValueError(f"Truncated archive member: {member.name}")
                members[member.name] = member.size
        if not members:
            raise ValueError(f"Empty archive: {relative}")
        final = safe_path(parent, chunk)
        if final.exists():
            existing = {str(p.relative_to(parent)) for p in final.rglob("*") if p.is_file()}
            if not existing.issubset(members):
                raise FileExistsError(f"Existing chunk differs; leaving it untouched: {final}")
            for name in existing:
                path = safe_path(parent, name)
                if path.stat().st_size != members[name] or sha256(path) != sha256(stage / name):
                    raise FileExistsError(f"Existing file differs; leaving it untouched: {path}")
            for name in members.keys() - existing:
                path = safe_path(parent, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                # Install only missing files; link() refuses to overwrite a file.
                os.link(stage / name, path)
        else:
            (stage / chunk).rename(final)
        files = {}
        for name in members:
            path = safe_path(parent, name)
            stat = path.stat()
            files[str(path.relative_to(root))] = [stat.st_size, stat.st_mtime_ns]
        marker = safe_path(root, ".download/restored/" + entry["Path"] + ".json")
        save_json(marker, {"archive_sha256": entry["Sha256"], "files": files})
    # A completed chunk is now installed and recorded, so its tar is disposable.
    archive.unlink()


def download_entry(api, repo_id, revision, root, entry):
    relative = entry["Path"]
    safe_path(root, relative)
    archive = relative.endswith(".tar")
    if archive and restored(root, entry):
        return
    destination = safe_path(root, ".download/archives") if archive else root
    safe_path(destination, relative)
    path = Path(api.download_file(
        repo_id,
        repo_type="dataset",
        file_path=relative,
        revision=revision,
        local_dir=destination,
        expected_sha256=entry["Sha256"],
    ))
    if path.stat().st_size != entry["Size"]:
        raise ValueError(f"Incomplete download: {relative}")
    if archive:
        unpack_chunk(path, root, entry)


def validate_layout(root):
    info = json.loads((root / "meta/info.json").read_text())
    videos = [key for key, feature in info["features"].items() if feature.get("dtype") == "video"]
    count = 0
    with (root / "meta/episodes.jsonl").open() as stream:
        for line in stream:
            episode = json.loads(line)["episode_index"]
            fields = {"episode_index": episode, "episode_chunk": episode // info["chunks_size"]}
            paths = [info["data_path"].format(**fields)]
            paths += [info["video_path"].format(**fields, video_key=key) for key in videos]
            for relative in paths:
                if not safe_path(root, relative).is_file():
                    raise FileNotFoundError(f"Missing dataset file: {relative}")
            count += 1
    if count != info["total_episodes"] or not videos:
        raise ValueError("Episode/video metadata is incomplete")
    return count


def run(args, api):
    root = Path(args.data_root).expanduser() / args.dataset
    if root.is_symlink():
        raise ValueError(f"Dataset destination is a symlink: {root}")
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve()
    safe_path(root, ".download").mkdir(exist_ok=True)
    repo_id = "Boqian_Li/" + args.dataset
    revision = DATASETS[args.dataset]
    print(f"Listing {repo_id}@{revision[:8]} ...", flush=True)
    # Request larger pages explicitly: these repositories contain many files.
    entries = api.legacy.list_dataset_files_paginated(repo_id, revision=revision, page_size=1000)
    files = []
    seen = set()
    for entry in entries:
        if entry["Type"] != "blob":
            continue
        path = PurePosixPath(entry["Path"])
        if not path.parts or path.parts[0] not in {"meta", "data", "videos"}:
            continue
        safe_path(root, entry["Path"])
        if entry["Path"] in seen or len(entry.get("Sha256", "")) != 64:
            raise ValueError(f"Invalid file listing: {path}")
        seen.add(entry["Path"])
        files.append(entry)
    if not files or "meta/info.json" not in seen:
        raise ValueError("No complete dataset listing; check access approval and token")
    loose = [entry for entry in files if not entry["Path"].endswith(".tar")]
    archives = sorted((entry for entry in files if entry["Path"].endswith(".tar")), key=lambda e: e["Path"])
    print(f"Downloading {len(files):,} files ({sum(e['Size'] for e in files) / 1e9:,.1f} GB) to {root}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        # Calling download_file directly makes any individual failure fail the run.
        try:
            results = pool.map(lambda entry: download_entry(api, repo_id, revision, root, entry), loose)
            for index, _ in enumerate(results, 1):
                if index % 1000 == 0:
                    print(f"Downloaded {index:,}/{len(loose):,} loose files", flush=True)
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    # Download/extract/delete one archive at a time to avoid a second full copy.
    for index, entry in enumerate(archives, 1):
        print(f"Chunk {index}/{len(archives)}: {entry['Path']}", flush=True)
        download_entry(api, repo_id, revision, root, entry)
    count = validate_layout(root)
    save_json(root / ".download/release.json", {"repo_id": repo_id, "revision": revision, "episodes": count})
    print(f"Ready: {root} ({count:,} episodes)")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["all", *DATASETS])
    parser.add_argument("--data-root", default="data/pretrain", help="Parent directory (default: data/pretrain)")
    parser.add_argument(
        "--workers", type=int, default=os.environ.get("MAX_WORKERS", "128"),
        help="Parallel loose-file downloads (default: MAX_WORKERS or 128)",
    )
    parser.add_argument("--endpoint", default=os.environ.get("MODELSCOPE_ENDPOINT", "https://modelscope.ai"))
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers / MAX_WORKERS must be positive")
    return args


def run_selected(args, api):
    names = DATASETS if args.dataset == "all" else [args.dataset]
    for name in names:
        run(argparse.Namespace(**{**vars(args), "dataset": name}), api)


def main():
    args = parse_args()
    try:
        from modelscope_hub import HubApi
    except ImportError:
        raise SystemExit("Install the download dependency: python -m pip install modelscope-hub==0.4.6") from None
    run_selected(args, HubApi(endpoint=args.endpoint, token=os.environ.get("MODELSCOPE_API_TOKEN")))


if __name__ == "__main__":
    main()
