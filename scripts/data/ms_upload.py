#!/usr/bin/env python3
"""Upload a packaged staging dir to a ModelScope dataset repo.

Token is read from the MS_TOKEN env var (never hard-coded / logged). The
staging dir is expected to contain only data/*.tar, videos/*.tar and meta/*
(see package_for_modelscope.sh) so the whole folder can be uploaded as-is.

upload_folder(use_cache=True) is resumable: re-running skips files already
committed, so a network drop just needs the same command again.

Usage: MS_TOKEN=... python scripts/data/ms_upload.py <repo_id> <stage_dir>
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from modelscope.hub.api import HubApi


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("Usage: MS_TOKEN=... ms_upload.py <repo_id> <stage_dir>")
    repo_id, stage = sys.argv[1], Path(sys.argv[2])
    token = os.environ.get("MS_TOKEN")
    if not token:
        sys.exit("MS_TOKEN env var not set")
    if not stage.is_dir():
        sys.exit(f"stage dir not found: {stage}")

    api = HubApi()
    api.login(token)
    # Idempotent: repo may already exist (created earlier / re-run).
    api.create_repo(
        repo_id=repo_id, token=token, visibility="public",
        repo_type="dataset", exist_ok=True,
    )

    n_data = len(list((stage / "data").glob("*.tar")))
    n_vid = len(list((stage / "videos").glob("*.tar")))
    n_meta = len(list((stage / "meta").glob("*"))) if (stage / "meta").is_dir() else 0
    print(f"[ms_upload] repo={repo_id}", flush=True)
    print(f"[ms_upload] stage={stage}  data_tars={n_data} video_tars={n_vid} meta={n_meta}", flush=True)

    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(stage),
        repo_type="dataset",
        token=token,
        commit_message="Upload EgoVerse LAM-latent pretrain dataset (chunk-level tars)",
        max_workers=8,
        use_cache=True,
    )
    print(f"[ms_upload] DONE {repo_id}", flush=True)


if __name__ == "__main__":
    main()
