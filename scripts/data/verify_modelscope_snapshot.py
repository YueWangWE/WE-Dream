#!/usr/bin/env python3
"""Verify a locally downloaded ModelScope dataset snapshot against the hub.

`modelscope download` can report "N file(s) failed to download" and still exit 0,
leaving a snapshot that looks complete. This lists the remote tree and compares
every entry against the local directory by presence and byte size.

Usage:
  python verify_modelscope_snapshot.py <repo_id> <local_dir> [--endpoint HOST]
                                       [--token TOK] [--revision REV]

Exit code is 0 only when nothing is missing and no size differs.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from modelscope.hub.api import HubApi


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("repo_id")
    p.add_argument("local_dir")
    p.add_argument("--endpoint", default=os.environ.get("MS_ENDPOINT", "modelscope.ai"))
    p.add_argument("--token", default=os.environ.get("MODELSCOPE_API_TOKEN"))
    p.add_argument("--revision", default="master")
    p.add_argument("--report", default=None, help="Write missing/mismatch paths here.")
    p.add_argument(
        "--ignore",
        nargs="*",
        default=[".gitattributes", "README.md"],
        help="Remote paths to skip; the hub generates these and they carry no data.",
    )
    return p.parse_args()


PAGE_SIZE = 500


def remote_entries(api: HubApi, args: argparse.Namespace) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    page = 1
    while True:
        files = api.get_dataset_files(
            repo_id=args.repo_id,
            revision=args.revision,
            root_path="/",
            recursive=True,
            page_number=page,
            page_size=PAGE_SIZE,
            endpoint=f"https://{args.endpoint}",
            token=args.token,
        )
        if not files:
            break
        new = 0
        for f in files:
            # Directories carry Type == 'tree'; only blobs have a meaningful size.
            if str(f.get("Type", "")).lower() == "tree":
                continue
            path = f.get("Path") or f.get("path")
            if not path or path in seen:
                continue
            seen.add(path)
            out.append({"path": path, "size": f.get("Size", f.get("size"))})
            new += 1
        print(f"  page {page}: {len(files)} entries ({new} new blobs)", flush=True)
        # The hub ignores paging on some routes; stop once a page adds nothing.
        if new == 0 or len(files) < PAGE_SIZE:
            break
        page += 1
    return out


def main() -> None:
    args = parse_args()
    api = HubApi()
    root = Path(args.local_dir)

    entries = remote_entries(api, args)
    print(f"remote blobs : {len(entries)}")

    ignored = set(args.ignore or ())
    skipped = sum(1 for e in entries if e["path"] in ignored)
    entries = [e for e in entries if e["path"] not in ignored]
    if skipped:
        print(f"ignored      : {skipped} hub-generated file(s)")

    missing, mismatch, unsized = [], [], 0
    for e in entries:
        p = root / e["path"]
        if not p.is_file():
            missing.append(e["path"])
            continue
        size = e["size"]
        if size is None:
            unsized += 1
            continue
        if p.stat().st_size != int(size):
            mismatch.append((e["path"], int(size), p.stat().st_size))

    local_files = sum(1 for _ in root.rglob("*") if _.is_file())
    print(f"local files  : {local_files}")
    print(f"missing      : {len(missing)}")
    print(f"size mismatch: {len(mismatch)}")
    if unsized:
        print(f"(no remote size reported for {unsized} entries; presence-checked only)")

    for m in missing[:20]:
        print(f"  MISSING  {m}")
    for path, want, got in mismatch[:20]:
        print(f"  SIZE     {path}  remote={want} local={got}")

    if args.report:
        Path(args.report).write_text(
            "\n".join(missing + [m[0] for m in mismatch]) + "\n"
        )
        print(f"report -> {args.report}")

    sys.exit(1 if (missing or mismatch) else 0)


if __name__ == "__main__":
    main()
