#!/usr/bin/env python3
"""列出数据集文件并输出 download_hf_manifest_curl.sh 所需的 TSV（subdir \\t rel \\t size \\t url）。

请在能访问 HuggingFace API 的环境执行一次（本地笔记本、有外网的登录机等），将生成的文件拷到集群 beegfs。

用法:
  export HF_TOKEN=hf_xxx   # 私有仓库需要
  python scripts/data/generate_hf_dataset_manifest.py \\
      Boqian-Li/WAM_Psi_Egodex_dataset dataset \"\" \\
      > /path/to/WAM_Psi_Egodex_dataset.tsv

参数:
  1) repo_id
  2) repo_type   dataset | model | space （默认 dataset）
  3) subdir      manifest 第 1 列前缀；常用 \"\" 表示文件直接落在 TARGET/<rel>
  4) revision    可选，默认 main

TSV 列: subdir, rel, size_bytes, url
"""

from __future__ import annotations

import os
import sys

from huggingface_hub import HfApi, hf_hub_url


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        sys.exit(2)

    repo_id = sys.argv[1]
    repo_type = sys.argv[2] if len(sys.argv) > 2 else "dataset"
    subdir_prefix = sys.argv[3] if len(sys.argv) > 3 else ""
    revision = sys.argv[4] if len(sys.argv) > 4 else None

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)

    tree_kw: dict = {
        "repo_id": repo_id,
        "repo_type": repo_type,
        "recursive": True,
    }
    if revision:
        tree_kw["revision"] = revision

    for item in api.list_repo_tree(**tree_kw):
        path = getattr(item, "path", None)
        size = getattr(item, "size", None)
        if not path or size is None:
            continue
        url_kw: dict = {
            "repo_id": repo_id,
            "filename": path,
            "repo_type": repo_type,
        }
        if revision:
            url_kw["revision"] = revision
        url = hf_hub_url(**url_kw)
        print(f"{subdir_prefix}\t{path}\t{size}\t{url}")


if __name__ == "__main__":
    main()
