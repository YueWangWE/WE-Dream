#!/bin/bash
# Robust HuggingFace dataset downloader with retry and 429 fallback detection.
#
# Usage:
#   bash scripts/data/download_hf_dataset.sh <REPO> <INCLUDE_PATTERN> <LOCAL_DIR> [MAX_RETRIES] [WAIT_SECONDS]
#
# Examples:
#   # Download EgoDex
#   bash scripts/data/download_hf_dataset.sh \
#       Boqian-Li/WAM_Psi_Egodex_dataset \
#       "Egodex_hand_pretrain_lerobot/**" \
#       /mnt/beegfs/datasets/boqianli/liboqian_data/WAM_processed_data/
#
#   # Download EgoVerse (if hosted)
#   bash scripts/data/download_hf_dataset.sh \
#       Boqian-Li/WAM_Psi_Egoverse_dataset \
#       "EgoVerse_hand_pretrain_lerobot_360/**" \
#       /mnt/beegfs/datasets/boqianli/liboqian_data/WAM_processed_data/

set -uo pipefail

REPO="${1:?Usage: $0 <REPO> <INCLUDE_PATTERN> <LOCAL_DIR> [MAX_RETRIES] [WAIT_SECONDS]}"
INCLUDE="${2:?Missing INCLUDE_PATTERN}"
LOCAL_DIR="${3:?Missing LOCAL_DIR}"
MAX_RETRIES="${4:-100}"
WAIT_SECONDS="${5:-180}"

for ((i=1; i<=MAX_RETRIES; i++)); do
    echo "=== 第 $i 次尝试下载 ($(date)) ==="

    EXIT_CODE=0
    OUTPUT=$(hf download "$REPO" \
        --repo-type dataset \
        --include "$INCLUDE" \
        --local-dir "$LOCAL_DIR" 2>&1) || EXIT_CODE=$?

    echo "$OUTPUT"

    # huggingface_hub 有多种静默失败模式（exit code 仍为 0）：
    # 1. 429 降级：输出 "Returning existing local_dir"
    # 2. 线程内异常：输出 Error/Exception traceback 但主进程不传播错误码
    SILENT_FAIL=false
    if echo "$OUTPUT" | grep -q "Returning existing local_dir"; then
        echo "=== 下载未完成（429 降级返回本地目录），等待 ${WAIT_SECONDS} 秒后重试... ==="
        SILENT_FAIL=true
    elif echo "$OUTPUT" | grep -qE "Error|Exception|Traceback"; then
        echo "=== 下载未完成（检测到异常但 exit code=0），等待 ${WAIT_SECONDS} 秒后重试... ==="
        SILENT_FAIL=true
    fi

    if [ "$SILENT_FAIL" = true ]; then
        sleep "$WAIT_SECONDS"
        continue
    fi

    if [ $EXIT_CODE -eq 0 ]; then
        echo "=== 下载成功! ==="
        exit 0
    fi

    echo "=== 下载失败 (exit code: $EXIT_CODE)，等待 ${WAIT_SECONDS} 秒后重试... ==="
    sleep "$WAIT_SECONDS"
done

echo "=== 已达最大重试次数 ($MAX_RETRIES)，放弃下载 ==="
exit 1
