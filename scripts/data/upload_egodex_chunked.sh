#!/usr/bin/env bash
#
# 按 chunk 分批上传 Egodex LeRobot 数据集到 HuggingFace。
# 使用 huggingface-cli upload（单次 commit）而非 upload-large-folder，
# 避免因文件数过多触发 API 速率限制或 500 错误。
#
# 用法:
#   bash scripts/data/upload_egodex_chunked.sh [选项]
#
# 选项:
#   --parallel N            并行上传的 chunk 数量（默认 1）
#   --start-chunk N         从第 N 个 chunk 开始（默认 0，用于断点续传）
#   --data-dir PATH         本地数据集根目录
#   --repo REPO             HuggingFace 仓库名
#   --remote-prefix PREFIX  远端目录前缀（默认取 --data-dir 的 basename）
#   --dry-run               只打印要执行的命令，不实际上传

set -uo pipefail

MAX_RETRIES=5
RETRY_DELAY=60
PARALLEL=1
START_CHUNK=0
DATA_DIR="/data/boqianli/liboqian_data/WAM_processed_data/Egodex_hand_pretrain_lerobot"
REPO="Boqian-Li/WAM_Psi_Egodex_dataset"
REMOTE_PREFIX=""
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --parallel)       PARALLEL="$2";       shift 2 ;;
        --start-chunk)    START_CHUNK="$2";     shift 2 ;;
        --data-dir)       DATA_DIR="$2";        shift 2 ;;
        --repo)           REPO="$2";            shift 2 ;;
        --remote-prefix)  REMOTE_PREFIX="$2";   shift 2 ;;
        --dry-run)        DRY_RUN=true;         shift ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
done

# Default REMOTE_PREFIX to the basename of DATA_DIR
if [[ -z "$REMOTE_PREFIX" ]]; then
    REMOTE_PREFIX="$(basename "$DATA_DIR")"
fi

TOTAL_CHUNKS=$(ls -d "${DATA_DIR}/data/chunk-"* 2>/dev/null | wc -l)
if [[ $TOTAL_CHUNKS -eq 0 ]]; then
    echo "错误: 在 ${DATA_DIR}/data/ 下未找到 chunk 目录"
    exit 1
fi
MAX_CHUNK_IDX=$((TOTAL_CHUNKS - 1))

echo "============================================"
echo "  Egodex 分批上传"
echo "  仓库:       ${REPO}"
echo "  数据目录:   ${DATA_DIR}"
echo "  chunk 范围: ${START_CHUNK} ~ ${MAX_CHUNK_IDX} (共 ${TOTAL_CHUNKS} 个)"
echo "  并行数:     ${PARALLEL}"
echo "  Dry run:    ${DRY_RUN}"
echo "============================================"

upload_with_retry() {
    local label="$1"
    local desc="$2"
    shift 2
    local attempt=1
    while true; do
        if "$@"; then
            return 0
        fi
        if [[ $attempt -ge $MAX_RETRIES ]]; then
            echo "[${label}] ${desc} 重试 ${MAX_RETRIES} 次后仍然失败，退出"
            exit 1
        fi
        local wait_time=$(( RETRY_DELAY * attempt ))
        echo "[${label}] ${desc} 失败 (第 ${attempt} 次)，${wait_time}s 后重试..."
        sleep "$wait_time"
        attempt=$((attempt + 1))
    done
}

upload_chunk() {
    local chunk_name="$1"
    local label="$2"

    echo "[${label}] 上传 data/${chunk_name} ..."
    if [[ "$DRY_RUN" == true ]]; then
        echo "[DRY RUN] huggingface-cli upload ${REPO} ${DATA_DIR}/data/${chunk_name} ${REMOTE_PREFIX}/data/${chunk_name} --repo-type=dataset"
        echo "[DRY RUN] huggingface-cli upload ${REPO} ${DATA_DIR}/videos/${chunk_name} ${REMOTE_PREFIX}/videos/${chunk_name} --repo-type=dataset"
    else
        upload_with_retry "${label}" "data/${chunk_name}" \
            env HF_XET_HIGH_PERFORMANCE=1 huggingface-cli upload \
            "${REPO}" "${DATA_DIR}/data/${chunk_name}" "${REMOTE_PREFIX}/data/${chunk_name}" --repo-type=dataset

        echo "[${label}] 上传 videos/${chunk_name} ..."
        upload_with_retry "${label}" "videos/${chunk_name}" \
            env HF_XET_HIGH_PERFORMANCE=1 huggingface-cli upload \
            "${REPO}" "${DATA_DIR}/videos/${chunk_name}" "${REMOTE_PREFIX}/videos/${chunk_name}" --repo-type=dataset
    fi

    echo "[${label}] ${chunk_name} 完成 ($(date '+%H:%M:%S'))"
}

if [[ $START_CHUNK -eq 0 ]]; then
    echo ""
    echo ">>> 上传 meta 目录..."
    if [[ "$DRY_RUN" == true ]]; then
        echo "[DRY RUN] huggingface-cli upload ${REPO} ${DATA_DIR}/meta ${REMOTE_PREFIX}/meta --repo-type=dataset"
    else
        HF_XET_HIGH_PERFORMANCE=1 huggingface-cli upload \
            "${REPO}" "${DATA_DIR}/meta" "${REMOTE_PREFIX}/meta" --repo-type=dataset
    fi
    echo ">>> meta 上传完成"
fi

for i in $(seq $START_CHUNK $MAX_CHUNK_IDX); do
    chunk_name=$(printf "chunk-%03d" "$i")
    label="${i}/${MAX_CHUNK_IDX}"

    if [[ $PARALLEL -eq 1 ]]; then
        upload_chunk "${chunk_name}" "${label}"
    else
        upload_chunk "${chunk_name}" "${label}" &
        if (( (i - START_CHUNK + 1) % PARALLEL == 0 )); then
            wait
        fi
    fi
done
wait

echo ""
echo "============================================"
echo "  全部上传完成!"
echo "============================================"
