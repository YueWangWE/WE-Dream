#!/usr/bin/env bash
# Driver: package + upload both EgoVerse pretrain datasets to ModelScope.
# Pipelined per dataset (package -> upload) so 480 publishes before 360 finishes.
# Resumable: package skips existing tars; upload uses ModelScope cache.
#
# MS_TOKEN must be exported by the CALLER (never stored in this file/logs).
# Usage: MS_TOKEN=... bash scripts/data/run_modelscope_publish.sh

set -euo pipefail

: "${MS_TOKEN:?export MS_TOKEN before running}"

PROJECT=/mnt/beegfs/heng/DreamZero-private
PY=/mnt/beegfs/heng/envs/dreamzero/bin/python
STAGE_ROOT=/mnt/beegfs/heng/ms_stage
cd "$PROJECT"
mkdir -p "$STAGE_ROOT"

publish() {  # $1=dataset_dir_name  $2=repo_id
    local ds="$1" repo="$2"
    local src="data/$ds" stage="$STAGE_ROOT/$ds"
    echo "==================================================================="
    echo "[publish] $ds -> $repo   $(date '+%F %T')"
    echo "==================================================================="
    bash scripts/data/package_for_modelscope.sh "$src" "$stage" 4
    MS_TOKEN="$MS_TOKEN" "$PY" scripts/data/ms_upload.py "$repo" "$stage"
    echo "[publish] $ds COMPLETE  $(date '+%F %T')"
}

publish dreamzero-egoverse-480-pretrain hliang/dreamzero-egoverse-480-pretrain
publish dreamzero-egoverse-360-pretrain hliang/dreamzero-egoverse-360-pretrain

echo "[publish] ALL DONE  $(date '+%F %T')"
