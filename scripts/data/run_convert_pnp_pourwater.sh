#!/usr/bin/env bash
# 把 data/pnp_pourwater 的 17 个子任务转换成 LeRobot+GEAR(g1_sonic_neck)。
#
# 用法(在任意目录都行,脚本会自动切到仓库根):
#   bash scripts/data/run_convert_pnp_pourwater.sh smoke   # 每个子任务只转 1 条,先验证管线
#   bash scripts/data/run_convert_pnp_pourwater.sh         # 全量转换
#
# 输出: data/g1_sonic_lerobot_pnp_pourwater/<子任务>/{data,videos,meta}
# 含 neck: embodiment=g1_sonic_neck, state=45, action=80
set -euo pipefail
cd "$(dirname "$0")/../.."   # repo root

export INPUT_ROOT=./data/pnp_pourwater
export OUTPUT_ROOT=./data/g1_sonic_lerobot_pnp_pourwater
export MAPPING_JSON=./scripts/data/pnp_pourwater_multitask_mapping.json
export INCLUDE_NECK=1
# 想断点续转(已转好的子任务跳过)可取消下一行注释:
# export SKIP_EXISTING=1

if [ "${1:-}" = "smoke" ]; then
    export MAX_EPISODES=1
    echo "[run] SMOKE mode: 每个子任务只转 1 条"
fi

bash scripts/data/convert_g1_sonic_multitask.sh
