#!/bin/bash
# Convert a multi-task G1 Sonic data root into per-task LeRobot+GEAR datasets.
#
# Input layout:
#   <INPUT_ROOT>/<task_subdir>/episode_*/{data.json,color/...}
#
# For each subdir, reads its task text from MAPPING_JSON and produces:
#   <OUTPUT_ROOT>/<task_subdir>/{data,videos,meta}
#
# Usage:
#   INPUT_ROOT=./data/0422 \
#   OUTPUT_ROOT=./data/g1_sonic_lerobot_0422 \
#   MAPPING_JSON=./scripts/data/g1_sonic_multitask_mapping.json \
#   bash scripts/data/convert_g1_sonic_multitask.sh
#
# Env overrides:
#   FPS=30 TRAIN_RATIO=1.0 VAL_RATIO=0.0 TEST_RATIO=0.0
#   MAX_EPISODES=<int>   # debug: limit per-subdir
#   SKIP_EXISTING=1      # skip subdirs whose output already has meta/embodiment.json
#   INCLUDE_NECK=1       # include states.neck (2) + actions.neck (2);
#                        # state becomes 45, action becomes 80, embodiment_tag=g1_sonic_neck

set -euo pipefail

INPUT_ROOT=${INPUT_ROOT:?"INPUT_ROOT must be set (e.g. ./data/0422)"}
OUTPUT_ROOT=${OUTPUT_ROOT:?"OUTPUT_ROOT must be set (e.g. ./data/g1_sonic_lerobot_0422)"}
MAPPING_JSON=${MAPPING_JSON:-"./scripts/data/g1_sonic_multitask_mapping.json"}

FPS=${FPS:-30}
TRAIN_RATIO=${TRAIN_RATIO:-1.0}
VAL_RATIO=${VAL_RATIO:-0.0}
TEST_RATIO=${TEST_RATIO:-0.0}
SKIP_EXISTING=${SKIP_EXISTING:-0}
INCLUDE_NECK=${INCLUDE_NECK:-0}

if [ "$INCLUDE_NECK" = "1" ]; then
    EMBODIMENT_TAG="g1_sonic_neck"
    STATE_KEYS='{"qpos":[0,29],"hand_joints":[29,43],"neck":[43,45]}'
    ACTION_KEYS='{"hand_joints":[0,14],"neck":[14,16],"token":[16,80]}'
    INCLUDE_NECK_FLAG="--include-neck"
else
    EMBODIMENT_TAG="g1_sonic"
    STATE_KEYS='{"qpos":[0,29],"hand_joints":[29,43]}'
    ACTION_KEYS='{"hand_joints":[0,14],"token":[14,78]}'
    INCLUDE_NECK_FLAG=""
fi

if [ ! -d "$INPUT_ROOT" ]; then
    echo "ERROR: INPUT_ROOT not found: $INPUT_ROOT"
    exit 1
fi
if [ ! -f "$MAPPING_JSON" ]; then
    echo "ERROR: MAPPING_JSON not found: $MAPPING_JSON"
    exit 1
fi

mkdir -p "$OUTPUT_ROOT"

# Enumerate subdirs (sorted). Require a matching task-text entry in MAPPING_JSON.
mapfile -t SUBDIRS < <(find "$INPUT_ROOT" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort)
if [ "${#SUBDIRS[@]}" -eq 0 ]; then
    echo "ERROR: no subdirs found under $INPUT_ROOT"
    exit 1
fi

echo "[multitask] found ${#SUBDIRS[@]} subdir(s) under $INPUT_ROOT"

for SUB in "${SUBDIRS[@]}"; do
    IN_DIR="$INPUT_ROOT/$SUB"
    OUT_DIR="$OUTPUT_ROOT/$SUB"

    TASK_TEXT=$(python -c "import json,sys; m=json.load(open(sys.argv[1])); print(m.get(sys.argv[2], ''))" "$MAPPING_JSON" "$SUB")
    if [ -z "$TASK_TEXT" ]; then
        echo "[multitask] SKIP '$SUB' (no entry in $MAPPING_JSON)"
        continue
    fi

    if [ "$SKIP_EXISTING" = "1" ] && [ -f "$OUT_DIR/meta/embodiment.json" ]; then
        echo "[multitask] SKIP '$SUB' (already converted at $OUT_DIR)"
        continue
    fi

    echo
    echo "============================================================"
    echo "[multitask] $SUB"
    echo "  input      : $IN_DIR"
    echo "  output     : $OUT_DIR"
    echo "  task text  : $TASK_TEXT"
    echo "============================================================"

    EXTRA_ARGS=()
    if [ -n "${MAX_EPISODES:-}" ]; then
        EXTRA_ARGS+=(--max-episodes "$MAX_EPISODES")
    fi
    if [ -n "$INCLUDE_NECK_FLAG" ]; then
        EXTRA_ARGS+=("$INCLUDE_NECK_FLAG")
    fi

    # Step A: JSON+JPG -> LeRobot
    python scripts/data/convert_g1_sonic_to_lerobot.py \
        --input-dir "$IN_DIR" \
        --output-root "$OUT_DIR" \
        --task-text "$TASK_TEXT" \
        --fps "$FPS" \
        --train-ratio "$TRAIN_RATIO" \
        --val-ratio "$VAL_RATIO" \
        --test-ratio "$TEST_RATIO" \
        --overwrite \
        "${EXTRA_ARGS[@]}"

    # Step B: LeRobot -> GEAR metadata
    python scripts/data/convert_lerobot_to_gear.py \
        --dataset-path "$OUT_DIR" \
        --embodiment-tag "$EMBODIMENT_TAG" \
        --state-keys "$STATE_KEYS" \
        --action-keys "$ACTION_KEYS" \
        --task-key annotation.task \
        --force true
done

echo
echo "[multitask] done. Per-task datasets written under: $OUTPUT_ROOT"
echo "[multitask] To train, pass these paths to g1_sonic_training.sh via G1_SONIC_DATA_ROOTS (see docs)."
