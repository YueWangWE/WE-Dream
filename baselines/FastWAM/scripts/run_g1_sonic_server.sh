#!/usr/bin/env bash
# Default launcher for the FastWAM G1 SONIC websocket server.
#
# Per-chunk dumps (input frames + actions + timing jsonl) are recorded under
# ${OUTPUT_DIR} so each real-world test session has a video + action trace.
#
# Override any of the following env vars on the command line, e.g.:
#   CKPT=/path/to/step_005300.pt \
#   STATS=/path/to/dataset_stats.json \
#   PROMPT="pick up the red box" \
#   bash scripts/run_g1_sonic_server.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DREAMZERO_ROOT="$(cd "${PROJECT_ROOT}/../.." && pwd)"
CALLER_CWD="$(pwd)"

# fastwam_env.sh sources the repo .env. Preserve command-line OUTPUT_DIR so
# `OUTPUT_DIR=... bash scripts/run_g1_sonic_server.sh` stays meaningful even
# when the local .env also defines OUTPUT_DIR.
USER_OUTPUT_DIR_SET=0
if [ "${OUTPUT_DIR+x}" ]; then
  USER_OUTPUT_DIR="${OUTPUT_DIR}"
  USER_OUTPUT_DIR_SET=1
fi

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/fastwam_env.sh"

if [ "${USER_OUTPUT_DIR_SET}" = "1" ]; then
  OUTPUT_DIR="${USER_OUTPUT_DIR}"
else
  unset OUTPUT_DIR
fi
unset USER_OUTPUT_DIR_SET
unset USER_OUTPUT_DIR

# ---- required ---------------------------------------------------------------
CKPT=${CKPT:?must set CKPT to a FastWAM .pt checkpoint}
STATS=${STATS:?must set STATS to the matching dataset_stats.json}
PROMPT=${PROMPT:?must set PROMPT to the live-robot task prompt}
if [ "${CKPT#/}" = "${CKPT}" ]; then
  CKPT="${CALLER_CWD}/${CKPT}"
fi
if [ "${STATS#/}" = "${STATS}" ]; then
  STATS="${CALLER_CWD}/${STATS}"
fi

# ---- defaults ---------------------------------------------------------------
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-5000}
DEVICE=${DEVICE:-cuda:0}
NUM_INFERENCE_STEPS=${NUM_INFERENCE_STEPS:-5}
TASK_CONFIG=${TASK_CONFIG:-g1_sonic_raw_1cam_320x192_24a}
MIXED_PRECISION=${MIXED_PRECISION:-bf16}
LOG_EVERY=${LOG_EVERY:-1}
WARMUP_CALLS=${WARMUP_CALLS:-3}
if [ -z "${PYTHON:-}" ]; then
  if [ -x "${FASTWAM_UV_ENV}/bin/python" ]; then
    PYTHON="${FASTWAM_UV_ENV}/bin/python"
  elif [ -n "${PYTHON_BIN:-}" ]; then
    PYTHON="${PYTHON_BIN}"
  else
    PYTHON=python
  fi
fi
# Deterministic action latents usually reduce chunk-to-chunk jitter. Set
# SEED=none to recover stochastic per-request diffusion noise.
SEED=${SEED:-0}
RAND_DEVICE=${RAND_DEVICE:-${DEVICE}}
ENABLE_RTC=${ENABLE_RTC:-0}
case "${ENABLE_RTC}" in
  1|true|TRUE|yes|YES) RTC_ON=1 ;;
  *) RTC_ON=0 ;;
esac
if [ "${RTC_ON}" = "1" ]; then
  SMOOTH_BOUNDARY_STEPS=${SMOOTH_BOUNDARY_STEPS:-0}
else
  SMOOTH_BOUNDARY_STEPS=${SMOOTH_BOUNDARY_STEPS:-4}
fi
SMOOTH_BOUNDARY_DIMS=${SMOOTH_BOUNDARY_DIMS:-all}
DUMP_EVERY=${DUMP_EVERY:-1}
DUMP_IMAGES=${DUMP_IMAGES:-1}
DUMP_SESSION_VIDEO=${DUMP_SESSION_VIDEO:-1}
DUMP_VIDEO_FPS=${DUMP_VIDEO_FPS:-5}
EVAL_INDEX=${EVAL_INDEX:-0}
RTC_PREDICTION_HORIZON=${RTC_PREDICTION_HORIZON:-24}
RTC_MIN_EXEC_HORIZON=${RTC_MIN_EXEC_HORIZON:-15}
RTC_DELAY_BUFFER_SIZE=${RTC_DELAY_BUFFER_SIZE:-6}
RTC_INIT_DELAY=${RTC_INIT_DELAY:-6}
RTC_MAX_DELAY=${RTC_MAX_DELAY:-8}
RTC_CONTROL_HZ=${RTC_CONTROL_HZ:-30}
RTC_NUM_INFERENCE_STEPS=${RTC_NUM_INFERENCE_STEPS:-8}
RTC_RESET_IDLE_SEC=${RTC_RESET_IDLE_SEC:-30}
ALLOW_RTC_WITH_BOUNDARY_SMOOTHING=${ALLOW_RTC_WITH_BOUNDARY_SMOOTHING:-0}
STRICT_STATS_MATCH=${STRICT_STATS_MATCH:-0}
PRINT_CMD_ONLY=${PRINT_CMD_ONLY:-0}

# Per-session dump dir. By default this follows scripts/serve/g1_sonic_server_liang.py:
# <checkpoint-parent>/real_world_eval_gen_<YYYYMMDD>_<index>/<checkpoint-name>.
# Override OUTPUT_DIR to pin a path; pass OUTPUT_DIR=none to disable recording.
DATE_SUFFIX=${DATE_SUFFIX:-$(date +%Y%m%d)}
CKPT_PARENT="$(dirname "${CKPT}")"
CKPT_NAME="$(basename "${CKPT}")"
OUTPUT_DIR=${OUTPUT_DIR:-${CKPT_PARENT}/real_world_eval_gen_${DATE_SUFFIX}_${EVAL_INDEX}/${CKPT_NAME}}
if [ "${OUTPUT_DIR}" != "none" ] && [ "${OUTPUT_DIR#/}" = "${OUTPUT_DIR}" ]; then
  OUTPUT_DIR="${CALLER_CWD}/${OUTPUT_DIR}"
fi

# ---- run --------------------------------------------------------------------
cd "${PROJECT_ROOT}"

CMD=(
  "${PYTHON}" scripts/serve_g1_sonic_server.py
    --checkpoint "${CKPT}"
    --dataset-stats "${STATS}"
    --task-config "${TASK_CONFIG}"
    --host "${HOST}"
    --port "${PORT}"
    --device "${DEVICE}"
    --mixed-precision "${MIXED_PRECISION}"
    --num-inference-steps "${NUM_INFERENCE_STEPS}"
    --warmup-prompt "${PROMPT}"
    --warmup-calls "${WARMUP_CALLS}"
    --log-every "${LOG_EVERY}"
    --smooth-boundary-steps "${SMOOTH_BOUNDARY_STEPS}"
    --smooth-boundary-dims "${SMOOTH_BOUNDARY_DIMS}"
    --dump-every "${DUMP_EVERY}"
    --dump-video-fps "${DUMP_VIDEO_FPS}"
)

if [ "${SEED}" != "none" ]; then
  CMD+=(--seed "${SEED}" --rand-device "${RAND_DEVICE}")
fi

if [ "${RTC_ON}" = "1" ]; then
  CMD+=(
    --enable-rtc
    --rtc-prediction-horizon "${RTC_PREDICTION_HORIZON}"
    --rtc-min-exec-horizon "${RTC_MIN_EXEC_HORIZON}"
    --rtc-delay-buffer-size "${RTC_DELAY_BUFFER_SIZE}"
    --rtc-init-delay "${RTC_INIT_DELAY}"
    --rtc-max-delay "${RTC_MAX_DELAY}"
    --rtc-control-hz "${RTC_CONTROL_HZ}"
    --rtc-num-inference-steps "${RTC_NUM_INFERENCE_STEPS}"
    --rtc-reset-idle-sec "${RTC_RESET_IDLE_SEC}"
  )
  case "${ALLOW_RTC_WITH_BOUNDARY_SMOOTHING}" in
    1|true|TRUE|yes|YES) CMD+=(--allow-rtc-with-boundary-smoothing) ;;
  esac
fi

case "${STRICT_STATS_MATCH}" in
  1|true|TRUE|yes|YES) CMD+=(--strict-stats-match) ;;
esac

if [ "${OUTPUT_DIR}" != "none" ]; then
  if [ "${PRINT_CMD_ONLY}" != "1" ]; then
    mkdir -p "${OUTPUT_DIR}"
  fi
  CMD+=(--output-dir "${OUTPUT_DIR}")
  echo "[run-server] Recording per-chunk dumps under: ${OUTPUT_DIR}"
  if [ "${DUMP_IMAGES}" = "1" ]; then
    CMD+=(--dump-images)
  fi
  if [ "${DUMP_SESSION_VIDEO}" = "1" ]; then
    CMD+=(--dump-session-video)
  fi
else
  echo "[run-server] OUTPUT_DIR=none → recording disabled."
fi

echo "[run-server] $(date) launching FastWAM server on ${HOST}:${PORT} (python=${PYTHON}, device=${DEVICE}, steps=${NUM_INFERENCE_STEPS}, seed=${SEED}, smooth_steps=${SMOOTH_BOUNDARY_STEPS}, rtc=${RTC_ON}, dump_images=${DUMP_IMAGES}, dump_session_video=${DUMP_SESSION_VIDEO})"
if [ "${PRINT_CMD_ONLY}" = "1" ]; then
  printf '[run-server] command:'
  printf ' %q' "${CMD[@]}"
  printf '\n'
  exit 0
fi
PYTHONPATH="${DREAMZERO_ROOT}:${PROJECT_ROOT}/src:${PYTHONPATH:-}" \
  exec "${CMD[@]}"
