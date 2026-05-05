#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DREAMZERO_ROOT="$(cd "${PROJECT_ROOT}/../.." && pwd)"

USER_ENV_VARS=(
  FASTWAM_OUTPUT_DIR
  FASTWAM_BATCH_SIZE
  FASTWAM_LEARNING_RATE
  RESUME
  DATA_FORMAT
  FINETUNE_MODE
  DEEPSPEED_STAGE
  NUM_GPUS
  SMOKE_TEST
  TASK_CONFIG
  DATA_ROOT
  DATA_ROOTS
  DATA_ROOTS_DIR
  MAX_STEPS
  SAVE_EVERY
  EVAL_EVERY
  CHECKPOINT_KEEP_LAST
  BATCH_SIZE
  NUM_WORKERS
  LEARNING_RATE
  FASTWAM_ROOT
  FASTWAM_CHECKPOINT_DIR
  FASTWAM_DIFFSYNTH_MODEL_BASE_PATH
  FASTWAM_RELEASE_DIR
  FASTWAM_RELEASE_CKPT
  FASTWAM_ACTION_DIT_BACKBONE
  FASTWAM_CACHE_DIR
  FASTWAM_HF_HOME
  FASTWAM_TRITON_CACHE_DIR
  FASTWAM_TORCH_HOME
  FASTWAM_XDG_CACHE_HOME
  FASTWAM_MPLCONFIGDIR
  FASTWAM_WANDB_DIR
  FASTWAM_WANDB_CACHE_DIR
  FASTWAM_WANDB_DATA_DIR
  FASTWAM_WANDB_CONFIG_DIR
  FASTWAM_WANDB_ARTIFACT_DIR
  WANDB_DIR
  WANDB_CACHE_DIR
  WANDB_DATA_DIR
  WANDB_CONFIG_DIR
  WANDB_ARTIFACT_DIR
  WANDB_MODE
  FASTWAM_G1_SONIC_RAW_ROOT
  FASTWAM_G1_SONIC_DATA_ROOTS_DIR
  FASTWAM_G1_SONIC_MAPPING_JSON
  FASTWAM_PRETRAINED_NORM_STATS
  FASTWAM_NORM_DEFAULT_MODE
  FASTWAM_REDIRECT_COMMON_FILES
  DIFFSYNTH_MODEL_BASE_PATH
  DIFFSYNTH_DOWNLOAD_SOURCE
  PYTORCH_CUDA_ALLOC_CONF
  ZERO2_CONFIG_VARIANT
  FASTWAM_ACCELERATE_CONFIG_FILE
)
declare -A USER_ENV_WAS_SET=()
declare -A USER_ENV_VALUES=()
for var_name in "${USER_ENV_VARS[@]}"; do
  if [ -n "${!var_name+x}" ]; then
    USER_ENV_WAS_SET["${var_name}"]=1
    USER_ENV_VALUES["${var_name}"]="${!var_name}"
  fi
done

ENV_FILE=${DREAMZERO_ENV_FILE:-"${DREAMZERO_ROOT}/.env"}
if [ -f "${ENV_FILE}" ]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi
for var_name in "${USER_ENV_VARS[@]}"; do
  if [ -n "${USER_ENV_WAS_SET[${var_name}]:-}" ]; then
    printf -v "${var_name}" '%s' "${USER_ENV_VALUES[${var_name}]}"
    export "${var_name}"
  fi
done

cd "${PROJECT_ROOT}"

FASTWAM_ROOT=${FASTWAM_ROOT:-"${PROJECT_ROOT}"}
FASTWAM_CHECKPOINT_DIR=${FASTWAM_CHECKPOINT_DIR:-"${FASTWAM_ROOT}/checkpoints"}
FASTWAM_DIFFSYNTH_MODEL_BASE_PATH=${FASTWAM_DIFFSYNTH_MODEL_BASE_PATH:-"${FASTWAM_CHECKPOINT_DIR}"}
FASTWAM_RELEASE_DIR=${FASTWAM_RELEASE_DIR:-"${FASTWAM_CHECKPOINT_DIR}/fastwam_release"}
FASTWAM_RELEASE_CKPT=${FASTWAM_RELEASE_CKPT:-"${FASTWAM_RELEASE_DIR}/robotwin_uncond_3cam_384.pt"}
FASTWAM_ACTION_DIT_BACKBONE=${FASTWAM_ACTION_DIT_BACKBONE:-"${FASTWAM_CHECKPOINT_DIR}/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt"}
FASTWAM_CACHE_DIR=${FASTWAM_CACHE_DIR:-"${FASTWAM_CHECKPOINT_DIR}/cache"}
FASTWAM_HF_HOME=${FASTWAM_HF_HOME:-"${FASTWAM_CHECKPOINT_DIR}/hf_home"}
FASTWAM_TRITON_CACHE_DIR=${FASTWAM_TRITON_CACHE_DIR:-"${FASTWAM_CACHE_DIR}/triton"}
FASTWAM_TORCH_HOME=${FASTWAM_TORCH_HOME:-"${FASTWAM_CACHE_DIR}/torch"}
FASTWAM_XDG_CACHE_HOME=${FASTWAM_XDG_CACHE_HOME:-"${FASTWAM_CACHE_DIR}/xdg"}
FASTWAM_MPLCONFIGDIR=${FASTWAM_MPLCONFIGDIR:-"${FASTWAM_CACHE_DIR}/matplotlib"}
FASTWAM_WANDB_DIR=${FASTWAM_WANDB_DIR:-"${DREAMZERO_ROOT}/logs/wandb"}
FASTWAM_WANDB_CACHE_DIR=${FASTWAM_WANDB_CACHE_DIR:-"${FASTWAM_WANDB_DIR}/cache"}
FASTWAM_WANDB_DATA_DIR=${FASTWAM_WANDB_DATA_DIR:-"${FASTWAM_WANDB_DIR}/data"}
FASTWAM_WANDB_CONFIG_DIR=${FASTWAM_WANDB_CONFIG_DIR:-"${FASTWAM_WANDB_DIR}/config"}
FASTWAM_WANDB_ARTIFACT_DIR=${FASTWAM_WANDB_ARTIFACT_DIR:-"${FASTWAM_WANDB_DIR}/artifacts"}
FASTWAM_G1_SONIC_RAW_ROOT=${FASTWAM_G1_SONIC_RAW_ROOT:-"/scratch/project/prj-02-spatial-intelligence/jwang/dataset/RealWorld/0422"}
FASTWAM_G1_SONIC_DATA_ROOTS_DIR=${FASTWAM_G1_SONIC_DATA_ROOTS_DIR:-"/scratch/project/prj-02-spatial-intelligence/jwang/dataset/RealWorld/0422_g1_sonic_lerobot"}
FASTWAM_G1_SONIC_MAPPING_JSON=${FASTWAM_G1_SONIC_MAPPING_JSON:-"${DREAMZERO_ROOT}/scripts/data/g1_sonic_multitask_mapping.json"}
FASTWAM_REDIRECT_COMMON_FILES=${FASTWAM_REDIRECT_COMMON_FILES:-false}

mkdir -p \
  "${FASTWAM_CACHE_DIR}" \
  "${FASTWAM_HF_HOME}" \
  "${FASTWAM_TRITON_CACHE_DIR}" \
  "${FASTWAM_TORCH_HOME}" \
  "${FASTWAM_XDG_CACHE_HOME}" \
  "${FASTWAM_MPLCONFIGDIR}" \
  "${FASTWAM_WANDB_DIR}" \
  "${FASTWAM_WANDB_CACHE_DIR}" \
  "${FASTWAM_WANDB_DATA_DIR}" \
  "${FASTWAM_WANDB_CONFIG_DIR}" \
  "${FASTWAM_WANDB_ARTIFACT_DIR}"

export HF_HOME="${FASTWAM_HF_HOME}"
export HUGGINGFACE_HUB_CACHE="${FASTWAM_HF_HOME}/hub"
export HF_HUB_CACHE="${HUGGINGFACE_HUB_CACHE}"
unset TRANSFORMERS_CACHE
export TRITON_CACHE_DIR="${FASTWAM_TRITON_CACHE_DIR}"
export TORCH_HOME="${FASTWAM_TORCH_HOME}"
export XDG_CACHE_HOME="${FASTWAM_XDG_CACHE_HOME}"
export MPLCONFIGDIR="${FASTWAM_MPLCONFIGDIR}"
export WANDB_DIR="${WANDB_DIR:-${FASTWAM_WANDB_DIR}}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-${FASTWAM_WANDB_CACHE_DIR}}"
export WANDB_DATA_DIR="${WANDB_DATA_DIR:-${FASTWAM_WANDB_DATA_DIR}}"
export WANDB_CONFIG_DIR="${WANDB_CONFIG_DIR:-${FASTWAM_WANDB_CONFIG_DIR}}"
export WANDB_ARTIFACT_DIR="${WANDB_ARTIFACT_DIR:-${FASTWAM_WANDB_ARTIFACT_DIR}}"
if [ -z "${CUDA_HOME:-}" ] && [ -d /sw/eb/sw/CUDA/12.8.0 ]; then
  export CUDA_HOME=/sw/eb/sw/CUDA/12.8.0
fi
if [ -n "${CUDA_HOME:-}" ]; then
  export PATH="${CUDA_HOME}/bin:${PATH}"
  export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
fi
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export DIFFSYNTH_MODEL_BASE_PATH=${DIFFSYNTH_MODEL_BASE_PATH:-"${FASTWAM_DIFFSYNTH_MODEL_BASE_PATH}"}
export DIFFSYNTH_DOWNLOAD_SOURCE=${DIFFSYNTH_DOWNLOAD_SOURCE:-huggingface}

DATA_FORMAT=${DATA_FORMAT:-raw} # raw or lerobot
FINETUNE_MODE=${FINETUNE_MODE:-full}
DEEPSPEED_STAGE=${DEEPSPEED_STAGE:-2}
ZERO2_CONFIG_VARIANT=${ZERO2_CONFIG_VARIANT:-offload}
if [ "${FINETUNE_MODE}" != "full" ]; then
  echo "ERROR: FastWAM G1 SONIC currently supports FINETUNE_MODE=full only; LoRA is not implemented in FastWAM." >&2
  exit 1
fi
if [ "${DEEPSPEED_STAGE}" != "2" ]; then
  echo "ERROR: FastWAM G1 SONIC baseline is fixed to DeepSpeed ZeRO-2; got DEEPSPEED_STAGE=${DEEPSPEED_STAGE}" >&2
  exit 1
fi
if [ -z "${FASTWAM_ACCELERATE_CONFIG_FILE:-}" ]; then
  if [ "${ZERO2_CONFIG_VARIANT}" = "offload" ]; then
    export FASTWAM_ACCELERATE_CONFIG_FILE=scripts/accelerate_configs/accelerate_zero2_offload_ds.yaml
  elif [ "${ZERO2_CONFIG_VARIANT}" = "standard" ]; then
    export FASTWAM_ACCELERATE_CONFIG_FILE=scripts/accelerate_configs/accelerate_zero2_ds.yaml
  else
    echo "ERROR: ZERO2_CONFIG_VARIANT must be standard or offload, got ${ZERO2_CONFIG_VARIANT}" >&2
    exit 1
  fi
fi
if [ "${DATA_FORMAT}" = "raw" ]; then
  DEFAULT_DATA_ROOTS_DIR="${FASTWAM_G1_SONIC_RAW_ROOT}"
  TASK_CONFIG=${TASK_CONFIG:-g1_sonic_raw_1cam_320x192_24a}
elif [ "${DATA_FORMAT}" = "lerobot" ]; then
  DEFAULT_DATA_ROOTS_DIR="${FASTWAM_G1_SONIC_DATA_ROOTS_DIR}"
  TASK_CONFIG=${TASK_CONFIG:-g1_sonic_1cam_320x192_24a}
else
  echo "ERROR: DATA_FORMAT must be 'raw' or 'lerobot', got: ${DATA_FORMAT}" >&2
  exit 1
fi

DATA_ROOT=${DATA_ROOT:-""}
DATA_ROOTS=${DATA_ROOTS:-""}
DATA_ROOTS_DIR=${DATA_ROOTS_DIR:-"${DEFAULT_DATA_ROOTS_DIR}"}
if [ -z "${USER_ENV_WAS_SET[RESUME]:-}" ]; then
  RESUME="${FASTWAM_RELEASE_CKPT}"
fi
SMOKE_TEST=${SMOKE_TEST:-0}

if [ -z "${NUM_GPUS:-}" ]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
# Historical resource-allocation detail omitted.
  else
# Historical resource-allocation detail omitted.
  fi
fi
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
fi

DATASET_DIRS=()
if [ -n "${DATA_ROOTS}" ]; then
  IFS=':' read -r -a DATASET_DIRS <<< "${DATA_ROOTS}"
elif [ -n "${DATA_ROOT}" ]; then
  DATASET_DIRS=("${DATA_ROOT}")
else
  if [ ! -d "${DATA_ROOTS_DIR}" ]; then
    echo "ERROR: DATA_ROOTS_DIR not found: ${DATA_ROOTS_DIR}" >&2
    exit 1
  fi
  if [ "${DATA_FORMAT}" = "raw" ]; then
    if find "${DATA_ROOTS_DIR}" -mindepth 1 -maxdepth 1 -type d -name 'episode_*' \
        -exec test -f "{}/data.json" \; -print -quit | grep -q .; then
      DATASET_DIRS=("${DATA_ROOTS_DIR}")
    else
      while IFS= read -r d; do
        DATASET_DIRS+=("${d}")
      done < <(
        for d in "${DATA_ROOTS_DIR}"/*; do
          [ -d "${d}" ] || continue
          if find "${d}" -mindepth 1 -maxdepth 1 -type d -name 'episode_*' \
              -exec test -f "{}/data.json" \; -print -quit | grep -q .; then
            printf '%s\n' "${d}"
          fi
        done | sort
      )
    fi
  else
    while IFS= read -r d; do
      DATASET_DIRS+=("${d}")
    done < <(find "${DATA_ROOTS_DIR}" -mindepth 1 -maxdepth 1 -type d \
               -exec test -f "{}/meta/info.json" \; -print | sort)
  fi
fi

if [ "${#DATASET_DIRS[@]}" -eq 0 ]; then
  echo "ERROR: no G1 SONIC dataset roots were resolved." >&2
  exit 1
fi

for d in "${DATASET_DIRS[@]}"; do
  if [ "${DATA_FORMAT}" = "raw" ]; then
    if ! find "${d}" -mindepth 1 -maxdepth 1 -type d -name 'episode_*' \
        -exec test -f "{}/data.json" \; -print -quit | grep -q .; then
      echo "ERROR: raw dataset dir has no episode_*/data.json: ${d}" >&2
      exit 1
    fi
  else
    if [ ! -f "${d}/meta/info.json" ]; then
      echo "ERROR: missing ${d}/meta/info.json" >&2
      exit 1
    fi
    if [ ! -f "${d}/meta/tasks.jsonl" ]; then
      echo "ERROR: missing ${d}/meta/tasks.jsonl; run convert_g1_sonic_multitask.sh first." >&2
      exit 1
    fi
  fi
done

if [ "${DATA_FORMAT}" = "raw" ] && [ ! -f "${FASTWAM_G1_SONIC_MAPPING_JSON}" ]; then
  echo "ERROR: FASTWAM_G1_SONIC_MAPPING_JSON not found: ${FASTWAM_G1_SONIC_MAPPING_JSON}" >&2
  exit 1
fi

MAX_STEPS=${MAX_STEPS:-20000}
SAVE_EVERY=${SAVE_EVERY:-500}
EVAL_EVERY=${EVAL_EVERY:-500}
CHECKPOINT_KEEP_LAST=${CHECKPOINT_KEEP_LAST:-0}
BATCH_SIZE=${FASTWAM_BATCH_SIZE:-${BATCH_SIZE:-1}}
NUM_WORKERS=${NUM_WORKERS:-4}
LEARNING_RATE=${FASTWAM_LEARNING_RATE:-${LEARNING_RATE:-1e-6}}
OUTPUT_DIR_OVERRIDE=${FASTWAM_OUTPUT_DIR:-}

if [ "${SMOKE_TEST}" = "1" ]; then
  echo "[SMOKE_TEST] Using tiny settings for startup validation."
  MAX_STEPS=2
  SAVE_EVERY=2
  EVAL_EVERY=2
  BATCH_SIZE=1
  NUM_WORKERS=0
fi

ROOTS_JOINED=$(IFS=,; echo "${DATASET_DIRS[*]}")

echo "[G1 SONIC] dataset roots (${#DATASET_DIRS[@]}):"
for d in "${DATASET_DIRS[@]}"; do
  echo "  - ${d}"
done
echo "[G1 SONIC] data format: ${DATA_FORMAT}"
echo "[G1 SONIC] finetune mode: ${FINETUNE_MODE} (LoRA unsupported; train FastWAM DiT/MoT + proprio encoder)"
echo "[G1 SONIC] deepspeed stage: ZeRO-${DEEPSPEED_STAGE}"
echo "[G1 SONIC] zero2 config variant: ${ZERO2_CONFIG_VARIANT}"
echo "[G1 SONIC] accelerate config: ${FASTWAM_ACCELERATE_CONFIG_FILE}"
echo "[G1 SONIC] resume checkpoint: ${RESUME}"
echo "[G1 SONIC] DIFFSYNTH_MODEL_BASE_PATH: ${DIFFSYNTH_MODEL_BASE_PATH}"
echo "[G1 SONIC] HF_HOME: ${HF_HOME}"
echo "[G1 SONIC] TRITON_CACHE_DIR: ${TRITON_CACHE_DIR}"
echo "[G1 SONIC] output dir override: ${OUTPUT_DIR_OVERRIDE:-<task default>}"
echo "[G1 SONIC] batch size: ${BATCH_SIZE}"
echo "[G1 SONIC] learning rate: ${LEARNING_RATE}"
echo "[G1 SONIC] checkpoint keep last: ${CHECKPOINT_KEEP_LAST}"
echo "[G1 SONIC] pretrained norm stats: ${FASTWAM_PRETRAINED_NORM_STATS:-<dataset-calculated>}"
echo "[G1 SONIC] norm default mode override: ${FASTWAM_NORM_DEFAULT_MODE:-<config-default>}"

if [ -n "${RESUME}" ] && [ ! -e "${RESUME}" ]; then
  echo "ERROR: RESUME checkpoint not found: ${RESUME}" >&2
  echo "Download it with: huggingface-cli download yuanty/fastwam robotwin_uncond_3cam_384.pt --local-dir ${FASTWAM_RELEASE_DIR}" >&2
  echo "Or set RESUME= to train from scratch." >&2
  exit 1
fi

if [ ! -f "${FASTWAM_ACTION_DIT_BACKBONE}" ]; then
  echo "ERROR: FASTWAM_ACTION_DIT_BACKBONE not found: ${FASTWAM_ACTION_DIT_BACKBONE}" >&2
  echo "Generate it with scripts/preprocess_action_dit_backbone.py before training." >&2
  exit 1
fi

HYDRA_ARGS=(
  "data.train.dataset_dirs=[${ROOTS_JOINED}]"
  "data.val.dataset_dirs=[${ROOTS_JOINED}]"
  "data.train.video_size=[192,320]"
  "data.val.video_size=[192,320]"
  "model.action_dit_pretrained_path=${FASTWAM_ACTION_DIT_BACKBONE}"
  "model.redirect_common_files=${FASTWAM_REDIRECT_COMMON_FILES}"
  "max_steps=${MAX_STEPS}"
  "save_every=${SAVE_EVERY}"
  "eval_every=${EVAL_EVERY}"
  "batch_size=${BATCH_SIZE}"
  "checkpoint_keep_last=${CHECKPOINT_KEEP_LAST}"
  "num_workers=${NUM_WORKERS}"
  "learning_rate=${LEARNING_RATE}"
)

if [ "${DATA_FORMAT}" = "raw" ]; then
  HYDRA_ARGS+=(
    "data.train.task_mapping_json=${FASTWAM_G1_SONIC_MAPPING_JSON}"
    "data.val.task_mapping_json=${FASTWAM_G1_SONIC_MAPPING_JSON}"
  )
fi

if [ -n "${FASTWAM_PRETRAINED_NORM_STATS:-}" ]; then
  HYDRA_ARGS+=(
    "data.train.pretrained_norm_stats=${FASTWAM_PRETRAINED_NORM_STATS}"
    "data.val.pretrained_norm_stats=${FASTWAM_PRETRAINED_NORM_STATS}"
  )
fi

if [ -n "${FASTWAM_NORM_DEFAULT_MODE:-}" ]; then
  HYDRA_ARGS+=(
    "data.train.processor.norm_default_mode=${FASTWAM_NORM_DEFAULT_MODE}"
    "data.val.processor.norm_default_mode=${FASTWAM_NORM_DEFAULT_MODE}"
  )
fi

if [ -n "${RESUME}" ]; then
  HYDRA_ARGS+=("resume=${RESUME}")
fi
if [ -n "${OUTPUT_DIR_OVERRIDE}" ]; then
  HYDRA_ARGS+=("output_dir=${OUTPUT_DIR_OVERRIDE}")
fi

LAUNCH_SCRIPT="scripts/train_zero${DEEPSPEED_STAGE}.sh"
if [ ! -f "${LAUNCH_SCRIPT}" ]; then
  echo "ERROR: launch script not found: ${LAUNCH_SCRIPT}" >&2
  exit 1
fi

bash "${LAUNCH_SCRIPT}" "${NUM_GPUS}" \
  task="${TASK_CONFIG}" \
  "${HYDRA_ARGS[@]}" \
  "$@"
