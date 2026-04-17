#!/bin/bash
# Submit multi-node EgoVerse zarr -> LeRobot conversion job.
# Each node handles a subset of episodes (sharded by episode_idx % num_shards).
# All nodes share the same output_root and use --resume to skip already-done episodes.
#
# Usage: bash scripts/data/submit_convert_egoverse_to_lerobot.sh

set -euo pipefail

# ============ Config ============
# Historical resource-allocation detail omitted.
NUM_WORKERS_PER_NODE=12       # multiprocessing pool size inside each node
ACCOUNT="nvr_av_foundations"
JOB_NAME="convert_egoverse_lerobot"

PROJECT_DIR="/lustre/fs12/portfolios/nvr/projects/nvr_av_foundations/users/yuewang/workspace/project7"
CONDA_ENV="/lustre/fs12/portfolios/nvr/projects/nvr_av_foundations/users/yuewang/workspace/envs/dreamzero"
IMAGE="${CONTAINER_IMAGE:?Set CONTAINER_IMAGE}"

INDEX_JSONL="data/egoverse/index/egoverse_index.jsonl"
LATENT_DIR="data/egoverse/manifests/lam_shards_30hz_16"
OUTPUT_ROOT="data/egoverse_latent_pretrain_lerobot"
LOG_DIR="${OUTPUT_ROOT}/convert_logs"

VIDEO_KEY="front"
FPS=30
STATE_DIM=1
CHUNK_SIZE=1000
MANIFEST_BATCH=3000

# ============ Build command ============
PYTHON="${CONDA_ENV}/bin/python"

setup="export PATH=${CONDA_ENV}/bin:\$PATH; \
export PYTHONNOUSERSITE=1; \
cd ${PROJECT_DIR}; \
mkdir -p ${OUTPUT_ROOT} ${LOG_DIR}; \
echo DEBUG: which python=\$(which python); \
python -c 'import imageio_ffmpeg; print(\"ffmpeg:\", imageio_ffmpeg.get_ffmpeg_exe())' || echo 'imageio_ffmpeg MISSING';"

# Per-node: get NODE_ID, run convert with --shard_idx=NODE_ID --num_shards=NUM_NODES.
# All nodes share OUTPUT_ROOT and use --resume to skip already-done episodes.
extract_cmd="
NODE_ID=\${SLURM_NODEID:-\${SLURM_LOCALID:-\${PMIX_RANK:-0}}}
echo \"[node \${NODE_ID}] hostname=\$(hostname) shard_idx=\${NODE_ID}/${NUM_NODES}\"

PYTHONPATH=${PROJECT_DIR} PYTHONUNBUFFERED=1 ${PYTHON} scripts/data/convert_30hz_manifest_to_lerobot.py \
    --index_jsonl ${INDEX_JSONL} \
    --latent_file ${LATENT_DIR} \
    --frame_source egoverse_zarr \
    --video_mode reencode \
    --num_workers ${NUM_WORKERS_PER_NODE} \
    --output_root ${OUTPUT_ROOT} \
    --video_key ${VIDEO_KEY} \
    --fps ${FPS} \
    --state_dim ${STATE_DIM} \
    --chunk_size ${CHUNK_SIZE} \
    --manifest_episode_batch ${MANIFEST_BATCH} \
    --resume \
    --shard_idx \${NODE_ID} --num_shards ${NUM_NODES} \
    2>&1 | stdbuf -oL tr -d '\\000' > ${LOG_DIR}/node_\${NODE_ID}.log

echo \"[node \${NODE_ID}] Done.\"
"

cmd="${setup} ${extract_cmd}"

# ============ Submit ============
submit_job \
# Historical resource-allocation detail omitted.
    --gpu 1 \
    --cpu 80 \
    --mem 0 \
    --account ${ACCOUNT} \
    --partition polar,polar3,polar4,grizzly \
    --tasks_per_node=1 \
    -n ${JOB_NAME} \
    --duration 4 \
    --autoresume_uninstrumented \
    --exclusive \
    --mounts='/lustre/:/lustre/' \
    --image="${IMAGE}" \
    --command "${cmd}"

echo "Job submitted: ${JOB_NAME}"
echo "  nodes: ${NUM_NODES}, workers/node: ${NUM_WORKERS_PER_NODE}"
echo "  output: ${PROJECT_DIR}/${OUTPUT_ROOT}"
echo "  logs:   ${PROJECT_DIR}/${LOG_DIR}/node_<id>.log"
echo "  resume: enabled (skips episodes whose parquet+video exist)"
echo "  sharding: each node handles episode_idx % ${NUM_NODES} == node_id"
