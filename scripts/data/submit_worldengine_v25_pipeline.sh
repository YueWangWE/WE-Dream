#!/usr/bin/env bash
#SBATCH --job-name=we25-pipe
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#SBATCH --cpus-per-task=224
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=0
#SBATCH --output=/mnt/cachefs/boqianli/slurm_logs/we25_pipe-%j.out
#SBATCH --error=/mnt/cachefs/boqianli/slurm_logs/we25_pipe-%j.err
#
# ⚠ This job never touches a GPU, yet asks for one. The cluster rejects
# "CPU-only jobs" above 16 CPUs total (and the `cpu` partition caps
# MaxCPUsPerNode=16 on top of that), so 16 cores is all a genuinely GPU-free
# request can get -- roughly 14x slower at transcoding. Attaching any --gres
# lifts the cap, so we take the smallest possible claim, gpu:1, and leave the
# other 7 allocatable.
#
# Run the v25 streaming pipeline (download -> export -> delete) across the cluster.
#
# Each node takes a disjoint, hash-stable slice of the 203,502 mcaps and walks it
# in batches, so nodes never touch the same file and the job can be cancelled and
# resubmitted at will -- finished batches are skipped on the next run.
#
#   sbatch scripts/data/submit_worldengine_v25_pipeline.sh
# Historical resource-allocation detail omitted.
#
# Historical resource-allocation detail omitted.
# Historical resource-allocation detail omitted.
#     scripts/data/submit_worldengine_v25_pipeline.sh
#
# NOTE: every #SBATCH line must sit in the comment block directly under the
# shebang. sbatch stops scanning at the first line that is not a comment or
# blank, so putting `set -uo pipefail` above them silently discards the lot --
# including --output, which is why a failing job would leave no log at all.
set -uo pipefail

PROJECT="${PROJECT:-/mnt/cachefs/boqianli/projects/psi-brain/code/DreamZero-private}"
_SELF="${PROJECT}/scripts/data/submit_worldengine_v25_pipeline.sh"

# Historical resource-allocation detail omitted.
# spool copy that the other nodes cannot read. Re-exec from the shared path so
# every allocated node runs it and gets its own SLURM_NODEID.
if [ -n "${SLURM_JOB_ID:-}" ] && [ -z "${SLURM_STEP_ID:-}" ]; then
    echo "[batch] launching ${SLURM_NNODES} tasks via srun"
    exec srun --export=ALL --kill-on-bad-exit=0 bash "${_SELF}" "$@"
fi

DATASETS="${DATASETS:-/mnt/cachefs/boqianli/projects/psi-brain/datasets}"
MANIFEST="${MANIFEST:-${PROJECT}/data/worldengine_v25/index/segments_manifest.jsonl}"
WORK_ROOT="${WORK_ROOT:-${DATASETS}/worldengine-v25-work}"
OUTPUT_DIR="${OUTPUT_DIR:-${DATASETS}/worldengine-v25-mp4}"
BATCH_MCAPS="${BATCH_MCAPS:-200}"
EXPORT_THREADS="${EXPORT_THREADS:-4}"
SCALE_WIDTH="${SCALE_WIDTH:-0}"
MAX_BATCHES="${MAX_BATCHES:-0}"

CONDA_SH="${CONDA_SH:-/mnt/cachefs/boqianli/miniforge3/etc/profile.d/conda.sh}"
ENV_NAME="${ENV_NAME:-dreamzero}"
# conda 的 activate.d 钩子不是按 `set -u` 写的：cuda-nvcc 那个会无条件读
# $NVCC_PREPEND_FLAGS，变量不存在时直接把整个 shell 打死，18 个 task 一起退出 1。
# 它是否存在取决于**提交者的 shell 有没有 activate 过这个环境**（srun --export=ALL
# 会把提交环境整个带过去），于是同一个脚本在 tmux 里提交能跑、在干净 shell 里提交
# 全挂。关掉 -u 跨过 conda 这一段，是 conda 官方的推荐做法。
set +u
# shellcheck disable=SC1090
source "${CONDA_SH}" && conda activate "${ENV_NAME}"
set -u
if ! command -v python >/dev/null 2>&1; then
    echo "ERROR: conda activate ${ENV_NAME} 之后仍找不到 python"
    exit 1
fi

EXTRA=()
[ "${KEEP_MCAPS:-0}" = "1" ] && EXTRA+=(--keep_mcaps)

# ---- 补跑模式 --------------------------------------------------------------
# 节点会卡在不可中断的 IO 上：进程还在、CPU 归零、再也不写文件，而 Slurm 既
# 不报错也不重启它。剩下的节点照常跑完，那几个节点的分片就永远缺着。
#
# 分片是 md5(key) % num_nodes 的纯函数，所以只要沿用原作业的 node_id 与
# num_nodes，新作业就会算出同一批 key，并靠 state/nodeNNN/*.done 跳过已完成
# 的批次，从断点接着做：
# Historical resource-allocation detail omitted.
#
# ⚠ TOTAL_NODES 必须等于原作业的节点数。写错的话分片全部重算，
#   已完成批次的 fingerprint 对不上，等于从头再来一遍。
if [ -n "${RESUME_NODES:-}" ]; then
    IFS=',' read -ra _RN <<< "${RESUME_NODES}"
    _I="${SLURM_NODEID:-0}"
    if [ "${_I}" -ge "${#_RN[@]}" ]; then
        echo "[task ${_I}] RESUME_NODES 只列了 ${#_RN[@]} 个节点，本 task 无事可做"
        exit 0
    fi
    NODE_ID="${_RN[${_I}]}"
    NUM_NODES="${TOTAL_NODES:?补跑模式必须设置 TOTAL_NODES=原作业的节点总数}"
    echo "[task ${_I}] 补跑 node_id=${NODE_ID} / num_nodes=${NUM_NODES}"
else
    NODE_ID="${SLURM_NODEID:-0}"
# Historical resource-allocation detail omitted.
fi

echo "[node ${NODE_ID}] $(hostname) cpus=$(nproc) batch=${BATCH_MCAPS}"
exec python "${PROJECT}/scripts/data/run_worldengine_v25_pipeline.py" \
    --manifest "${MANIFEST}" \
    --work_root "${WORK_ROOT}" \
    --output_dir "${OUTPUT_DIR}" \
    --node_id "${NODE_ID}" \
# Historical resource-allocation detail omitted.
    --batch_mcaps "${BATCH_MCAPS}" \
    --export_threads "${EXPORT_THREADS}" \
    --scale_width "${SCALE_WIDTH}" \
    --max_batches "${MAX_BATCHES}" \
    "${EXTRA[@]}"
