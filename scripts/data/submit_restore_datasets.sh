#!/usr/bin/env bash
# Historical resource-allocation detail omitted.
#
# Each dataset lands on its own node so the CPU-bound unpack stages never
# contend. Download bandwidth is a shared egress though, so running all six at
# once speeds up the small-file datasets far more than the two big-tar ones.
#
# Usage:
#   scripts/data/submit_restore_datasets.sh            # all six
#   scripts/data/submit_restore_datasets.sh egodex_latentaction ...
#   DRY_RUN=1 scripts/data/submit_restore_datasets.sh  # print, do not submit

set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SBATCH_FILE="${REPO_DIR}/scripts/data/restore_dataset.sbatch"
LOG_DIR="${LOG_DIR:-/mnt/cachefs/boqianli/slurm_logs}"

# Smallest first, so a mistake surfaces in minutes rather than hours.
ALL=(
    egoverse_480_latentaction
    egoverse_aria_scale_480_handaction
    egoverse_360_latentaction
    egoverse_mecka_bimanual_360_handaction
    egodex_latentaction
    egodex_handaction
)

TARGETS=("$@")
[[ ${#TARGETS[@]} -eq 0 ]] && TARGETS=("${ALL[@]}")

# --output directories are not created by Slurm; a missing one means the job
# dies before producing any log to explain why.
mkdir -p "$LOG_DIR" || { echo "cannot create $LOG_DIR" >&2; exit 1; }
[[ -f "$SBATCH_FILE" ]] || { echo "missing $SBATCH_FILE" >&2; exit 1; }

for name in "${TARGETS[@]}"; do
    if ! "${REPO_DIR}/scripts/data/restore_datasets.sh" --list | awk 'NR>1{print $1}' \
         | grep -qx "$name"; then
        echo "FATAL: '$name' is not a known dataset; see restore_datasets.sh --list" >&2
        exit 2
    fi
done

for name in "${TARGETS[@]}"; do
    cmd=(sbatch --job-name="restore-${name}" --export="ALL,DATASET=${name}" "$SBATCH_FILE")
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        echo "would run: ${cmd[*]}"
        continue
    fi
    out="$("${cmd[@]}" 2>&1)"
    echo "  ${name}: ${out}"
done

if [[ "${DRY_RUN:-0}" != "1" ]]; then
    echo
    echo "logs: ${LOG_DIR}/restore-<dataset>-<jobid>.out"
    echo "watch: squeue -u $USER -o '%.8i %.34j %.2t %.10M %R'"
fi
