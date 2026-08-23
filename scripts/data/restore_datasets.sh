#!/usr/bin/env bash
# Rebuild the six hand/latent pretrain datasets on a fresh machine.
#
# Per dataset the stages are, in this order:
#   download -> snapshot -> manifest -> flatten -> unpack -> ready
# plus, with --deep:  -> roundtrip -> e2e
# The order matters twice over:
#   * `snapshot` compares against remote paths, so it must run before `flatten`
#     strips the nesting layer.
#   * `manifest` hashes members *inside* the tars, so it must run before
#     `unpack` deletes them. Reverse the two and the checksums are gone.
# The --deep stages go last on purpose: `roundtrip` maps local paths back to
# remote ones (so it wants the flattening done) and compares tar members against
# already-unpacked files.
#
# Each stage drops a marker in <dir>/.restore_state, so a re-run resumes where
# it stopped. Any stage failing aborts that dataset; use --keep-going to move
# on to the next one instead.
#
# Usage:
#   export MODELSCOPE_API_TOKEN=...
#   scripts/data/restore_datasets.sh [--dest DIR] [--only NAME]... [--list]
#                                    [--redo STAGE] [--keep-going] [--dry-run]
#                                    [--deep]

set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST_ROOT="${DEST_ROOT:-/mnt/cachefs/boqianli/projects/psi-brain/datasets}"
PYTHON="${PYTHON:-python}"
export MODELSCOPE_ENDPOINT="${MODELSCOPE_ENDPOINT:-https://www.modelscope.ai}"
# The CLI reads endpoint/token from the environment only; there are no flags.
MS_HOST="${MODELSCOPE_ENDPOINT#https://}"

# name | repo_id | nesting_dir ("-" = none) | download workers | has MANIFEST | remote layout
DATASETS=(
"egoverse_mecka_bimanual_360_handaction|Boqian_Li/Psi_Brain_Egoverse_dataset_mecka_bimanual_360|EgoVerse_hand_pretrain_lerobot_mecka_bimanual_360|64|no|loose"
"egoverse_aria_scale_480_handaction|Boqian_Li/Psi_Brain_Egoverse_dataset_aria_scale_480_fixed_reencode|-|64|no|loose"
"egodex_handaction|Boqian_Li/Psi_Brain_Egodex_dataset|Egodex_hand_pretrain_lerobot|8|no|tar"
"egoverse_360_latentaction|Boqian_Li/Psi_Brain_Egoverse_360_latentaction|-|64|no|loose"
"egoverse_480_latentaction|Boqian_Li/Psi_Brain_Egoverse_480_latentaction_fixed_reencode|-|64|no|loose"
"egodex_latentaction|Boqian_Li/Psi_Brain_Egodex_latentaction|-|8|yes|tar"
)

ONLY=(); REDO=(); KEEP_GOING=0; DRY_RUN=0; DEEP=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dest)       DEST_ROOT="$2"; shift 2 ;;
        --only)       ONLY+=("$2"); shift 2 ;;
        --redo)       REDO+=("$2"); shift 2 ;;
        --keep-going) KEEP_GOING=1; shift ;;
        --dry-run)    DRY_RUN=1; shift ;;
        --deep)       DEEP=1; shift ;;
        --list)
            printf '%-42s %s\n' "LOCAL NAME" "MODELSCOPE REPO"
            for spec in "${DATASETS[@]}"; do
                IFS='|' read -r n r _ _ _ _ <<< "$spec"
                printf '%-42s %s\n' "$n" "$r"
            done
            exit 0 ;;
        -h|--help) sed -n '2,25p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "${MODELSCOPE_API_TOKEN:-}" ]]; then
    # A previous `modelscope login` leaves a reusable session behind, which is
    # how Slurm jobs authenticate without the token entering the environment.
    CRED="${MODELSCOPE_CREDENTIALS_PATH:-$HOME/.modelscope/credentials}/session"
    if [[ ! -s "$CRED" ]]; then
        echo "FATAL: the repos are private -- either export MODELSCOPE_API_TOKEN" >&2
        echo "       or run 'modelscope login' once to create $CRED" >&2
        exit 2
    fi
    echo "auth: saved ModelScope session ($CRED)"
fi

selected() {  # $1=name
    [[ ${#ONLY[@]} -eq 0 ]] && return 0
    for o in "${ONLY[@]}"; do [[ "$o" == "$1" ]] && return 0; done
    return 1
}

for o in "${ONLY[@]:-}"; do
    [[ -z "$o" ]] && continue
    found=0
    for spec in "${DATASETS[@]}"; do
        IFS='|' read -r n _ <<< "$spec"
        [[ "$n" == "$o" ]] && found=1
    done
    if [[ $found -eq 0 ]]; then
        echo "FATAL: --only '$o' matches no dataset; see --list." >&2
        exit 2
    fi
done

FAILED=()

for spec in "${DATASETS[@]}"; do
    IFS='|' read -r NAME REPO NEST WORKERS HAS_MANIFEST LAYOUT <<< "$spec"
    selected "$NAME" || continue

    DIR="$DEST_ROOT/$NAME"
    STATE="$DIR/.restore_state"
    echo
    echo "=============================================================="
    echo "  $NAME"
    echo "  repo: $REPO"
    echo "  dir : $DIR"
    echo "=============================================================="

    if [[ $DRY_RUN -eq 1 ]]; then
        echo "  dry-run: nesting=$NEST workers=$WORKERS manifest=$HAS_MANIFEST layout=$LAYOUT deep=$DEEP"
        continue
    fi

    mkdir -p "$STATE"
    for r in "${REDO[@]}"; do rm -f "$STATE/$r.ok"; done

    # run <stage> <command...>: skip if already marked, mark on success.
    stage_failed=0
    run() {
        local st="$1"; shift
        [[ $stage_failed -eq 1 ]] && return 0
        if [[ -f "$STATE/$st.ok" ]]; then
            echo "  [$st] already done, skipping"
            return 0
        fi
        echo "  [$st] running: $*"
        local t0=$SECONDS
        if "$@"; then
            : > "$STATE/$st.ok"
            echo "  [$st] OK ($((SECONDS - t0))s)"
        else
            echo "  [$st] FAILED (exit $?)" >&2
            stage_failed=1
        fi
    }

    do_download() {
        modelscope download "$REPO" --repo-type dataset \
            --local-dir "$DIR" --max-workers "$WORKERS"
    }

    do_snapshot() {
        # Catches the silent partial download: the CLI exits 0 after reporting
        # "N file(s) failed to download".
        "$PYTHON" "$REPO_DIR/scripts/data/verify_modelscope_snapshot.py" \
            "$REPO" "$DIR" --endpoint "$MS_HOST"
    }

    do_manifest() {
        if [[ "$HAS_MANIFEST" != "yes" ]]; then
            echo "    (no MANIFEST.sha256 published for this dataset)"
            return 0
        fi
        "$PYTHON" "$REPO_DIR/scripts/data/verify_tar_manifest.py" "$DIR" --subdir data
    }

    do_flatten() {
        if [[ "$NEST" != "-" && -d "$DIR/$NEST" ]]; then
            echo "    lifting $NEST/ into place"
            find "$DIR/$NEST" -mindepth 1 -maxdepth 1 -exec mv -t "$DIR/" {} + || return 1
            rmdir "$DIR/$NEST" || return 1
        fi
        # Hub boilerplate and a stray file that rode along in one repo.
        rm -f "$DIR/README.md" "$DIR/.gitattributes" "$DIR/bashrc_template" \
              "$DIR/.ms_upload_cache"
        for sub in data meta videos; do
            [[ -d "$DIR/$sub" ]] || { echo "    missing $sub/ after flatten" >&2; return 1; }
        done
    }

    do_unpack() {
        "$PYTHON" "$REPO_DIR/scripts/data/unpack_lerobot_shards.py" \
            "$DIR" --jobs 12 --delete-tars
    }

    do_ready() {
        "$PYTHON" "$REPO_DIR/scripts/data/verify_dataset_ready.py" "$DIR"
    }

    do_roundtrip() {
        # `snapshot` only compares sizes; this re-downloads a sample and compares
        # bytes, which is the only check that can catch in-transit corruption on
        # the five datasets that ship without a MANIFEST.
        local args=(--files 10 --decode 12)
        [[ "$LAYOUT" == "tar" ]] && args+=(--layout tar --shards 1)
        [[ "$NEST" != "-" ]] && args+=(--strip-prefix "$NEST")
        # modelscope's tqdm overwrites our result lines with \r otherwise.
        TQDM_DISABLE=1 "$PYTHON" \
            "$REPO_DIR/scripts/data/verify_roundtrip_sample.py" "$REPO" "$DIR" "${args[@]}"
    }

    do_e2e() {
        "$PYTHON" "$REPO_DIR/scripts/data/verify_dataloader_e2e.py" "$DIR" --samples 4
    }

    run download do_download
    run snapshot do_snapshot
    run manifest do_manifest
    run flatten  do_flatten
    run unpack   do_unpack
    run ready    do_ready
    if [[ $DEEP -eq 1 ]]; then
        run roundtrip do_roundtrip
        run e2e       do_e2e
    fi

    if [[ $stage_failed -eq 1 ]]; then
        FAILED+=("$NAME")
        echo "  >> $NAME INCOMPLETE (fix, then re-run to resume)"
        [[ $KEEP_GOING -eq 1 ]] || { echo; echo "aborting; pass --keep-going to continue"; break; }
    else
        echo "  >> $NAME ready for training"
    fi
done

echo
echo "=============================================================="
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "FAILED: ${FAILED[*]}"
    exit 1
fi
[[ $DRY_RUN -eq 1 ]] || echo "All selected datasets are ready."
