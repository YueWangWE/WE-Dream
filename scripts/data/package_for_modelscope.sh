#!/usr/bin/env bash
# Package a LeRobot dataset for ModelScope upload.
#
# Per the chosen scheme: tar EACH chunk separately, once under data/ and once
# under videos/, WITHOUT breaking the original layout (each tar restores
# chunk-NNN/... when extracted in its parent). meta/ is uploaded as-is (copied,
# not tarred). Originals are left untouched (still needed for local training).
#
# Output staging tree (this is what gets uploaded):
#   <stage>/data/chunk-NNN.tar      -> extracts to chunk-NNN/episode_*.parquet
#   <stage>/videos/chunk-NNN.tar    -> extracts to chunk-NNN/observation.images.<k>/episode_*.mp4
#   <stage>/meta/*                  -> info.json, episodes.jsonl, tasks.jsonl, ...
#
# mp4 is already h264; parquet is small -> tar WITHOUT gzip (no CPU waste).
# Resumable: a non-empty existing .tar is skipped.
#
# Archives are built with --dereference: some datasets keep videos/ as symlinks
# into a corpus on another filesystem, and a plain tar would store the link
# rather than the frames, yielding an archive that unpacks to dangling paths
# anywhere but this machine.
#
# Usage: bash scripts/data/package_for_modelscope.sh <dataset_dir> <stage_dir> [parallel]

set -euo pipefail

SRC=${1:?Usage: $0 <dataset_dir> <stage_dir> [parallel]}
STAGE=${2:?Usage: $0 <dataset_dir> <stage_dir> [parallel]}
PAR=${3:-4}   # concurrent tar jobs (beegfs: keep modest to avoid I/O contention)

SRC=$(readlink -f "$SRC")
mkdir -p "$STAGE/data" "$STAGE/videos" "$STAGE/meta"

tar_one() {  # $1=parent_dir (data|videos) $2=chunk_name
    local parent="$1" chunk="$2"
    local out="$STAGE/$parent/${chunk}.tar"
    if [[ -s "$out" ]]; then
        echo "  skip ${parent}/${chunk}.tar (exists)"
        return 0
    fi
    # -C so entries are chunk-NNN/... (layout preserved on extract)
    tar --dereference -cf "$out.partial" -C "$SRC/$parent" "$chunk"
    mv "$out.partial" "$out"
    echo "  done ${parent}/${chunk}.tar ($(du -h "$out" | cut -f1))"
}
export -f tar_one
export STAGE SRC

echo "[package] src=$SRC"
echo "[package] stage=$STAGE  parallel=$PAR"

for parent in data videos; do
    echo "[package] $parent ..."
    mapfile -t chunks < <(cd "$SRC/$parent" && ls -d chunk-* 2>/dev/null | sort)
    printf '%s\n' "${chunks[@]}" | \
        xargs -P "$PAR" -I{} bash -c 'tar_one "$0" "$1"' "$parent" {}
done

echo "[package] meta (copy as-is) ..."
cp -f "$SRC"/meta/* "$STAGE/meta/"

echo "[package] DONE"
echo "  data tars:   $(ls "$STAGE"/data/*.tar 2>/dev/null | wc -l)"
echo "  videos tars: $(ls "$STAGE"/videos/*.tar 2>/dev/null | wc -l)"
echo "  meta files:  $(ls "$STAGE"/meta 2>/dev/null | wc -l)"
du -sh "$STAGE" 2>/dev/null | cut -f1
