#!/usr/bin/env bash
# Download the large files of CMoNet from the GitHub release, check them, and unpack them in place.
# Usage: bash download_data.sh [--only weights|inputs|tuning|logs]
# Files are listed in data/release_manifest.tsv; each bundle unpacks into this folder with the paths used by the scripts.
set -euo pipefail

REPO="${CMONET_REPO:-Chung-Research-Group/CMoNet}"   # GitHub owner/name of the release
TAG="${CMONET_TAG:-v1.0.0}"
BASE="https://github.com/${REPO}/releases/download/${TAG}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST="${ROOT}/data/release_manifest.tsv"   # columns: file  sha256  bytes  group  unpack_to
ONLY="${2:-}"
[[ "${1:-}" == "--only" ]] || ONLY=""

command -v curl >/dev/null || { echo "curl is required" >&2; exit 1; }
command -v sha256sum >/dev/null || { echo "sha256sum is required" >&2; exit 1; }
[[ -f "$MANIFEST" ]] || { echo "missing $MANIFEST" >&2; exit 1; }

# The release bundles were packed with earlier folder names; map them to the folder names of this repository.
TRANSFORM=(
  --transform='s,R33_lnysc,lnysc_removed,g' --transform='s,R33_withoms,withoms,g'
  --transform='s,regression/R48/,regression/charge_controls/,' --transform='s,/r72b_,/maskgrid_allpoints_,g'
  --transform='s,/r72_,/maskgrid_,g' --transform='s,/r64old_,/old_,g' --transform='s,tuneB_,tune_,g'
  --transform='s,prefilter_water/r76/,prefilter_water/repredicted/,' --transform='s,/r28/,/range_ext/,'
  --transform='s,bench_other_jobs,bench_other,g'
  --transform='s,split_v2keep_cn,split_group,g' --transform='s,norm_v2keep_cn,norm_group,g'
  --transform='s,grids_v3_all,grids,g' --transform='s,graphs_v3_all,graphs,g' --transform='s,dataset_v3,filtered,g'
  --transform='s,source_dataset_v1,dataset_earlier,g' --transform='s,groups/source_v1,groups/earlier,g'
  --transform='s,splits/source_v1,splits/earlier,g' --transform='s,/r64new,/new,g' --transform='s,features_withOMS_add,withOMS,g'
)
mkdir -p "${ROOT}/.downloads"
tail -n +2 "$MANIFEST" | while IFS=$'\t' read -r file sha bytes group dest; do
  [[ -n "$ONLY" && "$group" != "$ONLY" ]] && continue
  out="${ROOT}/.downloads/${file}"
  if [[ -f "$out" ]] && echo "${sha}  ${out}" | sha256sum -c --status; then
    echo "ok (cached) ${file}"
  else
    echo "downloading ${file} (${bytes} bytes)"
    curl -L --fail --retry 3 -o "$out" "${BASE}/${file}"
    echo "${sha}  ${out}" | sha256sum -c --status || { echo "checksum mismatch: ${file}" >&2; exit 1; }
  fi
  mkdir -p "${ROOT}/${dest}"
  tar -xzf "$out" -C "${ROOT}/${dest}" "${TRANSFORM[@]}"
done
echo "done. Set: export CMONET_ROOT=${ROOT}"
