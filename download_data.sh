#!/usr/bin/env bash
# Download the large files of CMoNet from the GitHub release, check them, and unpack them in place.
# Usage: bash download_data.sh [--only weights|inputs|tuning|logs]
# Files are listed in assets_manifest.tsv; each bundle unpacks into this folder with the paths used by the scripts.
set -euo pipefail

REPO="${CMONET_REPO:-Chung-Research-Group/CMoNet}"   # GitHub owner/name of the release
TAG="${CMONET_TAG:-v1.0.0}"
BASE="https://github.com/${REPO}/releases/download/${TAG}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST="${ROOT}/assets_manifest.tsv"   # columns: file  sha256  bytes  group  unpack_to
ONLY="${2:-}"
[[ "${1:-}" == "--only" ]] || ONLY=""

command -v curl >/dev/null || { echo "curl is required" >&2; exit 1; }
command -v sha256sum >/dev/null || { echo "sha256sum is required" >&2; exit 1; }
[[ -f "$MANIFEST" ]] || { echo "missing $MANIFEST" >&2; exit 1; }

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
  tar -xzf "$out" -C "${ROOT}/${dest}"
done
echo "done. Set: export CMONET_ROOT=${ROOT}"
