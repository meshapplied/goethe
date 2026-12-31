#!/usr/bin/env bash
# Write SHA256SUMS for a package tree: every file but SHA256SUMS and its signature, sorted by path (LC_ALL=C), one "<sha256>  <path>" line each. Extra arguments are find tests that leave files out (such as ! -path './v/*').

set -euo pipefail

DIR="${1:?usage: write_sha256sums.sh <dir> [find tests...]}"
shift
if command -v sha256sum >/dev/null 2>&1; then SUM=(sha256sum); else SUM=(shasum -a 256); fi
(
  cd "${DIR}"
  find . -type f ! -name SHA256SUMS ! -name SHA256SUMS.sig "$@" | sed 's|^\./||' | LC_ALL=C sort | while read -r f; do
    "${SUM[@]}" "${f}" | awk -v p="${f}" '{print $1 "  " p}'
  done
) >"${DIR}/SHA256SUMS"
