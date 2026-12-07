#!/usr/bin/env bash
# An unsigned x86_64 release-shaped tree from this checkout for the container image (portable goethe and goethed, goethe's nginx, pinned uv, the Ask model; a built nginx in dist/ is reused); for CI and local image tests, never for publishing.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:?usage: build_image_tree.sh OUT_DIR}"
source "${ROOT}/packaging/uv_version.sh"
BIN="${OUT}/bin/linux-x86_64"

bash "${ROOT}/packaging/build_bin.sh"
[[ -x "${ROOT}/dist/cdn/bin/linux-x86_64/nginx" ]] || bash "${ROOT}/packaging/build_nginx_linux.sh"
mkdir -p "${BIN}" "${OUT}/ask"
cp "${ROOT}/target-portable/x86_64-unknown-linux-gnu/release/goethe" "${ROOT}/target-portable/x86_64-unknown-linux-gnu/release/goethed" "${BIN}/"
cp "${ROOT}/dist/cdn/bin/linux-x86_64/nginx" "${BIN}/"
fetch_uv x86_64 "${BIN}"
python3 -I "${ROOT}/packaging/build_ask_model.py" --cache "${GOETHE_ASK_CACHE:-${ROOT}/.cache/ask-model}" --out "${OUT}/ask/ask-model-v1.bin"
cp "${ROOT}/../LICENSE" "${ROOT}/../NOTICE" "${OUT}/"
sed -n 's/^version = "\(.*\)"/\1/p' "${ROOT}/crates/goethe/Cargo.toml" | head -1 >"${OUT}/VERSION"
