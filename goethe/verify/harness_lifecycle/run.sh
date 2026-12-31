#!/usr/bin/env bash
# Model-check the harness credential lifecycle TLA+ spec with pinned tla2tools.jar v1.8.0.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT
JAR="${TMP}/tla2tools.jar"
ASSET=975008454
WANT_SHA="649f217632db06cd5ae2f6e4fc82a0ea0872e6471f7b6b59fe19a3e02db5abdf"
if [[ -n "${TLA2TOOLS_JAR:-}" ]]; then
  cp -- "${TLA2TOOLS_JAR}" "${JAR}"
else
  curl -fsSL --max-time 90 -H 'Accept: application/octet-stream' \
    "https://api.github.com/repos/tlaplus/tlaplus/releases/assets/${ASSET}" -o "${JAR}"
fi
GOT_SHA="$(sha256sum "${JAR}" | awk '{print $1}')"
if [[ "${GOT_SHA}" != "${WANT_SHA}" ]]; then
  echo "tla2tools.jar sha256 mismatch: got ${GOT_SHA}, want ${WANT_SHA}" >&2
  exit 1
fi
cd "${TMP}"
java -XX:+UseParallelGC -cp "${JAR}" tlc2.TLC -metadir "${TMP}" -config "${HERE}/HarnessLifecycle.cfg" "${HERE}/HarnessLifecycle.tla"
