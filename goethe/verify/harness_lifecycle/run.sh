#!/usr/bin/env bash
# Model-check the harness credential lifecycle TLA+ spec with pinned tla2tools.jar v1.8.0.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JAR="${TLA2TOOLS_JAR:-/tmp/tla2tools.jar}"
WANT_SHA="660e7b331afbf57249801377f8352d12d953c838bf94e1dedd6b4c42bc6766c8"
if [[ ! -f "${JAR}" ]]; then
  curl -fsSL https://github.com/tlaplus/tlaplus/releases/download/v1.8.0/tla2tools.jar -o "${JAR}"
fi
GOT_SHA="$(sha256sum "${JAR}" | awk '{print $1}')"
if [[ "${GOT_SHA}" != "${WANT_SHA}" ]]; then
  echo "tla2tools.jar sha256 mismatch: got ${GOT_SHA}, want ${WANT_SHA}" >&2
  exit 1
fi
TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT
java -XX:+UseParallelGC -cp "${JAR}" tlc2.TLC -deadlock -metadir "${TMP}" -config "${HERE}/HarnessLifecycle.cfg" "${HERE}/HarnessLifecycle.tla"
