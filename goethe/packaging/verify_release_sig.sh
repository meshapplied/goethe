#!/usr/bin/env bash
# Exit 0 when SIG is a signature of FILE by any one public key in PEMS (release_pub.pem may hold several, so a backup signer can take over); the same rule as goethe's release_key::verify.
set -euo pipefail
PEMS="${1:?usage: verify_release_sig.sh <release_pub.pem> <sig> <file>}"
SIG="${2:?usage: verify_release_sig.sh <release_pub.pem> <sig> <file>}"
FILE="${3:?usage: verify_release_sig.sh <release_pub.pem> <sig> <file>}"
DIR="$(mktemp -d)"
trap 'rm -rf "${DIR}"' EXIT
awk -v d="${DIR}" '/-----BEGIN PUBLIC KEY-----/{n++} n{print > (d "/" n ".pem")}' "${PEMS}"
for pem in "${DIR}"/*.pem; do
  [[ -f "${pem}" ]] || continue
  openssl dgst -sha256 -verify "${pem}" -signature "${SIG}" "${FILE}" >/dev/null 2>&1 && exit 0
done
exit 1
