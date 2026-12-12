#!/usr/bin/env bash
# pkg.goethe.sh's tree from goethe-cdn-VERSION.tar.zst into a site dir: that release at the root (what older installers read), the newest KEEP (default 2: this release and the one before, so the site stays under the Pages 1 GB limit) under v/<version>/, and the registry served now (registry.yml replaces it when it changes).

set -euo pipefail

TARBALL="$1"
SITE="$2"
KEEP="${3:-2}"
REPO="${GITHUB_REPOSITORY:-meshapplied/goethe}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PUB="${HERE}/release_pub.pem"

signed() {
  # A tree is served only when its SHA256SUMS is signed by a release key and every file it lists matches.
  "${HERE}/verify_release_sig.sh" "${PUB}" "$1/SHA256SUMS.sig" "$1/SHA256SUMS" && (cd "$1" && sha256sum -c --quiet SHA256SUMS)
}

mkdir -p "${SITE}"
zstd -dc "${TARBALL}" | tar -C "${SITE}" --strip-components=1 -xf -
test -f "${SITE}/install.sh" && test -f "${SITE}/install.ps1" && test -f "${SITE}/SHA256SUMS.sig"
signed "${SITE}" || { echo "${TARBALL} is not signed by the release key; nothing is served" >&2; exit 1; }
mkdir -p "${SITE}/v1"
for f in registry.json registry.json.sig; do curl -fsSL "https://pkg.goethe.sh/v1/${f}" -o "${SITE}/v1/${f}"; done
"${HERE}/verify_release_sig.sh" "${PUB}" "${SITE}/v1/registry.json.sig" "${SITE}/v1/registry.json" ||
  { echo "the registry served at pkg.goethe.sh is not signed by the release key; nothing is served" >&2; exit 1; }
current="$(cat "${SITE}/VERSION")"
mkdir -p "${SITE}/v/${current}"
(cd "${SITE}" && find . -mindepth 1 -maxdepth 1 ! -name v -exec cp -R {} "v/${current}/" \;)
kept=1
work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT
while read -r tag; do
  ((kept < KEEP)) || break
  ver="${tag#v}"
  [[ "${ver}" != "${current}" && "${ver}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || continue
  if gh release download "${tag}" --repo "${REPO}" --pattern "goethe-cdn-${ver}.tar.zst" --dir "${work}" >/dev/null 2>&1; then
    mkdir -p "${SITE}/v/${ver}"
    zstd -dc "${work}/goethe-cdn-${ver}.tar.zst" | tar -C "${SITE}/v/${ver}" --strip-components=1 -xf -
    test "$(cat "${SITE}/v/${ver}/VERSION")" = "${ver}"
    if ! signed "${SITE}/v/${ver}"; then
      echo "skipping ${tag}: not signed by the release key" >&2
      rm -rf "${SITE:?}/v/${ver}" "${work:?}/goethe-cdn-${ver}.tar.zst"
      continue
    fi
    rm -f "${work}/goethe-cdn-${ver}.tar.zst"
    kept=$((kept + 1))
  fi
done < <(gh release list --repo "${REPO}" --limit 30 --json tagName --jq '.[].tagName' | sort -rV)
du -sh "${SITE}"
ls "${SITE}/v"
