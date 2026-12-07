#!/usr/bin/env bash
# The pinned uv release and its sha256 per arch; fetch_uv ARCH DIR puts the checked uv binary in DIR.
UV_VERSION=0.13.1
declare -A UV_SHA256=(
  [x86_64]=eadd9d27c134ab5ac1ffd4473b97a741407f3ea238288f03121fc4deddf90220
  [aarch64]=9041c73c99fdc5892cf128140beb354eca9231d502068cc36e6cb53a8e59ad14
)

fetch_uv() {
  local a="$1" dir="$2" tmp
  tmp="$(mktemp -d)"
  curl -fsSL -o "${tmp}/uv.tar.gz" "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-${a}-unknown-linux-gnu.tar.gz"
  echo "${UV_SHA256[${a}]}  ${tmp}/uv.tar.gz" | sha256sum -c --quiet
  tar -xzf "${tmp}/uv.tar.gz" -C "${dir}" --strip-components=1 "uv-${a}-unknown-linux-gnu/uv"
  chmod +x "${dir}/uv"
  rm -rf "${tmp}"
}
