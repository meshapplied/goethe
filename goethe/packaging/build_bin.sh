#!/usr/bin/env bash
# Build portable goethe and goethed (glibc 2.31 baseline) in Ubuntu 20.04 with the pinned rust-toolchain.toml.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCH="${GOETHE_ARCH:-x86_64}"
CACHE="${GOETHE_BUILD_CACHE:-${HOME}/.cache/goethe-build}"
mkdir -p "${CACHE}/cargo" "${CACHE}/rustup" "${ROOT}/target-portable"

case "${ARCH}" in
  x86_64) TRIPLE=x86_64-unknown-linux-gnu ;;
  aarch64) TRIPLE=aarch64-unknown-linux-gnu ;;
  *)
    echo "unsupported GOETHE_ARCH=${ARCH}" >&2
    exit 1
    ;;
esac

COMMIT="$(git -C "${ROOT}" rev-parse --short HEAD)"
if [[ -n "$(git -C "${ROOT}" status --porcelain -- .)" ]]; then
  COMMIT="${COMMIT}-dirty"
fi
docker run --rm --name "goethe-build-portable-${ARCH}" \
  -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" \
  -e GOETHE_GIT_COMMIT="${COMMIT}" -e GOETHE_BUILD_DATE="$(date -u +%s)" \
  -e GOETHE_ARCH="${ARCH}" -e GOETHE_TRIPLE="${TRIPLE}" -e GOETHE_CARGO_FEATURES="${GOETHE_CARGO_FEATURES:-}" \
  -e CARGO_HOME=/cache/cargo -e RUSTUP_HOME=/cache/rustup -e CARGO_TARGET_DIR=/src/target-portable \
  -v "${ROOT}:/src" -v "${CACHE}:/cache" -w /src \
  ubuntu:20.04@sha256:8feb4d8ca5354def3d8fce243717141ce31e2c428701f6682bd2fafe15388214 bash -c '
    set -euo pipefail
    trap "chown -R $HOST_UID:$HOST_GID /src/target-portable /src/Cargo.lock /cache" EXIT
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq curl ca-certificates build-essential pkg-config file binutils >/dev/null
    if [[ "$GOETHE_ARCH" == aarch64 ]]; then
      apt-get install -y -qq gcc-aarch64-linux-gnu libc6-dev-arm64-cross binutils-aarch64-linux-gnu >/dev/null
      export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
      export CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc
    fi
    if [ ! -x /cache/cargo/bin/rustup ]; then
      case "$(uname -m)" in
        x86_64) host=x86_64-unknown-linux-gnu sum=b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55 ;;
        aarch64) host=aarch64-unknown-linux-gnu sum=9f608c142e0e38a78957d0661ba1dfaf0b6fb37184cfaa4b9a0aa57af6184282 ;;
        *) echo "no pinned rustup-init for $(uname -m)" >&2; exit 1 ;;
      esac
      curl -fsSL --proto =https -o /tmp/rustup-init "https://static.rust-lang.org/rustup/archive/1.29.3/${host}/rustup-init"
      echo "${sum}  /tmp/rustup-init" | sha256sum -c --quiet
      chmod +x /tmp/rustup-init
      /tmp/rustup-init -y --profile minimal --default-toolchain none --no-modify-path >/dev/null
    fi
    . /cache/cargo/env
    rustup toolchain install "$(sed -n "s/^channel = \"\(.*\)\"/\1/p" rust-toolchain.toml)" --profile minimal >/dev/null
    if [[ "$GOETHE_ARCH" == aarch64 ]]; then
      rustup target add aarch64-unknown-linux-gnu >/dev/null
    fi
    cargo build --release --locked --target "$GOETHE_TRIPLE" ${GOETHE_CARGO_FEATURES:+--features "$GOETHE_CARGO_FEATURES"}
    OUT="/src/target-portable/$GOETHE_TRIPLE/release"
    for bin in goethe goethed; do
      file "$OUT/$bin" | grep -q "ELF 64-bit"
      if [[ "$GOETHE_ARCH" == aarch64 ]]; then
        file "$OUT/$bin" | grep -q "ARM aarch64"
        GLIBC=$(aarch64-linux-gnu-objdump -T "$OUT/$bin" | sed -n "s/.*GLIBC_\\([0-9.]*\\).*/\\1/p" | sort -V | tail -n1)
      else
        file "$OUT/$bin" | grep -q "x86-64"
        GLIBC=$(objdump -T "$OUT/$bin" | sed -n "s/.*GLIBC_\\([0-9.]*\\).*/\\1/p" | sort -V | tail -n1)
      fi
      if [[ -n "${GLIBC}" ]]; then
        IFS=. read -r gmaj gmin _ <<<"${GLIBC}"
        if (( gmaj > 2 || (gmaj == 2 && gmin > 31) )); then
          echo "glibc ${GLIBC} > 2.31 for ${bin}" >&2
          exit 1
        fi
      fi
    done
  '
