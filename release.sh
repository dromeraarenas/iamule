#!/usr/bin/env bash
# Linux and macOS counterpart of release.bat. Leaves dist/iamule-<version>-<os>-<arch>.tar.gz
# and its line in dist/SHA256SUMS.
#
#   Linux x86-64:   CUDA_PATH=<CUDA 12.8 folder> bash release.sh   (iamule + iamule-cuda12,
#                   with the cuda/ and ggml/ folders: nothing is downloaded after installing)
#   Linux aarch64:  bash release.sh                                (iamule + ggml/ with Vulkan)
#   macOS arm64:    bash release.sh                                (IAMule.app in a .dmg, CPU)
#
# The GPU libraries are the official ones, downloaded here and checked by size and SHA-256
# (the same pinned files the Windows archive takes). RUSTFLAGS must not be set: the
# binary is built for baseline x86-64 and picks AVX2 at run time.
#
# If IAMULE_RELEASE_URL is set (the folder the files will be published in, without a
# trailing slash), iamule downloads the GPU build from there when it is missing or is
# not this version's. Linux x86-64 should be built on an old image (Debian 11, glibc
# 2.31) so that it runs on older distributions.
#
# Linux x86-64 was run in WSL2; Linux aarch64 and macOS are NOT RUN YET (see docs/plataformas.md).
set -euo pipefail
cd "$(dirname "$0")"

if [ -n "${RUSTFLAGS:-}" ]; then
  echo "RUSTFLAGS is set: the release must be built for baseline CPUs." >&2
  exit 1
fi
# The update test's local server and throwaway key must never reach a release.
if [ -n "${IAMULE_UPDATE_TEST_ORIGIN:-}${IAMULE_UPDATE_TEST_KEY:-}" ]; then
  echo "IAMULE_UPDATE_TEST_ORIGIN or IAMULE_UPDATE_TEST_KEY is set: a release must check updates against GitHub and the release key." >&2
  exit 1
fi

case "$(uname -s)" in
  Linux) os=linux ;;
  Darwin) os=macos ;;
  *) echo "unsupported system: $(uname -s)" >&2; exit 1 ;;
esac
case "$(uname -m)" in
  x86_64) arch=x86_64 ;;
  aarch64 | arm64) arch=$([ "$os" = macos ] && echo arm64 || echo aarch64) ;;
  *) echo "unsupported architecture: $(uname -m)" >&2; exit 1 ;;
esac

version=$(sed -n 's/^version = "\([0-9]*\.[0-9]*\.[0-9]*\)".*/\1/p' Cargo.toml | head -n 1)
if [ -z "$version" ]; then
  echo "The workspace version was not found in Cargo.toml." >&2
  exit 1
fi

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }
size_of() { wc -c <"$1" | tr -d ' '; }

# fetch <url> <size> <sha256> <dest>: downloads once (cache in target-release/bundle-src) and
# stops if the size or the SHA-256 is not the pinned one.
fetch() {
  url=$1; size=$2; sha=$3; dest=$4
  mkdir -p "$(dirname "$dest")"
  if [ ! -f "$dest" ]; then
    curl -fL --retry 3 -o "$dest.part" "$url"
    mv "$dest.part" "$dest"
  fi
  if [ "$(size_of "$dest")" != "$size" ] || [ "$(sha256 "$dest" | cut -d ' ' -f 1)" != "$sha" ]; then
    rm -f "$dest"
    echo "$dest: not the expected $size bytes and SHA-256 $sha" >&2
    exit 1
  fi
}

# llama.cpp's Vulkan release b12835 into dist/ggml: the ggml libraries, the Vulkan backend and
# the CPU variants (ggml picks the best one at run time). Never libggml-rpc.so (opens the network).
bundle_vulkan() { # <archive name> <size> <sha256>
  src=target-release/bundle-src/$1
  fetch "https://github.com/ggml-org/llama.cpp/releases/download/b12835/$1" "$2" "$3" "$src"
  tmp=$(mktemp -d)
  tar -xzf "$src" -C "$tmp"
  mkdir -p dist/ggml
  (cd "$tmp"/llama-b12835 && cp -P libggml.so libggml.so.1 libggml.so.1.1.1 libggml-base.so     libggml-base.so.1 libggml-base.so.1.1.1 libggml-vulkan.so libggml-cpu-*.so "$OLDPWD/dist/ggml/")
  rm -rf "$tmp"
}

rm -rf dist
mkdir dist
files=(iamule)
if [ "$os" = linux ] && [ "$arch" = x86_64 ] && [ -z "${CUDA_PATH:-}" ]; then
  echo "CUDA_PATH is not set: building the CPU-only archive"
elif [ "$os" = linux ] && [ "$arch" = x86_64 ]; then
  bash build-cuda.sh
  cp target-cuda/release/iamule dist/iamule-cuda12
  # iamule pins the GPU build by size and SHA-256 (lowercase) when it is compiled.
  IAMULE_CUDA12_SIZE=$(size_of dist/iamule-cuda12)
  IAMULE_CUDA12_SHA256=$(sha256 dist/iamule-cuda12 | cut -d ' ' -f 1)
  export IAMULE_CUDA12_SIZE IAMULE_CUDA12_SHA256
  echo "iamule-cuda12: $IAMULE_CUDA12_SIZE bytes, SHA-256 $IAMULE_CUDA12_SHA256"
  files+=(iamule-cuda12)
  # NVIDIA's cuBLAS and cuRAND (CUDA 12.8.1 redistributables), the real files and not the links.
  nvidia=https://developer.download.nvidia.com/compute/cuda/redist
  fetch "$nvidia/libcublas/linux-x86_64/libcublas-linux-x86_64-12.8.4.1-archive.tar.xz"     938651324 21718957c2cf000bacd69d36c95708a2319199e39e056f8b4f0f68e3b9f323bb     target-release/bundle-src/libcublas.tar.xz
  fetch "$nvidia/libcurand/linux-x86_64/libcurand-linux-x86_64-10.3.9.90-archive.tar.xz"     88606668 32a5ec30be446c1b7228d1bc502b2f029cc8b59a5e362c70d960754fa646778b     target-release/bundle-src/libcurand.tar.xz
  mkdir -p dist/cuda
  for pkg in libcublas libcurand; do
    tmp=$(mktemp -d)
    tar -xJf "target-release/bundle-src/$pkg.tar.xz" -C "$tmp"
    cp -L "$tmp"/*/lib/libcublas.so.12 "$tmp"/*/lib/libcublasLt.so.12 dist/cuda/ 2>/dev/null || true
    cp -L "$tmp"/*/lib/libcurand.so.10 dist/cuda/ 2>/dev/null || true
    rm -rf "$tmp"
  done
  files+=(cuda)
fi
case "$os-$arch" in
  linux-x86_64)
    bundle_vulkan llama-b12835-bin-ubuntu-vulkan-x64.tar.gz 37323413       e4f9d201b20b3063e237ceade27d79a49d8644a2494947cd407cf114c807e320
    files+=(ggml) ;;
  linux-aarch64)
    # Not run: there is no aarch64 machine to try it on.
    bundle_vulkan llama-b12835-bin-ubuntu-vulkan-arm64.tar.gz 30222389       7647dd80c57b1b2824f5676c232c751b4e3a3f4d010b3f2ebdb6298713a48214
    files+=(ggml) ;;
esac

# Own target dir: the everyday target/release/iamule must not end up pinned to a GPU build.
cargo build --release --package iamule --package iamule-desktop --target-dir target-release
cp target-release/release/iamule dist/iamule
cp target-release/release/iamule-app dist/iamule-app
cp packaging/unix/install.sh packaging/unix/uninstall.sh dist/
chmod +x dist/install.sh dist/uninstall.sh
mkdir -p dist/icons && cp assets/icon/png/iamule-*.png assets/icon/iamule.svg dist/icons/
files+=(iamule-app install.sh uninstall.sh icons)

archive="iamule-$version-$os-$arch.tar.gz"
tar -C dist -czf "dist/$archive" "${files[@]}"
(cd dist && sha256 "$archive" >>SHA256SUMS)
if [ "$os" = macos ]; then
  # What is handed out to double-click: IAMule.app in a .dmg (CPU; Metal is not built).
  sh packaging/macos/make-app.sh dist "$version"
  (cd dist && sha256 "IAMule-$version-macos-$arch.dmg" >>SHA256SUMS)
fi
echo "Size: $(size_of "dist/$archive") bytes"
echo "Ready: dist/$archive"
