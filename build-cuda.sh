#!/usr/bin/env bash
# Linux x86-64 counterpart of build-cuda.bat: builds the iamule that also computes on an
# NVIDIA GPU, into target-cuda/ (the CPU-only build in target/ is left alone). Needs a
# CUDA Toolkit 12.8 (not 13) in CUDA_PATH. Extra arguments go to cargo.
#
# Run in WSL2 (Ubuntu 24.04). Afterwards, `ldd target-cuda/release/iamule` must not ask for
# libcudart.so (it must run on PCs without CUDA); the static runtime is linked for that.
set -euo pipefail
cd "$(dirname "$0")"

if [ -z "${CUDA_PATH:-}" ]; then
  echo "CUDA_PATH is not set: set it to a CUDA Toolkit 12.8 folder." >&2
  exit 1
fi
if ! "$CUDA_PATH/bin/nvcc" --version | grep -q "release 12.8"; then
  echo "CUDA_PATH must be a CUDA Toolkit 12.8 folder: $CUDA_PATH" >&2
  echo "CUDA 13 builds need NVIDIA drivers from 580 on; the GPU build must run from 570." >&2
  exit 1
fi
export PATH="$CUDA_PATH/bin:$PATH"
# candle-kernels links -lcudart, the shared runtime: link the static one under that name
# instead, so that the executable starts on PCs without CUDA (as build-cuda.bat does).
for lib in "$CUDA_PATH/lib64" "$CUDA_PATH/lib"; do
  [ -f "$lib/libcudart_static.a" ] && static_lib="$lib/libcudart_static.a" && break
done
if [ -z "${static_lib:-}" ]; then
  echo "libcudart_static.a was not found in $CUDA_PATH/lib64 or lib." >&2
  exit 1
fi
mkdir -p target-cuda/cudart-static
cp "$static_lib" target-cuda/cudart-static/libcudart.a
export LIBRARY_PATH="$PWD/target-cuda/cudart-static${LIBRARY_PATH:+:$LIBRARY_PATH}"
# Kernels go inside the executable as PTX for 8.6 (RTX 30 and later), as on Windows.
export CUDA_COMPUTE_CAP=86
cargo build --release -p iamule --features cuda --target-dir target-cuda "$@"
