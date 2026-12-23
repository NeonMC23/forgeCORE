#!/usr/bin/env sh
# Deterministic allocation-failure regression test for the native CUDA
# external-expert pointer-table FFI proc (FC-N15).
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
FORGE_LLAMA_DIR="${FORGE_LLAMA_DIR:-/var/tmp/forge-native}"
FORGE_LLAMA_BUILD_DIR="${FORGE_LLAMA_BUILD_DIR:-build-cuda}"
SRC="$FORGE_LLAMA_DIR/src"
BUILD="$FORGE_LLAMA_DIR/$FORGE_LLAMA_BUILD_DIR"
CXX="${CXX:-g++}"

if [ ! -d "$SRC/include" ] || [ ! -f "$BUILD/bin/libggml-cuda.so" ]; then
    echo "test-native-cuda-expert-buffer-alloc-failure: CUDA native tree not found under $FORGE_LLAMA_DIR/$FORGE_LLAMA_BUILD_DIR" >&2
    exit 1
fi

if [ -z "${CUDA_LIB_DIR:-}" ] && [ -f "$BUILD/CMakeCache.txt" ]; then
    cuda_root="$(sed -n 's/^CUDAToolkit_ROOT:[^=]*=//p' "$BUILD/CMakeCache.txt" | head -n 1)"
    for candidate in \
        "$cuda_root/targets/x86_64-linux/lib" \
        "$cuda_root/lib64" \
        "$cuda_root/lib"; do
        if [ -n "$cuda_root" ] && ls "$candidate"/libcudart.so* >/dev/null 2>&1; then
            CUDA_LIB_DIR="$candidate"
            break
        fi
    done
fi
if [ -z "${CUDA_LIB_DIR:-}" ]; then
    echo "test-native-cuda-expert-buffer-alloc-failure: set CUDA_LIB_DIR to the CUDA runtime library directory" >&2
    exit 1
fi

work="$(mktemp -d "${TMPDIR:-/tmp}/forge-cuda-expert-alloc.XXXXXX")"
trap 'rm -rf "$work"' EXIT HUP INT TERM

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -Wl,--export-dynamic \
    -I"$SRC/include" -I"$SRC/ggml/include" \
    "$ROOT/tools/native_cuda_expert_buffer_alloc_test.cpp" \
    -L"$BUILD/bin" -L"$CUDA_LIB_DIR" \
    -Wl,-rpath,"$BUILD/bin" -Wl,-rpath-link,"$CUDA_LIB_DIR" \
    -lggml-cuda -lggml -lggml-base -lggml-cpu -lpthread -ldl -lm \
    -o "$work/native_cuda_expert_buffer_alloc_test"

LD_LIBRARY_PATH="$BUILD/bin:$CUDA_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$work/native_cuda_expert_buffer_alloc_test"
