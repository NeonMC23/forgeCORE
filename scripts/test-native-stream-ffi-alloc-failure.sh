#!/usr/bin/env sh
# Deterministic callable-construction allocation-failure regression test for
# the native stream FFI exception guard (FC-N14).
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
FORGE_LLAMA_DIR="${FORGE_LLAMA_DIR:-/var/tmp/forge-native}"
FORGE_LLAMA_BUILD_DIR="${FORGE_LLAMA_BUILD_DIR:-build}"
SRC="$FORGE_LLAMA_DIR/src"
BUILD="$FORGE_LLAMA_DIR/$FORGE_LLAMA_BUILD_DIR"
MODEL="${FORGE_TEST_MODEL:-$ROOT/crates/forge-core/tests/fixtures/gguf/tiny-llama.gguf}"
CXX="${CXX:-g++}"

if [ ! -d "$SRC/include" ] || [ ! -d "$BUILD/bin" ]; then
    echo "test-native-stream-ffi-alloc-failure: native tree not found under $FORGE_LLAMA_DIR" >&2
    exit 1
fi
if [ ! -f "$MODEL" ]; then
    echo "test-native-stream-ffi-alloc-failure: model fixture not found at $MODEL" >&2
    exit 1
fi

work="$(mktemp -d "${TMPDIR:-/tmp}/forge-stream-ffi-alloc.XXXXXX")"
trap 'rm -rf "$work"' EXIT HUP INT TERM

"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror -Wl,--export-dynamic \
    -I"$SRC/include" -I"$SRC/ggml/include" \
    "$ROOT/tools/native_stream_ffi_alloc_test.cpp" \
    -L"$BUILD/bin" -Wl,-rpath,"$BUILD/bin" \
    -lllama -lggml -lggml-base -lggml-cpu -lpthread -ldl -lm \
    -o "$work/native_stream_ffi_alloc_test"

LD_LIBRARY_PATH="$BUILD/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$work/native_stream_ffi_alloc_test" "$MODEL"
