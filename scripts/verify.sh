#!/usr/bin/env sh
# Single entry point for forgeCORE local verification.
#
# Usage:
#   sh scripts/verify.sh            # full CPU verification (see docs/VERIFICATION.md)
#   sh scripts/verify.sh --fast     # quick docs/fixture/format/cargo-check pass
#   sh scripts/verify.sh --lint     # rustfmt + strict clippy
#   sh scripts/verify.sh --docs     # documentation links + fixture integrity
#   sh scripts/verify.sh --fixtures # fixture integrity + all deterministic tests
#   sh scripts/verify.sh --native   # verify native pin + applied patch
#   sh scripts/verify.sh --cuda     # optional CUDA hardware validation
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"

usage() {
    sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
}

resolve_native() {
    if [ -z "${FORGE_LLAMA_DIR:-}" ]; then
        parent_native="$(CDPATH= cd -- "$ROOT/.." && pwd)/native"
        if [ -d "$parent_native/build/bin" ]; then
            FORGE_LLAMA_DIR="$parent_native"
        else
            FORGE_LLAMA_DIR="/var/tmp/forge-native"
        fi
    fi
    FORGE_LLAMA_BUILD_DIR="${FORGE_LLAMA_BUILD_DIR:-build}"
    export FORGE_LLAMA_DIR FORGE_LLAMA_BUILD_DIR
    lib_dir="$FORGE_LLAMA_DIR/$FORGE_LLAMA_BUILD_DIR/bin"
    if [ ! -d "$lib_dir" ]; then
        echo "verify: native libraries not found at $lib_dir" >&2
        echo "  run: sh scripts/setup-native.sh (see docs/NATIVE.md)" >&2
        exit 1
    fi
    LD_LIBRARY_PATH="$lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export LD_LIBRARY_PATH
}

run() {
    printf '==> %s\n' "$*"
    "$@"
}

run_docs() {
    run sh scripts/check-docs.sh
    run sh scripts/check-fixtures.sh
}

run_fmt() {
    run cargo fmt --all -- --check
}

run_clippy() {
    resolve_native
    run cargo clippy --workspace --all-targets --locked -- -D warnings
}

run_tests() {
    resolve_native
    run cargo test --workspace --locked
}

run_native() {
    resolve_native
    run sh scripts/verify-native-pin.sh
}

mode="${1:-full}"
if [ $# -gt 1 ]; then
    usage >&2
    exit 2
fi

case "$mode" in
    -h|--help)
        usage
        ;;
    --docs)
        run_docs
        ;;
    --native)
        run_native
        ;;
    --lint)
        run_fmt
        run_clippy
        ;;
    --fixtures)
        run_docs
        run_tests
        ;;
    --fast)
        run_docs
        run_fmt
        resolve_native
        run cargo check --workspace --locked
        ;;
    --cuda)
        FORGE_LLAMA_BUILD_DIR="${FORGE_LLAMA_BUILD_DIR:-build-cuda}"
        export FORGE_LLAMA_BUILD_DIR
        resolve_native
        if [ ! -f "$FORGE_LLAMA_DIR/$FORGE_LLAMA_BUILD_DIR/bin/libggml-cuda.so" ]; then
            echo "verify --cuda: CUDA native build not found under $FORGE_LLAMA_DIR/$FORGE_LLAMA_BUILD_DIR" >&2
            echo "  run: sh scripts/setup-native-cuda.sh (see docs/NATIVE.md)" >&2
            exit 1
        fi
        run sh scripts/verify-native-pin.sh
        printf '==> CUDA runtime library check (ldd)\n'
        if command -v ldd >/dev/null 2>&1; then
            if ldd "$FORGE_LLAMA_DIR/$FORGE_LLAMA_BUILD_DIR/bin/libllama.so" | grep -q 'not found'; then
                echo "verify --cuda: missing shared libraries:" >&2
                ldd "$FORGE_LLAMA_DIR/$FORGE_LLAMA_BUILD_DIR/bin/libllama.so" | grep 'not found' >&2
                exit 1
            fi
        fi
        run cargo test -p forge-core --test ggml_smoke accelerator_probe_smoke --locked -- --ignored --nocapture
        run cargo test -p forge-core --test offload gpu_offload_smoke --locked -- --ignored --nocapture
        run cargo test -p forge-staging --locked -- --ignored --nocapture
        ;;
    full)
        run_docs
        run_native
        run_fmt
        run_clippy
        run_tests
        resolve_native
        run cargo run --quiet -p forge-core --example devices --locked
        echo "==> full CPU verification passed"
        ;;
    *)
        echo "verify: unknown mode: $mode" >&2
        usage >&2
        exit 2
        ;;
esac
