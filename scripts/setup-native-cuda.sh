#!/usr/bin/env sh
# Inspect, configure, build and verify the pinned CUDA-enabled native backend.
#
# The script never installs packages, reloads modules, or changes the pinned
# source. It requires an already working NVIDIA driver and CUDA development
# toolkit for build/load stages; inspection and artifact checks can run without
# them and report separated blockers.
#
# Usage:
#   sh scripts/setup-native-cuda.sh --inspect [--json FILE]
#   sh scripts/setup-native-cuda.sh --check [--json FILE]     # preflight only
#   sh scripts/setup-native-cuda.sh --configure-only [--json FILE]
#   sh scripts/setup-native-cuda.sh [--json FILE]            # configure + build + verify
#   sh scripts/setup-native-cuda.sh --clean-build [--json FILE]
#   sh scripts/setup-native-cuda.sh --verify-artifact [--json FILE] [--expected-sha256 HEX]
#   sh scripts/setup-native-cuda.sh --verify-load [--json FILE]
#   sh scripts/setup-native-cuda.sh --runtime-smoke [--json FILE]
#
# The CPU build in $FORGE_LLAMA_DIR/build is left untouched. The CUDA build tree
# defaults to $FORGE_LLAMA_DIR/build-cuda (override with FORGE_CUDA_BUILD_DIR).
set -eu

LLAMA_SHA="${LLAMA_SHA:-7fe450e19305b828c199d602c23a8337aaa1f03b}"

: "${FORGE_LLAMA_DIR:=/var/tmp/forge-native}"
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
SRC="$FORGE_LLAMA_DIR/src"
BUILD="${FORGE_CUDA_BUILD_DIR:-$FORGE_LLAMA_DIR/build-cuda}"
CHECKER="$ROOT/scripts/cuda_backend_check.py"

MODE=build
CLEAN_BUILD=0
JSON_OUT=""
EXPECTED_SHA=""

usage() {
    sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'
}

fail() {
    echo "setup-native-cuda: $*" >&2
    exit 1
}

while [ $# -gt 0 ]; do
    case "$1" in
        --inspect) MODE=inspect ;;
        --check) MODE=check ;;
        --configure-only) MODE=configure-only ;;
        --clean-build) MODE=clean-build ;;
        --verify-artifact) MODE=verify-artifact ;;
        --verify-load) MODE=verify-load ;;
        --runtime-smoke) MODE=runtime-smoke ;;
        --json)
            shift
            [ $# -gt 0 ] || fail "--json requires a file path"
            JSON_OUT="$1"
            ;;
        --expected-sha256)
            shift
            [ $# -gt 0 ] || fail "--expected-sha256 requires a hex digest"
            EXPECTED_SHA="$1"
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage >&2
            fail "unknown argument: $1"
            ;;
    esac
    shift
done

command -v python3 >/dev/null 2>&1 || fail "python3 not found on PATH"
[ -f "$CHECKER" ] || fail "missing helper $CHECKER"

case "$MODE" in
    inspect)
        set +e
        if [ -n "$JSON_OUT" ]; then
            python3 "$CHECKER" inspect --root "$ROOT" --llama-dir "$FORGE_LLAMA_DIR" \
                --build-dir "$BUILD" --json "$JSON_OUT"
        else
            python3 "$CHECKER" inspect --root "$ROOT" --llama-dir "$FORGE_LLAMA_DIR" \
                --build-dir "$BUILD"
        fi
        rc=$?
        set -e
        exit "$rc"
        ;;
    verify-artifact)
        set +e
        if [ -n "$JSON_OUT" ] && [ -n "$EXPECTED_SHA" ]; then
            python3 "$CHECKER" verify-artifact --root "$ROOT" --llama-dir "$FORGE_LLAMA_DIR" \
                --build-dir "$BUILD" --json "$JSON_OUT" --expected-sha256 "$EXPECTED_SHA"
        elif [ -n "$JSON_OUT" ]; then
            python3 "$CHECKER" verify-artifact --root "$ROOT" --llama-dir "$FORGE_LLAMA_DIR" \
                --build-dir "$BUILD" --json "$JSON_OUT"
        elif [ -n "$EXPECTED_SHA" ]; then
            python3 "$CHECKER" verify-artifact --root "$ROOT" --llama-dir "$FORGE_LLAMA_DIR" \
                --build-dir "$BUILD" --expected-sha256 "$EXPECTED_SHA"
        else
            python3 "$CHECKER" verify-artifact --root "$ROOT" --llama-dir "$FORGE_LLAMA_DIR" \
                --build-dir "$BUILD"
        fi
        rc=$?
        set -e
        exit "$rc"
        ;;
    verify-load)
        set +e
        if [ -n "$JSON_OUT" ]; then
            python3 "$CHECKER" verify-load --root "$ROOT" --llama-dir "$FORGE_LLAMA_DIR" \
                --build-dir "$BUILD" --json "$JSON_OUT"
        else
            python3 "$CHECKER" verify-load --root "$ROOT" --llama-dir "$FORGE_LLAMA_DIR" \
                --build-dir "$BUILD"
        fi
        rc=$?
        set -e
        exit "$rc"
        ;;
    runtime-smoke)
        set +e
        if [ -n "$JSON_OUT" ]; then
            python3 "$CHECKER" runtime-smoke --root "$ROOT" --llama-dir "$FORGE_LLAMA_DIR" \
                --build-dir "$BUILD" --json "$JSON_OUT"
        else
            python3 "$CHECKER" runtime-smoke --root "$ROOT" --llama-dir "$FORGE_LLAMA_DIR" \
                --build-dir "$BUILD"
        fi
        rc=$?
        set -e
        exit "$rc"
        ;;
    check)
        set +e
        if [ -n "$JSON_OUT" ]; then
            python3 "$CHECKER" inspect --root "$ROOT" --llama-dir "$FORGE_LLAMA_DIR" \
                --build-dir "$BUILD" --require-ready --json "$JSON_OUT"
        else
            python3 "$CHECKER" inspect --root "$ROOT" --llama-dir "$FORGE_LLAMA_DIR" \
                --build-dir "$BUILD" --require-ready
        fi
        rc=$?
        set -e
        if [ "$rc" -ne 0 ]; then
            fail "preflight failed: required CUDA build/load prerequisites are missing (see diagnostics above; this script installs nothing)"
        fi
        echo "setup-native-cuda: preflight passed (no configure/build performed)"
        exit 0
        ;;
    clean-build)
        [ -d "$SRC/.git" ] || fail "native source not found at $SRC; run scripts/setup-native.sh first"
        python3 - "$FORGE_LLAMA_DIR" "$SRC" "$BUILD" <<'PY'
import os, pathlib, sys
base = pathlib.Path(sys.argv[1]).resolve()
src = pathlib.Path(sys.argv[2]).resolve()
build = pathlib.Path(sys.argv[3]).resolve()
try:
    build.relative_to(base)
except ValueError:
    sys.exit(f"refusing to remove build dir outside FORGE_LLAMA_DIR: {build}")
if build in (base, src) or build == pathlib.Path("/"):
    sys.exit(f"refusing to remove protected path: {build}")
PY
        MODE=build
        CLEAN_BUILD=1
        ;;
    build|configure-only)
        ;;
    *)
        fail "internal mode error: $MODE"
        ;;
esac

if [ ! -d "$SRC/.git" ]; then
    fail "native source not found at $SRC; run scripts/setup-native.sh first"
fi
actual_sha="$(git -C "$SRC" rev-parse HEAD)"
if [ "$actual_sha" != "$LLAMA_SHA" ]; then
    fail "native SHA mismatch: got $actual_sha, want $LLAMA_SHA"
fi
if ! python3 "$ROOT/scripts/native_patches.py" verify-applied "$SRC" >/dev/null 2>&1; then
    fail "required native patch series is not applied; run scripts/setup-native.sh"
fi

echo "setup-native-cuda: pinned source $actual_sha verified"
echo "setup-native-cuda: build tree $BUILD"

# Full environment/toolkit/driver/source preflight; reports every missing item
# together instead of failing on the first absent tool.
set +e
if [ -n "$JSON_OUT" ]; then
    python3 "$CHECKER" inspect --root "$ROOT" --llama-dir "$FORGE_LLAMA_DIR" \
        --build-dir "$BUILD" --require-ready --json "$JSON_OUT"
else
    python3 "$CHECKER" inspect --root "$ROOT" --llama-dir "$FORGE_LLAMA_DIR" \
        --build-dir "$BUILD" --require-ready
fi
preflight_rc=$?
set -e
if [ "$preflight_rc" -ne 0 ]; then
    fail "preflight failed: install/configure the missing CUDA toolkit, runtime libraries, compiler or CMake prerequisites listed above, then rerun (nothing was installed or modified)"
fi

CUDA_ARCH="${CUDA_ARCH:-}"
if [ -z "$CUDA_ARCH" ]; then
    compute_cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]')"
    case "$compute_cap" in
        [0-9]*.[0-9]*) CUDA_ARCH="$(printf '%s' "$compute_cap" | tr -d '.')" ;;
        *) CUDA_ARCH=86 ;;
    esac
fi
if [ "$CLEAN_BUILD" = "1" ]; then
    echo "setup-native-cuda: removing CUDA build tree $BUILD (source and CPU build untouched)"
    rm -rf "$BUILD"
fi

echo "setup-native-cuda: CMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}-real"

HOST_COMPILER="${CMAKE_CUDA_HOST_COMPILER:-}"
if [ -z "$HOST_COMPILER" ]; then
    for candidate in g++-15 g++ clang++; do
        if command -v "$candidate" >/dev/null 2>&1; then
            HOST_COMPILER="$(command -v "$candidate")"
            break
        fi
    done
fi
if [ -n "$HOST_COMPILER" ]; then
    echo "setup-native-cuda: CUDA host compiler $HOST_COMPILER"
else
    echo "setup-native-cuda: warning: no explicit CUDA host compiler; nvcc may reject an unsupported system GCC" >&2
fi

configure_cuda() {
    if [ -n "$HOST_COMPILER" ]; then
        cmake -S "$SRC" -B "$BUILD" \
            -DCMAKE_BUILD_TYPE=Release \
            -DBUILD_SHARED_LIBS=ON \
            -DGGML_CUDA=ON \
            -DGGML_CPU=ON \
            -DGGML_CPU_REPACK=ON \
            -DGGML_CUDA_FA=ON \
            -DGGML_CUDA_GRAPHS=ON \
            -DGGML_CUDA_NCCL=OFF \
            -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}-real" \
            -DCMAKE_CUDA_HOST_COMPILER="$HOST_COMPILER" \
            -DLLAMA_BUILD_TESTS=OFF \
            -DLLAMA_BUILD_EXAMPLES=OFF \
            -DLLAMA_BUILD_TOOLS=OFF \
            -DLLAMA_BUILD_SERVER=OFF \
            -DLLAMA_BUILD_APP=OFF
    else
        cmake -S "$SRC" -B "$BUILD" \
            -DCMAKE_BUILD_TYPE=Release \
            -DBUILD_SHARED_LIBS=ON \
            -DGGML_CUDA=ON \
            -DGGML_CPU=ON \
            -DGGML_CPU_REPACK=ON \
            -DGGML_CUDA_FA=ON \
            -DGGML_CUDA_GRAPHS=ON \
            -DGGML_CUDA_NCCL=OFF \
            -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}-real" \
            -DLLAMA_BUILD_TESTS=OFF \
            -DLLAMA_BUILD_EXAMPLES=OFF \
            -DLLAMA_BUILD_TOOLS=OFF \
            -DLLAMA_BUILD_SERVER=OFF \
            -DLLAMA_BUILD_APP=OFF
    fi
}

echo "setup-native-cuda: configuring CUDA backend (CPU retained) ..."
configure_cuda
if [ "$MODE" = "configure-only" ]; then
    echo "setup-native-cuda: configured. Run without --configure-only to build."
    exit 0
fi

echo "setup-native-cuda: building ..."
cmake --build "$BUILD" -j "$(nproc)"

echo "setup-native-cuda: artifact verification ..."
set +e
if [ -n "$JSON_OUT" ]; then
    python3 "$CHECKER" verify-artifact --root "$ROOT" --llama-dir "$FORGE_LLAMA_DIR" \
        --build-dir "$BUILD" --json "$JSON_OUT"
else
    python3 "$CHECKER" verify-artifact --root "$ROOT" --llama-dir "$FORGE_LLAMA_DIR" \
        --build-dir "$BUILD"
fi
artifact_rc=$?
set -e
if [ "$artifact_rc" -ne 0 ]; then
    fail "artifact verification failed (exit $artifact_rc); inspect diagnostics above"
fi

echo "setup-native-cuda: dynamic load and runtime initialization verification ..."
set +e
python3 "$CHECKER" verify-load --root "$ROOT" --llama-dir "$FORGE_LLAMA_DIR" \
    --build-dir "$BUILD"
load_rc=$?
set -e
if [ "$load_rc" -ne 0 ]; then
    fail "artifact built but failed dynamic load/runtime verification (exit $load_rc); ensure CUDA runtime libraries (libcudart/libcublas/libcublasLt) and the driver match"
fi

echo "setup-native-cuda: done"
echo "  export FORGE_LLAMA_DIR=$FORGE_LLAMA_DIR"
echo "  export FORGE_LLAMA_BUILD_DIR=$(basename "$BUILD")"
echo "  then rerun the forgeCORE and RAMforge suites"
