#!/usr/bin/env sh
# Verify the native upstream pin and that the applied native tree is exactly the
# result of applying the tracked patch series to the pinned checkout.
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
MANIFEST="$ROOT/patches/native-manifest.json"
SETUP="$ROOT/scripts/setup-native.sh"

if [ -z "${FORGE_LLAMA_DIR:-}" ]; then
    if [ -d "$ROOT/../native/src" ]; then
        FORGE_LLAMA_DIR="$(CDPATH= cd -- "$ROOT/../native" && pwd)"
    else
        FORGE_LLAMA_DIR="/var/tmp/forge-native"
    fi
fi
SRC="$FORGE_LLAMA_DIR/src"

if ! command -v python3 >/dev/null 2>&1; then
    echo "verify-native-pin: python3 not found on PATH" >&2
    exit 1
fi
if [ ! -f "$MANIFEST" ]; then
    echo "verify-native-pin: native manifest not found at $MANIFEST" >&2
    exit 1
fi

expected_sha="$(sed -n 's/^LLAMA_SHA="\${LLAMA_SHA:-\([0-9a-f]*\)}"/\1/p' "$SETUP")"
expected_tag="$(sed -n 's/^LLAMA_TAG="\${LLAMA_TAG:-\([^}]*\)}"/\1/p' "$SETUP")"
if [ -z "$expected_sha" ]; then
    echo "verify-native-pin: cannot parse LLAMA_SHA from $SETUP" >&2
    exit 1
fi

manifest_sha="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["upstream"]["commit"])' "$MANIFEST")"
manifest_tag="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["upstream"].get("tag", ""))' "$MANIFEST")"
if [ "$manifest_sha" != "$expected_sha" ] || [ "$manifest_tag" != "$expected_tag" ]; then
    echo "verify-native-pin: setup pin ${expected_tag:-?} $expected_sha does not match manifest ${manifest_tag:-?} $manifest_sha" >&2
    exit 1
fi

if [ ! -d "$SRC/.git" ]; then
    echo "verify-native-pin: native source checkout not found at $SRC" >&2
    echo "  run: sh scripts/setup-native.sh" >&2
    exit 1
fi

python3 "$ROOT/scripts/native_patches.py" verify-series "$SRC"
actual_sha="$(git -C "$SRC" rev-parse HEAD)"
echo "native pin verified: ${expected_tag:-untagged} $actual_sha; patch series matches manifest"
