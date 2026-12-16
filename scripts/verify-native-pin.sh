#!/usr/bin/env sh
# Verify the native checkout pin and that the applied diff matches the tracked
# residency/placement patch exactly.
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"

if [ -z "${FORGE_LLAMA_DIR:-}" ]; then
    if [ -d "$ROOT/../native/src" ]; then
        FORGE_LLAMA_DIR="$(CDPATH= cd -- "$ROOT/../native" && pwd)"
    else
        FORGE_LLAMA_DIR="/var/tmp/forge-native"
    fi
fi
SRC="$FORGE_LLAMA_DIR/src"
PATCH="$ROOT/patches/llama-model-residency.patch"
SETUP="$ROOT/scripts/setup-native.sh"

expected_sha="$(sed -n 's/^LLAMA_SHA="\${LLAMA_SHA:-\([0-9a-f]*\)}"/\1/p' "$SETUP")"
expected_tag="$(sed -n 's/^LLAMA_TAG="\${LLAMA_TAG:-\([^}]*\)}"/\1/p' "$SETUP")"

if [ -z "$expected_sha" ]; then
    echo "verify-native-pin: cannot parse LLAMA_SHA from $SETUP" >&2
    exit 1
fi
if [ ! -d "$SRC/.git" ]; then
    echo "verify-native-pin: native source checkout not found at $SRC" >&2
    echo "  run: sh scripts/setup-native.sh" >&2
    exit 1
fi
if [ ! -f "$PATCH" ]; then
    echo "verify-native-pin: tracked patch not found at $PATCH" >&2
    exit 1
fi

actual_sha="$(git -C "$SRC" rev-parse HEAD)"
if [ "$actual_sha" != "$expected_sha" ]; then
    echo "verify-native-pin: SHA mismatch: got $actual_sha, expected $expected_sha" >&2
    exit 1
fi

actual_tag="$(git -C "$SRC" describe --tags --exact-match 2>/dev/null || true)"
if [ -n "$actual_tag" ] && [ -n "$expected_tag" ] && [ "$actual_tag" != "$expected_tag" ]; then
    echo "verify-native-pin: tag mismatch: got $actual_tag, expected $expected_tag" >&2
    exit 1
fi

untracked="$(git -C "$SRC" status --porcelain=v1 --untracked-files=all | grep '^??' || true)"
if [ -n "$untracked" ]; then
    echo "verify-native-pin: unexpected untracked files in native source:" >&2
    echo "$untracked" >&2
    exit 1
fi

tmp_diff="$(mktemp "${TMPDIR:-/tmp}/forge-native-diff.XXXXXX")"
trap 'rm -f "$tmp_diff"' EXIT HUP INT TERM
git -C "$SRC" diff --no-ext-diff --binary > "$tmp_diff"
if ! cmp -s "$tmp_diff" "$PATCH"; then
    echo "verify-native-pin: applied native diff does not match $PATCH" >&2
    echo "  (expected applied diff to be byte-identical to the tracked patch)" >&2
    exit 1
fi

changed="$(git -C "$SRC" diff --name-only | wc -l | tr -d ' ')"
echo "native pin verified: ${expected_tag:-untagged} $actual_sha; applied patch matches ($changed files)"
