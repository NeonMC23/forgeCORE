#!/usr/bin/env sh
# Verify committed fixtures are byte-exact and reproducible.
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
FIXTURE_DIR="$ROOT/crates/forge-core/tests/fixtures/gguf"

echo "==> structural fixture generator byte check"
python3 "$ROOT/scripts/make-structural-fixtures.py" --check

echo "==> model fixture SHA-256 manifest check"
(
    cd "$FIXTURE_DIR"
    sha256sum -c SHA256SUMS
)
