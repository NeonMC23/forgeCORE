#!/usr/bin/env sh
# Regenerate the committed deterministic model fixtures.
#
# Requires Python packages `gguf` and `numpy` (install them outside the repo,
# e.g. in a temporary target/venv and expose via PYTHONPATH).
# Structural fixtures are generated separately by
# `scripts/make-structural-fixtures.py` and need no third-party packages.
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
OUT="${1:-$ROOT/crates/forge-core/tests/fixtures/gguf}"

if ! python3 -c 'import gguf, numpy' >/dev/null 2>&1; then
    echo "generate-gguf-fixtures: Python packages 'gguf' and 'numpy' are required" >&2
    echo "  install them in an isolated location outside the repository and set PYTHONPATH" >&2
    echo "  (see docs/VERIFICATION.md)" >&2
    exit 1
fi

mkdir -p "$OUT"
python3 "$ROOT/scripts/make-tiny-gguf.py" "$OUT/tiny-llama.gguf"
python3 "$ROOT/scripts/make-tiny-gguf.py" --tok "$OUT/tiny-tok.gguf"
python3 "$ROOT/scripts/make-tiny-gguf.py" --bpe "$OUT/tiny-bpe.gguf"
python3 "$ROOT/scripts/make-tiny-gguf.py" --dsv4 "$OUT/tiny-dsv4.gguf"
python3 "$ROOT/scripts/make-tiny-gguf.py" --qwen2moe "$OUT/tiny-qwen2moe.gguf"
python3 "$ROOT/scripts/make-tiny-gguf.py" --gptneox "$OUT/tiny-gptneox.gguf"

if [ "$OUT" = "$ROOT/crates/forge-core/tests/fixtures/gguf" ]; then
    (
        cd "$OUT"
        sha256sum tiny-llama.gguf tiny-tok.gguf tiny-bpe.gguf tiny-dsv4.gguf tiny-qwen2moe.gguf tiny-gptneox.gguf > SHA256SUMS
    )
fi
echo "regenerated model fixtures in $OUT"
