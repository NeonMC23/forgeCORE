#!/usr/bin/env sh
# Check relative Markdown links across README and docs/.
set -eu

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"

python3 - "$ROOT" <<'PY'
import pathlib
import re
import sys

root = pathlib.Path(sys.argv[1])
files = [root / "README.md"] + sorted((root / "docs").rglob("*.md"))
link_re = re.compile(r'\[[^\]]*\]\(([^)\s]+)(?:\s+"[^"]*")?\)')
fence_re = re.compile(r"```.*?```", re.S)

checked = 0
missing = []
for path in files:
    text = fence_re.sub("", path.read_text(encoding="utf-8"))
    for target in link_re.findall(text):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        link_path = target.split("#", 1)[0]
        if not link_path:
            continue
        checked += 1
        resolved = (path.parent / link_path).resolve()
        if not resolved.exists():
            missing.append((path.relative_to(root), target))

if missing:
    for source, target in missing:
        print(f"BROKEN LINK: {source}: {target}", file=sys.stderr)
    print(f"documentation link check failed: {len(missing)} missing", file=sys.stderr)
    sys.exit(1)

print(f"documentation links checked: {checked} relative links in {len(files)} files, 0 missing")
PY
