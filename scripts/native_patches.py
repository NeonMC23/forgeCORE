#!/usr/bin/env python3
"""Inspect, apply and verify the tracked native patch series.

The manifest `patches/native-manifest.json` is the machine-readable source of
truth for the pinned upstream revision, ordered patch series, expected patch
hashes and the resulting native source file hashes.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "patches" / "native-manifest.json"
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache"}
SKIP_SUFFIXES = {".pyc", ".pyo"}


def fail(message: str) -> None:
    print(f"native-patches: {message}", file=sys.stderr)
    sys.exit(1)


def load_manifest() -> dict:
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except OSError as error:
        fail(f"cannot read {MANIFEST_PATH}: {error}")
    if manifest.get("schema_version") != 1:
        fail(f"unsupported manifest schema version {manifest.get('schema_version')!r}")
    return manifest


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(src: pathlib.Path, *args: str, cwd: pathlib.Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(cwd or src), *args],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def check_hashes(manifest: dict) -> None:
    series = manifest.get("series")
    if not isinstance(series, list) or not series:
        fail("manifest has no patch series")
    orders = [entry.get("order") for entry in series]
    if orders != list(range(1, len(series) + 1)):
        fail(f"manifest patch order must be 1..N, got {orders}")
    seen: set[str] = set()
    for entry in series:
        rel = entry.get("path")
        if not isinstance(rel, str) or not rel.startswith("patches/"):
            fail(f"invalid patch path {rel!r}")
        if rel in seen:
            fail(f"duplicate patch path {rel}")
        seen.add(rel)
        path = ROOT / rel
        if not path.is_file():
            fail(f"missing patch file {rel}")
        expected = entry.get("sha256")
        actual = sha256_file(path)
        if expected != actual:
            fail(f"patch hash mismatch for {rel}: expected {expected}, got {actual}")


def verify_pin(manifest: dict, src: pathlib.Path) -> None:
    head = git(src, "rev-parse", "HEAD")
    if head.returncode != 0:
        fail(f"native source at {src} is not a readable git checkout: {head.stderr.strip()}")
    commit = manifest["upstream"]["commit"]
    if head.stdout.strip() != commit:
        fail(f"native source HEAD mismatch: got {head.stdout.strip()}, expected {commit}")
    tag = git(src, "describe", "--tags", "--exact-match")
    if tag.returncode == 0:
        expected_tag = manifest["upstream"].get("tag")
        if expected_tag and tag.stdout.strip() != expected_tag:
            fail(f"native source tag mismatch: got {tag.stdout.strip()}, expected {expected_tag}")


def source_state(manifest: dict, src: pathlib.Path) -> tuple[str, str]:
    verify_pin(manifest, src)
    status = git(src, "status", "--porcelain=v1", "--untracked-files=all")
    if status.returncode != 0:
        fail(f"git status failed: {status.stderr.strip()}")
    lines = [line for line in status.stdout.splitlines() if line]
    untracked = [line for line in lines if line.startswith("??")]
    if untracked:
        return "other", "unexpected untracked files: " + ", ".join(line[3:] for line in untracked)
    if not lines:
        return "clean", "pinned checkout is clean"
    modified = sorted(line[3:] for line in lines if line[:2].strip() != "??")
    expected = manifest["applied_state"]
    changed = sorted(expected["changed_files"])
    if modified != changed:
        return "other", f"modified file set differs from manifest: got {modified}, expected {changed}"
    for rel, want in expected["files_sha256"].items():
        path = src / rel
        if not path.is_file():
            return "other", f"expected applied file missing: {rel}"
        got = sha256_file(path)
        if got != want:
            return "other", f"applied file hash mismatch for {rel}: expected {want}, got {got}"
    return "applied", f"all {len(changed)} patched files match manifest hashes"


def patch_paths(manifest: dict) -> list[tuple[str, pathlib.Path]]:
    return [(entry["path"], ROOT / entry["path"]) for entry in manifest["series"]]


def cmd_apply(manifest: dict, src_arg: str) -> int:
    src = pathlib.Path(src_arg).resolve()
    check_hashes(manifest)
    state, reason = source_state(manifest, src)
    if state == "applied":
        print(f"native-patches: patch series already applied ({reason})")
        return 0
    if state != "clean":
        fail(f"cannot apply patch series: {reason}; reset/rebuild the native checkout")
    for rel, path in patch_paths(manifest):
        result = git(src, "apply", "--whitespace=nowarn", str(path))
        if result.returncode != 0:
            fail(f"failed to apply {rel}: {result.stderr.strip()}")
        print(f"native-patches: applied {rel}")
    state, reason = source_state(manifest, src)
    if state != "applied":
        fail(f"patch series applied but verification failed: {reason}")
    print(f"native-patches: {reason}")
    return 0


def cmd_verify_applied(manifest: dict, src_arg: str) -> int:
    check_hashes(manifest)
    src = pathlib.Path(src_arg).resolve()
    state, reason = source_state(manifest, src)
    if state != "applied":
        fail(f"expected fully applied patch series: {reason}")
    print(f"native-patches: applied series verified: {reason}")
    return 0


def compare_trees(expected: pathlib.Path, actual: pathlib.Path) -> list[str]:
    def collect(base: pathlib.Path) -> dict[str, pathlib.Path]:
        result: dict[str, pathlib.Path] = {}
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(base)
            if any(part in SKIP_DIRS for part in rel.parts):
                continue
            if path.suffix in SKIP_SUFFIXES:
                continue
            result[rel.as_posix()] = path
        return result

    left = collect(expected)
    right = collect(actual)
    problems: list[str] = []
    for rel in sorted(set(left) | set(right)):
        if rel not in left:
            problems.append(f"extra file in native source: {rel}")
        elif rel not in right:
            problems.append(f"missing file in native source: {rel}")
        elif sha256_file(left[rel]) != sha256_file(right[rel]):
            problems.append(f"content mismatch: {rel}")
    return problems


def cmd_verify_series(manifest: dict, src_arg: str) -> int:
    check_hashes(manifest)
    src = pathlib.Path(src_arg).resolve()
    verify_pin(manifest, src)
    state, reason = source_state(manifest, src)
    if state != "applied":
        fail(f"native source does not match applied manifest: {reason}")
    with tempfile.TemporaryDirectory(prefix="forge-native-series.") as tmp_name:
        tmp = pathlib.Path(tmp_name)
        archive = subprocess.run(
            ["git", "-C", str(src), "archive", manifest["upstream"]["commit"]],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if archive.returncode != 0:
            fail(f"git archive failed: {archive.stderr.decode(errors='replace').strip()}")
        archive_path = tmp / "upstream.tar"
        archive_path.write_bytes(archive.stdout)
        tree = tmp / "tree"
        tree.mkdir()
        with tarfile.open(archive_path) as tar:
            tar.extractall(tree)
        init = subprocess.run(["git", "init", "-q"], cwd=tree, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if init.returncode != 0:
            fail(f"git init failed for verification tree: {init.stderr.strip()}")
        add = subprocess.run(["git", "add", "-A"], cwd=tree, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if add.returncode != 0:
            fail(f"git add failed for verification tree: {add.stderr.strip()}")
        commit = subprocess.run(
            ["git", "-c", "user.name=forge", "-c", "user.email=forge@local", "commit", "-q", "-m", "upstream"],
            cwd=tree,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if commit.returncode != 0:
            fail(f"git commit failed for verification tree: {commit.stderr.strip()}")
        for rel, path in patch_paths(manifest):
            result = subprocess.run(
                ["git", "apply", "--whitespace=nowarn", str(path)],
                cwd=tree,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            if result.returncode != 0:
                fail(f"series patch {rel} does not apply cleanly to pinned checkout: {result.stderr.strip()}")
        problems = compare_trees(tree, src)
        if problems:
            fail("patched clean checkout differs from native source:\n  " + "\n  ".join(problems[:20]))
    changed = len(manifest["applied_state"]["changed_files"])
    print(
        f"native-patches: verified {len(manifest['series'])} patches apply cleanly to "
        f"{manifest['upstream']['tag']} {manifest['upstream']['commit']} and reproduce "
        f"{changed} changed files"
    )
    return 0


def main() -> int:
    if len(sys.argv) < 2:
        fail("usage: native_patches.py <hash-check|apply|verify-applied|verify-series> [native-src]")
    command = sys.argv[1]
    manifest = load_manifest()
    if command == "hash-check":
        check_hashes(manifest)
        print(f"native-patches: {len(manifest['series'])} patch hashes verified")
        return 0
    if command not in {"apply", "verify-applied", "verify-series"}:
        fail(f"unknown command {command}")
    if len(sys.argv) != 3:
        fail(f"usage: native_patches.py {command} <native-src>")
    if command == "apply":
        return cmd_apply(manifest, sys.argv[2])
    if command == "verify-applied":
        return cmd_verify_applied(manifest, sys.argv[2])
    return cmd_verify_series(manifest, sys.argv[2])


if __name__ == "__main__":
    sys.exit(main())
