#!/usr/bin/env python3
"""Inspect and verify the pinned llama.cpp/ggml CUDA backend pipeline.

Commands:
  inspect        environment, toolchain, driver, source pin, existing artifacts
  verify-artifact  verify an existing libggml-cuda artifact/config/symbols/hash
  verify-load    dynamically load the backend in an isolated subprocess and probe
                 runtime initialization / device registration

The script never installs packages, changes system configuration or modifies the
pinned source. Exit codes distinguish missing prerequisites (2), artifact
discovery/verification failure (3), dynamic load failure (4) and runtime
initialization failure (5); 0 means the requested stage succeeded.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as _dt
import glob
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

SCHEMA_VERSION = 1


def now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_command(argv: list[str], *, env: dict[str, str] | None = None,
                timeout: int = 120, cwd: str | None = None) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            argv,
            env=env,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "argv": argv,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    except FileNotFoundError as error:
        return {"argv": argv, "returncode": None, "stdout": "", "stderr": str(error)}
    except subprocess.TimeoutExpired as error:
        return {"argv": argv, "returncode": None, "stdout": "", "stderr": f"timeout: {error}"}


def first_line(result: dict[str, Any]) -> str:
    text = (result.get("stdout") or result.get("stderr") or "").strip()
    return text.splitlines()[0] if text else ""


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mtime_info(path: pathlib.Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "mtime_unix_secs": int(stat.st_mtime),
        "mtime_utc": _dt.datetime.fromtimestamp(stat.st_mtime, _dt.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "size_bytes": stat.st_size,
    }


VERSION_ARGS = {
    "cmake": ["--version"],
    "ninja": ["--version"],
    "make": ["--version"],
    "nvcc": ["--version"],
    "gcc": ["--version"],
    "g++": ["--version"],
    "clang": ["--version"],
    "clang++": ["--version"],
    "cc": ["--version"],
    "c++": ["--version"],
    "python3": ["--version"],
    "rustc": ["--version"],
    "cargo": ["--version"],
    "git": ["--version"],
    "nm": ["--version"],
    "readelf": ["--version"],
    "ldd": ["--version"],
}


def tool_snapshot() -> dict[str, Any]:
    tools: dict[str, Any] = {}
    for name in sorted(set(VERSION_ARGS) | {"nvidia-smi"}):
        path = shutil.which(name)
        entry: dict[str, Any] = {"path": path, "available": path is not None}
        if path is not None and name in VERSION_ARGS:
            result = run_command([path] + VERSION_ARGS[name], timeout=30)
            entry["version"] = first_line(result)
            if name == "nvcc":
                release = re.search(r"release (\d+\.\d+)", result.get("stdout", ""))
                entry["release"] = release.group(1) if release else None
                entry["version_output"] = result.get("stdout", "").strip().splitlines()[:4]
        tools[name] = entry
    return tools


def driver_probe() -> dict[str, Any]:
    report: dict[str, Any] = {
        "nvidia_smi": None,
        "nvidia_smi_error": None,
        "driver_library": None,
        "driver_library_paths": [],
        "cu_init_status": None,
        "driver_api_available": False,
        "driver_api_version": None,
        "driver_api_version_text": None,
        "device_count": None,
        "driver_api_error": None,
    }
    smi = shutil.which("nvidia-smi")
    if smi:
        result = run_command(
            [
                smi,
                "--query-gpu=name,pci.bus_id,compute_cap,memory.total,memory.free,driver_version",
                "--format=csv,noheader",
            ],
            timeout=30,
        )
        if result["returncode"] == 0:
            gpus = []
            for line in result["stdout"].strip().splitlines():
                parts = [part.strip() for part in line.split(",")]
                if len(parts) == 6:
                    gpus.append(
                        {
                            "name": parts[0],
                            "pci_bus_id": parts[1],
                            "compute_capability": parts[2],
                            "memory_total": parts[3],
                            "memory_free": parts[4],
                            "driver_version": parts[5],
                        }
                    )
            report["nvidia_smi"] = gpus
        else:
            report["nvidia_smi_error"] = (result["stderr"] or result["stdout"]).strip()
    else:
        report["nvidia_smi_error"] = "nvidia-smi not found on PATH"

    for candidate in [
        "/usr/lib/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
    ]:
        if pathlib.Path(candidate).exists():
            report["driver_library_paths"].append(candidate)

    library_name = None
    for name in ["libcuda.so.1", "libcuda.so"]:
        try:
            library = ctypes.CDLL(name)
            library_name = name
            break
        except OSError as error:
            report["driver_api_error"] = str(error)
    report["driver_library"] = library_name
    if library_name is None:
        return report
    try:
        cu_init = library.cuInit
        cu_init.argtypes = [ctypes.c_uint]
        cu_init.restype = ctypes.c_int
        init_rc = int(cu_init(0))
        report["cu_init_status"] = init_rc
        if init_rc != 0:
            report["driver_api_error"] = f"cuInit returned {init_rc}"
            return report
        cu_driver_get_version = library.cuDriverGetVersion
        cu_driver_get_version.argtypes = [ctypes.POINTER(ctypes.c_int)]
        cu_driver_get_version.restype = ctypes.c_int
        version = ctypes.c_int(0)
        version_rc = int(cu_driver_get_version(ctypes.byref(version)))
        if version_rc == 0:
            report["driver_api_version"] = int(version.value)
            report["driver_api_version_text"] = (
                f"{version.value // 1000}.{(version.value % 1000) // 10}"
            )
        cu_device_get_count = library.cuDeviceGetCount
        cu_device_get_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
        cu_device_get_count.restype = ctypes.c_int
        count = ctypes.c_int(0)
        if cu_device_get_count(ctypes.byref(count)) == 0:
            report["device_count"] = int(count.value)
        report["driver_api_available"] = True
    except Exception as error:  # pragma: no cover - platform dependent
        report["driver_api_error"] = f"driver API probe failed: {error}"
    return report


def ldconfig_libraries() -> dict[str, list[str]]:
    result = run_command(["ldconfig", "-p"], timeout=30)
    found: dict[str, list[str]] = {}
    if result["returncode"] != 0:
        return found
    for line in result["stdout"].splitlines():
        match = re.match(r"\s*(\S+)\s+\([^)]*\)\s+=>\s+(\S+)", line)
        if not match:
            continue
        name, path = match.groups()
        if any(key in name for key in ("libcuda", "libcudart", "libcublas")):
            found.setdefault(name, []).append(path)
    return found


def toolkit_probe(tools: dict[str, Any], ldconfig: dict[str, list[str]]) -> dict[str, Any]:
    env = {
        key: os.environ.get(key)
        for key in ("CUDA_HOME", "CUDA_PATH", "CUDA_ROOT", "CUDA_VISIBLE_DEVICES")
        if key in os.environ
    }
    candidates: list[pathlib.Path] = []
    for key in ("CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"):
        value = os.environ.get(key)
        if value:
            candidates.append(pathlib.Path(value))
    candidates += sorted(pathlib.Path(p) for p in glob.glob("/usr/local/cuda*"))
    candidates += sorted(pathlib.Path(p) for p in glob.glob("/opt/cuda*"))

    nvcc_path = tools.get("nvcc", {}).get("path")
    if nvcc_path:
        candidates.append(pathlib.Path(nvcc_path).resolve().parent.parent)

    unique_candidates: list[str] = []
    for candidate in candidates:
        text = str(candidate)
        if text not in unique_candidates:
            unique_candidates.append(text)

    headers: dict[str, list[str]] = {"cuda_runtime.h": [], "cuda.h": []}
    header_search = [pathlib.Path(p) for p in unique_candidates]
    header_search += [pathlib.Path("/usr/include"), pathlib.Path("/usr/local/include")]
    for directory in header_search:
        for header in headers:
            candidate = directory / "include" / header
            if candidate.is_file():
                headers[header].append(str(candidate))
            direct = directory / header
            if direct.is_file():
                headers[header].append(str(direct))
    for header in headers:
        headers[header] = sorted(set(headers[header]))

    lib_dirs: list[pathlib.Path] = []
    for root in unique_candidates:
        root_path = pathlib.Path(root)
        lib_dirs += [root_path / "lib64", root_path / "lib"]
    lib_dirs += [
        pathlib.Path("/usr/lib64"),
        pathlib.Path("/usr/lib"),
        pathlib.Path("/usr/local/lib64"),
        pathlib.Path("/usr/local/lib"),
        pathlib.Path("/lib/x86_64-linux-gnu"),
        pathlib.Path("/usr/lib/x86_64-linux-gnu"),
    ]
    libraries: dict[str, list[str]] = {
        "libcudart": [],
        "libcublas": [],
        "libcublasLt": [],
        "libcuda": [],
    }
    for directory in lib_dirs:
        if not directory.is_dir():
            continue
        for prefix in ("libcudart", "libcublas", "libcublasLt", "libcuda"):
            for candidate in sorted(directory.glob(prefix + ".so*")):
                text = str(candidate)
                if text not in libraries[prefix]:
                    libraries[prefix].append(text)
    for name, paths in ldconfig.items():
        if name.startswith("libcudart") and name not in (
            "libcudart.so",
            "libcudart.so.13",
        ):
            libraries["libcudart"] = sorted(set(libraries["libcudart"] + paths))
        elif name.startswith("libcublasLt"):
            libraries["libcublasLt"] = sorted(set(libraries["libcublasLt"] + paths))
        elif name.startswith("libcublas"):
            libraries["libcublas"] = sorted(set(libraries["libcublas"] + paths))
        elif name.startswith("libcuda.so"):
            libraries["libcuda"] = sorted(set(libraries["libcuda"] + paths))

    missing = []
    for prefix, label in [
        ("libcudart", "libcudart"),
        ("libcublas", "libcublas"),
        ("libcublasLt", "libcublasLt"),
    ]:
        if not libraries[prefix]:
            missing.append(f"{label} runtime/shared library not found on loader path or toolkit dirs")
    for header in ("cuda_runtime.h", "cuda.h"):
        if not headers[header]:
            missing.append(f"CUDA toolkit header {header} not found")

    nvcc = tools.get("nvcc", {})
    return {
        "environment": env,
        "candidate_roots": unique_candidates,
        "nvcc_path": nvcc.get("path"),
        "nvcc_release": nvcc.get("release"),
        "headers": headers,
        "libraries": libraries,
        "missing": missing,
    }


def source_probe(root: pathlib.Path, llama_dir: pathlib.Path) -> dict[str, Any]:
    manifest_path = root / "patches" / "native-manifest.json"
    report: dict[str, Any] = {
        "root": str(root),
        "llama_dir": str(llama_dir),
        "src": str(llama_dir / "src"),
        "src_present": (llama_dir / "src" / ".git").is_dir(),
        "manifest_expected_commit": None,
        "src_head": None,
        "native_patch_hash_check": None,
        "native_patch_verify_applied": None,
        "status": "unavailable",
    }
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text())
            report["manifest_expected_commit"] = manifest.get("upstream", {}).get("commit")
            report["manifest_patch_count"] = len(manifest.get("series", []))
        except Exception as error:
            report["manifest_error"] = str(error)
    if report["src_present"]:
        result = run_command(["git", "-C", str(llama_dir / "src"), "rev-parse", "HEAD"], timeout=30)
        if result["returncode"] == 0:
            report["src_head"] = result["stdout"].strip()
    script = root / "scripts" / "native_patches.py"
    if script.is_file():
        result = run_command([sys.executable, str(script), "hash-check"], timeout=60)
        report["native_patch_hash_check"] = {
            "returncode": result["returncode"],
            "output": (result["stdout"] + result["stderr"]).strip(),
        }
        if report["src_present"]:
            result = run_command(
                [sys.executable, str(script), "verify-applied", str(llama_dir / "src")],
                timeout=120,
            )
            report["native_patch_verify_applied"] = {
                "returncode": result["returncode"],
                "output": (result["stdout"] + result["stderr"]).strip()[-2000:],
            }
    pin_ok = (
        report["src_present"]
        and report["src_head"] is not None
        and report["manifest_expected_commit"] is not None
        and report["src_head"] == report["manifest_expected_commit"]
        and report["native_patch_hash_check"] is not None
        and report["native_patch_hash_check"]["returncode"] == 0
        and report["native_patch_verify_applied"] is not None
        and report["native_patch_verify_applied"]["returncode"] == 0
    )
    report["status"] = "ok" if pin_ok else "failed"
    return report


def parse_readelf_needed(artifact: pathlib.Path) -> list[str]:
    readelf = shutil.which("readelf")
    if not readelf:
        return []
    result = run_command([readelf, "-d", str(artifact)], timeout=60)
    needed: list[str] = []
    for line in result["stdout"].splitlines():
        if "(NEEDED)" in line:
            match = re.search(r"Shared library: \[([^\]]+)\]", line)
            if match:
                needed.append(match.group(1))
    return sorted(set(needed))


def ldd_missing(artifact: pathlib.Path, lib_dir: pathlib.Path | None) -> tuple[list[str], list[str], str]:
    ldd = shutil.which("ldd")
    if not ldd:
        return [], [], "ldd not found on PATH"
    env = os.environ.copy()
    if lib_dir is not None:
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = str(lib_dir) + ((":" + existing) if existing else "")
    result = run_command([ldd, str(artifact)], env=env, timeout=60)
    missing: list[str] = []
    found: list[str] = []
    for line in result["stdout"].splitlines():
        line = line.strip()
        if "not found" in line:
            missing.append(line.split()[0])
        elif "=>" in line:
            found.append(line)
    return sorted(set(missing)), sorted(set(found)), (result["stderr"] or "").strip()


def parse_symbols(artifact: pathlib.Path) -> dict[str, Any]:
    nm = shutil.which("nm")
    required = [
        "ggml_backend_cuda_reg",
        "ggml_backend_cuda_init",
        "ggml_backend_cuda_buffer_type",
        "ggml_backend_cuda_host_buffer_type",
        "ggml_backend_cuda_buffer_from_device_ptr",
        "ggml_backend_cuda_buffer_from_expert_ptrs",
        "ggml_backend_cuda_buffer_get_expert_ptr",
        "ggml_backend_cuda_paged_kv_store",
        "ggml_backend_cuda_paged_kv_attn",
        "ggml_cuda_paged_kv_store",
        "ggml_cuda_paged_kv_attn",
        "ggml_backend_cuda_record_event",
        "ggml_backend_cuda_stream_wait_event",
        "ggml_backend_is_cuda",
        "ggml_backend_cuda_get_device_count",
    ]
    if not nm:
        return {"available": False, "error": "nm not found on PATH", "required": required,
                "present": {}, "all_present": False}
    result = run_command([nm, "-D", "--defined-only", str(artifact)], timeout=60)
    defined = set()
    for line in result["stdout"].splitlines():
        parts = line.split()
        if parts:
            defined.add(parts[-1])
    present = {name: name in defined for name in required}
    return {
        "available": True,
        "returncode": result["returncode"],
        "error": (result["stderr"] or "").strip(),
        "required": required,
        "present": present,
        "all_present": all(present.values()),
        "export_count": len(defined),
    }


def parse_cmake_cache(build_dir: pathlib.Path) -> dict[str, Any]:
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        return {"present": False, "path": str(cache)}
    chosen: dict[str, str] = {}
    keys = {
        "CMAKE_BUILD_TYPE",
        "CMAKE_CUDA_ARCHITECTURES",
        "CMAKE_CUDA_COMPILER",
        "CMAKE_CUDA_HOST_COMPILER",
        "CMAKE_CXX_COMPILER",
        "GGML_CUDA",
        "GGML_CPU",
        "GGML_CPU_REPACK",
        "GGML_CUDA_FA",
        "GGML_CUDA_GRAPHS",
        "GGML_CUDA_NCCL",
        "GGML_CUDA_NO_PEER_COPY",
        "GGML_CUDA_NO_VMM",
        "GGML_BACKEND_DL",
        "BUILD_SHARED_LIBS",
        "CUDAToolkit_VERSION",
        "CUDAToolkit_BIN_DIR",
        "CUDA_CUDART",
        "CUDA_cublas_LIBRARY",
        "CUDA_cublasLt_LIBRARY",
    }
    for line in cache.read_text(errors="replace").splitlines():
        if line.startswith(("#", "//")) or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.split(":", 1)[0]
        if key in keys:
            chosen[key] = value
    cuda_version = None
    for cmake_file in sorted((build_dir / "CMakeFiles").glob("*/CMakeCUDACompiler.cmake")):
        text = cmake_file.read_text(errors="replace")
        match = re.search(r'set\(CMAKE_CUDA_COMPILER_VERSION "([^"]+)"\)', text)
        if match:
            cuda_version = match.group(1)
            break
    return {
        "present": True,
        "path": str(cache),
        "values": chosen,
        "cuda_compiler_version": cuda_version,
    }


def discover_artifacts(build_dir: pathlib.Path) -> list[pathlib.Path]:
    bin_dir = build_dir / "bin"
    candidates: list[pathlib.Path] = []
    if bin_dir.is_dir():
        candidates += sorted(p for p in bin_dir.glob("libggml-cuda.so*") if p.exists())
    candidates += sorted(
        p for p in build_dir.glob("**/libggml-cuda.so*") if p.is_file() and p not in candidates
    )
    unique: list[pathlib.Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        real = str(candidate.resolve()) if candidate.exists() else str(candidate)
        if real in seen:
            continue
        seen.add(real)
        unique.append(candidate)
    return unique


def inspect_artifact(path: pathlib.Path, build_dir: pathlib.Path) -> dict[str, Any]:
    resolved = path.resolve()
    info: dict[str, Any] = {
        "path": str(path),
        "is_symlink": path.is_symlink(),
        "real_path": str(resolved),
        "present": resolved.is_file(),
    }
    if not resolved.is_file():
        return info
    info.update(mtime_info(resolved))
    info["sha256"] = sha256_file(resolved)
    info["needed"] = parse_readelf_needed(resolved)
    missing, found, ldd_err = ldd_missing(resolved, build_dir / "bin")
    info["missing_runtime_libraries"] = missing
    info["ldd_found_count"] = len(found)
    info["ldd_error"] = ldd_err
    info["link_dependencies_complete"] = not missing
    return info


def artifact_verification(root: pathlib.Path, llama_dir: pathlib.Path, build_dir: pathlib.Path,
                          expected_sha256: str | None) -> dict[str, Any]:
    artifacts = discover_artifacts(build_dir)
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "command": "verify-artifact",
        "timestamp_utc": now_utc(),
        "build_dir": str(build_dir),
        "artifact_discovery": {
            "status": "found" if artifacts else "artifact_missing",
            "candidates": [inspect_artifact(path, build_dir) for path in artifacts],
        },
        "config": parse_cmake_cache(build_dir),
        "source_pin": source_probe(root, llama_dir),
        "checks": {},
    }
    if not artifacts:
        report["status"] = "artifact_missing"
        report["stage"] = "artifact_discovery"
        report["detail"] = (
            f"no libggml-cuda.so* artifact found under {build_dir}; build the CUDA backend first"
        )
        report["exit_code"] = 3
        return report
    preferred = build_dir / "bin" / "libggml-cuda.so"
    artifact_path = preferred if preferred.exists() else artifacts[0]
    artifact = inspect_artifact(artifact_path, build_dir)
    report["artifact"] = artifact
    if not artifact.get("present"):
        report["status"] = "artifact_missing"
        report["stage"] = "artifact_discovery"
        report["exit_code"] = 3
        return report

    config_values = report["config"].get("values", {})
    symbols = parse_symbols(pathlib.Path(artifact["real_path"]))
    report["symbols"] = symbols

    config_cuda = config_values.get("GGML_CUDA", "").upper() == "ON"
    symbols_present = bool(symbols.get("all_present"))
    expected_matches = True
    if expected_sha256:
        expected_matches = artifact["sha256"].lower() == expected_sha256.lower()
    checks = {
        "artifact_present": True,
        "config_present": bool(report["config"].get("present")),
        "config_cuda_enabled": config_cuda,
        "symbols_present": symbols_present,
        "expected_sha256_matches": expected_matches,
        "source_pin_verified": report["source_pin"].get("status") == "ok",
        "link_dependencies_complete": bool(artifact.get("link_dependencies_complete")),
    }
    report["checks"] = checks
    report["missing_runtime_libraries"] = artifact.get("missing_runtime_libraries", [])

    # Staleness: compare artifact/build binary mtimes with the newest source file.
    newest_source: tuple[float, str] | None = None
    src_root = llama_dir / "src"
    if src_root.is_dir():
        for relative in ("src", "include", "ggml/src", "ggml/include", "common"):
            base = src_root / relative
            if not base.exists():
                continue
            for path in base.rglob("*"):
                if path.is_file() and path.suffix in {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp"}:
                    mtime = path.stat().st_mtime
                    if newest_source is None or mtime > newest_source[0]:
                        newest_source = (mtime, str(path))
    artifact_mtime = float(artifact["mtime_unix_secs"])
    staleness = {
        "artifact_mtime_unix_secs": int(artifact_mtime),
        "newest_source_path": newest_source[1] if newest_source else None,
        "newest_source_mtime_unix_secs": int(newest_source[0]) if newest_source else None,
        "artifact_older_than_newest_source": bool(newest_source and artifact_mtime < newest_source[0]),
        "build_libraries": [],
    }
    bin_dir = build_dir / "bin"
    if bin_dir.is_dir():
        for name in ("libggml-cuda.so", "libggml.so", "libllama.so"):
            candidate = bin_dir / name
            if candidate.exists():
                real = candidate.resolve()
                stat = real.stat()
                staleness["build_libraries"].append(
                    {
                        "name": name,
                        "real_path": str(real),
                        "mtime_unix_secs": int(stat.st_mtime),
                        "older_than_newest_source": bool(newest_source and stat.st_mtime < newest_source[0]),
                    }
                )
    report["staleness"] = staleness

    stage_ok = config_cuda and symbols_present and expected_matches
    report["status"] = "ok" if stage_ok else "failed"
    report["stage"] = "artifact_verification"
    report["exit_code"] = 0 if stage_ok else 3
    if not config_cuda:
        report["detail"] = "CMake cache does not record GGML_CUDA=ON"
    elif not symbols_present:
        report["detail"] = "required ggml CUDA backend export symbols are missing"
    elif not expected_matches:
        report["detail"] = "artifact sha256 does not match --expected-sha256"
    elif artifact.get("missing_runtime_libraries"):
        report["detail"] = (
            "artifact structure/symbols verified, but dynamic load dependencies are missing: "
            + ", ".join(artifact["missing_runtime_libraries"])
        )
    else:
        report["detail"] = "artifact structure, symbols, config and load dependencies verified"
    return report


LOAD_PROBE_CODE = r"""
import ctypes, json, os, re, sys
artifact = sys.argv[1]
bin_dir = sys.argv[2]
out_path = sys.argv[3]
report = {"stage": "start", "loaded": False, "error": None, "missing_libraries": [], "backend_devices": []}
try:
    libggml_path = os.path.join(bin_dir, "libggml.so")
    load_target = libggml_path if os.path.isfile(libggml_path) else artifact
    report["load_target"] = load_target
    try:
        lib = ctypes.CDLL(load_target, mode=ctypes.RTLD_GLOBAL)
    except OSError as error:
        message = str(error)
        report["stage"] = "dynamic_load"
        report["error"] = message
        report["missing_libraries"] = sorted(set(re.findall(r"([A-Za-z0-9_.+-]+\.so(?:\.[0-9]+)*): cannot open shared object file", message)))
        print(json.dumps(report))
        open(out_path, "w").write(json.dumps(report))
        sys.exit(0)
    report["stage"] = "dynamic_load_ok"
    report["loaded"] = True
    # Load the CUDA artifact dynamically when it exposes the backend-DL entry
    # point and the generic registry provides ggml_backend_load.
    try:
        artifact_lib = ctypes.CDLL(artifact, mode=ctypes.RTLD_GLOBAL)
        if hasattr(artifact_lib, "ggml_backend_init") and hasattr(lib, "ggml_backend_load"):
            load_backend = lib.ggml_backend_load
            load_backend.argtypes = [ctypes.c_char_p]
            load_backend.restype = ctypes.c_void_p
            loaded_reg = load_backend(artifact.encode("utf-8"))
            report["explicit_backend_load"] = bool(loaded_reg)
        else:
            report["explicit_backend_load"] = False
            report["explicit_backend_load_note"] = (
                "artifact is statically linked or lacks ggml_backend_init; using registry load_all"
            )
    except OSError as error:
        report["explicit_backend_load_error"] = str(error)
    # Resolve generic registry functions from the loaded libggml / process.
    try:
        load_all = lib.ggml_backend_load_all
        load_all.argtypes = []
        load_all.restype = None
        load_all()
        dev_count = lib.ggml_backend_dev_count
        dev_count.argtypes = []
        dev_count.restype = ctypes.c_size_t
        count = int(dev_count())
        report["stage"] = "runtime_probe"
        report["ggml_device_count"] = count
        for index in range(count):
            dev_get = lib.ggml_backend_dev_get
            dev_get.argtypes = [ctypes.c_size_t]
            dev_get.restype = ctypes.c_void_p
            dev = dev_get(index)
            if not dev:
                continue
            dev_name = lib.ggml_backend_dev_name
            dev_name.argtypes = [ctypes.c_void_p]
            dev_name.restype = ctypes.c_char_p
            dev_desc = lib.ggml_backend_dev_description
            dev_desc.argtypes = [ctypes.c_void_p]
            dev_desc.restype = ctypes.c_char_p
            dev_type = lib.ggml_backend_dev_type
            dev_type.argtypes = [ctypes.c_void_p]
            dev_type.restype = ctypes.c_int
            name = (dev_name(dev) or b"").decode("utf-8", "replace")
            desc = (dev_desc(dev) or b"").decode("utf-8", "replace")
            report["backend_devices"].append({"index": index, "name": name, "description": desc, "device_type": int(dev_type(dev))})
        cuda_devices = [d for d in report["backend_devices"] if d["name"].upper().startswith("CUDA")]
        report["cuda_device_count"] = len(cuda_devices)
        if cuda_devices:
            report["stage"] = "runtime_ok"
        else:
            report["stage"] = "runtime_probe_failed"
            report["error"] = "library loaded but no CUDA device was registered by ggml_backend_load_all"
    except Exception as error:
        report["stage"] = "runtime_probe_failed"
        report["error"] = f"{type(error).__name__}: {error}"
except Exception as error:
    report["stage"] = "probe_error"
    report["error"] = f"{type(error).__name__}: {error}"
print(json.dumps(report))
open(out_path, "w").write(json.dumps(report))
"""


def load_verification(root: pathlib.Path, llama_dir: pathlib.Path, build_dir: pathlib.Path,
                      artifact_path: pathlib.Path | None) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "command": "verify-load",
        "timestamp_utc": now_utc(),
        "build_dir": str(build_dir),
        "stage": "artifact_discovery",
        "status": "failed",
        "exit_code": 4,
    }
    artifacts = [artifact_path] if artifact_path else discover_artifacts(build_dir)
    artifacts = [path for path in artifacts if path and path.exists()]
    if not artifacts:
        report["detail"] = f"no libggml-cuda.so* artifact found under {build_dir}"
        report["artifact_discovery"] = {"status": "artifact_missing"}
        report["exit_code"] = 3
        return report
    preferred = build_dir / "bin" / "libggml-cuda.so"
    artifact = preferred if preferred.exists() else artifacts[0]
    report["artifact"] = inspect_artifact(artifact, build_dir)
    report["artifact_discovery"] = {"status": "found", "path": str(artifact)}

    with tempfile.TemporaryDirectory(prefix="forge-cuda-load-") as temp:
        out_path = pathlib.Path(temp) / "probe.json"
        env = os.environ.copy()
        bin_dir = str((build_dir / "bin").resolve())
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = bin_dir + ((":" + existing) if existing else "")
        result = run_command(
            [
                sys.executable,
                "-c",
                LOAD_PROBE_CODE,
                str(artifact),
                bin_dir,
                str(out_path),
            ],
            env=env,
            timeout=120,
        )
        probe: dict[str, Any] = {}
        if out_path.is_file():
            try:
                probe = json.loads(out_path.read_text())
            except Exception:
                probe = {}
        report["probe_process"] = {
            "returncode": result["returncode"],
            "stdout": result["stdout"][-4000:],
            "stderr": result["stderr"][-4000:],
        }
        report["probe"] = probe
        report["missing_runtime_libraries"] = probe.get(
            "missing_libraries", report["artifact"].get("missing_runtime_libraries", [])
        )
        report["stage"] = probe.get("stage", "probe_error")
        if probe.get("stage") == "dynamic_load_ok":
            report["stage"] = "runtime_probe_failed"
            report["detail"] = "dynamic library loaded but ggml registry probe did not run"
            report["exit_code"] = 5
        elif probe.get("stage") == "dynamic_load":
            report["status"] = "load_failed"
            report["stage"] = "dynamic_load"
            report["detail"] = probe.get("error", "dynamic load failed")
            report["exit_code"] = 4
        elif probe.get("stage") in ("runtime_ok", "runtime_probe", "runtime_probe_failed"):
            report["runtime_initialization"] = {
                "status": "ok" if probe.get("stage") == "runtime_ok" else "failed",
                "stage": probe.get("stage"),
                "error": probe.get("error"),
                "backend_devices": probe.get("backend_devices", []),
                "cuda_device_count": probe.get("cuda_device_count", 0),
            }
            if probe.get("stage") == "runtime_ok":
                report["status"] = "ok"
                report["stage"] = "runtime_initialization"
                report["detail"] = (
                    f"loaded ggml backend registry with {probe.get('cuda_device_count', 0)} CUDA device(s)"
                )
                report["exit_code"] = 0
            else:
                report["status"] = "runtime_initialization_failed"
                report["stage"] = "runtime_initialization"
                report["detail"] = probe.get("error", "runtime initialization failed")
                report["exit_code"] = 5
        else:
            report["status"] = "load_failed"
            report["stage"] = probe.get("stage", "probe_error")
            report["detail"] = probe.get("error", "load probe failed")
            report["exit_code"] = 4
    report["source_pin"] = source_probe(root, llama_dir)
    return report


def environment_inspection(root: pathlib.Path, llama_dir: pathlib.Path, build_dir: pathlib.Path) -> dict[str, Any]:
    tools = tool_snapshot()
    driver = driver_probe()
    ldconfig = ldconfig_libraries()
    toolkit = toolkit_probe(tools, ldconfig)
    source = source_probe(root, llama_dir)
    artifacts = discover_artifacts(build_dir)
    artifact_reports = [inspect_artifact(path, build_dir) for path in artifacts]

    missing: list[str] = []
    if not driver.get("driver_api_available"):
        missing.append(
            f"CUDA driver API not usable ({driver.get('driver_api_error') or 'libcuda unavailable'})"
        )
    if source.get("status") != "ok":
        missing.append("pinned native source/patch verification failed")
    if not tools.get("cmake", {}).get("available"):
        missing.append("cmake not found on PATH (required to configure/build the native CUDA backend)")
    if not tools.get("nvcc", {}).get("available"):
        missing.append("nvcc not found on PATH (CUDA development toolkit is required to compile the backend)")
    cxx = tools.get("g++", {}).get("available") or tools.get("c++", {}).get("available") or tools.get("clang++", {}).get("available")
    if not cxx:
        missing.append("no C++ compiler (g++/c++/clang++) found on PATH")
    if not (tools.get("make", {}).get("available") or tools.get("ninja", {}).get("available")):
        missing.append("no build tool (make or ninja) found on PATH")
    missing += toolkit.get("missing", [])
    for item in toolkit.get("missing", []):
        if "runtime/shared library" in item:
            pass

    # Ensure every item is unique and actionable.
    deduped_missing = []
    for item in missing:
        if item not in deduped_missing:
            deduped_missing.append(item)
    ready = not deduped_missing

    report = {
        "schema_version": SCHEMA_VERSION,
        "command": "inspect",
        "timestamp_utc": now_utc(),
        "environment": {
            key: value
            for key, value in sorted(os.environ.items())
            if any(token in key for token in ("CUDA", "FORGE", "GGML", "LD_LIBRARY_PATH", "PATH"))
        },
        "tools": tools,
        "driver": driver,
        "toolkit": toolkit,
        "source_pin": source,
        "existing_build_dir": {
            "path": str(build_dir),
            "exists": build_dir.exists(),
            "artifacts": artifact_reports,
        },
        "prerequisites": {
            "ready_to_configure": ready,
            "ready_to_build": ready,
            "missing": deduped_missing,
            "existing_artifact_load_dependencies_complete": bool(
                artifact_reports and artifact_reports[0].get("link_dependencies_complete")
            ),
        },
        "status": "ready" if ready else "blocked",
    }
    if ready:
        report["suggested_command"] = "sh scripts/setup-native-cuda.sh"
    else:
        report["blocker_summary"] = (
            "CUDA native backend build/load prerequisites are incomplete; install the CUDA toolkit "
            "(nvcc, headers, libcudart/libcublas/libcublasLt) and CMake, then rerun this inspection. "
            "No files were installed or changed by this probe."
        )
    return report


def runtime_smoke(root: pathlib.Path, llama_dir: pathlib.Path, build_dir: pathlib.Path) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "command": "runtime-smoke",
        "timestamp_utc": now_utc(),
        "status": "failed",
        "stage": "prerequisite_check",
        "exit_code": 2,
    }
    tools = tool_snapshot()
    driver = driver_probe()
    report["driver"] = {
        "driver_api_available": driver.get("driver_api_available"),
        "driver_api_version": driver.get("driver_api_version"),
        "nvidia_smi": driver.get("nvidia_smi"),
    }
    nvcc_path = tools.get("nvcc", {}).get("path")
    if not nvcc_path:
        report["detail"] = "nvcc not found on PATH; CUDA toolkit is required for runtime smoke"
        return report
    source = root / "scripts" / "cuda_runtime_smoke.cu"
    report["source"] = str(source)
    if not source.is_file():
        report["detail"] = f"smoke source not found: {source}"
        return report
    toolkit_roots: list[pathlib.Path] = []
    for key in ("CUDA_HOME", "CUDA_PATH", "CUDA_ROOT", "CUDAToolkit_ROOT"):
        value = os.environ.get(key)
        if value:
            toolkit_roots.append(pathlib.Path(value))
    toolkit_roots.append(pathlib.Path(nvcc_path).resolve().parent.parent)
    lib_dirs: list[str] = []
    for toolkit_root in toolkit_roots:
        for subdir in ("lib64", "lib", "targets/x86_64-linux/lib"):
            candidate = toolkit_root / subdir
            if candidate.is_dir() and str(candidate.resolve()) not in lib_dirs:
                lib_dirs.append(str(candidate.resolve()))
    report["toolkit_lib_dirs"] = lib_dirs
    host_compiler = os.environ.get("NVCC_CCBIN") or os.environ.get("CMAKE_CUDA_HOST_COMPILER")
    if not host_compiler:
        for candidate in ("g++-15", "g++", "clang++"):
            found = shutil.which(candidate)
            if found:
                host_compiler = found
                break
    if not host_compiler:
        report["detail"] = "no host C++ compiler found for nvcc -ccbin"
        return report
    report["host_compiler"] = host_compiler

    with tempfile.TemporaryDirectory(prefix="forge-cuda-smoke-") as temp:
        binary = pathlib.Path(temp) / "cuda_runtime_smoke"
        compile_cmd = [
            nvcc_path,
            "-ccbin",
            host_compiler,
            "-O2",
            str(source),
            "-o",
            str(binary),
        ]
        for lib_dir in lib_dirs:
            compile_cmd += ["-L", lib_dir]
        compile_cmd += ["-lcudart"]
        compile_result = run_command(compile_cmd, env=os.environ.copy(), timeout=300)
        report["compile"] = {
            "command": compile_cmd,
            "returncode": compile_result["returncode"],
            "stdout": compile_result["stdout"][-2000:],
            "stderr": compile_result["stderr"][-4000:],
        }
        if compile_result["returncode"] != 0 or not binary.exists():
            report["stage"] = "compile"
            report["detail"] = "nvcc failed to compile CUDA runtime smoke program"
            report["exit_code"] = 4
            return report
        report["stage"] = "runtime_execution"
        env = os.environ.copy()
        existing = env.get("LD_LIBRARY_PATH", "")
        prefix = ":".join(lib_dirs)
        env["LD_LIBRARY_PATH"] = prefix + ((":" + existing) if existing else "")
        run_result = run_command([str(binary)], env=env, timeout=120)
        report["run"] = {
            "command": [str(binary)],
            "returncode": run_result["returncode"],
            "stdout": run_result["stdout"][-4000:],
            "stderr": run_result["stderr"][-4000:],
        }
        parsed: dict[str, str] = {}
        for line in run_result["stdout"].splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                parsed[key.strip()] = value.strip()
        report["measurements"] = parsed
    if run_result["returncode"] != 0 or parsed.get("allocation_transfer_sync_ok") != "true":
        report["stage"] = "runtime_execution"
        report["detail"] = "CUDA runtime smoke execution failed or transfer verification failed"
        report["exit_code"] = 4
        return report
    report["status"] = "ok"
    report["stage"] = "complete"
    report["detail"] = "CUDA Runtime API compiled and executed a real allocation/transfer/synchronization probe"
    report["exit_code"] = 0
    return report


def human_summary(mode: str, report: dict[str, Any]) -> None:
    print(f"cuda-backend {mode}: status={report.get('status')} stage={report.get('stage', mode)}")
    if "prerequisites" in report:
        prerequisites = report["prerequisites"]
        print(f"  ready_to_build={prerequisites.get('ready_to_build')}")
        for item in prerequisites.get("missing", []):
            print(f"  MISSING: {item}")
        driver = report.get("driver", {})
        gpus = driver.get("nvidia_smi") or []
        print(
            "  driver_api_available={} version={} devices={} gpu_count={}".format(
                driver.get("driver_api_available"),
                driver.get("driver_api_version_text"),
                driver.get("device_count"),
                len(gpus),
            )
        )
        for gpu in gpus:
            print(
                "  GPU: {} pci={} cc={} vram={} driver={}".format(
                    gpu.get("name"),
                    gpu.get("pci_bus_id"),
                    gpu.get("compute_capability"),
                    gpu.get("memory_total"),
                    gpu.get("driver_version"),
                )
            )
        artifacts = report.get("existing_build_dir", {}).get("artifacts", [])
        if artifacts:
            artifact = artifacts[0]
            print(
                "  existing_artifact: {} sha256={} missing_libs={}".format(
                    artifact.get("real_path"),
                    artifact.get("sha256"),
                    artifact.get("missing_runtime_libraries"),
                )
            )
    if "artifact" in report:
        artifact = report["artifact"]
        print(
            "  artifact: {} sha256={} missing_libs={}".format(
                artifact.get("real_path"),
                artifact.get("sha256"),
                artifact.get("missing_runtime_libraries"),
            )
        )
        if report.get("detail"):
            print(f"  detail: {report['detail']}")
    if "measurements" in report:
        print(f"  measurements={report['measurements']}")
        if report.get("detail"):
            print(f"  detail: {report['detail']}")
    if "probe" in report:
        probe = report["probe"]
        print(f"  probe_stage={probe.get('stage')} error={probe.get('error')}")
        if report.get("missing_runtime_libraries"):
            print(f"  missing_libraries={report['missing_runtime_libraries']}")
        if probe.get("backend_devices"):
            print(f"  backend_devices={probe['backend_devices']}")


def write_json(path: str | None, report: dict[str, Any]) -> None:
    if not path:
        return
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["inspect", "verify-artifact", "verify-load", "runtime-smoke"])
    parser.add_argument("--root", default=str(pathlib.Path(__file__).resolve().parent.parent))
    parser.add_argument("--llama-dir", default=os.environ.get("FORGE_LLAMA_DIR", "/var/tmp/forge-native"))
    parser.add_argument("--build-dir", default=None)
    parser.add_argument("--build-subdir", default=os.environ.get("FORGE_LLAMA_BUILD_DIR", "build-cuda"))
    parser.add_argument("--artifact", default=None)
    parser.add_argument("--json", default=None)
    parser.add_argument("--expected-sha256", default=None)
    parser.add_argument("--require-ready", action="store_true")
    args = parser.parse_args()

    root = pathlib.Path(args.root).resolve()
    llama_dir = pathlib.Path(args.llama_dir).resolve()
    if args.build_dir:
        build_dir = pathlib.Path(args.build_dir).resolve()
    else:
        build_dir = (llama_dir / args.build_subdir).resolve()

    if args.command == "inspect":
        report = environment_inspection(root, llama_dir, build_dir)
        human_summary("inspect", report)
        write_json(args.json, report)
        if args.require_ready and report["status"] != "ready":
            return 2
        return 0
    if args.command == "verify-artifact":
        report = artifact_verification(root, llama_dir, build_dir, args.expected_sha256)
        human_summary("verify-artifact", report)
        write_json(args.json, report)
        return int(report.get("exit_code", 0))
    if args.command == "verify-load":
        artifact_path = pathlib.Path(args.artifact).resolve() if args.artifact else None
        report = load_verification(root, llama_dir, build_dir, artifact_path)
        human_summary("verify-load", report)
        write_json(args.json, report)
        return int(report.get("exit_code", 0))
    if args.command == "runtime-smoke":
        report = runtime_smoke(root, llama_dir, build_dir)
        human_summary("runtime-smoke", report)
        write_json(args.json, report)
        return int(report.get("exit_code", 0))
    return 2


if __name__ == "__main__":
    sys.exit(main())
