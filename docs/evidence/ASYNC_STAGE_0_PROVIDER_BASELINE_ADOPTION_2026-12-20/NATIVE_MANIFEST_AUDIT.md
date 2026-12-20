# Native manifest, patch-series and clean-replay audit

**Campaign:** `ASYNC-STAGE-0-PROVIDER-BASELINE-ADOPTION` (2026-12-20).
**Scope:** manifest/patch integrity, independent hash/file-list verification,
isolated clean replay against the pinned upstream checkout, and fresh CPU/CUDA
native builds in a separate audit tree. No native patch, manifest, upstream pin or
authoritative toolchain tree was modified.

## 1. Manifest identity

`patches/native-manifest.json` at public HEAD `ed24ac2` (unchanged since `635cc40`):

| Field | Value |
|---|---|
| `schema_version` | `1` |
| `name` | `forgeCORE native llama.cpp/ggml patch series` |
| `upstream.repository` | `https://github.com/ggml-org/llama.cpp` |
| `upstream.tag` / `version` | `v0.5.0` / `v0.5.0` |
| `upstream.commit` | `7fe450e19305b828c199d602c23a8337aaa1f03b` |
| `series` entries | `14` (orders `1..14`) |
| `applied_state.changed_files` | `29` entries with SHA-256 hashes |

Pin comparison (`git show 55166f9:patches/native-manifest.json` vs HEAD):

- `55166f9`: 13 series entries (`0001`–`0013`), 29 changed files, **no patch 0014**;
  `ggml/src/ggml-cuda/ggml-cuda.cu` applied hash
  `03d1dadeea302ef47f9cec54fd4afad9c272c680c8bc9060e01cff756d57f920`.
- HEAD: 14 series entries (`0001`–`0014`), 29 changed files; patch 0014 updates the
  applied hash of `ggml/src/ggml-cuda/ggml-cuda.cu` to
  `7153efa681061cb619aa65d4d33fd948832c801378625ac394b71fab990b94e5`.
- Upstream pin, all other patch entries and all other applied file hashes are
  unchanged.

## 2. Series ordering, paths, hashes, duplicates and undeclared patches

Independent Python audit of the manifest and on-disk `patches/` directory:

| Check | Result |
|---|---|
| Patch files on disk | 14 (`patches/*.patch`) |
| Declared series entries | 14; all paths unique |
| Order sequence | `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]`; contiguous and unique |
| Undeclared patch files | none (`[]`) |
| Declared but missing patch files | none (`[]`) |
| Duplicate paths / duplicate order | none |
| Independent SHA-256 of each patch file vs manifest | 14/14 match, 0 mismatches |
| `diff --git a/... b/...` file list per patch vs manifest `files` | 14/14 match; no declared-only or patch-only files |
| Union of per-patch file lists vs `applied_state.changed_files` | both 29 files; symmetric difference empty |
| `native_patches.py hash-check` | `native-patches: 14 patch hashes verified` (`logs/native_hash_check.log`) |

Patch 0014 (`patches/0014-paged-kv-metadata-stream-ordering.patch`) is order 14,
declared SHA-256
`dc5fe2f0a432e886ce44f71e27fad50f3a02bda8ed1b26e48a85c717f358754d`, and changes
only `ggml/src/ggml-cuda/ggml-cuda.cu` (40 added lines in patch file). It replaces
default-stream `cudaMalloc`/`cudaMemcpy`/`cudaFree` for paged-KV metadata with
stream-ordered `cudaMallocAsync`/`cudaMemcpyAsync(..., ctx.stream())`/
`cudaFreeAsync(..., ctx.stream())` so metadata copy, kernel launch and free are
ordered on the compute stream.

## 3. Isolated clean replay

Isolated root: `/var/tmp/forge-toolchain/stage0-audit-2026-12-20` (separate from
`/var/tmp/forge-toolchain/native-r1211`). Steps and observed results:

1. Fresh clone of the pinned upstream checkout into `$AUD/src`; detached HEAD
   `7fe450e19305b828c199d602c23a8337aaa1f03b`, `git describe --tags --always` =
   `v0.5.0`, clean worktree before patch application.
2. `python3 scripts/native_patches.py apply "$AUD/src"` applied all 14 patches in
   manifest order `0001`–`0014`; all succeeded.
3. `python3 scripts/native_patches.py verify-applied "$AUD/src"`:
   `native-patches: applied series verified: all 29 patched files match manifest hashes`.
4. `python3 scripts/native_patches.py verify-series "$AUD/src"`:
   `native-patches: verified 14 patches apply cleanly to v0.5.0 7fe450e19305b828c199d602c23a8337aaa1f03b and reproduce 29 changed files`.
5. `FORGE_LLAMA_DIR="$AUD" sh scripts/verify-native-pin.sh`:
   `native pin verified: v0.5.0 7fe450e19305b828c199d602c23a8337aaa1f03b; patch series matches manifest` (exit 0).
6. Patched clean replay tree has 29 modified tracked files (expected patch output);
   `git -C "$AUD/src" status --short | wc -l` = 29.
7. Existing authoritative tree `/var/tmp/forge-toolchain/native-r1211/src` was
   checked read-only: upstream HEAD `7fe450e...`, `verify-applied` passes (29 files),
   `verify-series` passes (14 patches), `status --short` = 29 expected modified
   files. `diff -qr` against the clean replay tree differed only by an untracked
   `gguf-py/gguf/__pycache__` directory in the existing tree; tracked source content
   matched.

Logs: `logs/native_clean_clone.log`, `logs/native_clean_replay_apply.log`,
`logs/native_verify_applied.log`, `logs/native_verify_series.log`,
`logs/native_verify_pin_script.log`, `logs/native_verify_pin_clean_replay.log`.

## 4. Fresh native builds (isolated clean replay)

Both builds used the clean replay source at `$AUD/src` with `BUILD_SHARED_LIBS=ON`,
`CMAKE_BUILD_TYPE=Release`, `LLAMA_BUILD_TESTS/EXAMPLES/TOOLS/SERVER/APP=OFF`,
CMake 4.5.1 (cached toolchain, `LD_LIBRARY_PATH` including its `usr/lib`), GCC/G++
16.2.1, and for CUDA `nvcc` 13.5 / `V13.5.37`, `CUDACXX` and
`CMAKE_CUDA_HOST_COMPILER=/usr/bin/g++`, `GGML_CUDA=ON`, `GGML_CPU=ON`,
`GGML_CPU_REPACK=ON`, `GGML_CUDA_FA=ON`, `GGML_CUDA_GRAPHS=ON`, `GGML_CUDA_NCCL=OFF`,
`CMAKE_CUDA_ARCHITECTURES=86-real`.

| Build | Configure/build result | Logs |
|---|---|---|
| CPU (`$AUD/build`) | Configure and build succeeded (`cpu_build.status` = `CPU_BUILD_OK`, `[100%] Built target llama-common`); shared libraries under `$AUD/build/bin` | `logs/native_cpu_configure.log`, `logs/native_cpu_build.log` |
| CUDA (`$AUD/build-cuda`) | Configure and build succeeded (`cuda_build.status` = `CUDA_BUILD_OK`, `[100%] Built target llama-common`); shared libraries under `$AUD/build-cuda/bin` | `logs/native_cuda_configure.log`, `logs/native_cuda_build.log`, `logs/native_build_artifacts.log` |

Notes:

- An initial configure attempt failed because `cmake` could not load
  `libjsoncpp.so.27`; adding the cached toolchain `usr/lib` to `LD_LIBRARY_PATH`
  resolved it (toolchain environment issue, not a source/manifest defect). The
  failed attempt wrote no build output beyond the configure log and was discarded.
- Manifest integrity (hash/file-list/replay) is separate from compilation; build
  success is reported separately from runtime test results in
  [`VALIDATION_MATRIX.md`](VALIDATION_MATRIX.md).
- No native patch, manifest, pin or script was edited. The authoritative existing
  native tree was not rebuilt or overwritten by this campaign; clean-build tests
  used the isolated `$AUD` build outputs.

## 5. Findings and conclusion

- No manifest defect was found: schema/pin consistent, order contiguous and unique,
  14/14 patch hashes and declared file lists match, no undeclared/duplicate/extra
  patches, 29 changed files match `applied_state`, and clean replay reproduces the
  declared tree.
- Patch 0014 is present and hash-verified at public HEAD and absent at RAMforge pin
  `55166f9`; adoption must apply the complete 14-patch series and rebuild, never a
  mixed 13/14 tree.
- CPU and CUDA native builds in the isolated clean replay tree provide the build
  basis for the campaign runtime tests reported in
  [`VALIDATION_MATRIX.md`](VALIDATION_MATRIX.md).
