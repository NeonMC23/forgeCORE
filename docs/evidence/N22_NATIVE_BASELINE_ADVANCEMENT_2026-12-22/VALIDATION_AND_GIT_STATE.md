# N2.2 — Validation, gates, artifacts and Git state

**Campaign:** `N2.2-NATIVE-BASELINE-ADVANCEMENT-IMPLEMENTATION` (forgeCORE-only;
issue [#12](https://github.com/NeonMC23/forgeCORE/issues/12), Project #6 item
`PVTI_lAHOBCifs84BwXpczhT57vg`). **Date:** 2026-12-22. **Manual validation:
NOT TESTED.**

## 1. Toolchain and environment

| Item | Value |
|---|---|
| Host | Linux x86_64, 12 CPUs, ~15 GiB RAM |
| Rust / Cargo | `rustc 1.88.0 (6b00bc388 2025-06-23)` / `cargo 1.88.0 (873a06493 2025-05-10)` |
| CMake | `cmake version 4.5.1` (cached toolchain under `/home/neon/.cache/ramforge-toolchain/root`) |
| C/C++ compiler | `gcc (GCC) 16.2.1 20261122` / `g++ (GCC) 16.2.1 20261122` |
| CUDA compiler | `Cuda compilation tools, release 13.5, V13.5.37 Build cuda_13.5.r13.5/compiler.39125733_0` (`nvcc`) |
| GPU / driver | `NVIDIA GeForce RTX 3050 Laptop GPU`, 4096 MiB, driver `620.85.02`, compute capability 8.6 |
| Target upstream | llama.cpp/ggml `517de4be6d22b2a9d6612a384d8d4520ba519cd5`, exact tag `b13531` |
| Isolated workspace | `/var/tmp/forge-n22` (`native/src`, `native/build-clean`, `native/build-cuda`, `forgeCORE`, fresh replay/verify clones) |
| CUDA build configuration | `Release`, `BUILD_SHARED_LIBS=ON`, `GGML_CUDA=ON`, `GGML_CPU=ON`, `GGML_CPU_REPACK=ON`, `GGML_CUDA_FA=ON`, `GGML_CUDA_GRAPHS=ON`, `GGML_CUDA_NCCL=OFF`, `CMAKE_CUDA_ARCHITECTURES=86-real`, CUDA toolkit root cached (`.../opt/cuda`), tests/examples/tools/server/app off |

Raw toolchain capture: `logs/toolchain.log`.

## 2. Command and result matrix

| Gate / check | Command | Result | Evidence |
|---|---|---|---|
| G0 target revision/tag | `git rev-parse HEAD` / `git describe --tags --exact-match` on exact target checkout | `517de4be6d22b2a9d6612a384d8d4520ba519cd5` / `b13531` | `logs/target_revision.log` |
| G1 clean unpatched target CPU configure/build | CMake configure/build in fresh native scratch `build-clean` (CPU, `BUILD_SHARED_LIBS=ON`, `GGML_CPU_REPACK=ON`, tests/tools off) | exit 0; libraries built | `logs/cpu_build_unpatched_g0.log` |
| G2/G3 manifest patch hashes | `python3 scripts/native_patches.py hash-check` | `native-patches: 14 patch hashes verified` | `logs/hash_check.log` |
| G2/G3 clean apply | `python3 scripts/native_patches.py apply <fresh target clone>` | all 14 patches applied; `all 30 patched files match manifest hashes` | `logs/native_apply.log` |
| G2/G3 clean replay/byte identity | `python3 scripts/native_patches.py verify-series <fresh target clone>` | `verified 14 patches apply cleanly to b13531 517de4be... and reproduce 30 changed files` | `logs/verify_series.log` |
| G2/G3 pin verification | `sh scripts/verify-native-pin.sh` against fresh applied target clone | `native pin verified: b13531 517de4be...; patch series matches manifest` | `logs/verify_native_pin.log` |
| G2 raw ABI layout tests | `cargo test -p forge-sys --lib --locked` | **13 passed / 0 failed / 0 ignored** (including `llama_context_params_layout` 184 bytes, `ggml_backend_dev_caps_layout` 6 bytes) | `logs/forge_sys_lib_test.log` |
| G3 clean adapted CPU build | `cmake --build build-clean -j 12` after final target patch tree | exit 0; shared libs built | `logs/cpu_build_patched.log` |
| G3 full workspace CPU tests | `FORGE_LLAMA_BUILD_DIR=build-clean cargo test --workspace --locked` | **544 passed / 0 failed / 78 ignored across 69 test binaries** (includes paged-KV bridge/execution, streaming, expert boundary/fallback, residency/mapping, public API contract, forge-sys layout tests) | `logs/workspace_cpu_tests.log` |
| G3 root-caused target-driven fixes | `paged_kv` 8/8; `paged_kv_execution` 9/9 after fixes | target serialized state `n_rot_k`/`n_rot_v` read/written internally; target model-specific `create_memory` paged rejection guarded at context construction | `logs/paged_kv_test.log`, `logs/paged_kv_execution_test.log` |
| G2/G3 strict format | `RUSTUP_HOME=/home/neon/.rustup cargo fmt --all -- --check` (system Rust 1.100.1) | exit 0 | `logs/fmt_check.log` |
| G2/G3 strict Clippy | `RUSTUP_HOME=/home/neon/.rustup cargo clippy --workspace --all-targets --locked -- -D warnings` (system Rust 1.100.1; target `target-clippy`) | exit 0 | `logs/clippy_strict.log` |
| G2/G3 rustdoc | `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked` | exit 0 | `logs/rustdoc.log` |
| G3 workspace CPU tests with CUDA build | `FORGE_LLAMA_BUILD_DIR=build-cuda cargo test --workspace --locked` | **544 passed / 0 failed / 78 ignored across 69 test binaries** | `logs/workspace_cpu_tests_with_cuda_build.log` |
| G4 clean CUDA configure/build | fresh `build-cuda` configure/build with CUDA 13.5 `nvcc`, `86-real` | exit 0; clean configure/build completed (100%; `libggml-cuda`, `libllama`, CPU libs built) | `logs/cuda_build.log` |
| G4 hardware CUDA suites (RTX 3050) | targeted ignored suites with `FORGE_LLAMA_BUILD_DIR=build-cuda` | **44/44 passed** (CUDA native 26/26 + staging 11/11 + gpu_foundation_cuda 7/7; Qwen2.5 model-env test skipped) | `logs/hw_*.log` |
| G4 hardware driver/staging suites (RTX 3050) | `cargo test -p forge-staging --lib --locked -- --ignored --nocapture --test-threads=1`; `cargo test -p forge-core --test gpu_foundation_cuda --locked -- --ignored --nocapture --test-threads=1` | staging **11/11 passed**; gpu_foundation_cuda **7/7 passed** | `logs/hw_staging_ignored.log`, `logs/hw_gpu_foundation_cuda.log` |
| G5 docs links | `sh scripts/check-docs.sh` | 638 relative links in 133 files, 0 missing | `logs/check_docs.log` |
| G5 diff whitespace hygiene (excluding patch payload context lines) | `git diff --check -- . ':!patches'` | clean (rc 0; patch payload lines excluded) | `logs/diff_check.log` |
| G5 publication | candidate branch commits prepared for fast-forward publication to public `main` (no force-push/history rewrite); final public HEAD/readback in Hub/comment | see Hub/final report comment for exact public HEAD and readback | GitHub readback / `logs/git_final.log` |

### CUDA hardware suite breakdown

| Suite / target | Passed | Failed | Ignored/skipped | Notes |
|---|---:|---:|---:|---|
| `forge-staging --lib -- --ignored` | 11 | 0 | 0 | RTX 3050 staging/transfer/ownership/OOM/Drop-shared-context |
| `gpu_foundation_cuda -- --ignored` | 7 | 0 | 0 | RTX 3050 driver runtime streams/events/leases/transfers/shutdown |
| `gpu_backend_cuda_real -- --ignored` | 1 | 0 | 0 | native ggml CUDA backend execution proof |
| `cuda_dense_streaming_real -- --ignored` | 2 | 0 | 0 | external dense direct consumption/parity/validation |
| `cuda_expert_streaming_real -- --ignored` | 5 | 0 | 0 | external expert pointer table/MUL_MAT_ID/lifecycle |
| `cuda_expert_demand_streaming_real -- --ignored` | 5 | 0 | 0 | callback demand/rollback/fallback counters |
| `cuda_async_real -- --ignored` | 3 | 0 | 0 | event ordering/completion fences/async variants |
| `cuda_deferred_release_real -- --ignored` | 2 | 0 | 0 | deferred release/ABA/ownership |
| `cuda_paged_kv_ownership_real -- --ignored` | 3 | 0 | 0 | D2D copy/fork/COW transaction |
| `cuda_paged_kv_real -- --ignored --skip native_cuda_model_paged_kv_qwen25_real_prefill_decode_append` | 5 | 0 | 1 filtered | standalone/store-attn/model/multi-seq/COW; Qwen2.5 env test skipped (no model path) |
| **Total hardware tests** | **44** | **0** | **1** | All targeted suites passed on RTX 3050 / CUDA 13.5.37 |

## 3. Artifact and manifest state

- Manifest: `patches/native-manifest.json`, schema 1, SHA-256
  `1abc783c7dfba7862d8dc356a641db5178ff5a67dda4e53b03bad0d85fca7e15`.
- Patch count/order: 14 (0001–0014), all SHA-256 verified; changed files: 30.
- Candidate native replay tree: fresh checkout at exact target
  `517de4be6d22b2a9d6612a384d8d4520ba519cd5` plus manifest order patch apply,
  verified byte-identical to the ordered native port branch at
  `77a6670a695e06a1ff822453904a134fb63a07a2` (scratch port commit; not
  published). Exact per-patch and per-file hashes:
  `PATCH_RECONCILIATION_MATRIX.md` and
  `results/native_manifest_summary.json`.
- Cached/original native baseline `/var/tmp/forge-native/src` remains at
  `7fe450e19305b828c199d602c23a8337aaa1f03b` with its original applied patch
  working tree untouched; all prior `/tmp/opencode/forgeCORE-*` directories
  remain present; RAMforge local tree was read-only and not edited.

## 4. Git, publication and coordination state

- Base public forgeCORE `main` at campaign start:
  `1e6b48cae17ba39f250aabd33cd73c0039da6dd7`; isolated implementation branch
  `campaign/n22-native-baseline-migration` in `/var/tmp/forge-n22/forgeCORE`.
- Scratch native port branch `n22-ordered` final commit
  `77a6670a695e06a1ff822453904a134fb63a07a2`; target base commit
  `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (tag `b13531`); scratch only.
- forgeCORE implementation commit: `8e2667b0ac850a5c2d674b44b8b4dd91690ffe19` (`feat(native): advance pinned llama.cpp baseline to b13531`)
- forgeCORE evidence/docs commit: evidence/docs commit `docs(audit): record N2.2 native baseline advancement evidence` (candidate branch HEAD; final public SHA in Hub/final report comment)
- Publication: candidate branch commits prepared for fast-forward publication to public `main` (no force-push/history rewrite); final public HEAD/readback in Hub/comment (see Hub/final report comment for exact public HEAD and readback). No force-push
  or history rewrite was performed. Local-only work is not described as
  published unless the GitHub readback verifies it.
- RAMforge observed read-only during campaign: local `HEAD` `2003dc305a...`
  (newer M1–M4 docs baseline) with pre-existing dirty docs; `Cargo.toml`
  forge-core pin remains `55166f98327187c45be245c7b734e90555ab2192`; no
  RAMforge/Studio files edited by this campaign. Hub/RAMforge handoff:
  Hub/issue #12/Project #6 item and RAMforge N2.2 coordination completed after publication (final URLs/readback in campaign final response and Hub README); RAMforge pin remains `55166f98327187c45be245c7b734e90555ab2192`; no RAMforge/Studio edits.
- Manual validation remains **NOT TESTED**: no real model context/manual
  inference was executed; deterministic fixtures/tests and RTX 3050 CUDA
  contract tests only; no NemoChonk artifact access/load; no async pipeline.

## 5. Preserved, changed and uncertain guarantees

**Preserved:** public `forge-core` API and contract versions; all 14 patch
intents/ownership (residency/mapping/page control, observer/execution gate,
expert boundary/demand/fallback, native CPU/CUDA paged-KV, unified streaming,
CUDA external buffer/expert/event/staging); explicit unsupported-configuration
rejections; sync-before-release and fail-closed ownership boundaries; patch-
added C names/struct layouts; no RAMforge pin change.

**Changed:** native upstream baseline commit/tag; patch file contents/hashes
and changed-file set (29→30); raw `forge-sys` layout mirrors/probe for target
drift; internal paged-KV sequence-state serialization format (target adds
`n_rot_k`/`n_rot_v`, zero written, non-zero rejected for unquantized paged
formats); target model-class `create_memory` paged guard location; obsolete
`iqp.cpp`/`ops.cpp`/`common.cuh` hunks retired/replaced by target paths.

**Uncertain/unvalidated:** real-model/non-fixture behavior on target (no
NemoChonk access; no real models loaded by this campaign); manual validation;
hardware fault injection/live cancellation/async overlap; target-only new
models/features not exercised by committed fixtures; CUDA tests listed as
CUDA model-env `FORGE_PAGED_KV_MODEL` Qwen2.5 test skipped (no model path supplied); manual/real-model/hardware-fault/live-cancellation/async-overlap validation remains untested..
