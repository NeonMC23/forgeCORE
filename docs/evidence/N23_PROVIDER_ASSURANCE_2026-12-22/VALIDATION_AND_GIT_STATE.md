# N2.3 — Validation, toolchains, artifacts and Git state

**Campaign:** `N2.3-POST-MIGRATION-PROVIDER-ASSURANCE` (forgeCORE-only;
issue [#13](https://github.com/NeonMC23/forgeCORE/issues/13), Project #6 item
`PVTI_lAHOBCifs84BwXpczhT9O2Y`). **Date:** 2026-12-22. **Manual validation:
NOT TESTED.**

## 1. Toolchains and environment

| Item | Value |
|---|---|
| Host | Linux x86_64, 12 CPUs, ~15 GiB RAM |
| MSRV Rust/Cargo (workspace tests) | `rustc 1.88.0 (6b00bc388 2025-06-23)` / `cargo 1.88.0 (873a06493 2025-05-10)` via `scripts/env.sh` |
| Strict-lint Rust/Cargo | system `rustc 1.100.1 (20ddd0171 2025-11-25)` / `cargo 1.100.1 (3acc79c0c 2025-11-05)` |
| CMake / C / C++ | CMake `4.5.1`; `gcc`/`g++` `16.2.1 20261122` |
| CUDA | `Cuda compilation tools, release 13.5, V13.5.37 Build cuda_13.5.r13.5/compiler.39125733_0` |
| GPU | `NVIDIA GeForce RTX 3050 Laptop GPU`, 4096 MiB, driver `620.85.02` (compute capability 8.6) |
| Upstream pin | llama.cpp/ggml `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (tag `b13531`) |
| Baseline | published N2.2 public `main` `38ee3ed907a5759ebffd2df887df0c39eaf4b315` |
| Isolated workspace | `/var/tmp/forge-n23/forgeCORE`; native build source `/var/tmp/forge-n22/native/src` (branch `n23-ordered`); builds `build-clean`/`build-cuda`; pinned/apply verify clone `/var/tmp/forge-n23/pin/src` |
| CUDA build | Existing CUDA 13.5 `Release`/`86-real` tree rebuilt to completion (`cpu_build.log`, `cuda_build.log`); `BUILD_SHARED_LIBS=ON`, `GGML_CUDA=ON`, `GGML_CUDA_FA=ON`, `GGML_CUDA_GRAPHS=ON` |

Raw toolchain captures: `logs/toolchain.log`, `logs/toolchain_msrv.log`.

## 2. Command and result matrix

| Check | Command / environment | Result | Evidence |
|---|---|---|---|
| Baseline/public N2.2 reconstruction | `git rev-parse HEAD`; issue #13/Project readback | baseline `38ee3ed907a5759ebffd2df887df0c39eaf4b315`; N2.2 implementation `8e2667b0...` preserved | `FINAL_REPORT.md`, Hub snapshot |
| Native patch hash check | `python3 scripts/native_patches.py hash-check` | `native-patches: 14 patch hashes verified` | `logs/hash_check.log` |
| Clean apply to exact pin | `python3 scripts/native_patches.py apply /var/tmp/forge-n23/pin/src` | all 14 applied; `all 30 patched files match manifest hashes` | `logs/native_apply.log` |
| Applied-state verification | `python3 scripts/native_patches.py verify-applied /var/tmp/forge-n23/pin/src` | `applied series verified: all 30 patched files match manifest hashes` | `logs/verify_applied.log` |
| Clean byte-identical replay | `python3 scripts/native_patches.py verify-series /var/tmp/forge-n23/pin/src` | `verified 14 patches apply cleanly to b13531 517de4be... and reproduce 30 changed files` | `logs/verify_series.log` |
| Pin verification | `FORGE_LLAMA_DIR=/var/tmp/forge-n23/pin sh scripts/verify-native-pin.sh` | `native pin verified: b13531 517de4be...; patch series matches manifest` | `logs/verify_native_pin.log` |
| Replay vs scratch ordered branch | `diff -qr --exclude=.git /var/tmp/forge-n23/pin/src /var/tmp/forge-n22/native/src` | no differences (30 applied files) | scratch branch `n23-ordered` @ `67c3818131f0731f436b744544add1313fc472c2` |
| CPU native build | `cmake --build /var/tmp/forge-n22/native/build-clean -j "$(nproc)"` | exit 0; `libllama-common.so` and libraries built | `logs/cpu_build.log` |
| CUDA native build | `cmake --build /var/tmp/forge-n22/native/build-cuda -j "$(nproc)"` with CUDA 13.5 cached toolchain | exit 0; `100%` built | `logs/cuda_build.log` |
| `paged_kv_execution` regression | `FORGE_LLAMA_BUILD_DIR=build-clean cargo test -p forge-core --test paged_kv_execution --locked -- --nocapture` | **10 passed / 0 failed** (new mixed-batch test included) | `logs/paged_kv_execution_test.log` |
| Helper/context unit tests | `cargo test -p forge-core --lib --locked context::tests:: -- --nocapture` | **9 passed / 0 failed** (includes both new helper tests) | `logs/context_unit_tests.log` |
| `forge-sys` raw ABI/layout tests | `FORGE_LLAMA_BUILD_DIR=build-clean cargo test -p forge-sys --lib --locked` | **13 passed / 0 failed / 0 ignored** | `logs/forge_sys_lib_test.log` |
| Workspace CPU tests (MSRV 1.88.0) | `FORGE_LLAMA_BUILD_DIR=build-clean cargo test --workspace --locked` | **547 passed / 0 failed / 78 ignored**; 69 `test result:` summaries (57 binary invocations + doc-test targets + nested child summaries) | `logs/workspace_cpu_tests_msrv_rust_1_88.log` |
| Workspace CPU tests with CUDA build | `FORGE_LLAMA_BUILD_DIR=build-cuda cargo test --workspace --locked -- --test-threads=1` | **547 passed / 0 failed / 78 ignored**; 69 summaries | `logs/workspace_cpu_tests_with_cuda_build.log` |
| Strict format check | `cargo fmt --all -- --check` (Rust 1.100.1) | exit 0 | `logs/fmt_check.log` |
| Strict Clippy | `cargo clippy --workspace --all-targets --locked -- -D warnings` (Rust 1.100.1) | exit 0 | `logs/clippy_strict.log` |
| Rustdoc strict | `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked` (Rust 1.100.1) | exit 0 | `logs/rustdoc.log` |
| RTX 3050 staging | `cargo test -p forge-staging --lib --locked -- --ignored --nocapture --test-threads=1` | **11 passed / 0 failed** | `logs/hw_staging.log` |
| RTX 3050 GPU foundation | `cargo test -p forge-core --test gpu_foundation_cuda --locked -- --ignored --nocapture --test-threads=1` | **7 passed / 0 failed** | `logs/hw_gpu_foundation_cuda.log` |
| RTX 3050 CUDA native backend | `cargo test -p forge-core --test gpu_backend_cuda_real --locked -- --ignored --nocapture --test-threads=1` | **1 passed / 0 failed** | `logs/hw_gpu_backend_cuda_real.log` |
| RTX 3050 dense streaming | `cargo test -p forge-core --test cuda_dense_streaming_real --locked -- --ignored --nocapture --test-threads=1` | **2 passed / 0 failed** | `logs/hw_cuda_dense_streaming_real.log` |
| RTX 3050 expert streaming | `cargo test -p forge-core --test cuda_expert_streaming_real --locked -- --ignored --nocapture --test-threads=1` | **5 passed / 0 failed** | `logs/hw_cuda_expert_streaming_real.log` |
| RTX 3050 expert demand/fallback | `cargo test -p forge-core --test cuda_expert_demand_streaming_real --locked -- --ignored --nocapture --test-threads=1` | **5 passed / 0 failed** (panic-path assertion inside passing rollback test) | `logs/hw_cuda_expert_demand_streaming_real.log` |
| RTX 3050 async events | `cargo test -p forge-core --test cuda_async_real --locked -- --ignored --nocapture --test-threads=1` | **3 passed / 0 failed** | `logs/hw_cuda_async_real.log` |
| RTX 3050 deferred release | `cargo test -p forge-core --test cuda_deferred_release_real --locked -- --ignored --nocapture --test-threads=1` | **2 passed / 0 failed** | `logs/hw_cuda_deferred_release_real.log` |
| RTX 3050 paged-KV ownership | `cargo test -p forge-core --test cuda_paged_kv_ownership_real --locked -- --ignored --nocapture --test-threads=1` | **3 passed / 0 failed** | `logs/hw_cuda_paged_kv_ownership_real.log` |
| RTX 3050 paged-KV attention/model | `cargo test -p forge-core --test cuda_paged_kv_real --locked -- --ignored --nocapture --test-threads=1 --skip native_cuda_model_paged_kv_qwen25_real_prefill_decode_append` | **5 passed / 0 failed**, 1 filtered (Qwen2.5 model-env test skipped, no model supplied); mixed multi-sequence parity `mixed0_diff=0.000000007`, `mixed1_diff=0.000000007` | `logs/hw_cuda_paged_kv_real.log` |
| Docs links | `sh scripts/check-docs.sh` | exit 0; 652 relative links in 139 files, 0 missing | `logs/check_docs.log` |
| Fixtures | `sh scripts/check-fixtures.sh` | structural 28 files match generator; 5 model fixture SHA-256 OK | `logs/check_fixtures.log` |
| Diff whitespace review | `git diff --check -- . ':!patches'` (implementation diff; excluding patch payload context lines) | clean (exit 0) | `logs/diff_check.log` |
| Publication / Hub readback | fast-forward candidate docs commit to public `main`; issue #13 final comment; Hub GraphQL update/readback | recorded in issue #13 final comment and Hub; no force-push/rewrite | issue #13 / Hub |

### RTX 3050 hardware suite totals

| Suite | Passed | Failed | Filtered/skipped |
|---|---:|---:|---:|
| `forge-staging --lib -- --ignored` | 11 | 0 | 0 |
| `gpu_foundation_cuda -- --ignored` | 7 | 0 | 0 |
| `gpu_backend_cuda_real -- --ignored` | 1 | 0 | 0 |
| `cuda_dense_streaming_real -- --ignored` | 2 | 0 | 0 |
| `cuda_expert_streaming_real -- --ignored` | 5 | 0 | 0 |
| `cuda_expert_demand_streaming_real -- --ignored` | 5 | 0 | 0 |
| `cuda_async_real -- --ignored` | 3 | 0 | 0 |
| `cuda_deferred_release_real -- --ignored` | 2 | 0 | 0 |
| `cuda_paged_kv_ownership_real -- --ignored` | 3 | 0 | 0 |
| `cuda_paged_kv_real -- --ignored` (skip Qwen2.5 model-env) | 5 | 0 | 1 |
| **Total** | **44** | **0** | **1** |

Manual validation remains **NOT TESTED**; no real model/NemoChonk artifact was
accessed, loaded, or inferred.

## 3. Manifest and patch artifact state

- Manifest: schema 1, 14 ordered patches / 30 changed files; SHA-256
  `65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c`.
- N2.3 patch changes vs N2.2 manifest
  `1abc783c7dfba7862d8dc356a641db5178ff5a67dda4e53b03bad0d85fca7e15`:
  - patch 0006 content changed by one line (splitter condition), SHA-256
    `fc2ac23299f223ad20b2daa8056584b054c07d17c3f2d2b144876bd670e09df`;
  - patches 0007 (`347a32e7...`), 0008 (`8b79053e...`), 0011 (`49b6b091...`)
    changed only their git blob index line for `src/llama-kv-cache.cpp`;
  - all other patches byte-identical to N2.2.
- Applied `src/llama-kv-cache.cpp` SHA-256
  `19d87fce74713b1915a603d56e1d340109b404027af18fa0360ebc156325b5bc`;
  all other applied file hashes unchanged from N2.2.
- Scratch ordered branch: `n23-ordered` @
  `67c3818131f0731f436b744544add1313fc472c2` (amended patch-0006 commit
  `62e2dae60`); historical `n22-ordered` @ `77a6670a6...` preserved.
- Machine-readable summary: `results/native_manifest_summary.json`.

## 4. Git and publication state

- **Baseline at campaign start:** public/local `main`
  `38ee3ed907a5759ebffd2df887df0c39eaf4b315` (published N2.2; preserved).
- **Implementation commit:** `9d11a9ecf10b9112e28b50b476067fc2f183da63`
  (`fix(native): harden paged KV batching and architecture bounds`) on
  `campaign/n23-provider-assurance`; code/patch/test diff only; no public
  API/ABI/contract changes.
- **Evidence/docs commit:** committed on `campaign/n23-provider-assurance`
  immediately after the implementation commit (adds this evidence set,
  current-doc updates and CHANGELOG). Exact docs-commit SHA and final public
  `main` HEAD are recorded in issue #13 final comment and Hub readback after
  fast-forward publication.
- **Publication:** fast-forward candidate branch to public `main` (no
  force-push, no history rewrite); N2.2 commit remains in history.
- **RAMforge/Studio:** read-only/untouched; RAMforge pin
  `55166f98327187c45be245c7b734e90555ab2192` unchanged; no RAMforge/Studio
  files edited. RAMforge handoff comment posted after publication.
- **Coordination:** issue [#13](https://github.com/NeonMC23/forgeCORE/issues/13)
  / Project item `PVTI_lAHOBCifs84BwXpczhT9O2Y` finalized Done/closed; Hub
  README updated via GraphQL and read back; exact comment URLs/readback
  recorded in issue #13 final comment and campaign final response.

## 5. Preserved, changed and uncertain guarantees

**Verified/preserved:** public `forge-core` Rust API and contract versions;
all `forge-sys` C ABI mirrors/layouts (13/13); pin
`517de4be6...`/`b13531`; 14-patch/30-file manifest order and clean replay;
native paged single/multi-sequence parity on valid fixtures (split and unified,
mixed unequal batch + continuation); DSV4 strict-bound behavior on existing
`deepseek4` fixture; unsupported paged/bridge rejection; CUDA hardware
contract suites 44/44; no RAMforge/Studio edits or pin change; no
NemoChonk/real-model access/load/inference.

**Changed:** native patch 0006 splitter selection for multi-stream paged
contexts; manifest/patch hashes and three blob-index lines; internal Rust
`uses_dsv4_memory_class` and `resolved_kv_unified` helpers plus documentation
comments; tests (`paged_kv_execution` 9→10; mixed CUDA assertions); evidence
and current docs/CHANGELOG.

**Uncertain/untested:** target `deepseek41` and `hy_v4_flash` runtime behavior
(no fixtures; source-inspection + helper unit tests only); real-model/manual
validation (NOT TESTED); NemoChonk; multi-GPU placement; rare CUDA paged block
cleanup failure path; fault injection/live cancellation/device loss/async
overlap; skipped Qwen2.5 model-env CUDA test. See `FINAL_REPORT.md` for the
separate-authorization list.
