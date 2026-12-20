# Validation matrix — campaign-run vs historical evidence

**Campaign:** `ASYNC-STAGE-0-PROVIDER-BASELINE-ADOPTION` (2026-12-20).
**Audited code baseline:** `635cc40de1f7661694439f9933b3e6122aa7c35c` /
public docs HEAD `ed24ac250cd00f53f247d509a7d7db045a3e1074`.
**Environment:** NVIDIA GeForce RTX 3050 Laptop GPU (compute capability 8.6, 4096
MiB visible, driver `620.85.02`); CUDA 13.5 / `V13.5.37`; CMake 4.5.1; GCC/G++
16.2.1; rustc/cargo 1.100.1; Linux x86_64; 12 CPUs. Full environment:
[`logs/toolchain_environment.log`](logs/toolchain_environment.log).

All results below under "Campaign-run" were executed during this campaign. Results
under "Historical evidence" are quoted from committed earlier campaigns and are
**not** campaign-run results.

## 1. Campaign-run validation

### 1.1 Static, documentation, fixture and native checks

| Check | Command | Result | Classification | Log |
|---|---|---|---|---|
| Documentation links (initial) | `sh scripts/check-docs.sh` | `483 relative links in 84 files, 0 missing` (before adding Stage 0 docs) | `TESTED` (docs) | `logs/docs_links_initial.log` |
| Documentation links (final) | `sh scripts/check-docs.sh` | 522 relative links in 93 files, 0 missing | `TESTED` (docs) | `logs/docs_links.log` |
| Fixtures | `sh scripts/check-fixtures.sh` | 28 structural fixture files match generator bytes; 5 model fixtures SHA-256 OK (`tiny-llama`, `tiny-tok`, `tiny-bpe`, `tiny-dsv4`, `tiny-qwen2moe`) | `TESTED` | `logs/fixtures.log` |
| Rust formatting | `cargo fmt --all -- --check` | exit 0 (no output) | `TESTED` | `logs/fmt.log` |
| Strict Clippy | `cargo clippy --workspace --all-targets --locked -- -D warnings` | exit 0; `Finished dev profile` | `TESTED` | `logs/clippy.log` |
| Manifest patch hashes | `python3 scripts/native_patches.py hash-check` | `14 patch hashes verified` | `TESTED` | `logs/native_hash_check.log` |
| Applied tree hashes (existing verified tree) | `python3 scripts/native_patches.py verify-applied /var/tmp/forge-toolchain/native-r1211/src` | all 29 patched files match manifest hashes | `TESTED` | `logs/native_verify_applied.log` |
| Series clean replay (existing verified tree) | `python3 scripts/native_patches.py verify-series /var/tmp/forge-toolchain/native-r1211/src` | 14 patches apply cleanly to `v0.5.0` `7fe450e...`, reproduce 29 files | `TESTED` | `logs/native_verify_series.log` |
| Pin script (existing verified tree) | `FORGE_LLAMA_DIR=/var/tmp/forge-toolchain/native-r1211 sh scripts/verify-native-pin.sh` | pin `v0.5.0 7fe450e...`; patch series matches manifest | `TESTED` | `logs/native_verify_pin_script.log` |
| Isolated clean replay | clone pinned upstream into `$AUD/src`; `native_patches.py apply`, `verify-applied`, `verify-series`; `verify-native-pin.sh` with `FORGE_LLAMA_DIR=$AUD` | 14 patches applied in order; 29 files match hashes; clean series verification and pin verification pass | `TESTED` | `logs/native_clean_clone.log`, `logs/native_clean_replay_apply.log`, `logs/native_verify_pin_clean_replay.log` |
| Isolated native CPU build | CMake configure/build `$AUD/build` from clean replay (`BUILD_SHARED_LIBS=ON`, Release, CPU-only) | configure/build succeeded; `CPU_BUILD_OK`; shared libraries built | `TESTED` (build) | `logs/native_cpu_configure.log`, `logs/native_cpu_build.log` |
| Isolated native CUDA build | CMake configure/build `$AUD/build-cuda` from clean replay (`GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=86-real`, `CMAKE_CUDA_HOST_COMPILER=/usr/bin/g++`) | configure/build succeeded (`CUDA_BUILD_OK`, `[100%] Built target llama-common`); shared libraries under `$AUD/build-cuda/bin` | `TESTED` (build) / `HARDWARE-VALIDATED` (runtime tests on clean build passed) | `logs/native_cuda_configure.log`, `logs/native_cuda_build.log`, `logs/native_build_artifacts.log` |

### 1.2 CPU tests

| Suite | Result | Classification | Log |
|---|---|---|---|
| Workspace CPU/default tests (`cargo test --workspace --locked`) | **544 passed, 0 failed, 78 ignored** across 69 test-binary summaries (one summary line was interleaved with test stdout in the raw log; reconciled with the per-binary/test counts to 544/0/78). Rerun against the isolated clean CPU build: **544 passed, 0 failed, 78 ignored** across 69 summaries | `TESTED` | `logs/workspace_cpu.log`, `logs/clean_workspace_cpu.log` |
| `public_api_contract` | 6 passed, 0 failed | `TESTED` | `logs/focused_public_api_contract.log` |
| `gpu_foundation` (CPU) | 4 passed, 0 failed | `TESTED` | `logs/focused_gpu_foundation.log` |
| `cuda_async_cpu_contract` | 3 passed, 0 failed | `TESTED` | `logs/focused_cuda_async_cpu_contract.log` |
| `gpu_paged_kv_cpu_contract` | 3 passed, 0 failed | `TESTED` | `logs/focused_gpu_paged_kv_cpu_contract.log` |
| `native_streaming_cpu_contract` | 2 passed, 0 failed | `TESTED` | `logs/focused_native_streaming_cpu_contract.log` |
| `gpu_backend_integration` | 3 passed, 0 failed | `TESTED` | `logs/focused_gpu_backend_integration.log` |

The workspace CPU run was executed against the verified 14-patch native CPU tree
`/var/tmp/forge-toolchain/native-r1211` (`build`); the clean replay tree content was
independently verified identical (14 patches/29 files, only untracked `__pycache__`
difference) and freshly built. A second workspace CPU run against the isolated
clean CPU build (`$AUD/build`, `logs/clean_workspace_cpu.log`) also passed **544
passed / 0 failed / 78 ignored** across 69 summaries.

### 1.3 RTX 3050 CUDA suites

All suites below were run with CUDA build libraries on the RTX 3050; model-path
environment variables were unset and no model files were accessed or supplied.
The runs were executed against the verified 14-patch tree
`/var/tmp/forge-toolchain/native-r1211/build-cuda` (source verified via
`verify-applied`/`verify-series`), and then rerun against the isolated clean CUDA
build `$AUD/build-cuda` with a fresh Cargo target dir (`$AUD/target-cuda`). The
clean-build logs (`logs/clean_*.log`) show the same results: **44 passed, 0 failed**
(1 local Qwen2.5 model-env test filtered/skipped by explicit `--skip`; 2
non-ignored staging tests filtered out in the `--ignored` staging run).

| Suite | Result | Classification | Log |
|---|---|---|---|
| `cargo test -p forge-staging --lib --locked -- --ignored` | **11 passed, 0 failed** (2 filtered out: non-ignored CPU tests) | `HARDWARE-VALIDATED` | `logs/staging_cuda.log` |
| `gpu_foundation_cuda --ignored` | **7 passed, 0 failed** | `HARDWARE-VALIDATED` | `logs/gpu_foundation_cuda.log` |
| `cuda_async_real --ignored` | **3 passed, 0 failed** | `HARDWARE-VALIDATED` | `logs/cuda_async_real.log` |
| `cuda_deferred_release_real --ignored` | **2 passed, 0 failed** | `HARDWARE-VALIDATED` | `logs/cuda_deferred_release_real.log` |
| `cuda_dense_streaming_real --ignored` | **2 passed, 0 failed** | `HARDWARE-VALIDATED` | `logs/cuda_dense_streaming_real.log` |
| `cuda_expert_streaming_real --ignored` | **5 passed, 0 failed** | `HARDWARE-VALIDATED` | `logs/cuda_expert_streaming_real.log` |
| `cuda_expert_demand_streaming_real --ignored` | **5 passed, 0 failed** | `HARDWARE-VALIDATED` | `logs/cuda_expert_demand_streaming_real.log` |
| `cuda_paged_kv_ownership_real --ignored` | **3 passed, 0 failed** | `HARDWARE-VALIDATED` | `logs/cuda_paged_kv_ownership_real.log` |
| `cuda_paged_kv_real --ignored --skip native_cuda_model_paged_kv_qwen25_real_prefill_decode_append` | **5 passed, 0 failed, 1 filtered out/skipped** (local Qwen2.5 model-env test skipped: requires `FORGE_PAGED_KV_MODEL`, no model path supplied) | `HARDWARE-VALIDATED` (applicable tests) / `UNTESTED` (model-env test) | `logs/cuda_paged_kv_real.log` |
| `gpu_backend_cuda_real --ignored` | **1 passed, 0 failed** | `HARDWARE-VALIDATED` | `logs/gpu_backend_cuda_real.log` |

**Campaign RTX 3050 total:** 44 CUDA tests passed, 0 failed; 1 model-env test
skipped by explicit `--skip` (no model path); 2 non-ignored staging tests filtered
out in the `--ignored` staging run (covered by workspace CPU/default run). The same
44/0 result was observed in the isolated clean-build rerun (`logs/clean_*.log`).

### 1.4 Ignored, skipped and untested categories

- **Ignored in workspace CPU run (78):** CUDA/hardware-gated tests (including the
  11 staging CUDA tests, 7 `gpu_foundation_cuda` tests, and the other CUDA suites
  run explicitly above), opt-in real-model tests requiring `FORGE_*_MODEL`
  environment variables, and manual benchmark/microbenchmark tests. These were
  ignored by design when no hardware/model opt-in was requested; the CUDA suites
  listed in §1.3 were executed explicitly with `--ignored`.
- **Skipped model-env test (1):** `native_cuda_model_paged_kv_qwen25_real_prefill_decode_append`
  requires a local standard-attention GGUF (`FORGE_PAGED_KV_MODEL`); no model path
  was supplied or accessed. This is not a claim of Qwen2.5 model-level validation.
- **Not tested / unsupported gaps:** hardware fault injection, GPU reset/device
  loss, fatal CUDA error injection, live in-flight CUDA cancellation, quarantine
  recovery/same-process recovery, populated model-level GPU paged-KV fork, generic
  `Context::memory()` surgery during active GPU paged-KV, native single-call group
  atomicity, COW spare-byte rollback/model sequence replacement, async overlap/
  pipeline behavior, performance/throughput claims, production readiness, and
  manual validation (**NOT TESTED**). Normal-path CUDA passes do not establish these.
- **No model access:** `FORGE_PAGED_KV_MODEL`, `FORGE_TEST_MODEL_QWEN2MOE`,
  `FORGE_STREAMING_EXPERT_MODEL`, `FORGE_TEST_MODEL`, `FORGE_STREAMING_NATIVE_MODEL`,
  `FORGE_PAGED_KV_NATIVE_MODEL`, `FORGE_GPTNEOX_MODEL`, `FORGE_ANON_MODEL` and
  `FORGE_PREFETCH_MODEL` were unset. No NemoChonk path was accessed.

## 2. Historical evidence (quoted, not campaign-run)

| Historical campaign / evidence | Result at `635cc40` (historical) | Relation to this campaign |
|---|---|---|
| `ENGINEERING-STABILIZATION-HARMONIZATION_2026-12-19` (`final_workspace.log`) | 544 passed / 0 failed / 78 ignored; native 14/29 replay; strict fmt/Clippy; RTX 3050 suites (staging 11/11, foundation CPU 4/4 + CUDA 7/7, async 3/3, deferred 2/2, dense 2/2, expert 5/5, demand 5/5, paged ownership 3/3, paged real 5 applicable + 1 skipped, backend 1/1) | **Historical**; Stage 0 independently re-ran the checks in this campaign and observed matching counts/results. Not cited as Stage 0 run. |
| `ASYNC_PIPELINE_ARCHITECTURE_DESIGN_2026-12-19` | Design-only: docs links 483/84/0; native manifest read-only hash check 14 patches; no cargo tests/build/native rebuild/hardware run | **Historical design-only**; Stage 0 is the first campaign after design to perform clean native replay/build, workspace CPU and RTX 3050 runtime validation. |
| Earlier R12–R15/NIGHT/REAL-MOE evidence | Various historical capability logs; RAMforge real DeepSeek Q4_K_M partial offload is consumer evidence at `1bb3cfe`, not rerun by forgeCORE | **Historical / consumer evidence**; not substituted for Stage 0 campaign results. |

## 3. Requirement-to-evidence mapping

| Audit requirement | Campaign evidence | Classification / caveat |
|---|---|---|
| Docs links / fixtures | `logs/docs_links*.log`, `logs/fixtures.log` | `TESTED` |
| Native manifest ordering/hashes/duplicates/undeclared patches and isolated replay | `logs/native_hash_check.log`, `logs/native_clean_replay_apply.log`, `logs/native_verify_*.log`; [`NATIVE_MANIFEST_AUDIT.md`](NATIVE_MANIFEST_AUDIT.md) | `TESTED`; no manifest defect |
| CPU workspace/tests | `logs/workspace_cpu.log`, focused logs | `TESTED`; 544/0/78 |
| Native CPU/CUDA build | `logs/native_cpu_*.log`, `logs/native_cuda_*.log` | CPU `TESTED`; CUDA build status in §1.1 |
| RTX 3050 CUDA suites | §1.3 logs | `HARDWARE-VALIDATED` for documented normal paths; 1 model-env test `UNTESTED` |
| Allocation identity/generations/stale/ABA | Source audit in [`PROVIDER_LIFECYCLE_AUDIT.md`](PROVIDER_LIFECYCLE_AUDIT.md) §1; `gpu_foundation`/`gpu_foundation_cuda`, `native_streaming_cpu_contract`, `cuda_deferred_release_real` | `IMPLEMENTED` + `TESTED`/`HARDWARE-VALIDATED` normal paths; raw-FFI generation-zero wildcard P2 open |
| Leases/retention/deferred release/completion-gated destruction | Source audit §2; staging drop/shared context tests, deferred-release CUDA suite, paged ownership suite | `IMPLEMENTED` + normal paths `HARDWARE-VALIDATED`; failure injection `UNTESTED` |
| H2D/D2H/D2D ordering/events/fences/timeouts/failure | Source audit §3; `gpu_foundation_cuda`, `cuda_async_real`, `cuda_dense_streaming_real`, staging suite | Normal paths `HARDWARE-VALIDATED`; F01–F07/F10 gaps open; fault injection `UNTESTED` |
| Pinned-host buffers / borrowed-slice / legacy staging caveats | Source audit §4; staging suite, foundation registration tests | Normal paths `HARDWARE-VALIDATED`; F01 borrowed async lifetime `UNSUPPORTED`; F10 raw external-pointer path excluded |
| Completion/failure/quarantine/cancellation | Source audit §5; async/deferred-release suites, workspace child-process quarantine tests | Normal completion/quarantine logic `TESTED`/`HARDWARE-VALIDATED`; live cancellation `UNSUPPORTED`; hardware fault/device-loss `UNTESTED` |
| Shutdown/drain vs future job-aware refusal | Source audit §6; `cuda_cancellation_oom_churn_and_shutdown_with_pending_work`, `release_while_in_flight_is_rejected_and_destroy_with_buffer_is_busy` | Current drain behavior tested; future job-aware refusal `PROPOSED`/`UNSUPPORTED` (F06) |
| F01–F10 status | [`PROVIDER_LIFECYCLE_AUDIT.md`](PROVIDER_LIFECYCLE_AUDIT.md) §7 | All open; none fixed in Stage 0 |
| B1/B2/B3 + COW/sequence limitations | Source audit §8; `cuda_paged_kv_ownership_real`, `cuda_paged_kv_real` | Normal empty-fork/COW/standalone paths `HARDWARE-VALIDATED`; populated fork/B2/B3/byte rollback `UNSUPPORTED`/blocked |
| Contract/API/ABI compatibility | [`CONTRACT_COMPATIBILITY_AUDIT.md`](CONTRACT_COMPATIBILITY_AUDIT.md); `public_api_contract`, forge-sys build probe, staging suite | Compatible with rebuild/relink; additive `fstage_buffer_drop`; no mixed tree |
| Manual validation | None executed | **NOT TESTED** |

## 4. Validation conclusion

- All campaign-run automated checks passed for the documented scope: docs links,
  fixtures, fmt, strict Clippy, manifest/replay, clean native CPU build, workspace
  CPU tests (544/0/78), focused CPU/contract tests, and 44 RTX 3050 CUDA tests.
- No failure was observed in the audited baseline; the remaining gaps are known
  open provider findings/blockers, untested hardware-fault/device-loss/cancellation
  paths and skipped model-env tests, not passing-test claims.
- Manual validation remains **NOT TESTED**; production/overlap/async-pipeline
  claims remain **NO-GO**.
