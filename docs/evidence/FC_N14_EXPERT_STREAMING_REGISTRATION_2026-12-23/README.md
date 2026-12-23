# FC-N14 — ExpertStreaming registration ordering and cleanup hardening

**Campaign:** FC-N14 (forgeCORE-only follow-up to independent FC-N23-07 review OOS-1;
issue [#14](https://github.com/NeonMC23/forgeCORE/issues/14)).
**Date:** 2026-12-23.
**Baseline:** published forgeCORE `main` `a0a826abae9d2b7d087082cbdada5a8239b689ff`;
upstream pin `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (`b13531`).
**Status:** local implementation and validation complete; **not published/pushed**;
public Project/issue/Hub status was not changed during this implementation campaign.
**Manual validation: NOT TESTED.**

## 1. Corrected defects

### 1.1 Native-first model ExpertStreaming registration (OOS-1)

- **Before:** `ContextGpuExpertStreaming::register_expert_buffer`
  (`crates/forge-core/src/gpu/expert.rs`) called native
  `llama_context_stream_register_resource` before `ExpertStore::validate_and_register`.
  On a Rust registration error it called native unregister and ignored the status.
- **After:** `ExpertStore::validate_registration` runs before the native call and
  covers tensor-spec metadata consistency, duplicate slice metadata, registry
  descriptor validity, registry shutdown, duplicate live `resource_id`, released
  `(resource_id, generation)` history, and existing bound-table metadata for the
  tensor. After native `OK`, `ExpertStore::commit_registration` performs an
  infallible commit using `NativeStreamingRegistry::register_prevalidated`;
  fallible-looking inputs are precomputed before registry mutation and no
  cleanup-unregister call or discarded status remains in the registration path.
- A native registration failure returns before Rust state is taken. Rust
  validation failure returns before native state is mutated.
- Release paths remain unchanged; this campaign does not alter existing
  `release_expert_buffer` ordering or bind/unbind rollback status behavior.

### 1.2 Incomplete `ExpertStore` defensive cleanup

- `ExpertStore::validate_and_register` now preflights all expected fallible checks
  and retains its defensive post-commit consistency check for the standalone
  store path. Its rollback helper explicitly releases the registry entry, removes
  the newly inserted slice, and removes only a newly inserted `specs` entry while
  preserving a pre-existing spec. Rollback release failure is returned as an
  explicit error and leaves metadata for the registry entry it could not prove
  removed; it is never ignored.
- `validate_and_register` is used by standalone `GpuExpertStreaming`.
  `ContextGpuExpertStreaming` uses the preflight/commit split so no recoverable
  step follows native registration.

### 1.3 Native stream FFI guard

- `llama_stream_ffi_guard` in `src/llama-context.cpp` (native patch 0007) is now a
  function template (`template <typename Fn>`) instead of accepting
  `const std::function<int32_t()> &`. Wrapper lambda construction can therefore
  no longer allocate before the guard's `try` block. The inner
  `mutate_stream_resource` callback conversion remains inside the guarded region
  and an allocation there is translated to `LLAMA_STREAM_ALLOCATION_FAILED`.
- No public API, C ABI, layout, contract version or upstream pin changed.

## 2. Resulting guarantees

- **Model registration:** every expected fallible Rust condition is checked before
  native registration; native failure leaves Rust mirror, `specs`, `slices`,
  runtime owner, and caller buffer ownership unchanged; native success is followed
  by an infallible fail-closed Rust commit (Rust allocation failure aborts; no
  recoverable post-native error path exists).
- **Standalone registration:** preflight + commit has the same no-mutation-on-
  validation behavior; defensive post-check cleanup restores new spec/slice/
  registry state, preserves pre-existing specs, and reports cleanup failures.
- **Retry/generations:** failed validation or native registration does not consume
  the candidate `resource_id`/generation; a valid retry succeeds. Reusing a
  released exact generation is rejected; a fresh generation succeeds.
- **Cleanup failure:** the former ignored native unregister cleanup is removed by
  construction. Defensive Rust rollback release failure is explicit; deterministic
  wrong-generation release fails without mutating state and retry succeeds.

## 3. Regression tests added

### Rust unit tests (`crates/forge-core/src/gpu/expert.rs`)

1. `expert_store_registration_preserves_generation_and_release_history`
   — duplicate live resource/generation, same-spec multi-slice, metadata mismatch,
   released-generation rejection, fresh-generation retry, full release/spec cleanup.
2. `expert_store_shutdown_rejects_registration_without_mutation`
   — shut-down registry rejects before state mutation.
3. `expert_store_preflight_rejects_corrupt_bound_metadata_without_mutation`
   — preflight detects bound registry metadata inconsistency with no mutation.
4. `expert_store_defensive_cleanup_removes_new_spec_slice_and_registry_entry`
   — forced defensive post-check failure removes newly inserted `specs`, `slices`
   and registry entry while preserving pre-existing bound state.
5. `expert_store_defensive_cleanup_preserves_preexisting_spec`
   — valid bound state passes preflight; rollback preserves an existing spec and
   removes only the failed new slice/registry entry.
6. `expert_store_cleanup_failure_is_explicit_and_retains_metadata`
   — deterministic registry-release failure during rollback returns an error and
   does not drop metadata for a resource still held by the registry.

### RTX 3050 hardware test (`crates/forge-core/tests/cuda_expert_streaming_real.rs`)

`native_cuda_model_expert_registration_preflight_native_failure_and_retry` verifies
on the tiny-qwen2moe model/context:

- successful baseline registration/state counts and owner view count;
- duplicate live resource ID and metadata mismatch fail in Rust with native and
  Rust counts and owner view count unchanged (no unintended native registration);
- released exact generation rejected; fresh generation succeeds and releases;
- native failure (`NotFound`) for a missing routed tensor leaves both sides empty
  and does not leave a stale Rust spec (a mismatched-shape retry still reaches
  native `NotFound` rather than Rust metadata mismatch), and the same
  `resource_id`/generation retries successfully;
- wrong-generation release fails without state loss and the correct release retries
  to zero counts/views.

### Native deterministic allocation-failure harness

`tools/native_stream_ffi_alloc_test.cpp` via
`scripts/test-native-stream-ffi-alloc-failure.sh`:

- fails the first C++ allocation while calling the 4-reference
  `llama_context_streaming_resource_info` wrapper; the call returns
  `LLAMA_STREAM_NOT_FOUND` with no allocation/escape (this call failed with
  `allocation failure escaped the C ABI` against the pre-fix CUDA build);
- fails an allocation inside the guarded inner `stream_unregister_resource`
  callback and verifies `LLAMA_STREAM_ALLOCATION_FAILED` is returned with no
  escaped exception.

Existing `tools/native_paged_kv_alloc_test.cpp` regression was rerun and passes.

## 4. Validation results

| Check | Result | Evidence |
|---|---|---|
| `native_patches.py hash-check` | 14 patch hashes verified | `logs/hash_check.log` |
| `verify-applied /var/tmp/forge-n23/pin/src` | all 30 applied files match manifest | `logs/verify_applied.log` |
| `verify-series` | 14 patches reproduce 30 files from `b13531` | `logs/verify_series.log` |
| `verify-native-pin.sh` | pin and series match manifest | `logs/verify_native_pin.log` |
| Native CPU build | passed | `logs/native_cpu_build.log` |
| Native CUDA 13.5 `llama` target build/link | passed (incremental reuse of content-identical objects; changed `llama-context.cpp`/`llama-kv-cache.cpp` relinked) | `logs/native_cuda_target_build.log` |
| Stream FFI allocation harness CPU/CUDA build | PASS / PASS | `logs/native_stream_ffi_alloc_cpu.log`, `logs/native_stream_ffi_alloc_cuda_build.log` |
| Paged KV allocation harness regression | PASS | `logs/native_paged_kv_alloc_regression.log` |
| ExpertStore unit tests | 6 passed / 0 failed | `logs/expert_store_unit_tests.log` |
| Workspace CPU tests (MSRV Rust 1.88, CPU build) | 554 passed / 0 failed / 79 ignored | `logs/workspace_cpu.log` |
| Workspace CPU tests under CUDA build | 554 passed / 0 failed / 79 ignored | `logs/workspace_cuda_build.log` |
| Strict Clippy (`-D warnings`) / fmt / rustdoc | passed (Rust 1.100.1; fmt clean) | `logs/clippy_strict.log`, `logs/rustdoc.log` |
| RTX 3050 new registration test | 1 passed / 0 failed | `logs/hw_expert_registration.log` |
| RTX 3050 `cuda_expert_streaming_real` full file | 6 passed / 0 failed | `logs/hw_cuda_expert_streaming_real.log` |
| RTX 3050 `cuda_expert_demand_streaming_real` full file | 5 passed / 0 failed (expected panic-path test output is the test's deliberate panic assertion) | `logs/hw_cuda_expert_demand_streaming_real.log` |

Evidence classes: source inspection, deterministic test-only allocation failure,
CPU unit/integration regression, compiled CUDA target, and targeted RTX 3050
CUDA hardware validation are reported separately above. No claim of real-model
inference, NemoChonk, multi-GPU, CUDA driver-failure/device-loss reliability,
quantized paged-KV, async-pipeline overlap, or manual validation is made.
`Manual validation: NOT TESTED.`

## 5. Native patch / manifest changes

- Upstream pin unchanged: `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (`b13531`).
- Series remains **14 patches / 30 changed files**.
- Manifest SHA-256 changed from
  `5841c2bf3a63a229c48b2f37c2a60bf799a8364c5417dcc688a84df6e5e86bae` to
  **`f496f358c815475f6216991f1b5ef0d6eb0d9a6303e37de510f8cafa811af56a`**.
- Patch 0007 (`085cb66e54c577713f90a4d05aeeef05b12995b653a2125cf6d297ebb334abc5`)
  now contains the templated stream guard in `src/llama-context.cpp`.
- Patches 0012/0013 were regenerated for downstream `llama-context.cpp` blob index
  and hunk-line-offset updates; their `+/-` payloads are unchanged.
- Applied `src/llama-context.cpp` SHA-256:
  `210707682e389e55701f4dc933f143e606a4b898b3807e0662c51dc03c020a79`;
  `src/llama-kv-cache.cpp` unchanged at
  `c5b31f0cd049fa8839323c87c3868f0761f8867d8a3dcdcee0de8d841ba11426`.
- All other patches/applied files unchanged from baseline.

## 6. Git and coordination state

- Branch: `campaign/fc-n14-expert-registration`; baseline public/main
  `a0a826abae9d2b7d087082cbdada5a8239b689ff`; implementation commit
  `87c1a6f57ef6cb3aa15d5c5386e61f6b0366f870`; evidence/docs commit follows on the
  same branch.
- Worktree expected clean after docs commit; **local/unpublished**, no push or
  remote branch; public Project status/#14/Hub were not modified during this
  implementation campaign.
- Coordination note for later publication/review (not applied here): issue #14 is
  the separate OOS-1 follow-up; this local change addresses its registration
  ordering/guard/spec-cleanup scope and remains ready for independent review.
- Remaining limitations/follow-ups: release-path ordering in
  `ContextGpuExpertStreaming` and unrelated bind/unbind rollback status handling
  are unchanged; CUDA registration allocation failure and cleanup failure are not
  hardware-injected (covered by deterministic store/FFI tests and source);
  real-model/NemoChonk/multi-GPU/manual paths remain untested.
