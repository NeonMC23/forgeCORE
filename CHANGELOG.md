## Unreleased — FC-PAGED-KV-ARCHITECTURE-EXPANSION NemoChonk gate findings and GPT-NeoX paged-KV validation (2027-01-01)

### Added / fixed

- **Architecture capability gate (`86048a1`, native patch 0018):**
  `llama_arch_supports_paged_kv` centralizes model-level paged-KV admission in
  `llama-model.cpp` and is used by `llama-context.cpp`, `llama-kv-cache.cpp`
  and `create_memory`. Eligible architectures remain standard-attention
  `llama`/`qwen2`/`qwen2moe` and now include `gptneox` after actual artifact
  and fixture validation; explicit rejections fail closed for nextn/MTP layers
  and separate indexer/sparse-attention caches. No model-name checks.
- **NemoChonk finding:** the real 40-layer NemoChonk artifact is a recurrent
  SSM/Gated-DeltaNet + attention hybrid (32 layers with zero KV heads, 8
  attention layers with 16 heads/1 KV head/head dim 256, no RoPE) with a
  separate K-only sparse QSA indexer cache (4 heads, key length 128, top-k
  2048) in `llama_memory_hybrid_idx`. It rejects model-level paged-KV
  fail-closed (`paged KV execution is not supported for architecture
  nemochonk`); a gate-bypass diagnostic also rejects the separate
  indexer/sparse-attention cache. The next viable path is existing non-paged
  hybrid contiguous memory with CPU/CUDA placement and MoE cache; model-level
  paged-KV needs a separate hybrid paged-memory/indexer contract.
- **Flash numerical parity (`86048a1`, native patch 0019):** real GPT-NeoX-20B
  exposed flash-attention paged CPU divergence (~0.63) while no-flash was
  exact. Patch 0019 matches the baseline's AVX-512/AVX2 F16/F32 vector FMA V
  accumulation (scalar fallback), F32-to-F16 graph cast for F32 V and
  FMA-contracted softmax sum update. Real GPT-NeoX-20B now matches
  `0.000000000` across flash/no-flash F16/F32; Qwen2.5 remains exact.
- **GPT-NeoX fixture and tests (`594f620`):** deterministic
  `tiny-gptneox.gguf` (2 layers, fused QKV, partial RoPE 4/8, parallel
  residual, F32) exercises CPU F32/F16/BF16 flash/no-flash paged parity and
  RTX 3050 model-level CUDA paged-KV; `FORGE_TEST_MODEL_GPTNEOX` overrides it.
  `real_model_artifacts` out-of-scope test now treats `gptneox` as in scope.

### Validation

- Native provenance upstream `b13531` unchanged, **19 ordered patches / 30
  changed files**, manifest SHA-256
  `5db2fecc52d1099b815a346d77540f1bc68e28c0502b6a76d41f55cbabb390d0`
  (patch 0018 `45ac393e...`, patch 0019 `1b3d0b5e...`).
- Real GPT-NeoX-20B CPU `paged_kv_native_real` all four cases `0.000000000`
  prompt/next; real Qwen2.5 CPU paged/streaming and RTX 3050 model-level CUDA
  paged-KV revalidated (`cuda_paged_kv_real` **7/0**); tiny GPT-NeoX CPU/CUDA
  F32/F16/BF16 passed; `paged_kv_execution` **12/0**;
  `cuda_paged_kv_ownership_real` **10/0**; `scripts/verify.sh --cuda` exit 0.
- NemoChonk and DeepSeek real artifact paged-context gate tests reject
  fail-closed with verbose native architecture errors; CPU/CUDA-linked
  workspace **623 passed / 0 failed / 105 ignored** top-level each across 62
  summaries (all numbered blocks 640/0/105). Rustfmt/docs/fixtures/native-pin/
  hash/diff pass; standard Clippy same pre-existing warnings and strict
  `-D warnings` same 7 pre-existing library diagnostics. Full NemoChonk/
  DeepSeek/GPT-NeoX-20B GPU residency is blocked by 4 GiB VRAM; end-to-end
  generation/quality/performance/manual validation **NOT TESTED**. See
  [`docs/evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md`](docs/evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md).

## Unreleased — FC-REAL-MODEL-VALIDATION actual GGUF and GPU paged-KV validation (2026-12-31)

### Fixed / added

- **GGUF inspection (`b8a0774`):** `QuantFormat::from_dtype` now accepts the
  existing `Q5_0` variant (fixing real DeepSeek Q5_0 rejection); additive
  `TensorDescriptor::storage_geometry()` exposes checked `BlockSpec` geometry
  for all `QuantFormat` formats plus MXFP4 (32 values / 17-byte `block_mxfp4`:
  E8M0 exponent + 16 packed E2M1 bytes) without extending the exhaustive
  `QuantFormat` enum. `TensorDescriptor::quant_format()` remains the
  `QuantFormat` mapping (`Err` for MXFP4, documented/tested). NemoChonk both
  shards (1,048 tensors; 598 F32/394 Q8_0/56 MXFP4), DeepSeek (377 tensors) and
  Qwen2.5 (339) now inspect with checked ranges.
- **CPU paged-KV arithmetic parity (`35498cc`):** additive native patch 0017
  (`src/llama-kv-cache.cpp` only; manifest **17 patches / 30 files**
  `3fb01a724d1d60d63180556d6c6865e1090c952fe9b40e48cdb3240181fb24ea`,
  upstream `b13531` unchanged) aligns paged CPU attention with current baseline
  kernels (F32 Q/softmax weights for F16 KV, mixed F16×F32/BF16×BF16 dots,
  graph-equivalent F32→F16 flash cast, F32 flash V accumulation). Real Qwen2.5
  CPU paged-KV parity became exact (`0.000000000`) across flash/no-flash
  F16/F32 after previously diverging (~0.52 on flash/F16).
- **Real-artifact harness:** additive `crates/forge-core/tests/real_model_artifacts.rs`
  opt-in inspection, bounded CPU decode, out-of-scope paged-KV gate rejection
  and bounded partial CUDA offload tests (`FORGE_REAL_GGUF_MODEL`).

### Validation

- Actual NemoChonk/DeepSeek/Qwen2.5 artifact inspection, native CPU load and
  bounded one-token decode; NemoChonk MXFP4 CPU external dynamic expert /
  dense+expert streaming `2/0` and DeepSeek control `2/0`; NemoChonk RTX 3050
  one-layer partial CUDA offload (`CUDA0` 855,650,432 B, finite argmax 1035);
  NemoChonk/DeepSeek paged-KV gates reject fail-closed.
- Real Qwen2.5 `paged_kv_native_real` `0.000000000` parity, `paged_kv_real`
  `1/0`, `streaming_native_real` dense+paged `1/0`, `paged_kv_execution`
  `11/0`; RTX 3050 `cuda_paged_kv_real` **6/0** (including real Qwen2.5 CUDA
  model-level paged-KV), `cuda_paged_kv_ownership_real` **10/0**,
  `scripts/verify.sh --cuda` exit 0.
- CPU/CUDA-linked workspace **622 passed / 0 failed / 104 ignored** top-level
  each across 62 summaries; rustfmt/docs/fixtures/native-pin/hash/diff pass;
  standard Clippy same pre-existing warnings, strict `-D warnings` blocked on
  same 7 pre-existing library diagnostics. Full NemoChonk/DeepSeek GPU/paged
  execution is blocked by 4 GiB VRAM and native architecture scope; end-to-end
  generation/quality/performance/manual validation **NOT TESTED**. See
  [`docs/evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md`](docs/evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md).

## Unreleased — FC-CONTEXT-RETIREMENT Context paged-copy ownership and teardown validation (2026-12-31)

### Investigation / validation

- **No new Context API or ownership machinery (`c07baad`):** source-grounded
  ownership trace and RTX 3050 tests confirm `Context::gpu_paged_kv_copy_block`
  returns an intentionally caller-owned, unassociated
  `GpuPagedKvCopyOperation` that independently retains its R12
  transfers/fence, operation/read/write leases over registered-view payloads
  and keepalive, and pre-image scratch leases. `Context::drop` returns no
  success status and only drops Context-local llama/store references, so it
  cannot destroy resources retained by an unresolved operation. No Context
  tracker/registry/shutdown API, C layout, native pin or existing session
  retirement behavior changed. Added `Context` ownership documentation,
  deterministic unassociated wrong-thread queue Drop coverage and three RTX
  teardown-order tests (Context drop while pending, owner drain before Context
  drop, queue drop before Context).
- CPU and CUDA-linked workspace **619 passed / 0 failed / 100 ignored** each
  across 61 top-level summaries (58 test binaries + 3 doc-test blocks); targeted
  RTX 3050 suites **62/0** across 11 suites (including `cuda_paged_kv_ownership_real`
  **10/0**); ignored expert-transfer lib tests **3/0**; `scripts/verify.sh --cuda`
  exit 0; rustfmt/docs/fixtures/native-pin/hash/diff checks pass; standard
  Clippy exit 0 with the same 7 pre-existing library warning lines + 1
  ownership-test warning, strict `-D warnings` remains blocked by those 7
  pre-existing diagnostics. External-model Qwen2.5 test filtered
  (`FORGE_PAGED_KV_MODEL` unset); manual/real-model/benchmark validation and
  hardware fault injection are **NOT TESTED**. See
  [`docs/evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md`](docs/evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md).

## Unreleased — FC-SESSION-RETIREMENT session retirement coordination and shutdown gating (2026-12-31)

### Added

- **Additive session retirement contract (`4a7d38a`, `4f2b941`):**
  `GPU_SESSION_RETIREMENT_CONTRACT_VERSION = 1` and
  `GpuSessionRetirementObservation`; `retirement_observation()` and retryable
  `try_shutdown(&mut self)` on `GpuDenseStreaming`, `GpuExpertStreaming` and
  `GpuPagedKv`. Handles created by those sessions carry an internal
  owner-thread tracker association; retiring them through any
  `GpuOwnerRetirementQueue` updates the session tracker. `try_shutdown` /
  `shutdown` return `Busy` while associated retirement is pending and
  `DeviceUnavailable` after failed-retained retirement; rolled-back and
  completed terminal retirement is clear. `try_shutdown` leaves the session
  intact on refusal for repeated attempts; consuming `shutdown(self)` delegates
  through the same gate but consumes on refusal. `safety_observation().can_shutdown`
  reflects the retirement gate. Queue/session lifetimes remain independent and
  wrong-thread access/Drop fails closed; no session-owned queue, background
  worker, unsafe `Send`/`Sync`, existing signature/C layout/contract-version or
  native patch/pin change. Sessions not using retirement are unchanged.

### Validation

- CPU and CUDA-linked workspace **618 passed / 0 failed / 97 ignored** each
  across 61 top-level summaries (58 test binaries + 3 doc-test blocks); targeted
  RTX 3050 suites **59/0** across 11 suites (including new dense pending
  retirement gate / repeated `try_shutdown` / consuming-shutdown refusal and
  queue-outlives-session test, updated paged pre-image/lease retirement gate,
  and expert session association); ignored expert-transfer lib tests **3/0**;
  `scripts/verify.sh --cuda` exit 0; rustfmt/docs/fixtures/native-pin/hash/
  diff checks pass; standard Clippy exit 0 with the same 7 pre-existing library
  warning lines + 1 ownership-test warning, strict `-D warnings` remains blocked
  by those 7 pre-existing diagnostics. External-model Qwen2.5 test filtered
  (`FORGE_PAGED_KV_MODEL` unset); owner-thread queue drain is still required, no
  automatic background drain or session-owned queue is claimed, manual/
  real-model/benchmark validation **NOT TESTED**. See
  [`docs/evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md`](docs/evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md).

## Unreleased — FC-TRANSFER-RETIREMENT owner-thread retirement for non-Send ggml handles (2026-12-31)

### Added

- **Additive owner-thread retirement contract (`c86c646`, `2bcb976`, `e733d19`):**
  `GPU_OWNER_RETIREMENT_CONTRACT_VERSION = 1`, `GpuOwnerRetirementQueue`
  (`!Send + !Sync`), `GpuOwnerRetirementOutcome` (`PendingOwnerThreadDrain`,
  `CompletedAndReleased`, `FailedRolledBackAndReleased`, `FailedRetained`) and
  `GpuOwnerRetirementObservation`. `retire_async_operation`,
  `retire_async_tensor` and `retire_paged_kv_copy` perform one nonblocking
  completion poll and retain pending `GpuAsyncOperation`/`GpuAsyncTensor`/
  `GpuPagedKvCopyOperation` handles with their fences, leases, tensors,
  pre-images and backing memory. `drain()`/`try_shutdown()` on the owner thread
  release completed/rolled-back work or dispose failed-retained work through
  existing fail-closed `Drop`; wrong-thread access and Drop fail closed;
  queue Drop on the owner thread preserves existing safe handle Drop. No
  unsafe `Send`/`Sync`, background ownership of non-`Send` ggml handles,
  existing signature/C layout/contract-version or native patch/pin change.

### Validation

- CPU and CUDA-linked workspace **614 passed / 0 failed / 96 ignored** each
  (61 top-level summaries: 58 test binaries + 3 doc-test blocks; nested child
  blocks 631/0/96); targeted RTX 3050 suites **58/0** across 11 suites
  (including pending dense retirement with session shutdown and paged-copy
  pre-image/lease retention); ignored expert-transfer lib tests **3/0**;
  `scripts/verify.sh --cuda` exit 0; rustfmt/docs/fixtures/native-pin/hash/
  diff checks pass; standard Clippy exit 0 with the same 7 pre-existing
  library warning lines + 1 ownership-test warning, strict `-D warnings`
  remains blocked by those 7 pre-existing diagnostics. External-model Qwen2.5
  test filtered (`FORGE_PAGED_KV_MODEL` unset); owner-thread drain is required
  and queue destruction before completion is not nonblocking; background
  retirement of non-`Send` handles, manual/real-model/benchmark validation is
  **NOT TESTED**. See
  [`docs/evidence/FC_TRANSFER_RETIREMENT_2026-12-31/README.md`](docs/evidence/FC_TRANSFER_RETIREMENT_2026-12-31/README.md).

## Unreleased — FC-TRANSFER-CANCELLATION explicit cancel and abandon contract (2026-12-31)

### Added

- **Additive cancellation/abandonment contract (`224316a`):**
  `GPU_CANCELLATION_CONTRACT_VERSION = 1`, `GpuCancellationOutcome` (pre-submission
  cancellation, safe pre-submission cleanup/release, non-interruptible pending
  request, completed-before-cancellation, abandoned-pending-completion,
  rolled-back failure and fail-closed retained failure),
  `GpuCancellationRequest` atomic pre-submission token and generic
  `GpuCancellableSubmission<T>`. `GpuRuntime::submit_transfer_cancellable` and
  `submit_expert_transfer_cancellable` accept pre-submission cancellation without
  pretending an enqueued CUDA operation can be interrupted.
- **Outcome-aware cancellation across handles:** `request_cancel()` on
  `GpuTransfer`, `GpuExpertTransferJob`, `GpuAsyncOperation`, `GpuAsyncTensor`
  and `GpuPagedKvCopyOperation`; new `GpuPagedKvCopyOperation::{request_cancel,
  cancel}`; native `fgpu_transfer_cancel` polls completion before classifying;
  expert-job and async cancellation polls completion before returning
  non-interruptible.
- **Explicit caller abandonment:** `GpuTransfer::abandon` and
  `GpuExpertTransferJob::abandon` return immediately for pending work and move
  ownership to provider background observers that retain reservations,
  handles, fences and memory until completion or fail-closed failure. Already
  completed/failed work returns its terminal outcome. `GpuExpertTransferJob`
  is move-safe for provider retirement.

### Fixed

- **Deferred-release timeout overflow (`2167c86`):**
  `NativeStreamingReleaseCompletion::wait_timeout` now uses checked deadline
  arithmetic and returns `InvalidArgument` instead of panicking.

### Validation

- CPU and CUDA-linked workspace **604 passed / 0 failed / 93 ignored** across 61
  top-level binaries each; targeted RTX 3050 suites **56/0** across 11 suites
  (including new pre-submission token, completion-race and 64 MiB pending
  abandonment tests); ignored expert-transfer lib tests **3/0**;
  `scripts/verify.sh --cuda` exit 0; rustfmt/docs (links checked after final
  docs update)/fixtures/native-pin/hash/diff checks pass; standard Clippy exit
  0 with the same 7 pre-existing library warning lines, strict `-D warnings`
  remains blocked by those pre-existing diagnostics. External-model Qwen2.5
  test filtered (`FORGE_PAGED_KV_MODEL` unset); manual/real-model/benchmark
  validation is **NOT TESTED**. In-flight CUDA cancellation and nonblocking
  abandonment of non-Send ggml lease/tensor handles remain unsupported and
  explicitly documented. See
  [`docs/evidence/FC_TRANSFER_CANCELLATION_2026-12-31/README.md`](docs/evidence/FC_TRANSFER_CANCELLATION_2026-12-31/README.md).
  (The FC-TRANSFER-RETIREMENT section above adds an explicit owner-thread retirement queue for those non-`Send` handles; background ownership remains unsupported.)

## Unreleased — FC-TRANSFER-LIFECYCLE endpoint reservation and timeout hardening (2026-12-31)

### Fixed

- **Atomic exclusive transfer endpoint reservation (`92576c4`):** native
  `Resource` tracks `job_reservations` separately from `handle_refs`;
  `fgpu_buffer_retain` atomically requires a base allocation, sole caller
  handle, no views/reservations/active operations/leases/bindings, no drop and
  healthy safety state. Additive internal `forge-staging` symbols
  `fgpu_buffer_release_retained` and `fgpu_transfer_submit_reserved` preserve
  reservation state across caller-handle drop and limit the reserved
  submission path to the expert job. Generic transfers, bindings, leases,
  views, host read/write and strict release reject reserved endpoints with
  `Busy`. Added deterministic CPU reservation regression and RTX 3050
  two-thread barrier concurrency/generic-op rejection coverage.
- **Overflowing wait-timeout panic fix (`3b26f1d`):** `GpuEvent::wait_timeout`,
  `GpuTransfer::wait_timeout`, `GpuPagedKvCopyOperation::wait_timeout` and
  `GpuAsyncOperation::wait_timeout` now use checked deadline arithmetic and
  return `GpuError::InvalidArgument` instead of panicking on large durations.
  Added CPU event/transfer and async/paged unit coverage.

### Validation

- Executed 2026-12-31 on isolated CPU/CUDA builds at unchanged `b13531` + 16
  patches / 30 files and RTX 3050: CPU and CUDA-linked workspace **593 passed /
  0 failed / 91 ignored** each; targeted RTX 3050 suites **54/0**; ignored
  expert-transfer lib tests **3/0**; `scripts/verify.sh --cuda` exit 0;
  rustfmt/docs (900 links/164 files/0 missing)/fixtures/native-pin/hash/diff
  checks pass. Standard Clippy exit 0 with pre-existing warning lines; strict
  `-D warnings` remains blocked by the same 7 pre-existing library diagnostics.
  External-model Qwen2.5 test was filtered (`FORGE_PAGED_KV_MODEL` unset);
  manual/real-model/benchmark validation is **NOT TESTED**. See
  [`docs/evidence/FC_TRANSFER_LIFECYCLE_2026-12-31/README.md`](docs/evidence/FC_TRANSFER_LIFECYCLE_2026-12-31/README.md).

## Unreleased — Full FC-PAGED-KV CPU/CUDA/RTX 3050 validation (2026-12-31)

### Fixed

- **CPU context CUDA event-interop classification (`6fe9a7d`):** a CUDA-enabled
  native build can expose a CUDA scheduler compute entry in
  `Context::memory_breakdown()` even for a CPU-loaded context;
  `validate_context_cuda_device` now gates on `self.uses_gpu()` before scanning
  backend ordinals so CPU contexts return the documented
  `GpuError::Unsupported` instead of `InvalidArgument`.
- **Retained-handle release eligibility (`dc56d64`):** native
  `fgpu_buffer_get_info` now reports `release_eligible = false` when
  `handle_refs > 1` (including job-retained handles), matching true release
  blocking conditions; duplicate pending expert-transfer endpoint submission
  is rejected as `Busy` as specified. Added CPU regression
  `retained_job_handle_marks_buffer_not_release_eligible`.
- **Expert-transfer accounting test race (`2b8a296`):** the hardware
  multi-job test now asserts the truthful invariant that two submitted
  operations are accounted exactly once as completed + inflight (submission
  polling can promote a fast copy), without weakening duplicate-rejection,
  retention, ordering, completion or shutdown assertions.

### Validation

- Complete B1/FC-PAGED-FORK-01, B2, B3, D08, D09 and D10 series validated on
  isolated fresh native trees at exact upstream `b13531`
  `517de4be6d22b2a9d6612a384d8d4520ba519cd5` + 16 patches / 30 files (manifest
  `68576294...`) and RTX 3050: CPU and CUDA-linked workspace **589 passed / 0
  failed / 90 ignored** across 61 top-level binaries each; 53 targeted RTX
  3050 GPU tests passed / 0 failed; `sh scripts/verify.sh --cuda` exit 0;
  rustfmt/docs (832 links/161 files/0 missing)/fixtures/native-pin/diff checks
  passed. Standard Clippy exit 0 with pre-existing warnings; strict `-D
  warnings` remains blocked on 7 pre-existing library diagnostics.
  External-model `native_cuda_model_paged_kv_qwen25_real_prefill_decode_append`
  was not run (`FORGE_PAGED_KV_MODEL` unset); manual/real-model/performance
  validation is **NOT TESTED**. See
  [`docs/evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](docs/evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

# Changelog

All notable changes to forgeCORE are recorded here. The crate versions are kept
in lockstep at `0.1.0` until the first release tag is created; see
[`docs/API_COMPATIBILITY.md`](docs/API_COMPATIBILITY.md) for the compatibility
and release policy.

## Unreleased — FC-PAGED-KV-D10 Pressure-aware transaction scratch reclamation (2026-12-31)

### Added

- **Bounded OOM reclamation (additive contract version 1, no native/API break):**
  `CUDA_PAGED_KV_PRESSURE_RECLAMATION_CONTRACT_VERSION = 1` and additive
  `GpuPagedKvScratchObservation` counters `allocation_retries`,
  `allocation_retry_failures`, `pressure_reclaim_events`,
  `pressure_reclaimed_buffers`, `pressure_reclaimed_bytes`. On typed
  `GpuError::OutOfMemory` only, `GpuScratchPool::acquire` reclaims idle cached
  buffers matching the requested device/placement outside the pool lock and
  performs one bounded allocation retry. Non-OOM/device-state failures never
  retry; active/forgotten/quarantined/transaction-retained buffers are never
  reclaimed; D08 staging/fail-closed and D09 lease/cache guarantees remain
  unchanged.

### Validation

- **NOT EXECUTED under explicit constraint:** compilation, tests, Clippy,
  benchmarks, ABI probes, native patch replay/build, verification scripts and
  GPU workloads were not run; new unit/failure-injection tests are unexecuted.
  No measured VRAM or performance claim. See
  [`docs/PAGED_KV_PRESSURE_RECLAMATION.md`](docs/PAGED_KV_PRESSURE_RECLAMATION.md)
  and
  [`docs/evidence/FC_PAGED_KV_D10_2026-12-31/README.md`](docs/evidence/FC_PAGED_KV_D10_2026-12-31/README.md).

## Unreleased — FC-PAGED-KV-D09 Transactional scratch resource management (2026-12-31)

### Added

- **Bounded reusable scratch pool (additive contract version 1, no native
  patch/ABI change):** `CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION = 1`,
  non-exhaustive `GpuPagedKvScratchObservation`,
  `GpuPagedKv::scratch_pool_observation` /
  `Context::gpu_paged_kv_scratch_pool_observation`, and
  `set_scratch_cache_limit` / `set_gpu_paged_kv_scratch_cache_limit`.
  D08 paged-KV pre-images now lease exclusive runtime-owned device-local
  scratch buffers from a bounded per-session pool (default 64 MiB / 32 idle
  buffers) instead of allocating fresh K/V buffers per transaction. Best-fit
  compatible buffers are reused; active leases are never shared and remain
  retained through async completion or rollback. Staging fully overwrites the
  requested range and restore rejects unstaged/undersized entries before any
  destination write; allocation failure returns before destination mutation.
  Fail-closed forgotten preimages never recycle leases. Existing public
  signatures/layouts, B1/B2/B3/D08 contracts, `FailedRolledBack` versus
  `FailedRetained`/`ProcessRestart` semantics and native 16-patch/30-file
  provenance are preserved.

### Validation

- **Executed CPU validation (2026-12-31):** separated temporary 16-patch CPU
  native tree: `cargo check --workspace --all-targets` exit 0; Clippy exit 0
  (pre-existing warning patterns only); scratch unit 6/0, paged-KV unit 3/0,
  context mirror unit 4/0, paged-KV CPU contract 3/0, API contract 6/0;
  `forge-core --lib` 222/0/5; workspace 583/0/90 across 61 top-level test
  binaries. **CUDA/GPU hardware tests, hardware failure injection, benchmarks
  and manual validation NOT EXECUTED / NOT TESTED.** See
  [`docs/PAGED_KV_TRANSACTIONAL_SCRATCH.md`](docs/PAGED_KV_TRANSACTIONAL_SCRATCH.md)
  and
  [`docs/evidence/FC_PAGED_KV_D09_2026-12-31/README.md`](docs/evidence/FC_PAGED_KV_D09_2026-12-31/README.md).

## Unreleased — FC-PAGED-KV-COMPILE-25 B2 mirror-integrity compile correction (2026-12-31)

### Fixed

- **Compile validity of B2 mirror-integrity code (forgeCORE issue #25):**
  `map_paged_status` now accepts any `&str` operation label instead of
  requiring `&'static str`, matching B2's borrowed operation labels and the
  owned `GpuError` messages. Initial registered-block/active-sequence
  mismatch checks now snapshot observation fields before passing
  `&mut observation` to `record_mirror_issue`, eliminating the borrow overlap
  while preserving detail strings, first-detail priority and `Inconsistent`
  verdicts. No public API, contract version, B1/B2/B3/D08 transaction/safety
  semantics, lease/retention/quarantine rule or native patch/ABI/pin changed.
- **Tests and all-target compile follow-up:** unit coverage in
  `context/gpu_paged_kv.rs` covers runtime operation labels, both initial
  count-mismatch detail paths and the matching-count coherent outcome. The
  follow-up commit also adds `Debug` derives to crate-private staged
  expert-group types used by test assertions, corrects the expert-group stale
  generation test input/expectation to `InvalidState`, and fixes two ignored
  ownership-test calls to unit-returning `Context::synchronize`; no public API
  or behavior changed.

### Validation

- **Executed CPU validation (2026-12-31):** against a separated temporary
  16-patch CPU native tree, `cargo check --workspace --all-targets` exit 0;
  Clippy exit 0 with 0 errors and 11 pre-existing warning lines; paged-KV unit
  tests 4/0, expert-group tests 14/0, paged-KV CPU contract 3/0,
  `public_api_contract` 6/0; `forge-core --lib` 215 passed / 0 failed / 5
  ignored; workspace 576 passed / 0 failed / 90 ignored across 61 test
  binaries; native pin/patches verified exit 0; rustfmt/diff/docs/fixture
  checks exit 0. See
  [`docs/evidence/FC_PAGED_KV_COMPILE_FIX_25_2026-12-31/README.md`](docs/evidence/FC_PAGED_KV_COMPILE_FIX_25_2026-12-31/README.md).
  **GPU/CUDA hardware validation remains deferred / NOT TESTED**; RAMforge
  adoption is a separate consumer step.

## Unreleased — FC-PAGED-KV-D08 Transactional copy and COW destination bytes (2026-12-28)

### Added

- **Transactional byte contract (additive version 1, no native patch/ABI
  change):** `CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1` and
  additive non-exhaustive `GpuOperationSafetyState::FailedRolledBack`. Existing
  `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1`, public signatures and C
  layouts are unchanged; native series remains 16 patches / 30 changed files.
- **Pre-image staging and verified restoration:** provider
  `GpuPagedKv::copy_block`/`Context::gpu_paged_kv_copy_block` and
  `cow_prepare_write`/`Context::gpu_paged_kv_cow_prepare_write` validate and
  lease all affected resources, stage device-local pre-images of every
  destination K/V range before any destination write, prove staging
  completion, track per-range dirty state during commit, commit COW metadata
  only after all payload copies, and restore only dirty ranges from pre-images
  on proven-quiescent failures. Restored failures return the original error
  with exact pre-operation destination bytes, unchanged sequence
  metadata/refcounts/mirror and `FailedRolledBack` safety (no quarantine);
  unproven quiescence/restoration enters explicit fail-closed quarantine with
  retained pre-images/leases. `host_staging_bytes` stays zero; runtime
  `d2d_bytes` includes pre-image/restoration copies.

### Validation

- **NOT EXECUTED in this campaign (deferred):** compilation, native replay/
  build, ABI probes, tests, benchmarks, hardware checks, GPU workloads and
  verification scripts were not run; new unit/contract and ignored RTX
  byte-restoration tests are unrun. Exact deferred commands, failure-injection
  requirements and unresolved risks are in
  [`docs/evidence/FC_PAGED_KV_D08_2026-12-28/README.md`](docs/evidence/FC_PAGED_KV_D08_2026-12-28/README.md)
  and contract details in
  [`docs/PAGED_KV_COW_BYTE_TRANSACTIONS.md`](docs/PAGED_KV_COW_BYTE_TRANSACTIONS.md).
  Manual validation **NOT TESTED**.

## Unreleased — FC-PAGED-KV-B3 Native expert group atomicity (2026-12-28)

### Added

- **Native expert group transaction (additive patch 0016 / C ABI):**
  `llama_context_stream_bind_expert_group` and
  `llama_context_stream_unbind_expert_group` validate the complete model-level
  expert group for one routed tensor under one context execution gate and model
  binding mutex, stage replace/unbind map/table state, commit all-or-nothing
  with one binding-generation increment, and return status/allocation failures
  with zero native state mutation. Existing single-resource streaming APIs and
  C layouts are unchanged; manifest advances to **16 patches / 30 changed
  files** on unchanged upstream `b13531` (patch 0016 SHA-256
  `3afbc3b6...`; manifest SHA-256
  `68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`).
- **Staged Rust provider commit (additive contract version 1):**
  `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`. `NativeStreamingRegistry`
  adds side-effect-free `prepare_bind_expert_group_replacing` /
  `prepare_unbind_group` plans and infallible generation-checked
  `commit_bind_expert_group` / `commit_unbind_group`. Model-level
  `Context::gpu_expert_bind_group` / `gpu_expert_unbind_group` (and callback
  demand/restore paths) issue one native group transaction, commit the
  prevalidated Rust plan only after native success, and quarantine fail-closed
  if the post-native Rust commit or native/Rust outcome counts cannot be
  proven. Legacy per-resource rollback remains only for non-atomic test
  backends; standalone `GpuExpertStreaming` registry-only group APIs reuse
  prepare+commit.

### Validation

- **NOT EXECUTED in this campaign (deferred):** compilation, native patch
  replay/build, ABI probes, tests, benchmarks, hardware checks, GPU workloads
  and verification scripts were not run; new unit tests, public contract
  assertion and ignored RTX group-atomicity test are unrun. Exact deferred
  commands and unresolved risks are in
  [`docs/evidence/FC_PAGED_KV_B3_2026-12-28/README.md`](docs/evidence/FC_PAGED_KV_B3_2026-12-28/README.md).
  Manual validation **NOT TESTED**; D08 was open at that publication
  (subsequently implemented in source by FC-PAGED-KV-D08, validation deferred).

## Unreleased — FC-PAGED-KV-B2 Context memory mutation integrity (2026-12-28)

### Added

- **Mutation-integrity contract (additive version 1, no native patch/ABI
  change):** `PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION = 1`,
  `MemoryMutationPolicy`, `MemoryMutationIntegrityObservation`,
  `Context::memory_mutation_integrity()`, `Memory::{mutation_policy,
  mutation_integrity, try_clear}`, `GpuPagedKvMirrorCoherence`,
  `GpuPagedKvMirrorIntegrityObservation`,
  `Context::gpu_paged_kv_mirror_integrity()` and
  `Context::gpu_paged_kv_sync_mirror()`.
- **Fail-closed guards:** while a model-level GPU paged-KV session is active,
  generic `Context::memory()` mutations return typed `memory error` refusals
  with zero native side effects and record rejected attempts; historical
  `clear()` keeps its `()` signature but performs no native mutation. Legacy
  host paged-KV bridge mutations/state copy/observe and generic context state
  serialization/import fail closed before native calls. `gpu_paged_kv_open`
  requires a clean native paged state.
- **Native/mirror coherence:** provider observations and mutations validate
  native/mirror registered-block and active-sequence counts, per-block resource
  generation/refcount/bound/immutable/byte-size and per-sequence generation/
  block count/capacity/committed-token bounds. Decode-owned committed-token lag
  (`mirror <= native`) is reported and reconciled by provider operations or
  `gpu_paged_kv_sync_mirror()`; structural disagreement fails with
  `GpuError::InvalidState` before native mutation. Native series remains 15
  patches / 30 changed files on `b13531` (manifest `5c5c61b4...`).

### Validation

- **NOT EXECUTED in this campaign (deferred):** compilation, native
  replay/build, ABI probes, tests, benchmarks, hardware checks, GPU workloads
  and verification scripts were not run; new ignored RTX guard test and public
  contract assertions are unrun. Exact deferred commands and unresolved risks
  are in
  [`docs/evidence/FC_PAGED_KV_B2_2026-12-28/README.md`](docs/evidence/FC_PAGED_KV_B2_2026-12-28/README.md).
  Manual validation **NOT TESTED**; at that publication B3/D08 remained open
  (subsequently implemented in source by FC-PAGED-KV-B3 and FC-PAGED-KV-D08
  respectively, validation deferred).

## Unreleased — FC-PAGED-FORK-01 populated GPU paged-KV sequence fork (2026-12-27)

### Added

- **Provider-owned populated model-level GPU paged-KV fork (additive contract
  version 1):** `CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION = 1` and
  native patch `0015-paged-kv-populated-sequence-fork.patch` add
  `llama_context_paged_kv_fork_sequence` / `paged_kv_fork_sequence`.
  `Context::gpu_paged_kv_fork_sequence` now queries native source
  committed-token facts, validates exact source/destination generations and
  mirror state, shares source block refs/cell membership atomically in native
  code (with staged table/ref maps and cell/head rollback on allocation
  failure), and commits destination mirror retentions/source committed tokens
  only after native success. Empty and populated sources and replacement of an
  existing destination mapping are supported. Existing
  `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1`,
  `CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION = 1`, signatures, C struct layouts
  and error prefixes are unchanged; B2 generic `Memory` mutation was still
  open at that publication (subsequently guarded in source by FC-PAGED-KV-B2,
  validation deferred), while B3 group atomicity and COW byte rollback remain
  open. Native series is now **15
  patches / 30 changed files**, manifest SHA-256
  `5c5c61b40f704689a19ca9deb3d26fb5c4d27011005d1883f3174cafda7ec0cf`,
  upstream pin unchanged (`b13531`).
- See [`docs/PAGED_KV_POPULATED_FORK.md`](docs/PAGED_KV_POPULATED_FORK.md) and
  [`docs/evidence/FC_PAGED_FORK_01_2026-12-27/README.md`](docs/evidence/FC_PAGED_FORK_01_2026-12-27/README.md).

### Validation

- **NOT EXECUTED in this campaign (deferred):** compilation, native patch
  replay/build, ABI/layout probes, unit/integration/hardware tests, Clippy and
  verification scripts were not run. A new ignored RTX populated-fork/COW
  continuation test is added but unrun; exact deferred commands and risks are
  in the evidence report. Manual validation **NOT TESTED**; RAMforge adoption
  not claimed.

## Unreleased — FC-N3.5-01 provider operation observation contract (2026-12-27)

### Added

- **Context operation observation (additive, contract version 1):**
  `CONTEXT_OPERATION_OBSERVATION_CONTRACT_VERSION = 1`,
  `ContextTimingSource`, `DecodeTiming`, `DecodeObservation`, `DecodeFailure`
  (`Display`/`Error`), `SynchronizeObservation`,
  `Context::decode_observed(&Batch)` and `Context::synchronize_observed()`.
  Measurements use explicit forgeCORE wrapper clock source; unavailable phases
  are `None`; decode failures return the original `Error` atomically with an
  immediate post-operation `GpuContextSafetyObservation`. Existing
  `decode`/`synchronize` signatures and behavior are unchanged and take no
  clock reading.
- **Expert-transfer observation (additive, contract version 1):**
  `GPU_EXPERT_TRANSFER_OBSERVATION_CONTRACT_VERSION = 1`,
  `GpuExpertTransferLifetimeObservation`,
  `GpuExpertTransferPhaseObservation`,
  `GpuRuntime::expert_transfer_lifetime_observation()` and
  `GpuExpertTransferJob::phase_observation()`. Lifetime wait/duration totals
  are distinct from bounded-history sums; queue phase is explicit `None`; raw
  provider wait/duration and completed-job copy/completion-wait views are
  exposed; retained-failure recovery is explicit (`ProcessRestart`, cleanup
  unsupported). Existing `GPU_EXPERT_TRANSFER_CONTRACT_VERSION = 1` stats and
  snapshots are unchanged.
- **Compatibility:** new public types are `#[non_exhaustive]`; no existing
  public item/error prefix/layout/native patch/manifest/pin/C ABI changed; no
  RAMforge/Studio dependency or source change. See
  [`docs/PROVIDER_OPERATION_OBSERVATION.md`](docs/PROVIDER_OPERATION_OBSERVATION.md).

### Validation

- **NOT EXECUTED in this campaign (deferred):** compilation, formatting,
  targeted/unit/workspace tests, Clippy, rustdoc and verification scripts were
  not run. New source tests are added for observed decode/synchronize,
  lifetime-vs-history distinction/phase splits and retained-failure
  observation; exact deferred commands and risks are in
  [`docs/evidence/FC_N3_5_PROVIDER_OPERATION_OBSERVATION_2026-12-27/README.md`](docs/evidence/FC_N3_5_PROVIDER_OPERATION_OBSERVATION_2026-12-27/README.md).
  Manual validation **NOT TESTED**; consumer adoption not claimed.

## Unreleased — FC-ASYNC-01 asynchronous expert-transfer job primitive (2026-12-23, local/unpublished)

### Added

- **Additive versioned contract:** `GPU_EXPERT_TRANSFER_CONTRACT_VERSION = 1`,
  `MAX_EXPERT_TRANSFER_HISTORY = 64`, `GpuExpertTransferJob`,
  `GpuExpertTransferJobId`, `GpuExpertTransferState`,
  `GpuExpertTransferSnapshot`, `GpuExpertTransferCapabilities`,
  `GpuExpertTransferStats`, `GpuTransferAccounting`, and
  `GpuRuntime::{submit_expert_transfer, expert_transfer_capabilities,
  expert_transfer_stats, expert_transfer_history, expert_transfer_record,
  transfer_accounting, runtime_epoch}`. Initial scope is owned
  runtime-minted pinned-host → owned device-local H2D on one runtime/device/
  owner thread. Borrowed host registrations, views, D2H/D2D/H2H, in-flight
  cancellation and publication/scheduler policy are explicit exclusions.
- **Job lifecycle and ownership:** pre-submission validation with no job side
  effects; explicit native handle retention + source-read/destination-write
  refs; provider-owned transfer stream and completion fence; submission always
  returns `Pending`; targeted `query`/`wait`/`wait_timeout`; provider-bound
  runtime epoch + monotonic job id/generation; pending `cancel` returns
  `CancellationUnsupported` and stays retained; timeout returns `NotReady`;
  post-submission failures become `FailedRetained`, arm the process safety
  latch and leak all ownership fail-closed; completed retentions release exactly
  once and destination is never implicitly published.
- **Shutdown/drain and bounded history:** runtime shutdown refuses `Busy` while
  any job is unresolved and succeeds after terminal proof/drain; pending Drop
  waits for completion proof; failed Drop leaks/refuses. Per-runtime terminal
  metadata history is bounded at 64 entries with eviction accounting; native
  terminal transfer operation metadata is released/pruned on completion with a
  4096-record hard cap while failed/quarantined records remain retained.
- **Completion-time accounting and native boundaries:** job-scoped
  submitted/completed/failed/unknown byte accounting and runtime
  `transfer_accounting` promoted only on native proof; additive native GPU
  runtime C ABI (`fgpu_buffer_retain`, `fgpu_transfer_release`,
  `fgpu_runtime_get_transfer_accounting`, `fgpu_runtime_operation_count`,
  `fgpu_transfer_accounting`) and binding refusal while a transfer operation is
  active. Existing public Rust APIs, layouts, contract versions and pinned
  llama.cpp series/manifest are unchanged (14 patches / 30 files).

### Fixed

- **Dense/expert/paged completion-time counters:** dense async matmul, expert
  async `MUL_MAT_ID`, and standalone paged-KV async/sync store/attention now
  promote consume/read/write counters only after proven completion/synchronize,
  exactly once; failed operations record zero; weighted paged per-block I/O is
  attached to the retained operation lease.
- **Event ownership validation (FC-ASYNC-F07):** `Context::{cuda_record_event,
  cuda_wait_for_event, cuda_record_completion_fence}` validate event activity,
  runtime incarnation epoch and CUDA device ordinal against the context before
  native interop, returning typed errors without quarantining healthy contexts.

### Validation and evidence

- Added deterministic CPU/synthetic and child-process tests for validation,
  lifecycle, timeout/cancel, retention/deferred drop, idempotence,
  accounting/history bounds, foreign/stale identity and shutdown
  refusal/drain/failure; weighted completion-I/O unit test; CPU transfer
  accounting contract test; RTX 3050 tests for H2D parity/ordering/validation,
  deferred release/history/native operation pruning, forced-quarantine failure
  injection/process latch/shutdown refusal, Context event mismatch rejection,
  and updated dense/expert/paged completion-time assertions.
- Workspace CPU tests **562 passed / 0 failed / 84 ignored** (top-level counts,
  CPU build, Rust 1.100.1), MSRV 1.88 check passed, strict CPU/CUDA Clippy and
  rustfmt passed, and **38** targeted RTX 3050 tests passed across the new job
  contract, failure injection/history unit tests, GPU foundation, async,
  dense/expert/demand/deferred-release/paged ownership and paged-KV suites.
  Evidence: `docs/evidence/FC_ASYNC_01_EXPERT_TRANSFER_2026-12-23/`.
- **Limits/non-claims:** RAMforge adapter/policy integration, Hub updates,
  independent review, hardware device-loss/reset/fault-injection matrix,
  live cancellation, pipeline/overlap and manual validation remain not
  done/untested (**NOT TESTED**); readiness verdicts for async contract
  implementation, pipeline, overlap and production remain **No-Go**.

## Unreleased — FC-N15 ExpertStreaming lifecycle integrity and async readiness (2026-12-23, local/unpublished)

### Fixed

- **Model-level GPU expert lifecycle ownership and release ordering:**
  `ContextGpuExpertStreaming` now uses a single-owner lease per model (second
  context receives `Busy`; clean teardown releases it, leak/quarantine retains
  it). Model-level `release_expert_buffer[_with_completion]` preflights live
  exact-generation, unbound and slice/spec metadata state before
  `sync_from_native`, then performs native unregister followed by an infallible
  prevalidated Rust commit (`NativeStreamingRegistry` / `ExpertStore`).
  `sync_from_native` now surfaces same-id/different-generation divergence.
- **Binding rollback and demand-callback cleanup:** model bind/unbind now
  collects every native/Rust compensation result; incomplete compensation
  returns a combined `Internal` error and latches terminal registry/process
  quarantine instead of leaving divergent native/Rust bindings usable. Demand
  snapshots are recorded only after successful mutations, release window
  metadata is removed only after the store borrow succeeds, and cleanup
  attempts/report every failed step.
- **Registry admission, generation and metadata cleanup:** quarantined
  registries reject register/bind/unbind with `Busy`; releasing a bound resource
  advances `binding_generation`; `ExpertStore::request_shutdown` clears
  slices/specs only when shutdown is recorded; model cleanup verifies all
  observed resources were released; `Context::drop` rechecks quarantine after
  teardown synchronization.
- **Cross-API guard:** R11.8 CPU host weight-streaming mutations now reject
  GPU-offloaded models with `Unsupported`, preventing them from bypassing the
  GPU expert store; read-only native resource/state queries remain allowed.
- **Native CUDA expert-buffer FFI guard (patch 0010):** every C++ allocation in
  `ggml_backend_cuda_buffer_from_expert_ptrs` is inside `try/catch`; failures
  return `nullptr`, delete any partially built context and never throw across
  the Rust C ABI. Regenerated patches `0011`–`0014` for line/index offsets;
  upstream pin unchanged `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (`b13531`),
  **14 patches / 30 files**, manifest SHA-256
  `c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c`.
- **Async ExpertStreaming completion accounting:** `GpuAsyncOperation`
  optionally records consumption through its operation lease only after the
  completion fence proves completion; failed/quarantined operations count zero
  and deferred release/registry shutdown while pending preserve payload and
  accounting. No public Rust API, C ABI, layout or contract version changed.

### Validation and evidence

- Added 10 deterministic unit/child-process regressions plus the RTX 3050
  lifecycle owner/cross-API test and CUDA expert-buffer allocation harness.
- Workspace CPU tests **555 passed / 0 failed / 80 ignored** (top-level
  summaries) under CPU build, MSRV Rust 1.88.0 and CUDA build; native CPU/CUDA
  builds, 14-patch/30-file clean replay, stream/paged-KV/CUDA-expert allocation
  harnesses, strict fmt/Clippy/rustdoc, docs/fixtures and **19/19** RTX 3050
  targeted tests passed. Evidence:
  `docs/evidence/FC_N15_EXPERT_LIFECYCLE_2026-12-23/`. Manual validation NOT
  TESTED; local/unpublished pending independent review.

## Unreleased — FC-N14 ExpertStreaming registration hardening (2026-12-23, local/unpublished)

### Fixed

- **ExpertStore/model ExpertStreaming registration ordering:** split
  `ExpertStore` registration into preflight and infallible commit. Model-level
  `ContextGpuExpertStreaming::register_expert_buffer` now completes all expected
  fallible Rust checks (tensor spec/slice/registry duplicate/shutdown/released-
  generation/bound-table metadata) before calling native
  `llama_context_stream_register_resource`, then commits Rust state through
  `NativeStreamingRegistry::register_prevalidated`. The post-native native
  unregister cleanup and discarded status are removed.
- **Defensive ExpertStore cleanup:** rollback now removes newly inserted `specs`
  entries as well as slices and registry records, preserves pre-existing specs,
  and reports registry-release cleanup failures explicitly without dropping
  metadata for entries the registry still owns.
- **Native stream FFI guard:** `llama_stream_ffi_guard` in native patch 0007 is
  templated instead of accepting `const std::function<int32_t()> &`, preventing
  callable-construction allocation outside its `try` boundary. Patch 0007 and
  downstream blob/line-offset updates to 0012/0013 were regenerated; the upstream
  pin remains `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (`b13531`), 14 patches /
  30 changed files. Manifest SHA-256:
  `f496f358c815475f6216991f1b5ef0d6eb0d9a6303e37de510f8cafa811af56a`.
- **Regressions/evidence:** six `ExpertStore` unit tests, model-level RTX 3050
  registration/preflight/native-failure/retry test, and deterministic native
  stream-FFI allocation harness (`tools/native_stream_ffi_alloc_test.cpp` +
  `scripts/test-native-stream-ffi-alloc-failure.sh`). Workspace CPU
  **554 passed / 0 failed / 79 ignored** under CPU and CUDA builds; targeted RTX
  3050 expert suites **11/11** passed (new registration test included). Manual
  validation NOT TESTED; local/unpublished pending review.

## Unreleased — FC-N23-07 post-publication paged-KV atomicity hardening (2026-12-23, local/unpublished)

### Fixed

- **Native patch 0006 paged-KV mutation atomicity (`FC-N23-07-A1/A2`):**
  `llama_kv_cache::paged_kv_set_sequence` stages the replacement refcount map
  off to the side and commits non-throwing after all validation/allocations;
  multi-block `paged_kv_register_blocks` tracks inserted IDs and rolls back on
  duplicate/allocation/length/other exceptions. `llama_paged_kv_ffi_guard` is
  now a template so its own capture copy cannot allocate before the guard try.
  Failed operations return `LLAMA_PAGED_KV_ALLOCATION_FAILED` with the prior
  sequence tables, refcounts and registered blocks intact.
- **Rust model registration ordering (`FC-N23-07`):**
  `ContextGpuPagedKv::register_block` preflights all fallible store/registry
  conditions before the native call and commits the post-native mirror through
  fail-closed infallible helpers; the discarded native-unregister cleanup path
  is removed. `PagedKvStore` and `NativeStreamingRegistry` retain existing
  success-path behavior while saving/reusing prevalidated registrations.
- **Regressions and evidence:** new deterministic native allocation-failure
  harness (`tools/native_paged_kv_alloc_test.cpp` +
  `scripts/test-native-paged-kv-alloc-failure.sh`), CPU duplicate-registration
  atomic retry test in `paged_kv_execution`, and RTX 3050 model-level
  duplicate-resource/released-generation/duplicate-block rejection/retry
  assertions. Manifest regenerated for **14 patches / 30 changed files**
  (SHA-256 `5841c2bf3a63a229c48b2f37c2a60bf799a8364c5417dcc688a84df6e5e86bae`;
  patch 0006 SHA-256
  `6d383e1502c07d0a131bf6fb3a702c748b8cd1fb5b228edfa6019f028a4a2563`);
  upstream pin `517de4be6d22b2a9d6612a384d8d4520ba519cd5` unchanged.
- **Validation:** deterministic harness passed all injected points; CPU
  workspace **548 passed / 0 failed / 78 ignored** under MSRV Rust 1.88;
  `forge-sys` **13/13**, `paged_kv_execution` **11/11**, context unit
  **9/9**; strict fmt/Clippy/rustdoc pass; targeted RTX 3050 hardware suites
  **13/13** (paged-KV real 5, ownership 3, deferred release 2, async 3;
  Qwen2.5 model-env test filtered); workspace CPU tests under the CUDA build
  also **548/0/78**. No public Rust API, C ABI, layout or contract-version
  change. Changes are local/unpublished pending review.

## Unreleased — N2.3-POST-MIGRATION-PROVIDER-ASSURANCE (2026-12-22)

### Fixed

- **Paged multi-sequence mixed batches (P0):** folded a one-line fix into
  native patch `0006-paged-kv-native-execution.patch`: `llama_kv_cache::init_batch`
  now selects `split_simple` only for `n_stream == 1`, so multi-stream paged
  contexts use target `split_equal` grouping instead of hitting the native
  per-stream assertion/SIGABRT. Regressions:
  `multi_sequence_mixed_batch_matches_contiguous` (split and unified, three
  unequal-length sequences, interleaved prefill and mixed continuation) and
  the mixed-batch continuation assertion inside
  `native_cuda_model_paged_kv_multisequence_cow_and_errors` (RTX 3050).
- **Target `deepseek41` DSV4 detection (P1):** internal
  `uses_dsv4_memory_class` now recognizes both `deepseek4` and target
  `deepseek41`, whose model class inherits the DSV4 `create_memory`/strict
  `n_seq_max` asserts. Unit regression
  `dsv4_memory_class_covers_target_deepseek_variants`; no `deepseek41` fixture
  was available, so runtime behavior remains untested.
- **Target `hy_v4_flash` effective unified mode (P1):** internal
  `resolved_kv_unified` caches the effective unified mode native forces for
  `hy_v4_flash` when requested split with `n_seq_max > 1`, aligning Rust
  sequence bounds with native state. Unit regression
  `resolved_kv_unified_tracks_native_hy4_forcing`; runtime behavior remains
  untested without a fixture.
- **Patch-series/manifest reproducibility:** regenerated the folded ordered
  patches and manifest: **14 patches / 30 changed files**, manifest SHA-256
  `65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c`;
  patch 0006 SHA-256
  `fc2ac23299f223ad20b2daa8056584b054c07d17c3f2d2b144876bd670e09df`;
  resulting `src/llama-kv-cache.cpp` SHA-256
  `19d87fce74713b1915a603d56e1d340109b404027af18fa0360ebc156325b5bc`.

### Validation

- Manifest `hash-check`/clean apply/`verify-applied`/`verify-series` and
  `verify-native-pin.sh` pass; clean CPU build and incremental CUDA 13.5 build
  pass; workspace CPU **547 passed / 0 failed / 78 ignored** across 69
  test-result summaries (`paged_kv_execution` **10/10**); RTX 3050 hardware
  suites **44/44 passed** (staging 11/11, gpu_foundation_cuda 7/7, CUDA native
  26/26 including the mixed multi-sequence paged-KV assertion; Qwen2.5
  model-env test skipped); strict fmt/Clippy/rustdoc pass. **No public
  `forge-core` Rust API, C ABI, contract version or crate version changed.**

### Documentation and boundaries

- Added `docs/evidence/N23_PROVIDER_ASSURANCE_2026-12-22/` (risk assessment,
  prioritized findings register, fixes/regressions, validation/Git state, final
  report, logs/results) and updated `README.md`, `docs/PROJECT_STATE.md`,
  `docs/NATIVE_BACKEND_MAINTENANCE.md`, `docs/NATIVE.md`,
  `docs/VERIFICATION.md`, `docs/PAGED_KV.md`, `docs/API_COMPATIBILITY.md`,
  `docs/README.md` and this changelog.
- Boundaries: no RAMforge/Studio edits; RAMforge pin
  `55166f98327187c45be245c7b734e90555ab2192` unchanged; no NemoChonk/real-model
  artifact access/load or inference; no tokenizer integration, async
  pipeline/API, N3 work or manual validation. **Manual validation: NOT TESTED.**

## Unreleased — N2.2-NATIVE-BASELINE-ADVANCEMENT-IMPLEMENTATION (2026-12-22)

### Changed

- **Native baseline:** advanced pinned upstream llama.cpp/ggml from `v0.5.0`
  `7fe450e19305b828c199d602c23a8337aaa1f03b` to exact target commit
  `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (tag `b13531`) in
  `patches/native-manifest.json`, `scripts/setup-native.sh`,
  `scripts/setup-native-cuda.sh` and CI cache keys.
- **Ordered patch series:** all 14 patches semantically re-authored for target
  split model classes/memory transactions/split CUDA sources and regenerated in
  manifest order: **14 patches / 30 changed files** (previous 14/29). Obsolete
  `ggml-cpu/iqp.cpp` hunks retired (target removed the file) with target
  stock/tiled/repack replacement hooks; old `ops.cpp`/`common.cuh` hunks
  replaced by target custom/internal-op and split-context paths. Added context
  construction paged-architecture guard so target model-specific
  `create_memory` overrides cannot bypass explicit unsupported-architecture
  rejection. See
  `docs/evidence/N22_NATIVE_BASELINE_ADVANCEMENT_2026-12-22/PATCH_RECONCILIATION_MATRIX.md`.
- **Raw `forge-sys` ABI mirrors/probe:** `llama_context_params` updated to
  target layout (removed `defrag_thold`; added `moe_cache_size` at 112,
  `moe_cache_cpu_share` at 120; appended `paged_kv` at 176; size 184);
  `ggml_backend_dev_caps` updated to 6 bytes with `fast_async_host_input` at 5;
  build-probe field specs and layout tests updated. No public `forge-core`
  Rust API, contract version or crate version changed.
- **Internal paged-KV state bridge:** capacity/parser/writer handle target's
  added serialized `n_rot_k`/`n_rot_v` fields; non-zero widths reject
  explicitly for the unquantized F32/F16/BF16 paged bridge. No public Rust
  signature change.
- **Validation:** exact target/tag and manifest verification (hash-check,
  clean apply, clean-byte replay, applied hashes, `verify-native-pin.sh`);
  clean target CPU build; workspace CPU tests **544 passed / 0 failed / 78
  ignored** across 69 binaries; `forge-sys` layout tests **13/13**.
  Clean CUDA 13.5 build (`86-real`, CUDA FA/graphs) passes; RTX 3050 hardware suites **44/44 passed** (staging 11/11, gpu_foundation_cuda 7/7, CUDA native 26/26 with paged-KV 5/5 applicable and Qwen2.5 model-env test skipped); workspace CPU tests under CUDA build **544/0/78**; strict Clippy/fmt/rustdoc pass.
- **Non-claims/boundaries:** no RAMforge/Studio edits; RAMforge pin
  `55166f98327187c45be245c7b734e90555ab2192` unchanged; no NemoChonk artifact
  access/load or inference; no async pipeline/API; manual validation **NOT
  TESTED**.

### Documentation

- Updated `README.md`, `docs/NATIVE.md`, `docs/PROJECT_STATE.md`,
  `docs/API_COMPATIBILITY.md`, `docs/NATIVE_BACKEND_MAINTENANCE.md`,
  `docs/VERIFICATION.md`, `docs/PIVOT.md`, `docs/LICENSING.md`,
  `docs/README.md`, roadmap and added
  `docs/evidence/N22_NATIVE_BASELINE_ADVANCEMENT_2026-12-22/`.

## Unreleased — ENGINEERING-STABILIZATION-HARMONIZATION (2026-12-19)

### Fixed

- **Context teardown (P0):** `Context::drop` synchronizes native execution before
  clearing observers or cleaning the model-level GPU expert store; native
  observer clear and expert unbind/unregister failures are checked and leak
  unsafe state fail-closed instead of freeing bound payloads. Regression:
  `native_cuda_context_drop_without_sync_cleans_model_bindings` (RTX 3050).
- **Expert rollback (P1):** GPU expert subset-unbind snapshots and restores the
  complete pre-call binding group; callback demand/release windows snapshot and
  restore pre-existing bindings on error/panic/release cleanup. Regressions:
  `native_cuda_callback_rollback_preserves_preexisting_full_group`,
  `native_cuda_demand_rollback_restores_preexisting_bindings` (RTX 3050).
- **Staging async safety (P0/P1):** `forge-staging` marks transfer state before
  submission, retains source/destination/engine on unproven completion, checks
  CUDA free/unregister errors fail-closed, adds `fstage_buffer_drop` deferred
  Drop cleanup, and releases shared primary CUDA context retains with
  `cuDevicePrimaryCtxRelease` instead of destroying them. Regressions:
  `drop_while_in_flight_defers_release_until_wait`,
  `multiple_engines_share_primary_context_retain_safely` (RTX 3050; staging 11/11).
- **GPU runtime robustness (P1):** native free/destroy failures fail closed and
  account quarantine correctly; `RuntimeInner::shutdown` erases partially
  destroyed runtime state; streaming keepalive checks/increments under the
  alive lock; deferred-release history rejects same-generation re-registration.
  Unit regressions pass (`streaming_keepalive_rejects_shutdown_runtime`,
  `register_rejects_reusing_released_same_generation`).
- **Synchronous paged-KV ownership (P1):** `GpuPagedKv::{store_layer,attn_layer}`
  take operation leases and retain input/output tensors until successful
  `synchronize()`; D2D copy submission failures wait or quarantine ownership
  fail-closed; model COW synchronizes native committed tokens; model
  paged-KV open/config validate and initialize in safe order. Regression:
  `native_cuda_standalone_sync_store_and_attn_hold_leases_until_sync` (RTX 3050).
- **Native paged-KV metadata ordering (P0):** additive patch
  `0014-paged-kv-metadata-stream-ordering.patch` allocates, copies on and frees
  per-operation metadata on the compute `ctx.stream()` via
  `cudaMallocAsync`/`cudaMemcpyAsync`/`cudaFreeAsync`; series is now **14 patches
  / 29 changed files** on unchanged upstream pin `v0.5.0`
  `7fe450e19305b828c199d602c23a8337aaa1f03b`.
- **Test stability:** strict Clippy cleanup in slice metadata and removed a
  completion-timing race in `cuda_async_real` lifecycle assertions.

### Documentation

- Added `docs/ENGINEERING_STABILIZATION_AUDIT.md`,
  `docs/ENGINEERING_STABILIZATION_REMEDIATION.md`,
  `docs/ASYNC_PIPELINE_READINESS.md`,
  `docs/CROSS_REPOSITORY_CONTRACT_MATRIX.md`,
  `docs/adr/0001-engineering-stabilization-async-readiness.md`,
  `docs/evidence/ENGINEERING_STABILIZATION_HARMONIZATION_2026-12-19/` and
  `SYNC`-harmonized README/PROJECT_STATE/NATIVE/VERIFICATION/API/roadmap
  references. Readiness verdict: **Go with prerequisites** for designing a
  future asynchronous SSD→RAM→VRAM expert pipeline; **No-Go for implementation
  today**. No public API/ABI or contract-version change; RAMforge pin
  `55166f9` unchanged.

## Unreleased — REAL-MOE-CUDA-VALIDATION compatibility audit (2026-12-19)

### Documentation

- Published compatibility audit of the unchanged `55166f9` callback-scoped CUDA
  demand contract against RAMforge's real local MoE inventory: no non-fixture
  F32 routed-MoE artifact exists locally; DeepSeek-Coder-V2-Lite Q4_K_M is
  blocked by RAMforge's F32 policy and model footprint, and Qwen3.8-177B IQ2_M
  is unsupported/infeasible. Synthetic RTX 3050 probes (DeepSeek2-MLA graph and
  `Q4_K`/`Q8_0`/`Q5_0` routed dtypes) passed without code change; baseline
  regressions reconfirmed. Report:
  `docs/REAL_MOE_CUDA_COMPATIBILITY.md`; evidence and reproducers:
  `docs/evidence/REAL_MOE_CUDA_VALIDATION_2026-12-19/`. No API, contract,
  native patch or dependency pin changed.

## Unreleased — NIGHT-CUDA-DEMAND-STREAMING callback CUDA demand and fallback counters (2026-12-19)

### Added

- Additive callback-scoped CUDA expert demand contract:
  `GpuExpertDemandHandler`, `GpuExpertDemandExecution`, `GpuExpertUploadReport`,
  `CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION = 1`,
  `Context::{set_gpu_expert_demand_handler, clear_gpu_expert_demand_handler}`.
  Synchronous decode-thread callback after actual top-k / before routed CUDA
  `MUL_MAT_ID`, synchronous targeted pinned-staging H2D upload, callback-scoped
  register/bind/replace/unbind/release-with-completion, stale-generation and
  upload validation, automatic rollback/cleanup on error/panic/cancellation and
  sole active/in-flight context enforcement.
- Additive native model-storage fallback/coverage observation:
  `EXPERT_FALLBACK_CONTRACT_VERSION = 1`, `ExpertFallbackObservation`,
  `ExpertFallbackTensorObservation`, `Context::expert_fallback_observation`,
  `StreamingExecution::fallback_observation`,
  `GpuExpertDemandExecution::fallback_observation`. Native patch
  `0013-expert-fallback-coverage-counters.patch` increments fallback counters
  only on actual CPU/CUDA `MUL_MAT_ID` model-storage fallback branches (never
  for externally bound slots); series is now 13 patches / 29 changed files on
  unchanged `v0.5.0` pin.
- RTX 3050 F32 `tiny-qwen2moe` tests
  `cuda_expert_demand_streaming_real` (3/3: upload/bind/consume/parity/
  corruption/replacement/release completion; failure/panic/release/
  sole-context rollback; exact partial/no-bind fallback counters) plus CPU
  `streaming_execution` fallback assertions.

### Fixed

- Internal `GpuRuntime::from_inner` views are now non-owning; dropping a
  temporary internal view (for example during callback-scoped H2D upload) no
  longer shuts down the shared R12.0 runtime. Only the original public
  `GpuRuntime` handle shuts down on drop.

### Notes

- RAMforge pin `52dd15a949915c27042aa3f603487ee4bf8dffba` unchanged; no
  RAMforge/Studio/root edits. F16/BF16/quantized callback parity and async
  overlap/cancellation remain unclaimed. Manual validation `NOT TESTED`.
  Evidence: `docs/evidence/NIGHT_CUDA_DEMAND_STREAMING_2026-12-19/` and
  `docs/CUDA_EXPERT_DEMAND_STREAMING.md`.

## Unreleased — NIGHT-DYNAMIC-EXPERT expert streaming clarifications (2026-12-18)

### Fixed

- Model-level CUDA expert release (`Context::gpu_expert_release_buffer` and
  `Context::gpu_expert_release_buffer_with_completion`) now synchronizes native
  consumption counters into shared observations before native unregister, so
  releasing without a prior observation/state query does not lose consumption
  evidence. No public contract version, Rust API/struct layout, native patch
  or dependency pin changed.

### Documentation and tests

- Clarified the R11.8 CPU callback contract and per-slot fallback rule:
  unbound selected expert slots use model-owned storage even when other slots
  are externally bound, while bound resource `consume_count` proves
  consumption only of those bound resources; standalone R12.3
  `mul_mat_id_selected*` rejects unbound selected experts before native
  execution. Added focused `streaming_execution` tests for partial-binding
  fallback and callback-scoped binding replacement, and an RTX 3050
  `cuda_expert_streaming_real` release-counter-sync regression (suite 4/4).
- Documented that R12.3 does not provide callback-scoped CUDA demand-time
  upload/binding; that capability is tracked as a separate proposed contract.
  Evidence: `docs/evidence/NIGHT_DYNAMIC_EXPERT_2026-12-19/`.

## Unreleased — R15 native operation safety and R15.1 corrections (2026-12-18)

Implementation commits (in dependency order on public base `c35f08b`):
R15 `75b7562`, `a7eacbb`, `7bc2000`, `e39fa9a`, `f4241a2`; R15.1 `78462ae`,
`3a1f917`, `b79288b`, `42eaa91`, `06a4ba0`, `134c729`.

### Added

- Additive `gpu::safety` contract (`GPU_SAFETY_CONTRACT_VERSION = 1`), bounded
  failure records, process/scope safety observations and terminal process-wide
  GPU safety latch; read-only safety methods on runtime, buffer, transfer,
  async/copy handles, ggml session, streaming stores, Context and Model.
- `forge-staging` safety FFI v1 (existing C struct layouts unchanged), raw
  CUresult capture, per-device quarantine/failure epoch/counters and
  non-destructive runtime drain/destroy checks.
- CPU/failpoint and child-process tests for quarantine, retention, shutdown and
  CPU-only preservation; real RTX 3050 normal-path regressions preserved.

### Fixed

- Failed R12.0 transfers, R13 async operations and R14 paged-KV copies retain
  leases/tensors/native operation state instead of releasing on a failed event
  query/wait; `GpuAsyncTensor::wait` never returns an output for a failed
  operation; quarantined Drop leaks ownership until process exit instead of
  freeing unsafe memory.
- GPU-capable Context decode failures, model/residency mutation and GPU store
  mutations are gated after quarantine; CPU-only behavior and retry paths are
  preserved. Native patch series remains 12 patches / 29 files; fatal
  `CUDA_CHECK`/`GGML_ABORT` paths remain process-fatal and are documented.

### R15.1 corrections (2026-12-18)

- Corrected re-investigated R15 findings C1–C4, H1, M1/M2 and L1/L2 without
  public API/contract changes: event-destroy synchronization propagation and
  wrapper/poll latch propagation; post-submission completion-fence failure
  retention and paged-copy pending-Drop failure; public Backend/Graph/Plan/eager
  Tensor/session execution gating after the process latch with CPU preservation;
  Context paged-KV/dispatch mutator gating; idempotent copy/lease quarantine and
  streaming resource-safety observations under process latch; wall-clock
  operation failure timestamps and stale last-CUDA-result reset; and retention
  of `paged_kv_state` host blocks on quarantined Context Drop.
- Validation: workspace CPU **531 passed, 0 failed, 68 ignored**; strict
  Clippy/rustfmt passed; safe RTX 3050 timestamp test 1/1 and preserved
  normal-path foundation/backend/dense/expert/async/deferred-release/ownership
  suites plus `cuda_paged_kv_real` 4/4 non-model-env tests. No model was
  downloaded and no hardware fault injection/reset was performed.
  R13/R14 public contract versions, C layouts and the 12-patch / 29-file native
  series are unchanged. See `docs/R15_NATIVE_OPERATION_SAFETY.md`,
  `docs/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md` and
  `docs/evidence/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS/`.

### Historical R15 evidence note

- The historical R15 workspace CPU log records 59 top-level test-binary
  summaries totaling **524 passed, 0 failed, 67 ignored**, plus three
  child-process result lines (`1 passed` each with 168 filtered out) from
  terminal process-latch tests. The earlier 527 aggregate included those three
  child-process lines; the raw log is preserved with that clarification in
  `docs/evidence/R15_NATIVE_OPERATION_SAFETY/README.md`.

## Unreleased — R14 ownership extension: deferred-release completion and paged-KV copy/fork/COW (2026-12-18)

### Added

- `NATIVE_STREAMING_RELEASE_COMPLETION_CONTRACT_VERSION = 1`: exact
  `(resource_id, resource_generation)` deferred-release completion tracker,
  observations and state (`Active -> ReleaseRequested -> Destroyed`), with
  ABA/stale-generation protection and repeatable `*_with_completion` release
  APIs on `GpuDenseStreaming`, `GpuExpertStreaming`, `GpuPagedKv` and
  model-level `Context`.
- `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1`: `GpuPagedKvCopyOperation`
  paged-KV D2D copy through R12.0 asynchronous transfers and R13 completion
  fences; atomic `fork_sequence` sharing exact block retentions; transactional
  `cow_prepare_write` with validation, rollback and atomic remapping; shared
  block observations; model-level `Context` counterparts.

### Validation

- Committed RTX 3050 evidence under
  `docs/evidence/R14_PAGED_KV_OWNERSHIP/`: `cuda_deferred_release_real` 2/2,
  `cuda_paged_kv_ownership_real` 3/3; workspace CPU/CUDA **518 passed, 0 failed,
  67 ignored**; CPU contract tests 6/6 across contract binaries; preserved
  R12.4/R13/R12.3/R12.2/R12.1/R12.0 regressions. Documentation reconciliation
  did not rerun these tests.

### Non-claims

- No new native patch (series remains 12 patches / 29 files); no overlapped
  scheduler, in-flight CUDA cancellation, CUDA fault injection/device-loss
  recovery, quantized KV/MLA placement, host-staged D2D fallback or speedup
  claim.

## Unreleased — R13 CUDA native asynchronous execution foundation (2026-12-18)

### Added

- Additive native patch `0012-cuda-async-event-interop.patch` (series **12
  patches / 29 changed files**, upstream pin unchanged): ggml CUDA backend and
  single-CUDA-backend llama context event record/wait procs; streams/events
  remain independent (not shared or adopted).
- `GPU_ASYNC_EXECUTION_CONTRACT_VERSION = 1`: `GpuHostStageReport` and
  `GpuRuntime::stage_host_from_file`; `wait_timeout` on events/fences/
  transfers; `GpuGgmlSession` and `Context` event/fence methods;
  `GpuAsyncOperation`/`GpuAsyncTensor` retaining fences, operation/read/write
  leases and tensors until completion; async dense/expert/paged-KV operation
  variants.

### Validation

- Committed RTX 3050 evidence under
  `docs/evidence/R13_CUDA_ASYNC_EXECUTION/`: `cuda_async_real` 3/3,
  `cuda_async_cpu_contract` 3/3, workspace CPU/CUDA **514 passed, 0 failed,
  62 ignored**, zero payload copies/leaks in the logged proof and preserved
  R12.x regressions. One measured benchmark run makes no speedup claim.
  Documentation reconciliation did not rerun these tests.

### Non-claims

- No shared stream/event adoption, in-flight CUDA cancellation,
  multi-CUDA-backend context interop, quantized async expert/paged-KV parity,
  overlapped scheduler, tier transitions or arbitrary-model GPU async
  inference.

## Unreleased — R12.4 CUDA paged KV and native attention (2026-12-17)

### Added

- Additive native patch `0011-cuda-native-paged-kv-attention.patch` (series
  **11 patches / 29 changed files**, upstream pin unchanged): optional CUDA
  custom-op callback (`ggml_custom_cuda_op_t`, `ggml_custom_4d_cuda`) with CPU
  rejection and CUDA graph-capture bypass; paged-KV descriptor and exported
  procs (`ggml_cuda_paged_kv_store/attn`,
  `ggml_backend_cuda_paged_kv_store/attn`) published through the CUDA backend
  registry; metadata-only CUDA store/attention kernels reading/writing
  caller-owned external device K/V pages directly through the bound
  logical-to-physical block table (GQA, causal mask, partial pages,
  F32/F16/BF16, no payload copy); `LLAMA_PAGED_KV_BLOCK_FLAG_EXTERNAL_DEVICE`
  and llama `paged_cuda` KV cache mode/block validation/metadata
  builder/counters/`EXTERNAL_DEVICE` placement reporting; CUDA custom paged
  store/attn callbacks in the llama graph with CPU paged execution unchanged.
- Standalone public `forge_core::GpuPagedKv` + `GpuPagedKvLayout` /
  `GpuPagedKvLayoutDerived` / `GpuPagedKvBlockDescriptor` /
  `GpuPagedKvBlockObservation` / `GpuPagedKvSequenceObservation` /
  `GpuPagedKvOpObservation` / `GpuPagedKvState`
  (`CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION = 1`): external R12.0 CUDA
  device-block registration with pointer-identity verification, atomic
  sequence block-table binding/replacement with generation checks, direct
  `store_layer`/`attn_layer`, shared-read/write/operation leases, deferred
  release, observations synced from native counters, metadata vs payload copy
  accounting and shutdown. Reuses the shared `native_streaming` registry.
- Model-level `Context::gpu_paged_kv_{open, register_block, bind_sequence,
  unbind_sequence, release_block, resource_observation, resources, sequence,
  sequences, state, acquire_read_lease, acquire_write_lease,
  acquire_operation_lease}` on CUDA-offloaded standard-attention
  llama/qwen2/qwen2moe models opened with `paged_kv = true`; `Drop` cleanup.
- Real RTX 3050 tests/examples/evidence: `cuda_paged_kv_real` (5 ignored
  tests: standalone F32/F16/BF16 GQA parity + append/lifecycle, tiny-qwen2moe
  F32/F16/BF16 model prefill/decode/append/corruption, multi-sequence/COW/
  immutable/error/lifecycle coverage, real Qwen2.5-1.5B Q4_0 behavioral/
  remapping/corruption validation), `gpu_paged_kv_cpu_contract` (2 CPU-safe
  layout/refusal tests), `cuda_paged_kv_proof` JSON (`status=complete`,
  parity `2.4e-7`, remap `0.0`, corruption `1.19050074`, payload copy `0`,
  metadata bytes `1020`, zero leaks), `cuda_paged_kv_bench` (store p50
  `134,557 ns` for 48 tokens x two layers, attention p50 `2,589,339 ns` for 4
  queries over 48 keys, parity `3.6e-7`, payload copy `0`, zero leaks, no
  speedup claim), and evidence under
  `docs/evidence/R12_4_CUDA_PAGED_KV_ATTENTION/` with
  `docs/R12_4_CUDA_PAGED_KV_ATTENTION.md`; clean eleven-patch CUDA artifact
  `libggml-cuda.so.0.25.1` SHA-256
  `73436fe3d063f07f2764ca8e7a2c1dd4cb7056cad6405b13414d3d9beb90d2fd`;
  updated capability matrix (`cuda_paged_kv` ->
  `validated_for_external_device_paged_kv_attention`), handoff, API
  compatibility, native maintenance/NATIVE, project state, verification,
  paged-KV/streaming/RAMforge contracts, roadmap, README, docs index and
  changelog.

### Validation

- CUDA-enabled default workspace suite and full CPU `scripts/verify.sh` on
  isolated eleven-patch tree: **511 passed, 0 failed, 59 ignored**; real R12.4
  paged-KV tests **5/5**; R12.4 CPU contract tests **2/2**; R12.3 expert
  **3/3**; R12.2 dense **2/2**; R12.1 proof **1/1**; R12.0 driver **7/7**;
  `forge-staging` ignored **9/9**; clean CUDA build/artifact/load passed
  (`CUDA0`+`CPU`); fmt, strict Clippy, docs/fixtures, rustdoc and MSRV 1.88
  passed.
- Non-claims: strict Qwen2.5 Q4_0 logit parity is not claimed (Q4_0 matmuls
  amplify ~1e-5 attention accumulation differences to ~1 logit; the model's
  own flash-vs-nonflash spread is `0.86`–`1.52`); strict parity is claimed on
  F32-weight tiny-qwen2moe and standalone CPU references; no quantized KV, no
  MLA/SWA/PLE/multi-position or mixed CPU/CUDA paged placement, no CPU
  fallback/hidden KV copy, no async completion/cancellation, no shared
  stream/event adoption, no speedup claim, no full arbitrary-model GPU
  inference, no RAMforge modification.

## Unreleased — R12.3 CUDA dynamic expert streaming (2026-12-17)

### Added

- Additive native patch `0010-cuda-external-expert-streaming.patch` (series
  **10 patches / 26 changed files**, upstream pin unchanged): non-owning
  expert-pointer-table CUDA buffer
  (`ggml_backend_cuda_buffer_from_expert_ptrs`,
  `ggml_backend_cuda_buffer_get_expert_ptr`, registry proc exposure, no
  quant-padding writes/views), direct native `MUL_MAT_ID` fallback consumption
  of external pointer tables and model `expert_data` pointers with atomic
  consumption counters and CUDA graph/fusion bypass, and
  `LLAMA_STREAM_PLACEMENT_EXTERNAL_DEVICE` /
  `LLAMA_STREAM_RESOURCE_FLAG_EXTERNAL_DEVICE` llama-model validation/placement
  reporting.
- Standalone public `forge_core::GpuExpertStreaming` +
  `GpuExpertBufferDescriptor` (`CUDA_EXPERT_STREAMING_CONTRACT_VERSION = 1`)
  and shared `forge_core::mul_mat_id`: external device-local routed-expert
  slice registration with pointer/table identity verification, atomic
  `bind_expert_group_replacing`/`unbind_expert_group`, bounded expert ids,
  shared-read/operation leases, directly consumed native `MUL_MAT_ID`,
  observations synced from native counters, deferred release, ID reuse and
  shutdown. Immutable `blk.<layer>.*_exps.weight` slices, 128-byte aligned,
  common F32/F16/BF16/quantized descriptor dtypes (F32 hardware-validated).
- Model-level `Context::gpu_expert_{streaming_open, register_buffer,
  bind_group, unbind_group, release_buffer, resource_observation, resources,
  state, bound_ids}` on CUDA-offloaded models, using the same `ExpertStore` /
  `NativeStreamingRegistry` and native `tensor->expert_data` pointers;
  `StreamingPlacement::ExternalDevice`, native placement/flag constants;
  bounded replacement clears omitted native slots.
- Real RTX 3050 proof/tests/examples: `cuda_expert_streaming_real` (3 ignored
  tests: standalone direct/dynamic/exchange, real `tiny-qwen2moe`
  model-level 6 tensors/24 experts with GPU parity `0`, CPU parity
  `1.5847385e-5` and in-place overwrite logit change `0.04974506`, shared
  session/validation/release), `cuda_expert_streaming_proof` JSON (`status=
  complete`, parity `4.8e-7`, zero copy bytes), `cuda_expert_streaming_bench`
  (direct external `MUL_MAT_ID` p50 4,596,836 ns vs contiguous 1,398,639 ns,
  cross-check parity, zero-leak cleanup, no speedup claim), and CPU contract
  tests for `mul_mat_id`/CPU refusal.
- Evidence `docs/evidence/R12_3_CUDA_EXPERT_STREAMING/` and
  `docs/R12_3_CUDA_EXPERT_STREAMING.md`; clean ten-patch CUDA artifact
  `libggml-cuda.so.0.25.1` SHA-256
  `6fa91d5b6bacda5ea2d5de5e7cc65f3daa2679715cfff72aa3c9c23d943c221c`;
  updated capability matrix (`cuda_experts` -> `validated_for_f32_external_
  routed_experts`), handoff, API compatibility, native maintenance/NATIVE,
  project state, verification, streaming/RAMforge contracts, roadmap, README,
  docs index and changelog.

### Validation

- CUDA-enabled default workspace suite and full CPU `scripts/verify.sh` on
  isolated ten-patch tree: **509 passed, 0 failed, 54 ignored**; real R12.3
  expert tests **3/3**; R12.2 dense **2/2**; R12.1 proof **1/1**; R12.0 driver
  **7/7**; `forge-staging` ignored **9/9**; clean CUDA build/artifact/load
  passed (`CUDA0`+`CPU`); fmt, strict Clippy, docs/fixtures, rustdoc and MSRV
  1.88 passed.
- Non-claims: no CUDA paged KV/attention (R12.4 not started), no quantized
  external expert CUDA parity claim, no mutable experts, no async
  completion/cancellation, no full arbitrary-model GPU inference, no CPU
  fallback/hidden copy, no RAMforge modification.

## Unreleased — R12.2 CUDA dense streaming and shared native resources (2026-12-17)

### Added

- Shared native streaming resource substrate `forge_core::native_streaming`
  (contract version 1, additive): `NativeStreamingResourceDescriptor`,
  `NativeStreamingPlacement`, `NativeStreamingOwnership`,
  `NativeStreamingObservation`, `NativeStreamingResourceRef`,
  `NativeStreamingLeaseMode`, `NativeStreamingLease`,
  `NativeStreamingOperationLease`, `NativeStreamingReleaseOutcome`,
  `NativeStreamingState`, `NATIVE_STREAMING_RESOURCE_CONTRACT_VERSION = 1`.
  One lifecycle covers `Dense`/`Expert`/`PagedKv` resource identity and
  generation, model/session scope, placement/ownership/device metadata,
  immutable/mutable access, generation-validated bindings/replacement,
  shared-read/exclusive-write leases, in-flight operation tokens, native
  consumption observations, release with deferred destruction, and shutdown
  draining. Runtime keepalive guards make explicit `GpuRuntime::shutdown()`
  return `Busy` while external streaming resources live.
- Public CUDA dense streaming API `forge_core::GpuDenseStreaming` +
  `GpuDenseBufferDescriptor`: `open`, `mapping`, `resource_contract`,
  `backend_name`, `session`, `cuda_ordinal`, `synchronize`,
  `register_dense_buffer`, `bind_dense_resource`, `unbind_dense_resource`,
  `matmul_bound`, `acquire_read_lease`, `acquire_operation_lease`,
  `release_dense_resource`, `resource_observation`, `resources`, `state`,
  `shutdown`. Supports contiguous rank-2 F32 `blk.<layer>.*.weight` /
  `output.weight` external R12.0 CUDA device allocations/read-only views on the
  mapped device with 128-byte alignment, zero staging copy and typed rejection
  of quantized/repacked/non-F32/mutable/other-layout/unsupported-name inputs.
- Additive native patch 0009
  `patches/0009-cuda-non-owning-external-device-buffer.patch`: CUDA buffer
  context `owns_device_ptr` flag, exported
  `ggml_backend_cuda_buffer_from_device_ptr(int, void *, size_t)` (standard
  CUDA buffer type/interface, no copy, no `cudaFree` for external pointer), and
  CUDA registry proc exposure. Series is now **9 patches / 26 changed files**;
  upstream pin unchanged (`v0.5.0`,
  `7fe450e19305b828c199d602c23a8337aaa1f03b`); manifest/replay updated;
  `scripts/cuda_backend_check.py` now requires the new export.
- Internal R12.0 runtime additions (no C ABI layout/version change):
  `fgpu_buffer_device_ptr` for world-safe native engines (raw pointers never
  escape the safe boundary), external streaming keepalive guard and
  runtime-shutdown `Busy` protection.
- Native tensor retention (`NativeStreamingRetention`) wired into `Tensor`
  allocation history so output graphs safely defer external-resource
  destruction until all references drop; `GpuGgmlResourceContract` gains
  additive `explicit_non_owning_device_buffer_wrap` while historical implicit
  `external_device_pointer_import`/shared stream/event facts remain false.
- Real RTX 3050 proof/test/benchmark examples and real opt-in test:
  `cuda_dense_streaming_real` (2 ignored tests), `cuda_dense_streaming_proof`
  (JSON `status=complete`, `executed_on_gpu=true`,
  `device_pointer_matches_ggml_buffer_base=true`,
  `execution_staging_copy_bytes=0`, parity `7.2e-7` and in-place update `6e-7`),
  `cuda_dense_streaming_bench` (direct external p50 40,039 ns vs contiguous
  baseline 35,636 ns, parity `3.34e-6`, zero-leak cleanup).
- Evidence `docs/evidence/R12_2_CUDA_DENSE_STREAMING/` including clean nine-patch
  CUDA build log/artifact SHA-256
  `bf38e9f0d7446229bd17dabda22918f7675bde43db00c974827dca983687b34e`,
  patch replay, environment/smoke/artifact/load, real proof/benchmark,
  capability matrix `capability_matrix.json`, CPU/CUDA validation logs.
- Docs `docs/R12_2_CUDA_DENSE_STREAMING.md` and
  `docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md`; updated streaming/paged-KV/
  RAMforge contract docs, GPU architecture, native maintenance/NATIVE, API
  compatibility, project state, verification, roadmap, README, docs index,
  changelog.

### Validation

- CUDA-enabled default workspace suite **506 passed, 0 failed, 51 ignored**;
  full CPU `scripts/verify.sh` on isolated nine-patch tree **506/0/51**; real
  R12.2 dense tests **2/2**; R12.1 proof **1/1**; R12.0 driver **7/7**;
  `forge-staging` ignored **9/9**; native replay **9 patches / 26 files**;
  clean CUDA artifact verification/load passed (`CUDA0`+`CPU`); fmt, strict
  Clippy, docs/fixtures, rustdoc `-D warnings`, MSRV 1.88 passed.
- Capability matrix: CUDA dense validated for its supported F32 external-matrix
  scope (real-model proof unsupported in R12.2); CPU dense/expert/paged rows
  preserved; CUDA experts (R12.3) and CUDA paged KV (R12.4) unsupported. No
  full GPU model inference, CUDA expert/KV kernel, shared stream/event,
  foreign raw-pointer registration or async dense cancellation claimed.

## Unreleased — R12.1.1 CUDA toolchain enablement and native GPU execution validation (2026-12-17)

### Added

- Discovered and activated a pre-existing extracted user-cache toolchain at
  `/home/neon/.cache/ramforge-toolchain/root` (`cuda-13.5.0` package,
  `nvcc 13.5.37`, CUDA Runtime `CUDART_VERSION 13050`, `libcudart.so.13`,
  `libcublas.so.13`/`libcublasLt.so.13`, `cmake 4.5.1`) through environment
  variables. **No packages were installed and no system files changed.**
- Reproducible runtime smoke: `scripts/cuda_runtime_smoke.cu` and
  `scripts/cuda_backend_check.py runtime-smoke` / `setup-native-cuda.sh
  --runtime-smoke`, compiling and executing real `cudaMalloc`/1 MiB H2D/D2H/
  `cudaDeviceSynchronize` verification on RTX 3050 (runtime/driver 13050).
- Clean isolated checkout `/var/tmp/forge-toolchain/native-r1211/src` at pin
  `7fe450e19305b828c199d602c23a8337aaa1f03b` + eight verified patches; clean
  CUDA build `/var/tmp/forge-toolchain/native-r1211/build-cuda`.
- Artifact `libggml-cuda.so.0.25.1` SHA-256
  `1a1f6d7bbaf111edccecd11e0481ee0f7dbca9fbd530b9b926a1638c20ee4207`,
  `GGML_CUDA=ON`/`GGML_CPU=ON`/`GGML_CPU_REPACK=ON`/FA+graphs ON/NCCL OFF,
  `CMAKE_CUDA_ARCHITECTURES=86-real`, CUDA compiler 13.5.37, 1116 exported
  symbols, all required CUDA exports present, fresh (not stale), missing
  runtime libs none.
- `--verify-load` runtime probe passed with backend devices `CUDA0` (GPU) and
  `CPU`; R12.1 mapping `PciBusId` (`0000:01:00.0`) and opened backend
  `CUDA0`/default buffer type `CUDA0` validated.
- Real native ggml CUDA execution proof: F32 matmul `K=16,M=4,N=8` through
  ggml CUDA using R12.0 pinned host buffers and the safe bridge; CPU reference
  `max_abs_diff=2.4e-7` (tolerance `1e-4`); R12.0 H2D/D2H roundtrip verified;
  repeated operations (3x), second session reopen, runtime shutdown and
  zero-leak cleanup verified. Strengthened proof/test with CUDA buffer-type
  checks.
- Added benchmark example `cuda_backend_bench` (backend open/session sync,
  R12.0 alloc/release + 16 MiB H2D/D2H, ggml upload/matmul/download/sync
  medians, parity `3.34e-6`, zero-leak cleanup).
- Evidence `docs/evidence/R12_1_1_CUDA_ENABLEMENT/` and doc
  `docs/R12_1_1_CUDA_ENABLEMENT.md`; updated R12.1/R12.0/API/native/
  maintenance/streaming/paged-KV/RAMforge/project-state/verification/roadmap/
  readme/index docs. No public API, C ABI, native patch or upstream pin change.

### Validation

- Clean CUDA build suite: **501 passed, 0 failed, 49 ignored**; CPU-only
  default suite: **501 passed, 0 failed, 49 ignored**; R12.0 real CUDA driver
  tests 7/7; staging ignored tests 9/9; R12.1 CPU-safe backend tests 3/3;
  native ggml CUDA proof test 1/1 and proof example `status=complete`,
  `executed_on_gpu=true`; `--verify-artifact`/`--verify-load`/runtime-smoke
  passed; native pin/eight patches verify; fmt/Clippy/rustdoc/docs/fixtures/
  MSRV 1.88/`scripts/verify.sh` passed.
- No dense/expert/paged-KV CUDA streaming or full GPU model inference claimed;
  R12.2–R12.4 remain future work.

## Unreleased — R12.1 CUDA native backend integration groundwork (2026-12-17; completed by R12.1.1)

### Added

- Safe `forge_core::gpu::backend` module and root exports:
  `GpuGgmlIntegration`, `GpuGgmlIntegrationStatus`, `GpuGgmlDeviceMapping`,
  `GpuGgmlDeviceMappingState`, `GpuGgmlIdentityMatch`, `GpuGgmlBackendCaps`,
  `GpuGgmlContextModel`, `GpuGgmlResourceContract`, `GpuGgmlSession`,
  `GpuGgmlSynchronization`; `GpuRuntime::{ggml_integration,
  open_ggml_backend, device_pci_bus_id}`; `GpuGgmlSession::{mapping,
  resource_contract, backend, backend_name, backend_device_type, synchronize,
  upload_tensor_from_host_buffer, download_tensor_to_host_buffer}`.
- Native Driver API PCI identity query `fgpu_device_pci_bus_id`
  (`cuDeviceGetPCIBusId`) in `forge-staging`/`forge-core`; raw Rust FFI
  binding; `forge-sys` binding for `ggml_backend_dev_backend_reg`; no existing
  C ABI struct layout or contract version changed.
- Explicit integration contract: PCI/ordinal device mapping; separate
  R12.0/ggml buffer ownership; `external_device_pointer_import=false`;
  `buffer_from_host_ptr` limitation exposed; no shared stream/event/fence;
  owner-API copy bridge only. Pinned ggml CUDA backend cannot accept external
  device pointer/stream/event, so no new native patch was added.
- Build/load pipeline: new `scripts/cuda_backend_check.py` and extended
  `scripts/setup-native-cuda.sh` with separated `--inspect`, `--check`,
  configure/build, `--verify-artifact` (hash/config/symbols/staleness/ldd),
  `--verify-load` (isolated dynamic load + registry runtime probe),
  `--clean-build`, optional JSON output and `--expected-sha256` reproducibility
  checks.
- Tests/example: `gpu_backend_integration` (3 CPU-safe tests), ignored
  `gpu_backend_cuda_real` native CUDA execution proof, `cuda_backend_proof`
  JSON example with timings/R12.0 roundtrip/CPU-reference parity when unblocked
  or explicit blocked JSON otherwise.
- Evidence `docs/evidence/R12_1_CUDA_NATIVE_BACKEND/`:
  `environment_inspection.json`, `existing_artifact_verification.json`,
  `existing_artifact_load_probe.json`, `native_backend_proof_blocked.json`.
- Documentation `docs/R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md`; updated
  R12.0/GPU/API/native/maintenance/streaming/paged-KV/RAMforge contract/
  verification/project-state/roadmap/readme/index docs.

### Validation / limitations (partial)

- Default workspace suite: **501 passed, 0 failed, 49 ignored**; existing R12.0
  real CUDA driver tests 7/7 and staging ignored tests 9/9 remain green; MSRV
  1.88 check passes with isolated toolchain; native pin/eight patches unchanged
  and verified.
- Existing prebuilt `native/build-cuda` artifact verifies structurally
  (SHA-256, symbols, config `GGML_CUDA=ON`, CUDA 13.2.51) but is stale relative
  to current patched source and fails dynamic load:
  `libcudart.so.13: cannot open shared object file` plus missing
  `libcublas.so.13`/`libcublasLt.so.13`. The blocked proof records
  `driver_runtime_only`, `executed_on_gpu=false`.
- **Blocked:** CMake and CUDA development toolkit (`nvcc`, headers,
  `libcudart`/`libcublas`/`libcublasLt`) are absent; pinned ggml CUDA backend
  cannot be rebuilt/loaded and native GPU compute proof (`gpu_backend_cuda_real`
  / `cuda_backend_proof`) cannot run. No dense/expert/paged-KV CUDA execution
  or full model GPU inference is claimed. R12.2–R12.4 remain future work.

## Unreleased — R12.0 provider-neutral GPU/device execution foundation (2026-12-17)

### Added

- Safe provider-neutral `forge_core::gpu` API (`GPU_RUNTIME_CONTRACT_VERSION = 1`)
  and root exports: `GpuRuntime`, `GpuDeviceId`, `GpuDeviceInfo`,
  `GpuDeviceCapabilities`, `GpuCapability`, `GpuBackend`, `GpuDeviceKind`,
  `GpuDeviceState`, `GpuDriverInfo`, `GpuMemoryInfo`, `GpuMemoryPlacement`,
  `GpuMemoryAccess`, `GpuMemoryOwnership`, `GpuBuffer`, `GpuBufferInfo`,
  `GpuExternalHostBuffer<'a>`, `GpuResourceId`, `GpuStream`, `GpuStreamKind`,
  `GpuStreamInfo`, `GpuStreamState`, `GpuSyncReport`, `GpuEvent`,
  `GpuEventInfo`, `GpuEventState`, `GpuResourceFence`, `GpuTransferRequest`,
  `GpuTransferEndpoint`, `GpuTransferDirection`, `GpuTransfer`,
  `GpuTransferReport`, `GpuLeaseMode`, `GpuResourceLease`, `GpuResourceKind`,
  `GpuStreamingBinding`, `GpuBindingInfo`, `GpuBindingState`,
  `GpuRuntimeStats`, `GpuObservation`, `GpuError`,
  `DEFAULT_GPU_BUFFER_ALIGNMENT`.
- Dynamic CUDA driver layer in existing `forge-staging`
  (`crates/forge-staging/native/gpu_runtime.{h,cpp}`) plus `#[doc(hidden)]`
  `forge_staging::gpu_driver` FFI bridge and layout tests; no CUDA toolkit
  headers, `nvcc` or `libcudart` required to compile. Existing
  `forge-staging::Engine`/staging APIs are unchanged. No new native patch:
  pin and eight-patch series/manifest remain untouched.
- Implemented primitives: CPU virtual host device, CUDA discovery and primary
  context initialization, non-blocking default and user streams, pageable/
  pinned/device-local aligned allocations, external host registration borrowed
  as `GpuExternalHostBuffer<'a>` without hidden copy, runtime-minted device
  views with access/bounds validation, events and `GpuResourceFence` with
  transitive stream-wait ordering, pinned async H2D/D2H/D2D, synchronous
  pageable H2D/D2H and H2H, auto operation accesses + explicit lease table,
  `GpuStreamingBinding` for existing `StreamingResourceKind::{Dense,Expert,
  PagedKv}` (+ `Staging`), strict `Busy` release and deferred drop, truthful
  stats/observations, explicit cancellation-unsupported refusal and safe
  runtime/stream/event/buffer shutdown draining.
- Tests: `crates/forge-core/tests/gpu_foundation.rs` (4 CPU-safe default
  tests), `crates/forge-core/tests/gpu_foundation_cuda.rs` (7 opt-in real
  CUDA driver tests), `forge-staging` `gpu_driver` layout/contract tests (2).
- Benchmark/example `crates/forge-core/examples/gpu_foundation_bench.rs` and
  real evidence
  `docs/evidence/R12_0_GPU_FOUNDATION/gpu_foundation_benchmark.json`.
- Documentation: new `docs/R12_0_GPU_ARCHITECTURE.md`; updated streaming/
  paged-KV/RAMforge contracts, `NATIVE.md`,
  `NATIVE_BACKEND_MAINTENANCE.md`, `API_COMPATIBILITY.md`,
  `PROJECT_STATE.md`, `VERIFICATION.md`, README, roadmap and docs index.

### Validation / limitations

- Local default workspace suite: **498 passed, 0 failed, 48 ignored**; 7 real
  CUDA driver tests pass on NVIDIA GeForce RTX 3050 Laptop GPU (compute 8.6,
  4 GiB, driver 620.85.02, CUDA UMD 13.5) plus existing 9 staging ignored
  tests; real benchmark emitted under `docs/evidence/R12_0_GPU_FOUNDATION/`.
  Strict Clippy, fmt, rustdoc `-D warnings`, docs/fixtures and native
  pin/eight-patch clean replay pass. Local MSRV 1.88 toolchain was not
  installed; CI MSRV gate remains and no post-1.88 feature is introduced.
- **Blocked:** pinned ggml CUDA backend build/load (`native/build-cuda`)
  because `nvcc`, CUDA toolkit headers and
  `libcudart.so.13`/`libcublas*.so.13` are absent. R12.0 validates only the
  real CUDA driver API and does not implement or claim CUDA dense/expert/
  paged-KV kernels, GPU model inference, peer allocations/transfers or unified
  memory.

## Unreleased — R11.9 complete CPU unified streaming execution (2026-12-17)

### Added

- Native patch `0008-paged-kv-qwen2moe.patch` (manifest updated to eight
  ordered patches) extending validated CPU external paged-KV eligibility to
  standard-attention `qwen2moe` while preserving MLA/SWA/PLE/multi-position/
  homogeneity/format/CPU rejections.
- Deterministic `tiny-qwen2moe.gguf` fixture (`scripts/make-tiny-gguf.py
  --qwen2moe`) and R11.9 combination/lifecycle test suite
  `crates/forge-core/tests/r11_9_cpu_completion.rs` (14 tests) plus
  `crates/forge-core/tests/r11_9_native_cancel.rs` raw cancellation test.
- Seven-combination CPU validation (dense, experts, paged KV, dense+experts,
  dense+paged, experts+paged, dense+experts+paged) with prompt + two
  autoregressive steps, native consumption counters, parity, zero copied bytes
  and cleanup. All-three fixture validation covers F32/no-flash, F16/flash and
  BF16/no-flash; independent dense/expert/KV zeroing diffs are
  `0.011239100` / `0.000008058` / `0.020414352`.
- Real-model dense + dynamic-experts validation on
  DeepSeek-Coder-V2-Lite-Instruct Q4_K_M (parity `0.000000000`, dense consume
  2, expert consume 1290, 52 windows, copied 0, independent zeroing diffs
  `1.831229687` / `15.349809647`); preserved real Qwen2.5-1.5B dense+paged
  validation.
- Lifecycle/concurrency tests: atomic replacement/failed replacement, resource
  ID reuse/stale generations, shared model-owned resources across contexts,
  in-flight busy rejection and concurrent reads, context shutdown with bound/
  paged state, callback/release failure cleanup/retry, cancellation cleanup/
  retry, repeated all-three sessions without leaks.
- Extended `streaming_native_bench` with all-three Qwen2MoE decode-next vs
  contiguous baseline, observation-query overhead, replacement bind and
  lifecycle metrics; R11.9 evidence under
  `docs/evidence/R11_9_CPU_COMPLETION/`.
- Documentation: new `docs/R11_9_CPU_COMPLETION.md`,
  `docs/EXPERT_PLACEMENT.md`; updated streaming/paged/expert/API/integration/
  project-state/verification/native-maintenance/roadmap/readme docs.

### Validation / limitations

- All existing R11.4/R11.6/R11.7/R11.8 regressions remain green; CPU only.
- Real all-three remains blocked by local model set (only real MoE,
  DeepSeek-Coder-V2-Lite, uses MLA rejected by validated paged-KV scope; no
  model downloads). Real dense+paged Qwen and real dense+experts DeepSeek are
  validated; all-three proof is deterministic Qwen2MoE and not represented as
  a real-model result.

## Unreleased — R11.8 unified native streaming execution (2026-12-17)

### Added

- Unified native CPU streaming resource contract (`STREAMING_CONTRACT_VERSION = 1`)
  covering dynamically bound routed-expert slices, external dense weight
  matrices and existing R11.7 external paged-KV blocks.
- Native patch 0007 (`patches/0007-streaming-execution-resources.patch`) and
  updated `patches/native-manifest.json` (7-patch series, 24 changed-file
  hashes): model-scoped resource registry/bindings, external dense `MUL_MAT`
  pointer override in generic/llamafile/IQP CPU paths, callback-scoped expert
  mutation gate, dense rank-2/name/layout/size/alignment validation, unified
  resource/state C ABI and paged-KV per-block atomic read/write counters.
- Safe Rust API in `forge_core::streaming` and `Context`: `StreamingError`,
  64-byte-aligned `StreamingHostBuffer` with model-owned lifetime,
  `StreamingResourceKind`, `StreamingPlacement`,
  `StreamingResourceObservation`, `StreamingBindOutcome`,
  `StreamingExecutionState`, `StreamingExpertHandler`, callback-scoped
  `StreamingExecution`, and `Context::{streaming_register_resource,
  streaming_register_dense_buffer, streaming_register_expert_buffer,
  streaming_bind_resource, streaming_bind_dense_buffer,
  streaming_bind_expert_resource, streaming_unbind_resource,
  streaming_unregister_resource, streaming_resources, streaming_state,
  streaming_resource_bytes, set_streaming_expert_demand_handler,
  clear_streaming_expert_demand_handler}`. Failed/panicked demand callbacks
  roll back registered resources; release completion/cancel/failure/panic
  retires remaining window resources automatically.
- `forge-sys` ABI mirrors, compile-time header probe constants and layout tests
  for all streaming structs/enums/functions; contract-version/export checks in
  `public_api_contract`.
- Deterministic `streaming_execution` integration tests (10), opt-in real
  `streaming_native_real` and `streaming_expert_native_real` tests, and
  machine-readable `streaming_native_bench` example/JSON benchmark.
- Documentation: `docs/STREAMING_EXECUTION.md`,
  `docs/RAMFORGE_STREAMING_EXECUTION_CONTRACT.md`, updated paged-KV/expert/
  API/integration/project-state/verification/roadmap/native-maintenance docs
  and evidence under `docs/evidence/R11_8_STREAMING_EXECUTION/`.

### Validation

- Local real Qwen2.5-1.5B-Instruct Q4_0 dense external layer matrix parity
  `0.0`, zeroed external diff `2.740715981`, combined dense external + external
  paged KV four-case parity `0.000000000` with zero copied bytes.
- Local real DeepSeek-Coder-V2-Lite-Instruct Q4_K_M dynamic expert streaming
  parity `0.0`, 52 windows / 1290 native consumptions / zero copied bytes;
  zeroed first MoE layer external diff `15.349809647`.
- R11.4 expert, R11.6 copy-bridge and R11.7 paged-KV suites remain green; CPU
  only with no GPU/device/async/all-three-model claims.

## Unreleased — R11.7 native external paged KV execution (2026-12-17)

### Added

- Native CPU external paged-KV execution in the patched pinned llama.cpp/ggml
  root: opt-in `llama_context_params.paged_kv`, metadata-only KV cache (no
  internal contiguous KV buffer allocation), external host block registry,
  per-sequence logical-to-physical block tables, direct external-block K/V store
  and paged-attention graph custom ops, completion/busy gating, generation/stale
  validation, shared-prefix/COW/immutable rejection, truncation and explicit
  unsupported-model/config errors.
- forgeCORE safe API: `ContextOptions::paged_kv`;
  `PagedKvHostBytes`, `PagedKvExecutionBlock`, `PagedKvExecutionState`,
  `PagedKvSequenceInfo`; `Context::{paged_kv_enabled, paged_kv_configure,
  paged_kv_register_blocks, paged_kv_unregister_block, paged_kv_set_sequence,
  paged_kv_remove_sequence, paged_kv_sequence_info, paged_kv_copy_block,
  paged_kv_execution_state}`; `PagedKvError::NativeStatus`; updated
  `PagedKvCapabilities` truthful native-flag. Existing R11.6 descriptors/table
  and `export_paged_kv`/`import_paged_kv`/`observe_paged_kv` copy-bridge APIs
  are preserved.
- Native patch series maintenance system: replaced the single monolith with
  six ordered patches, added `patches/native-manifest.json` (pin, hashes,
  changed-file hashes), `scripts/native_patches.py` apply/verify commands,
  clean-checkout series replay verification, and
  `docs/NATIVE_BACKEND_MAINTENANCE.md`.
- Deterministic tests `crates/forge-core/tests/paged_kv_execution.rs` (parity
  F32/F16/BF16 flash/no-flash, block boundaries, multiple sequences, shared
  prefix/COW, immutable blocks, truncation, stale generations, failure recovery,
  in-flight/refcount/double-release lifecycle, block-table consumption,
  unsupported configs), opt-in real validation
  `crates/forge-core/tests/paged_kv_native_real.rs`, and benchmark
  `examples/paged_kv_native_bench.rs`.
- Read-only RAMforge adapter contract
  `docs/RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md` (no RAMforge changes).
- Machine-readable R11.7 evidence under `docs/evidence/R11_7_PAGED_KV/`.

### Validation

- R11.7 deterministic and R11.6 regression suites pass in the default CPU
  workspace test run.
- Local Qwen2.5-1.5B-Instruct Q4_0 CPU validation over `paged_kv_native_real`
  matched contiguous prompt/next logits with max abs diff `0.000000000` for
  flash-f16, flash-f32, noflash-f16 and noflash-f32; fresh native build and
  manifest series verification pass.
- R11.4 expert-boundary and R11.2/R11.6 residency/copy-bridge tests remain
  green. GPU/CUDA paged execution, quantized KV and device KV tiers remain
  explicit non-claims.

## Unreleased — foundation consolidation (2026-12-16)

### Added

- Expert boundary and static MoE host-slab placement (R11.3):
  routed/shared expert tensor classification, atomic routed slice bind/unbind
  with binding generations and observed consume counters, pre-layer actual
  routed-expert demand/release callbacks, clean abort/cancel handling, and
  lifecycle/event observation (CPU host placement only).
- Header-derived ABI verification in `forge-sys/build.rs`: unconditional pinned
  header/symbol checks, a C probe compiled against the actual headers, and
  compile-time Rust assertions for every mirrored `#[repr(C)]` struct and bound
  enum constant.
- `Context` modularization into focused internal modules:
  `context/trace.rs`, `context/dispatch.rs`, `context/staging.rs`, and
  `context/expert.rs`, preserving the public `forge_core::context` paths.
- Workspace package metadata, MSRV policy (`1.88`), compatibility policy,
  public API contract test, and this changelog.
- R11.6 paged-KV boundary (`forge_core::paged_kv`): provider-neutral layout,
  block-table, generation/COW validation, capability/observation types and
  explicit synchronous native sequence-state export/import bridge
  (`Context::{export_paged_kv, import_paged_kv, observe_paged_kv}`) for
  caller-owned host paged blocks. Does **not** implement native PagedAttention;
  native attention remains contiguous and the blocker/native extension is
  documented in `docs/PAGED_KV.md`.

### Fixed / hardened

- Native expert-boundary FFI entry points catch C++ allocation/length/other
  exceptions instead of unwinding across the C ABI.
- Atomic expert bind pre-allocates slot tables and reserves binding storage
  before any model state change, preventing partial commit on allocation
  failure.
- Out-of-range expert tensor descriptor queries return an explicit error
  instead of indexing past the shared-tensor vector.
- Demand-node parsing bounds selections, validates tensor stride/alignment, and
  guards allocation failures/path exceptions inside scheduler callbacks.
- Callback-scoped expert binding is restricted to the sole active and
  in-flight context; cross-context binding and observer mutation while busy are
  rejected with `ERR_BUSY`.
- Event sequence numbering is consistent on callback-validation failures.
- Context option documentation was reattached to `ContextOptions`.
- Residency experiments now create the configured directory and missing
  parents before inspecting storage; creation failures are explicit I/O
  errors and `statfs` inspection failures are explicit observation errors
  instead of silently reporting `Unknown`. Regression tests use unique
  temporary directories and no longer depend on pre-existing `/var/tmp`
  experiment directories.

### Validation

- R11.6 deterministic `paged_kv` tests cover F16/flash and F32/transposed-V
  roundtrips, truncate/re-append, COW, validation/no-partial-write,
  import/capacity-failure recovery and empty sequences; opt-in Qwen2.5-1.5B
  validation matched contiguous logits with zero max abs diff; JSON benchmark
  and real evidence live under `docs/evidence/R11_6_PAGED_KV/`.
- Deterministic CPU tests cover static placement, binding atomicity, consume
  proof, demand ordering, failure/retry, panic/release failure, cancellation,
  callback-scoped binding exclusivity, context teardown/model unload, and raw
  FFI invalid-input rejection.
- Real DeepSeek-Coder-V2-Lite validation is retained in RAMforge's opt-in
  reference harness (see `docs/EXPERT_BOUNDARY.md`).
