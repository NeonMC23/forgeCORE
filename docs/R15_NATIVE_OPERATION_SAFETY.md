# R15 — Native Operation Safety, Fault Containment, Recovery and Observability

Status: **implemented and validated for the R15 safety-first scope; corrected
and re-validated by R15.1 on 2026-12-18** (see
[`R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md`](R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md)).

Public base before implementation: `c35f08b23c0b8c5105e31c4d62f1b943f4cfe298`
(preserving the R13/R14 code baseline `52dd15a949915c27042aa3f603487ee4bf8dffba`);
native pin `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`; tracked native
series **12 patches / 29 changed files**. R15 adds **no llama.cpp/ggml patch**
and preserves public R13/R14 contract versions and C layouts. The additive R15
implementation commits are `75b7562`, `a7eacbb`, `7bc2000`, `e39fa9a` and
`f4241a2`; the R15.1 corrective commits are `78462ae`, `3a1f917`, `b79288b`,
`42eaa91`, `06a4ba0` and `134c729`. R15.1 corrects findings C1–C4, H1, M1/M2
and L1/L2 without changing the contract version or native patch series; see
the correction record for the per-finding table, commits and evidence.

## 1. Contract and public API

New additive contract `forge_core::gpu::safety` (re-exported at crate root):

- `GPU_SAFETY_CONTRACT_VERSION = 1`
- `GPU_FAILURE_MESSAGE_MAX_BYTES = 256`
- `GpuFailureCause`, `GpuFailureSource`, `GpuFailure`
- `GpuScopeHealth` (`Healthy`, `Quarantined`, `Shutdown`)
- `GpuRecoveryRequirement` (`None`, `ProcessRestart`)
- `GpuFailureCounters`
- `GpuOperationSafetyState` / `GpuOperationObservation` (additive
  `FailedRolledBack` state added subsequently by FC-PAGED-KV-D08 for paged-KV
  byte-transaction failures whose dirty ranges were proven restored; existing
  `InFlight`/`Completed`/`FailedRetained` semantics unchanged)
- `GpuResourceSafetyObservation`, `GpuDeviceSafetyObservation`,
  `GpuRuntimeSafetyObservation`, `GpuGgmlSessionSafetyObservation`,
  `GpuStreamingSafetyObservation`, `GpuContextSafetyObservation`,
  `GpuModelSafetyObservation`, `GpuProcessSafetyObservation`
- `process_safety_observation()`

New read-only methods:

- `GpuRuntime::{safety_observation, device_safety}`
- `GpuBuffer::safety`, `GpuTransfer::safety`
- `GpuAsyncOperation::safety`, `GpuAsyncTensor::safety`
- `GpuPagedKvCopyOperation::safety`
- `GpuGgmlSession::safety_observation`
- `GpuDenseStreaming`, `GpuExpertStreaming`, `GpuPagedKv`,
  `Context::{safety_observation, gpu_expert_safety_observation,
  gpu_expert_resource_safety, gpu_paged_kv_safety_observation,
  gpu_paged_kv_resource_safety}`, `Model::safety_observation`
- per-store `safety_observation` / `resource_safety` where applicable

Existing public exhaustive enums and C layouts are unchanged: no new `GpuError`
variant, no new `GpuAsyncState` / `GpuPagedKvCopyState` variant, no change to
`Error` prefixes or existing `fgpu_*` struct layouts. New observations are
`#[non_exhaustive]`. Failure messages are truncated on a UTF-8 boundary.

## 2. Failure classification and quarantine

- **No safety failure:** pre-submission validation, invalid arguments,
  `NotReady` timeout while pending, `CancellationUnsupported`, ordinary OOM and
  host I/O errors do not latch or quarantine.
- **Uncertain native completion:** `NeverRecorded` on a completion fence after
  submission, failed event query/synchronization, failed transfer query/wait,
  CUDA driver errors after possible submission, native context/graph failure on
  a GPU-capable context, event-interop `-4` failures and any post-submission
  completion-fence failure record a bounded `GpuFailure`, retain ownership,
  quarantine the affected scope and latch the process-wide GPU safety state.
- **R15.1 propagation corrections:** `fgpu_event_destroy` now checks and
  propagates event synchronization (and destroy/context) failures before
  erasing an event; Rust event/stream/transfer/runtime wrappers record
  uncertain errors and also detect poll-driven native quarantine transitions
  (including calls that return a successful wrapper status). Native
  device-quarantined poll waits mark the operation failed with the observed
  quarantine failure instead of leaving it pending. `record_completion_or_drain`
  records/latches post-submission fence failures and no longer relies on an
  admission-gated `synchronize` fallback.

The process latch is a constant-size terminal admission gate
(`process_safety_observation`), not a resource owner. It has no reset API.
After it latches, new GPU runtimes/sessions/GPU contexts and existing GPU work
are refused; safety observations remain readable. CPU-only model loading,
CPU context opening and CPU execution remain functional because they do not
depend on a quarantined GPU scope.

## 3. Ownership, retention and Drop proof

- **R12.0 staging runtime:** failed transfer operations keep resource
  readers/writers, operation pending counts, accesses, events and streams.
  `cuEventQuery`/`cuEventSynchronize` failure no longer destroys events or
  releases operation leases. Cleanup skips quarantined devices/resources.
  Runtime destroy checks all safety preconditions before any destructive step;
  a quarantined runtime returns `Busy` and is left rooted in the native map
  until process exit. Device initialization refuses a quarantined/unhealthy
  initialized device.
- **R13/R14 operation handles:** `GpuAsyncOperation` and
  `GpuPagedKvCopyOperation` keep `Option` ownership of fences, leases and
  retained tensors. Failure never clears them. Drop of a failed or uncertain
  handle explicitly `forget`s each retained field/vector and does not run their
  destructors. `GpuAsyncTensor::wait` returns output only for `Completed`;
  failed output is retained and an error is returned. R15.1 also makes
  failure/quarantine idempotent, guards failed paged-copy reports, counts
  retained in-flight transfer handles, and marks a still-pending paged copy as
  failed on Drop. If a completion fence cannot be established after native
  work is queued, callers retain their output/input tensors and leases until
  process exit rather than dropping them.
- **Owner-thread retirement queue (FC-TRANSFER-RETIREMENT, 2026-12-31):**
  `GpuOwnerRetirementQueue` is `!Send + !Sync` and retains pending
  `GpuAsyncOperation`, `GpuAsyncTensor` and `GpuPagedKvCopyOperation` handles
  with their fences/leases/tensors/pre-images until an owner-thread `drain()`
  proves completion or observes failure. Wrong-thread methods are rejected
  without touching handles; wrong-thread queue Drop leaks fail-closed. Failed
  retired handles use the same fail-closed `Drop`/quarantine path and
  `try_shutdown` returns `DeviceUnavailable`; `Busy` is returned while pending.
  Queue Drop on the owner thread still falls back to existing blocking/fail-
  closed handle Drop if callers destroy it before draining. **FC-SESSION-RETIREMENT
  update (2026-12-31):** session-created handles carry an internal owner-thread
  tracker association; `GpuDenseStreaming`, `GpuExpertStreaming` and
  `GpuPagedKv` observe pending/completed/rolled-back/failed-retained retirement
  through `GpuSessionRetirementObservation`, expose retryable `try_shutdown`,
  and refuse `Busy`/`DeviceUnavailable` rather than reporting successful
  shutdown while associated retirement is unresolved. No background worker or
  session-owned queue is implied; queue/session lifetimes remain independent.
  Model-level `Context::gpu_paged_kv_copy_block` operations are intentionally
  unassociated caller-owned handles: they retain their own transfers/fence,
  leases/view payloads/keepalive and pre-images, and Context Drop (no success
  result) only drops Context-local references, so Context teardown cannot
  destroy operation-retained resources. Callers keep base owners alive until
  operation/queue terminal proof/drain. See
  [`evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md`](evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md)
  and
  [`evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md`](evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md).
- **`NativeStreamingRegistry`:** remains the sole streaming resource registry.
  Quarantine lives in the existing shared metrics/resource records, with a
  hold list of existing `Rc<ResourceCore>` values inside that same registry.
  `ResourceCore::drop` never drops payloads or claims `Destroyed` while
  quarantined or process-latched. Operation/lease/retention destructors skip
  decrements under a process latch. Registry Drop leaks quarantined resource
  cores until process exit, including under a process-wide latch. R15.1
  corrects `resource_safety` and streaming observations to report process-latch
  quarantine/failure/held resources consistently and counts each quarantined
  operation lease once.
- **Sessions/stores:** `GpuGgmlSession` holds its backend in `ManuallyDrop`;
  quarantined Drop skips backend synchronization, backend free and session
  accounting. `GpuDenseStreaming`, `GpuExpertStreaming` and `GpuPagedKv` hold
  retained tensor containers in `ManuallyDrop`; quarantined Drop returns without
  clearing them and without native synchronize/shutdown.
- **Context/Model:** a quarantined context Drop leaks observers, GPU stores,
  native context and one model `Rc` share; a quarantined GPU model Drop skips
  native model free. CPU-only models are not poisoned by the GPU latch. R15.1
  also retains `paged_kv_state` host blocks with the leaked native context so
  its registered raw pointers never dangle.
- Quarantine intentionally retains native memory until process exit; RAMforge
  must not expect wrapper Drop or shutdown to reclaim it.

## 4. Context/Model integration

- `Model` shares a safety record across all contexts. Opening a GPU context on
  a quarantined model is refused; a GPU model load is refused after the process
  latch. Page release and prefetch on a quarantined model return
  `ResidencyError::Busy` / context error; read-only metadata remains available.
- `Context::decode` validates inputs first, then refuses if the context/model
  or attached GPU stores are quarantined. On a GPU-capable context, native
  non-success statuses other than pre-submission `-1` and no-slot `1`
  quarantine the context and model. CPU-only contexts preserve existing
  synchronous error/retry behavior.
- Quarantined contexts refuse decode, logits, embeddings, state size/export/
  import, memory mutation handle, staging mutations, paged-KV mutators
  (`paged_kv_configure`, block registration/unregistration, sequence
  set/remove), dispatch-observer changes and GPU store mutations.
  `synchronize` becomes a no-op; `Context::Drop` leaks native ownership and
  `paged_kv_state` host blocks.
- Model-level GPU expert/paged-KV stores expose safety observations and gate
  mutations while preserving read-only observations.
- **R15.1 public execution gating:** after the process latch, non-CPU
  `Backend::open_device`, `Graph::compute`, `Plan::compute`, eager Tensor ops
  (`runtime::finish_impl`), Tensor allocation/host-transfer/copy operations
  and GPU `GpuGgmlSession` host transfers are refused; `Backend::synchronize`
  is a no-op for non-CPU backends so it never invokes the void/abort-prone
  native synchronize after quarantine. CPU-only backend, tensor, Graph and Plan
  execution remain usable. The public `GpuGgmlSession::backend()` borrow is
  preserved for compatibility, but executable methods are gated.

## 5. Cancellation, shutdown and recovery boundary

- In-flight CUDA cancellation remains `CancellationUnsupported`; pending
  cancellation refusal changes no state and does not latch. Completed/failed
  states remain terminal. **FC-TRANSFER-CANCELLATION update (2026-12-31):**
  `request_cancel()`/`GpuCancellationOutcome` distinguish completion-before-
  request, non-interruptible pending request, proven rolled-back failure,
  fail-closed retained failure and pre-submission cancellation; completion is
  polled first. Explicit abandonment for provider-scheduled `GpuTransfer` and
  `GpuExpertTransferJob` retains ownership until safe completion/failure;
  owner-thread ggml lease/tensor handles continue to drain on Drop and can also
  be retired through the explicit `!Send` owner-thread queue added by
  FC-TRANSFER-RETIREMENT (no background ownership or unsafe `Send`). See
  [`evidence/FC_TRANSFER_CANCELLATION_2026-12-31/README.md`](evidence/FC_TRANSFER_CANCELLATION_2026-12-31/README.md),
  [`evidence/FC_TRANSFER_RETIREMENT_2026-12-31/README.md`](evidence/FC_TRANSFER_RETIREMENT_2026-12-31/README.md)
  and
  [`evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md`](evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md).
- Healthy runtime/session/context Drop and shutdown follow existing paths.
  Runtime shutdown remains compatible with healthy live sessions but refuses
  when external streaming guards or quarantine are present. Native destroy is
  atomic with respect to drain failure: it proves context synchronization and
  absence of pending/quarantined operations before any free.
- **No in-process recovery/reset API exists.** Quarantine never returns to
  `Healthy` in the same process. Process restart is the only recovery after a
  process-wide quarantine. Fresh creation after clean healthy teardown remains
  supported.

## 6. Native fatal boundary

The pervasive ggml CUDA macros (`CUDA_CHECK`, `CUBLAS_CHECK`, `CU_CHECK`,
`NCCL_CHECK` → `ggml_cuda_error` → `GGML_ABORT`) remain process-fatal. R15 does
not rewrite them and cannot convert such aborts into Rust observations.
`ggml_backend_synchronize` remains void/abort-prone on a CUDA error; R15 refuses
to invoke it after quarantine. Native patch 0012 event procs still expose only
generic status codes; staging driver errors capture the raw `CUresult` via a
thread-local getter.

## 7. Validation evidence and non-claims

R15 historical validation (before R15.1 corrections): the actual top-level
workspace CPU count was **524 passed, 0 failed, 67 ignored** across 59
test-binary summaries. The earlier reported aggregate of **527 passed, 0
failed, 67 ignored** included three child-process result lines (`1 passed; 0
failed; 0 ignored; 0 measured; 168 filtered out` each) from terminal
process-latch tests; those child-process checks are part of the evidence but
are not additional top-level test-binary results. RTX 3050 normal-path logs are
under `docs/evidence/R15_NATIVE_OPERATION_SAFETY/`. Those historical logs are
preserved as pre-R15.1 evidence and are superseded for R15.1 by the evidence
below.

R15.1 corrective validation (2026-12-18):

- Workspace CPU (`cargo test --workspace --locked`, top-level summaries):
  **531 passed, 0 failed, 68 ignored** (59 test-binary summaries; lib 175
  passed, 2 ignored). Strict Clippy (`-D warnings`) and rustfmt passed.
- Safe RTX 3050 normal-path regressions (driver 620.85.02, 3790 MiB visible):
  - `gpu_foundation_cuda` 7/7, `gpu_backend_cuda_real` 1/1,
    `cuda_dense_streaming_real` 2/2, `cuda_expert_streaming_real` 3/3,
    `cuda_async_real` 3/3, `cuda_deferred_release_real` 2/2,
    `cuda_paged_kv_ownership_real` 3/3.
  - `cuda_paged_kv_real` 4/4 non-model-env tests passed; the separate
    `FORGE_PAGED_KV_MODEL` Qwen2.5 test was skipped by its documented
    environment requirement (no model downloaded).
  - New opt-in L2 test
    `cuda_failed_operation_timestamp_is_wall_clock_not_submit_time_in_child`
    1/1 passed using the existing non-destructive local quarantine test seam
    after an async D2D submission.
- CPU/child regression coverage includes event-destroy latch propagation,
  poll-quarantine transition latch, completion-fence failure latch, CPU
  preservation with Graph/Plan and fake-GPU refusal, H1 paged-KV/dispatch
  mutator refusal, paged-copy failure/report idempotence, operation-lease
  idempotence, and streaming process-latch resource observation.
- No hardware fault injection, GPU reset, device-loss test, same-process
  recovery or hardware event-interop failure injection was performed; CPU/
  local-seam tests are not hardware fault evidence.
- Known limitations: process latch is per process; no same-process recovery;
  quarantined allocations leak until process exit; hardware fatal aborts remain
  process-fatal; no universal CUDA fault containment; no Scheduler/RAMforge
  policy changes and no RAMforge adoption or dependency-pin update is claimed
  (RAMforge remains pinned to `52dd15a`).

Evidence: `docs/evidence/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS/` and the
per-finding corrective record
[`R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md`](R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md);
historical R15 evidence remains under
`docs/evidence/R15_NATIVE_OPERATION_SAFETY/`.
