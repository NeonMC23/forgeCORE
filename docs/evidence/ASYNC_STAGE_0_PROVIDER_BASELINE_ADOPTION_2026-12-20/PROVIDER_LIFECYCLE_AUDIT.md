# Provider lifecycle audit

**Campaign:** `ASYNC-STAGE-0-PROVIDER-BASELINE-ADOPTION` (2026-12-20).
**Audited revision:** forgeCORE public `ed24ac2` / code baseline `635cc40`
(tree source inspected in `/tmp/opencode/forgeCORE-stage0-provider-adoption`).
**Method:** source inspection of `crates/forge-core/src` and
`crates/forge-staging/native` plus campaign-run CPU/CUDA tests documented in
[`VALIDATION_MATRIX.md`](VALIDATION_MATRIX.md). This audit did not change provider
code. Manual validation: **NOT TESTED**.

## 1. Allocation identity, generations, stale handles and ABA

### Observed implementation

- **R12.0 GPU runtime resources** (`gpu_runtime.cpp`, `gpu.rs`):
  - Runtime/device/stream/event/resource/binding/operation/lease IDs are minted
    from `Runtime::next_id++` (`fgpu_buffer_allocate` ~2056, `register_host` ~2201,
    transfers ~3593, etc.). Runtime-minted `GpuResource`/`GpuBuffer` handles carry
    `(id, generation)`; `GpuBufferInfo` exposes `generation`,
    `underlying_generation`, `backend_allocation_generation`,
    `release_deferred`; stream/event/binding info carry their own generations.
  - `find_resource_locked` (~546–558) rejects missing IDs (`FGPU_NOT_FOUND`) and
    mismatched nonzero generations (`FGPU_STALE_GENERATION`). `find_binding_locked`
    (~2572–2584) performs the same generation check.
  - **Caveat:** the native lookup treats `generation == 0` as a wildcard
    (`generation != 0 && ...`). Safe Rust always passes the stored generation; the
    wildcard is an internal raw-FFI assumption flagged as a P2 hardening item
    (`FC-STAB-D05` family), not reachable through the safe public API.
  - Current allocations set `generation = 1` and rely on monotonic unique IDs for
    liveness; stale-handle checks validate both ID and generation, and IDs are not
    reused within a runtime. `GpuResourceLease` and `GpuStreamingBinding` carry
    runtime identity (`Arc<RuntimeInner>`) and release checks.
  - Deferred cleanup (`cleanup_deferred_locked` ~940–1034) matches resources by exact
    ID and waits for active readers/writers, pending operations, bindings and views
    before freeing; `underlying_of_locked` validates the underlying owner's
    generation.
- **Shared `native_streaming` registry** (`native_streaming.rs`):
  - Resources are keyed by `resource_id` with explicit `resource_generation`;
    descriptors reject zero ID/generation (~688–691); `find_locked` validates exact
    generation and rejects released resources (~810–829).
  - Released history (`RegistryInner::released`, keyed `(resource_id, generation)`)
    prevents reusing an ID+generation pair after release; reusing an ID requires a
    fresh generation (~769–780; regression
    `register_rejects_reusing_released_same_generation`).
  - Bindings, leases, operation leases and release completion trackers all validate
    exact `(resource_id, resource_generation)`; `NativeStreamingReleaseCompletion`
    owns only the tracker, never the payload, and stays exact-generation even if an
    ID is later reused (~173–249).
  - A quarantined registry never drops payloads or reports `Destroyed`; payloads are
    leaked until process exit (`ResourceCore::drop` ~435–465).
- **Async operation identity:** `GpuAsyncOperation`/`GpuTransfer`/`GpuPagedKvCopyOperation`
  carry runtime-scoped operation IDs and completion fences, but no explicit job ID or
  context/runtime epoch. A stale/duplicate observation across runtime/context reuse
  cannot be attributed to a provider-bound job identity. This is `FC-ASYNC-F02`
  (open; no change in Stage 0).

### Audit classification

- Identity/generation/stale checks for existing R12–R15 APIs: **IMPLEMENTED**;
  generation/ABA behavior exercised by **TESTED** CPU/unit tests and **HARDWARE-VALIDATED**
  normal-path CUDA tests (deferred-release lifecycle/ABA test on RTX 3050).
- Raw-FFI generation-zero wildcard tightening: **UNTESTED/OPEN** P2 hardening.
- Future async job/context epoch identity: **UNTESTED/UNSUPPORTED** (no new-contract
  API exists).

## 2. Leases, retention, deferred release and completion-gated destruction

### Observed implementation

- **GPU runtime (`gpu.rs`, `gpu_runtime.cpp`):**
  - `GpuBuffer::lease_read`/`lease_write` create native leases (`fgpu_lease_acquire`);
    `GpuBuffer::release` is strict and fails `Busy` while operations, leases,
    bindings or views are active; `Drop` calls `fgpu_buffer_drop`, which sets
    `drop_requested` and defers physical release until `cleanup_deferred_locked`
    proves no readers/writers/pending ops/bindings/views remain.
  - Free failures (device/pinned host/registered host) quarantine the scope and stop
    cleanup; they are not silently ignored. `fgpu_buffer_release`/`cleanup_deferred`
    check quarantined state and refuse destruction.
  - `RuntimeStreamingKeepalive` prevents explicit `GpuRuntime::shutdown` while an
    external native streaming resource still holds a raw device view; `Context::Drop`
    releases/cleans attached stores before dropping.
- **Shared streaming registry (`native_streaming.rs`):**
  - Logical release removes the resource from live lookup, marks
    `ReleaseRequested`, records a `ReleaseTracker`, and defers physical payload drop
    while any `NativeStreamingLease`, `NativeStreamingOperationLease`,
    `NativeStreamingRetention` or other `Rc` holder remains (`release_core`
    ~1489–1570; `ResourceCore::drop` ~435–465).
  - `NativeStreamingReleaseCompletion::wait_timeout` polls the tracker without global
    device sync; timeout returns `GpuError::NotReady` with release still pending;
    destroyed state is only reached after the payload is dropped; failed completion
    is reported only when a reliable failure was recorded.
  - `NativeStreamingLease`/`OperationLease` Drop does not run when the process
    quarantine latch is active; quarantined operation leases retain resources and
    latch process quarantine.
- **Async handles (`async_exec.rs`, `expert.rs`, `paged_kv.rs`):**
  - `GpuAsyncOperation` retains operation/read leases and retained tensors until a
    proven completion; completion releases them once; failure retains them in
    terminal quarantine and `Drop` intentionally forgets them (`std::mem::forget`)
    rather than freeing.
  - `GpuAsyncTensor` returns output only on proven completion; failed output remains
    quarantined.
  - `GpuPagedKvCopyOperation` holds K/V `GpuTransfer`s, completion fence, operation
    leases and read leases; `Drop` waits when pending, and if completion still cannot
    be proven it marks failed and latches process quarantine, leaking fence/leases
    rather than freeing.
  - `GpuPagedKv::drop` synchronizes when healthy, clears pending retentions and
    requests registry shutdown; when safety health is not healthy it returns without
    freeing, leaving payloads retained until process exit. `Context::drop`
    synchronizes and cleans observers/stores; on cleanup failure or pre-existing
    quarantine it leaks unsafe teardown state instead of freeing.

### Audit classification

- Exact-generation deferred release/completion-gated destruction for existing APIs:
  **IMPLEMENTED**, **TESTED** (CPU unit/contract) and **HARDWARE-VALIDATED** for
  normal completion/ABA paths (`cuda_deferred_release_real` 2/2, paged-KV ownership
  suite).
- Failure-path destruction (`Failed` release state, free/destroy error injection):
  source-audited fail-closed; hardware fault injection **UNTESTED**.
- New async job lease/handle contract: **PROPOSED**, not implemented.

## 3. H2D / D2H / D2D ordering, events, fences, timeouts and failure

### Observed implementation

- **Synchronous transfers** (`fgpu_transfer_submit` non-async path ~3630–3706):
  H2H uses `memmove`; pageable H2D/D2H use `cuMemcpyHtoD`/`cuMemcpyDtoH`; success
  records a completed operation; CUDA failure records a quarantined failed operation
  and latches quarantine; other validation failures release operation leases and
  increment failed counter without quarantining.
- **Asynchronous transfers** (~3708–3803): pinned H2D/D2H and D2D submit on the
  selected runtime stream with `cuEventRecord(start)`, `cuMemcpy*Async(..., stream)`,
  `cuEventRecord(end)`. Validation checks runtime/device/stream liveness, source and
  destination ranges/access/conflicts, same-device/resource rules, buffer identity
  and stream ordering; conflicting active access returns `Busy`; source and
  destination receive read/write operation access and pending counts until
  completion/failure.
- **Completion observation** (`poll_operation_locked` ~1193–1264,
  `query_operation_locked` ~1288–1348): non-blocking `query` uses
  `cuEventQuery(end_event)`; `wait` uses `cuEventSynchronize(end_event)`; success
  destroys events, decrements stream pending count/inflight count, releases
  operation leases and runs deferred cleanup; failure/quarantine retains operation
  and events. `GpuTransfer::wait_timeout` polls with 50 µs sleep and returns
  `NotReady` on timeout while leaving the operation pending.
- **Events/fences/streams** (`gpu.rs`, `gpu_runtime.cpp`): events are runtime-minted;
  `record`, `wait_on_stream`, `synchronize`, `query`, `wait_timeout`, elapsed-time and
  fence operations validate runtime/event liveness and device state; stream
  dependencies are tracked for transitive ordering; `GpuEvent::drop` destroys native
  events (synchronizing if needed) and latches on uncertain failure.
- **Patch 0014:** paged-KV CUDA metadata upload/free is stream-ordered on
  `ctx.stream()` (`cudaMallocAsync`/`cudaMemcpyAsync`/`cudaFreeAsync`) rather than
  default-stream `cudaMalloc`/`cudaMemcpy`/`cudaFree`, removing the default-stream
  race and host/device lifetime dependency on global synchronization.
- **Gaps (open findings):**
  - `FC-ASYNC-F01`: `GpuTransfer` does not own source/destination Rust handles;
    `GpuExternalHostBuffer<'a>` borrow ends at `submit_transfer` return because
    `GpuTransfer` has no lifetime, so a caller can drop/reuse the borrowed host slice
    while async H2D still reads it. Native pending retention protects owned
    allocations but not the caller's borrowed slice ownership.
  - `FC-ASYNC-F02`: no job/context epoch identity (see §1).
  - `FC-ASYNC-F03`: pending `cancel()`/native cancel returns
    `CancellationUnsupported` and leaves the operation pending; no
    request/completion cancellation state machine.
  - `FC-ASYNC-F04`: runtime transfer byte counters are counted at submission
    (`count_transfer_request` ~3331–3355); there is no completion-time completed-byte
    sum. Async expert consumption (`record_consumption` in
    `expert.rs::mul_mat_id_selected_async` ~1373–1376) increments after enqueue /
    fence record, not on proven completion (`FC-STAB-D06`).
  - `FC-ASYNC-F05`: native `Runtime::operations` map has no erase/prune path; records
    (including terminal transfer records) are retained until runtime destroy.
  - `FC-ASYNC-F07`: `Context::cuda_record_event`/`cuda_wait_for_event` call
    `event.native_handle()` and native context procs without validating that the
    event belongs to the same runtime/device/primary context as the model backend;
    mismatched event/stream can quarantine a healthy context instead of typed
    rejection (`FC-STAB-D05`).
  - `FC-ASYNC-F06`: shutdown/drain behavior differs from the future job-aware refusal
    contract (see §6).
  - `FC-ASYNC-F10`: legacy staging engine is single-in-flight and exposes raw
    external device-pointer batch paths (see §4).

### Audit classification

- Existing R12/R13/R14/R15 normal transfer/event/fence ordering and timeouts:
  **IMPLEMENTED**, **TESTED** (CPU/contract) and **HARDWARE-VALIDATED** on RTX 3050
  for the documented suites (normal completion, cross-stream ordering, timeout
  behavior where tested).
- Submission-time accounting, borrowed-host lifetime, cancellation, operation
  history boundedness, context-event ownership validation: **OPEN/UNTESTED** gaps
  (no fix in Stage 0).
- Hardware fault injection, device loss and fatal CUDA error paths: **UNTESTED** on
  hardware (source-audited fail-closed only).

## 4. Pinned-host buffers and legacy staging caveats

### Observed implementation

- **R12.0 runtime pinned host buffers** (`fgpu_buffer_allocate` ~2078–2104):
  `GpuMemoryPlacement::HostPinned` uses `cuMemAllocHost` with alignment padding,
  tracked as owned pinned bytes; `GpuRuntime::allocate_host_pinned` and
  `stage_host_from_file` expose staging. `GpuHostStageReport` reports generation,
  bytes, pinned flag and timings; `stage_host_from_file` is a synchronous host call
  (not an async job).
- **External registered host slices** (`register_host`/`register_host_read_only`,
  `fgpu_buffer_register_host` ~2152–2225): `cuMemHostRegister_v2` with portable
  registration; native resource is `HOST_PINNED`, `EXTERNAL_REGISTERED`,
  `registered_host=true`; `GpuExternalHostBuffer<'a>` borrows the slice for its
  lifetime and derefs to `GpuBuffer`. Strict `release` fails `Busy` while leases or
  operations are active; `Drop` defers unregistration while operations remain.
  **Caveat:** native retention keeps the registered pointer alive but does not own
  the caller's Rust slice; once the `GpuTransfer` is returned, the borrow ends, so
  this is not safe as an async job source lifetime (`FC-ASYNC-F01`).
- **Legacy staging engine** (`staging.cpp`, `forge-staging`):
  - One in-flight transfer per engine (`engine.inflight`), pinned host buffers via
    `cuMemAllocHost` (`host_pinned`), pageable host via `malloc`, device via
    `cuMemAlloc`; engine retains/release primary context via
    `cuDevicePrimaryCtxRetain`/`cuDevicePrimaryCtxRelease` (stabilization fix
    `c1152ba`).
  - `fstage_buffer_drop` (additive symbol, `c1152ba`): sets `drop_requested`; defers
    while `inflight`; otherwise releases storage; `finish_deferred_drops_locked`
    runs after completion/abort when quiescent.
  - `fail_transfer_locked`: marks engine unusable; clears in-flight ownership only
    if quiescence is proven (explicit synchronous completion or successful
    `cuStreamSynchronize`); otherwise buffers remain in-flight and unreleasable.
    `fstage_transfer_cancel` returns `FSTAGE_BUSY` for in-flight transfers; engine
    destroy refuses while in-flight or buffers remain.
  - `fstage_transfer_submit_to_ptr`/`fstage_transfer_submit_batch_to_ptr` accept raw
    external device pointers with no provider ownership/lifetime validation of the
    destination pointers; they are legacy synchronous/single-flight helpers and
    excluded from the first async contract (`FC-ASYNC-F10`). File staging helpers are
    synchronous host calls.

### Audit classification

- Runtime-owned pinned host allocation and synchronous staging: **IMPLEMENTED**,
  **TESTED**/**HARDWARE-VALIDATED** in staging/foundation suites (normal paths).
- External host registration borrow/lifetime: **IMPLEMENTED** with documented async
  lifetime gap (`F01`); safe for synchronous/owned uses, **UNSUPPORTED** as a future
  async job source without an owned/leased pinned handle.
- Legacy staging raw external-pointer batch path and single-in-flight engine:
  **IMPLEMENTED**, **HARDWARE-VALIDATED** for tested normal paths; **UNSUPPORTED**
  as a multi-job async provider and excluded from initial pipeline scope (`F10`).
- Legacy staging failure-injection paths: **UNTESTED** on hardware.

## 5. Completion, failure, quarantine and cancellation

### Observed implementation

- `GpuAsyncState` is `Pending | Completed | Failed`; `query`/`wait`/`wait_timeout`
  drive fence observation; failure latches the process-wide GPU safety quarantine
  and retains leases/tensors; failed `Drop` never frees retained ownership.
  Child-process unit tests exercise failed-operation retention and completion-fence
  failure quarantine.
- `GpuTransfer` has `query`/`wait`/`wait_timeout`/`cancel` and a bounded safety
  observation; native failure paths record failure code/cause/source/message/fault
  epoch and quarantine affected operations/resources/devices/runtime. `GpuTransfer`
  has no `Drop` impl; dropping the handle does not cancel the native operation, and
  the operation record remains in the runtime until destroy.
- `GpuRuntime::shutdown` (`RuntimeInner::shutdown` ~400–444) refuses when the process
  is quarantined or external streaming keepalives are live; otherwise calls
  `fgpu_runtime_destroy`. `fgpu_runtime_destroy` phase 1 refuses if the runtime is
  quarantined, pushes each initialized CUDA context, calls `cuCtxSynchronize`,
  polls all operations, quarantines and refuses if synchronization fails or any
  operation remains pending; phase 2 destroys events/streams/resources/bindings/
  contexts, erases the runtime handle, and reports the first destructive error.
  Handles from a shut-down runtime return `GpuError::Shutdown`.
- `Context::drop` synchronizes native execution, clears observers/stores, and leaks
  unsafe teardown state if cleanup fails or quarantine is already active.
  `GpuPagedKv::drop` and `GpuPagedKvCopyOperation::drop` follow the same
  fail-closed/retain-on-uncertainty rule.
- Cancellation:
  - `GpuTransfer::cancel` / `GpuAsyncOperation::cancel` return
    `CancellationUnsupported` while pending; completed/failed operations return
    their state/report.
  - Legacy staging `fstage_transfer_cancel` returns `Busy` while in-flight; no
    in-flight CUDA copy cancellation is attempted.
  - Synchronous callback-scoped expert `Cancelled`/error/panic rollback paths exist
    and are hardware-tested for callback windows; live in-flight CUDA cancellation
    during an async DMA/kernel is not supported or hardware-tested.

### Audit classification

- Normal completion/failure/quarantine state handling and fail-closed source logic:
  **IMPLEMENTED**; normal paths **HARDWARE-VALIDATED** (RTX 3050 suites); child
  process failure retention tests **TESTED** on CPU.
- Hardware fault injection, GPU reset/device loss, fatal CUDA error injection,
  quarantine recovery and same-process recovery: **UNTESTED**; process restart is
  the only documented recovery, and quarantined memory remains held until process
  exit.
- In-flight cancellation: **UNSUPPORTED** (explicit error) and **UNTESTED** on
  hardware.

## 6. Shutdown/drain vs future job-aware refusal contract

**Current behavior (`ed24ac2`/`635cc40`):**

- `GpuRuntime::shutdown` checks process quarantine and external streaming keepalive
  guards, but does **not** refuse merely because a `GpuTransfer` or other pending
  operation handle exists. Native `fgpu_runtime_destroy` synchronizes all CUDA
  contexts (draining pending transfers), polls operations, and then destroys the
  runtime if no operation remains pending and no quarantine occurred. Handles then
  report `Shutdown`; this drain is not a job completion proof and does not publish
  completion. This is `FC-ASYNC-F06`.
- Legacy staging `fstage_engine_destroy` is stricter: refuses `Busy` while a transfer
  is in flight or buffers remain allocated.
- The future async contract agreed at design level requires provider shutdown to
  refuse `Busy` while unresolved new-contract jobs/retentions exist, with
  consumer-drained terminal proof, timeout retained/refused, no auto-drain/hidden
  completion, and process restart for quarantine/device loss. **That contract is
  not implemented in the current provider API**; it is a design proposal and
  prerequisite for a future implementation campaign.

## 7. Provider findings `FC-ASYNC-F01..F10` (status at `ed24ac2`/`635cc40`)

| Finding | Current behavior (source-verified) | Status in Stage 0 | Future owner/action |
|---|---|---|---|
| **FC-ASYNC-F01** | `GpuTransfer` has no lifetime/ownership of source/destination handles; `GpuExternalHostBuffer<'a>` borrow ends at submit return, so caller can drop/reuse borrowed host slice while async H2D reads it. Native pending retention protects owned allocations only. | **OPEN** (not fixed) | forgeCORE future contract: accept only provider-owned pinned host handles/leases for async jobs; reject borrowed slices; add drop/reuse-before-completion tests. |
| **FC-ASYNC-F02** | Operation handles are runtime-scoped IDs without job/context epoch identity; stale/duplicate observation across runtime/context reuse cannot be attributed to a job. | **OPEN** | forgeCORE future contract: add job identity/generation + runtime/context epoch and stale-rejection tests. |
| **FC-ASYNC-F03** | Pending `cancel()` returns `CancellationUnsupported`; no request/completion cancellation states; native CUDA copy cannot be cancelled in flight. | **OPEN / UNSUPPORTED** | forgeCORE future contract: explicit cancellation state machine, retain until proof, tests asserting unsupported request leaves pending/resources retained. |
| **FC-ASYNC-F04** | Runtime transfer byte counters increment at submission; async expert consumption increments at enqueue/fence record; no completion-time completed/failed byte accounting (`FC-STAB-D06`). | **OPEN** | forgeCORE future contract: completion-time submitted/completed/failed/unknown byte accounting; fix or exclude enqueue-time consumption counters. |
| **FC-ASYNC-F05** | Native `Runtime::operations` map has no prune/erase path; terminal operation records remain until runtime destroy. | **OPEN** | forgeCORE: bounded/pruned operation history after safe observation, preserving live-handle terminal observation; tests. |
| **FC-ASYNC-F06** | `GpuRuntime::shutdown` drains contexts and destroys runtime even with pending `GpuTransfer`; handles return `Shutdown`, not completion proof; no job-aware `Busy` refusal. | **OPEN** | forgeCORE future contract: refuse `Busy` while unresolved jobs/retentions exist; consumer-drained terminal proof; tests for pending-job refusal/timeout. |
| **FC-ASYNC-F07** | `Context::cuda_record_event`/`cuda_wait_for_event` do not validate event runtime/device/primary-context ownership against the context; mismatch can quarantine a healthy context. | **OPEN** (`FC-STAB-D05`) | forgeCORE hardening: runtime/device/handle ownership validation before native event record/wait; negative tests. |
| **FC-ASYNC-F08** | Generic `Context::memory()` mutators bypass GPU paged-KV mirror; populated model paged-KV fork blocked (`D01`/`D02`); group binding uses per-resource native RPCs (`D03`). | **OPEN** (excluded from initial pipeline, not resolved) | forgeCORE separate provider milestone: mirror-aware/fail-closed guard or native cell/table copy contract; owner-thread serialization; see §8. |
| **FC-ASYNC-F09** | No hardware fault injection/device-loss validation; CUDA free/destroy error paths source-audited fail-closed; in-flight live cancellation untested. | **OPEN / UNTESTED** | forgeCORE future validation campaign with fault hooks/device-loss matrix before production/overlap claims. |
| **FC-ASYNC-F10** | Legacy staging engine is single-in-flight and has raw external device-pointer batch paths; file staging helpers are synchronous host calls. | **OPEN / BOUNDARY** | forgeCORE: keep initial contract on R12.0 runtime/owned buffers; document legacy staging as separate synchronous/advanced helper; require owned destinations/leases for batch paths or exclude. |

All ten findings remain open as documented; none was fixed or narrowed by this
audit-only campaign. They are inputs to a future authorized contract/implementation
campaign, not implementation work authorized here.

## 8. Paged-KV blockers `B1`/`B2`/`B3`, COW and sequence limitations

| Blocker / limitation | Source-verified behavior | Status | Implication for async work |
|---|---|---|---|
| **B1 — populated model-level GPU paged-KV fork** (`FC-STAB-D01`, `XR-02`) | Native `llama_kv_cache::paged_kv_set_sequence` requires destination committed-token count to match existing native cells/token count; Rust `PagedKvStore::prepare_fork_sequence` (~1465–1488) can copy `committed_tokens`, but model-level fork is only validated with an empty destination sequence (`committed_tokens = 0`) in `cuda_paged_kv_ownership_real`. Populated fork is not supported by the provider contract. | **UNSUPPORTED / BLOCKED** (explicitly excluded from initial pipeline; not resolved) | Do not rely on populated model fork or shared-prefix sequences. RAMforge's placeholder + `Memory::copy_seq` workaround is outside provider guarantee (`XR-02`) and conflicts with `D01`/`D02`. |
| **B2 — generic `Context::memory()` surgery while GPU paged-KV active** (`FC-STAB-D02`) | `Memory::{clear, remove_range, copy_seq, keep_seq, shift_positions, scale_positions}` (`memory.rs`) call native `llama_memory_*` directly; there is no check for open GPU paged-KV and no sync of Rust `PagedKvStore` blocks/sequences/retentions/generations. | **OPEN / BLOCKED** (explicitly excluded; no fail-closed guard implemented) | Before any future pipeline combines GPU paged-KV with async transfer jobs, forgeCORE must add a fail-closed guard or mirror-aware wrappers; current exclusion is not resolution. |
| **B3 — native single-call group atomicity** (`FC-STAB-D03`) | Group bind/unbind uses per-resource native RPCs; safe Rust validates the group and rolls back with snapshots on the owner thread; no native single-call group atomicity exists for concurrent cross-thread mutation. | **OPEN / PARTIAL** (safe single-owner rollback hardened; no native atomicity) | Initial pipeline must remain single-owner/owner-thread serialized and must not perform concurrent cross-thread group mutation; a future native atomic group operation is required if concurrency is widened. |
| **Paged-KV COW byte rollback / sequence replacement** (`D08`) | `cow_prepare_write` (~2387–2413) copies shared/immutable blocks to supplied spare destination blocks via D2D, awaits targeted event completion, and atomically republishes the sequence block table with a new generation; failures preserve the original mapping and do not publish a destination. However, bytes already copied into spare destination blocks are not rolled back, and there is no model-level sequence replacement contract. | **PARTIAL / OPEN** (excluded from initial pipeline) | Do not depend on COW spare-byte rollback or sequence replacement for async pipeline publication; existing empty-fork/COW normal paths remain validated only for documented scope. |
| **COW/fork scope limits** | `cuda_paged_kv_ownership_real` validates standalone block fork/COW and model empty-sequence fork/copy/COW; populated model fork is not validated; `cuda_paged_kv_real` validates standalone GQA attention/append and model Qwen2MoE prefill/decode/append (plus an opt-in Qwen2.5 local-model test skipped without a model path). | **PARTIALLY-VALIDATED / SCOPED** | Do not infer arbitrary-model paged-KV support, populated fork, quantized KV, MLA/SWA/PLE/multi-position or mixed CPU/CUDA paged placement; see `docs/PAGED_KV_SCOPE_AND_LIMITATIONS.md`. |

Exclusion of B1/B2/B3/COW from the first async pipeline scope does **not** resolve the
underlying blockers (`D01`/`D02`/`D03`/`D08`/`XR-02`); they remain open and are
tracked in [`RISKS_AND_BLOCKERS.md`](RISKS_AND_BLOCKERS.md).

## 9. Lifecycle audit conclusion

- The existing provider baseline (`ed24ac2`/`635cc40`) has coherent generation/
  identity checks, lease/retention/deferred-release lifecycle, event/fence ordering
  and fail-closed quarantine behavior for the documented existing APIs. Campaign
  CPU and RTX 3050 tests support those normal-path behaviors.
- It does **not** implement a general async transfer-job contract: `F01`–`F10`
  remain open, future job-aware shutdown refusal is not implemented, and hardware
  fault injection/device-loss/cancellation/quarantine recovery remain untested.
- B1/B2/B3/COW/sequence blockers remain open; initial-scope exclusions are not
  resolution.
- Therefore baseline adoption is **GO WITH PREREQUISITES** for a separate
  RAMforge-owned adoption/rebuild milestone, while async contract/pipeline/overlap/
  production remain **NO-GO**.
