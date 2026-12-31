# FC-ASYNC-01 provider asynchronous expert-transfer job primitive

**Status:** current reference for the additive FC-ASYNC-01 provider contract
(contract version **1**). **Date:** 2026-12-23.
**Scope:** forgeCORE provider primitive only; no RAMforge/Studio changes, no
scheduler/prefetch/overlap policy, no publication/binding automation.
**Manual validation:** **NOT TESTED**.

Related design records (historical/design context): [`ASYNC_PIPELINE_READINESS.md`](ASYNC_PIPELINE_READINESS.md),
[`NATIVE_TRANSFER_LIFECYCLE.md`](NATIVE_TRANSFER_LIFECYCLE.md),
[`FORGECORE_ASYNC_ARCHITECTURE.md`](FORGECORE_ASYNC_ARCHITECTURE.md),
[`RESOURCE_OWNERSHIP_AND_COMPLETION.md`](RESOURCE_OWNERSHIP_AND_COMPLETION.md),
[`IMPLEMENTATION_PHASE_PLAN.md`](IMPLEMENTATION_PHASE_PLAN.md).

## 1. Contract surface

The primitive lives in `forge_core::gpu::expert_transfer` and is re-exported at
the crate root:

- `GPU_EXPERT_TRANSFER_CONTRACT_VERSION = 1`
- `MAX_EXPERT_TRANSFER_HISTORY = 64`
- `GpuExpertTransferJob`, `GpuExpertTransferJobId`,
  `GpuExpertTransferState`, `GpuExpertTransferSnapshot`,
  `GpuExpertTransferCapabilities`, `GpuExpertTransferStats`
- `GpuRuntime::{submit_expert_transfer, expert_transfer_capabilities,
  expert_transfer_stats, expert_transfer_history, expert_transfer_record,
  transfer_accounting, runtime_epoch}`
- `GpuTransferAccounting` (completion-time runtime transfer accounting)
- `GpuExpertTransferJob::{contract_version, job_id, capabilities, state,
  snapshot, failure, completion_fence, safety, query, wait, wait_timeout,
  cancel}`

Existing public Rust signatures, contract versions, error enum variants and
C struct layouts are preserved. Native backing additions in
`forge-staging/native/gpu_runtime.{h,cpp}` are additive C ABI symbols/fields
(`fgpu_buffer_retain`, `fgpu_transfer_release`,
`fgpu_runtime_get_transfer_accounting`, `fgpu_runtime_operation_count`,
`fgpu_transfer_accounting`); the pinned llama.cpp series/manifest remains
**14 patches / 30 files** at `517de4be6d22b2a9d6612a384d8d4520ba519cd5`
(`b13531`).

## 2. Initial scope and exclusions

Enabled scope is **owned runtime-minted `HostPinned` source → owned
runtime-minted writable `DeviceLocal` destination on the same runtime/device**,
single-owner-thread use. Validation occurs before retention or GPU work:

- same runtime, active handles, nonzero in-bounds ranges, writable destination,
  distinct source/destination, same CUDA device initialized/available;
- source must be `HostPinned` + `Owned` + not registered-host; borrowed
  `GpuExternalHostBuffer` slices, pageable sources and external registrations
  are rejected;
- destination must be `DeviceLocal` + `Owned`; device views/external
  registrations are rejected;
- source/destination must have no conflicting active operations, leases or
  bindings (`Busy` before native stream/resource mutation).

Explicit exclusions/non-claims: D2H/D2D/H2H job variants, borrowed host
sources, device views, caller-supplied raw streams/events, in-flight
cancellation, automatic compute-stream publication/binding, schedulers,
prefetch/backpressure/cache policy, multi-GPU/peer transfers, device-loss
recovery, and any pipeline/overlap/performance claim. Legacy `GpuTransfer`
auto-drain shutdown behavior is unchanged; the new job guard applies only to
`GpuExpertTransferJob`.

## 3. Lifecycle and identity

States are `Pending → Completed | FailedRetained`:

- **Submission is never completion.** `submit_expert_transfer` returns a
  `Pending` handle even if the copy finishes immediately. Completion requires
  both the native transfer report and the provider completion fence to prove
  completion.
- **Identity:** `GpuExpertTransferJobId { runtime_epoch, job_id,
  job_generation }`. `runtime_epoch` is unique per live runtime incarnation in
  the process; `job_id` is monotonic per runtime; `job_generation` is exactly
  validated by history lookup (`StaleGeneration` on mismatch, `InvalidArgument`
  on foreign runtime epoch).
- **Retention:** each job explicitly retains source/destination handles using
  native handle reference counts and owns the R12.0 transfer operation, a
  provider-owned transfer stream and a provider-owned completion fence. Native
  operation references hold source read + destination write until completion
  proof; caller mutation/strict release/binding/publication/duplicate target
  jobs are refused while pending. Caller `drop`/deferred drop while pending
  releases only the caller's handle reference; the job keeps backing memory
  alive until completion.
- **Completion:** on proof, the provider releases completion-associated
  retentions exactly once, releases the provider stream and prunes release-safe
  native operation metadata. The destination is **not** automatically
  bound/published; publication remains a separate owner-thread step.
- **Failure:** any post-submission failure/uncertainty (native query/wait
  failure, quarantine/device loss, completion fence not recorded, identity
  mismatch, cleanup failure) transitions to `FailedRetained`: all ownership is
  retained without running destructors, the process safety latch is armed, and
  the typed error is stable under repeated observation. Source/destination bytes
  and leases are never freed or published.
- **Timeout/cancellation:** `wait_timeout` returns `NotReady` and leaves the job
  pending/retained. `cancel` on a pending job returns
  `CancellationUnsupported` and changes nothing; completed/failed jobs return
  their terminal state/error idempotently. No `Cancelled`/`CancelRequested`
  state is fabricated.
- **Drop:** dropping a pending handle waits for terminal proof before releasing
  ownership; a failed handle leaks all retained ownership and keeps the runtime
  shutdown gate closed.

## 4. Shutdown and bounded history

- `GpuRuntime::shutdown` refuses with `Busy` while any job is unresolved
  (pending or failed-retained); `safety_observation().can_shutdown` reflects
  the gate. After proven completion and retention release, shutdown proceeds
  normally. Shutdown is never treated as job completion or publication proof.
- Per-runtime Rust terminal history is bounded at
  `MAX_EXPERT_TRANSFER_HISTORY = 64` metadata-only `GpuExpertTransferSnapshot`
  entries with explicit eviction accounting; it never owns resources. Oldest
  evicted records return `None` from `expert_transfer_record`; live job handles
  retain their own immutable terminal snapshot.
- Native `Runtime::operations` is bounded by pruning released terminal
  operations on completion/release (plus a hard cap of 4096 live/retained
  records). Failed/quarantined records remain retained for safety diagnostics.

## 5. Completion-time accounting

- **Job-scoped accounting** (`GpuExpertTransferSnapshot` and
  `GpuExpertTransferStats`): submitted bytes are recorded at acceptance;
  completed bytes become nonzero only on proven completion; failed bytes are
  recorded only on terminal `FailedRetained`; pending bytes remain in flight.
  A single CUDA copy has no partial byte-progress contract (completed bytes are
  `0` or the full requested length; failed jobs report the full failed/unknown
  byte count, never a partial success).
- **Native transfer accounting** (`GpuRuntime::transfer_accounting`,
  `fgpu_transfer_accounting`): submitted/completed/failed/unknown bytes and
  operation counts; completed/failed byte counters are promoted only on native
  completion/failure proof. Existing `GpuRuntimeStats.transfer_*` fields remain
  legacy request/submission accounting and are documented as such; new
  consumers must use completion-time accounting for admission/backpressure.
- **Streaming consumption counters:** dense async
  (`GpuDenseStreaming::matmul_bound_async`), expert async
  (`GpuExpertStreaming::mul_mat_id_selected_async`) and paged-KV async
  store/attention (`GpuPagedKv::{store_layer_async, attn_layer_async}`) now
  promote consume/read/write counts only after the completion fence proves
  completion, exactly once. Synchronous paged-KV store/attention likewise defer
  custom per-block completion I/O weights onto the retained operation lease
  until `synchronize()`. Failed operations record zero consumption. Metadata
  transfer byte fields remain queued-metadata accounting (separate from
  completion-time data-transfer/consumption counters).

## 6. Failure injection, event ownership and regressions

- **F07 event ownership:** `Context::{cuda_record_event, cuda_wait_for_event,
  cuda_record_completion_fence}` now validate event activity, runtime
  incarnation epoch and CUDA device ordinal against the context's CUDA device
  before native interop; mismatches return typed `InvalidArgument`/`Unsupported`
  without quarantining a healthy context. CPU contexts retain truthful
  `Unsupported`.
- **Failure injection:** deterministic tests use a synthetic state machine for
  timeout/cancel/idempotence/history/shutdown/accounting, and the existing
  internal native test seam `fgpu_test_force_device_quarantine` on RTX 3050 for
  post-submission native failure/quarantine/process-latch/shutdown-refusal.
  Hardware device-loss/reset injection, cuda-error injection at every native
  call, and quarantine recovery remain **not validated/unsupported**.
- **Regressions preserved:** R11/R12/R13/R14/R15 CPU and RTX suites pass,
  including legacy `GpuTransfer` shutdown-auto-drain behavior, async
  dense/expert/paged paths, deferred release, paged ownership and safety latch
  tests. See [`docs/evidence/FC_ASYNC_01_EXPERT_TRANSFER_2026-12-23/README.md`](evidence/FC_ASYNC_01_EXPERT_TRANSFER_2026-12-23/README.md).

## 7. Finding disposition for initial H2D scope

| Finding | Disposition |
|---|---|
| FC-ASYNC-F01 pending source/destination ownership | Resolved for initial H2D contract: owned pinned host only, explicit native handle retention + source read/destination write refs, borrowed host rejected, caller drop deferred, tests. |
| FC-ASYNC-F02 job identity/epoch | Resolved: runtime epoch + monotonic job id/generation, history lookup foreign/stale rejection, stable terminal snapshots. |
| FC-ASYNC-F03 cancellation semantics | Resolved: pending cancel explicitly unsupported and non-destructive; terminal cancel idempotent; no false cancellation proof. |
| FC-ASYNC-F04 completion-time accounting | Resolved for job/transfer bytes and dense/expert/paged consumption/read/write counters; legacy submission stats remain documented request counters. |
| FC-ASYNC-F05 bounded history | Resolved: bounded Rust metadata history + eviction counters; native terminal operation pruning/release + hard cap; tests on CPU/CUDA. |
| FC-ASYNC-F06 shutdown semantics | Resolved for new job contract: worker shutdown guard refuses `Busy` while pending/failed-retained, no auto-drain completion proof, clean drain succeeds after proof, failure retains/latches/refuses. |
| FC-ASYNC-F07 event ownership/device validation | Resolved: context event APIs validate runtime epoch/device ordinal before native calls; negative hardware regression added. |
| FC-ASYNC-F08 paged-KV blockers / cross-thread group atomicity | Remains explicitly out of initial scope (B1/B2/B3/COW exclusions unchanged). |
| FC-ASYNC-F09 failure injection/device loss | Bounded test-seam validation only; hardware device-loss/reset and recovery remain unsupported/untested. |
| FC-ASYNC-F10 legacy staging/raw external pointer paths | Legacy staging helpers remain separate synchronous/advanced surfaces; excluded from the job contract. |

**Readiness remains unchanged:** the provider primitive is implemented and
locally validated for the documented H2D scope, but RAMforge adapter/policy
integration, hardware fault-injection/device-loss matrix and separate
authorization are still required for pipeline/overlap/production readiness.
Manual validation remains **NOT TESTED**. This record does not claim Hub state
was updated or that Stage 1 overall exit criteria are complete.

## 8. FC-ASYNC-02 assurance addendum (2026-12-23)

Independent FC-ASYNC-02 review found and resolved these provider-contract
issues before publication of the provider candidate:

| ID | Finding / consequence | Resolution |
|---|---|---|
| FC-ASYNC-02-F01 | `GpuExpertTransferSnapshot.submitted_ns` came from the native steady-clock report while `terminal_ns` used Unix wall time, making timestamps non-comparable across clock domains. | Snapshot submission timestamp is now captured in Unix wall-clock nanoseconds; `submitted_ns`/`terminal_ns` are documented and regression-asserted in the same domain. |
| FC-ASYNC-02-F02 | The runtime unresolved-job shutdown guard was incremented only after native submission/fence creation, leaving a race where concurrent runtime shutdown could auto-drain an in-progress submission before the job guard existed. | The unresolved guard is acquired before retention/native submission, aborted on clean pre-submit failure, and retained fail-closed on uncertain/post-submit failure; successful jobs inherit the pre-acquired guard. |
| FC-ASYNC-02-F03 | Job id allocation used `fetch_add`, which could wrap to zero/reuse identity after `u64::MAX` despite the exhaustion check. | Non-wrapping compare-exchange allocation stops at identity exhaustion and never reuses an id. |
| FC-ASYNC-02-F04 | Stats/history and unresolved-job atomic updates occurred in different orders, so a concurrent read-only observer could see transiently inconsistent `inflight`/`unresolved`/history facts. | Counters/history and the unresolved atomic are updated coherently under the job-state lock; read-only observations take the same lock. |
| FC-ASYNC-02-F05 | A base device buffer with live device views could be selected as a job destination, and views could be created/bound while a job operation was pending, weakening the explicit view/publication exclusions. | Job validation rejects live views on both endpoints; native view creation refuses retained/active owners; native binding creation checks underlying owner pending operations/accesses. |
| FC-ASYNC-02-F06 | Synthetic completed-job safety observation reported a retained transfer operation after completion in test-only diagnostics. | Completed synthetic jobs now report zero retained transfer operations, consistent with native handles. |
| FC-ASYNC-02-F07 | Historical design/readiness documents still described all async contract work as unimplemented or no-go without distinguishing the locally implemented provider primitive from pipeline readiness. | Design/readiness/API documentation now distinguish locally implemented/tested provider contract from outstanding RAMforge integration, publication/adoption, device-loss limits and pipeline/overlap/production no-go verdicts. |

The exact provider commit, native pin/manifest and final FC-ASYNC-02 validation
evidence are recorded in
[`docs/evidence/FC_ASYNC_02_PROVIDER_ASSURANCE_2026-12-23/README.md`](evidence/FC_ASYNC_02_PROVIDER_ASSURANCE_2026-12-23/README.md).

## 9. FC-ASYNC-03 multi-transfer lifecycle, failure and cancellation model (2026-12-23)

FC-ASYNC-03 adds no provider API or contract-version change: the additive
`GPU_EXPERT_TRANSFER_CONTRACT_VERSION = 1` contract is unchanged. The campaign
establishes and validates how multiple provider jobs coexist, how their
ownership/failure/accounting remains coherent, and what cancellation can mean
at each stage across the forgeCORE/RAMforge boundary.

### 9.1 Multiple transfer jobs

- Multiple pending `GpuExpertTransferJob` handles may coexist on one runtime
  and device when each job uses distinct owned pinned-host source and writable
  device-local destination buffers (the initial H2D scope). Each job has its
  own provider job id/generation, retained source/destination handles,
  operation read/write references, provider-owned transfer stream and
  completion fence. Shared/conflicting source or destination reuse while
  pending is rejected `Busy` before new native work.
- Provider job identities remain monotonic/non-wrapping; each job completes or
  fails independently. Completion of one job releases only that job's
  retentions and decrements the unresolved-job guard once. A
  `FailedRetained` sibling remains unresolved even if another job completes;
  runtime shutdown remains `Busy` until every job is resolved cleanly (or is
  permanently blocked by process quarantine/restart).
- Provider side has no queue/scheduler/prefetch/publication policy: bounded
  outstanding/staging/group capacity, polling order and publication decisions
  are RAMforge policy. Provider job history remains bounded metadata
  (`MAX_EXPERT_TRANSFER_HISTORY = 64`) and never retains resources.

### 9.2 Failure and accounting model

- **Before submission:** pure validation rejects runtime/device/range/placement/
  view/access/conflict/device-state problems before identity consumption,
  retention, native submission or stats/accounting changes.
- **After submission, before a job handle is returned:** job identity and the
  unresolved guard are established before native retention/submission. If a
  native transfer was accepted but completion-fence creation fails, the
  provider latches process safety, leaks the potentially referenced ownership
  (fail-closed retention), records the reserved job identity as
  `FailedRetained` with full failed bytes in stats/history, and leaves the
  unresolved guard active. An uncertain native submission failure records the
  same retained-failure facts (`native_operation_id`/`completion_event_id` may
  be `0` when no native id was reported); clean pre-submit failures abort the
  guard and release temporary acquisitions without job accounting residue.
- **Pending execution:** timeout returns `NotReady` and leaves the job pending
  and retained. Repeated `query`/`wait`/`cancel` terminal observations are
  idempotent and never double-release retentions or double-account bytes.
  `drop` of a pending handle waits for terminal proof; a failed-retained handle
  leaks ownership and keeps shutdown blocked.
- **Provider failure/quarantine:** any post-submission failure/uncertainty is
  terminal `FailedRetained`: process latch, full requested byte length in
  failed bytes, no completed bytes, no publication/binding, all ownership
  retained for process lifetime, and runtime shutdown refusal. The process latch
  also refuses strict buffer releases for unrelated handles until restart; a
  successfully completed sibling releases only its own job retentions.
- **Consumer-side lifecycle:** provider completion is not publication. RAMforge
  owns completion observation, native registration, group progress and explicit
  publication/discard. A failure in one consumer group member leaves completed
  siblings registered but unpublished/unbindable for that group and latches
  consumer fail-closed admission/publication; the exact consumer semantics and
  suite are recorded in RAMforge FC-ASYNC-03 evidence and Hub.

### 9.3 Cancellation by lifecycle stage

The provider does not fabricate a successful cancellation state for CUDA async
copies. Cancellation meaning is stage-dependent and split across providers and
consumer policy:

| Stage | Provider behavior | Consumer policy / safe action |
|---|---|---|
| Before admission/submission | Validation/admission failure has no provider job or side effect | No job exists to cancel; retry after capacity/budget adjustment or discard the pending group/member |
| Pending provider work | `cancel()` returns `CancellationUnsupported`; state/resources/accounting unchanged; timeout is not cancellation | Keep pending/retained, continue completion observation or fail-closed latch; no in-flight cancellation claim |
| Provider completion observed, unpublished | Provider job is `Completed`, retentions released once; `cancel()` returns `Completed` (not cancellation) | RAMforge owns the unpublished resource/group; discard explicitly (group discard/release) if not wanted; never auto-publish |
| Registered/published/bound resource | Provider job remains terminal `Completed` metadata only; no resource ownership by job | RAMforge unbinds and releases explicitly at a quiescent boundary; no fabricated `Cancelled` state |
| `FailedRetained` / quarantine | Stable terminal error; ownership leaked/retained; process restart required; shutdown refused | Consumer fail-closed; no release/reuse/cancellation; restart process and rebuild state |
| Discarded/released | Provider job history remains terminal immutable metadata | Consumer lifecycle reports released/discarded, publication invisible; no further action |

Safe in-flight cancellation would require a new provider contract/version
with native proof that no source read/destination write remains (or explicit
quarantine of unproven resources), plus hardware validation and compatibility
migration. No such contract extension is claimed or implemented; the existing
version 1 contract remains honest about unsupported pending cancellation.

### 9.4 Limits and evidence

FC-ASYNC-03 provider validation covers deterministic CPU multi-job/failure
accounting, an RTX 3050 multi-job real H2D lifecycle with independent completion
and D2H verification, and a deterministic child-process post-submit fence
failure injection preserving retained-failure accounting and process latch.
Hardware device-loss/reset, in-flight cancellation, multi-GPU, quantized/F16/
BF16 async experts, real-model inference, overlap/prefetch/performance and
manual validation remain unsupported/untested/NO-GO. Evidence:
[`docs/evidence/FC_ASYNC_03_TRANSFER_PIPELINE_FAILURE_ASSURANCE_2026-12-23/README.md`](evidence/FC_ASYNC_03_TRANSFER_PIPELINE_FAILURE_ASSURANCE_2026-12-23/README.md).

## 10. Additive provider observation contract (FC-N3.5-01, 2026-12-27)

Without changing `GPU_EXPERT_TRANSFER_CONTRACT_VERSION = 1`, this document's
stats/snapshot/job APIs or the native provider, FC-N3.5-01 adds an additive
observation contract
(`GPU_EXPERT_TRANSFER_OBSERVATION_CONTRACT_VERSION = 1`):
`GpuExpertTransferLifetimeObservation` via
`GpuRuntime::expert_transfer_lifetime_observation()` and
`GpuExpertTransferPhaseObservation` via
`GpuExpertTransferJob::phase_observation()`. Lifetime wait/duration totals
include terminal jobs evicted from bounded history; `history_*_total` sums cover
only currently retained history. Queue interval is explicitly unavailable
(`None`); completed-job copy/completion wait views are derived from raw provider
`duration_ns`/`wait_ns`; retained-failed recovery is explicitly `ProcessRestart`
with cleanup unsupported. Validation is deferred/not executed in the FC-N3.5-01
campaign; see
[`PROVIDER_OPERATION_OBSERVATION.md`](PROVIDER_OPERATION_OBSERVATION.md) and
[`evidence/FC_N3_5_PROVIDER_OPERATION_OBSERVATION_2026-12-27/`](evidence/FC_N3_5_PROVIDER_OPERATION_OBSERVATION_2026-12-27/README.md).

## 11. Transfer endpoint reservation and timeout hardening (FC-TRANSFER-LIFECYCLE, 2026-12-31)

Source inspection found that expert-transfer preflight (`release_eligible`)
and native job retention were separate operations: `fgpu_buffer_retain` only
incremented `handle_refs` and did not atomically reject an already-retained or
active endpoint. Concurrent submissions could pass preflight together; a shared
source could then be accepted by both jobs because generic native ordering
allows concurrent read-read operations. `handle_refs > 1` was also not a
durable job-reservation signal if the caller dropped its original handle while
a job was pending. Binding/lease/host-I/O and generic transfer paths did not
consistently reject a job-reserved endpoint.

The correction keeps public Rust APIs, contract version 1, C struct layouts
and the native llama.cpp pin/patch series unchanged while making reservation
atomic and exclusive in the native runtime:

- Native `Resource` tracks `job_reservations` separately from `handle_refs`.
  `fgpu_buffer_retain` atomically requires a base allocation, no live views,
  the sole live caller handle, no active operations/leases/bindings, no drop
  request and healthy safety state; duplicate/concurrent retain returns
  `Busy`. The reservation counters are persistent while the job owns the
  endpoint.
- Additive internal `forge-staging` C symbols
  `fgpu_buffer_release_retained` and `fgpu_transfer_submit_reserved` are used
  only by the job path. `GpuRuntime::submit_transfer_reserved` is crate-private;
  public `GpuRuntime::submit_transfer`, binding creation, lease acquisition,
  view creation, host read/write and strict release reject reserved endpoints
  (`Busy`) until the job releases its reservation. A private
  `retained_for_job` marker on `GpuBuffer` routes retained-handle drop to the
  dedicated release operation so caller-handle drop while pending no longer
  erases reservation state.
- Generic wait helpers (`GpuEvent::wait_timeout`, `GpuTransfer::wait_timeout`,
  `GpuPagedKvCopyOperation::wait_timeout`, `GpuAsyncOperation::wait_timeout`)
  now use checked deadline arithmetic and return `InvalidArgument` for an
  overflowing timeout instead of panicking. `wait_timeout` on the expert job
  already had this guard.

Validation executed 2026-12-31 on isolated CPU/CUDA builds at unchanged
`b13531` + 16 patches / 30 files and RTX 3050: CPU/CUDA workspace **593/0/91**
each, targeted RTX 3050 suites **54/0** (including the new two-thread barrier
exclusive-reservation test and the existing deferred-release/multi-job tests),
ignored transfer lib tests **3/0**, and `scripts/verify.sh --cuda` exit 0.
Standard Clippy passes with pre-existing warning lines; strict `-D warnings`
remains blocked by the same 7 pre-existing library diagnostics. External-model
Qwen2.5 test was filtered (`FORGE_PAGED_KV_MODEL` unset); manual/real-model/
performance validation remains **NOT TESTED**. Evidence:
[`evidence/FC_TRANSFER_LIFECYCLE_2026-12-31/README.md`](evidence/FC_TRANSFER_LIFECYCLE_2026-12-31/README.md).

## 12. Cancellation and abandonment semantics (FC-TRANSFER-CANCELLATION, 2026-12-31)

`GpuExpertTransferJob::cancel` now polls completion/failure through `query()`
before classifying; an already-completed job returns `Completed`, not
`CancellationUnsupported`. The additive `request_cancel()` method returns
`GpuCancellationOutcome::{CompletedBeforeCancellation,
CancellationRequestedNotInterruptible, FailedRetained}` without fabricating
in-flight interruption.

Additive `GPU_CANCELLATION_CONTRACT_VERSION = 1` and
`GpuCancellationRequest` allow pre-submission cancellation tokenization.
`GpuRuntime::submit_expert_transfer_cancellable` runs all validation/setup and
commits the token atomically before native submission. If cancellation wins
before that commit, temporary endpoint reservations and the transfer stream are
released and `GpuCancellableSubmission::Cancelled(CancelledResourcesReleased)`
is returned with zero job/accounting/unresolved residue. After commit, token
cancellation returns `CancellationRequestedNotInterruptible`.

`GpuExpertTransferJob::abandon(self)` explicitly abandons caller waiting and
ownership: if pending, job ownership moves to a provider background observer
and the call returns `AbandonedPendingCompletion` immediately; retained
source/destination handles, endpoint reservations, stream/fence and memory stay
retained until completion is proven, then ownership is released and accounting
updated. Failure keeps fail-closed retention/process quarantine and shutdown
refusal. `Drop` without explicit abandonment keeps the previous blocking drain
behavior. `GpuExpertTransferJob` is now move-safe (`Send`) so the provider
worker can own an abandoned job while the handle remains single-owner.

In-flight CUDA copies remain non-interruptible; no `Cancelled` state is added.
At FC-TRANSFER-CANCELLATION publication time the owner-thread non-`Send` ggml
lease/tensor handles did not offer nonblocking abandonment; FC-TRANSFER-RETIREMENT
section 13 adds an explicit owner-thread retirement queue while preserving the
existing Drop behavior. Validation executed 2026-12-31: CPU/CUDA workspace **604/0/93**
each, RTX 3050 targeted **56/0**, ignored transfer lib tests **3/0**,
`scripts/verify.sh --cuda` exit 0; external-model Qwen2.5 test filtered
(`FORGE_PAGED_KV_MODEL` unset), manual/performance validation **NOT TESTED**.
Evidence:
[`evidence/FC_TRANSFER_CANCELLATION_2026-12-31/README.md`](evidence/FC_TRANSFER_CANCELLATION_2026-12-31/README.md).

## 13. Owner-thread retirement for non-Send ggml handles (FC-TRANSFER-RETIREMENT, 2026-12-31)

`GpuAsyncOperation`, `GpuAsyncTensor` and `GpuPagedKvCopyOperation` own `Rc`-backed
ggml tensors/leases and remain `!Send + !Sync`; background workers cannot own
them without an unsound `Send` impl. Additive
`GPU_OWNER_RETIREMENT_CONTRACT_VERSION = 1` exports `GpuOwnerRetirementQueue`
(created and used on the owner thread), `GpuOwnerRetirementOutcome`
(`PendingOwnerThreadDrain`, `CompletedAndReleased`,
`FailedRolledBackAndReleased`, `FailedRetained`) and
`GpuOwnerRetirementObservation`.

`retire_async_operation`, `retire_async_tensor` and `retire_paged_kv_copy`
poll completion once without blocking and return `PendingOwnerThreadDrain`
while retaining the handle, completion fence, leases, tensors/pre-images and
backing memory. A later owner-thread `drain()` polls again, releases completed
or rolled-back work, or disposes failed-retained work through existing
fail-closed `Drop`. `try_shutdown()` refuses `Busy` while pending and
`DeviceUnavailable` after failed-retained work; successful completion allows
the queue to be dropped. Wrong-thread calls are rejected without polling or
destruction; foreign-thread queue Drop leaks fail-closed. Destroying the queue
on the owner thread with pending work falls back to existing safe handle Drop
(blocking/fail-closed), not nonblocking abandonment. In-flight CUDA work
remains non-interruptible and all FC-TRANSFER-CANCELLATION semantics are
preserved. Validation: 7 retirement unit tests, 2 paged-copy retirement tests,
a not-`Send` compile-fail doctest, dense pending/session-shutdown and paged-copy
pre-image/lease RTX 3050 tests; full CPU/CUDA workspace **614/0/96** each and
RTX targeted suites **58/0**. Evidence:
[`evidence/FC_TRANSFER_RETIREMENT_2026-12-31/README.md`](evidence/FC_TRANSFER_RETIREMENT_2026-12-31/README.md).

## 14. Session retirement coordination and shutdown gating (FC-SESSION-RETIREMENT, 2026-12-31)

A second lifecycle gap remained after FC-TRANSFER-RETIREMENT: `GpuDenseStreaming`,
`GpuExpertStreaming` and `GpuPagedKv` had no visibility into handles retired
through an external `GpuOwnerRetirementQueue`, so `shutdown` could return `Ok`
while those handles still retained session leases, tensors, pre-images and
memory. Additive **`GPU_SESSION_RETIREMENT_CONTRACT_VERSION = 1`** adds
`GpuSessionRetirementObservation` and `retirement_observation()` plus retryable
`try_shutdown(&mut self)` on those three sessions.

Session-created handles automatically carry an internal owner-thread tracker
association. Retiring such a handle through any `GpuOwnerRetirementQueue`
updates the session tracker; queue `drain()` and owner-thread queue `Drop`
record terminal disposition. `pending > 0` makes `try_shutdown`/`shutdown`
return `Busy`; `failed_retained > 0` returns `DeviceUnavailable`; completed or
rolled-back transactional retirement is clear and allows shutdown. `try_shutdown`
is repeatable and leaves the session intact on refusal; consuming `shutdown(self)`
delegates through the same gate but consumes on refusal. `safety_observation().can_shutdown`
is false while the retirement gate blocks.

No session-owned queue, background worker, unsafe `Send`/`Sync`, existing
signature/C layout/contract-version or native patch/pin change is introduced.
Queue and session lifetimes remain independent and wrong-thread access/Drop
fails closed; sessions that never retire handles retain existing behavior.
Model-level `Context::gpu_paged_kv_copy_block` operations stay caller-owned
external retirement handles without a session association because Context has
no streaming-session shutdown-result API. Validation: CPU/CUDA workspace
**618/0/97** each, RTX 3050 targeted suites **59/0**, CPU retirement unit tests
**11/0**. Evidence:
[`evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md`](evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md).

## 15. Context-created paged-copy ownership and teardown (FC-CONTEXT-RETIREMENT, 2026-12-31)

`Context::gpu_paged_kv_copy_block` remains intentionally caller-owned and
unassociated (`retirement: None`) with a session retirement tracker. The
returned `GpuPagedKvCopyOperation` owns its R12 transfers/fence, operation/read/
write leases over `PagedKvBlockPayload` registered views and runtime keepalive,
and pre-image scratch leases. `Context::drop` has no success/result API and
only tears down Context-local llama/store references; it cannot destroy the
resources retained by an unresolved operation, and either Context teardown or
owner-thread queue drain may occur first. No Context tracker/registry or
shutdown API was added. Callers must keep base `GpuBuffer` owners alive until
the operation/queue reaches terminal disposition and use explicit owner-thread
`GpuOwnerRetirementQueue` retirement/drain. Validation: CPU/CUDA workspace
**619/0/100** each, RTX 3050 targeted suites **62/0** (three new Context
paged-copy teardown-order tests), CPU retirement unit tests **12/0**. Evidence:
[`evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md`](evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md).
