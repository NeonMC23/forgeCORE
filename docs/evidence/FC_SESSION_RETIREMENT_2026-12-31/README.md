# FC-SESSION-RETIREMENT validation (2026-12-31)

**Repository:** forgeCORE (`NeonMC23/forgeCORE`)
**Tracking issue:** [#32](https://github.com/NeonMC23/forgeCORE/issues/32)
**Baseline public `main`:** `5b480d283ab50784d5bd2b56c8e387a300079f2c`
(FC-TRANSFER-RETIREMENT validation evidence; code HEAD `e733d19`)
**Branch/worktree:** `campaign/session-retirement` /
`/var/tmp/forgecore-session-retirement`
**Validated code HEAD:** `4f2b941ffdd92562d824f46a29397364cf4d41cc`
**Implementation commits:**

- `4a7d38a` — `feat(gpu): coordinate session shutdown with retired handles`
- `4f2b941` — `docs(gpu): document session retirement associations`

**Native provenance:** unchanged upstream `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5`, **16 ordered patches / 30 changed
files**, manifest SHA-256
`68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`.
**Status:** CPU, CUDA-linked, repository CUDA smoke and available RTX 3050
hardware validation **passed**. External-model Qwen2.5 test was filtered;
manual/real-model/performance validation is **NOT TESTED**; strict Clippy
remains blocked by the same 7 pre-existing library diagnostics.

## 1. Result summary

| Area | Result |
|---|---|
| CPU check | Exit 0; 2 pre-existing warnings in `gpu/paged_kv.rs` |
| CPU workspace tests | **618 passed / 0 failed / 97 ignored** across 61 top-level summaries (58 test binaries + 3 doc-test blocks) |
| CUDA-linked check | Exit 0; same 2 pre-existing warnings |
| CUDA-linked workspace tests | **618 passed / 0 failed / 97 ignored** across 61 top-level summaries (58 test binaries + 3 doc-test blocks) |
| RTX 3050 targeted suites | **59 passed / 0 failed** across 11 suites (one external-model test filtered) |
| RTX 3050 ignored expert-transfer lib tests | **3 passed / 0 failed** |
| Repository CUDA smoke | `sh scripts/verify.sh --cuda` exit 0: accelerator probe 1/1, offload smoke 1/1, staging 11/11 |
| Formatting/fixtures/provenance | `cargo fmt --all -- --check` 0; fixtures 28 structural + 5 model hashes; `scripts/verify-native-pin.sh` and `scripts/native_patches.py hash-check` pass; `git diff --check` 0 |
| Documentation | 925 relative links in 166 files, 0 missing |
| Clippy | Standard exit 0 with the same 7 pre-existing library warning lines + 1 ownership-test warning line; strict `-D warnings` exit 101 on the same 7 pre-existing library diagnostics; no new warning from touched code |
| Not run | `native_cuda_model_paged_kv_qwen25_real_prefill_decode_append` (`FORGE_PAGED_KV_MODEL` unset; no model accessed) |

## 2. Source-grounded ownership investigation

### 2.1 Existing ownership and the concrete gap

- `GpuDenseStreaming`, `GpuExpertStreaming` and `GpuPagedKv` own:
  - a non-`Send` `GpuGgmlSession` (raw ggml backend/context, per-context CUDA
    streams/cuBLAS state, runtime `Arc<RuntimeInner>` and safety cell);
  - a shared `NativeStreamingRegistry` and resource payloads;
  - session-owned tensors/cached tables/pending retention containers
    (`ManuallyDrop`) and paged copy pre-images/scratch pools.
- Async submission creates non-`Send` operation handles:
  - dense/expert `GpuAsyncTensor` (output `Tensor` + `GpuAsyncOperation`),
  - paged `store_layer_async` `GpuAsyncOperation`,
  - paged `attn_layer_async` `GpuAsyncTensor`,
  - paged `copy_block` `GpuPagedKvCopyOperation` (two `GpuTransfer`s, fence,
    operation/resource leases and pre-image `GpuScratchLease`s).
- These handles retain completion fences, `Rc<ResourceCore>` leases, `Rc`-backed
  ggml tensor histories and raw native owners until proven completion/failure.
- `GpuOwnerRetirementQueue` owns retired handles on the owner thread and updates
  only its own queue statistics. Before this campaign:
  - session shutdown synchronized the session backend and requested registry
    shutdown, but had no visibility into handles retired to an external queue;
  - a session could return `Ok(...)` from `shutdown` while those handles still
    retained its leases, tensors, pre-images and memory;
  - the returned state sometimes exposed retained counts, but `Ok` was still a
    false claim of successful session shutdown under the lifecycle contract;
  - there was no retryable shutdown attempt that left the session intact while
    owner-thread retirement remained pending.

This is a **genuine shutdown-safety/lifecycle coordination gap**, not an
unavoidable native limitation. The native ownership boundary still requires
that the session never touch or destroy external non-`Send` handles directly;
only the retirement queue may poll/drain/destroy them on the owner thread.

### 2.2 Selected mechanism and rejected alternatives

**Selected: explicit session-retirement association + retryable shutdown gate.**

- Each standalone session creates a private
  `GpuSessionRetirement` tracker (`Rc<RefCell<...>>`, `!Send + !Sync`) on the
  opening/owner thread.
- Every async/paged-copy handle created by that session carries an internal
  optional `GpuRetirementAssociation` referencing the tracker. The association
  contains no native resources and introduces no reference cycle: the session
  holds one tracker reference, handles hold cloned references, queues hold
  handles, and queues are not referenced by sessions.
- When any `GpuOwnerRetirementQueue` retires an associated handle:
  - pending retirement increments the session tracker’s `pending` count;
  - terminal completion/rolled-back/retained outcomes decrement `pending` only
    for that handle (a per-handle pending marker prevents an immediate terminal
    handle from decrementing another handle’s pending count);
  - queue `drain()` and owner-thread queue `Drop` update the tracker with the
    actual blocking/fail-closed terminal disposition.
- Session shutdown methods check the tracker before synchronizing/destroying
  anything:
  - `pending > 0` → `GpuError::Busy`;
  - `failed_retained > 0` → `GpuError::DeviceUnavailable`;
  - rolled-back failures are safely released and do not block shutdown;
  - completed retired handles are cleared and do not block shutdown.
- New non-consuming `session.try_shutdown()` performs the shutdown in place
  when clear and returns the terminal session observation; pending/failed
  refusals leave the session fully intact for repeated attempts. Existing
  consuming `session.shutdown(self)` delegates through the same gate and never
  reports success while associated retirement is blocked.
- A session never owns, polls, drains or destroys the external queue/handles.
  Only the queue drains handles on the owner thread; the session only observes
  the tracker. This is explicit ownership coordination, not hidden background
  work or a new global registry.

**Rejected: session-owned queue as the only coordination path.** It would
duplicate the existing owner-thread queue API, force consumers to move handles
into a second queue, fail to account for handles already retired through a
caller/maintained `GpuOwnerRetirementQueue`, and complicate queue/session
lifetime ordering. The association approach closes the gap for every existing
queue use while preserving session/queue independent lifetimes.

**Rejected: background worker/global registry.** Non-`Send` ggml handles cannot
be moved to a background worker safely, and implicit global registries would
violate explicit ownership and add hidden lifetime/order state. No unsafe
`Send`/`Sync` was added.

### 2.3 Lifetime and thread rules

- **Session outlives queue:** queue drains/updates the still-live tracker.
- **Queue outlives session:** handles keep tracker clones alive; session Drop
  runs existing owner-thread synchronize/cleanup, then later queue drain/release
  updates the surviving tracker without dangling references. A successful queue
  lifetime path is exercised on RTX 3050 by dropping a consuming-refused dense
  session before draining its queue.
- **Queue dropped on owner thread before session:** queue `Drop` performs the
  existing blocking/fail-closed disposition and updates the tracker, so the
  session can subsequently shut down (or reports `DeviceUnavailable` if a
  retained failure occurred).
- **Wrong-thread access:** `retirement_observation`/`check_shutdown_gate`/
  `try_shutdown` reject foreign threads before polling or touching native state.
  Wrong-thread queue Drop retains/leaks handles fail-closed and leaves the
  session pending gate closed (it cannot silently clear).
- Sessions that never use a retirement queue have an empty tracker and retain
  unchanged shutdown behavior.

### 2.4 Model-level `Context` copies

`Context::gpu_paged_kv_copy_block` has no standalone streaming-session shutdown
result API and passes no session association (`None`). Its returned
`GpuPagedKvCopyOperation` remains a caller-owned external queue operation using
the existing FC-TRANSFER-RETIREMENT semantics; Context teardown keeps its
existing synchronize/fail-closed `Drop` rules. Adding model-level Context
shutdown coordination is a separate surface and is not claimed here.

## 3. Additive public contract

**Contract version:** `GPU_SESSION_RETIREMENT_CONTRACT_VERSION = 1`
(root re-exported). No existing signature, C ABI layout, `GPU_OWNER_RETIREMENT_CONTRACT_VERSION = 1`,
`GPU_CANCELLATION_CONTRACT_VERSION = 1`, or native patch/pin changed.

### 3.1 `GpuSessionRetirementObservation`

`#[non_exhaustive]` additive observation with fields:

- `contract_version: u32`
- `pending: u32` — associated retired handles retained while completion/failure
  is unproven
- `completed_and_released: u64`
- `failed_rolled_back_and_released: u64`
- `failed_retained: u64`
- `total_retired: u64`

Method `is_clear()` is true only when `pending == 0 && failed_retained == 0`.
Rolled-back failures are safe terminal dispositions and do not block shutdown;
session health/quarantine still applies independently.

### 3.2 Session methods

Added identically on `GpuDenseStreaming`, `GpuExpertStreaming` and
`GpuPagedKv`:

- `retirement_observation(&self) -> Result<GpuSessionRetirementObservation, GpuError>`
  — owner-thread snapshot of handles created by this session and retired
  through any queue.
- `try_shutdown(&mut self) -> Result<NativeStreamingState | GpuPagedKvState, GpuError>`
  — retryable in-place shutdown:
  - `Busy` while associated retired handles are pending owner-thread drain;
  - `DeviceUnavailable` when associated retired handles were retained fail-closed;
  - existing quarantine/open/synchronize/registry/session cleanup behavior when
    clear;
  - on refusal the session remains intact and repeatable; on success the
    session enters its shut-down state (`InvalidState` on a later attempt).

Existing `shutdown(self)` now delegates through the same gate. It returns
`Busy`/`DeviceUnavailable` instead of `Ok` while blocked; because the signature
consumes `self`, callers that expect pending retirement and need retries should
use `try_shutdown()` first. Consuming refusal still drops the consumed session
via existing Drop cleanup without draining the external queue, so the queue
remains safe and can finish retirement later.

`safety_observation().can_shutdown` is also false while associated retirement
is pending or failed retained (in addition to existing health/quarantine gates).

### 3.3 Associated handle creation

Sessions automatically attach the association to handles they create:

- `GpuDenseStreaming::matmul_bound_async` → `GpuAsyncTensor`
- `GpuExpertStreaming::mul_mat_id_selected_async` → `GpuAsyncTensor`
- `GpuPagedKv::{store_layer_async, attn_layer_async}` →
  `GpuAsyncOperation` / `GpuAsyncTensor`
- `GpuPagedKv::copy_block` → `GpuPagedKvCopyOperation`

No public handle signature changed; handles continue to be retired through the
existing `GpuOwnerRetirementQueue::{retire_async_operation, retire_async_tensor,
retire_paged_kv_copy}` on the owner thread. `GpuTransfer` and
`GpuExpertTransferJob` background abandonment is unchanged.

## 4. Consumer contract for RAMforge

1. Create and use one `GpuOwnerRetirementQueue` on the same owner thread as the
   GPU session; retire session handles with the existing queue methods.
2. Call `session.retirement_observation()` (or the queue observation) on the
   owner thread. `pending > 0` means retirement is not complete; `drain()` must
   be called on the owner thread as work completes.
3. To shut down a session that may have retired work, call
   `session.try_shutdown()`:
   - `Err(GpuError::Busy(_))`: keep session/queue alive, drain on owner thread,
     and retry; do not report shutdown success or release budgeted memory.
   - `Err(GpuError::DeviceUnavailable(_))`: associated work failed and was
     retained fail-closed; quarantine the session/process and require restart.
   - `Ok(state)`: all associated retirement was terminal and safe; the session
     may be dropped and queue `try_shutdown()` confirms queue closure.
4. Do not call `session.shutdown(self)` with pending retirement if a retry on
   the same session is required; it intentionally consumes on refusal.
5. Do not destroy the queue off the owner thread; wrong-thread Drop is
   fail-closed/leaking and leaves the pending gate closed. Do not move sessions
   or handles across threads.
6. Sessions with no retired handles continue to use existing shutdown paths
   unchanged; observe `retirement_observation().is_clear()` if needed.

This is provider lifecycle coordination only; RAMforge retains drain-loop
scheduling, admission, budgets, and policy decisions.

## 5. Validation coverage

### 5.1 Deterministic CPU coverage

- `gpu::retirement::tests` **11/0** (7 prior + 4 new):
  - `session_retirement_gate_tracks_pending_drain_and_repeated_shutdown_attempts`:
    pending association blocks repeated shutdown gate attempts without
    mutation, immediate completed retirement from the same session does not
    decrement the unrelated pending count, owner-thread drain clears the gate.
  - `session_retirement_allows_rolled_back_but_blocks_failed_retained`:
    rolled-back retirement is clear and allows shutdown; pending then
    failed-retained records `failed_retained`, is not clear, and blocks with
    `DeviceUnavailable`.
  - `session_retirement_updates_on_queue_drop_and_queue_outliving_session`:
    queue dropped before session updates the tracker on owner-thread drop;
    failed queue drop records retained failure; queue/drop lifetime
    after session tracker owner release leaves no dangling state and still
    updates the surviving tracker.
  - `session_retirement_rejects_foreign_thread_access_and_wrong_thread_queue_drop`:
    foreign-thread observation/gate rejected without touching tracker; wrong-
    thread queue Drop leaks associated pending handle without destructor call
    and leaves the session gate pending/Busy.
  - `completed_and_failed_real_async_handles_retire_on_owner_thread` (extended):
    real completed/failed `GpuAsyncOperation` associated with a session tracker
    records completed / failed-retained and blocks the shutdown gate in the
    child-process failure path.
- `gpu::paged_kv::tests` **7/0** (including existing paged-copy retirement
  completed/rolled-back and failed-retained child tests) still pass.
- `gpu_paged_kv_cpu_contract` **3/0** asserts the new contract version constant.
- Existing sessions/no-retirement paths remain covered by full workspace tests.

### 5.2 RTX 3050 hardware coverage

Driver `620.85.02`, compute capability 8.6, CUDA 13.5.37, RTX 3050 Laptop GPU
(4096 MiB total / 3790 MiB visible), unchanged native tree.

- `cuda_async_real::native_cuda_owner_thread_retirement_pending_session_shutdown`
  (updated, **1/1**): dense 2048³ async matmul behind pending 64 MiB transfer
  fence; pending association recorded by session; `can_shutdown=false`; three
  repeated `try_shutdown()` attempts return `Busy` without mutating retained
  resources; backend synchronize alone leaves queue pending and session blocked;
  owner-thread `drain()` completes, resource is destroyed, then
  `try_shutdown()` succeeds with zero live/inflight resources; second
  `try_shutdown()` returns `InvalidState`.
- `cuda_async_real::native_cuda_consuming_dense_shutdown_refuses_pending_retirement`
  (new, **1/1**): foreign-thread access to an actual dense session's new
  retirement observation/try_shutdown rejected with `InvalidState`; pending
  associated tensor; consuming `shutdown(self)` returns `Err(Busy)` rather than
  success; dropped session does not drain external queue; queue outlives session,
  drains to completed, and `try_shutdown()` succeeds; zero runtime accounting
  leaks.
- `cuda_async_real::native_cuda_expert_and_paged_kv_async_variants`
  (extended, **1/1**): expert session second async handle associated and retired;
  if genuinely pending, repeated `try_shutdown()` returns `Busy` and owner drain
  clears it; if tiny expert work completes before the poll, the honest
  `CompletedAndReleased` race is accepted and records completed; session
  retirement is clear before `shutdown()` succeeds.
- `cuda_paged_kv_ownership_real::native_cuda_paged_kv_owner_thread_retirement_retains_preimages_and_leases`
  (updated, **1/1**): 128 MiB K + 128 MiB V copy pending, associated paged
  session pending=1 and `can_shutdown=false`; three `try_shutdown()` attempts
  `Busy`; endpoints release deferred; stream completion alone leaves session
  `Busy` and 2 pre-image active leases; owner drain releases pre-images and both
  resource completions; `try_shutdown()` then returns zero live resources, 2
  destroyed, zero inflight and shutdown state.
- Existing sessions that do not use retirement queues pass unchanged across all
  targeted suites and workspace tests.

Targeted RTX suite results (`--ignored --test-threads=1`):

| Suite | Passed / failed |
|---|---:|
| `cuda_paged_kv_ownership_real` | 7 / 0 |
| `cuda_expert_streaming_real` | 8 / 0 |
| `cuda_expert_demand_streaming_real` | 5 / 0 |
| `cuda_async_real` | 6 / 0 |
| `cuda_deferred_release_real` | 2 / 0 |
| `gpu_foundation_cuda` | 7 / 0 |
| `gpu_backend_cuda_real` | 1 / 0 |
| `cuda_dense_streaming_real` | 2 / 0 |
| `cuda_expert_transfer_real` | 5 / 0 |
| `cuda_paged_kv_real` (Qwen2.5 model test filtered) | 5 / 0 |
| `forge-staging` ignored | 11 / 0 |
| **Total covered suites** | **59 / 0** |
| `forge-core` lib `gpu::expert_transfer::tests` ignored | 3 / 0 |

## 6. Limitations and not-run scenarios

- **No automatic queue drain/background worker.** The session knows about
  pending retirement and gates shutdown; the owner thread must still call
  `drain()`/`try_shutdown()` on the retirement queue. No executor integration or
  hidden wakeup is added.
- **Consuming `shutdown(self)` consumes on refusal.** It correctly refuses to
  report success, but retrying on the same session requires the additive
  `try_shutdown()`. After consuming refusal, Drop performs existing session
  cleanup without draining the external queue; queue remains alive/safe.
- **Failed-retained session outcome** is validated deterministically through
  session tracker/unit and real failed-operation child-process path; actual GPU
  session hardware fault injection causing failed-retained is not claimed.
- **Context-level model paged-KV copy operations** are not associated with a
  standalone session tracker because Context has no session shutdown-result API;
  they retain caller-owned retirement semantics.
- **Not run:** external-model Qwen2.5 test (`FORGE_PAGED_KV_MODEL` unset; no
  model accessed), manual inference, real-model/performance benchmarks/VRAM
  claims, hardware device-loss/reset/power-loss/soak, arbitrary CUDA driver
  fault injection, non-RTX GPUs. CPU/child tests use existing synthetic/
  unrecorded-event quarantine seams.
- **Clippy baseline:** standard Clippy passes with the same 7 pre-existing
  library warning lines + 1 pre-existing ownership-test warning; strict
  `-D warnings` remains exit 101 on those 7 pre-existing library diagnostics.
  No new warning is introduced by this campaign.

Raw validation logs are retained outside the repository at
`/var/tmp/forgecore-session-retirement-evidence/`; machine-readable results are
in [`validation-results.json`](validation-results.json).
