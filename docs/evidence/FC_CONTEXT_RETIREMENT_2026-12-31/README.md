# FC-CONTEXT-RETIREMENT validation (2026-12-31)

**Repository:** forgeCORE (`NeonMC23/forgeCORE`)
**Tracking issue:** [#33](https://github.com/NeonMC23/forgeCORE/issues/33)
**Baseline public `main`:** `88aae6e522df97c7f6965bcecc0b8deb6b33282d`
(FC-SESSION-RETIREMENT validation evidence; validated code HEAD `4f2b941`)
**Branch/worktree:** `campaign/context-retirement` /
`/var/tmp/forgecore-context-retirement`
**Validated code HEAD:** `c07baad`
**Implementation commits:**

- `c07baad` — `test(context): cover paged-copy retirement across context teardown`

**Native provenance:** unchanged upstream `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5`, **16 ordered patches / 30 changed
files**, manifest SHA-256
`68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`.
**Status:** CPU, CUDA-linked, repository CUDA smoke and available RTX 3050
hardware validation **passed**. External-model Qwen2.5 test was filtered;
manual/real-model/performance validation is **NOT TESTED**; strict Clippy
remains blocked by the same 7 pre-existing library diagnostics.

## 1. Result and decision

**No context retirement registry, tracker association or shutdown API was
added.** Source inspection and real RTX 3050 teardown tests establish that
Context-created model-level paged-KV copy operations are intentionally
caller-owned, retain everything they need independently of Context, and remain
safe to complete/fail/drain after Context teardown. Context has no
shutdown-result API; `Context::drop` returns `()` and destroys only Context-local
state. It cannot report a false successful shutdown and does not destroy the
resources retained by an unresolved operation.

| Area | Result |
|---|---|
| CPU check | Exit 0; 2 pre-existing warnings in `gpu/paged_kv.rs` |
| CPU workspace tests | **619 passed / 0 failed / 100 ignored** across 61 top-level summaries (58 test binaries + 3 doc-test blocks) |
| CUDA-linked check | Exit 0; same 2 pre-existing warnings |
| CUDA-linked workspace tests | **619 passed / 0 failed / 100 ignored** across 61 top-level summaries (58 test binaries + 3 doc-test blocks) |
| RTX 3050 targeted suites | **62 passed / 0 failed** across 11 suites (one external-model test filtered) |
| RTX 3050 ignored expert-transfer lib tests | **3 passed / 0 failed** |
| Repository CUDA smoke | `sh scripts/verify.sh --cuda` exit 0: accelerator probe 1/1, offload smoke 1/1, staging 11/11 |
| Formatting/fixtures/provenance | `cargo fmt --all -- --check` 0; fixtures 28 structural + 5 model hashes; `scripts/verify-native-pin.sh` and `scripts/native_patches.py hash-check` pass; `git diff --check` 0 |
| Documentation | 939 relative links in 167 files, 0 missing |
| Clippy | Standard exit 0 with the same 7 pre-existing library warning lines + 1 ownership-test warning line; strict `-D warnings` exit 101 on the same 7 pre-existing library diagnostics; no new warning from touched code |
| Not run | `native_cuda_model_paged_kv_qwen25_real_prefill_decode_append` (`FORGE_PAGED_KV_MODEL` unset; no model accessed) |

## 2. Source-grounded Context ownership trace

### 2.1 Context teardown

- `Context` owns a native `llama_context*`, a model `Rc`, callback/observer
  state, optional `ContextGpuExpertStreaming`, and optional
  `ContextGpuPagedKv` (`Box` containing `PagedKvStore`).
- `Context::drop`:
  1. If `is_destroy_quarantined()` (context safety failure, model/process latch,
     or `attached_gpu_quarantined()` including paged/GGML store health), calls
     `leak_unsafe_teardown_state()` and returns, forgetting the GPU paged-KV
     store, observers and a model share.
  2. Synchronizes native llama execution, rechecks quarantine, clears native
     observers with checked status, cleans up GPU expert streaming.
  3. If `gpu_paged_kv` exists, calls `llama_synchronize` once more and sets
     `self.gpu_paged_kv = None`, dropping `ContextGpuPagedKv`/`PagedKvStore`.
  4. Calls `llama_free(self.raw)`.
- `Context::drop` has no success/error result, does not drain or own external
  retirement queues, and does not reference any caller-owned
  `GpuPagedKvCopyOperation`.

### 2.2 Context-created paged-copy operation ownership

`Context::gpu_paged_kv_copy_block` calls
`ContextGpuPagedKv::copy_block`, which validates registered block metadata and
calls `submit_paged_kv_block_copy(..., retirement: None)`. The operation does
not retain a `Context`, `llama_context`, `ContextGpuPagedKv` or `PagedKvStore`
reference. It owns:

- `k_transfer` and `v_transfer`: R12.0 `GpuTransfer` operations and runtime
  state (`Arc<RuntimeInner>`); their native access/operation references keep
  the backing device resources unavailable for premature free.
- `completion_fence`: R12.0 event/fence used for targeted completion/ordering.
- `operation_leases`: `NativeStreamingOperationLease` holding
  `Rc<ResourceCore>` for both source and destination.
- `leases`: source shared-read and destination exclusive-write
  `NativeStreamingLease`s holding the same cores.
- `preimages`: `PagedKvPreimages` containing destination `PagedKvBlockMeta`
  clones (`Rc<GpuBuffer>` K/V views) and `GpuScratchLease`s (device backup
  buffers + `Arc<GpuScratchPoolInner>`).
- state/failure cells used to prove completion, restore bytes or fail closed.

Each `ResourceCore` payload is `PagedKvBlockPayload { _k_buffer:
Rc<GpuBuffer>, _v_buffer: Rc<GpuBuffer>, _keepalive:
RuntimeStreamingKeepalive }`. `PagedKvStore` holds additional references to
the same view `Rc`s in block metadata and the registry; `Context::drop` drops
only those Context-owned references. While the operation is pending/retired,
its operation/read/write leases keep the `ResourceCore`s alive, which keeps
the registered K/V view `GpuBuffer`s and runtime keepalives alive. The
pre-image `GpuScratchLease`s keep the backup buffers and scratch-pool inner
state alive even after the Context's `PagedKvStore`/`GpuScratchPool` wrapper
is dropped.

The caller still owns the base `GpuBuffer` allocations passed to
`device_view`/`gpu_paged_kv_register_block`; those base owners must remain
alive until the operation/queue has completed or been explicitly cleaned up.
The operation retains its registered views (verified by native view counts in
the new tests), not ownership of the caller's base allocation.

### 2.3 Completion, failure and quarantine after Context teardown

- Completion: `query`/`drain`/`wait` observe the R12 transfers/fence and release
  operation/read/write leases and pre-images. The last `ResourceCore` reference
  drops its payload/views/keepalive; pre-image leases return/drop scratch
  buffers. No `Context` or `PagedKvStore` is needed.
- Wait/drop without retirement: pending `GpuPagedKvCopyOperation::drop` waits on
  its completion fence, then releases safely; it never touches Context state.
- Rolled-back failure: existing byte-transaction restore uses pre-images and
  releases resources safely without a live Context.
- Failed-retained: `mark_failed` quarantines operation leases and process safety;
  Drop forgets fence/leases/pre-images fail-closed. `retirement: None` is the
  same ownership shape as the deterministic
  `failed_retained_paged_copy_retirement_fails_closed_in_child` test.
- If Context teardown occurs after process quarantine/quarantined store health,
  `leak_unsafe_teardown_state` already leaks the Context's store/model state;
  the operation/queue remains fail-closed as well.

### 2.4 Why no new Context tracker/shutdown API

- Safety is already guaranteed by retained operation ownership; there is no
  Context-owned native resource that an unresolved operation needs destroyed
  or reused. The operation never dereferences Context after submission.
- `Context` has no shutdown-result API, so there is no false "successful
  shutdown" status to gate. `Drop` is local owner cleanup, not a completion
  proof for external operations; it cannot silently release operation-owned
  leases/views/pre-images because Context does not own those references.
- A Context tracker would duplicate the owner-thread retirement tracker or
  require Context to own/drain the external queue, introducing new lock/order
  and API surface without a demonstrated safety gap. It would also hinder
  valid uses where Context teardown precedes operation drain.
- Context copies are therefore documented and tested as **caller-owned
  operations with explicit owner-thread retirement**, while standalone
  `GpuPagedKv`/dense/expert sessions keep their FC-SESSION-RETIREMENT
  trackers and `try_shutdown` gates.

## 3. Validation coverage added

### 3.1 RTX 3050 hardware tests (`cuda_paged_kv_ownership_real`)

New tests use the actual tiny-llama CUDA-offloaded `Context` with
`paged_kv = true`, a large model-level layout (`block_tokens = 4,194,304`,
64 MiB K + 64 MiB V per block, source/destination owners) so the commit copy is
pending when retired.

1. `native_cuda_context_paged_copy_retirement_context_teardown_then_drain`
   (**passed**):
   - `Context::gpu_paged_kv_copy_block` submitted and `copy` pending.
   - `GpuOwnerRetirementQueue::retire_paged_kv_copy` returns
     `PendingOwnerThreadDrain`.
   - `drop(context)` while the retired copy is pending; queue pending stays 1.
   - After Context teardown, all four base owner views report `view_count == 1`,
     proving the operation/queue still owns/retains the registered views and
     backing keepalive/leases/pre-images; no premature destruction occurs.
   - Owner-thread stream completion + queue drain releases the operation;
     owner view counts become 0; queue `try_shutdown` succeeds; runtime owned
     bytes/inflight operations return to 0.
2. `native_cuda_context_paged_copy_retirement_drain_before_context_teardown`
   (**passed**):
   - Pending copy retired; owner-thread synchronize/drain completes and queue
     `try_shutdown` succeeds while Context is still alive.
   - Owner views remain `view_count == 1` because the live Context still owns
     its store references; after `drop(context)` they become 0. This proves
     Context-local resources are not destroyed by queue shutdown and removes
     the operation's references independently.
3. `native_cuda_context_paged_copy_retirement_queue_drop_before_context`
   (**passed**):
   - Pending copy retired; queue is dropped on the owner thread before Context
     teardown (blocking/fail-closed queue Drop finalizes the operation).
   - The still-live Context keeps owner view counts at 1; dropping Context
     releases its store references and view counts become 0; runtime accounting
     returns to zero.

### 3.2 Deterministic CPU coverage

- `gpu::retirement::tests::unassociated_handle_wrong_thread_queue_drop_is_fail_closed`
  (**passed**): an unassociated (`retirement: None`, same shape as Context
  paged copies) pending handle in a queue; dropping that queue on a foreign
  thread does not poll/destroy/run the handle destructor, verified by poll/drop
  probes.
- Existing `gpu::retirement` tests (**12/0 total**) cover queue foreign-thread
  access, session associations, queue Drop fail-closed, and completed/failed
  handles.
- `gpu::paged_kv::tests` (**7/0 total**), including
  `failed_retained_paged_copy_retirement_fails_closed_in_child`, now explicitly
  asserts the operation has no session association (`retirement: None`), the
  same ownership shape as Context-created copies.
- Existing session retirement CPU/RTX regressions remain unchanged.

### 3.3 Targeted RTX regression totals

| Suite | Passed / failed |
|---|---:|
| `cuda_paged_kv_ownership_real` (3 new Context teardown tests) | 10 / 0 |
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
| **Total covered suites** | **62 / 0** |
| `forge-core` lib `gpu::expert_transfer::tests` ignored | 3 / 0 |

## 4. Consumer contract

1. `Context::gpu_paged_kv_copy_block` returns a caller-owned
   `GpuPagedKvCopyOperation`. Do not treat Context teardown as operation
   completion.
2. Keep the base `GpuBuffer` owners alive until the operation/queue is terminal
   (completed and drained, safely rolled back, or fail-closed quarantined/leaked
   for process restart). The operation retains registered views;
   Context teardown does not.
3. Retire the handle on the owner thread through
   `GpuOwnerRetirementQueue::retire_paged_kv_copy`, or wait/drop it explicitly on
   the owner thread.
4. Drain the queue on the owner thread and call `queue.try_shutdown()` for
   terminal queue confirmation. `Busy` while pending; `DeviceUnavailable` after
   failed-retained work (process restart required).
5. Context teardown and queue drain may happen in either order:
   - Context dropped first: operation/queue retains views, leases, pre-images,
     fences and runtime state; drain remains valid afterward.
   - Queue drained/closed first: operation releases its retentions; Context
     still owns its store until Context drop.
   - Queue dropped on owner thread first: existing blocking/fail-closed
     operation disposition runs, then Context teardown releases its references.
6. Never move the Context, operation or queue to another thread. There is no
   automatic background drain, Context retirement registry or hidden ownership
   transfer; wrong-thread queue Drop leaks fail-closed.

## 5. Not run / limitations

- **Caller-owned base buffers:** releasing the base `GpuBuffer` owners before
  the operation/queue is terminal remains caller misuse; the provider retains
  views/leases but not the caller's ownership contract. Tests release owners
  only after operation/Context teardown.
- **Failed-retained Context-created copy on hardware:** the failed-retained path
  is covered deterministically through the identical unassociated
  `GpuPagedKvCopyOperation` child test; inducing a Context-created operation
  failure on RTX hardware without fault injection was not run. Hardware
  device-loss/reset/soak and arbitrary CUDA fault injection remain **NOT
  TESTED**.
- **No Context shutdown API:** no new start/retryable Context shutdown surface
  was added; Context continues to teardown via existing `Drop`. `Drop` has no
  success status and retains existing quarantine leak behavior.
- **External model Qwen2.5 test** filtered (`FORGE_PAGED_KV_MODEL` unset; no
  model accessed); manual inference, benchmarks/VRAM claims, non-RTX GPUs not
  covered.
- **Clippy baseline:** standard Clippy passes with same 7 pre-existing library
  warning lines + 1 ownership-test warning; strict `-D warnings` remains exit
  101 on those 7 pre-existing diagnostics. No new warning from touched code.

Raw validation logs are retained outside the repository at
`/var/tmp/forgecore-context-retirement-evidence/`; machine-readable results are
in [`validation-results.json`](validation-results.json).
