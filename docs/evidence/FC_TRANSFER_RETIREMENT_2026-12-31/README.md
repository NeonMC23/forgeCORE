# FC-TRANSFER-RETIREMENT validation (2026-12-31)

**Repository:** forgeCORE (`NeonMC23/forgeCORE`)
**Tracking issue:** [#31](https://github.com/NeonMC23/forgeCORE/issues/31)
**Baseline public `main`:** `31ea65f198b2476041fabcd3e48471fb6efd01b2`
(FC-TRANSFER-CANCELLATION validation evidence; validated code HEAD `fbc704e`)
**Branch/worktree:** `campaign/transfer-retirement` /
`/var/tmp/forgecore-transfer-retirement`
**Validated code HEAD:** `e733d193df08724f7bf45600e0f95b4174a3b9f3`
**Implementation commits:**

- `c86c646` — `feat(gpu): add owner-thread retirement queue for non-Send handles`
- `2bcb976` — `refactor(retirement): box queue entries to avoid large enum variant`
- `e733d19` — `docs(gpu): document owner-thread retirement for non-Send handles`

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
| CPU workspace tests | **614 passed / 0 failed / 96 ignored** across 61 top-level summaries (58 test binaries + 3 doc-test blocks); nested child-process result blocks sum to 631/0/96 |
| CUDA-linked check | Exit 0; same 2 pre-existing warnings |
| CUDA-linked workspace tests | **614 passed / 0 failed / 96 ignored** across 61 top-level summaries (58 test binaries + 3 doc-test blocks); nested child-process result blocks sum to 631/0/96 |
| RTX 3050 targeted suites | **58 passed / 0 failed** across 11 suites (one external-model test filtered) |
| RTX 3050 ignored expert-transfer lib tests | **3 passed / 0 failed** |
| Repository CUDA smoke | `sh scripts/verify.sh --cuda` exit 0: accelerator probe 1/1, offload smoke 1/1, staging 11/11 |
| Formatting/fixtures/provenance | `cargo fmt --all -- --check` 0; fixtures 28 structural + 5 model hashes; `scripts/verify-native-pin.sh` and `scripts/native_patches.py hash-check` pass; `git diff --check` 0 |
| Documentation | 912 relative links in 165 files, 0 missing |
| Clippy | Standard exit 0 with the same 7 pre-existing library warning lines + 1 ownership-test warning line; strict `-D warnings` exit 101 on the same 7 pre-existing library diagnostics; no new warning from touched code |
| Not run | `native_cuda_model_paged_kv_qwen25_real_prefill_decode_append` (`FORGE_PAGED_KV_MODEL` unset; no model accessed) |

## 2. Source-grounded ownership map

The limitation was not a single native API error. It came from the combination
of raw ggml/CUDA ownership, `Rc`/`RefCell` retention graphs and the absence of an
owner-thread drain boundary for caller-abandoned handles.

### 2.1 Non-`Send` ggml-backed operation handles

| Handle | Owned resources that bind it to the owner thread | Finalization |
|---|---|---|
| `GpuAsyncOperation` | `Option<GpuResourceFence>` (R12.0 event + `Arc<RuntimeInner>`), `Vec<NativeStreamingOperationLease>` / `Vec<NativeStreamingLease>` (`Rc<ResourceCore>`, `Rc<RefCell<SharedMetrics>>`, `Rc<ReleaseTracker>`), `Vec<Tensor>` (`Rc<History>` containing `Rc<Allocation>` and `Rc<CtxAlloc>`, plus `Rc<BackendInner>` raw `ggml_backend`/buffer/context pointers) | `query`/`wait` poll the completion fence; completion releases leases/tensors; pending `Drop` waits; failed/uncertain `Drop` forgets every retained owner fail-closed |
| `GpuAsyncTensor` | One output `Tensor` plus one `GpuAsyncOperation` with the same non-`Send` retention graph | `query` releases the operation leases/retained inputs; output stays until `wait` or owner-thread drop; failed `Drop` leaks output and operation |
| `GpuPagedKvCopyOperation` | Two `GpuTransfer` handles, completion fence, `RefCell`-owned operation/read/write leases, mutable failure/state cells and `PagedKvPreimages` containing `GpuScratchLease` (`GpuBuffer` device memory + `Arc<GpuScratchPoolInner>`) | `query` proves K/V transfer and fence completion, then releases pre-images/leases; rolled-back failure releases safely; retained failure forgets fence/leases/pre-images fail-closed |

`Tensor`/`Backend`/`History`/`Allocation`/`CtxAlloc` use non-atomic `Rc` and raw
ggml pointers; `NativeStreamingLease`/`NativeStreamingOperationLease` use
`Rc<ResourceCore>` and `Rc<RefCell<...>>`; `GpuPagedKvCopyOperation` additionally
uses `Cell`/`RefCell`. Moving any of these to another thread would require an
unsound `unsafe impl Send` or a new synchronized native ownership protocol.

### 2.2 Provider-scheduled `Send` handles

`GpuTransfer` owns only `Arc<RuntimeInner>` plus runtime-minted operation/device
identifiers and a report; `GpuExpertTransferJob` owns `Arc<RuntimeInner>` and
`GpuBuffer` handles. They do not own ggml tensor/lease graphs, so the existing
FC-TRANSFER-CANCELLATION background abandonment workers can own them. That path
is unchanged.

### 2.3 Native thread-affinity and destruction facts

- `Tensor` destruction reaches `ggml_backend_buffer_free` and `ggml_free` for
  raw ggml backend buffers/contexts; `BackendInner` destruction reaches
  `ggml_backend_free`. Their owners are not synchronized for arbitrary
  cross-thread access.
- The CUDA backend context stores per-context streams, cuBLAS/cuBLASLt handles,
  workspaces and paged-KV scratch (`ggml_backend_cuda_context`); its destructor
  destroys streams/handles/workspaces and waits on a cuBLAS graph-capture lock.
  CUDA device buffers are freed through `ggml_backend_cuda_buffer_context`
  (`cudaFree`) and some host transfers use `cudaStreamPerThread`.
- A CUDA primary context is process/device-scoped, but that does not make the
  Rust `Rc`/`RefCell` graphs or ggml backend context safe to move between
  threads. There is no synchronized reuse protocol and no owner-thread
  notification when an arbitrary background thread is allowed to destroy a
  ggml owner.
- Therefore destruction must remain on the valid owner thread. A truly
  nonblocking background retirement for these handles is **not safe** without
  changing the underlying ownership model; unsafe `Send`/`Sync` is rejected.

### 2.4 Mechanism selected

The missing piece was an explicit owner-thread retirement boundary. The
additive `GpuOwnerRetirementQueue` is `!Send + !Sync`, created on the owner
thread, and retains the non-`Send` handle while pending. `retire_*` performs one
non-blocking completion poll and returns immediately; a later owner-thread
`drain()` polls again and runs destruction/release on that same thread.
Wrong-thread calls and wrong-thread `Drop` fail closed without touching or
destroying handles. The queue does not create a background worker, does not
change existing `Drop`/quarantine/shutdown behavior, and does not claim that
destroying the queue itself is nonblocking.

## 3. Additive owner-thread retirement contract

Public additive types are root re-exported:

- `GPU_OWNER_RETIREMENT_CONTRACT_VERSION = 1`
- `GpuOwnerRetirementOutcome` (non-exhaustive):
  - `PendingOwnerThreadDrain`
  - `CompletedAndReleased`
  - `FailedRolledBackAndReleased`
  - `FailedRetained`
- `GpuOwnerRetirementObservation` (non-exhaustive): `contract_version`,
  `pending`, `completed_and_released`,
  `failed_rolled_back_and_released`, `failed_retained`, `total_retired`.
- `GpuOwnerRetirementQueue` (`!Send + !Sync`):
  - `new()` / `Default`, `owner_thread_is_current()`
  - `retire_async_operation(GpuAsyncOperation)`
  - `retire_async_tensor(GpuAsyncTensor)`
  - `retire_paged_kv_copy(GpuPagedKvCopyOperation)`
  - `observation()`
  - `drain()` — nonblocking one-pass poll of every retained handle on the owner
    thread; pending handles stay retained; completed handles are released;
    rolled-back failures release safely; retained failures are disposed through
    their existing fail-closed `Drop`
  - `try_shutdown()` — drains and returns `Busy` while pending,
    `DeviceUnavailable` after fail-closed retained failure, or the final
    observation when all retired work is terminal

Behavior:

- `retire_*` polls completion once; an already-completed handle returns
  `CompletedAndReleased` and is destroyed on the owner thread immediately. A
  still-pending handle returns `PendingOwnerThreadDrain` and remains owned by
  the queue with its fences, leases, tensors, pre-images and backing memory
  intact.
- Repeated `drain()`/`observation()` calls are idempotent and do not
  double-count or prematurely release pending resources.
- `try_shutdown` refusal leaves the queue and all pending handles intact for a
  later retry. A successful `try_shutdown` means every retired handle reached a
  terminal owner-thread disposition.
- Dropping the queue on its owner thread first drains, then drops remaining
  pending handles through their existing safe `Drop` (blocking wait or
  fail-closed retention). Dropping it on a foreign thread intentionally leaks
  retained handles rather than running non-`Send` destructors there.
- Wrong-thread calls return `InvalidState` before polling/dropping anything;
  consumed handles on a foreign-thread `retire_*` call are forgotten
  fail-closed.
- Paged-copy failure restoration retains existing `query` semantics: the
  normal/pending retirement path is nonblocking, while a failure that requires
  quiescence/rollback may perform the existing operation completion wait before
  proving rollback or retaining fail-closed.
- In-flight CUDA interruption remains unsupported. The existing cancellation
  outcomes, transfer reservations, completion fences, deferred release and
  quarantine behavior are unchanged.
- No existing public signature, contract version, C ABI layout or llama patch
  changed; native provenance remains 16 patches / 30 files on exact `b13531`.

## 4. Deterministic and hardware coverage

### 4.1 CPU deterministic/unit coverage

- `gpu::retirement` (7 tests):
  - pending retirement retains until drain; repeated drain is idempotent;
    completion observed on a later owner-thread drain destroys once with no
    earlier release
  - caller-scope destruction before completion leaves the queue owning the
    retained handle
  - terminal completion/rolled-back/retained outcomes retire immediately on
    the owner thread with exact counters
  - foreign-thread observation/drain/shutdown calls reject without polling or
    touching retained handles
  - queue `Drop` with pending work performs the existing owner-thread
    fail-safe disposition
  - completed real async tensor with output retires on the owner thread
  - completed/failed real async operation classification, counters, shutdown
    refusal and process-quarantine latch (failure child process)
- `gpu::paged_kv::tests` adds:
  - completed/rolled-back paged-copy retirement on the owner thread and
    successful shutdown
  - failed-retained paged-copy retirement disposes fail-closed and latches
    quarantine (child process)
- Doctest: a compile-fail check proves `GpuOwnerRetirementQueue` is not `Send`;
  an ignored usage example documents the owner-thread flow.

### 4.2 RTX 3050 hardware coverage

Driver `620.85.02`, compute capability 8.6, CUDA 13.5.37, RTX 3050 Laptop
GPU (4096 MiB total / 3790 MiB visible), isolated native tree at unchanged
`b13531` + 16 patches / 30 files.

New hardware assertions:

- `cuda_async_real::native_cuda_owner_thread_retirement_pending_session_shutdown`
  (**1/1**): dense 2048³ async matmul held behind a pending 64 MiB H2D transfer
  fence on the ggml stream; retirement returns pending immediately; dense
  resource release is deferred and its completion remains non-destroyed while
  pending; repeated drain stays pending; `try_shutdown` returns `Busy`; dense
  session `shutdown()` synchronizes backend work but still reports the retired
  handle's lease/live resource/inflight operation retained; owner-thread drain
  then proves completion, destroys the resource exactly once and `try_shutdown`
  succeeds; runtime accounting returns to zero.
- `cuda_async_real::native_cuda_expert_and_paged_kv_async_variants` (**1/1**,
  extended): the real `GpuPagedKv::store_layer_async` `GpuAsyncOperation` is
  retired through the queue, drained to completion, verified write/consumption
  accounting and queue shutdown.
- `cuda_paged_kv_ownership_real::native_cuda_paged_kv_owner_thread_retirement_retains_preimages_and_leases`
  (**1/1**): 128 MiB K + 128 MiB V paged copy is pending at retirement; both
  endpoint releases are deferred and non-destroyed; scratch pool shows two
  active pre-image leases and no cached buffers; repeated drain remains
  pending and `try_shutdown` returns `Busy`; stream completion does not release
  the queue-owned handle; paged session `shutdown()` still reports both live
  resources and the one retained operation; owner-thread drain then releases
  leases/pre-images, destroys both resource completions and `try_shutdown`
  succeeds; zero runtime leaks.

Targeted RTX suite results (all with `--ignored --test-threads=1`):

| Suite | Passed / failed |
|---|---:|
| `cuda_paged_kv_ownership_real` | 7 / 0 |
| `cuda_expert_streaming_real` | 8 / 0 |
| `cuda_expert_demand_streaming_real` | 5 / 0 |
| `cuda_async_real` | 5 / 0 |
| `cuda_deferred_release_real` | 2 / 0 |
| `gpu_foundation_cuda` | 7 / 0 |
| `gpu_backend_cuda_real` | 1 / 0 |
| `cuda_dense_streaming_real` | 2 / 0 |
| `cuda_expert_transfer_real` | 5 / 0 |
| `cuda_paged_kv_real` (Qwen2.5 model test filtered) | 5 / 0 |
| `forge-staging` ignored | 11 / 0 |
| **Total covered suites** | **58 / 0** |
| `forge-core` lib `gpu::expert_transfer::tests` ignored | 3 / 0 |

## 5. Limitations and not-run scenarios

- **Owner-thread drain is mandatory.** Retirement lets the caller stop waiting
  and keeps resources retained, but physical destruction only happens when the
  owner thread calls `drain`/`try_shutdown` or drops the handle/queue. There is
  no background owner-thread wake-up, timer, executor integration or automatic
  drain. RAMforge must schedule draining on its owner-thread loop as consumer
  policy (separate follow-up).
- **Queue destruction can block.** If the owner destroys the queue while retired
  work is still pending, existing safe handle `Drop` waits for completion or
  retains fail-closed. This is intentionally not claimed as nonblocking
  abandonment after queue teardown.
- **Paged-copy failure path:** `GpuPagedKvCopyOperation::query` may wait to
  prove quiescence/restoration on failure; retirement preserves that existing
  semantics and fails closed on unproven restoration.
- **Sessions do not automatically drain external queues.** `GpuDenseStreaming`,
  `GpuPagedKv`, `GpuExpertStreaming` and `GpuGgmlSession` shutdown still
  synchronize their own backend; they do not own or drain caller retirement
  queues. Tests demonstrate retained resources/resources completions remain
  observable and safe until owner-thread drain.
- **In-flight CUDA interruption remains unsupported.** `request_cancel` /
  `cancel` semantics are unchanged; retirement is not cancellation.
- **Not run:** external model Qwen2.5 test (`FORGE_PAGED_KV_MODEL` unset; no
  model accessed), manual inference, real-model/performance benchmarks/VRAM
  claims, hardware device-loss/reset/power-loss/soak, arbitrary CUDA driver
  fault injection and non-RTX GPUs. CPU/child failure tests use the existing
  local synthetic/unrecorded-event quarantine seams, not hardware driver fault
  injection.
- **Clippy baseline:** standard Clippy passes with the same 7 pre-existing
  library warning lines plus 1 pre-existing ownership-test warning; strict
  `-D warnings` still exits 101 on those 7 pre-existing library diagnostics.
  No new warning is introduced by this campaign.

Evidence raw logs are retained outside the repository at
`/var/tmp/forgecore-transfer-retirement-evidence/`; machine-readable results
are in [`validation-results.json`](validation-results.json).
