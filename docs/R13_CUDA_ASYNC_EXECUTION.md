# R13 CUDA native asynchronous execution foundation

Status: **COMPLETE for the R13 scope** (2026-12-18). R13 adds explicit
R12.0↔ggml CUDA event interop, targeted completion fences, asynchronous native
dense/expert/paged-KV operations with operation/read/write leases retained until
completion, bounded wait APIs, host file staging, and model-level `Context`
completion fences, validated on a real RTX 3050. It is the prerequisite for
R14 (overlapped scheduling) and R15 (multi-tier resource transitions).

**FC-TRANSFER-CANCELLATION update (2026-12-31):** additive
`GPU_CANCELLATION_CONTRACT_VERSION = 1` adds explicit cancellation/abandonment
outcomes, a pre-submission cancellation token and `request_cancel()` across
`GpuTransfer`, `GpuAsyncOperation`/`GpuAsyncTensor` and paged-copy handles
(plus explicit abandonment for provider-scheduled transfer/expert-job
handles). Enqueued CUDA work remains non-interruptible; completion is polled
before reporting a pending request. See
[`evidence/FC_TRANSFER_CANCELLATION_2026-12-31/README.md`](evidence/FC_TRANSFER_CANCELLATION_2026-12-31/README.md).

**FC-TRANSFER-RETIREMENT update (2026-12-31):** additive
`GPU_OWNER_RETIREMENT_CONTRACT_VERSION = 1` adds `GpuOwnerRetirementQueue`,
`GpuOwnerRetirementOutcome` and `GpuOwnerRetirementObservation`. Non-`Send`
R13 handles (`GpuAsyncOperation`/`GpuAsyncTensor`) and the R14 paged-copy
handle can be retired on their owner thread: `retire_*` polls once non-blockingly
and a later owner-thread `drain()` releases completed work or retains
fail-closed failures while preserving all fences, leases and tensors
meanwhile. No unsafe `Send`/`Sync` or background ownership of ggml handles is
introduced; in-flight cancellation remains unsupported. Validation:
CPU/CUDA workspace **614/0/96** each; RTX 3050 targeted suites **58/0**
including pending dense retirement/session-shutdown and paged-copy
pre-image/lease retention. See
[`evidence/FC_TRANSFER_RETIREMENT_2026-12-31/README.md`](evidence/FC_TRANSFER_RETIREMENT_2026-12-31/README.md).

**FC-SESSION-RETIREMENT update (2026-12-31):** additive
`GPU_SESSION_RETIREMENT_CONTRACT_VERSION = 1` adds
`GpuSessionRetirementObservation` and `retirement_observation()` plus retryable
`try_shutdown(&mut self)` on `GpuDenseStreaming`, `GpuExpertStreaming` and
`GpuPagedKv`. Handles created by those sessions carry an internal owner-thread
association so any `GpuOwnerRetirementQueue` retiring/draining them updates the
session tracker; pending retirement returns `Busy`, failed-retained retirement
returns `DeviceUnavailable`, and completed/rolled-back retirement is clear.
Consuming `shutdown(self)` delegates through the same gate. Queue/session
lifetimes stay independent and no background worker or unsafe `Send`/`Sync` is
added. Validation: CPU/CUDA workspace **618/0/97** each; RTX 3050 targeted
suites **59/0**. See
[`evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md`](evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md).

## 1. Scope, baseline and boundary

- Repository: `/home/neon/Documents/CODE LOCAL/forge/forgeCORE`, branch `main`.
- R13 initial HEAD: `c7d80731e0aabf830e402f87699c1d6dacb0509f` (R12.4
  completion); worktree was clean.
- Upstream pin unchanged: `v0.5.0`, commit
  `7fe450e19305b828c199d602c23a8337aaa1f03b`.
- Existing patches `0001`–`0011` are preserved; one additive patch
  `0012-cuda-async-event-interop.patch` touches four already-patched upstream
  files (hash `a540f7eb9880f8d1b97b6d442f4dba65a844ea4f32ef5467d8065fbc00750fb3`).
  The series is now **12 ordered patches / 29 changed upstream files**.
- No package installation, system configuration change, driver change,
  RAMforge/root-forge modification, model-weight modification or pinned
  upstream revision change.
- Existing R11.4–R12.4 APIs, C ABI layouts, contract versions and evidence are
  preserved. New `GPU_ASYNC_EXECUTION_CONTRACT_VERSION = 1`; the shared
  `native_streaming` registry remains the only resource registry (no second
  concurrent registry).
- R13 does **not** share stream or event objects between R12.0 and ggml:
  `shared_stream=false` and `shared_event_or_fence=false` remain true
  statements. Ordering is explicit through the patch-0012 event procs and
  targeted waits.

## 2. Native patch 0012

### 2.1 ggml CUDA backend event procs

`ggml/include/ggml-cuda.h` declares and
`ggml/src/ggml-cuda/ggml-cuda.cu` implements:

```c
GGML_BACKEND_API int32_t ggml_backend_cuda_record_event(
        ggml_backend_t backend, uint64_t event_handle);
GGML_BACKEND_API int32_t ggml_backend_cuda_stream_wait_event(
        ggml_backend_t backend, uint64_t event_handle);
```

- `record_event` records the supplied `CUevent` handle on the CUDA backend's
  current compute stream (`cudaEventRecord`) without synchronizing.
- `stream_wait_event` makes the backend compute stream wait for the event
  (`cudaStreamWaitEvent(..., 0)`) without a device/backend-wide synchronization.
- Both are also published through the CUDA backend registry proc-address table
  under `"ggml_backend_cuda_record_event"` and
  `"ggml_backend_cuda_stream_wait_event"`. `scripts/cuda_backend_check.py`
  requires both symbols.
- Return codes: `0` success, `-1` invalid backend/event, `-2` CUDA runtime
  error. The event handle must be a `CUevent` created on the same CUDA primary
  context as the backend.

### 2.2 llama context event C API

`include/llama.h` declares and `src/llama-context.cpp` implements:

```c
LLAMA_API int32_t llama_context_cuda_record_event(
        struct llama_context * ctx, uint64_t event_handle);
LLAMA_API int32_t llama_context_cuda_stream_wait_event(
        struct llama_context * ctx, uint64_t event_handle);
```

The wrappers inspect the context's scheduler backends, require exactly one
backend exposing the patch-0012 procs, and otherwise fail without changing
state. Return codes: `0` success, `-1` invalid argument/event, `-2` no
CUDA/interop backend, `-3` multiple CUDA backends, `-4` backend/CUDA error.
This is deliberately limited to single-CUDA-backend model contexts; mixed or
multi-CUDA contexts are rejected explicitly rather than silently synchronized.

## 3. Public R13 Rust API

All new items are re-exported at the `forge_core` crate root.

### 3.1 R12.0 runtime additions (`forge_core::gpu`)

- `GpuHostStageReport { buffer_id, generation, buffer_offset, file_offset,
  byte_length, bytes_written, chunks, pinned, duration_ns }`.
- `GpuRuntime::stage_host_from_file(&self, buffer, buffer_offset, file,
  file_offset, byte_length) -> Result<GpuHostStageReport, GpuError>` — chunked
  positional reads (1 MiB chunks) from a file into a pageable or pinned R12.0
  host buffer, written through `GpuBuffer::write_host` so `host_write_bytes`
  accounting remains truthful. Zero length, out-of-bounds ranges and
  foreign-runtime buffers return `InvalidArgument`; a non-host buffer returns
  `NotHostAccessible`; I/O errors/EOF return `GpuError::Io` with already
  completed chunks retained as a documented partial stage.
- `GpuEvent::wait_timeout(&self, Duration) -> Result<(), GpuError>`,
  `GpuResourceFence::wait_timeout`, `GpuTransfer::wait_timeout` — poll until
  completion; return `GpuError::NotReady` on timeout and leave the operation
  pending. An unrecorded event returns `InvalidState`.
- `GpuGgmlResourceContract::explicit_cuda_event_interop` — runtime contract
  reports CUDA event interop availability for CUDA devices; a session on a
  non-CUDA mapping reports `false`.
- Internal runtime FFI additions: `fgpu_event_handle`,
  `fgpu_event_mark_externally_recorded`, `fgpu_buffer_host_ptr` (crate-private;
  raw handles are never public).

### 3.2 `GpuGgmlSession` event interop

- `record_cuda_event(&self, event: &GpuEvent) -> Result<(), GpuError>`
- `wait_for_cuda_event(&self, event: &GpuEvent) -> Result<(), GpuError>`
- `record_completion_fence(&self) -> Result<GpuResourceFence, GpuError>`
- `wait_for_fence(&self, fence: &GpuResourceFence) -> Result<(), GpuError>`

Events must belong to the session's R12.0 runtime and mapped CUDA device;
otherwise `InvalidArgument`. Non-CUDA sessions or a native build without patch
0012 return `Unsupported`. Successful external recording marks the R12.0 event
recorded so `query`, `wait_timeout`, `synchronize`, `info` and
`wait_on_stream` observe the real `CUevent` state.

### 3.3 Asynchronous operation handles (`forge_core::gpu::async_exec`)

- `GPU_ASYNC_EXECUTION_CONTRACT_VERSION = 1`
- `GpuAsyncState { Pending, Completed, Failed }`
- `GpuAsyncOperation`: owns the completion fence, `Vec<NativeStreamingOperationLease>`,
  `Vec<NativeStreamingLease>` and retained `Tensor` handles.
  Methods: `completion_fence()`, `device()`, `submitted_ns()`, `state()`,
  `query()`, `wait()`, `wait_timeout(Duration)`, `cancel()`.
  `Drop` waits on its own completion fence if still pending before releasing
  retentions.
- `GpuAsyncTensor`: owns the output `Tensor` plus a `GpuAsyncOperation`.
  Methods: `output()`, `operation()`, `operation_mut()`,
  `completion_fence()`, `query()`, `wait_timeout()`, `cancel()`,
  `wait() -> Result<Tensor, GpuError>` (consumes handle). `Drop` waits on its
  completion fence before dropping the output.

Semantics:

- `query` is non-blocking; on completion it releases operation leases, read/write
  leases and retained tensors so deferred destruction can proceed.
- `wait` blocks on the operation's own event (targeted wait, not global backend
  synchronization); `wait_timeout` polls and returns `NotReady` on timeout
  leaving the operation pending.
- `cancel` returns `GpuError::CancellationUnsupported` while pending and leaves
  the operation unchanged; an already completed/failed operation returns its
  state. In-flight CUDA work is never falsely claimed cancellable.
- Validation failures before submission create no operation and release any
  leases acquired during submission; if event recording fails after a kernel
  was queued, the helper drains the backend with `synchronize` before returning
  the error so tensors/leases are not dropped under in-flight work.

### 3.4 Async native variants

- `GpuDenseStreaming::matmul_bound_async(resource_id, resource_generation,
  activation) -> Result<GpuAsyncTensor, GpuError>` — native ggml CUDA
  `MUL_MAT` queued with `ggml_backend_graph_compute_async`; holds an operation
  lease and shared read lease on the dense resource, records the completion
  fence, increments native consumption counters after submission, and retains
  the activation, bound weight tensor and output until completion. No weight
  copy (`copied_bytes=0`).
- `GpuExpertStreaming::mul_mat_id_selected_async(tensor_name, activation, ids,
  n_expert_used) -> Result<GpuAsyncTensor, GpuError>` — same pattern for
  `MUL_MAT_ID` over the selected bound expert slices, retaining selected
  operation/read leases and activation/ids/weights/output.
- `GpuPagedKv::store_layer_async(...) -> Result<GpuAsyncOperation, GpuError>`
  and `GpuPagedKv::attn_layer_async(...) -> Result<GpuAsyncTensor, GpuError>` —
  same pattern for external-device paged store/attention; `store_layer_async`
  holds exclusive write leases on touched blocks, `attn_layer_async` holds
  shared read leases on active blocks, and both retain metadata tensors/K/V/Q/
  output until completion. Payload copies remain zero.

### 3.5 Model-level completion fences (`Context`)

- `Context::cuda_record_event(&self, event: &GpuEvent) -> Result<(), GpuError>`
- `Context::cuda_wait_for_event(&self, event: &GpuEvent) -> Result<(), GpuError>`
- `Context::cuda_record_completion_fence(&self, runtime: &GpuRuntime,
  device: GpuDeviceId) -> Result<GpuResourceFence, GpuError>`
- `Context::cuda_wait_for_fence(&self, fence: &GpuResourceFence) -> Result<(), GpuError>`

These map patch-0012 llama status codes to typed `GpuError`s (`InvalidArgument`,
`Unsupported` for no/multiple CUDA backends, `Cuda` for backend failure) and
mark the event recorded after success. They allow a `Context::decode` (which
already queues async graph work) to be observed with a targeted fence and
ordered after/before R12.0 transfers without `llama_synchronize`.

## 4. Supported scope and explicit limits

Supported and validated on RTX 3050:

- R12.0↔ggml explicit event record/wait and completion fences for single-CUDA
  backend sessions/contexts, including transfer→compute and compute→transfer
  ordering.
- Async dense F32 external matrices, async F32 external routed experts and
  async F32 external-device paged KV store/attention, with leases, deferred
  release, targeted waits and zero payload copies.
- Host file→pageable/pinned RAM staging (Unix positional reads) with truthful
  byte accounting and partial-chunk error reporting.
- Tiny-llama CUDA model decode with targeted completion fence and parity `0.0`
  against a fresh synchronized CUDA context.

Explicit limits / non-claims:

- Streams and event objects are not shared/adopted; `shared_stream=false` and
  `shared_event_or_fence=false`.
- In-flight CUDA cancellation is unsupported and reported as
  `CancellationUnsupported`; only safe pre-submission validation/cleanup and
  completed-state cancellation are provided.
- Non-`Send` ggml-backed async handles stay owner-thread bound. They can be
  handed to `GpuOwnerRetirementQueue` on that owner thread to stop waiting,
  but require an owner-thread `drain()` for release; no background thread owns
  or destroys them. Session shutdown observes associated retirement state and
  refuses while pending/failed-retained; there is no automatic drain.
- No overlapped scheduling/policy or general overlap/speedup claim (R14). The
  benchmark's manual concurrent submission is one measured observation only.
- No SSD/storage placement tier, unified RAM/VRAM transition API or per-tier
  residency manager (R15); R13 provides file→host staging plus existing R12.0
  H2D/D2H/D2D.
- No shared/peer-device event interop, no multi-CUDA-backend model event API,
  no quantized async expert/paged-KV parity claim, no arbitrary-model full GPU
  async inference, and no RAMforge changes.
- CPU-only contexts/sessions truthfully reject CUDA event interop with
  `Unsupported`.

## 5. Real RTX 3050 proof

Device: NVIDIA GeForce RTX 3050 Laptop GPU, compute capability 8.6, driver
620.85.02, CUDA UMD/driver API 13050, ggml `CUDA0`. Evidence:
`docs/evidence/R13_CUDA_ASYNC_EXECUTION/native_async_proof.json`.

`cuda_async_proof` (status `ok`, `executed_on_gpu=true`):

- `explicit_cuda_event_interop=true`; host staging pinned, 8192 bytes, 1 chunk.
- Dense async: async vs sync max diff `0.0`, CPU reference diff
  `4.276037216e-3` (same kernel numeric path), change from previous weights
  `8.404663086`, `copied_bytes=0`, in-flight cancel unsupported.
- Transfer→compute ordering: async matmul over weights overwritten by an
  un-waited R12.0 H2D transfer ordered by `wait_for_fence` matches the new
  weights (`changed_from_w1=8.404663086`).
- Compute→transfer ordering: transfer stream waiting on the async completion
  fence reads back the new weight bytes and observes the fence complete.
- Lifecycle: in-flight release `deferred=true`, in-flight operations drain on
  wait, resource destruction occurs after the output tensor drops, zero leaks.
- Model context fence: tiny-llama CUDA decode completion fence wait succeeds;
  parity vs fresh CUDA context `0.0`.
- Expert async: parity `4.768371582e-7`, `copied_bytes=0`.
- Paged KV async: parity `8.940696716e-8`, `copied_bytes=0`,
  `total_block_reads=8`, `total_token_writes=2`.
- `leaks=false`.

Real tests (`cuda_async_real`, **3/3 passed**):

| Test | Coverage and result |
|---|---|
| `native_cuda_dense_async_event_ordering_and_lifecycle` | Patch-0012 procs reported; file→pinned→H2D staging; transfer→compute ordering with `wait_for_fence`; async vs sync diff `0.0`, CPU diff `<=1e-2`, change from w1 `>1e-2`; compute→transfer fence ordering with D2H readback equality; cancel semantics (`CancellationUnsupported` or racing `Completed`); deferred release and destruction after output drop; zero leaks |
| `native_cuda_model_context_completion_fence` | Tiny-llama CUDA context waits on transfer fence, decodes, records completion fence, `wait_timeout`, explicit event record/wait, parity `0.0` vs second CUDA context |
| `native_cuda_expert_and_paged_kv_async_variants` | Async `MUL_MAT_ID` parity `<=1e-4`, consume count 1, `copied_bytes=0`; async paged store/attention parity `<=1e-4`, reads/writes counters, zero payload copies, unbind/release/zero leaks |

CPU-safe contract tests (`cuda_async_cpu_contract`, **3/3 passed**): host file
staging chunking/accounting/partial EOF/error cases; event/fence/transfer
`wait_timeout` and CPU session/context truthful `Unsupported`; CPU context
rejects CUDA event interop. Contract version `1`.

## 6. Benchmark (measured observation only)

Command/evidence:
`docs/evidence/R13_CUDA_ASYNC_EXECUTION/cuda_async_benchmark.json` (RTX 3050,
one run; no speedup claim).

| Measurement | Observed value |
|---|---:|
| Dense matmul 512³ sync p50 / p95 | 1,236,232 ns / 13,195,494 ns |
| Dense matmul 512³ async targeted wait p50 / p95 | 3,984,781 ns / 8,924,404 ns |
| Idle completion fence record+wait p50 / p95 | 121,657 ns / 560,744 ns |
| Host file staging 16 MiB (16 chunks) | 34,087,532 ns (~469 MiB/s) |
| Compute-only p50 (512³) | 2,246,559 ns |
| 32 MiB H2D transfer-only p50 | 26,515,142 ns |
| Sequential (transfer wait then compute wait) p50 | 27,519,462 ns |
| Concurrent submission (compute + transfer) p50 | 26,192,427 ns |
| Event timeline compute end / transfer end p50 | 2,192,320 ns / 24,892,160 ns |
| Observed overlap this run (concurrent < sequential) | true (ratio 1.0507) |
| Leaks | false |

The async targeted-wait path includes R12.0 event creation/recording,
`mark_recorded_externally`, and 50 µs poll sleeps; in this run it was slower
than the synchronous path. This is reported truthfully: R13 establishes
correct targeted completion/ordering primitives, not a performance win. The
manual concurrent submission showed measured overlap on this run only; an
overlap scheduler and reproducible overlap benchmark are R14 scope.

## 7. Validation status

| Layer | Status |
|---|---|
| Implemented | R13 native patch 0012, runtime additions, async handles, async dense/expert/paged-KV variants, Context fences, host file staging |
| Compiled | Native CPU + CUDA builds clean; workspace compiles under MSRV 1.88 |
| Unit-tested | `forge-staging` layout/contract tests; workspace unit tests pass |
| CPU contract-tested | `cuda_async_cpu_contract` 3/3 |
| Integration-tested | Workspace CUDA-enabled default suite **514 passed, 0 failed, 62 ignored**; CPU `scripts/verify.sh` **514 passed, 0 failed, 62 ignored** |
| Real-GPU-validated | RTX 3050: `cuda_async_real` 3/3, proof `status=ok`, benchmark `status=ok`, artifact verification (15 required symbols present, SHA-256 `64c614ddb7d64d018861fc3d6efe36383e2643d6ba6d51a57217736c430cb192`), backend load |
| Real-model-validated | Tiny-llama CUDA model decode completion fence parity `0.0`; R12.4 real Qwen2.5-1.5B Q4_0 regression 5/5 preserved |
| Regressions | R12.4 paged KV 5/5, R12.3 expert 3/3, R12.2 dense 2/2, R12.1 proof 1/1, R12.0 driver 7/7, staging 9/9 (2 filtered), MSRV 1.88 pass, rustdoc `-D warnings` pass |
| Not validated / non-claims | Shared stream/event adoption, in-flight cancellation, multi-tier/SSD transitions, overlapped scheduler/speedup, multi-CUDA-backend event interop, quantized async expert/paged-KV parity, arbitrary-model GPU async inference |
| Blocked | None for R13 scope |

## 8. Maintenance and reproduction

Patch 0012 is additive and touches four files already modified by earlier
patches. When rebasing the series, apply `0001`–`0011` first, then re-apply:
(1) declarations in `ggml/include/ggml-cuda.h`, (2) procs and registry entries
in `ggml/src/ggml-cuda/ggml-cuda.cu`, (3) declarations in `include/llama.h`,
(4) scheduler-proc lookup and wrappers in `src/llama-context.cpp`. Verify with
`python3 scripts/native_patches.py hash-check`, `verify-applied` and
`verify-series` (12 patches / 29 changed files). Rebuild native CPU and CUDA
trees and run `scripts/cuda_backend_check.py verify-artifact` (requires the two
new symbols).

```sh
# CPU-safe contract tests
cargo test -p forge-core --test cuda_async_cpu_contract --locked

# Real RTX 3050 async tests/proof/benchmark
FORGE_LLAMA_BUILD_DIR=build-cuda \
  cargo test -p forge-core --test cuda_async_real --locked -- \
    --ignored --nocapture --test-threads=1
cargo run --quiet -p forge-core --example cuda_async_proof --locked
cargo run --quiet -p forge-core --example cuda_async_bench --locked
```

See [`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md)
for the R13 RAMforge handoff (10 items),
[`roadmap/R13_R17_NATIVE_EXECUTION_ROADMAP.md`](roadmap/R13_R17_NATIVE_EXECUTION_ROADMAP.md)
for the R13–R17 sequence, and
[`docs/evidence/R13_CUDA_ASYNC_EXECUTION/`](evidence/R13_CUDA_ASYNC_EXECUTION/README.md)
for evidence. Historical R11.6–R12.4 evidence is unchanged.
