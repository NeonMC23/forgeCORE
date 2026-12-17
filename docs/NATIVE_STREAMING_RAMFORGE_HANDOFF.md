# Native Streaming Execution API — RAMforge handoff (R12.2)

Status: **current handoff for R12.2** (2026-12-17). Read-only for RAMforge;
no RAMforge file was modified. This document describes exactly what RAMforge
may consume today, what remains CPU-only, and how to integrate without
duplicating forgeCORE's ownership/lifetime responsibilities.

## 1. Verdict and capability boundary

- **Usable immediately for RAMforge-owned CUDA dense-weight registration and
  direct native consumption:** `forge_core::GpuDenseStreaming` and the shared
  `NativeStreaming*` observation/lease types, using R12.0 CUDA device buffers/
  views as the storage supplied by RAMforge. Real native ggml CUDA kernels
  consume the exact external device pointer (no weight copy) for contiguous
  rank-2 F32 `blk.<layer>.*.weight`/`output.weight` matrices.
- **Usable CPU paths already integrated:** R11.8/R11.9 `Context::streaming_*`
  dense/expert API and R11.7 paged-KV CPU API remain unchanged.
- **Not usable for GPU yet:** CUDA dynamic experts (R12.3), CUDA paged KV
  attention (R12.4), full llama-model CUDA streaming/inference, asynchronous
  dense completion/cancellation tokens, external foreign raw CUDA pointers
  outside R12.0 allocation/view ownership.
- Do **not** declare the complete three-mechanism native API ready for RAMforge
  until R12.3 and R12.4 each have genuine native CUDA execution evidence and
  the matrix rows move from `unsupported` to `validated`.

## 2. Which API RAMforge should consume

Dependency direction stays `RAMforge -> forge-core -> forge-sys -> native`.
Never call `forge-sys` or native FFI directly from RAMforge.

### 2.1 CUDA dense path (available now)

Exact public types/methods (also re-exported at crate root):

```rust
use forge_core::{
    GpuRuntime, GpuDenseStreaming, GpuDenseBufferDescriptor,
    NativeStreamingResourceRef, NativeStreamingObservation,
    NativeStreamingPlacement, NativeStreamingOwnership,
    NativeStreamingLease, NativeStreamingOperationLease,
    NativeStreamingReleaseOutcome, NativeStreamingState,
    GpuError, StreamingBindOutcome,
};
```

1. `GpuRuntime::new()?` / `initialize_device(device)?` — R12.0 runtime opens the
   driver and manages CUDA device memory/transfers.
2. `let mut dense = GpuDenseStreaming::open(&runtime, cuda_device)?;`
   - Fails with explicit `GpuError::Unsupported` if no CUDA ggml backend,
     default CUDA buffer type, or patch 0009 proc is available. No CPU fallback.
   - Query `dense.mapping()`, `dense.backend_name()`,
     `dense.resource_contract()`, `dense.cuda_ordinal()`,
     `dense.session()` (`GpuGgmlSession` for creating activation tensors and
     bridge upload/download).
3. Allocate external storage via R12.0:
   - owner allocation: `runtime.allocate_device(device, bytes)?`
   - or read-only view for binding while keeping the owner for updates:
     `owner.device_view(offset, bytes, GpuMemoryAccess::ReadOnly)?`
   - `bytes` must be a contiguous F32 matrix `K * M * 4`; effective pointer must
     be 128-byte aligned; mapped device must match.
4. Register (consumes the buffer/view into forgeCORE's resource payload):
   ```rust
   let obs = dense.register_dense_buffer(
       view,
       GpuDenseBufferDescriptor::f32_matrix(
           resource_id, resource_generation,
           "blk.0.attn_q.weight", // or "output.weight"
           [k, m],
       ),
   )?;
   assert!(obs.direct_pointer_binding_verified);
   assert_eq!(obs.copied_bytes, 0);
   ```
   Keep the owner `GpuBuffer` if you want to upload/update weights in place
   with R12.0 transfers; the view keeps the owner allocation alive. The pointer
   itself never leaves forgeCORE.
5. Populate or update the external allocation through R12.0 owner APIs
   (`GpuRuntime::submit_transfer` / `GpuBuffer::write_host`) while no native
   operation is in flight. A registration-time copy is not made.
6. Bind with generation validation:
   ```rust
   let bind = dense.bind_dense_resource(id, generation, expected_binding_generation)?;
   ```
   `0` accepts the current binding generation; pass the returned
   `bind.binding_generation` on subsequent mutations. Replacing a binding for
   the same tensor name marks the previous resource unbound.
7. Execute real native CUDA matmul with a normal ggml CUDA activation tensor
   (`Tensor::from_f32` or `dense.session().upload_tensor_from_host_buffer`):
   ```rust
   let out = dense.matmul_bound(id, generation, &activation_tensor)?;
   ```
   Native ggml CUDA `MUL_MAT` consumes the external buffer directly. On success
   `observation.consume_count`/`read_count` increment and `copied_bytes` stays
   zero. On failure counters do not increment.
8. Observe:
   ```rust
   let obs = dense.resource_observation(id, generation)?;
   let resources = dense.resources();
   let state = dense.state();
   ```
   Key fields: `consume_count`, `read_count`, `write_count`, `copied_bytes`,
   `bound`, `binding_generation`, `active_readers`, `inflight_operations`,
   `placement` (`ExternalDevice`), `ownership` (`RuntimeOwned` for directly
   moved owner buffers, `Registered` for R12.0 device views), `device`,
   `direct_pointer_binding_verified`, `copied_bytes`, plus
   `NativeStreamingState::{live_resources, bound_resources, inflight_operations,
   deferred_releases, destroyed_resources, shutdown}`.
9. Explicit leases for scheduling/async planning:
   - `dense.acquire_read_lease(id, generation)?` -> `NativeStreamingLease`
     (shared readers allowed; keeps payload alive until dropped).
   - `dense.acquire_operation_lease(&[NativeStreamingResourceRef::new(id, gen)])?`
     -> `NativeStreamingOperationLease` (in-flight operation token; can cover
     multiple resources; release while held defers destruction).
10. Retire:
    - `dense.unbind_dense_resource(id, gen, expected_binding_generation)?`
    - `dense.release_dense_resource(id, gen)?` — returns
      `NativeStreamingReleaseOutcome { was_bound, deferred, ... }`. Releasing
      removes the active resource and binding immediately; physical payload
      destruction is deferred while any output tensor history/operation lease
      retains it. Drop outputs/leases to complete destruction.
    - `dense.shutdown()?` -> `NativeStreamingState` (synchronizes, releases all
      live resources, clears session tensor refs, reports deferred/destroyed).
    - Release R12.0 host/owner buffers after their views/resources are gone;
      `GpuRuntime::shutdown()` returns `Busy` while streaming keepalive guards
      are live, by design.

### 2.2 Existing CPU streaming/paged paths

- Dense/expert host streaming: `Context::streaming_register_*`,
  `streaming_bind_*`, `streaming_unbind_resource`,
  `streaming_unregister_resource`, `StreamingExecution` in expert demand
  callbacks, and `StreamingExpertHandler` (contract version 1).
- Paged KV CPU: `Context::{paged_kv_configure, paged_kv_register_blocks,
  paged_kv_unregister_block, paged_kv_set_sequence, paged_kv_remove_sequence,
  paged_kv_sequence_info}` plus `PagedKvExecutionBlock` and
  `PagedKvBlockTable` (contract version 1).
- Do not replace these with `GpuDenseStreaming` for CPU models; use the
  appropriate placement-specific API and expose capability/placement explicitly
  in RAMforge policy.

## 3. Ownership and lifetime rules

- **R12.0 runtime-owned** (`NativeStreamingOwnership::RuntimeOwned`): a
  device-local `GpuBuffer` moved into `register_dense_buffer`; R12.0 owns the
  CUDA allocation, forgeCORE's payload releases it on final drop.
- **Registered/borrowed view** (`NativeStreamingOwnership::Registered`): a
  `GpuBuffer` created with `device_view` (or host registration, though dense
  requires device-local) is owned as an R12.0 handle while its underlying owner
  allocation stays alive. R12.0 view reference counting prevents underlying
  free while the view exists.
- **Borrowed** (`NativeStreamingOwnership::Borrowed`, enum reserved for future
  foreign memory contracts): raw arbitrary CUDA pointers are not accepted by the
  safe public API today; RAMforge must allocate through R12.0 or provide a
  future explicit safe external-registration contract.
- **Backend-owned** (`NativeStreamingOwnership::BackendOwned`): standard ggml
  backend buffers (for example matmul outputs, contiguous tensors) are owned by
  `Tensor`/ggml and never freed by the streaming registry.
- **ggml wrapper**: patch 0009 creates a non-owning standard CUDA buffer
  around the external pointer. Freeing the tensor frees only the wrapper
  context, not the CUDA allocation.
- **Safe release**: a release request never frees/overwrites memory while GPU
  operations can access it; output tensors retain input resource history and
  operation leases retain resource cores. RAMforge must not mutate an external
  owner allocation while a native operation is in flight or while an exclusive
  write lease is held; R12.2 dense execution is synchronous/eager, so a
  completed `matmul_bound` call plus synchronized backend is quiescent.
- **Runtime shutdown**: explicit `GpuRuntime::shutdown()` is rejected (`Busy`)
  while any dense resource keepalive is live; dropping the runtime handle is
  safe because native destruction waits for guards/handles to drain.
- **Threading**: `GpuDenseStreaming`, tensors and `NativeStreaming*` handles are
  single-threaded (`!Send + !Sync`); call them on the thread that opened the
  backend. Concurrent multi-thread calls are not supported in R12.2.
- **Cancellation**: synchronous dense operations currently cannot be cancelled
  mid-kernel (`GpuError::CancellationUnsupported` remains the R12.0 error for
  cancellation APIs); errors before/after submission clean up leases and do not
  increment native consumption. Asynchronous dense completion/cancellation is
  future work.

## 4. What RAMforge must not duplicate

- Do not create a separate device buffer registry or lifetime/generation
  scheme; use `NativeStreaming*` observations/leases and `GpuDenseStreaming`.
- Do not allocate a second long-lived copied weight allocation for the direct
  path. If RAMforge needs staging, make it an explicit policy choice, measure
  and account for its bytes/cost; R12.2's direct path reports zero execution
  staging copy bytes.
- Do not call `forge-sys`, dynamic CUDA driver FFI or raw device pointers
  directly, and do not rely on `GpuGgmlSession` to import streams/events (they
  remain independent; `shared_stream=false`, `shared_event_or_fence=false`).
- RAMforge keeps policy ownership: budgets, placement/eviction/prefetch,
  scheduling, sequence sharing/COW policy, and deciding when to release host or
  device resources. forgeCORE owns validation, native lifetime, generations,
  leases, deferred destruction, observations and safe tensor consumption.

## 5. Recommended integration sequence for RAMforge

1. Feature-detect via `GpuRuntime::ggml_integration()` and
   `GpuDenseStreaming::open`; if unavailable, keep CPU streaming path and report
   the typed unsupported reason. Never substitute CPU compute as CUDA success.
2. At model/resource setup time, allocate R12.0 device storage for eligible
   dense F32 weight matrices (`blk.N.*.weight`, `output.weight`), register each
   with a nonzero `resource_id`/generation and exact shape/size, and record the
   observation as the resource handle.
3. Keep source bytes/owner `GpuBuffer` on the host/owner side if in-place
   updates are needed; upload weights after registration (or before first
   execution) and bind at a quiescent boundary. Track returned binding
   generations and reject stale handles.
4. During decode/operation scheduling, create normal ggml activation tensors on
   `dense.session().backend()` (or bridge from R12.0 pinned buffers), call
   `matmul_bound` for bound external weights, and hold output tensors until
   consumed by downstream ops. Check `consume_count`/`read_count` and
   `copied_bytes==0` for the executed resources.
5. Before replacing an external weight, either bind a new resource for the same
   tensor name (replacement) or unbind the old one; release old resources and
   drop outputs/leases when safe. Use `NativeStreamingOperationLease` for future
   async planning; note physical destruction can occur only after all
   retentions drop (`deferred_releases`/`destroyed_resources`).
6. On model/context shutdown: synchronize native work, release all resources,
   drop outputs/leases, check zero live/inflight and zero R12.0 registered/owned
   bytes, then shut down R12.0 runtime.
7. For experts and paged KV, keep using the CPU R11.8/R11.9/R11.7 adapters
   until R12.3/R12.4 provide GPU implementations; report CPU-only capability
   honestly.

## 6. Acceptance criteria for declaring all three mechanisms integrated

All must be true with repository evidence before RAMforge declares the unified
GPU streaming API ready:

1. **Dense CUDA:** external device buffers registered, exact pointer consumed by
   real ggml CUDA `MUL_MAT`, zero hidden copy, parity validated, replacement/
   generation/leases/deferred release/observations validated on real GPU
   (R12.2 satisfies this for F32 contiguous external matrices).
2. **Dynamic CUDA experts:** real CUDA `MUL_MAT_ID` consumes dynamically bound
   external expert slices; per-expert identity/layer/generation, shared immutable
   resources, selected-expert demand windows, in-flight leases, deferred release,
   consumption counters, cancellation/rollback and numerical parity validated
   on real GPU (R12.3 required).
3. **CUDA paged KV:** external device KV blocks and sequence block tables
   consumed by native CUDA attention (not an internal contiguous cache);
   ownership, prefix sharing/COW, truncation/replacement, read/write leases,
   per-block observations, generation validation, deferred release and parity
   validated on real GPU (R12.4 required).
4. Native patch series (including any R12.3/R12.4 extensions) hashes, manifest,
   fresh-pin replay, clean build and load verification pass; full CPU
   regressions and real GPU tests pass; capability matrix states are updated
   only from executed evidence; RAMforge handoff documents exact usable
   placement and explicit unsupported combinations.

Current matrix status and evidence:
`docs/evidence/R12_2_CUDA_DENSE_STREAMING/capability_matrix.json`,
`docs/R12_2_CUDA_DENSE_STREAMING.md`, and
`docs/evidence/R12_2_CUDA_DENSE_STREAMING/`.
