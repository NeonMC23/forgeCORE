# Native Streaming Execution API — RAMforge handoff (R12.4)

Status: **current handoff for R12.4** (2026-12-17). Read-only for RAMforge; no
RAMforge file was modified. This document describes exactly what RAMforge may
consume today, what remains unsupported, and how to integrate without
duplicating forgeCORE's ownership/lifetime responsibilities.

## 1. Verdict and capability boundary

- **Usable immediately for RAMforge-owned CUDA dense-weight registration and
  direct native consumption:** `forge_core::GpuDenseStreaming` plus shared
  `NativeStreaming*` types, using R12.0 CUDA device buffers/views as storage.
  Real native ggml CUDA `MUL_MAT` consumes the exact external device pointer
  (no weight copy) for contiguous rank-2 F32
  `blk.<layer>.*.weight`/`output.weight` matrices.
- **Usable now for RAMforge-owned CUDA routed-expert registration and direct
  native consumption (R12.3):** standalone `forge_core::GpuExpertStreaming` +
  `GpuExpertBufferDescriptor`, and model-level `Context::gpu_expert_*` on a
  CUDA-offloaded model. Real native ggml CUDA `MUL_MAT_ID` consumes externally
  managed immutable F32 routed-expert slices
  (`blk.<layer>.*_exps.weight`) directly from external device pointers, with
  atomic group bind/replace, generation validation, leases, observations,
  deferred release and zero staging copy.
- **Usable now for RAMforge-owned CUDA paged KV and native attention (R12.4):**
  standalone `forge_core::GpuPagedKv` + `GpuPagedKvLayout` /
  `GpuPagedKvBlockDescriptor`, and model-level `Context::gpu_paged_kv_*` on a
  CUDA-offloaded standard-attention llama/qwen2/qwen2moe model opened with
  `paged_kv = true`. Native CUDA store/attention kernels read/write external
  R12.0 device K/V pages directly through the bound logical-to-physical block
  table with GQA, causal mask, partial pages, F32/F16/BF16 and zero K/V payload
  staging copies, with generation validation, COW/immutable rejection, leases,
  observations, deferred release and prefill/decode/incremental append.
- **Usable CPU paths already integrated:** R11.8/R11.9 `Context::streaming_*`
  dense/expert API and R11.7 paged-KV CPU API remain unchanged.
- **Not usable yet:** full llama-model CUDA inference across arbitrary
  architectures, asynchronous dense/expert/paged-KV completion/cancellation
  tokens, quantized external expert or quantized KV CUDA parity claims,
  mutable external expert resources, MLA/SWA/PLE/multi-position or mixed
  CPU/CUDA paged placement, shared stream/event adoption, and foreign raw CUDA
  pointers outside R12.0 allocation/view ownership.
- All three native CUDA mechanisms (dense, dynamic routed experts, external
  paged KV/attention) now have executed RTX 3050 evidence and validated
  capability-matrix columns for their documented scopes. RAMforge may integrate
  them for those scopes; the non-claims above remain unsupported.

## 2. Which API RAMforge should consume

Dependency direction stays `RAMforge -> forge-core -> forge-sys -> native`.
Never call `forge-sys` or native FFI directly from RAMforge.

### 2.1 CUDA dense path (available, R12.2)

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

### 2.2 CUDA dynamic expert path (available, R12.3)

Exact public types/methods (also re-exported at crate root):

```rust
use forge_core::{
    GpuRuntime, GpuExpertStreaming, GpuExpertBufferDescriptor,
    CUDA_EXPERT_STREAMING_CONTRACT_VERSION,
    NativeStreamingResourceRef, NativeStreamingObservation,
    NativeStreamingPlacement, NativeStreamingState, NativeStreamingReleaseOutcome,
    StreamingBindOutcome, StreamingPlacement, StreamingResourceKind,
    DType, GpuError, Tensor, mul_mat_id,
};
```

**Standalone session flow** (`GpuExpertStreaming` — useful for deterministic
MoE decode, multi-session shared immutable expert storage and RAMforge-owned
placement control):

1. Open `let mut experts = GpuExpertStreaming::open(&runtime, cuda_device)?;`
   — validates a mapped CUDA ggml backend/default CUDA buffer type and resolves
   patch 0010 procs; CPU/unmapped devices fail explicitly (no CPU fallback).
   `experts.session()` provides the ggml backend for activation/id tensors;
   `experts.synchronize()` synchronizes the backend.
2. For each routed expert slice, allocate R12.0 device storage:
   ```rust
   let owner = runtime.allocate_device(device, slice_bytes as u64)?;
   let view = owner.device_view(0, slice_bytes as u64, GpuMemoryAccess::ReadOnly)?;
   let obs = experts.register_expert_buffer(
       view,
       GpuExpertBufferDescriptor::new(
           resource_id, generation,
           "blk.0.ffn_gate_exps.weight", // routed tensor name
           layer, expert, n_expert,
           DType::F32,
           [k, m],
       ),
   )?;
   assert!(obs.direct_pointer_binding_verified);
   assert_eq!(obs.copied_bytes, 0);
   ```
   Registration consumes the view into forgeCORE's shared registry, validates
   name/layer/expert/bounds/device/128-byte alignment/layout and verifies native
   pointer-table identity. Upload data after registration (or before first
   execution) through R12.0 owner APIs; keep the owner alive for in-place
   updates. The raw pointer never leaves forgeCORE.
3. Atomically bind the selected complete expert group for a tensor:
   ```rust
   let refs = [NativeStreamingResourceRef::new(id0, generation0),
               NativeStreamingResourceRef::new(id2, generation2)];
   let bind = experts.bind_expert_group("blk.0.ffn_gate_exps.weight", &refs, 0)?;
   ```
   `expected_binding_generation` `0` accepts current state; otherwise pass the
   last returned `binding_generation`. All members must be registered Expert
   resources of that tensor with unique ids/experts; stale generations fail
   without changing state. Replacing a group unbinds omitted old experts; native
   failures roll back Rust/native state. `unbind_expert_group(&refs, gen)`
   atomically unbinds selected resources.
4. Execute native `MUL_MAT_ID` over the bound external pointers for selected
   ids:
   ```rust
   let out = experts.mul_mat_id_selected(
       "blk.0.ffn_gate_exps.weight",
       &activation,   // contiguous F32 [K, 1, T] or [K] for one token
       &ids,          // token-major flat ids: T * n_expert_used, per-token unique
       n_expert_used,
   )?;
   // out shape [M, n_expert_used, T], F32
   ```
   Every id must be in `0..n_expert`, occur once per token, and be currently
   bound; otherwise typed `InvalidArgument`/`InvalidState` is returned before
   native execution and counters stay unchanged. On success selected resources'
   `consume_count` increments from the shared registry; `copied_bytes` stays 0.
5. Observe/lease/retire:
   - `experts.acquire_read_lease(id, generation)?` -> `NativeStreamingLease`
     (shared readers allowed; keeps payload alive).
   - `experts.acquire_operation_lease(&[refs...])?` ->
     `NativeStreamingOperationLease` (in-flight operation token; release while
     held reports `deferred=true`).
   - `experts.resource_observation(id, gen)`, `experts.resources()`,
     `experts.state()`, `experts.bound_expert_ids(tensor_name)` for
     observations/state.
   - `experts.release_expert_resource(id, gen)?` removes active resource/binding
     immediately and defers physical destruction while outputs/leases retain
     it (`NativeStreamingReleaseOutcome`).
   - `experts.shutdown()?` synchronizes, requests registry shutdown, clears
     cached tensors and reports aggregate state. `Drop` does the same
     best-effort. Release R12.0 owners after views/resources are gone; runtime
     shutdown returns `Busy` while streaming keepalive guards live.

**Model-level flow** (`Context::gpu_expert_*` — for a real CUDA-offloaded model
whose routed expert tensors are already on the CUDA backend):

1. Load the model with GPU layers (`GpuLayers::All`) and open a `Context` normally
   on that GPU model; `Context::gpu_expert_streaming_open(&runtime, device)?`
   validates `effective_gpu_layers > 0` and CUDA ggml backend/patch 0010 procs.
2. For each routed tensor from `Model::expert_tensors()` where
   `kind == ExpertTensorKind::Routed` and dtype/layout is supported, read its
   real model bytes with `Model::read_tensor_bytes`, allocate R12.0 device
   buffers/views per expert slice, call
   `gpu_expert_register_buffer(view, descriptor)?`, then upload the external
   bytes into the external owner allocation after registration.
3. Call `gpu_expert_bind_group(tensor_name, &refs, expected_generation)?` to
   attach the exact external pointers to the model routed tensor's native
   `expert_data` slots atomically. `gpu_expert_bound_ids`,
   `gpu_expert_resource_observation`, `gpu_expert_resources` and
   `gpu_expert_state` read the shared observations/native counters;
   `gpu_expert_unbind_group` and `gpu_expert_release_buffer` retire resources
   (release requires unbound). `Context::Drop` unbinds/unregisters/shuts down
   best-effort.
4. Run normal `Context::decode`/`logits` on the streaming context. Native ggml
   CUDA `MUL_MAT_ID` consumes bound external pointers directly and increments
   native counters only for selected experts. Observed on the committed
   `tiny-qwen2moe` fixture: 6 routed tensors / 24 external experts, 15 consumed
   resources / 15 native consumptions, GPU parity `0`, CPU parity
   `0.000015847385`; overwriting the external allocations in place changes
   logits by `0.04974506` and raises consumptions to 30, proving no hidden
   model-weight fallback/copy.
5. Bounded replacement (`gpu_expert_bind_group` with a subset) clears omitted
   native slots so excluded resources can be unbound/released. Do not mutate an
   external allocation while a native operation is in flight; the validated
   model/standalone paths are eager/synchronous.

**Shared immutable 128-byte-aligned storage across sessions:** RAMforge
may create two independent read-only R12.0 views of one owner allocation and
register each view in its own `GpuExpertStreaming` session (unique resource
ids/generations per session). Releasing one session's resource does not
invalidate the other session's view or shared bytes; release both before
dropping the owner. The validated shared-session test covers this.

### 2.3 CUDA paged KV and native attention path (available, R12.4)

Exact public types/methods (also re-exported at crate root):

```rust
use forge_core::{
    GpuRuntime, GpuPagedKv, GpuPagedKvLayout, GpuPagedKvBlockDescriptor,
    NativeStreamingResourceRef, NativeStreamingObservation,
    NativeStreamingLease, NativeStreamingOperationLease,
    NativeStreamingReleaseOutcome, NativeStreamingState, GpuError,
};
```

Standalone usage:

1. `GpuRuntime::new()?` / `initialize_device(device)?` — R12.0 runtime owns
   device allocations/transfers.
2. Build `GpuPagedKvLayout { n_layer, n_head, n_head_kv, head_dim_k, head_dim_v,
   block_tokens, dtype_k, dtype_v }` and call `layout.validate()?` to obtain
   derived row/layer/block byte sizes. Supported K/V dtypes are F32/F16/BF16;
   `head_dim` must be `1..=256` and `n_head % n_head_kv == 0`.
3. `let mut gpu = GpuPagedKv::open(&runtime, cuda_device, layout)?;` — resolves
   patch-0011 CUDA procs; returns explicit `GpuError::Unsupported` if the CUDA
   backend/procs are unavailable (no CPU fallback).
4. Allocate K and V block storage with R12.0 `allocate_device` + `device_view`
   (128-byte aligned, exact derived `block_bytes_k`/`block_bytes_v`, same
   runtime/device). Register each block with
   `gpu.register_block(view_k, view_v, GpuPagedKvBlockDescriptor::new(
   resource_id, resource_generation, block_id, block_generation, immutable))?`.
   K/V payloads are written by native store calls directly into these external
   pages; no payload upload copy is required by the paged KV API.
5. Bind a sequence with `gpu.bind_sequence(sequence, generation,
   expected_generation, &block_ids, committed_tokens)?`; each logical block
   maps to one registered physical block id. Rebind with a new generation to
   extend/replace/remap the table.
6. Store and attend with `gpu.store_layer(sequence, layer, &positions, &k, &v)?`
   (`k`/`v` shapes `[head_dim, n_head_kv, n_tokens]` on the session backend)
   and `gpu.attn_layer(layer, &q, &q_positions, &q_seq_ids, causal, scale)?`
   (`q` shape `[head_dim, n_head, n_tokens]`; returns F32
   `[n_head*head_dim_v, n_tokens]`). Call `gpu.synchronize()?` before reading
   output tensors or mutating external pages.
7. Query `gpu.state()`, `gpu.blocks()`, `gpu.block_observation(...)`,
   `gpu.sequence(...)`, `gpu.sequences()` for counters, metadata transfer
   bytes, mapped blocks and registry facts (`copied_bytes` stays 0; K/V payload
   copy bytes are 0). Use `acquire_read_lease` / `acquire_write_lease` /
   `acquire_operation_lease` and `release_block` for lifecycle; mapped release
   returns `Busy`, unbound release under an operation lease is deferred.
8. Unbind sequences, release blocks, call `gpu.shutdown()?`, release owner
   allocations and `runtime.shutdown()?`.

Model-level usage:

- Open a CUDA-offloaded standard-attention llama/qwen2/qwen2moe context with
  `ContextOptions::paged_kv = true` and `type_k == type_v` in F32/F16/BF16.
- `context.gpu_paged_kv_open(&runtime, device, layout)?` configures the native
  paged cache and attaches the shared registry (head count must match the
  model; all layers/output must be CUDA-offloaded and `offload_kqv=true`).
- Register blocks with `gpu_paged_kv_register_block`, bind sequences with
  `gpu_paged_kv_bind_sequence`, then decode normally with `Context::decode`
  using token positions/sequence ids; native paged CUDA custom ops store K/V
  into and attend over the bound external pages. Extend/remap the sequence
  table with a new generation as pages are appended. Observe via
  `gpu_paged_kv_state`/`resources`/`sequence`/`sequences`; unbind, release and
  let `Context::Drop` (or explicit calls) clean up. Shared mutable/immutable
  writes fail with a decode error requiring COW; mapped release returns
  `Busy`.

### 2.4 Existing CPU streaming/paged paths

- Dense/expert host streaming: `Context::streaming_register_*`,
  `streaming_bind_*`, `streaming_unbind_resource`,
  `streaming_unregister_resource`, `StreamingExecution` in expert demand
  callbacks, and `StreamingExpertHandler` (contract version 1).
- Paged KV CPU: `Context::{paged_kv_configure, paged_kv_register_blocks,
  paged_kv_unregister_block, paged_kv_set_sequence,
  paged_kv_remove_sequence, paged_kv_sequence_info}` plus
  `PagedKvExecutionBlock` and `PagedKvBlockTable` (contract version 1).
- Do not replace these with `GpuDenseStreaming`/`GpuExpertStreaming` for CPU
  models; use the appropriate placement-specific API and expose
  capability/placement explicitly in RAMforge policy.

## 3. Ownership and lifetime rules

- **R12.0 runtime-owned** (`NativeStreamingOwnership::RuntimeOwned`): a
  device-local `GpuBuffer` moved into registration; R12.0 owns the CUDA
  allocation, and forgeCORE's payload releases it on final drop.
- **Registered/borrowed view** (`NativeStreamingOwnership::Registered`): a
  `GpuBuffer` created with `device_view` (or host registration, though CUDA
  streaming requires device-local) is owned as an R12.0 handle while its
  underlying owner allocation stays alive. R12.0 view reference counting
  prevents underlying free while the view exists.
- **Borrowed** (`NativeStreamingOwnership::Borrowed`, reserved): raw arbitrary
  CUDA pointers are not accepted by the safe public API today; RAMforge must
  allocate through R12.0 or a future explicit safe external-registration
  contract.
- **Backend-owned** (`NativeStreamingOwnership::BackendOwned`): standard ggml
  backend buffers (for example matmul outputs, contiguous tensors) are owned by
  `Tensor`/ggml and never freed by the streaming registry.
- **ggml wrappers:** patch 0009 creates a non-owning standard CUDA buffer
  around the external dense pointer; patch 0010 creates a non-owning CUDA
  pointer-table/context for external expert slices (and model-level uses native
  `expert_data` slots). Patch 0011 registers external device K/V block pointers
  in native paged metadata and uploads only small per-op page/sequence metadata
  to a temporary scratch buffer; K/V payloads stay in the external allocations.
  Freeing tensors frees only wrapper metadata, never the external CUDA
  allocations. No K/V payload copy is made.
- **Safe release:** a release request never frees/overwrites memory while GPU
  operations can access it; output tensors retain input resource history and
  operation leases retain resource cores. RAMforge must not mutate an external
  owner allocation while a native operation is in flight or while an exclusive
  write lease is held; validated dense/expert execution is eager/synchronous.
  Expert resources are immutable in the registry; in-place owner uploads are
  performed only at quiescent boundaries (as in the proof/model tests).
- **Runtime shutdown:** explicit `GpuRuntime::shutdown()` is rejected (`Busy`)
  while any streaming resource keepalive is live; dropping the runtime handle
  is safe because native destruction waits for guards/handles to drain.
- **Threading:** `GpuDenseStreaming`, `GpuExpertStreaming`, `GpuPagedKv`,
  `Context`, tensors and `NativeStreaming*` handles are single-threaded
  (`!Send + !Sync`); call them on the thread that opened the backend.
  Concurrent multi-thread calls are not supported.
- **Cancellation:** synchronous dense/expert/paged-KV operations cannot be
  cancelled mid-kernel (`GpuError::CancellationUnsupported` remains the R12.0
  error for cancellation APIs); validation errors before execution do not
  increment native consumption/read/write counters. Asynchronous
  dense/expert/paged-KV completion/cancellation is future work.

## 4. What RAMforge must not duplicate

- Do not create a separate device buffer/expert/paged-KV registry or
  lifetime/generation scheme; use `NativeStreaming*` observations/leases,
  `GpuDenseStreaming`, `GpuExpertStreaming`/`Context::gpu_expert_*` and
  `GpuPagedKv`/`Context::gpu_paged_kv_*`.
- Do not allocate a second long-lived copied weight/expert/KV allocation for
  the direct path. If RAMforge needs staging, make it an explicit policy
  choice, measure and account for its bytes/cost; R12.2/R12.3/R12.4 direct
  paths report zero execution staging/payload copy bytes (paged KV uploads
  only small page/sequence metadata).
- Do not call `forge-sys`, dynamic CUDA driver FFI or raw device pointers
  directly, and do not rely on `GpuGgmlSession` to import streams/events (they
  remain independent; `shared_stream=false`, `shared_event_or_fence=false`).
- RAMforge keeps policy ownership: budgets, placement/eviction/prefetch,
  scheduling, selected-expert policy, sequence sharing/COW policy, and deciding
  when to release host or device resources. forgeCORE owns validation, native
  pointer identity, generations, leases, deferred destruction, observations and
  safe tensor consumption.

## 5. Recommended integration sequence for RAMforge

1. Feature-detect via `GpuRuntime::ggml_integration()`,
   `GpuDenseStreaming::open`, `GpuExpertStreaming::open` and
   `GpuPagedKv::open`; if unavailable, keep the appropriate CPU streaming path
   and report the typed unsupported reason. Never substitute CPU compute as
   CUDA success.
2. At model/resource setup time, allocate R12.0 device storage for eligible
   dense F32 matrices (`blk.N.*.weight`, `output.weight`) and immutable routed
   F32 expert slices (`blk.N.*_exps.weight`), register each with nonzero
   `resource_id`/generation and exact shape/size, and record observations.
   Keep source bytes/owner `GpuBuffer` for in-place updates; upload weights
   after registration (or before first execution) at a quiescent boundary.
3. Bind dense resources or complete expert groups with generation checks; track
   returned binding generations and reject stale handles. For bounded expert
   residency, bind only the selected group and atomically replace it when the
   selection changes; all selected ids passed to `mul_mat_id_selected` must be
   bound.
4. During decode/operation scheduling, create normal ggml activation tensors on
   the session backend (or bridge from R12.0 pinned buffers), execute
   `matmul_bound` or `mul_mat_id_selected`/model decode, and hold output
   tensors until consumed by downstream ops. Check `consume_count` and
   `copied_bytes==0` for executed resources; model-level native counters are
   synchronized into observations via `gpu_expert_*` queries.
5. Before replacing an external weight/expert group, either bind a new group
   (atomic replacement unbinds omitted members) or unbind old resources; release
   old resources and drop outputs/leases when safe. Use
   `NativeStreamingOperationLease` for future async planning; physical
   destruction occurs only after all retentions drop
   (`deferred_releases`/`destroyed_resources`).
6. On model/context shutdown: synchronize native work, release all resources
   (unbind model groups first), drop outputs/leases, check zero live/inflight
   and zero R12.0 registered/owned bytes, then shut down R12.0 runtime.
7. For paged KV, choose the placement explicitly: use the R12.4 CUDA
   `GpuPagedKv`/`Context::gpu_paged_kv_*` path for CUDA-offloaded
   standard-attention llama/qwen2/qwen2moe models, or the CPU R11.7/R11.8/R11.9
   adapter for CPU paged execution. Allocate external R12.0 device blocks,
   register/bind sequence tables with generation checks, decode normally,
   observe read/write/metadata counters, then unbind/release/shutdown with zero
   leaks. Report the placement and scope honestly (no quantized KV/MLA/mixed
   placement/async claim).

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
   on real GPU. **R12.3 satisfies this for immutable F32 routed experts on the
   RTX 3050** (standalone direct/multi-expert tests/proof/benchmark and
   model-level real tiny-qwen2moe proof; 3/3 real tests). Quantized external
   expert hardware parity, mutable expert resources and asynchronous
   completion/cancellation are explicitly not claimed yet; add evidence before
   using them.
3. **CUDA paged KV:** external device KV blocks and sequence block tables
   consumed by native CUDA attention (not an internal contiguous cache);
   ownership, prefix sharing/COW, truncation/replacement, read/write leases,
   per-block observations, generation validation, deferred release and parity
   validated on real GPU. **R12.4 satisfies this for external-device paged KV
   and native attention on standard-attention llama/qwen2/qwen2moe with
   F32/F16/BF16 K/V** (standalone GQA/append/lifecycle and remap/corruption
   proof; tiny-qwen2moe model parity; multi-sequence/COW/error coverage; real
   Qwen2.5-1.5B behavioral/remapping/corruption validation; 5/5 real tests).
   Quantized KV, MLA/SWA/PLE/multi-position, mixed CPU/CUDA paged placement,
   strict Qwen2.5 Q4_0 logit parity, async completion/cancellation and speedup
   claims are explicitly not claimed.
4. Native patch series hashes, manifest, fresh-pin replay, clean build and load
   verification pass; full CPU regressions and real GPU tests pass; capability
   matrix states are updated only from executed evidence; handoff documents
   exact usable placement and explicit unsupported combinations.

Current matrix status and evidence:
`docs/evidence/R12_4_CUDA_PAGED_KV_ATTENTION/capability_matrix.json`,
`docs/R12_4_CUDA_PAGED_KV_ATTENTION.md`, and
`docs/evidence/R12_4_CUDA_PAGED_KV_ATTENTION/`.
Prior R12.3 expert evidence:
`docs/evidence/R12_3_CUDA_EXPERT_STREAMING/` and
`docs/R12_3_CUDA_EXPERT_STREAMING.md`.
Historical R12.2 dense evidence:
`docs/evidence/R12_2_CUDA_DENSE_STREAMING/`.
