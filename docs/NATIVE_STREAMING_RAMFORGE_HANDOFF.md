# Native Streaming Execution API — RAMforge handoff (R14 ownership extension + R15 operation safety)

Status: **current handoff for R14 ownership extension + R15 operation safety, including R15.1 corrections** (2026-12-18; 2026-12-27 FC-PAGED-FORK-01 adds model-level populated GPU paged-KV fork via native patch 0015 and additive `CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION = 1`; 2026-12-28 FC-PAGED-KV-B2 adds additive `PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION = 1` generic-memory/legacy-bridge guards and native/mirror coherence validation with no native change; 2026-12-28 FC-PAGED-KV-B3 adds native patch 0016 atomic model-level expert group bind/replace/unbind and additive `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`; 2026-12-28 FC-PAGED-KV-D08 adds additive `CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1` transactional destination-byte pre-image/restore semantics and `GpuOperationSafetyState::FailedRolledBack` with no native change; 2026-12-31 full B1/B2/B3/D08/D09/D10 CPU/CUDA/RTX 3050 validation passed — CPU/CUDA workspace **589/0/90** each, targeted GPU **53/0**, `verify.sh --cuda` exit 0; see [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md); 2027-01-01 FC-PAGED-KV-ARCHITECTURE-EXPANSION adds native patches 0018/0019, extends model-level paged-KV eligibility to verified standard-attention `gptneox`, keeps NemoChonk/DeepSeek fail-closed, and validates real GPT-NeoX-20B CPU paged-KV plus tiny GPT-NeoX CPU/RTX 3050 CUDA paged-KV; current native series **19 patches / 30 files**, manifest `5db2fecc...`; CPU/CUDA workspace **623/0/105**, `cuda_paged_kv_real` **7/0**, `paged_kv_execution` **12/0**; see [`evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md`](evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md)). Read-only for RAMforge; no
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
  deferred release and zero staging copy. **FC-PAGED-KV-B3 update:** model-level
  `gpu_expert_bind_group`/`gpu_expert_unbind_group` now issue one native group
  transaction (`llama_context_stream_bind_expert_group`/
  `llama_context_stream_unbind_expert_group`, patch 0016) with staged Rust
  prepare/commit and fail-closed outcome verification
  (`NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`); validated
  2026-12-31 (RTX 3050 `native_cuda_model_expert_group_atomicity` passed).
- **Usable now for RAMforge-owned CUDA paged KV and native attention (R12.4):**
  standalone `forge_core::GpuPagedKv` + `GpuPagedKvLayout` /
  `GpuPagedKvBlockDescriptor`, and model-level `Context::gpu_paged_kv_*` on a
  CUDA-offloaded standard-attention llama/qwen2/qwen2moe/gptneox model opened with
  `paged_kv = true`. Native CUDA store/attention kernels read/write external
  R12.0 device K/V pages directly through the bound logical-to-physical block
  table with GQA, causal mask, partial pages, F32/F16/BF16 and zero K/V payload
  staging copies, with generation validation, COW/immutable rejection, leases,
  observations, deferred release and prefill/decode/incremental append.
- **Usable CPU paths already integrated:** R11.8/R11.9 `Context::streaming_*`
  dense/expert API and R11.7 paged-KV CPU API remain unchanged.
- **Usable now for asynchronous native execution (R13):** explicit R12.0↔ggml
  CUDA event interop (patch 0012), targeted completion fences/`wait_timeout`,
  `GpuAsyncOperation`/`GpuAsyncTensor` with leases retained until completion,
  async variants `GpuDenseStreaming::matmul_bound_async`,
  `GpuExpertStreaming::mul_mat_id_selected_async`,
  `GpuPagedKv::store_layer_async`/`attn_layer_async`, model-level
  `Context::cuda_record_event`/`cuda_wait_for_event`/
  `cuda_record_completion_fence`/`cuda_wait_for_fence`, and
  `GpuRuntime::stage_host_from_file` (file/SSD→RAM staging). Ordering is
  explicit event-based; streams/events are not shared/adopted and in-flight
  cancellation returns `CancellationUnsupported`.
- **Usable now for RAMforge M3 ownership work (R14 extension):** exact
  per-resource deferred-release completion (`NativeStreamingReleaseCompletion`
  and `*_with_completion` methods on dense/expert/paged-KV standalone and
  model-level Context APIs), native CUDA D2D paged-KV block copy
  (`GpuPagedKvCopyOperation`), atomic sequence fork
  (`fork_sequence`/`gpu_paged_kv_fork_sequence`; **FC-PAGED-FORK-01 update:**
  model-level populated sources are now supported by the native transaction
  `llama_context_paged_kv_fork_sequence` / additive
  `CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION = 1`, replacing the legacy
  placeholder + `Memory::copy_seq` workaround; validated 2026-12-31, see
  [`PAGED_KV_POPULATED_FORK.md`](PAGED_KV_POPULATED_FORK.md)), transactional
  COW write preparation (`cow_prepare_write`/`gpu_paged_kv_cow_prepare_write`),
  and shared-block observations (`shared_blocks`,
  `GpuPagedKvBlockObservation::{shared, mutable_private}`). **FC-PAGED-KV-B2
  update:** while model-level GPU paged-KV is active, generic
  `Context::memory()` mutations, legacy host paged-KV bridge mutations/state
  copy and generic context state import/export fail closed; read-only Memory
  queries and provider `gpu_paged_kv_*` APIs remain available. Provider
  observations/mutations validate native/mirror coherence and
  `gpu_paged_kv_sync_mirror()` reconciles decode committed-token lag; see
  [`PAGED_KV_MUTATION_INTEGRITY.md`](PAGED_KV_MUTATION_INTEGRITY.md).
  **FC-PAGED-KV-COMPILE-25 correction (2026-12-31):** forgeCORE issue #25's
  five B2 mirror-integrity compile errors are corrected in source at
  `ba4c740` (operation-label lifetime and observation-borrow overlap only; no
  public API, contract, B1/B2/B3/D08 semantics or native change), with
  follow-up all-target test compile fixes at `954bbb6`. CPU check, Clippy and
  workspace/contract/unit validation passed against a separated temporary
  16-patch CPU native tree; subsequent 2026-12-31 validation passed CUDA-linked
  workspace and RTX 3050 suites. RAMforge must separately pin and validate a
  published revision before
  treating integration as unblocked. **FC-PAGED-KV-D09 scratch update
  (2026-12-31):** D08 pre-image buffers now reuse a bounded per-session scratch
  pool with exclusive leases and full-overwrite/staged guards; additive
  `CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION = 1` +
  `GpuPagedKvScratchObservation` expose active/cached/peak bytes and reuse
  counters, and `gpu_paged_kv_scratch_pool_observation` /
  `set_gpu_paged_kv_scratch_cache_limit` let consumers observe and bound idle
  retention without changing active transactions or D08 failure semantics.
  CPU/CUDA workspace and RTX 3050 paged-KV validation passed 2026-12-31.
  **FC-PAGED-KV-D10 pressure update (2026-12-31):** on typed
  `GpuError::OutOfMemory` only, idle same-device/placement cached scratch
  buffers are reclaimed outside the pool lock and one bounded allocation retry
  is attempted; active/forgotten/quarantined/transaction-retained resources are
  never reclaimed and non-OOM errors never retry. Additive
  `CUDA_PAGED_KV_PRESSURE_RECLAMATION_CONTRACT_VERSION = 1` and
  `GpuPagedKvScratchObservation` retry/reclamation/failure counters expose
  pressure behavior; OOM-reclaim unit/failure-injection tests passed in both
  CPU and CUDA-linked workspaces 2026-12-31; no real CUDA allocator-OOM
  pressure, measured VRAM/performance claim or manual validation.
- **Not usable yet:** full llama-model CUDA inference across arbitrary
  architectures, in-flight CUDA cancellation, quantized external expert or
  quantized KV CUDA parity claims, mutable external expert resources,
  MLA/SWA/PLE/multi-position or mixed CPU/CUDA paged placement, shared
  stream/event adoption, multi-tier SSD/RAM/VRAM transition APIs or an
  overlapped scheduler, and foreign raw CUDA pointers outside R12.0
  allocation/view ownership.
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
   `expert_data` slots in one native group transaction (FC-PAGED-KV-B3
   `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`); validation or native
   failure leaves both native and Rust binding state unchanged, and an
   unprovable post-native commit/outcome mismatch quarantines fail-closed.
   `gpu_expert_bound_ids`,
   `gpu_expert_resource_observation`, `gpu_expert_resources` and
   `gpu_expert_state` read the shared observations/native counters;
   `gpu_expert_unbind_group` and `gpu_expert_release_buffer*` retire resources
   (release requires unbound). `gpu_expert_release_buffer*` synchronizes native
   consumption counters into shared observations before native unregister, so
   release without a prior observation query does not lose consumption
   evidence. `Context::Drop` unbinds/unregisters/shuts down best-effort.
4. Run normal `Context::decode`/`logits` on the streaming context. Native ggml
   CUDA `MUL_MAT_ID` consumes bound external pointers directly and increments
   native counters only for selected experts. Observed on the committed
   `tiny-qwen2moe` fixture with all 24 external F32 experts bound: 6 routed
   tensors / 24 external experts, 15 consumed resources / 15 native
   consumptions, GPU parity `0`, CPU parity `0.000015847385`; overwriting the
   external allocations in place changes logits by `0.04974506` and raises
   consumptions to 30, proving bound external resources are consumed rather than
   cached/copied. **Per-slot fallback:** a model-level partial group (unbound
   or omitted expert slots, e.g. after bounded replacement) is not an error;
   native `MUL_MAT_ID` uses model-owned tensor storage for selected experts whose
   slot is not externally bound, even when other experts of the same tensor are
   externally bound. Per-resource consumption counters prove consumption of the
   bound resources, not complete external coverage. To guarantee full external
   coverage for a tensor, bind all `n_expert` experts of that tensor (the
   validated model-level proof binds all 24 experts of the 6 routed tensors).
   The standalone `GpuExpertStreaming::mul_mat_id_selected*` path is stricter:
   it rejects any selected expert that is not bound with `InvalidState` before
   native execution.
5. Bounded replacement (`gpu_expert_bind_group` with a subset) clears omitted
   native slots so excluded resources can be unbound/released. Do not mutate an
   external allocation while a native operation is in flight; the validated
   model/standalone paths are eager/synchronous and mutations require a
   quiescent model/context boundary (no callback-scoped CUDA demand binding is
   provided by R12.3).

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

- Open a CUDA-offloaded standard-attention llama/qwen2/qwen2moe/gptneox context with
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

### 2.5 R13 asynchronous execution handoff (10 items)

**1. Capability.** Explicit R12.0↔ggml CUDA event record/wait for single-CUDA
backend sessions and model contexts; targeted completion fences with
`query`/`wait`/`wait_timeout`; asynchronous native dense/expert/paged-KV
operations that retain operation/read/write leases and input/output tensors
until completion is observed; host file→pageable/pinned RAM staging. Validated
on RTX 3050 for F32 dense external matrices, F32 routed experts, F32
external-device paged KV store/attention, and tiny-llama model completion
fences. No shared stream/event adoption, no in-flight cancellation, no
overlapped scheduler, no multi-tier/SSD placement API.

**2. Exact API** (re-exported at `forge_core` root; module
`forge_core::gpu::async_exec`):

```rust
pub const GPU_ASYNC_EXECUTION_CONTRACT_VERSION: u32 = 1;
pub enum GpuAsyncState { Pending, Completed, Failed }
pub struct GpuAsyncOperation { /* completion_fence, device, submitted_ns, state,
    query, wait, wait_timeout, cancel */ }
pub struct GpuAsyncTensor { /* output, operation, operation_mut,
    completion_fence, query, wait_timeout, cancel, wait -> Result<Tensor, GpuError> */ }

// R12.0 runtime additions
pub struct GpuHostStageReport { /* buffer_id, generation, buffer_offset,
    file_offset, byte_length, bytes_written, chunks, pinned, duration_ns */ }
impl GpuRuntime {
    pub fn stage_host_from_file(&self, buffer: &GpuBuffer, buffer_offset: u64,
        file: &std::fs::File, file_offset: u64, byte_length: u64)
        -> Result<GpuHostStageReport, GpuError>;
}
impl GpuEvent { pub fn wait_timeout(&self, timeout: Duration) -> Result<(), GpuError>; }
impl GpuResourceFence { pub fn wait_timeout(&self, timeout: Duration) -> Result<(), GpuError>; }
impl GpuTransfer { pub fn wait_timeout(&self, timeout: Duration) -> Result<GpuTransferReport, GpuError>; }
// GpuGgmlResourceContract::explicit_cuda_event_interop: bool (per session mapping)

// GpuGgmlSession
pub fn record_cuda_event(&self, event: &GpuEvent) -> Result<(), GpuError>;
pub fn wait_for_cuda_event(&self, event: &GpuEvent) -> Result<(), GpuError>;
pub fn record_completion_fence(&self) -> Result<GpuResourceFence, GpuError>;
pub fn wait_for_fence(&self, fence: &GpuResourceFence) -> Result<(), GpuError>;

// Async native variants
impl GpuDenseStreaming {
    pub fn matmul_bound_async(&self, resource_id: u64, resource_generation: u64,
        activation: &Tensor) -> Result<GpuAsyncTensor, GpuError>;
}
impl GpuExpertStreaming {
    pub fn mul_mat_id_selected_async(&mut self, tensor_name: &str,
        activation: &Tensor, ids: &[i32], n_expert_used: usize)
        -> Result<GpuAsyncTensor, GpuError>;
}
impl GpuPagedKv {
    pub fn store_layer_async(&mut self, sequence: SeqId, layer: u32,
        positions: &[i32], k: &Tensor, v: &Tensor)
        -> Result<GpuAsyncOperation, GpuError>;
    pub fn attn_layer_async(&mut self, layer: u32, q: &Tensor,
        positions: &[i32], seq_ids: &[i32], causal: bool, scale: f32)
        -> Result<GpuAsyncTensor, GpuError>;
}

// Model-level Context fences
impl Context {
    pub fn cuda_record_event(&self, event: &GpuEvent) -> Result<(), GpuError>;
    pub fn cuda_wait_for_event(&self, event: &GpuEvent) -> Result<(), GpuError>;
    pub fn cuda_record_completion_fence(&self, runtime: &GpuRuntime,
        device: GpuDeviceId) -> Result<GpuResourceFence, GpuError>;
    pub fn cuda_wait_for_fence(&self, fence: &GpuResourceFence) -> Result<(), GpuError>;
}
```

**3. Rust example (async dense with ordered H2D transfer):**

```rust
use forge_core::{
    GpuAsyncState, GpuDenseStreaming, GpuEventState, GpuMemoryAccess, GpuRuntime,
    GpuStreamKind, GpuTransferRequest, Tensor,
};
let (runtime, device) = /* initialized R12.0 CUDA runtime + mapped device */;
let mut dense = GpuDenseStreaming::open(&runtime, device)?;
let stream = runtime.create_stream(device, GpuStreamKind::Transfer)?;
let host = runtime.allocate_host_pinned(device, weight_len)?;
let owner = runtime.allocate_device(device, weight_len)?;
let view = owner.device_view(0, weight_len, GpuMemoryAccess::ReadOnly)?;
dense.register_dense_buffer(view, descriptor)?;
dense.bind_dense_resource(1, 1, 0)?;
// Stage weights from SSD/file into pinned RAM, then submit H2D asynchronously.
let report = runtime.stage_host_from_file(&host, 0, &file, 0, weight_len)?;
let transfer = runtime.submit_transfer(
    &stream,
    GpuTransferRequest::between(&host, 0, &owner, 0, weight_len),
)?;
let transfer_fence = stream.record_fence()?;
// Native compute waits for the transfer fence without a global sync.
dense.session().wait_for_fence(&transfer_fence)?;
let mut op = dense.matmul_bound_async(1, 1, &activation)?;
op.wait_timeout(std::time::Duration::from_secs(10))?;
let output = op.wait()?;                 // leases released after completion
let _ = transfer.wait()?;                // or wait_timeout
// Order an R12.0 transfer after native completion:
let mut op2 = dense.matmul_bound_async(1, 1, &activation)?;
op2.completion_fence().wait_on_stream(&stream)?;
// ... submit D2H transfer on `stream` ...
let out2 = op2.wait()?; // or op2.wait_timeout(Duration::from_secs(10))
let _ = GpuEventState::Complete;
```

Model-level fence example: `context.decode(&batch)?; let fence =
context.cuda_record_completion_fence(&runtime, device)?;
fence.wait_timeout(Duration::from_secs(10))?;` then read logits (which still
uses upstream's own synchronization path) or order R12.0 work after the fence
with `fence.wait_on_stream(&stream)?`.

**4. Lifecycle.** `GpuAsyncOperation`/`GpuAsyncTensor` own the completion fence,
operation leases, read/write leases and retained input/output tensors. On
`query`/`wait`/`wait_timeout` completion, leases and retentions are released so
`release_*`/`shutdown` can destroy deferred resources; until then release
reports `deferred=true` and `inflight_operations` stays nonzero. Dropping a
pending handle waits on its own completion fence before releasing retentions.
`GpuAsyncTensor::wait` consumes the handle and returns the output tensor.
Sessions/contexts remain single-threaded handles; `Context::Drop` still
synchronizes before freeing.

**5. Errors.** Validation failures before submission return typed errors
(`InvalidArgument`, `InvalidState`, `Unsupported`, `NotFound`, `StaleGeneration`,
`SizeMismatch`, ...), create no operation, and release any leases acquired
during submission. Missing patch-0012 procs or non-CUDA mappings return
`GpuError::Unsupported`. Multi-CUDA-backend model contexts return
`Unsupported`; backend CUDA failures return `GpuError::Cuda`. `wait_timeout`
returns `GpuError::NotReady` on timeout and leaves the operation pending; an
unrecorded event returns `InvalidState`. `cancel()` while pending returns
`GpuError::CancellationUnsupported` and leaves the operation pending; completed/
failed operations return their state. Host staging returns `InvalidArgument`
for bad ranges/foreign runtime, `NotHostAccessible` for device buffers, and
`GpuError::Io` for read/EOF errors with already-completed chunks retained. If
event recording fails after a kernel is queued, the backend is drained before
returning the error.

**6. Sync guarantees.** Patch 0012 makes explicit ordering only:
`GpuGgmlSession::wait_for_cuda_event`/`wait_for_fence` and
`Context::cuda_wait_for_event`/`cuda_wait_for_fence` make subsequent native
compute wait for the event; `record_cuda_event`/`record_completion_fence`
capture previously queued native compute; `GpuResourceFence::wait_on_stream`/
`GpuEvent::wait_on_stream` order an R12.0 stream after native completion. No
global `Backend::synchronize`/`llama_synchronize` is issued by these paths.
Streams/events are still independent (`shared_stream=false`,
`shared_event_or_fence=false`); event handles must be created on the same CUDA
primary context/device. `wait_timeout`/`query` observe the real CUevent state
after external recording. No overlap/scheduling guarantee is implied by
submission order; the future overlapped scheduling workstream owns that.

**7. Transfer/copy accounting.** Async dense/expert/paged-KV operations perform
zero payload copies (`copied_bytes=0`, paged `payload_copy_bytes=0`); metadata
transfer bytes for paged KV remain accounted in `metadata_transfer_bytes`.
Host staging writes through the R12.0 host buffer API so `host_write_bytes` and
chunk/byte counts are truthful. R12.0 transfer reports remain the source of
H2D/D2H/D2D byte/time accounting. Event/fence operations create R12.0 events
tracked by `events_created`/`events_destroyed`; runtime stats/leaks return to
zero after cleanup.

**8. Validated formats/placements.** RTX 3050: F32 contiguous rank-2 external
dense matrices (dense async), F32 immutable external routed expert slices
(`MUL_MAT_ID` async), F32 external-device paged KV blocks/attention (store/attn
async), single-CUDA-backend tiny-llama model context completion fence, and
file→pinned/pageable host staging. Placements remain R12.0
`HostPageable`/`HostPinned`/`DeviceLocal` and `NativeStreamingPlacement::
ExternalDevice` for streaming resources; no SSD/storage placement tier exists.

**9. Limitations.** No in-flight CUDA cancellation, no shared stream/event
adoption, no multi-CUDA-backend model event API, no overlapped scheduler or
general speedup claim (future roadmap work), no unified SSD/RAM/VRAM
transition or per-tier residency accounting (future roadmap work), no
cross-resource coordination beyond the existing shared registry/leases (future
roadmap work), no quantized async expert/paged-KV parity claim,
and no arbitrary-model full GPU async inference. The R13 benchmark's async
targeted-wait path was slower than synchronous in the measured run due to
event/polling overhead; R13 does not claim a performance win.

**10. RAMforge integration/validation criteria.** Integrate only through
`forge_core` public APIs. Use `stage_host_from_file` for file→host staging,
then R12.0 async transfers plus `GpuGgmlSession::wait_for_fence` before native
compute when data readiness must be ordered; use async variants when RAMforge
wants to overlap CPU-side work or order other streams, retain handles until
`wait`/`query` completion, and observe `GpuAsyncState`/`GpuResourceFence`
rather than assuming completion from submission. Treat
`CancellationUnsupported` as a hard contract, never retry by force-destroying
resources. Before RAMforge claims integration: (a) run
`cuda_async_cpu_contract` 3/3 and `cuda_async_real` 3/3 on the target GPU,
(b) run proof `status=ok` and verify `copied_bytes=0`/zero leaks, (c) validate
its own placement/policy does not rely on unsupported cancellation/shared
streams/multi-tier APIs, and (d) preserve truthful evidence for any overlap
claim (future overlapped scheduler work required for scheduling claims).
Evidence:
`docs/evidence/R13_CUDA_ASYNC_EXECUTION/` and
`docs/R13_CUDA_ASYNC_EXECUTION.md`.

### 2.6 R14 ownership extension handoff for RAMforge M3 (10 items)

**1. Capability.** Exact deferred-release completion for dense, expert and
paged-KV resources (standalone and model-level), native asynchronous CUDA D2D
copy between registered paged-KV blocks, atomic sequence fork sharing block
ownership, transactional COW write preparation (private copy + atomic mapping
publish), shared-block observation, and preserved R12/R13 behavior. Validated
on RTX 3050 with zero payload host staging and zero leaks.

**2. Exact public API** (all re-exported at `forge_core` root):

```rust
pub const NATIVE_STREAMING_RELEASE_COMPLETION_CONTRACT_VERSION: u32 = 1;
pub enum NativeStreamingReleaseState { Active, ReleaseRequested, Destroyed, Failed(String) }
pub struct NativeStreamingReleaseObservation {
    pub contract_version: u32, pub resource_id: u64, pub resource_generation: u64,
    pub state: NativeStreamingReleaseState, pub release_requested: bool,
    pub retired: bool, pub destroyed: bool, pub deferred: bool,
    pub outstanding_operations: u32, pub outstanding_read_leases: u32,
    pub outstanding_write_leases: u32, pub outstanding_retained_references: u32,
}
pub struct NativeStreamingReleaseCompletion { /* exact id/generation */ }
impl NativeStreamingReleaseCompletion {
    pub fn resource_id(&self) -> u64;
    pub fn resource_generation(&self) -> u64;
    pub fn query(&self) -> NativeStreamingReleaseObservation;
    pub fn observation(&self) -> NativeStreamingReleaseObservation;
    pub fn is_destroyed(&self) -> bool;
    pub fn wait_timeout(&self, timeout: Duration) -> Result<NativeStreamingReleaseObservation, GpuError>;
}

impl GpuDenseStreaming {
    pub fn release_dense_resource_with_completion(&mut self, id: u64, gen: u64)
        -> Result<(NativeStreamingReleaseOutcome, NativeStreamingReleaseCompletion), GpuError>;
    pub fn release_completion(&self, id: u64, gen: u64) -> Result<NativeStreamingReleaseCompletion, GpuError>;
}
impl GpuExpertStreaming { /* release_expert_resource_with_completion, release_completion */ }
impl GpuPagedKv {
    pub fn release_block_with_completion(&mut self, id: u64, gen: u64)
        -> Result<(NativeStreamingReleaseOutcome, NativeStreamingReleaseCompletion), GpuError>;
    pub fn release_completion(&self, id: u64, gen: u64) -> Result<NativeStreamingReleaseCompletion, GpuError>;
}
impl Context {
    pub fn gpu_paged_kv_release_block_with_completion(&mut self, id: u64, gen: u64)
        -> Result<(NativeStreamingReleaseOutcome, NativeStreamingReleaseCompletion), GpuError>;
    pub fn gpu_paged_kv_release_completion(&self, id: u64, gen: u64)
        -> Result<NativeStreamingReleaseCompletion, GpuError>;
    pub fn gpu_expert_release_buffer_with_completion(&mut self, id: u64, gen: u64)
        -> Result<(NativeStreamingReleaseOutcome, NativeStreamingReleaseCompletion), GpuError>;
    pub fn gpu_expert_release_completion(&self, id: u64, gen: u64)
        -> Result<NativeStreamingReleaseCompletion, GpuError>;
}

pub const CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION: u32 = 1;
pub const CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION: u32 = 1; // FC-PAGED-FORK-01, validated 2026-12-31
pub enum GpuPagedKvCopyState { Pending, Completed, Failed }
pub struct GpuPagedKvCopyObservation { /* source/dest resource+block id/gen, k/v/total bytes,
    async_d2d, k/v directions, host_staging_bytes */ }
pub struct GpuPagedKvCopyOperation { /* query, wait, wait_timeout, completion_fence,
    observation, transfer_reports */ }
pub struct GpuPagedKvCowDestination { pub source_block_id: u64,
    pub destination_resource_id: u64, pub destination_resource_generation: u64 }
impl GpuPagedKvCowDestination { pub const fn new(source_block_id: u64,
    destination_resource_id: u64, destination_resource_generation: u64) -> Self; }
pub struct GpuPagedKvCowReport { pub contract_version: u32, pub changed: bool,
    pub sequence: GpuPagedKvSequenceObservation,
    pub copied_blocks: Vec<GpuPagedKvCopyObservation>, pub bytes_copied: u64,
    pub host_staging_bytes: u64 }
impl GpuPagedKv {
    pub fn copy_block(&mut self, source_resource_id: u64, source_generation: u64,
        destination_resource_id: u64, destination_generation: u64,
        stream: &GpuStream) -> Result<GpuPagedKvCopyOperation, GpuError>;
    pub fn fork_sequence(&mut self, source_sequence: SeqId, destination_sequence: SeqId,
        destination_generation: u64, expected_destination_generation: u64)
        -> Result<GpuPagedKvSequenceObservation, GpuError>;
    pub fn cow_prepare_write(&mut self, sequence: SeqId, positions: &[i32],
        destinations: &[GpuPagedKvCowDestination], expected_sequence_generation: u64,
        stream: &GpuStream) -> Result<GpuPagedKvCowReport, GpuError>;
    pub fn shared_blocks(&self) -> Result<Vec<GpuPagedKvBlockObservation>, GpuError>;
}
impl GpuPagedKvBlockObservation {
    pub fn shared(&self) -> bool;
    pub fn mutable_private(&self) -> bool;
}
impl Context { /* gpu_paged_kv_copy_block, gpu_paged_kv_fork_sequence,
    gpu_paged_kv_cow_prepare_write, gpu_paged_kv_shared_blocks */ }
```

**3. Rust example (fork + transactional COW prep + private write):**

```rust
use forge_core::{GpuPagedKvCowDestination, GpuPagedKvCopyState, NativeStreamingReleaseState};
// ... register source blocks 10,20 and spare mutable blocks 30,40 ...
gpu.bind_sequence(0, 1, 0, &[10, 20], 3)?;
let fork = gpu.fork_sequence(0, 1, 1, 0)?;          // seq 1 shares [10,20]
assert_eq!(fork.block_ids, vec![10, 20]);
let shared = gpu.shared_blocks()?;                  // sequence_refs == 2
assert!(shared.iter().all(|b| b.shared()));

let report = gpu.cow_prepare_write(
    1, &[0],
    &[GpuPagedKvCowDestination::new(10, 1003, 1)], // block 10 -> spare resource 1003
    1, &transfer_stream,
)?;
assert!(report.changed);
assert_eq!(report.sequence.block_ids, vec![30, 20]);
assert_eq!(report.host_staging_bytes, 0);

gpu.store_layer(1, 0, &[0], &new_k, &new_v)?; // now private, no hidden copy
let noop = gpu.cow_prepare_write(1, &[0], &[], 2, &transfer_stream)?;
assert!(!noop.changed);

// Release completion:
let (outcome, completion) = gpu.release_block_with_completion(1002, 1)?;
let state = completion.query();
if state.state == NativeStreamingReleaseState::ReleaseRequested {
    let done = completion.wait_timeout(std::time::Duration::from_secs(5))?;
    assert!(done.destroyed);
}
```

**4. Lifecycle guarantees.** Fork shares blocks via exact per-sequence
retentions; each sequence has independent metadata and generation; releasing a
mapped block returns `Busy`; unbinding one forked sequence keeps block
retentions for others. COW destinations must be registered, mutable, unmapped
and unique; copies hold operation/read/write leases; mapping publish occurs
only after all D2D copies complete and generations validate; old retentions
drop only after commit. Release completion observes exact id/generation until
payload destruction; the completion token itself never retains the payload.

**5. Errors.** Stale generations return `StaleGeneration`; missing/mismatched
blocks return `NotFound`/`InvalidArgument`; mapped destinations return `Busy`;
immutable destinations return `Unsupported`; shared/immutable direct writes
return `Unsupported`; completion wait timeout returns `NotReady`; copy
submission/fence failure returns typed `GpuError` with no mapping published;
release completion `Failed(message)` maps to `GpuError::Internal` if recorded.

**6. Sync guarantees.** Copy uses `cuMemcpyDtoDAsync` on caller-supplied R12.0
`GpuStream`, records a `GpuResourceFence` after K/V submissions; wait/query is
targeted (no global device sync). To order native ggml attention/store after
copy, call `gpu.session().wait_for_fence(copy.completion_fence())` (or the
model context's CUDA event APIs) then `wait_timeout`/wait if desired. COW
prep waits its own targeted completion fences before native mapping commit.
No hidden global synchronization; no host staging in D2D copy/COW.

**7. Transfer/copy accounting.** D2D copy/COW uses R12.0 D2D transfers only:
`host_staging_bytes=0`, `GpuPagedKvCopyObservation::{k_direction,v_direction}
= DeviceToDevice`, `async_d2d=true`; runtime `d2d_bytes` increases by copied
block K+V bytes while `h2d_bytes`/`d2h_bytes`/`h2h_bytes` remain unchanged.
Streaming registry registry `copied_bytes` remains zero for native payload
path; paged metadata bytes remain tracked separately.

**8. Validated formats/placements.** RTX 3050 standalone and model-level
paged KV with F32 blocks in validation (F32 test payloads; F16 model-level
registration path), external R12.0 device-local K/V buffers registered through
the existing shared registry; no SSD/host placement. Copy/fork/COW operate on
any registered layout supported by R12.4 (F32/F16/BF16 K/V) with matching
layout geometry; actual D2D byte copy is dtype-agnostic.

**9. Limitations.** No new llama/ggml patch at the R14 baseline (FC-PAGED-FORK-01
adds patch 0015 for populated model-level fork; validated 2026-12-31); no state
for arbitrary raw CUDA pointers; no host-staged fallback; direct `copy_block`
destination must be unmapped/mutable; `cow_prepare_write` is a synchronous
transactional preparation call (targeted waits) and does not implement
scheduling/overlap or async commit; no CUDA fault injection; no concurrent
multi-thread scheduler (handles remain single-threaded); no claim of host-free
copy for anything other than registered device-local blocks. Generic
`Context::memory()` mutation while GPU paged-KV is active is now guarded and
native/mirror coherence validated by FC-PAGED-KV-B2 (validated 2026-12-31);
native expert group atomicity (B3) is implemented and validated by
FC-PAGED-KV-B3 (patch 0016, `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION =
1`; see [`NATIVE_EXPERT_GROUP_ATOMICITY.md`](NATIVE_EXPERT_GROUP_ATOMICITY.md));
copy/COW destination-byte rollback (D08) is implemented and validated by
FC-PAGED-KV-D08 (`CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1`,
pre-image staging + verified dirty-range restoration + `FailedRolledBack`;
see [`PAGED_KV_COW_BYTE_TRANSACTIONS.md`](PAGED_KV_COW_BYTE_TRANSACTIONS.md)).
D09 adds bounded per-session scratch reuse for those pre-images
(`CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION = 1`, read-only
`gpu_paged_kv_scratch_pool_observation` and cache-limit control; CPU/CUDA/RTX
3050 validated 2026-12-31; see
[`PAGED_KV_TRANSACTIONAL_SCRATCH.md`](PAGED_KV_TRANSACTIONAL_SCRATCH.md)).
D10 adds pressure-aware typed-OOM idle reclaim/single retry
(`CUDA_PAGED_KV_PRESSURE_RECLAMATION_CONTRACT_VERSION = 1`; CPU/CUDA workspace
validated 2026-12-31, no real allocator-OOM/VRAM performance claim; see
[`PAGED_KV_PRESSURE_RECLAMATION.md`](PAGED_KV_PRESSURE_RECLAMATION.md)).

**10. RAMforge M3 integration and validation criteria.** Use only public
`forge_core` APIs. Use `*_with_completion` + `NativeStreamingReleaseCompletion`
whenever M3 needs to wait/decide safe allocation reuse; never infer completion
from `deferred=true` or from a query before `Destroyed`. Use `fork_sequence` /
`gpu_paged_kv_fork_sequence` for shared prefixes (including populated
model-level sources after provider adoption of FC-PAGED-FORK-01; do not use the
legacy `Memory::copy_seq` workaround); use `cow_prepare_write` (with
caller-selected spare registered blocks) before writing shared/immutable
positions; use `shared_blocks` / block observation `shared()` for ownership
accounting; retain stream/fence handles for ordering. M3 must keep its own
policy/budgets outside forgeCORE. Acceptance: run new tests
(`cuda_deferred_release_real` 2/2, `cuda_paged_kv_ownership_real` 3/3 plus the
new FC-PAGED-FORK-01 populated-fork test on a separately adopted provider
revision) and existing R12/R13 regression suites on target GPU; verify zero
leaks and `host_staging_bytes=0`; exercise stale-generation,
mapped-destination, missing spare, fork rollback and release-while-pending
cases. Evidence: `docs/evidence/R14_PAGED_KV_OWNERSHIP/`,
`docs/R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md` and
`docs/evidence/FC_PAGED_FORK_01_2026-12-27/`.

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
   standard-attention llama/qwen2/qwen2moe/gptneox models, or the CPU
   R11.7/R11.8/R11.9 adapter for CPU paged execution (CPU paged-KV scope also
   includes gptneox). Allocate external R12.0 device blocks,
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
2. **Dynamic CUDA experts:** real CUDA `MUL_MAT_ID` consumes externally bound
   external expert slices; per-expert identity/layer/generation, shared immutable
   resources, in-flight leases, deferred release, consumption counters and
   numerical parity validated on real GPU. **R12.3 satisfies this at a
   quiescent model/context boundary for immutable F32 routed experts on the
   RTX 3050** (standalone direct/multi-expert tests/proof/benchmark and
   model-level real tiny-qwen2moe proof; 4/4 real tests including the
   release-counter-sync regression). Callback-scoped demand-time CUDA
   upload/binding during active decode, cancellation of in-flight CUDA expert
   work, quantized/F16/BF16 CUDA expert hardware parity and mutable expert
   resources are explicitly not provided/claimed by R12.3; callback-scoped CUDA
   demand execution requires a separate proposed forgeCORE contract.
3. **CUDA paged KV:** external device KV blocks and sequence block tables
   consumed by native CUDA attention (not an internal contiguous cache);
   ownership, prefix sharing/COW, truncation/replacement, read/write leases,
   per-block observations, generation validation, deferred release and parity
   validated on real GPU. **R12.4 satisfies this for external-device paged KV
   and native attention on standard-attention llama/qwen2/qwen2moe/gptneox
   with F32/F16/BF16 K/V** (standalone GQA/append/lifecycle and remap/corruption
   proof; tiny-qwen2moe and tiny-gptneox model parity; multi-sequence/COW/error
   coverage; real Qwen2.5-1.5B behavioral/remapping/corruption validation; 7/7
   CUDA paged-KV tests with `FORGE_PAGED_KV_MODEL` set).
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


## 7. R15/R15.1 safety handoff for RAMforge

R15 adds the additive `GPU_SAFETY_CONTRACT_VERSION = 1` contract
(`forge_core::gpu::safety`) and read-only `safety_observation`/`safety`
methods without changing existing R12–R14 healthy-path APIs, contract versions
or C layouts; no new native patch was added (series remains 12 patches / 29
files). R15.1 corrects R15 propagation, retention, public execution gating,
Context mutator gating, counter/observation, timestamp and quarantined-Drop
details under the same contract version and without public API expansion.
RAMforge remains pinned to `52dd15a`; adoption/integration of R15/R15.1 is a
separate RAMforge decision and is not claimed here. RAMforge must:

- check `process_safety_observation().restart_required` and scope safety
  observations; after `Quarantined`/`ProcessRestart`, stop GPU work in that
  scope and restart the process (or its dedicated GPU worker process);
- never expect wrapper Drop or shutdown to reclaim quarantined VRAM; Drop
  intentionally retains native ownership until process exit;
- never call unsafe CUDA reset/device reset APIs and never attempt same-process
  recovery;
- stop using a quarantined runtime/session/store/context/model; existing
  Context/Model methods and public Backend/Graph/Plan/Tensor/session execution
  paths refuse GPU execution and state mutation;
- keep CPU-only operations separate where RAMforge uses a CPU-only model; CPU
  model/context behavior remains usable after a GPU-only process latch;
- remember hardware fatal `CUDA_CHECK`/`GGML_ABORT` boundaries remain
  process-fatal and have no Rust observation; CPU/failpoint/child tests and
  normal-path RTX 3050 regressions are not hardware fault-containment evidence.
See `docs/R15_NATIVE_OPERATION_SAFETY.md`,
`docs/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md`,
`docs/evidence/R15_NATIVE_OPERATION_SAFETY/` and
`docs/evidence/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS/`.


## 8. NIGHT-DYNAMIC-EXPERT-2026-12-19 expert streaming clarifications

Historical audit clarifications at public `98dfd56` (no contract version change
and no new native patch at that campaign; native pin remained 12 patches / 29
files). Section 9 supersedes the "no fallback counter" and "no callback-scoped
CUDA" limitations for the new additive 2026-12-19 contract while preserving
these R11.8/R12.3 statements:

- **R11.8 callback contract is CPU-only and synchronous on the decode thread.**
  `StreamingExpertHandler::on_expert_demand` receives actual post-top-k
  `selected_experts`, sorted/deduplicated `unique_experts`, layer, token count,
  `n_expert_used` and execution generation after `ffn_moe_topk` and before
  routed `MUL_MAT_ID`; `on_expert_release` receives `Completed`/`Cancelled`
  after the routed output/abort. Handler reentrancy is rejected; callback
  mutations require the sole active/in-flight context; demand errors/panics
  roll back window resources and abort decode; release errors/panics still
  trigger trampoline cleanup.
- **Per-slot fallback applies to R11.8 and model-level R12.3.** Bound external
  resources consumed by native `MUL_MAT_ID` increment their own
  `consume_count` and report `copied_bytes = 0`; unbound selected expert slots
  use model-owned storage per expert/tensor, even if other slots are bound.
  For full external coverage, bind every selected `(routed tensor,
  unique_expert)` pair for the layer/tensor (all `n_expert` experts per tensor
  for model-level static coverage). There is no dedicated fallback counter;
  `consume_count > 0` proves bound-resource consumption, not full coverage.
- **R12.3 model-level consumption counters survive release.** The
  `gpu_expert_release_buffer*` paths synchronize native consumption counters
  into shared observations before native unregister, so callers that release
  before querying observations still see complete consumption metrics.
- **No callback-scoped CUDA demand-time execution in R12.3.** Model-level
  CUDA external expert registration/binding is allowed only at a quiescent
  model/context boundary; during active decode, binding/release/mutation is
  rejected as busy. Upload/binding based on per-decode expert demand and
  safe in-flight upload/rollback require a separate proposed contract; R12.3
  must not be presented as satisfying callback-scoped CUDA dynamic loading.
- **Validated scope remains F32 tiny-qwen2moe / standalone F32 slices on the
  RTX 3050.** Quantized, F16/BF16 CUDA expert execution parity and arbitrary
  model/architecture coverage are not established; metadata validation is not
  hardware validation. Manual validation remains `NOT TESTED`.


## 9. NIGHT-CUDA-DEMAND-STREAMING-2026-12-19 callback-scoped CUDA demand and fallback accounting

This additive contract is now published in the forgeCORE tree (public
revision/commit is reported in forgeCORE tracking issue #3 and Hub contract
registry after validation). RAMforge dependency pin
`52dd15a949915c27042aa3f603487ee4bf8dffba` is unchanged; no RAMforge file was
modified and no adoption/pin change is requested by this campaign. Native pin
remains `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`; ordered patch
series is now **13 patches / 29 changed files** with patch
`0013-expert-fallback-coverage-counters.patch`. Full contract/API reference:
[`CUDA_EXPERT_DEMAND_STREAMING.md`](CUDA_EXPERT_DEMAND_STREAMING.md).

### 9.1 Callback-scoped CUDA demand execution (available, F32 hardware-validated)

Public additions (root re-exports): `GpuExpertDemandHandler`,
`GpuExpertDemandExecution<'_>`, `GpuExpertUploadReport`,
`CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION = 1`; `Context::{set_gpu_expert_demand_handler,
clear_gpu_expert_demand_handler}`. Requires
`Context::gpu_expert_streaming_open(&runtime, device)` on a GPU-offloaded
model. Handler methods:

```rust
fn on_expert_demand(
    &mut self,
    execution: &mut GpuExpertDemandExecution<'_>,
    request: &ExpertDemandRequest,
) -> Result<u64, String>;
fn on_expert_release(
    &mut self,
    execution: &mut GpuExpertDemandExecution<'_>,
    request: &ExpertReleaseRequest,
) -> Result<(), String>;
```

Handle methods: `device`, `allocate_device_buffer(byte_len)`,
`upload_host_bytes(&GpuBuffer, offset, &[u8]) -> GpuExpertUploadReport`,
`register_expert_buffer(GpuBuffer, GpuExpertBufferDescriptor)`,
`bind_expert_group`, `unbind_expert_group`, `unbind_expert_buffer`,
`release_expert_buffer`, `release_expert_buffer_with_completion`,
`resource_observation`, `resources`, `state`, `bound_expert_ids`,
`fallback_observation`.

Guarantees and scope:

- Synchronous decode-thread callback after actual `ffn_moe_topk-<layer>`
  top-k completion and backend synchronization, before routed CUDA
  `MUL_MAT_ID`; release after `ffn_moe_out` or cancellation. Handle borrows the
  callback lifetime and cannot escape. Reentrant calls and non-sole-context
  mutations reject (`Busy`); stale binding/resource generations reject without
  mutation.
- `upload_host_bytes` validates nonempty/device/runtime/placement/offset/bounds,
  uses temporary pinned staging and one default-stream H2D transfer wait (no
  hidden global sync) and returns explicit uploaded/staging byte accounting;
  native execution still reports `copied_bytes = 0`. RAMforge must not call
  raw CUDA/llama FFI.
- Demand error/panic, release error/panic and cancellation roll back/retire
  callback-window resources (unbind then unregister); explicit unbind/release
  and release-with-completion are supported. Full RTX 3050 F32
  `tiny-qwen2moe` evidence: 4 windows, GPU parity `0`, CPU parity
  `0.000015847385`, mutating uploaded slices changes logits `0.04974506`, 27
  external consumptions across 28 resources incl. one replaced probe, stale
  generation/bounds rejection, failure/panic/release/sole-context rollback,
  explicit completion destruction and zero native/runtime residue.
- Not claimed: F16/BF16/quantized callback CUDA parity, async overlap or
  in-flight decode cancellation, multi-context callback mutation, arbitrary
  models, manual validation `NOT TESTED`.

### 9.2 Native fallback/coverage counters (available, CPU + RTX 3050 validated)

Public additions (root re-exports): `EXPERT_FALLBACK_CONTRACT_VERSION = 1`,
`ExpertFallbackObservation`, `ExpertFallbackTensorObservation`,
`Context::expert_fallback_observation`,
`StreamingExecution::fallback_observation`,
`GpuExpertDemandExecution::fallback_observation`. Fields report
`contract_version`, `total_routed_tensors`, `tracked_tensors`,
`bound_experts`, `total_experts`, `fallback_consumptions`, `fallback_bytes`
and per-tensor `tensor_name`, `layer`, `slice_bytes`, `bound_experts`,
`total_experts`, `fallback_consumptions`, `fallback_bytes`.

- Patch 0013 tracks all routed tensors on first expert stream registration.
  Actual CPU/CUDA `MUL_MAT_ID` model-storage fallback branches increment
  fallback counters only when a selected slot is not externally bound;
  externally bound slots increment only resource `consume_count` (never
  fallback). Counters are model-lifetime cumulative; `bound_experts` is current
  bound coverage. CUDA tracked tensors use the synchronized `MUL_MAT_ID` path
  so fallback is counted.
- RTX 3050 evidence: full callback binding produced fallback `0`; partial
  per-tensor bind produced `fallback_consumptions=13`, `fallback_bytes=6656`
  with external consumptions `2`; following no-bind decode left external
  consumptions at `2` while cumulative fallback rose to `25`, with exact
  per-tensor counts verified in release callbacks. CPU deterministic
  `streaming_execution` passed 12/12 with full-binding fallback `0` and
  partial-binding positive fallback/bytes, tracked `6` tensors/12 experts.
- Limitations: routed expert tensors only (not dense/non-routed shared
  experts), cumulative across contexts sharing the model; full F32
  `tiny-qwen2moe` hardware proof only.

### 9.3 RAMforge next steps (no pin change now)

1. Review [`CUDA_EXPERT_DEMAND_STREAMING.md`](CUDA_EXPERT_DEMAND_STREAMING.md)
   and forgeCORE tracking issue #3/RAMforge handoff issue #10; schedule a
   separate RAMforge adapter milestone using only safe `forge-core` APIs.
2. In that milestone, install a `GpuExpertDemandHandler`, keep policy/cache/
   budgets in RAMforge, allocate/upload/register/bind only actual selected
   `(tensor, expert)` slices via `GpuExpertDemandExecution`, observe
   `consume_count` + `fallback_observation`, and clean up in release/context
   drop.
3. Keep RAMforge pin `52dd15a` until RAMforge explicitly chooses to adopt the
   new public forgeCORE commit and revalidates its own integration; do not
   treat this campaign as pin adoption.
