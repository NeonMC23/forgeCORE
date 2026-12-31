# Unified native streaming execution (R11.8/R11.9)

Status: **current reference** (R11.8, extended by R11.9/R12.2/R12.3/R12.4 on 2026-12-17). Native pin remains
`v0.5.0` @ `7fe450e19305b828c199d602c23a8337aaa1f03b`; all native changes are
in the ordered patch series plus machine-readable manifest under `patches/`
(see [`NATIVE_BACKEND_MAINTENANCE.md`](NATIVE_BACKEND_MAINTENANCE.md)).

## 1. Verdict and scope

R11.8 adds one unified, CPU-native, generation- and lifecycle-validated
streaming execution contract for three categories of externally supplied host
resources consumed by native inference:

| Category | Native consumer | Registration/binding | Native evidence |
|---|---|---|---|
| **Expert slices** | CPU `MUL_MAT_ID` (including IQP/repack-slot paths) | Dynamic per layer inside the pre-layer actual-demand callback, or between steps when quiescent | Per-resource atomic `consume_count` > 0, `copied_bytes = 0`, zero active windows/resources after release |
| **Dense weights** | CPU generic/IQP `MUL_MAT` | Register/bind/unbind/replace only at a quiescent model/context boundary | Per-resource native `consume_count` > 0, zeroed external bytes change logits, valid external bytes match baseline, `copied_bytes = 0` |
| **Paged KV blocks** | R11.7 native paged attention/store | Existing R11.7 external-block/sequence-table APIs | Per-block native `read_count`/`write_count`, unified query totals, `copied_bytes = 0`, bitwise parity |

**Validated scope:**

- CPU placement only. Native placement with GPU-offloaded layers is rejected
  explicitly as unsupported; no GPU/CUDA/VRAM streaming, device transfer,
  asynchronous completion tokens or overlap/fence guarantees are implemented
  or claimed.
- R11.9 extends paged-KV eligibility (patch `0008`) to standard-attention
  `qwen2moe` models and adds the deterministic all-three
  `tiny-qwen2moe.gguf` fixture where dense external matrices, dynamic
  external routed experts and external paged KV are consumed together in one
  native context/session. Real dense+dynamic-experts is additionally validated
  on DeepSeek-Coder-V2-Lite. Details and matrix:
  [`R11_9_CPU_COMPLETION.md`](R11_9_CPU_COMPLETION.md).
- Dense external buffers are supported for CPU-placed, host-buffer-backed,
  contiguous, unrepacked (`tensor->extra == nullptr`), rank-2 model matrices
  named `blk.N.*.weight` or `output.weight`. `token_embd.weight` (consumed by
  `GET_ROWS`) and 1-D tensors such as normalization weights are explicitly
  rejected. Exact tensor byte size and 64-byte-compatible pointer alignment are
  validated before mutation. No hidden copy occurs in registration, binding or
  native execution (`copied_bytes` is zero).
- Expert external buffers are supported for CPU-placed, unrepacked, contiguous
  routed expert tensors (`*_exps`) with exact `nb[2]` slice bytes and an expert
  index in `0..n_expert`. Shared experts and non-routed tensors are rejected.
  The callback callback-scoped mutation path is authorized only for the sole
  active and in-flight context; other contexts/layouts return typed busy or
  layout errors atomically.
- R12.0 adds a shared provider-neutral GPU/device execution foundation in
  `forge_core::gpu` (real CUDA driver API via `forge-staging`, contract
  version 1) with runtime-minted buffers, streams/events/fences, transfers,
  leases and `GpuStreamingBinding` mapping `StreamingResourceKind` into the
  shared binding/observation infrastructure. It does **not** change this CPU
  streaming contract, did not add CUDA dense/expert/paged-KV kernels in
  R12.0 (R12.2/R12.3 later add external dense/expert consumption), and
  does not claim GPU model streaming; see
  [`R12_0_GPU_ARCHITECTURE.md`](R12_0_GPU_ARCHITECTURE.md).
- R12.1 adds the R12.0↔ggml backend integration boundary
  (`forge_core::gpu::backend`): PCI/ordinal device mapping, explicit
  buffer/stream/event ownership and non-import contract, owned ggml backend
  sessions and owner-API host-buffer↔F32-tensor bridges. It does not change
  this CPU streaming contract and does not claim CUDA dense/expert/paged-KV
  execution. R12.1.1 validated the clean pinned CUDA backend build/load and a
  real native ggml CUDA F32 matmul proof on the RTX 3050. See
  [`R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md`](R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md)
  and [`R12_1_1_CUDA_ENABLEMENT.md`](R12_1_1_CUDA_ENABLEMENT.md).
- R12.2 adds the shared native streaming resource substrate
  (`forge_core::native_streaming`) and the first real CUDA streaming path,
  `forge_core::GpuDenseStreaming`: R12.0 CUDA device allocations/views are
  registered as external dense F32 weight resources and consumed directly by
  native ggml CUDA `MUL_MAT` through patch 0009's non-owning
  `ggml_backend_cuda_buffer_from_device_ptr` wrapper (zero staging copy,
  pointer-identity proof, CPU parity, replacement/generation/leases/deferred
  release, observations and zero-leak cleanup on the RTX 3050). Supported CUDA
  dense scope is contiguous rank-2 F32 `blk.N.*.weight`/`output.weight` only;
  CUDA experts and CUDA paged KV were unsupported at R12.2 time. See
  [`R12_2_CUDA_DENSE_STREAMING.md`](R12_2_CUDA_DENSE_STREAMING.md) and the
  matrix in
  [`docs/evidence/R12_2_CUDA_DENSE_STREAMING/capability_matrix.json`](evidence/R12_2_CUDA_DENSE_STREAMING/capability_matrix.json).
- R12.3 adds CUDA dynamic expert streaming on the same shared
  `forge_core::native_streaming` registry: `GpuExpertStreaming` and
  model-level `Context::gpu_expert_*` register external immutable F32 routed
  expert slices, atomically bind/replace selected expert groups and execute
  native ggml CUDA `MUL_MAT_ID` directly over external pointers (patch 0010),
  with real RTX 3050 standalone and `tiny-qwen2moe` model proof. This does not
  change the CPU streaming contract; at R12.3 time CUDA paged KV/attention
  (R12.4) remained unsupported/not started (later added below). See
  [`R12_3_CUDA_EXPERT_STREAMING.md`](R12_3_CUDA_EXPERT_STREAMING.md) and
  [`docs/evidence/R12_3_CUDA_EXPERT_STREAMING/capability_matrix.json`](evidence/R12_3_CUDA_EXPERT_STREAMING/capability_matrix.json).
- R12.4 adds CUDA external-device paged KV and native attention on the same
  shared `forge_core::native_streaming` registry: standalone `GpuPagedKv` and
  model-level `Context::gpu_paged_kv_*` register external R12.0 CUDA device
  K/V blocks and bind sequence block tables, while patch 0011 metadata-only
  CUDA store/attention kernels read/write those external pages directly with
  GQA, causal masking, partial pages, F32/F16/BF16 and zero K/V payload
  staging copies. Real RTX 3050 validation covers prefill, decode, incremental
  page-boundary append, multi-sequence/COW/lifecycle, tiny-qwen2moe strict
  parity and Qwen2.5-1.5B behavioral/remapping/corruption proof. This does not
  change the CPU streaming contract. See
  [`R12_4_CUDA_PAGED_KV_ATTENTION.md`](R12_4_CUDA_PAGED_KV_ATTENTION.md) and
  [`docs/evidence/R12_4_CUDA_PAGED_KV_ATTENTION/capability_matrix.json`](evidence/R12_4_CUDA_PAGED_KV_ATTENTION/capability_matrix.json).
- Paged KV preserves the validated R11.7 CPU scope extended by R11.9: CPU-only
  `llama`/`qwen2`/`qwen2moe` standard-attention models, homogeneous geometry,
  F32/F16/BF16 external host blocks (equal K/V format in the safe Rust API),
  multi-sequence tables, shared-prefix/COW, partial blocks, truncation,
  generations and busy/release lifecycle. R12.4 adds the separate CUDA
  external-device paged-KV path; quantized KV, MLA and other unsupported
  architectures remain explicit non-claims on both paths.

R11.9 validates **all seven CPU resource combinations** deterministically on
`tiny-qwen2moe.gguf` (Qwen2MoE 2-layer fixture), including **all three
categories simultaneously** through genuine native `MUL_MAT`, `MUL_MAT_ID` and
paged-attention operations. Real-model evidence remains architecture-limited:

- **Real dense + real paged KV:** Qwen2.5-1.5B-Instruct Q4_0, layer matrix
  `blk.0.attn_q.weight` bound externally with external paged blocks, four
  flash/no-flash × F16/F32 cases, prompt/next logits max abs diff
  `0.000000000`;
- **Real dense + dynamic experts:** DeepSeek-Coder-V2-Lite-Instruct Q4_K_M,
  external dense layer matrix `blk.1.attn_q.weight` plus callback-scoped
  dynamic routed-expert slices, prompt/next logits max abs diff
  `0.000000000`, dense consume 2, expert consume 1290, 52 windows, copied 0;
  independent dense/expert zeroing changed logits by `1.831229687` /
  `15.349809647`;
- **Real dynamic experts only:** preserved R11.8 DeepSeek evidence, parity
  `0.000000000`, zeroed first MoE layer diff `15.349809647`;
- **Deterministic all-three / expert+dense / experts+paged / dense+paged:**
  `tiny-qwen2moe.gguf`, parity `0.000000000` across F32/no-flash, F16/flash
  and BF16/no-flash all-three cases; independent dense/expert/KV zeroing diffs
  `0.011239100` / `0.000008058` / `0.020414352`; zero copied bytes;
- **Paged KV alone:** R11.7 deterministic and real Qwen2.5-1.5B evidence
  remains valid under `docs/evidence/R11_7_PAGED_KV/`.

No local real model supports all three categories at once: the only local MoE
LLM (DeepSeek-Coder-V2-Lite) uses MLA (`kv_lora_rank=512`), which native
paged-KV execution rejects explicitly; model downloading is out of scope. The
deterministic Qwen2MoE fixture is not represented as a real-model validation.

## 2. Native architecture (patch 0007 + R11.9 patch 0008)

`patches/0007-streaming-execution-resources.patch` adds to the pinned native
checkout:

### 2.1 Model-scoped external resource registry

`llama_model::impl` owns a map of streaming resources keyed by nonzero
`resource_id`. Each `llama_stream_resource_state` records:

- `resource_id`, `generation`, `kind` (`EXPERT` or `DENSE`),
  `tensor_name`, resolved `layer` and `expert`, and the resolved `ggml_tensor*`;
- stable external pointer and exact `bytes`, atomic `consume_count`, `bound`
  state and per-binding `binding_generation`;
- one `ggml_expert_data { data, consume_counter }` slot used for dense
  `MUL_MAT` override.

The model also owns separate bindings maps for dense tensors and
`(tensor, expert)` pairs, plus generation counters and retired consume totals
so observations remain truthful after unregister. Resources are model-scoped
and the Rust model store owns the aligned host allocations for as long as the
resource is registered; dropping a context while a resource remains bound is
safe and leaves the model-level binding active (subsequent contexts can observe
and consume it; explicit unbind/unregister retires it).

### 2.2 Native consumer override

- **Dense `MUL_MAT`:** the patched CPU `ggml_compute_forward_mul_mat` and
  `ggml_compute_forward_mul_mat_one_chunk` use the override pointer from
  `src0->expert_data[0].data` (when non-null) for the generic vector-dot path
  and both llamafile dispatch paths; the IQP `MUL_MAT` path reads the same slot.
  The slot's atomic `consume_counter` is incremented once per node invocation
  by worker 0. No tensor copy, repack or allocation occurs in the kernel.
- **Expert `MUL_MAT_ID`:** existing CPU `MUL_MAT_ID` slot tables
  (`expert_data[cur_a]`) are populated per `(tensor, expert)` binding; expert
  IQP and repack-slot paths use the bound pointer and increment the per-slice
  counter. Only the actual selected experts are bound by callers; no full-set
  copy is required. The R11.4 legacy copy-slab APIs are preserved separately
  and binding conflict is checked in both directions.
- **Paged KV:** `llama_kv_cache` adds per-block atomic read/write counters and
  exposes them through the unified resource query; direct external-block
  store/attention behavior from R11.7 is unchanged. R11.9 patch `0008` extends
  the paged-KV architecture gate in `src/llama-model.cpp` and
  `src/llama-kv-cache.cpp` to `LLM_ARCH_QWEN2MOE` while retaining all
  standard-attention, homogeneity, CPU-placement and F32/F16/BF16 checks.

### 2.3 Validation and synchronization gate

`llama_context::mutate_stream_resource` is the native FFI enforcement point:

- Dense mutations require quiescence: no in-flight execution on this context,
  `model.inflight_contexts() == 0`, and acquisition of the model's exclusive
  execution gate (non-blocking; otherwise `LLAMA_STREAM_BUSY`).
- Expert mutations are allowed at the same quiescent boundary, **or** while
  inside a native expert demand/release callback (`expert_in_callback`) when
  this context is the sole active and sole in-flight context. All other busy,
  cross-context or non-callback attempts return `LLAMA_STREAM_BUSY` without
  changing bindings/resources.
- Paged-KV mutations keep the R11.7 busy/in-flight and referenced-block rules.

Native validation rejects before mutation: null/invalid descriptors, wrong
kinds, read-write/write access requests, unsupported GPU placement, unknown
tensor names, non-routed expert tensors, wrong rank/layout, repacked tensors,
out-of-range experts, size mismatches, duplicate resource ids, stale resource
or binding generations, unbinding an unbound resource and unregistering a
bound resource. Bind map updates are ordered so C++ allocation failure cannot
leave a partially published slot/tensor pointer.

### 2.4 Native C ABI (contract version 1)

`llama_streaming_contract_version() == 1`; declarations live in
`include/llama.h`:

- `llama_stream_resource_kind` (`NONE=0`, `EXPERT=1`, `DENSE=2`, `PAGED_KV=3`),
  `llama_stream_resource_access` (`READ=1`, `WRITE=2`), `llama_stream_placement`
  (`MODEL_STORAGE=0`, `EXTERNAL_HOST=1`) and `llama_stream_status`
  (`OK=0`, `INVALID_ARGUMENT=-1`, `UNSUPPORTED=-2`, `BUSY=-3`,
  `STALE_GENERATION=-4`, `DUPLICATE=-5`, `NOT_FOUND=-6`, `SIZE_MISMATCH=-7`,
  `UNSUPPORTED_LAYOUT=-8`, `ALLOCATION_FAILED=-9`, `NOT_BOUND=-10`,
  `CONFLICT=-11`).
- Structs `llama_stream_resource_desc`, `llama_stream_resource_ref`,
  `llama_stream_bind_result`, `llama_stream_resource_info` and
  `llama_streaming_state`.
- Functions `llama_context_stream_register_resource`,
  `llama_context_stream_unregister_resource`,
  `llama_context_stream_bind_resource`,
  `llama_context_stream_unbind_resource`,
  `llama_context_streaming_resource_count`,
  `llama_context_streaming_resource_info` and
  `llama_context_streaming_state`.

`forge-sys` mirrors every struct/constant and verifies layouts/values against
the actual patched headers via its generated C ABI probe.

## 3. Safe Rust API (`forge_core::streaming` and `Context`)

Contract version constant: `STREAMING_CONTRACT_VERSION = 1`.

### 3.1 Host buffers and descriptors

- `StreamingHostBuffer`: owned 64-byte-aligned host allocation
  (`ALIGNMENT = 64`, `zeroed(len)`, `from_bytes(&[u8])`, `as_slice`,
  `as_mut_slice`, `len`, `is_empty`, `alignment`). `Clone` allocates a new
  aligned allocation and copies content; equality compares bytes. Once moved
  into a registered resource, the allocation address is stable for the
  registered lifetime.
- `StreamingResourceKind::{Expert, Dense, PagedKv}`;
  `StreamingPlacement::{ModelStorage, ExternalHost}`.
- `StreamingResourceObservation` reports `kind`, `resource_id`,
  `resource_generation`, `binding_generation`, `tensor_name`, `expert`,
  `layer`, `byte_size`, `consume_count`, `read_count`, `write_count`,
  `copied_bytes`, `bound`, `immutable`, `placement`, `ref_count`.
- `StreamingBindOutcome` reports `binding_generation`, `bound_count`,
  `replaced_count`, `removed_count`, `copied_bytes`, `released_bytes`.
- `StreamingExecutionState` reports `contract_version`, `context_id`,
  `execution_generation`, `model_binding_generation`, `inflight`,
  `synchronized`, `active_windows`, registered/bound expert/dense counts,
  paged registered blocks/active sequences, total expert/dense native
  consumptions, paged block reads/token writes, last table generation and
  `total_copy_bytes`.
- `StreamingError` is a typed error enum with `InvalidArgument`, `Unsupported`,
  `Busy`, `StaleGeneration`, `Duplicate`, `NotFound`, `SizeMismatch`,
  `UnsupportedLayout`, `Allocation`, `NotBound`, `Conflict` and `Native
  { operation, status }`. It implements `Display`, `Error` and `From` into the
  crate `Error` with stable domain prefixes (`invalid: `, `unsupported: `,
  `context error: `, `backend error: `).

### 3.2 Context methods

```rust
impl Context {
    pub fn streaming_register_resource(
        &mut self,
        kind: StreamingResourceKind,
        resource_id: u64,
        generation: u64,
        tensor_name: &str,
        expert: Option<u32>,
        buffer: StreamingHostBuffer,
    ) -> Result<StreamingResourceObservation, StreamingError>;
    pub fn streaming_register_dense_buffer(...);
    pub fn streaming_register_expert_buffer(...);
    pub fn streaming_bind_resource(...);
    pub fn streaming_bind_dense_buffer(...);
    pub fn streaming_bind_expert_resource(...);
    pub fn streaming_unbind_resource(
        &mut self,
        kind: StreamingResourceKind,
        resource_id: u64,
        resource_generation: u64,
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, StreamingError>;
    pub fn streaming_unregister_resource(...);
    pub fn streaming_resources(
        &self,
        kind: Option<StreamingResourceKind>,
    ) -> Result<Vec<StreamingResourceObservation>, StreamingError>;
    pub fn streaming_state(&self) -> Result<StreamingExecutionState, StreamingError>;
    pub fn streaming_resource_bytes(&self, resource_id: u64)
        -> Result<Vec<u8>, StreamingError>;
    pub fn set_streaming_expert_demand_handler(
        &mut self,
        handler: Box<dyn StreamingExpertHandler>,
    ) -> Result<(), StreamingError>;
    pub fn clear_streaming_expert_demand_handler(&mut self)
        -> Result<(), StreamingError>;
}
```

`streaming_resource_bytes` is a diagnostic copy-out of the model-owned
registered buffer (not a native execution copy). `streaming_resources(None)`
enumerates model expert resources, then dense resources, then paged KV blocks
(sorted by block id); `Some(kind)` filters one category. `streaming_state`
combines native model weight counters with the paged-KV cache state.

Binding replacement: binding a different registered resource against the same
dense tensor (or same `(tensor, expert)` expert pair) marks the previous
resource unbound and increments `model_binding_generation`; the caller may
supply `expected_binding_generation` (0 accepts current) to reject stale
handles. Unbind requires a bound resource; unregister requires an unbound
resource and releases its bytes only after native succeeds. Double release
returns `NotFound`; stale generations return `StaleGeneration`; bound
unregister returns `Busy`; duplicate ids return `Duplicate`.

### 3.3 Dynamic expert callback session

`StreamingExpertHandler` is the callback-aware counterpart to the preserved
classic `ExpertDemandHandler`:

```rust
pub trait StreamingExpertHandler {
    fn on_expert_demand(
        &mut self,
        execution: &mut StreamingExecution<'_>,
        request: &ExpertDemandRequest,
    ) -> Result<u64, String>;

    fn on_expert_release(
        &mut self,
        execution: &mut StreamingExecution<'_>,
        request: &ExpertReleaseRequest,
    ) -> Result<(), String>;
}
```

`StreamingExecution<'a>` is a callback-scoped handle that does not borrow
`Context`; it exposes `register_expert_buffer`, `bind_expert_resource`,
`unbind_resource`, `unregister_resource`, `state` and `resources`. Typical
handler flow:

1. `on_expert_demand` receives the actual post-top-k `unique_experts`, layer,
   token count and execution generation. For each selected expert/tensor pair,
   the upper layer supplies/loads exact bytes into a `StreamingHostBuffer`,
   calls `register_expert_buffer(id, generation, name, expert, buffer)` and
   `bind_expert_resource(id, generation, 0)`.
2. Native `MUL_MAT_ID` consumes the bound external pointer directly and
   increments the per-resource counter; the callback returns its window id.
3. `on_expert_release` receives `Completed` or `Cancelled` after the routed
   output completion or abort/cancel. It can inspect observations/consume
   counts and explicitly unbind/unregister resources.

The Rust callback trampoline keeps callback safety independent of handler
cleanup: it records resources registered during demand. If demand returns an
error or panics, it automatically unbinds and unregisters those resources
newest-first before returning the native callback error. For a successful
demand, the resource list is retained by the observer for that window; after
`on_expert_release` returns (whether success, error or panic), any resources
still registered for that window are automatically unbound/unregistered.
Panics are contained at the FFI boundary and never unwind into C++. The
classic `ExpertDemandHandler` API remains available and mutually exclusive
with the streaming handler on a context; installing a streaming handler
requires CPU model placement and clearing it while busy returns `Busy`.
Existing R11.4 behavior and tests are unchanged.

## 4. Observations and counters (truthfulness)

- **Dense/expert** `consume_count` is incremented by the native CPU kernel
  when it actually runs using the external pointer (worker 0, per node
  invocation). `copied_bytes` is always 0 for streaming resources; registration
  stores the descriptor pointer only. `read_count == consume_count` for weight
  resources; `write_count == 0`.
- **Paged KV** per-block `read_count` counts native paged-attention cell-head
  row reads issued from that block; `write_count` counts K/V token stores into
  that block across layers/tokens; `consume_count == read_count`. The sum of
  per-block reads equals `StreamingExecutionState::paged_block_reads`, and the
  sum of per-block writes equals `paged_token_writes` (verified in tests).
  `binding_generation` reflects the last paged table generation; `ref_count`
  is the number of sequence tables referencing the block.
- `StreamingExecutionState::total_copy_bytes` is zero on validated external
  paths; totals include retired resources unregistered during the model
  lifetime so counters do not silently disappear.
- Observations identify backend placement as `ExternalHost` and retain tensor
  name/expert/layer identity plus resource and binding generations. They report
  actual native consumption, never registration alone.
- **Coverage limit (per-slot fallback):** `consume_count > 0` proves that the
  bound external resource was used by native `MUL_MAT_ID`; it does not prove
  that every selected expert of the layer came from external storage. Native CPU
  `MUL_MAT_ID` uses model-owned storage for any selected expert/tensor slot that
  is not bound, even when other slots in the same layer/tensor are externally
  bound. A handler that requires complete external coverage must verify/bind
  all selected `(tensor_name, unique_expert)` pairs for the layer before
  returning from `on_expert_demand`. Partial binding can be used intentionally
  for hybrid external/model-storage placement. Callback failures/panics abort
  and roll back window resources, while omitted bindings simply fall back per
  slot. Model-level CUDA expert groups behave analogously; standalone
  `GpuExpertStreaming::mul_mat_id_selected*` rejects unbound selected experts
  before native execution. The additive 2026-12-19 fallback contract
  (`EXPERT_FALLBACK_CONTRACT_VERSION = 1`, native patch 0013) exposes actual
  per-tensor model-storage `fallback_consumptions`/`fallback_bytes` via
  `Context::expert_fallback_observation()` and
  `StreamingExecution::fallback_observation()`/`GpuExpertDemandExecution::fallback_observation()`;
  counters increment only on actual CPU/CUDA `MUL_MAT_ID` fallback branches and
  never for externally bound consumption. See
  [`CUDA_EXPERT_DEMAND_STREAMING.md`](CUDA_EXPERT_DEMAND_STREAMING.md).

## 5. Validation evidence

R11.9 matrix/lifecycle/real evidence is documented in
[`R11_9_CPU_COMPLETION.md`](R11_9_CPU_COMPLETION.md) with JSON under
`docs/evidence/R11_9_CPU_COMPLETION/`. R11.8 baseline coverage:

Commands and machine-readable evidence are in
[`VERIFICATION.md`](VERIFICATION.md) and
[`evidence/R11_8_STREAMING_EXECUTION/`](evidence/R11_8_STREAMING_EXECUTION/):

- `streaming_execution` (10 deterministic tests on committed fixtures):
  dense external layer-buffer parity/consume/corruption/replacement/validation
  and model-owned lifetime across context drop; dynamic expert callback
  registration/binding/consume/parity/corruption/replacement and recursive
  release; partial demand failure rollback; panic containment/rollback; auto
  release cleanup; expert+dense combined; dense+paged combined; lifecycle
  generations/stale/busy/duplicate/unregister/double-release; host-buffer
  alignment/clone/error mapping.
- `paged_kv_execution` (9), `paged_kv` (8), `expert_boundary` (8),
  `expert_boundary_cancel` (1), `expert_boundary_ffi_safety` (1),
  `public_api_contract` (6, including streaming export/version checks) remain
  green.
- `streaming_native_bench` emits reproducible JSON benchmarks for dense,
  expert, paged-KV, combined dense+paged and lifecycle operations; stored at
  `docs/evidence/R11_8_STREAMING_EXECUTION/streaming_native_benchmark.json`.
- Opt-in real-model tests:
  `streaming_native_real` (Qwen2.5-1.5B-Instruct Q4_0: dense-only parity
  `0.0`, dense corruption diff `2.740715981`, combined dense+paged parity
  `0.0` in four flash/format cases, zero copied bytes) and
  `streaming_expert_native_real` (DeepSeek-Coder-V2-Lite Q4_K_M: prompt/next
  parity `0.0`, 52 windows, 1290 native expert consumptions, zero copied bytes,
  corrupted first MoE layer diff `15.349809647`). R11.7
  `paged_kv_native_real` Qwen evidence remains preserved.

## 6. Explicit limitations and non-claims

- This streaming contract is CPU only. R12.0 provides a separate
  provider-neutral GPU/device execution foundation (`forge_core::gpu`) with
  real CUDA driver validation, but no GPU/CUDA/Vulkan/VRAM model streaming,
  CUDA kernels, device paged KV or device expert tier. GPU placement requests
  fail with explicit unsupported or busy errors; no silent CPU fallback is
  claimed to satisfy a GPU request.
- No asynchronous completion/event/fence API, overlap, prefetch, eviction or
  global memory manager. `synchronize()` and the existing context lifetime
  boundary define quiescence; between-operation replacement is synchronous.
- No hidden copies are performed by native execution, but callers are
  responsible for getting their bytes into a `StreamingHostBuffer` (or the
  equivalent native descriptor) and for keeping the buffer valid while
  registered. The model-owned store keeps it valid until native unregister or
  model drop.
- Dense validation is intentionally narrow (CPU, unrepacked, host-buffer-backed,
  contiguous, rank-2 `blk.N.*.weight`/`output.weight`, exact size/alignment).
  Repacked/quantized-transformed layouts, embeddings/`GET_ROWS` and 1-D tensors
  reject with `UnsupportedLayout`; they are not silently converted.
- The R11.7 CPU paged-KV contract retains all model/format/architecture
  constraints and does not support quantized KV, MLA or non-`llama`/`qwen2`/
  `qwen2moe`/`gptneox` attention families; R12.4 adds a separate CUDA external-device
  paged-KV path with its own scope/non-claims (F32/F16/BF16 only, standard
  llama/qwen2/qwen2moe/gptneox, no quantized KV/MLA/SWA/PLE/multi-position/mixed
  placement/async/speedup). Expert streaming supports routed MoE tensors with
  the native `ffn_moe_topk`/`ffn_moe_out` boundary names, not arbitrary
  architectures.
- Combined all-three is validated deterministically on `tiny-qwen2moe.gguf`
  (R11.9) and all real feasible combinations are validated on Qwen2.5-1.5B
  (dense+paged) and DeepSeek-Coder-V2-Lite (dense+experts); real all-three is
  blocked by the absence of a local standard-attention MoE model / MLA paged
  limitation. No fabricated real-model claim is made.
