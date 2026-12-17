# Unified native streaming execution (R11.8)

Status: **current reference** (R11.8, 2026-12-17). Native pin remains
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
- Paged KV preserves the validated R11.7 scope: CPU-only `llama`/`qwen2`
  standard-attention models, homogeneous geometry, F32/F16/BF16 external host
  blocks (equal K/V format in the safe Rust API), multi-sequence tables,
  shared-prefix/COW, partial blocks, truncation, generations and busy/release
  lifecycle. GPU/device KV, quantized KV and unsupported architectures remain
  explicit non-claims.

A single locally available model cannot exercise all three categories at once:
native paged-KV execution supports dense `llama`/`qwen2` models, while dynamic
expert demand requires a MoE model. This is an honest architecture scope
limitation, not a silent fallback. The contract/tests validate the
architecture-permitted combinations:

- **Real dense + real paged KV:** Qwen2.5-1.5B-Instruct Q4_0, layer matrix
  `blk.0.attn_q.weight` bound externally with external paged blocks, four
  flash/no-flash × F16/F32 cases, prompt/next logits max abs diff
  `0.000000000`;
- **Real dynamic experts:** DeepSeek-Coder-V2-Lite-Instruct Q4_K_M (MoE),
  selected routed slices dynamically registered/bound per layer in the demand
  callback and released in the release callback, prompt/next logits max abs
  diff `0.000000000`; zeroing the first MoE layer's external slices changed
  logits by `15.349809647`;
- **Combined expert + dense:** deterministic `tiny-dsv4.gguf` MoE fixture,
  parity `0.0` with both categories' native consume counters positive;
- **Combined dense + paged KV:** deterministic `tiny-llama.gguf` fixture plus
  the real Qwen2.5-1.5B validation above;
- **Paged KV alone:** R11.7 deterministic and real Qwen2.5-1.5B evidence
  remains valid and is preserved under `docs/evidence/R11_7_PAGED_KV/`.

## 2. Native architecture (patch 0007)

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
  store/attention behavior from R11.7 is unchanged.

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

## 5. Validation evidence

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

- CPU only. No GPU/CUDA/Vulkan/VRAM resource streaming, device paged KV or
  device expert tier. GPU placement requests fail with explicit unsupported or
  busy errors; no silent CPU fallback is claimed to satisfy a GPU request.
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
- Paged KV retains all R11.7 model/format/architecture constraints and does not
  support quantized KV, GPU/device KV or non-`llama`/`qwen2` attention
  families; expert streaming supports routed MoE tensors with the native
  `ffn_moe_topk`/`ffn_moe_out` boundary names, not arbitrary architectures.
- Combined all-three validation on one real model is not possible with the
  available validated model scope (paged-KV models are dense; domain expert
  model is MoE). No fabricated claim is made; deterministic combinations and
  separate real validations are reported honestly.
