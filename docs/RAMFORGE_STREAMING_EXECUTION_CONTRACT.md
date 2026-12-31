# RAMforge streaming execution integration contract (read-only for RAMforge)

Status: **current contract** (R11.8, extended by R11.9/R12.0/R12.1/R12.2/R12.3/R12.4/R13/R14/R15/R15.1 and the 2026-12-19 callback-scoped CUDA demand/fallback extension). This
document defines the provider-neutral adapter boundary RAMforge may consume
for unified CPU native streaming execution. No RAMforge file was modified
while producing R11.8/R11.9/R12.0/R12.1;
RAMforge owns budgets, placement/eviction/scheduling policy, async demand
planning and cache managers. ForgeCORE owns validation, native lifetime and
synchronization gates, direct host-buffer consumption and truthful
observations. Implementation details: [`STREAMING_EXECUTION.md`](STREAMING_EXECUTION.md).

## 0. R12.0 device foundation status (read-only note)

R12.0 adds a provider-neutral safe GPU/device execution foundation
`forge_core::gpu` (real CUDA driver API via `forge-staging`, contract version
1) with runtime-minted buffers, external host registration, device views,
streams/events/fences, transfers, explicit leases and `GpuStreamingBinding`
(for `StreamingResourceKind::{Dense, Expert, PagedKv}` plus `Staging`). It does
not change the R11.8/R11.9 CPU streaming API or CPU behavior and does not
claim GPU model execution, CUDA dense/expert/paged-KV kernels or a GPU
streaming adapter. RAMforge remains the policy owner if a future device
adapter uses this foundation. Evidence and validation:
[`R12_0_GPU_ARCHITECTURE.md`](R12_0_GPU_ARCHITECTURE.md) and
`docs/evidence/R12_0_GPU_FOUNDATION/`. No RAMforge file was modified.

## 0b. R12.1 backend integration note (read-only)

R12.1 adds `forge_core::gpu::backend` explicit R12.0↔ggml device mapping,
resource ownership/interoperability facts (separate buffers; no external
device-pointer/host-pointer import in pinned CUDA; no shared stream/event;
owner-API copy bridge) and owned `GpuGgmlSession`s. It leaves this CPU streaming
adapter contract API unchanged and does not claim GPU dense/expert/paged-KV
streaming execution. R12.1.1 validated the pinned CUDA backend build/load and a
real native ggml CUDA F32 matmul proof; no GPU streaming adapter is claimed.
See [`R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md`](R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md)
and [`R12_1_1_CUDA_ENABLEMENT.md`](R12_1_1_CUDA_ENABLEMENT.md).

## 0c. R12.2 CUDA dense streaming note (read-only)

R12.2 adds `forge_core::GpuDenseStreaming` + shared
`forge_core::native_streaming` resource lifecycle and native patch 0009
(`ggml_backend_cuda_buffer_from_device_ptr`). RAMforge may use the new CUDA
dense path now for contiguous rank-2 F32 `blk.N.*.weight`/`output.weight`
matrices backed by R12.0 CUDA device allocations/views: registration, binding,
replacement, generation validation, shared-read leases, operation leases,
direct native `MUL_MAT` consumption with zero staging copy, consumption
observations and deferred release are validated on the RTX 3050 with CPU
parity. At R12.2 time CUDA experts (R12.3) and CUDA paged KV (R12.4) remained
unsupported; R12.3 later adds external CUDA experts (section 0d) and R12.4
later adds CUDA paged KV/attention (section 0e). CPU R11.8/R11.9 contracts are
unchanged. Follow
[`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md)
and [`R12_2_CUDA_DENSE_STREAMING.md`](R12_2_CUDA_DENSE_STREAMING.md).

## 0d. R12.3 CUDA dynamic expert streaming note (read-only)

R12.3 adds `forge_core::GpuExpertStreaming` plus model-level
`Context::gpu_expert_*` for externally managed immutable routed CUDA expert
slices (`blk.<layer>.*_exps.weight`) on R12.0 device buffers/views, using the
same shared `native_streaming` resource lifecycle. Selected expert groups are
atomically bound/replaced with generation validation and consumed directly by
native ggml CUDA `MUL_MAT_ID` through patch 0010's external expert pointer
table/`expert_data` fallback; no staging copy or CPU fallback is used. RTX
3050 validation includes standalone direct consumption and real
`tiny-qwen2moe` model decode (GPU parity `0`, CPU parity `0.000015847385`,
in-place external overwrite logit change `0.04974506`). At R12.3 time CUDA
paged KV/attention (R12.4) remained unsupported (later added in section 0e);
CPU R11.8/R11.9 contracts are unchanged. Follow
[`R12_3_CUDA_EXPERT_STREAMING.md`](R12_3_CUDA_EXPERT_STREAMING.md) and
[`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md).

## 0e. R12.4 CUDA paged KV and native attention note (read-only)

R12.4 adds `forge_core::GpuPagedKv` plus model-level
`Context::gpu_paged_kv_*` for externally managed CUDA device K/V blocks on
R12.0 device allocations/views, using the same shared `native_streaming`
resource lifecycle. External blocks are registered with exact geometry/128-byte
alignment, sequence block tables are bound/replaced with generation validation,
and metadata-only native CUDA store/attention kernels read/write the external
pages directly through the block table (GQA, causal mask, partial pages,
F32/F16/BF16, zero K/V payload staging copies) with patch 0011. RTX 3050
validation covers standalone F32/F16/BF16 GQA parity/append/lifecycle and
remap/corruption proof, real tiny-qwen2moe F32/F16/BF16 model
prefill/decode/append and multi-sequence/COW/error coverage, and Qwen2.5-1.5B
Q4_0 behavioral/remapping/corruption validation (exact `0.0` remapped logits).
Supported model-level scope is CUDA-offloaded standard-attention
llama/qwen2/qwen2moe/gptneox with equal F32/F16/BF16 K/V dtype; quantized KV,
MLA/SWA/PLE/multi-position, mixed CPU/CUDA placement, strict Qwen2.5 Q4_0
logit parity and async completion/cancellation are not claimed. CPU
R11.8/R11.9 contracts are unchanged. Follow
[`R12_4_CUDA_PAGED_KV_ATTENTION.md`](R12_4_CUDA_PAGED_KV_ATTENTION.md) and
[`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md).

## 0f. Callback-scoped CUDA expert demand and native fallback accounting (2026-12-19)

The NIGHT-CUDA-DEMAND-STREAMING-2026-12-19 additive contract provides the
heretofore missing callback-scoped CUDA demand path and explicit fallback
accounting without changing R11.8/R12.3/R13/R14/R15 contract versions or the
RAMforge pin:

- `GpuExpertDemandHandler` + `GpuExpertDemandExecution<'_>` supplied through
  `Context::set_gpu_expert_demand_handler`/`clear_gpu_expert_demand_handler`
  (requires `gpu_expert_streaming_open`). Demand runs synchronously on the
  decode thread after actual top-k and before routed CUDA `MUL_MAT_ID`; release
  runs after routed output or cancellation. The handle cannot escape the
  callback and supports `allocate_device_buffer`, synchronous targeted
  `upload_host_bytes` (temporary pinned staging + one default-stream H2D wait,
  no hidden global synchronization; explicit bytes in `GpuExpertUploadReport`),
  `register_expert_buffer`, atomic `bind_expert_group`/`unbind_expert_group`/
  `unbind_expert_buffer`, `release_expert_buffer[_with_completion]`,
  resource/state observations, and `fallback_observation`.
- `CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION = 1`. Native CUDA execution
  still consumes external pointers directly (`copied_bytes = 0`, per-resource
  `consume_count > 0`) while the upload report accounts for explicit host
  staging/transfer bytes separately. Demand errors/panics and release
  errors/panics roll back/retire window resources; stale resource/binding
  generations, invalid upload bounds and non-sole-context mutations reject.
- `EXPERT_FALLBACK_CONTRACT_VERSION = 1`: `Context::expert_fallback_observation`,
  `StreamingExecution::fallback_observation` and
  `GpuExpertDemandExecution::fallback_observation` return
  `ExpertFallbackObservation`/`ExpertFallbackTensorObservation` with per-tensor
  actual model-storage `fallback_consumptions`/`fallback_bytes` and current
  `bound_experts`/`total_experts`, plus model totals and `tracked_tensors`.
  Native patch `0013-expert-fallback-coverage-counters.patch` increments
  fallback counters only on actual CPU/CUDA `MUL_MAT_ID` model-storage fallback
  branches; externally bound slots increment only their resource
  `consume_count`. Tracking tables are created for all routed tensors when the
  first expert stream resource registers and persist for model lifetime; CUDA
  tracked tensors use the synchronized `MUL_MAT_ID` loop so fallback is
  actually counted. Native series is now **13 patches / 29 changed files** over
  the same `v0.5.0` pin.
- The new contract is documented in
  [`CUDA_EXPERT_DEMAND_STREAMING.md`](CUDA_EXPERT_DEMAND_STREAMING.md) with
  RTX 3050 F32 `tiny-qwen2moe` evidence in
  `docs/evidence/NIGHT_CUDA_DEMAND_STREAMING_2026-12-19/`. RAMforge pin
  `52dd15a` is unchanged and adoption is a separate RAMforge decision.

## 1. Ownership split

- **RAMforge owns:** memory budgets, which experts/layers/tensors to stream,
  loading/prefetch scheduling and asynchronous demand planning, cache/eviction
  policy, paged block allocation/reuse/COW policy, sequence scheduling,
  diagnostics presentation and deciding when host buffers can be released.
- **forgeCORE owns:** safe Rust handles (`StreamingHostBuffer`,
  `StreamingExecution`, resource types), validation of model/tensor/expert/KV
  identity and layout, the model-owned aligned buffer lifetime, native
  registration/binding/generation enforcement, callback-scoped expert
  authorization, native busy/quiescence enforcement, direct native CPU
  consumption and unified resource/state observations.
- **Pinned llama.cpp/ggml (patched series through patch 0013):** performs CPU
  `MUL_MAT` over external dense host pointers, CPU `MUL_MAT_ID` over bound
  routed-expert slots, R11.7 direct paged attention over external host K/V
  blocks, R12.3 external CUDA expert `MUL_MAT_ID`, R12.4 CUDA store/attention
  over external device K/V blocks, and patch 0013 actual model-storage
  fallback counting in CPU/CUDA `MUL_MAT_ID`; patches 0008/0010/0011 extend
  eligibility/placement/CUDA paths as documented. No hidden weight copy,
  contiguous KV allocation or K/V payload staging copy occurs on these
  validated paths; the callback upload helper is explicit separate H2D staging.
- **Dependency direction is fixed:** `RAMforge → forge-core → forge-sys →
  native`. RAMforge must not call `forge-sys` or llama.cpp/ggml FFI directly.

## 2. Contract version and capability facts

- `forge_core::STREAMING_CONTRACT_VERSION == 1`, matching native
  `llama_streaming_contract_version() == 1`.
- `PAGED_KV_CONTRACT_VERSION == 1` and `PagedKvCapabilities::current()` remain:
  `native_attention_external_blocks = true`,
  `explicit_host_copy_boundary = true`, `host_block_storage = true`,
  `device_block_storage = false`.
- CPU streaming contract version 1 remains CPU-only. Separately, R12.2 adds
  an additive `NATIVE_STREAMING_RESOURCE_CONTRACT_VERSION = 1` CUDA dense path
  (`GpuDenseStreaming`), R12.3 adds `GpuExpertStreaming` /
  `CUDA_EXPERT_STREAMING_CONTRACT_VERSION = 1` for external CUDA experts, and
  R12.4 adds `GpuPagedKv` / `CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION = 1` for
  external CUDA paged KV/attention (see the handoff doc). The 2026-12-19
  campaign adds `CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION = 1` and
  `EXPERT_FALLBACK_CONTRACT_VERSION = 1` for
  callback-scoped CUDA demand upload/binding and native model-storage fallback
  observations. There is still no asynchronous dense/expert/paged-KV
  cancellation/overlap API, no quantized KV/MLA paged device tier and no
  silent CPU fallback that claims CUDA execution.
- Dense external resources are limited to CPU, host-buffer-backed, contiguous,
  unrepacked (`without_cpu_weight_repacking()`) rank-2 model matrices named
  `blk.N.*.weight` or `output.weight`; `token_embd.weight`/1-D tensors and
  repacked layouts return `UnsupportedLayout`.
- Expert external resources require a CPU MoE model with bindable routed
  `*_exps` tensors; callback-scoped binding is authorized only when the
  calling context is the sole active and sole in-flight context. Per-slot
  fallback applies: bound resources are consumed externally and counted, while
  an unbound selected expert/tensor slot reads model-owned storage; per-resource
  `consume_count` does not by itself prove complete external coverage of a
  layer. Standalone `GpuExpertStreaming::mul_mat_id_selected*` rejects unbound
  selected experts before native execution; model-level CUDA
  `Context::decode` with a partial `gpu_expert_bind_group` falls back to
  model-owned tensor storage for unbound sentinel slots (binding all
  `n_expert` experts of a tensor guarantees external coverage for that
  tensor).
- Paged KV retains the R11.7 requirements extended by R11.9 to standard
  non-MLA `llama`/`qwen2`/`qwen2moe` attention, homogeneous geometry,
  F32/F16/BF16 host blocks, equal safe-API K/V format; see
  [`RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md`](RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md).

## 3. Adapter flows

### 3.1 Dense weight host buffers

1. Open a CPU context (and call `Context::synchronize()` / ensure quiescence
   between operations). Load the exact GGUF tensor bytes for a supported layer
   matrix or `output.weight` into a `StreamingHostBuffer`
   (`StreamingHostBuffer::from_bytes(&bytes)` or `zeroed` + `as_mut_slice`).
2. Register: `Context::streaming_register_dense_buffer(resource_id,
   resource_generation, tensor_name, buffer)` (IDs and generations must be
   nonzero). Validation happens before native mutation; returned observation
   carries identity/size/placement and zero copied bytes.
3. Bind: `Context::streaming_bind_dense_buffer(resource_id,
   resource_generation, expected_binding_generation)` (`0` accepts current
   generation; supply the returned `binding_generation` afterwards to reject
   stale handles). Bind/replace only at a quiescent boundary; while a graph is
   in flight the call returns `Busy`.
4. Decode normally with the context. Native `MUL_MAT` reads the model-owned
   external pointer directly; `observation.consume_count > 0` and
   `copied_bytes == 0` prove execution consumed it. Replace the binding
   between steps by registering a new external buffer for the same tensor and
   binding it with the current expected generation (the previous resource is
   marked unbound and remains registered until explicitly unregistered).
5. Retire: after synchronization, `streaming_unbind_resource(Dense, id,
   generation, expected_binding_generation)` then
   `streaming_unregister_resource(Dense, id, generation, 0)`. The buffer is
   dropped by forgeCORE only after native accepts unregister. Unregister while
   bound returns `Busy`; double release returns `NotFound`; stale resource or
   binding generations return `StaleGeneration`.

### 3.2 Dynamic callback-scoped expert binding

1. Install a `StreamingExpertHandler` with
   `Context::set_streaming_expert_demand_handler(Box::new(handler))` (CPU
   model only; mutually exclusive with the classic `ExpertDemandHandler`).
   The handler runs synchronously on the decode thread.
2. In `on_expert_demand(execution, request)` use the
   `request.unique_experts`, `request.layer`, `request.n_tokens` and
   `request.execution_generation` to obtain exactly the actually selected
   routed-expert slices for that layer. RAMforge may read/load bytes into
   `StreamingHostBuffer`s on demand (callback-scoped; do not pre-bind the full
   expert set). Call `execution.register_expert_buffer(...)` and
   `execution.bind_expert_resource(...)` for each actual selected expert/tensor
   slice, then return an opaque nonzero window id. Do not borrow `Context`
   inside the callback; use the supplied `StreamingExecution` handle.
3. Native `MUL_MAT_ID` consumes each bound external pointer directly and
   increments that resource's native `consume_count`. Returned observations
   prove identity, generation, placement, zero native copy bytes and that the
   bound resource was consumed. **Per-slot fallback:** a selected routed expert
   whose `(tensor, expert)` slot is not externally bound at consumption time is
   read from model-owned storage, even if other slots for the same layer/tensor
   are externally bound. This is per-expert/tensor fallback, not an error.
   `execution.fallback_observation()` / `Context::expert_fallback_observation()`
   (patch 0013, `EXPERT_FALLBACK_CONTRACT_VERSION = 1`) reports actual
   per-tensor model-storage `fallback_consumptions`/`fallback_bytes` and current
   bound/total experts, in addition to per-resource `consume_count`. Callback
   errors/panics abort decode cleanly and roll back window resources, but a
   handler that simply omits a selected expert/tensor binding allows
   model-storage execution for that slot. For full external coverage, the
   handler must verify/bind every selected `(routed tensor, unique_expert)` pair
   for the layer (e.g. via its own tracking or `execution.resources()`) before
   returning from `on_expert_demand`, and can verify zero fallback delta.
4. In `on_expert_release(execution, request)` (outcome `Completed` or
   `Cancelled`) inspect `execution.resources(Some(StreamingResourceKind::Expert))`
   for consume counts, then explicitly unbind/unregister the window's
   resources. Even if the handler skips explicit cleanup, errors or panics in
   release, the Rust trampoline automatically retires resources registered for
   that window after the callback returns. Demand callback errors/panics
   automatically roll back resources registered during that failed demand
   before decode returns an error; no active window or stale binding survives.
5. Constraint: callback-scoped registration/binding is accepted only when
   `model.active_contexts() == 1 && model.inflight_contexts() == 1` and this
   context is inside the native callback. Opening a second context or binding
   while another context is in flight returns `Busy` without changing state.
   Between steps, expert resources may also be registered/bound/unbound only
   when the model is quiescent.

### 3.2b Callback-scoped CUDA expert demand flow (2026-12-19)

1. Open a CUDA-offloaded model context and call
   `Context::gpu_expert_streaming_open(&runtime, device)`, then install
   `Context::set_gpu_expert_demand_handler(Box::new(handler))`.
2. In `GpuExpertDemandHandler::on_expert_demand(execution, request)`, use the
   actual `request.unique_experts`/`layer` to decide placement policy, then
   allocate/upload/register selected routed slices via
   `execution.allocate_device_buffer`, `execution.upload_host_bytes`,
   `execution.register_expert_buffer` and `execution.bind_expert_group` for
   each routed tensor. Return a fresh nonzero window id.
3. Decode normally. Native CUDA `MUL_MAT_ID` consumes callback-bound external
   pointers directly (`consume_count > 0`, `copied_bytes = 0`). In
   `on_expert_release`, or after decode, query `execution.resources`,
   `execution.fallback_observation()` / `Context::expert_fallback_observation()`
   for external consumption and model-storage fallback coverage, then unbind/
   release explicitly or let automatic window cleanup retire resources. Stale
   generations, errors/panics, non-sole-context mutations and invalid uploads
   return typed errors without leaking bindings/bytes. See
   [`CUDA_EXPERT_DEMAND_STREAMING.md`](CUDA_EXPERT_DEMAND_STREAMING.md).

### 3.3 Unified paged-KV and combined execution

1. Follow the R11.7 paged-KV adapter sequence (configure layout, register
   external `PagedKvExecutionBlock`s, bind per-sequence block tables with
   generations, decode, COW/truncate/update tables as needed, unbind sequences
   then unregister blocks after synchronization). R11.6 copy-bridge APIs
   remain available unchanged.
2. Paged-KV blocks are visible through the same unified observation surface:
   `Context::streaming_resources(None)` includes `StreamingResourceKind::PagedKv`
   entries with block id/generation/immutable/bound/refcount, read/write
   counts (`consume_count == read_count`) and `copied_bytes = 0`.
   `Context::streaming_state()` combines registered/bound dense and expert
   counts, total expert/dense consumptions, paged block reads/token writes,
   paged registered blocks/active sequences, last table generation, model
   binding generation, execution generation, in-flight/synchronized state,
   active expert windows and `total_copy_bytes = 0`.
3. Dense external buffers and paged KV blocks may be used together on a
   supported model (validated deterministically on `tiny-qwen2moe.gguf` and
   real Qwen2.5-1.5B Q4_0; four flash/no-flash × F16/F32 cases matched
   contiguous logits bitwise with both counters positive). Dynamic expert
   streaming plus dense external buffers may be used together (validated
   deterministically on `tiny-qwen2moe.gguf` and real DeepSeek-Coder-V2-Lite
   Q4_K_M with parity `0.0`, dense consume 2, expert consume 1290, copied 0).
   All three categories simultaneously are validated deterministically on
   `tiny-qwen2moe.gguf` (F32/no-flash, F16/flash, BF16/no-flash parity `0.0`;
   dense/expert/paged native counters positive; copied 0; independent zeroing
   diffs `0.011239100`/`0.000008058`/`0.020414352`). No local real model
   supports all three at once: validated paged-KV requires standard non-MLA
   attention while the local real MoE DeepSeek-Coder-V2-Lite uses MLA
   (`kv_lora_rank=512`); downloading models is out of scope. Adapters must not
   claim a real all-three validation outside that scope.

## 4. Error mapping and lifecycle guarantees

| `StreamingError` | Meaning / RAMforge action |
|---|---|
| `InvalidArgument(String)` / `Unsupported(String)` | Adapter/request bug or unsupported placement/policy; do not retry unchanged |
| `UnsupportedLayout(String)` | Repacked/wrong-rank/unsupported tensor/name/layout; keep model-storage fallback or provide supported bytes |
| `SizeMismatch(String)` | Buffer byte count differs from exact model tensor/slice size; reject slice |
| `Duplicate(String)` / `NotFound(String)` | Resource id collision / unknown or already released resource; stale handle |
| `NotBound(String)` | Unbind/unregister lifecycle mismatch; query observations and repair |
| `StaleGeneration` | Caller used stale resource or binding generation; refresh via observation/state |
| `Busy` | In-flight execution or non-sole callback/context; synchronize or retry at quiescent boundary |
| `Conflict(String)` | Competing host-slab/legacy or other binding conflict; resolve before retrying |
| `Allocation(String)` / `Native { operation, status }` | Allocation/native failure; do not assume state changed; inspect via observations |

Native safety invariants enforced at the FFI boundary:

- No release while native execution can access a resource: unregister requires
  unbound; dense/unregister mutations take the exclusive execution gate and
  reject while any model context is in flight; expert callback mutations
  require sole active/in-flight context; paged-KV mutations retain busy rules.
- Generation/resource identity is checked on every bind/unbind/unregister and
  included in observations; no stale handle silently targets a reused id.
- The Rust model store owns external buffers until native unregister succeeds,
  preventing use-after-free/double-release; context drop while bound leaves
  model-owned buffers valid; model drop frees native state before store drop.
- Validation failures are atomic; native bind map updates and Rust callback
  resource rollback prevent partial bindings after allocation errors, handler
  errors or panics. R11.9 lifecycle tests cover failed replacement preserving
  the old binding, resource-id reuse with new generations, multiple contexts
  sharing a model-owned buffer with in-flight busy rejection and concurrent
  reads, context shutdown with active bindings/paged state, release-callback
  failure cleanup, raw native cancellation cleanup/retry, and repeated
  all-three sessions with zero leaks.

## 5. Evidence and verification commands

Deterministic CPU tests (default workspace suite):

```sh
cargo test -p forge-core --test streaming_execution --locked
cargo test -p forge-core --test r11_9_cpu_completion --locked
cargo test -p forge-core --test r11_9_native_cancel --locked
cargo test -p forge-core --test public_api_contract --locked
cargo test -p forge-core --test expert_boundary --locked
cargo test -p forge-core --test expert_boundary_cancel --locked
cargo test -p forge-core --test expert_boundary_ffi_safety --locked
cargo test -p forge-core --test paged_kv --locked
cargo test -p forge-core --test paged_kv_execution --locked
```

Opt-in real-model validation (local models; not required in CPU CI):

```sh
FORGE_STREAMING_NATIVE_MODEL=/path/to/qwen2.5-1.5b-instruct-q4_0.gguf \
  cargo test -p forge-core --test streaming_native_real --locked -- --ignored --nocapture
FORGE_STREAMING_EXPERT_MODEL=/path/to/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf \
  cargo test -p forge-core --test streaming_expert_native_real --locked -- --ignored --nocapture
# dense + dynamic experts real-model test in the same binary; evidence env:
# FORGE_STREAMING_DENSE_EXPERT_EVIDENCE_OUT=...
FORGE_PAGED_KV_MODEL=/path/to/qwen2.5-1.5b-instruct-q4_0.gguf \
  cargo test -p forge-core --test paged_kv_native_real --locked -- --ignored --nocapture
```

Machine-readable evidence:

- `docs/evidence/R11_8_STREAMING_EXECUTION/streaming_native_benchmark.json`
  (deterministic dense/expert/paged/unified benchmark JSON);
- `docs/evidence/R11_8_STREAMING_EXECUTION/real_qwen25_1_5b_dense_paged.json`
  (dense-only + combined dense/paged four-case bitwise parity and corruption
  proof);
- `docs/evidence/R11_8_STREAMING_EXECUTION/real_deepseek_coder_v2_lite_dynamic_experts.json`
  (dynamic expert parity, 1290 native consumptions, corruption proof);
- R11.7 paged evidence remains under `docs/evidence/R11_7_PAGED_KV/`;
- R11.9:
  `docs/evidence/R11_9_CPU_COMPLETION/streaming_native_benchmark.json`
  (all-three deterministic Qwen2MoE, observations/lifecycle/replacement) and
  `docs/evidence/R11_9_CPU_COMPLETION/real_deepseek_coder_v2_lite_dense_experts.json`.

Honest limitations (R11.8/R11.9 CPU contract): CPU only; no async completion/
overlap/prefetch/eviction policy in forgeCORE; real all-three single-model
validation remains unavailable because no local standard-attention MoE model
exists and DeepSeek-Coder-V2-Lite uses MLA rejected by current paged-KV scope;
exact supported tensor/model scopes, deterministic all-three evidence and MLA
work required are in [`R11_9_CPU_COMPLETION.md`](R11_9_CPU_COMPLETION.md) and
[`STREAMING_EXECUTION.md`](STREAMING_EXECUTION.md). The separate callback-scoped
CUDA contract (section 0f) has its own scope, evidence and non-claims in
[`CUDA_EXPERT_DEMAND_STREAMING.md`](CUDA_EXPERT_DEMAND_STREAMING.md).
