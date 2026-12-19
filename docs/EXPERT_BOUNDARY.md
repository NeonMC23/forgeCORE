# Expert boundary and static MoE placement

Status: **current reference for the CPU expert boundary** (R11.3, updated
R11.8/R11.9 on 2026-12-17; hardware-extension note added 2026-12-19). Native
revision pin is unchanged (`v0.5.0`,
`7fe450e19305b828c199d602c23a8337aaa1f03b`); the extensions live in the
tracked native patch series (`patches/` + `patches/native-manifest.json`, now
14 patches / 29 files; see
[`NATIVE_BACKEND_MAINTENANCE.md`](NATIVE_BACKEND_MAINTENANCE.md)). GPU/CUDA
external expert storage and callback-scoped CUDA demand are documented in
[`R12_3_CUDA_EXPERT_STREAMING.md`](R12_3_CUDA_EXPERT_STREAMING.md),
[`CUDA_EXPERT_DEMAND_STREAMING.md`](CUDA_EXPERT_DEMAND_STREAMING.md) and
[`ENGINEERING_STABILIZATION_REMEDIATION.md`](ENGINEERING_STABILIZATION_REMEDIATION.md). R11.4 static
host-slab APIs remain; R11.8 adds callback-scoped external expert streaming via
`StreamingExpertHandler`/`StreamingExecution` ([`STREAMING_EXECUTION.md`](STREAMING_EXECUTION.md)),
and R11.9 validates dense+dynamic-experts on real DeepSeek-Coder-V2-Lite and
all-three resources on deterministic `tiny-qwen2moe.gguf`
([`EXPERT_PLACEMENT.md`](EXPERT_PLACEMENT.md), [`R11_9_CPU_COMPLETION.md`](R11_9_CPU_COMPLETION.md)).

## Purpose

Expose expert-granular MoE placement and an actual pre-layer routed-expert
demand boundary without guessing routing:

- classify routed (`*_exps` weight tensors) vs shared (`*_shexp` weight tensors)
  expert tensors and report native layout facts;
- bind validated routed expert slices into native-owned aligned host slabs for
  CPU `MUL_MAT_ID` consumption, with explicit unbind and binding generation;
- deliver the **actual selected expert ids** after a layer's top-k node has
  completed and before its `MUL_MAT_ID` weights are consumed;
- report explicit availability, placement, consumption, failure, cancellation
  and lifecycle facts.

## Public API (`forge_core`)

- `Model::expert_info() -> Result<ModelExpertInfo>`
- `Model::expert_tensors() -> Result<Vec<ExpertTensorInfo>>`
- `Context::bind_expert_slices(generation, &[ExpertSlice]) -> Result<ExpertBindOutcome>`
- `Context::unbind_expert_slices(generation, &[ExpertSliceId]) -> Result<ExpertBindOutcome>`
- `Context::unbind_all_experts(generation) -> Result<ExpertBindOutcome>`
- `Context::expert_bindings() -> Result<Vec<ExpertBindingInfo>>`
- `Context::set_expert_demand_handler(Box<dyn ExpertDemandHandler>)`
- `Context::clear_expert_demand_handler()`
- `Context::expert_boundary_events()`, `take_expert_boundary_events()`,
  `clear_expert_boundary_events()`, `expert_boundary_summary()`
- `Context::expert_lifecycle_state() -> Result<ExpertLifecycleState>`
- R11.8 callback-scoped dynamic expert streaming API:
  `STREAMING_CONTRACT_VERSION = 1`, `StreamingExpertHandler`,
  `StreamingExecution`, `StreamingHostBuffer`,
  `StreamingResourceObservation`, `StreamingExecutionState`, and
  `Context::{set_streaming_expert_demand_handler,
  clear_streaming_expert_demand_handler, streaming_register_expert_buffer,
  streaming_bind_expert_resource, streaming_unbind_resource,
  streaming_unregister_resource, streaming_resources, streaming_state}`.

The native contract version is `llama_model_expert_contract_version() == 1`;
the separate residency contract remains version 1.

## Semantics

### Tensor classification and layout validation

Routed expert tensors are the model's 3D `ffn_{gate,up,down,gate_up}_exps`
weight tensors (`ne[2] == n_expert`). Shared expert tensors are the dense
`ffn_{gate,up,down}_shexp` weights. Shared tensors are listed as `Shared` and
are never reported as routed demand; they are not host-slab bindable in this
revision.

A routed slice is `nb[2]` contiguous bytes in the tensor's original layout.
Binding is accepted only when the tensor is host-buffer backed, contiguous,
not CPU-repacked (`tensor->extra == nullptr`), 3D with `ne[3] == 1`, matches the
model's `n_expert`, and the model has no GPU-offloaded layers. Device/VRAM
binding is rejected explicitly (`unsupported`) rather than silently ignored.

### Static host-slab binding

- Every requested slice is validated (tensor exists, routed, expert in range,
  size equals native `nb[2]`, no duplicates) **before** any state changes.
- Bytes are copied into a native/model-owned 64-byte-aligned host slab. No
  caller or RAMforge pointer is stored, so the caller buffer can be released
  after the call returns.
- The CPU `MUL_MAT_ID` kernels read the bound slice pointer instead of
  `tensor->data + expert * nb[2]`. A per-binding atomic consume counter is
  incremented when a kernel actually consumes that bound expert slice.
- Binding is model-scoped and requires quiescence: the exclusive execution
  gate is taken when idle, or an in-demand-callback bind is allowed only while
  this context is the sole active **and** in-flight context (no other context
  can concurrently read the model-level slot table). Busy/stale generation
  requests fail without partial changes. All slot tables and binding storage
  are pre-allocated before commit, and C++ exceptions are translated at every
  expert FFI entry point/callback boundary rather than crossing C.
- `binding_generation` increments on every successful bind/unbind operation;
  callers can pass `expected_generation` to reject stale handles (0 means
  "accept current generation").
- Unbinding restores the original model-storage pointer; the original
  mapping/tensor allocation remains valid throughout.

### Pre-layer actual routed-expert demand observer

The patched context installs a combined scheduler eval callback when an
observer is present (the existing user `cb_eval`/trace/routing callback is
preserved and called first). The scheduler isolates:

- `ffn_moe_topk-<layer>`: after this node completes and is synchronized, native
  reads the actual top-k tensor (`[n_tokens][n_expert_used]` with native row
  stride), validates every id against `n_expert`, and invokes `on_demand` with
  both raw token-major ids and sorted unique layer ids, before any MoE expert
  weight node for that layer executes.
- `ffn_moe_out-<layer>`: after the routed MoE output node completes and is
  synchronized, native invokes `on_release` with outcome `Completed`.

The handler returns an opaque window id on demand success. Any non-zero callback
result from demand or release aborts graph computation cleanly
(`GGML_STATUS_ABORTED`); active windows are cancelled and `on_release` is
invoked with outcome `Cancelled`. The failed ubatch positions are removed by
upstream decode's standard failure path, the cached graph/scheduler is reset,
and the context can be retried where the model's memory class supports that
rollback. A Rust handler panic is caught at the FFI callback and reported as a
typed decode error rather than crossing the FFI boundary.

Callbacks run synchronously on the decode thread. They must not re-enter
decode or mutate the same context; binding calls from inside the demand
callback are supported only for the sole in-flight context.

### R11.8 callback-scoped dynamic expert streaming

`StreamingExpertHandler` receives a short-lived `StreamingExecution<'_>`
session in `on_expert_demand` and `on_expert_release`, so it can register
actual selected routed slices as model-owned 64-byte-aligned
`StreamingHostBuffer`s and bind them without borrowing `Context`. Native
`MUL_MAT_ID` reads the bound external pointer directly (no hidden copy:
`copied_bytes = 0`) and increments per-resource native `consume_count`.
Resources are model-scoped and generation-validated; dense and expert share
the same gate and observation surface. Callback mutation is authorized only
for the sole active and in-flight context; quiescent mutations may also occur
between steps. The Rust trampoline rolls back resources registered during a
failed/panicking demand and always retires resources still present after a
release callback (completed, cancelled, failed or panicking); native abort/
cancel paths remain clean and retryable. The classic `ExpertDemandHandler` API
is preserved and mutually exclusive with the streaming handler on a context.
No GPU/VRAM/async expert tier is claimed. Validation: deterministic
`streaming_execution` (dynamic binding, native consumption, corruption,
replacement, partial-failure/panic rollback, auto cleanup, combined
expert+dense, lifecycle) on `tiny-dsv4.gguf`; opt-in real
`streaming_expert_native_real` on DeepSeek-Coder-V2-Lite-Instruct Q4_K_M
matched baseline prompt/next logits `0.0` with 52 windows, 1290 native
consumptions and zero copied bytes; zeroing the first MoE layer external
slices changed logits by `15.349809647`. Evidence:
`docs/evidence/R11_8_STREAMING_EXECUTION/real_deepseek_coder_v2_lite_dynamic_experts.json`.

### Observation and lifecycle

`Context::expert_boundary_events()` retains bounded Rust-side events (default
8192, oldest dropped and counted) with kind, execution generation, layer,
selected/unique ids, token count, window id, outcome, success and error text.
`expert_lifecycle_state()` reports native counters: observer installation,
active windows, demand/completed/failed/cancelled windows, aborted executions,
last layer/status/window id. `expert_bindings()` reports each bound slice's
generation, effective placement (`HostBoundSlab`) and consume count.

## Explicit non-claims and limitations

- This CPU expert-boundary contract provides no GPU/VRAM expert tier or
  host↔device expert transfer; GPU models reject the CPU observer/binding
  paths explicitly. Separate additive contracts provide CUDA external expert
  storage (R12.3, `GpuExpertStreaming` / `Context::gpu_expert_*`) and
  callback-scoped CUDA demand upload/binding (`GpuExpertDemandHandler` /
  `Context::set_gpu_expert_demand_handler`, validated on RTX 3050 for the
  documented dtypes/models). No asynchronous SSD↔RAM↔VRAM overlap or
  in-flight cancellation is claimed.
- Shared expert tensors are classified but not bindable.
- The observer recognizes the pinned `build_moe_ffn` node names
  (`ffn_moe_topk-<layer>`, `ffn_moe_out-<layer>`); architectures that do not
  produce those nodes are not observed.
- There is no within-layer routing lead time; top-k completes immediately
  before `MUL_MAT_ID`. Any prefetch benefit requires caller-supplied future
  hints or a future split-decode contract and is not claimed here.
- Native slab bytes are owned by forgeCORE/native and are reported separately
  from RAMforge's `SharedMemoryBudget`; no residency is inferred from page-cache
  or mapping state. R11.8 external expert buffers are model-owned aligned host
  allocations consumed directly; they are likewise separate from RAMforge
  budgets and reported as `placement = ExternalHost`, `copied_bytes = 0`.
- R11.8/R11.9 dynamic streaming requires CPU placement, bindable routed
  `*_exps` tensors and the native `ffn_moe_topk`/`ffn_moe_out` boundary nodes;
  shared experts are not externally bindable. R11.9 deterministic
  `tiny-qwen2moe.gguf` exercises experts together with dense external buffers
  and paged KV; real dense+experts is validated on DeepSeek-Coder-V2-Lite.
  Real all-three remains blocked by the absence of a local standard-attention
  MoE model (DeepSeek uses MLA rejected by paged-KV scope).
- Historical note: when this CPU boundary was written, CUDA runtime
  validation was unavailable. CUDA hardware validation is now recorded for
  the separate R12.x/CUDA contract documents above; this document's CPU tests
  remain deterministic and hardware-independent.

## Validation

Deterministic tests use the committed `tiny-dsv4.gguf` fixture:

```sh
cargo test -p forge-core --test expert_boundary --locked
cargo test -p forge-core --test expert_boundary_cancel --locked
cargo test -p forge-core --test expert_routing --locked -- --ignored
sh scripts/verify.sh
```

`tests/expert_boundary.rs` covers metadata/classification, baseline-vs-bound
logit equivalence, bound-byte consumption (corrupted slab changes output),
atomic validation rejection, generation invalidation, unbind restoration,
combined routing+demand observations, order, failure abort/retry, handler
panic containment, release failure, binding persistence across context
teardown/model unload, and lifecycle counters.
`tests/expert_boundary_cancel.rs` forces a post-demand user-cancel abort and
verifies the native `Cancelled` release, zero active windows, and clean retry.
`tests/expert_boundary_ffi_safety.rs` tests raw-FFI null/out-of-range query
rejection, callback-scoped binding exclusivity across multiple contexts,
observer-removal busy rejection, and bound-slice consumption/lifecycle facts.

Real DeepSeek-Coder-V2-Lite validation for the R11.4 static boundary is
performed through the RAMforge bridge and recorded under RAMforge's
`docs/research/R11_4_EXPERT_BOUNDARY/`. R11.8 dynamic external expert
validation is reproducible locally with:

```sh
FORGE_STREAMING_EXPERT_MODEL=/path/to/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf \
  cargo test -p forge-core --test streaming_expert_native_real --locked -- --ignored --nocapture
```

Evidence for both deterministic and real R11.8 expert streaming is under
`docs/evidence/R11_8_STREAMING_EXECUTION/`. R11.9 dense+dynamic-experts real
evidence and deterministic all-three matrix are under
`docs/evidence/R11_9_CPU_COMPLETION/` and
[`R11_9_CPU_COMPLETION.md`](R11_9_CPU_COMPLETION.md).
