# Expert boundary and static MoE placement

Status: **current reference** (R11.3, 2026-12-16). Native revision pin is
unchanged (`v0.5.0`, `7fe450e19305b828c199d602c23a8337aaa1f03b`); the extension
lives in the tracked native patch series (`patches/` + `patches/native-manifest.json`; see `NATIVE_BACKEND_MAINTENANCE.md`).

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

### Observation and lifecycle

`Context::expert_boundary_events()` retains bounded Rust-side events (default
8192, oldest dropped and counted) with kind, execution generation, layer,
selected/unique ids, token count, window id, outcome, success and error text.
`expert_lifecycle_state()` reports native counters: observer installation,
active windows, demand/completed/failed/cancelled windows, aborted executions,
last layer/status/window id. `expert_bindings()` reports each bound slice's
generation, effective placement (`HostBoundSlab`) and consume count.

## Explicit non-claims and limitations

- No GPU/VRAM expert tier or host↔device expert transfer exists in this
  milestone. CPU execution only for the observer/binding contract; GPU models
  reject explicitly.
- Shared expert tensors are classified but not bindable.
- The observer recognizes the pinned `build_moe_ffn` node names
  (`ffn_moe_topk-<layer>`, `ffn_moe_out-<layer>`); architectures that do not
  produce those nodes are not observed.
- There is no within-layer routing lead time; top-k completes immediately
  before `MUL_MAT_ID`. Any prefetch benefit requires caller-supplied future
  hints or a future split-decode contract and is not claimed here.
- Native slab bytes are owned by forgeCORE/native and are reported separately
  from RAMforge's `SharedMemoryBudget`; no residency is inferred from page-cache
  or mapping state.
- Runtime CUDA hardware validation could not be run in this environment
  because CUDA runtime libraries were unavailable.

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

Real DeepSeek-Coder-V2-Lite validation is performed through the RAMforge
bridge and recorded under RAMforge's
`docs/research/R11_4_EXPERT_BOUNDARY/`.
