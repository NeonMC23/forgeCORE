# Callback-scoped CUDA expert demand streaming and native fallback accounting

Status: **current reference** (NIGHT-CUDA-DEMAND-STREAMING-2026-12-19,
2026-12-19). Public base before this campaign:
`98dfd56e73ace4dd47bbe22f1877c5af538b28ca`. RAMforge dependency pin remains
R14 `52dd15a949915c27042aa3f603487ee4bf8dffba`; no pin change or RAMforge
edit is part of this campaign. Native pin remains llama.cpp `v0.5.0`
`7fe450e19305b828c199d602c23a8337aaa1f03b` with the ordered series now at
**13 patches / 29 changed files** at that milestone (additive patch
`0013-expert-fallback-coverage-counters.patch`). Update 2026-12-19:
`ENGINEERING-STABILIZATION-HARMONIZATION` adds patch 0014, so the current
series is **14 patches / 29 changed files**; RAMforge public `main`
`1bb3cfe94ad9a4e6fdbdf60f5485ae6823b38d3e` pins code contract `55166f9` and the
real partial-offload DeepSeek Q4_K_M validation is recorded in
`CROSS_REPOSITORY_CONTRACT_MATRIX.md`.

## Scope and what is new

This contract is additive to R11.8 (CPU callback-scoped host experts), R12.3
(quiescent-boundary CUDA external experts), R13/R14 (async/CUDA ownership
foundation), and R15/R15.1 (native operation safety). Existing public APIs,
contract versions, C layouts and the native pin are unchanged.

Two public surfaces are added:

1. **Callback-scoped CUDA demand execution during active decode.**
   `Context::set_gpu_expert_demand_handler` installs a synchronous decode-thread
   handler that receives the actual post-top-k routed-expert selection and a
   callback-scoped `GpuExpertDemandExecution<'_>` handle. The handler can
   allocate R12.0 device buffers, perform synchronous targeted H2D uploads,
   register external routed-expert views, atomically bind/replace/unbind/unregister
   groups, query native consumption/state, and automatically roll back/clean up
   callback-window resources on demand error, panic, release completion or
   cancellation.
2. **Native model-storage fallback/coverage accounting.**
   `Context::expert_fallback_observation`,
   `StreamingExecution::fallback_observation` and
   `GpuExpertDemandExecution::fallback_observation` return
   `ExpertFallbackObservation` with per-tensor fallback consumption/bytes and
   current bound/total expert counts. Native CPU and CUDA `MUL_MAT_ID` paths
   increment fallback counters only when a selected `(tensor, expert)` slot
   actually executes from model-owned storage while not externally bound.
   External consumption remains in per-resource `consume_count` and
   `copied_bytes = 0`.

## Public API

Root exports (`forge_core`):

```rust
use forge_core::{
    ExpertDemandRequest, ExpertReleaseRequest, ExpertFallbackObservation,
    ExpertFallbackTensorObservation, GpuExpertDemandExecution,
    GpuExpertDemandHandler, GpuExpertUploadReport, GpuExpertBufferDescriptor,
    GpuBuffer, GpuDeviceId, GpuError, NativeStreamingResourceRef,
    CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION,
    EXPERT_FALLBACK_CONTRACT_VERSION,
};
```

### Handler contract

```rust
pub trait GpuExpertDemandHandler {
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
}
```

`ExpertDemandRequest` / `ExpertReleaseRequest` are the existing R11.8 request
types (`execution_generation`, `layer`, raw token-major `selected_experts`,
sorted/deduplicated `unique_experts`, `n_expert_used`, `n_tokens`, and release
`window_id`/`outcome`).

Install / clear on a GPU-offloaded model context after
`Context::gpu_expert_streaming_open(&runtime, device)`:

- `Context::set_gpu_expert_demand_handler(Box<dyn GpuExpertDemandHandler>)`
- `Context::clear_gpu_expert_demand_handler()`

Only one native expert observer may be installed at a time; installing this
handler conflicts with classic `ExpertDemandHandler` and R11.8
`StreamingExpertHandler` (`InvalidState` / `Busy`). Clearing preserves the
model-level GPU expert store while idle; active execution/windows refuses with
`Busy`.

### Callback-scoped execution handle

`GpuExpertDemandExecution<'_>` is valid only during one synchronous callback
and cannot escape it by lifetime. Its methods:

- `device() -> GpuDeviceId`
- `allocate_device_buffer(byte_len: u64) -> Result<GpuBuffer, GpuError>`:
  allocates writable R12.0 device-local memory on the session device.
- `upload_host_bytes(&GpuBuffer, offset: u64, bytes: &[u8]) -> Result<GpuExpertUploadReport, GpuError>`:
  validates non-empty bytes, session device/runtime ownership, device-local
  read-write placement, offset overflow and target bounds; stages bytes in
  temporary pinned host memory, submits one H2D transfer on the runtime default
  stream, waits only that transfer, releases staging and returns
  `GpuExpertUploadReport { contract_version, device, offset, byte_length,
  host_staging_bytes, stream_wait_ns }`. It performs no hidden global device or
  ggml backend synchronization, and native execution still reports
  `copied_bytes = 0` because external pointers are consumed directly.
- `register_expert_buffer(GpuBuffer, GpuExpertBufferDescriptor) -> Result<NativeStreamingObservation, GpuError>`:
  registers one externally managed routed-expert view (same layout/dtype/name/
  alignment/device validation as R12.3; native pointer identity verified).
- `bind_expert_group(tensor_name, &[NativeStreamingResourceRef], expected_binding_generation)`
  and `unbind_expert_group(...)`: atomic per-tensor group bind/replace/unbind
  with generation validation; a stale binding generation or stale resource
  generation returns `StaleGeneration` without changing state.
- `unbind_expert_buffer(resource_id, resource_generation, expected_binding_generation)`
- `release_expert_buffer(resource_id, resource_generation)` and
  `release_expert_buffer_with_completion(...)`: exact-generation release;
  completion handle reports destruction after native unregister and leases/
  retentions drain.
- `resource_observation(id, generation)`, `resources()`, `state()`,
  `bound_expert_ids(tensor_name)`: synchronize native consumption counters and
  return shared registry observations/state.
- `fallback_observation() -> Result<ExpertFallbackObservation, GpuError>`:
  native model-storage fallback and coverage counters; callable in the release
  callback after compute has been synchronized for the routed output.

Handle mutations reuse the native sole-context callback gate: they are accepted
only while the native expert callback is active for the sole active and sole
in-flight context on the model. A second live context or another in-flight
execution returns `Busy` without changing state. Reentrant callback invocation
is rejected by the Rust observer state. Wrong runtime/device/placement or
unbound/stale resources fail validation before native mutation.

### Demand/release timing and rollback

- `on_expert_demand` runs on the decode thread after `ffn_moe_topk-<layer>`
  has completed and the scheduler has synchronized the backend, and before the
  routed `MUL_MAT_ID` nodes consume expert slices. Selection is the actual
  runtime top-k result, not a pre-decode prediction or static full-model bind.
- Returning `Ok(window_id)` (nonzero, unique for active windows) allows compute
  to proceed. Resources registered during the callback are associated with
  that window and automatically unbound/unregistered if the handler returns an
  error, panics, or fails before returning a valid window id.
- `on_expert_release` runs after `ffn_moe_out-<layer>` (or with `Cancelled` on
  abort/teardown). The handler may unbind/release explicitly; after it returns
  (including release error/panic) the trampoline retires any remaining
  callback-window resources newest-first. Releasing unbound resources requires
  only release; bound resources are unbound first.
- Failed replacement/bind validation leaves prior native/Rust bindings intact.
  A replaced probe resource is never consumed (`consume_count = 0`) and is
  removed with window cleanup. After decode, live/bound resource counts and
  R12.0 runtime owned/registered/in-flight counts return to zero in validated
  scenarios.

### Fallback/coverage observation

```rust
pub const EXPERT_FALLBACK_CONTRACT_VERSION: u32 = 1;

pub struct ExpertFallbackTensorObservation {
    pub tensor_name: String,
    pub layer: u32,
    pub slice_bytes: u64,
    pub bound_experts: u64,
    pub total_experts: u64,
    pub fallback_consumptions: u64,
    pub fallback_bytes: u64,
}

pub struct ExpertFallbackObservation {
    pub contract_version: u32,
    pub total_routed_tensors: u64,
    pub tracked_tensors: u64,
    pub bound_experts: u64,
    pub total_experts: u64,
    pub fallback_consumptions: u64,
    pub fallback_bytes: u64,
    pub tensors: Vec<ExpertFallbackTensorObservation>,
}
```

Semantics:

- Native patch 0013 creates slot tables with per-slot fallback counters for all
  routed expert tensors when the first expert stream resource is registered on
  a model (CPU R11.8 or CUDA R12.3/callback paths). `tracked_tensors` reports
  how many routed tensors have tables; before any expert stream registration it
  can be `0` while `total_routed_tensors` still reports the model's routed
  tensor count.
- `fallback_consumptions` increments once per actual selected `(tensor,
  expert)` slot executed from model-owned storage by native `MUL_MAT_ID`
  (CPU `ggml-cpu.c`/repack/IQP paths and CUDA synchronized external-table path).
  It is never incremented for an externally bound slot, which increments the
  resource's own `consume_count` instead.
- `fallback_bytes = fallback_consumptions * slice_bytes` per tensor
  (saturating only on overflow); state totals sum per-tensor observations.
- Counters persist for the loaded model lifetime across bind/unbind/cleanup
  cycles and are cumulative across contexts sharing the model. In the state
  and per-tensor observations, `bound_experts` reports current externally bound
  experts and `total_experts` reports the routed-expert slot total for the
  tensor/model.
- Tracked CUDA routed tensors take the synchronized `MUL_MAT_ID` loop
  (CUDA graphs/fast fusion paths disabled for them) so model-storage fallback
  executions are actually counted; untracked normal GPU models retain existing
  fast paths/graph behavior.

## RAMforge adapter flow

1. Open the model/context and call
   `gpu_expert_streaming_open(&runtime, device)`.
2. Install a `GpuExpertDemandHandler`. RAMforge owns policy: decide which
   actual `(layer, tensor, unique_expert)` slices to admit/load/upload based on
   request fields, cache/residency state and device/host budgets.
3. In `on_expert_demand`, for selected entries allocate device buffers via
   `execution.allocate_device_buffer`, stage/upload via
   `execution.upload_host_bytes` (or use a previously uploaded owner buffer view),
   register read-only views via `register_expert_buffer`, then atomically
   `bind_expert_group` for each routed tensor. Return a fresh window id.
4. Decode normally. Native CUDA `MUL_MAT_ID` consumes bound external device
   pointers directly (`copied_bytes = 0`, resource `consume_count > 0`).
   Query `execution.resources()`/`fallback_observation()` in release or
   `Context::expert_fallback_observation()` after decode to distinguish
   external coverage from model-storage fallback.
5. In `on_expert_release`, optionally inspect consumption/fallback and
   explicitly unbind/release or leave cleanup to the trampoline. Clear the
   handler when idle before context/model teardown.

## Validation evidence (executed)

Environment: Rust/Cargo `1.100.1`, `FORGE_LLAMA_DIR` pinned native checkout
with manifest-verified 13-patch series; CPU `FORGE_LLAMA_BUILD_DIR=build`,
CUDA `FORGE_LLAMA_BUILD_DIR=build-cuda`; RTX 3050 Laptop GPU (driver
`620.85.02`, 3790 MiB visible in logs). No model downloads; no hardware fault
injection/reset; manual validation `NOT TESTED`.

- `native_patches.py hash-check`, `verify-applied`, `verify-series`: **13
  patches apply cleanly to pinned v0.5.0 and reproduce all 29 changed files**.
- `cuda_expert_demand_streaming_real` on RTX 3050, F32 `tiny-qwen2moe`
  (2 MoE layers, 6 routed tensors, 24 experts):
  - `native_cuda_callback_scoped_demand_upload_bind_consume_and_parity`
    **passed**: 4 callback windows (two layers × two decodes), 28 callback
    resources incl. one replaced probe, 27 native external consumptions; GPU
    parity `0`, CPU parity `0.000015847385`, next-token GPU parity `0` / CPU
    `0.000020736828`; mutating all callback-uploaded slices changes logits by
    `0.04974506`; stale binding/resource generation, invalid upload bounds,
    explicit unbind/release-with-completion destruction, auto cleanup, zero
    native residue and zero runtime bytes verified; full binding fallback
    counter stayed `0`.
  - `native_cuda_callback_scoped_failure_panic_release_and_sole_context_safety`
    **passed**: injected demand error after partial bind, callback panic after
    partial bind, release callback error, and second-active-context `Busy`
    rejection all roll back/clean to zero, then retry successfully with parity
    and exclusive context succeeds after blocker drop.
  - `native_cuda_callback_scoped_partial_fallback_counters` **passed**: partial
    per-tensor bind produced `first_fallback=13`, `first_bytes=6656` and
    external consumptions `2`; a following no-bind decode kept external
    consumptions at `2` while cumulative fallback rose to `25`; per-tensor
    counts/bytes matched actual selection and native release-callback queries.
- Existing `cuda_expert_streaming_real` R12.3 regression **4/4 passed** on
  RTX 3050 with patch 0013.
- `streaming_execution` CPU deterministic suite **12/12 passed** including
  new fallback assertions: full binding fallback `0`; partial tensor binding
  has positive per-tensor fallback bytes/counts, `tracked=6`, total experts
  `12`, external consumption preserved.
- Full workspace CPU, formatting, strict Clippy, docs/fixtures and additional
  CUDA regression results are recorded in
  `docs/evidence/NIGHT_CUDA_DEMAND_STREAMING_2026-12-19/README.md` and logs.

### Real-model MoE compatibility audit (`REAL-MOE-CUDA-VALIDATION-2026-12-19`)

Independent audit at the same `55166f9` contract revision found no local
non-fixture F32 routed-MoE artifact (RAMforge inventory: DeepSeek-Coder-V2-Lite
Q4_K_M and Qwen3.8-177B IQ2_M only). Synthetic RTX 3050 probes exercised a
DeepSeek2-MLA dense-lead + MoE graph and the DeepSeek dtype classes
(`Q4_K`/`Q8_0`/`Q5_0`) through the unchanged contract; both passed. This is
synthetic compatibility evidence, not real DeepSeek execution. Non-fixture
CUDA execution is blocked by RAMforge's F32 admission policy plus model
footprint (9.653 GiB / 9.527 GB routed on ~4 GiB VRAM), not a native contract
defect; Qwen3.8-177B IQ2_M (`IQ2_S`/`IQ4_NL`) is unsupported/infeasible.
**No code, API, contract or patch change was made.** Details, non-claims and
next-step ownership: [`REAL_MOE_CUDA_COMPATIBILITY.md`](REAL_MOE_CUDA_COMPATIBILITY.md)
and `docs/evidence/REAL_MOE_CUDA_VALIDATION_2026-12-19/`.

## Explicit non-claims / limitations

- This first version validates callback-scoped CUDA execution on F32
  `tiny-qwen2moe` only. F16/BF16/quantized CUDA external-expert parity and
  arbitrary models are **not** validated/claimed.
- Upload is synchronous callback-scoped H2D with targeted transfer wait; there
  is no async SSD→RAM→VRAM overlap, no in-flight decode cancellation, and no
  promise of hiding upload latency. The callback runs with backend
  synchronization at the native split boundary.
- Mutating/rebinding requires the sole active/in-flight context on the model;
  concurrent contexts, multi-threaded same-context use and arbitrary thread
  handoff are rejected or unsupported. `GpuExpertDemandExecution` cannot
  escape the callback by Rust lifetime; no raw CUDA/llama FFI is exposed.
- Native fallback counters describe actual CPU/CUDA `MUL_MAT_ID` model-storage
  execution on tracked routed tensors; they do not count dense matrices or
  non-routed shared experts and are cumulative model-lifetime counters.
- RAMforge adoption/integration and any pin update remain RAMforge decisions;
  pinned `52dd15a` was unchanged by this campaign (later public forgeCORE
  `55166f9` remains the current RAMforge pin; see
  `CROSS_REPOSITORY_CONTRACT_MATRIX.md`).

## FC-N15 lifecycle addendum (2026-12-23)

Model-level GPU expert streaming now enforces one owner context per model and
fails closed on incomplete binding compensation or binding inconsistency
(terminal registry/process quarantine); demand snapshots are recorded only
after successful mutations, release-window tracking is removed only after the
store borrow succeeds, cleanup reports all failed steps, registration/release
ordering follows FC-N14/FC-N15 preflight-before-native guarantees, and the R11.8
CPU host-weight mutation API rejects GPU-offloaded models. Contract version and
API surface are unchanged; see
[`docs/evidence/FC_N15_EXPERT_LIFECYCLE_2026-12-23/README.md`](evidence/FC_N15_EXPERT_LIFECYCLE_2026-12-23/README.md).
