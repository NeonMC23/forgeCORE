# Public API, compatibility, and release policy

Status: **current reference** (FC-2, updated R11.8/R11.9/R12.0/R12.1/R12.1.1/R12.2/R12.3/R12.4/R13/R14/R15/R15.1; 2026-12-19 addenda add callback-scoped CUDA expert demand/native fallback observations and engineering stabilization corrections; 2026-12-22 N2.2 advances the pinned native baseline to `b13531` `517de4be...` and updates raw `forge-sys` mirrors/probes only; 2026-12-23 FC-ASYNC-01/02/03/05/06 add the additive expert-transfer and host-resident MoE cache/provider surfaces; 2026-12-27 FC-N3.5-01 adds additive provider operation observation APIs with no native ABI/patch change; 2026-12-27 FC-PAGED-FORK-01 adds atomic populated model-level GPU paged-KV fork with additive patch 0015/C symbol and contract constant, validated 2026-12-31; 2026-12-28 FC-PAGED-KV-B2 adds additive mutation-integrity policy/observation APIs and fails-closed generic Memory/legacy-bridge/state-IO guards with no native ABI/patch change, validated 2026-12-31; 2026-12-28 FC-PAGED-KV-B3 adds additive native patch 0016/C symbols for atomic model-level expert group bind/replace/unbind and additive `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`, validated 2026-12-31; 2026-12-28 FC-PAGED-KV-D08 adds additive `CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1` and `GpuOperationSafetyState::FailedRolledBack` for transactional paged-KV copy/COW destination bytes with no native change, validated 2026-12-31; 2026-12-31 FC-PAGED-KV-D09 adds additive bounded paged-KV scratch-pool observation/cache-limit APIs and contract constant with no native change, validated 2026-12-31 on CPU/CUDA/RTX 3050; 2026-12-31 FC-PAGED-KV-D10 adds pressure-aware OOM reclaim/retry of idle scratch buffers and additive observation counters/contract constant with no native change, CPU/CUDA workspace validated 2026-12-31 with no real allocator-OOM/perf claim; 2026-12-31 FC-TRANSFER-LIFECYCLE makes transfer endpoint reservation atomic/exclusive and rejects overflowing wait timeouts, with no public Rust API/layout/contract change and additive internal `forge-staging` C symbols, validated on CPU/CUDA/RTX 3050; 2026-12-31 FC-TRANSFER-CANCELLATION adds `GPU_CANCELLATION_CONTRACT_VERSION = 1`, `GpuCancellationOutcome`, `GpuCancellationRequest`, `GpuCancellableSubmission<T>`, cancellable submission methods, `request_cancel` across async handles, new paged-copy cancel and explicit caller abandonment for provider-scheduled transfer/expert-job handles, with no existing signature/C layout/native patch change, validated on CPU/CUDA/RTX 3050; 2026-12-31 FC-TRANSFER-RETIREMENT adds `GPU_OWNER_RETIREMENT_CONTRACT_VERSION = 1`, `GpuOwnerRetirementQueue`, `GpuOwnerRetirementOutcome` and `GpuOwnerRetirementObservation` for safe owner-thread retirement of non-Send ggml-backed handles with no existing signature/C layout/native patch change, validated on CPU/CUDA/RTX 3050; 2026-12-31 FC-SESSION-RETIREMENT adds `GPU_SESSION_RETIREMENT_CONTRACT_VERSION = 1`, `GpuSessionRetirementObservation`, session `retirement_observation`/`try_shutdown` and shutdown gating tied to handles retired through any owner-thread queue, with no existing signature/C layout/native patch change, validated on CPU/CUDA/RTX 3050; 2026-12-31 FC-CONTEXT-RETIREMENT investigates Context-created paged-copy ownership, adds no Context tracker or shutdown API, and validates the existing caller-owned operation contract across Context/queue teardown on CPU/CUDA/RTX 3050; 2026-12-31 FC-REAL-MODEL-VALIDATION adds additive `TensorDescriptor::storage_geometry()` and fixes existing `QuantFormat::from_dtype(Q5_0)` without changing exhaustive enums, and adds additive native patch 0017 for real-model CPU paged-KV arithmetic parity, validated on actual NemoChonk/DeepSeek/Qwen2.5 artifacts and RTX 3050; 2027-01-01 FC-PAGED-KV-ARCHITECTURE-EXPANSION adds native patches 0018/0019 for centralized paged-KV architecture admission and GPT-NeoX flash numerical parity, validates real GPT-NeoX-20B CPU paged-KV and RTX 3050 fixture CUDA paged-KV, and documents NemoChonk fail-closed hybrid-architecture rejection). Full validation evidence: [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md), [`evidence/FC_TRANSFER_LIFECYCLE_2026-12-31/README.md`](evidence/FC_TRANSFER_LIFECYCLE_2026-12-31/README.md), [`evidence/FC_TRANSFER_RETIREMENT_2026-12-31/README.md`](evidence/FC_TRANSFER_RETIREMENT_2026-12-31/README.md), [`evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md`](evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md), [`evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md`](evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md) and [`evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md`](evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md).

This document is the consumption contract for `forge-core` (the crate
RAMforge consumes) and records the role and stability of `forge-sys` and
`forge-staging`. It does not publish a release; the repository currently has
no tags and all three crates remain at version `0.1.0`.

**Async architecture design note (2026-12-19):** no asynchronous transfer
contract, public API/ABI, contract-version constant or C layout is added or
changed by the `ASYNC-PIPELINE-ARCHITECTURE-DESIGN-2026-12-19` design
campaign. Its provider proposal and convergence status are documentation only:
see `docs/RAMFORGE_PROVIDER_CONTRACT.md` and
`docs/adr/0002-async-provider-contract-design.md`.

**FC-ASYNC-01 provider job note (2026-12-23):** the additive initial H2D
asynchronous expert-transfer job primitive is implemented under contract
version 1 (`GPU_EXPERT_TRANSFER_CONTRACT_VERSION = 1`) with completion-time
accounting and bounded history; see
[`docs/FC_ASYNC_01_EXPERT_TRANSFER.md`](FC_ASYNC_01_EXPERT_TRANSFER.md). The
native llama.cpp manifest/pin is unchanged; `forge-staging` adds additive GPU
runtime C ABI functions/accounting only. Existing public APIs, layouts and
contract versions are preserved. This does not change the design note's
non-authorization or pipeline/overlap/production readiness verdicts; manual
validation is **NOT TESTED**.

**FC-TRANSFER-LIFECYCLE hardening note (2026-12-31):** no public Rust
signature, existing C struct layout or contract version changed. Internal
`forge-staging` GPU runtime additions (`fgpu_buffer_release_retained`,
`fgpu_transfer_submit_reserved`) distinguish job-retained handle release and
job-reserved transfer submission from ordinary caller paths; exclusive
endpoint reservation is now enforced atomically in native retain and respected
by generic transfers, bindings, leases, views and host I/O. Event, generic
transfer, paged-copy and async-operation `wait_timeout` helpers reject
unrepresentable deadlines with `InvalidArgument` instead of panicking. See
[`evidence/FC_TRANSFER_LIFECYCLE_2026-12-31/README.md`](evidence/FC_TRANSFER_LIFECYCLE_2026-12-31/README.md).

**FC-TRANSFER-CANCELLATION contract note (2026-12-31):** additive
`GPU_CANCELLATION_CONTRACT_VERSION = 1` exports `GpuCancellationOutcome`,
`GpuCancellationRequest`, `GpuCancellableSubmission<T>`,
`GpuRuntime::{submit_transfer_cancellable, submit_expert_transfer_cancellable}`,
`request_cancel()` on `GpuTransfer`, `GpuExpertTransferJob`,
`GpuAsyncOperation`, `GpuAsyncTensor`, `GpuPagedKvCopyOperation`,
`GpuPagedKvCopyOperation::{request_cancel, cancel}`, and
`GpuTransfer::abandon` / `GpuExpertTransferJob::abandon`. Existing signatures,
result shapes, contract version 1 behavior, C layout and llama patch/pin are
preserved. In-flight CUDA operations cannot be interrupted; pending requests
return `CancellationRequestedNotInterruptible` and remain retained. Explicit
nonblocking background abandonment is limited to `GpuTransfer`/`GpuExpertTransferJob`;
owner-thread lease/tensor-owning ggml handles drain on Drop. See
[`evidence/FC_TRANSFER_CANCELLATION_2026-12-31/README.md`](evidence/FC_TRANSFER_CANCELLATION_2026-12-31/README.md).

**FC-TRANSFER-RETIREMENT contract note (2026-12-31):** additive
`GPU_OWNER_RETIREMENT_CONTRACT_VERSION = 1` exports `GpuOwnerRetirementQueue`,
`GpuOwnerRetirementOutcome` and `GpuOwnerRetirementObservation`. The queue is
`!Send + !Sync`, bound to its creating thread, and adds owner-thread retirement
for `GpuAsyncOperation`, `GpuAsyncTensor` and `GpuPagedKvCopyOperation` without
moving non-`Send` ggml handles across threads: `retire_*` polls completion once
and returns immediately, pending handles remain retained with all leases,
fences and memory, and `drain()`/`try_shutdown()` later release or fail-close
them only on the owner thread. Existing `Drop`, cancellation, retention and
quarantine semantics, signatures, C layout, cancellation contract version 1
and the native patch/pin are unchanged. There is no background owner-thread
drain; destroying the queue before completion falls back to existing safe
handle Drop. See
[`evidence/FC_TRANSFER_RETIREMENT_2026-12-31/README.md`](evidence/FC_TRANSFER_RETIREMENT_2026-12-31/README.md).

**FC-SESSION-RETIREMENT contract note (2026-12-31):** additive
`GPU_SESSION_RETIREMENT_CONTRACT_VERSION = 1` exports
`GpuSessionRetirementObservation` and adds `retirement_observation()` +
`try_shutdown(&mut self)` on `GpuDenseStreaming`, `GpuExpertStreaming` and
`GpuPagedKv`. Session-created handles (`matmul_bound_async`,
`mul_mat_id_selected_async`, paged `store_layer_async`/`attn_layer_async`/
`copy_block`) carry an internal session association; any
`GpuOwnerRetirementQueue` retiring those handles updates the session tracker.
Pending associated retirement makes `try_shutdown`/`shutdown` return `Busy`
without successful shutdown; failed-retained associated retirement returns
`DeviceUnavailable`; rolled-back/completed terminal retirement is clear.
`try_shutdown` is retryable and leaves the session intact on refusal; existing
`shutdown(self)` delegates through the same gate but consumes on refusal.
Existing sessions that never retire handles are unchanged; no session-owned
queue, background worker, unsafe `Send`/`Sync`, C layout, owner retirement
contract change or native patch/pin change. See
[`evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md`](evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md).

**FC-CONTEXT-RETIREMENT ownership note (2026-12-31):** no public API,
signature, C layout, contract version or native patch changed.
`Context::gpu_paged_kv_copy_block` remains an intentionally caller-owned
operation (`retirement: None`); it owns its R12 transfers/fence,
operation/read/write leases over the registered-view payloads and keepalive,
and pre-image scratch leases. `Context::drop` has no result/success API and
only tears down Context-local llama/store state, so it cannot destroy resources
retained by an unresolved operation; either Context teardown or queue
drain may occur first on the owner thread. Callers keep base `GpuBuffer`
owners alive until operation/queue terminal disposition and use
`GpuOwnerRetirementQueue`/`try_shutdown` for explicit retirement. See
[`evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md`](evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md).

**FC-REAL-MODEL-VALIDATION compatibility note (2026-12-31):** additive
`TensorDescriptor::storage_geometry()` returns checked `BlockSpec` geometry for
all `QuantFormat` formats plus MXFP4 32/17; `QuantFormat` remains an unchanged
exhaustive enum and `TensorDescriptor::quant_format()` still returns the
`QuantFormat` mapping (`Err` for MXFP4, documented/tested).
`QuantFormat::from_dtype` now maps the existing `DType::Q5_0` to the existing
`QuantFormat::Q5_0` variant (previous omission bug). Native patch 0017 changes
only `src/llama-kv-cache.cpp` paged CPU attention arithmetic to match current
`b13531` baseline kernels; no C ABI, public signature, contract version or
upstream pin change. Validated on actual NemoChonk/DeepSeek/Qwen2.5 artifacts
and RTX 3050 including real Qwen model-level CUDA paged-KV; see
[`evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md`](evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md).

**FC-PAGED-KV-ARCHITECTURE-EXPANSION compatibility note (2027-01-01):**
no public Rust API, C ABI symbol/layout, contract version, exhaustive enum or
existing signature changed. Native patch 0018 centralizes the paged-KV
architecture gate (`llama`/`qwen2`/`qwen2moe`/`gptneox`) and adds fail-closed
nextn/MTP and separate indexer/sparse-cache rejections; patch 0019 matches
baseline flash numerical accumulation for CPU paged attention. Validated on
real GPT-NeoX-20B CPU paged-KV, `tiny-gptneox.gguf` CPU/RTX 3050 CUDA paged-KV,
Qwen2.5 regressions and NemoChonk/DeepSeek fail-closed gates. See
[`evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md`](evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md).

**Current native series note (2027-01-01, N2.2/N2.3 +
FC-PAGED-FORK-01 + FC-PAGED-KV-B3 + FC-REAL-MODEL-VALIDATION +
FC-PAGED-KV-ARCHITECTURE-EXPANSION):**
pinned upstream is tag `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5`
(migrated from `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`); the
current ordered series is **19 patches / 30 changed files**, manifest SHA-256
`5db2fecc52d1099b815a346d77540f1bc68e28c0502b6a76d41f55cbabb390d0` (additive
patch 0015 populated paged-KV fork, additive patch 0016 atomic model-level
expert group bind/replace/unbind, additive patch 0017 CPU paged-attention
baseline arithmetic parity, additive patch 0018 centralized architecture gate
with GPT-NeoX and nextn/indexer rejection, additive patch 0019 flash
accumulation parity; validated 2026-12-31/2027-01-01, see
[`PAGED_KV_POPULATED_FORK.md`](PAGED_KV_POPULATED_FORK.md),
[`NATIVE_EXPERT_GROUP_ATOMICITY.md`](NATIVE_EXPERT_GROUP_ATOMICITY.md),
[`evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md`](evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md) and
[`evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md`](evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md)). N2.2/N2.3 raw
`forge-sys` mirrors/probe/layout tests were updated for target ABI drift
(`llama_context_params` 168→184 bytes with `moe_cache_size`/
`moe_cache_cpu_share` and appended `paged_kv` at 176;
`ggml_backend_dev_caps` 5→6 bytes with `fast_async_host_input`). Apart from
the additive FC-PAGED-FORK-01 and FC-PAGED-KV-B3 C symbols/contract
constants, no public `forge-core` Rust API/contract version or crate version
changed; target's serialized KV `n_rot_k`/`n_rot_v` fields are handled
internally by the paged-KV bridge. See
[`docs/evidence/N22_NATIVE_BASELINE_ADVANCEMENT_2026-12-22/`](evidence/N22_NATIVE_BASELINE_ADVANCEMENT_2026-12-22/README.md),
[`docs/evidence/FC_PAGED_FORK_01_2026-12-27/README.md`](evidence/FC_PAGED_FORK_01_2026-12-27/README.md)
and [`docs/evidence/FC_PAGED_KV_B3_2026-12-28/README.md`](evidence/FC_PAGED_KV_B3_2026-12-28/README.md).

**N2.3 provider-assurance note (2026-12-22):** the `N2.3-POST-MIGRATION-PROVIDER-ASSURANCE`
campaign changes only internal native patch 0006 batching, internal
architecture/effective-unified detection helpers and tests (manifest
`14/30`, SHA-256 `65a4b14b...`). No public `forge-core` Rust API, C ABI
symbol, contract-version constant, structure layout or crate version changed.
See
[`docs/evidence/N23_PROVIDER_ASSURANCE_2026-12-22/`](evidence/N23_PROVIDER_ASSURANCE_2026-12-22/README.md).

## 1. Crate roles and versions

| Crate | Role | Stability surface |
|---|---|---|
| `forge-core` | Safe Rust API over the pinned llama.cpp/ggml build | Primary consumption surface for RAMforge; versioned under the policy below |
| `forge-staging` | Bounded native staging buffers, CUDA transfer primitives and dynamic driver-layer GPU runtime | Advanced/backend-specific; consumed through `forge_core::staging` and safe `forge_core::gpu`; raw `gpu_driver` FFI is hidden/internal |
| `forge-sys` | Raw `unsafe extern "C"` declarations, C-layout mirrors, header/ABI probe | Implementation detail of `forge-core`; not a stable direct consumer API |

Workspace package metadata is the single source of truth for version,
edition (`2021`), license (`MIT`), repository URL, and MSRV; member crates
inherit these with `.workspace = true`. The three crate versions stay in
lockstep.

## 2. Supported contract surfaces

### Stable core (`forge-core` 0.1.x)

- **Model lifecycle and metadata:** `Model::{load, load_with_options}`,
  `ModelOptions` (`#[non_exhaustive]`, additive fields allowed), model
  metadata getters (`vocab_size`, `n_ctx_train`, `n_embd*`, `n_layer`,
  `n_head*`, `n_params`, `description`, `size_bytes`), apparent device
  placement readback (`effective_gpu_layers`, `layer_device_type`,
  `output_device_type`), `memory_breakdown`, `tensor_storage`,
  `layer_staging_plan`, and bounded `read_tensor_bytes` (quiescent model).
- **Context execution:** `Context::open`, `ContextOptions`
  (`#[non_exhaustive]`, additive options allowed), `decode`, `logits`,
  `embeddings`, `embeddings_seq`, `synchronize`, `set_n_threads`,
  `set_causal_attn`, dimension/effective-configuration getters, and
  state/sequence state size/export/import APIs.
- **Batch and memory surgery:** `BatchBuilder`, `Batch`, `SeqId`, `TokenId`,
  `Context::memory`, and `Memory` sequence operations.
- **Tokenizer and sampler:** `Tokenizer`, `EncodeOptions`, `DecodeOptions`,
  `SpecialTokens`, `SampleConfig`, `SamplerChain`.
- **Device/backend/tensor facts:** backend/device enumeration and capability
  queries, `Backend`, `Tensor`, `Graph`, `runtime::{add, ..., concat}`,
  `DType`, and `BufferType`/`Buffer` facts and owned allocations. Buffers are
  facts/allocation handles, not placement-policy objects.
- **Residency contract version 1 (Linux):** `Model::{instance_id,
  lifetime_state, residency_contract_version, release_mapping_pages,
  tensor_mappings, release_tensor_pages, prefetch_tensor_pages,
  sample_tensor_pages}`, `Context::lifetime_state`, `PageSample`,
  `PageReleaseResult`, and `ResidencyError`. Unsupported platforms and stale
  model/mapping generations return explicit errors. These APIs describe a
  between-operation quiescence boundary and never authorize intra-decode
  eviction.
- **GGUF/quant geometry:** `forge_core::gguf::inspect*`,
  `TensorDescriptor::storage_geometry`, `QuantFormat`, `block_spec`,
  `row_bytes`, `tensor_bytes`, and `DType` geometry facts with documented
  format coverage/limitations (MXFP4 32/17 inspection geometry via
  `storage_geometry`; `QuantFormat` unchanged; `Q5_0` accepted by
  `QuantFormat::from_dtype`).

### Advanced / experimental (additive, API may evolve with release notes)

- **Observation and diagnostics:** `ContextOptions::{trace, routing}`,
  `NodeDispatchOptions`, trace/routing events and summaries, and
  `Context::set_dispatch_observer`. These are bounded, CPU/pin-specific
  diagnostics and do not prove reads, page faults, future reuse, or eviction
  safety.
- **CUDA staging lifecycle:** `forge_core::staging` and the CUDA-specific
  `Context` staging methods (`stage_layer_cuda`, `staged_*`,
  `invalidate_graph`, `evict_layer_cuda`, `staging_state`, pending/standby/
  pool controls). Requires the matching native build; no generic backend
  staging abstraction is claimed yet.
- **Expert boundary (contract version 1):**
  `Model::{expert_info, expert_tensors}`,
  `Context::{bind_expert_slices, unbind_expert_slices, unbind_all_experts,
  expert_bindings, set_expert_demand_handler, clear_expert_demand_handler,
  expert_boundary_events, take_expert_boundary_events,
  clear_expert_boundary_events, expert_boundary_summary,
  expert_lifecycle_state}`, `ExpertDemandHandler`, and the `expert` module
  types. Static placement is CPU host-slab only; shared expert tensors are
  classified but not bindable; GPU/repacked binding rejects explicitly. There
  is no GPU/VRAM expert residency, device transfer, asynchronous overlap, or
  within-layer prefetch benefit claim. Handler callbacks run synchronously on
  the decode thread and must not re-enter decode/context mutation. A binding
  call from inside a demand callback is permitted only when the context is the
  sole active and in-flight context; otherwise it returns `Busy`.
- **Unified streaming execution (contract version 1, R11.8):**
  `forge_core::streaming` and root exports: `STREAMING_CONTRACT_VERSION = 1`,
  `StreamingError`, `StreamingHostBuffer` (64-byte-aligned model-owned host
  allocation), `StreamingPlacement`, `StreamingResourceKind`,
  `StreamingResourceObservation`, `StreamingBindOutcome`,
  `StreamingExecutionState`, `StreamingExpertHandler`, `StreamingExecution`,
  and `Context::{streaming_register_resource, streaming_register_dense_buffer,
  streaming_register_expert_buffer, streaming_bind_resource,
  streaming_bind_dense_buffer, streaming_bind_expert_resource,
  streaming_unbind_resource, streaming_unregister_resource,
  streaming_resources, streaming_state, streaming_resource_bytes,
  set_streaming_expert_demand_handler,
  clear_streaming_expert_demand_handler, expert_fallback_observation}` and
  `StreamingExecution::fallback_observation`. CPU-only callback-scoped dynamic
  routed-expert binding, unrepacked host dense-matrix binding consumed directly
  by native `MUL_MAT`, and unified observations over expert/dense/paged-KV
  resources. Native CPU direct consumption has `copied_bytes = 0`; legacy
  R11.4 host-slab binding and R11.7/R11.6 paged-KV APIs remain available.
  Typed `StreamingError` maps into stable `Error` prefixes (`invalid: `,
  `unsupported: `, `context error: `, `backend error: `). No GPU/VRAM/device
  streaming, async completion tokens or hidden copies are claimed. R11.9
  keeps this public API compatible while validating all seven CPU resource
  combinations and simultaneous dense+expert+paged-KV execution deterministically
  on `tiny-qwen2moe.gguf` plus real dense+experts on DeepSeek-Coder-V2-Lite;
  see [`STREAMING_EXECUTION.md`](STREAMING_EXECUTION.md),
  [`RAMFORGE_STREAMING_EXECUTION_CONTRACT.md`](RAMFORGE_STREAMING_EXECUTION_CONTRACT.md)
  and [`R11_9_CPU_COMPLETION.md`](R11_9_CPU_COMPLETION.md).
- **Paged KV boundary (contract version 1, R11.7):**
  `forge_core::paged_kv::{PagedKvFormat, PagedKvLayout, PagedKvBlockId,
  PagedKvBlockTable, PagedKvBlockMut, PagedKvBlockRef, PagedKvCapabilities,
  PagedKvTransferReport, PagedKvNativeObservation, PagedKvError,
  PagedKvHostBytes, PagedKvExecutionBlock, PagedKvExecutionState,
  PagedKvSequenceInfo}` and `Context::{paged_kv_capabilities,
  export_paged_kv, import_paged_kv, observe_paged_kv, paged_kv_enabled,
  paged_kv_configure, paged_kv_register_blocks, paged_kv_unregister_block,
  paged_kv_set_sequence, paged_kv_remove_sequence, paged_kv_sequence_info,
  paged_kv_copy_block, paged_kv_execution_state}` plus
  `ContextOptions::paged_kv` (opt-in, default false). R11.7 native CPU
  attention consumes externally supplied host paged blocks directly through the
  bound per-sequence block table (`native_attention_external_blocks = true`),
  with no contiguous KV allocation/copy during decode. The R11.6 explicit
  synchronous host copy/repack bridge remains available with its original
  semantics. Supported validated scope: CPU-only
  `llama`/`qwen2`/`qwen2moe`/`gptneox` standard single-attention homogeneous caches,
  F32/F16/BF16 host blocks, multiple sequences, shared prefix/COW, truncation
  and lifecycle validation; quantized KV, SWA/MLA/recurrent/hybrid/DSV4/PLE/
  MROPE/Alibi/soft-cap models and GPU/CUDA paged execution are explicit
  unsupported/non-claims. R11.9 patch 0008 adds `qwen2moe` eligibility. R11.8
  exposes paged blocks through the unified `streaming_resources`/
  `streaming_state` observation surface with per-block native read/write
  counters. See `docs/PAGED_KV.md`, `docs/R11_9_CPU_COMPLETION.md` and
  `docs/RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md`.
- **Provider-neutral GPU/device foundation (contract version 1, R12.0):**
  `forge_core::gpu` and root exports: `GpuRuntime`, `GpuDeviceId`,
  `GpuResourceId`, `GpuDeviceInfo`, `GpuDeviceCapabilities`, `GpuCapability`,
  `GpuBackend`, `GpuDeviceKind`, `GpuDeviceState`, `GpuDriverInfo`,
  `GpuMemoryInfo`, `GpuMemoryPlacement`, `GpuMemoryAccess`,
  `GpuMemoryOwnership`, `GpuBuffer`, `GpuBufferInfo`,
  `GpuExternalHostBuffer<'a>`, `GpuStream`, `GpuStreamKind`, `GpuStreamInfo`,
  `GpuStreamState`, `GpuSyncReport`, `GpuEvent`, `GpuEventInfo`,
  `GpuEventState`, `GpuResourceFence`, `GpuTransferRequest`,
  `GpuTransferEndpoint`, `GpuTransferDirection`, `GpuTransfer`,
  `GpuTransferReport`, `GpuLeaseMode`, `GpuResourceLease`,
  `GpuResourceKind`, `GpuStreamingBinding`, `GpuBindingInfo`,
  `GpuBindingState`, `GpuRuntimeStats`, `GpuObservation`, `GpuError`,
  `DEFAULT_GPU_BUFFER_ALIGNMENT` and
  `GPU_RUNTIME_CONTRACT_VERSION = 1`. Handles are runtime-minted opaque
  identifiers with generation checks; the safe API exposes no raw CUDA
  pointers or driver handles. `GpuError` is a typed error enum (not the
  string-backed `Error`) implementing `Display`/`Error` and `status_code()`.
  The module provides device discovery/initialization, a virtual CPU host
  device, pageable/pinned/device allocations, external host registration
  borrowed as `GpuExternalHostBuffer<'a>`, runtime-minted device views,
  ordered streams/events/fences with transitive stream-wait ordering,
  asynchronous pinned H2D/D2H/D2D, synchronous pageable H2D/D2H and H2H,
  explicit leases/bindings, strict `Busy` release/deferred drop, observations
  and safe runtime shutdown. The existing `streaming` API maps
  `StreamingResourceKind::{Dense, Expert, PagedKv}` into
  `GpuStreamingBinding` for the shared lease/observation foundation. No
  dense/expert/paged-KV CUDA kernels, GPU model execution, peer allocations or
  unified memory are claimed. Native pin and the eight-patch series were
  unchanged at R12.0 time (R12.2 later adds patch 0009). The low-level
  `forge_staging::gpu_driver` module is
  `#[doc(hidden)]` internal FFI; callers must use `forge_core::gpu` or
  `forge_core::staging`. R12.2/R12.3 later add external CUDA dense/expert
  consumption; arbitrary GPU model inference, peer allocations and unified
  memory remain unclaimed. See [`R12_0_GPU_ARCHITECTURE.md`](R12_0_GPU_ARCHITECTURE.md).
- **CUDA native backend integration (R12.1, complete via R12.1.1 / advanced):**
  `forge_core::gpu::backend` and root exports `GpuGgmlIntegration`,
  `GpuGgmlIntegrationStatus`, `GpuGgmlDeviceMapping`,
  `GpuGgmlDeviceMappingState`, `GpuGgmlIdentityMatch`, `GpuGgmlBackendCaps`,
  `GpuGgmlContextModel`, `GpuGgmlResourceContract`, `GpuGgmlSession`,
  `GpuGgmlSynchronization`; additions `GpuRuntime::{ggml_integration,
  open_ggml_backend, device_pci_bus_id}` and `GpuGgmlSession::{mapping,
  resource_contract, backend, backend_name, backend_device_type, synchronize,
  upload_tensor_from_host_buffer, download_tensor_to_host_buffer}`. Existing
  `GpuError` variants and R12.0 contract version are unchanged; missing native
  CUDA backend returns `GpuError::Unsupported`. Mapping uses PCI bus id or
  explicit ordinal-name fallback; ownership/interoperability is explicit
  (`external_device_pointer_import=false`, `shared_stream=false`,
  `shared_event_or_fence=false`, `cross_runtime_buffer_sharing=false`,
  copy-between-owners required). `GpuGgmlSession` opens the real ggml backend
  for a mapped device (including the CPU host mapping) and synchronizes on
  explicit call/drop; host↔tensor bridge copies F32 bytes only through owner
  APIs. Native patch series/pin unchanged; `forge-staging` adds
  `fgpu_device_pci_bus_id` without changing existing struct layouts;
  `forge-sys` adds internal `ggml_backend_dev_backend_reg` binding. Native CUDA
  backend build/load/execution was validated in R12.1.1 using a pre-existing
  cached CUDA 13.5.37/CMake 4.5.1 toolchain (no public API/ABI changes); see
  [`R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md`](R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md)
  and [`R12_1_1_CUDA_ENABLEMENT.md`](R12_1_1_CUDA_ENABLEMENT.md).
- **Native streaming resources and CUDA dense streaming (R12.2 / advanced):**
  `forge_core::native_streaming` exposes
  `NATIVE_STREAMING_RESOURCE_CONTRACT_VERSION = 1`,
  `NativeStreamingResourceDescriptor`, `NativeStreamingPlacement`
  (`ModelStorage`, `ExternalHost`, `ExternalHostPinned`, `ExternalDevice`),
  `NativeStreamingOwnership` (`RuntimeOwned`, `Registered`, `Borrowed`,
  `BackendOwned`), `NativeStreamingObservation`,
  `NativeStreamingResourceRef`, `NativeStreamingLeaseMode`,
  `NativeStreamingLease`, `NativeStreamingOperationLease`,
  `NativeStreamingReleaseOutcome`, `NativeStreamingState`. Root
  `GpuDenseBufferDescriptor` and `GpuDenseStreaming` provide
  `open`, `mapping`, `resource_contract`, `backend_name`, `session`,
  `cuda_ordinal`, `synchronize`, `register_dense_buffer`,
  `bind_dense_resource`, `unbind_dense_resource`, `matmul_bound`,
  `acquire_read_lease`, `acquire_operation_lease`,
  `release_dense_resource`, `resource_observation`, `resources`, `state`,
  `shutdown`. `GpuGgmlResourceContract` gains additive
  `explicit_non_owning_device_buffer_wrap` (the historical implicit
  `external_device_pointer_import`/stream/event facts remain false); existing
  contract versions and C ABI layouts are unchanged. New native patch 0009
  adds non-owning `ggml_backend_cuda_buffer_from_device_ptr` and the CUDA
  backend registry proc. Supported dense scope is contiguous rank-2 F32
  `blk.<layer>.*.weight`/`output.weight` on external R12.0 CUDA device
  buffers/views (`direct_pointer_binding_verified=true`, zero staging copy);
  quantized/repacked/mutable/other layouts were unsupported, and CUDA experts
  and CUDA paged KV were explicitly unsupported at R12.2 time (R12.3 later adds
  immutable F32 routed CUDA experts; R12.4 later adds external-device paged KV
  and native attention). Public API is single-threaded (`!Send + !Sync`), no
  raw CUDA pointer escapes, and explicit `GpuRuntime::shutdown()` returns
  `Busy` while a streaming keepalive is live. See
  [`R12_2_CUDA_DENSE_STREAMING.md`](R12_2_CUDA_DENSE_STREAMING.md) and
  [`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md).
- **CUDA dynamic expert streaming (R12.3 / advanced):** root `GpuExpertStreaming`,
  `GpuExpertBufferDescriptor`, `CUDA_EXPERT_STREAMING_CONTRACT_VERSION = 1`,
  `mul_mat_id`, `StreamingPlacement::ExternalDevice` and native flag/placement
  constants; shared `NativeStreaming*` types reused. Standalone methods:
  `open`, `register_expert_buffer`, `bind_expert_group`, `unbind_expert_group`,
  `bound_expert_ids`, `acquire_read_lease`, `acquire_operation_lease`,
  `mul_mat_id_selected`, `release_expert_resource`, `resource_observation`,
  `resources`, `state`, `synchronize`, `session`, `mapping`,
  `resource_contract`, `backend_name`, `cuda_ordinal`, `shutdown`.
  Model-level `Context::{gpu_expert_streaming_open, gpu_expert_register_buffer,
  gpu_expert_bind_group, gpu_expert_unbind_group, gpu_expert_release_buffer,
  gpu_expert_resource_observation, gpu_expert_resources, gpu_expert_state,
  gpu_expert_bound_ids}` uses the same registry and attaches external pointers
  to model routed `tensor->expert_data`; `Context::Drop` cleans up. Native
  patch 0010 adds non-owning external-expert pointer-table buffer procs and
  ggml CUDA `MUL_MAT_ID` consumption with placement validation. Supported
  scope: immutable `blk.<layer>.*_exps.weight` slices on 128-byte-aligned
  device-local CUDA buffers/views (common F32/F16/BF16/quantized descriptor
  dtypes accepted; F32 hardware-validated). Mutable/foreign/unsupported
  layouts, CPU fallback, quantized CUDA parity, CUDA paged KV (later added in
  R12.4), async expert cancellation and full arbitrary-model inference were
  unsupported at R12.3 time. Post-R12.3 clarification (2026-12-18, no contract
  version/API expansion): standalone `mul_mat_id_selected*` rejects unbound
  selected experts before native execution, while model-level `Context::decode`
  with a partial external group falls back per expert/tensor slot to
  model-owned storage (bound resources still increment native consumption
  counters); `gpu_expert_release_buffer*` synchronizes native consumption
  counters before native unregister. Callback-scoped CUDA demand-time upload/
  binding is not provided by R12.3. See
  [`R12_3_CUDA_EXPERT_STREAMING.md`](R12_3_CUDA_EXPERT_STREAMING.md) and
  [`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md).
  **FC-PAGED-KV-B3 (additive, 2026-12-28, validated 2026-12-31):**
  `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1` and native patch 0016
  add single native transactions (`llama_context_stream_bind_expert_group` /
  `llama_context_stream_unbind_expert_group`) for model-level
  `Context::gpu_expert_bind_group`/`gpu_expert_unbind_group` with staged
  Rust `ExpertStore` prepare/commit; existing signatures and layouts are
  unchanged. See
  [`NATIVE_EXPERT_GROUP_ATOMICITY.md`](NATIVE_EXPERT_GROUP_ATOMICITY.md).
- **Callback-scoped CUDA expert demand and native fallback (additive, advanced, 2026-12-19):**
  `CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION = 1`,
  `GpuExpertDemandHandler`, `GpuExpertDemandExecution<'_>`,
  `GpuExpertUploadReport`, `Context::{set_gpu_expert_demand_handler,
  clear_gpu_expert_demand_handler}`, plus fallback exports
  `ExpertFallbackObservation`, `ExpertFallbackTensorObservation`,
  `EXPERT_FALLBACK_CONTRACT_VERSION = 1`, `Context::expert_fallback_observation`,
  `StreamingExecution::fallback_observation` and
  `GpuExpertDemandExecution::fallback_observation`.
  The callback handle provides `device`, `allocate_device_buffer`,
  `upload_host_bytes` (synchronous targeted pinned-staging H2D wait, explicit
  `GpuExpertUploadReport` accounting, no hidden global sync),
  `register_expert_buffer`, `bind_expert_group`, `unbind_expert_group`,
  `unbind_expert_buffer`, `release_expert_buffer[_with_completion]`,
  `resource_observation`, `resources`, `state`, `bound_expert_ids` and
  `fallback_observation`. Demand/release run synchronously on the decode thread
  at the native expert observer boundary; resources created in a window are
  automatically rolled back/retired on error, panic, cancellation or release.
  Mutations require the sole active/in-flight context; stale resource/binding
  generations and invalid uploads/devices reject; the handle cannot escape the
  callback lifetime. Native patch 0013 adds real model-storage fallback/coverage
  counters for routed experts (CPU/CUDA `MUL_MAT_ID` fallback branches only) and
  all routed tensors are tracked once the first expert stream resource is
  registered. Hardware validation is limited to F32 `tiny-qwen2moe` on the RTX
  3050; F16/BF16/quantized callback parity and async overlap/cancellation are
  not claimed. See [`CUDA_EXPERT_DEMAND_STREAMING.md`](CUDA_EXPERT_DEMAND_STREAMING.md).
- **CUDA paged KV and native attention (R12.4 / advanced):** root
  `GpuPagedKv`, `GpuPagedKvLayout`, `GpuPagedKvLayoutDerived`,
  `GpuPagedKvBlockDescriptor`, `GpuPagedKvBlockObservation`,
  `GpuPagedKvSequenceObservation`, `GpuPagedKvOpObservation`,
  `GpuPagedKvState`, `CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION = 1`, shared
  `NativeStreaming*` types reused. Standalone methods: `open`, `layout`,
  `mapping`, `resource_contract`, `backend_name`, `session`, `cuda_ordinal`,
  `synchronize`, `register_block`, `bind_sequence`, `unbind_sequence`,
  `sequence`, `sequences`, `block_observation`, `blocks`,
  `acquire_read_lease`, `acquire_write_lease`, `acquire_operation_lease`,
  `release_block`, `store_layer`, `attn_layer`, `resource_observation`,
  `resources`, `state`, `shutdown`. Model-level
  `Context::{gpu_paged_kv_open, gpu_paged_kv_register_block,
  gpu_paged_kv_bind_sequence, gpu_paged_kv_unbind_sequence,
  gpu_paged_kv_release_block, gpu_paged_kv_resource_observation,
  gpu_paged_kv_resources, gpu_paged_kv_sequence, gpu_paged_kv_sequences,
  gpu_paged_kv_state, gpu_paged_kv_acquire_read_lease,
  gpu_paged_kv_acquire_write_lease, gpu_paged_kv_acquire_operation_lease}`
  uses the same registry on CUDA-offloaded standard-attention
  llama/qwen2/qwen2moe/gptneox models opened with `paged_kv = true`; `Context::Drop`
  cleans up. Native patch 0011 adds the optional CUDA custom-op callback,
  paged-KV descriptor/procs, metadata-only direct external-page store/attention
  kernels and llama `paged_cuda` mode. Supported scope: F32/F16/BF16 K/V,
  homogeneous GQA geometry, head_dim <= 256, equal model-level K/V dtype,
  128-byte aligned external R12.0 CUDA device blocks, multi-sequence block
  tables, COW/immutable write rejection, leases/deferred release and zero-copy
  payload accounting. CPU fallback, quantized KV, MLA/SWA/PLE/multi-position
  and mixed CPU/CUDA paged placement are explicit errors; strict Qwen2.5 Q4_0
  logit parity is not claimed (see R12.4 doc). See
  [`R12_4_CUDA_PAGED_KV_ATTENTION.md`](R12_4_CUDA_PAGED_KV_ATTENTION.md) and
  [`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md).
- **CUDA asynchronous execution foundation (R13):** root
  `GPU_ASYNC_EXECUTION_CONTRACT_VERSION = 1`, `GpuAsyncOperation`,
  `GpuAsyncTensor`, `GpuAsyncState`, `GpuHostStageReport`. Runtime:
  `GpuRuntime::stage_host_from_file`, `GpuEvent::wait_timeout`,
  `GpuResourceFence::wait_timeout`, `GpuTransfer::wait_timeout`,
  `GpuGgmlResourceContract::explicit_cuda_event_interop` (per-session mapping).
  Session/context: `GpuGgmlSession::{record_cuda_event, wait_for_cuda_event,
  record_completion_fence, wait_for_fence}` and `Context::{cuda_record_event,
  cuda_wait_for_event, cuda_record_completion_fence, cuda_wait_for_fence}`.
  Async variants: `GpuDenseStreaming::matmul_bound_async`,
  `GpuExpertStreaming::mul_mat_id_selected_async`,
  `GpuPagedKv::{store_layer_async, attn_layer_async}`. Native patch 0012 adds
  explicit CUDA event record/wait procs and single-CUDA-backend llama C API;
  streams/events remain unshared, in-flight `cancel()` returns
  `GpuError::CancellationUnsupported`, and `wait_timeout` returns
  `GpuError::NotReady` on timeout. Host staging adds `GpuError::Io`. See
  [`R13_CUDA_ASYNC_EXECUTION.md`](R13_CUDA_ASYNC_EXECUTION.md).
- **Deferred-release completion and Paged-KV ownership (R14 extension):**
  `NATIVE_STREAMING_RELEASE_COMPLETION_CONTRACT_VERSION = 1`,
  `NativeStreamingReleaseCompletion`, `NativeStreamingReleaseObservation`,
  `NativeStreamingReleaseState`, `GpuDenseStreaming::release_dense_resource_with_completion`,
  `GpuExpertStreaming::release_expert_resource_with_completion`,
  `GpuPagedKv::{release_block_with_completion, release_completion, copy_block,
  fork_sequence, cow_prepare_write, shared_blocks}`, and model-level
  `Context::{gpu_paged_kv_release_block_with_completion,
  gpu_paged_kv_release_completion, gpu_paged_kv_copy_block,
  gpu_paged_kv_fork_sequence, gpu_paged_kv_cow_prepare_write,
  gpu_paged_kv_shared_blocks, gpu_expert_release_buffer_with_completion,
  gpu_expert_release_completion}`; `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION =
  1`, `GpuPagedKvCopyOperation`, `GpuPagedKvCopyObservation`,
  `GpuPagedKvCopyState`, `GpuPagedKvCowDestination`, `GpuPagedKvCowReport`,
  `GpuPagedKvBlockObservation::{shared, mutable_private}`. D2D copies use
  R12.0 async device transfers + R13 event fences; no host staging, no RAMforge
  policy. **FC-PAGED-FORK-01 (additive):**
  `CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION = 1` expands existing
  `Context::gpu_paged_kv_fork_sequence`/`GpuPagedKv::fork_sequence` semantics
  for populated model-level sources using native patch 0015 and additive C
  symbol `llama_context_paged_kv_fork_sequence`; signature and ownership/COW
  rules unchanged, validated 2026-12-31. **FC-PAGED-KV-B2 (additive, 2026-12-28,
  no native change):** `PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION = 1`,
  `MemoryMutationPolicy`, `MemoryMutationIntegrityObservation`,
  `Context::memory_mutation_integrity()`, `Memory::{mutation_policy,
  mutation_integrity, try_clear}`, `GpuPagedKvMirrorCoherence`,
  `GpuPagedKvMirrorIntegrityObservation`,
  `Context::{gpu_paged_kv_mirror_integrity, gpu_paged_kv_sync_mirror}`. Under
  an active model-level GPU paged-KV session generic `Memory` mutations,
  legacy host paged-KV bridge mutations/state copy and generic context state
  I/O fail closed with typed errors and no native side effects; existing
  `Memory::clear` signature is preserved with documented no-op refusal, and
  provider observations/mutations validate native/mirror coherence. Validated
  2026-12-31. **FC-PAGED-KV-B3 (additive, 2026-12-28):** native patch 0016 adds
  single-call atomic model-level expert group bind/replace/unbind with staged
  Rust prepare/commit (`NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`);
  paged-KV contracts are unchanged. **FC-PAGED-KV-D08 (additive, 2026-12-28,
  no native change):** `CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1`,
  `GpuOperationSafetyState::FailedRolledBack` and transactional pre-image
  staging/verified dirty-range restoration for `copy_block` and
  `cow_prepare_write` (standalone + model-level); existing signatures,
  `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1` and C layouts preserved.
  Validated 2026-12-31 on CPU/CUDA/RTX 3050.
  **FC-PAGED-KV-D09 (additive, 2026-12-31, no native change):**
  `CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION = 1`, non-exhaustive
  `GpuPagedKvScratchObservation`,
  `GpuPagedKv::scratch_pool_observation`,
  `Context::gpu_paged_kv_scratch_pool_observation`,
  `GpuPagedKv::set_scratch_cache_limit` and
  `Context::set_gpu_paged_kv_scratch_cache_limit`; D08 pre-images reuse bounded
  per-session scratch leases without changing existing signatures/layouts,
  B1/B2/B3/D08 semantics or native provenance; validated 2026-12-31 on
  CPU/CUDA/RTX 3050. **FC-PAGED-KV-D10 (additive, 2026-12-31, no native change):**
  `CUDA_PAGED_KV_PRESSURE_RECLAMATION_CONTRACT_VERSION = 1` and additive
  `GpuPagedKvScratchObservation` counters `allocation_retries`,
  `allocation_retry_failures`, `pressure_reclaim_events`,
  `pressure_reclaimed_buffers`, `pressure_reclaimed_bytes`; on typed
  `OutOfMemory` only, idle same-device/placement cached buffers are dropped
  outside the pool lock and one bounded allocation retry is attempted.
  Active/forgotten/quarantined resources are never reclaimed; non-OOM errors
  never retry; CPU/CUDA workspace validated 2026-12-31, no real allocator-OOM
  or performance claim. See
  [`PAGED_KV_MUTATION_INTEGRITY.md`](PAGED_KV_MUTATION_INTEGRITY.md),
  [`NATIVE_EXPERT_GROUP_ATOMICITY.md`](NATIVE_EXPERT_GROUP_ATOMICITY.md),
  [`PAGED_KV_COW_BYTE_TRANSACTIONS.md`](PAGED_KV_COW_BYTE_TRANSACTIONS.md),
  [`PAGED_KV_TRANSACTIONAL_SCRATCH.md`](PAGED_KV_TRANSACTIONAL_SCRATCH.md),
  [`PAGED_KV_PRESSURE_RECLAMATION.md`](PAGED_KV_PRESSURE_RECLAMATION.md),
  [`R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md`](R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md)
  and [`PAGED_KV_POPULATED_FORK.md`](PAGED_KV_POPULATED_FORK.md).
- **R15 native operation safety (contract version 1):**
  `GPU_SAFETY_CONTRACT_VERSION = 1`, `GPU_FAILURE_MESSAGE_MAX_BYTES = 256`,
  `GpuFailure`, `GpuFailureCause`, `GpuFailureSource`, `GpuScopeHealth`,
  `GpuRecoveryRequirement`, `GpuFailureCounters`, `GpuOperationSafetyState`,
  `GpuOperationObservation`, `GpuResourceSafetyObservation`,
  `GpuDeviceSafetyObservation`, `GpuRuntimeSafetyObservation`,
  `GpuGgmlSessionSafetyObservation`, `GpuStreamingSafetyObservation`,
  `GpuContextSafetyObservation`, `GpuModelSafetyObservation`,
  `GpuProcessSafetyObservation`, `process_safety_observation`, and read-only
  `safety_observation` / `safety` methods on runtime, buffer, transfer,
  async/copy handles, session, streaming stores, Context and Model. Failed native
  operations retain leases/tensors and quarantine the narrowest justified scope,
  latching a terminal process-wide GPU safety state when completion cannot be
  proven. Drop never frees quarantined ownership; process restart is the only
  recovery. Existing exhaustive enums, C struct layouts, error prefixes and
  R13/R14 contract versions are unchanged; native patch series stays 12
  patches/29 files. R15.1 corrective fixes (same contract/version, no public API
  expansion) correct event-destroy/latch propagation, completion-failure
  retention, public Backend/Graph/session quarantine gating, Context mutator
  gating, streaming/copy counters/observations, operation timestamps/last-CUDA
  reset and quarantined Context `paged_kv_state` retention. R15 implementation
  commits: `75b7562`, `a7eacbb`, `7bc2000`, `e39fa9a`, `f4241a2`; R15.1
  corrective commits: `78462ae`, `3a1f917`, `b79288b`, `42eaa91`, `06a4ba0`,
  `134c729` (integrated on public base `c35f08b`, preserving public R13/R14
  code baseline `52dd15a`). See
  [`R15_NATIVE_OPERATION_SAFETY.md`](R15_NATIVE_OPERATION_SAFETY.md) and
  [`R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md`](R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md).
- **Asynchronous expert-transfer job primitive (FC-ASYNC-01, contract version 1):**
  root `GPU_EXPERT_TRANSFER_CONTRACT_VERSION = 1`,
  `MAX_EXPERT_TRANSFER_HISTORY = 64`, `GpuExpertTransferJob`,
  `GpuExpertTransferJobId`, `GpuExpertTransferState`,
  `GpuExpertTransferSnapshot`, `GpuExpertTransferCapabilities`,
  `GpuExpertTransferStats`, and `GpuTransferAccounting`. Runtime:
  `GpuRuntime::{submit_expert_transfer, expert_transfer_capabilities,
  expert_transfer_stats, expert_transfer_history, expert_transfer_record,
  transfer_accounting, runtime_epoch}`. Job handle:
  `{contract_version, job_id, capabilities, state, snapshot, failure,
  completion_fence, safety, query, wait, wait_timeout, cancel}`. Initial scope
  is owned runtime-minted `HostPinned` → owned writable `DeviceLocal` H2D on
  one runtime/device/owner thread; borrowed `GpuExternalHostBuffer` sources,
  views, D2H/D2D/H2H, in-flight cancellation, scheduler/publication policy and
  overlap are excluded. Submission returns `Pending`; completion requires the
  native report and provider completion fence; post-submission failure retains
  ownership and latches terminal process safety; runtime shutdown refuses
  `Busy` while unresolved jobs exist. Completion-time job/runtime byte
  accounting, dense/expert/paged async consumption counters, synchronous paged
  completion I/O promotion and bounded job/native operation history are
  included. Context CUDA event APIs validate event runtime epoch/device
  ownership before native interop. Existing public APIs, layouts and contract
  versions are unchanged; pinned native llama.cpp series/manifest identity at
  the FC-ASYNC-02 provider candidate is 14 patches / 30 files (`c6a3ac77...`;
  upstream `b13531` unchanged; see FC-ASYNC-02 evidence for exact provenance).
  FC-ASYNC-02 assurance fixes (wall-clock snapshot timestamps, pre-submission
  shutdown guard, non-wrapping job ids, coherent stats ordering, view/publication
  exclusion checks) remain within contract version 1; no public type was removed
  or renamed. See [`FC_ASYNC_01_EXPERT_TRANSFER.md`](FC_ASYNC_01_EXPERT_TRANSFER.md)
  and [`docs/evidence/FC_ASYNC_02_PROVIDER_ASSURANCE_2026-12-23/README.md`](evidence/FC_ASYNC_02_PROVIDER_ASSURANCE_2026-12-23/README.md).
- **Provider operation observation (FC-N3.5-01, additive contract version 1, 2026-12-27):**
  `CONTEXT_OPERATION_OBSERVATION_CONTRACT_VERSION = 1`,
  `ContextTimingSource`, `DecodeTiming`, `DecodeObservation`, `DecodeFailure`,
  `SynchronizeObservation`, `Context::decode_observed`,
  `Context::synchronize_observed`; and
  `GPU_EXPERT_TRANSFER_OBSERVATION_CONTRACT_VERSION = 1`,
  `GpuExpertTransferLifetimeObservation`,
  `GpuExpertTransferPhaseObservation`,
  `GpuRuntime::expert_transfer_lifetime_observation`,
  `GpuExpertTransferJob::phase_observation`. All new public types are
  `#[non_exhaustive]`; existing `Context::decode`/`synchronize`,
  `GPU_EXPERT_TRANSFER_CONTRACT_VERSION = 1`, `GpuExpertTransferStats`,
  snapshots, error prefixes, native patches/pin and C ABI are unchanged.
  Timing is explicitly forgeCORE wrapper-clock measurement (not CUDA event/kernel
  timing); unavailable phases are `None`, never inferred. `decode_observed`
  returns the original error with an immediate post-operation safety snapshot in
  `DecodeFailure`; transfer lifetime totals are distinct from bounded-history
  sums and retained-failure recovery is explicit (`ProcessRestart`, cleanup
  unsupported). See [`PROVIDER_OPERATION_OBSERVATION.md`](PROVIDER_OPERATION_OBSERVATION.md)
  and [`evidence/FC_N3_5_PROVIDER_OPERATION_OBSERVATION_2026-12-27/`](evidence/FC_N3_5_PROVIDER_OPERATION_OBSERVATION_2026-12-27/README.md).
  Validation is deferred/not executed; adopted consumer integration is not claimed.
- **Research/validation utilities:** `reference` (frozen scalar oracles, never
  executed on the inference path), `residency_experiment`, and
  `set_log_quiet`. Their behavior is documented but they are not runtime
  policy surfaces.

### Internal / not for direct consumption

- `forge-sys` raw bindings and generated `native_abi` layout constants.
- Private context/observation/debug state (`TraceState`, `DispatchState`,
  `ExpertObserverState`, raw FFI helpers) and `pub(crate)` implementation
  helpers.
- Native C API symbols in the tracked patch other than through `forge-core`.
  RAMforge/Studio must not link `forge-sys` or call llama.cpp/ggml directly.

## 3. Semver and compatibility policy

- **Pre-1.0 (`0.1.x`):** additive APIs, bug fixes, and non-breaking behavior
  corrections may ship in patch releases only when existing compiled callers
  keep working; breaking API/semantic changes bump the minor version
  (`0.2.0`). `#[non_exhaustive]` option/event/error-like structs may gain
  fields without a breaking version bump; exhaustive public enums may not.
- **1.0+:** standard semantic versioning. Removing/renaming a public item,
  changing a documented invariant, changing a native contract version, or
  making an optional feature mandatory requires a major version.
- **Contract versions:** `RESIDENCY_CONTRACT_VERSION = 1`,
  `EXPERT_CONTRACT_VERSION = 1`, `PAGED_KV_CONTRACT_VERSION = 1`,
  `STREAMING_CONTRACT_VERSION = 1`, `GPU_RUNTIME_CONTRACT_VERSION = 1` and
  `GPU_ASYNC_EXECUTION_CONTRACT_VERSION = 1` are checked against native (`llama_model_residency_contract_version`,
  `llama_model_expert_contract_version`, `llama_paged_kv_contract_version`,
  `llama_streaming_contract_version`, `fgpu_runtime_contract_version`).
  Increment these only for incompatible native semantic changes.
  The additive FC-N3.5-01 observation constants above are forgeCORE-local
  contract versions (not matched against a native version symbol) and require
  no native ABI or patch change.
- **Error compatibility:** `Error` remains a string-backed type with stable
  domain prefixes (`invalid: `, `unsupported: `, `model error: `,
  `context error: `, `decode error: `, `logits error: `, `batch error: `,
  `staging error: `, `memory error: `, `state error: `, `gguf error: `,
  `tokenizer error: `, `sample error: `, `embeddings error: `, `backend error: `).
  `ResidencyError`, `PagedKvError` and `StreamingError` are explicit enums.
  Callers may match prefixes/typed errors; changing an existing prefix is
  breaking.
- **Deprecation:** public compatibility items are removed only after a
  documented deprecation/migration window; no compatibility API is removed in
  this campaign.

## 4. MSRV policy

- The workspace MSRV is **Rust 1.88** (`rust-version` in workspace metadata),
  based on the language/library features currently used (for example
  `slice::as_chunks`, `is_multiple_of`, `offset_of!`, inline `c""` literals,
  and `OnceLock`). CI has an MSRV check in addition to the latest stable
  toolchain.
- MSRV increases are treated as a minor-version change under `0.1.x` and are
  recorded in `CHANGELOG.md` and CI; stable-toolchain support is always kept
  current.

## 5. Feature and optional-dependency policy

- There are no optional Cargo features in `0.1.0`; all crates build their
  documented CPU surface by default. Native selection is via
  `FORGE_LLAMA_DIR`/`FORGE_LLAMA_BUILD_DIR` at build/test time, not a feature
  flag.
- CUDA staging is compiled by the native build configuration, not by enabling
  a Rust feature; its public APIs return explicit unsupported errors when the
  native CUDA staging support is absent.
- Adding a feature flag (for example optional CUDA C++ build or optional
  reference oracles) must preserve the default build and be additive; removing
  a feature requires a breaking change.

## 6. Release and dependency policy

- **No release/tag has been created yet.** When releasing:
  1. confirm `cargo fmt --all -- --check`, strict Clippy, workspace tests,
     `scripts/verify.sh`, native pin/patch verification, docs/fixture checks,
     and MSRV check pass;
  2. update `CHANGELOG.md` and crate versions consistently;
  3. create an annotated semver tag on `main` only after the native pin and
     patch are verified byte-identical.
- **Dependency direction is fixed:** `Studio → RAMforge → forge-core →
  forge-staging/forge-sys → pinned llama.cpp/ggml`. No RAMforge/Studio
  dependency may enter forgeCORE. `forge-core` depends only on local workspace
  crates, `libc` (Unix), and transitively the native linkage; `forge-staging`
  uses `cc` only at build time.
- **Native dependency:** `scripts/setup-native.sh` pin
  (tag `b13531` / `517de4be6d22b2a9d6612a384d8d4520ba519cd5`, migrated from
  `v0.5.0` / `7fe450e19305b828c199d602c23a8337aaa1f03b` by N2.2) plus the tracked
  ordered series in `patches/` and `patches/native-manifest.json` are the
  source of truth. Bumping the pin requires updating the setup script/manifest,
  porting the series, re-running the header/ABI probe and full validation, and
  documenting the change; see `docs/NATIVE_BACKEND_MAINTENANCE.md`.
- **Consumer pinning:** RAMforge should pin a published forgeCORE tag/commit
  and rely on the public surface above. A local sibling `[patch]` override is
  only a development bridge and must be removed when the consumer switches to
  a published revision; forgeCORE does not depend on any consumer checkout.
- **Publishing:** crates are not published by this campaign. `cargo package`
  verification and registry metadata are release-time steps once the native
  build/link model and release artifacts are finalized.

## 7. Platform and concurrency contract

- ForgeCore handles (`Model`, `Context`, `Backend`, `Buffer`, `Tensor`,
  `Graph`, `Memory`) are single-thread/process-confined (`!Send + !Sync`).
  Callbacks run synchronously on the executing thread. No thread-safety or
  concurrent same-context cancellation guarantee is claimed; native FFI is
  not to be called concurrently on the same context.
- `Context` destruction releases native callbacks/observers before freeing the
  native context. Model-scoped static expert bindings and R11.8 streaming
  resource bindings remain owned by the native model; R11.8 external buffers
  are owned by a model-level Rust store and stay valid across context
  destruction until explicit unregister or model unload. Classic expert slabs
  are freed with the model.
- The native execution gate permits one synchronous `synchronize` boundary;
  it is not a promise of async scheduling or safe intra-decode release.

## 8. Downstream contract tests

`crates/forge-core/tests/public_api_contract.rs` exercises the public root
re-exports, option/error contracts, contract-version constants, model/context
lifetime basics, buffer facts, expert-boundary and paged-KV type surfaces, and
the R11.8 streaming surface/version/host-buffer validation using the committed
deterministic fixtures. R11.9 adds `r11_9_cpu_completion` (seven combination
matrix + lifecycle/concurrency) and `r11_9_native_cancel` without changing the
public surface. They run in the default CPU test suite and must remain green
when notification/version changes are made.

R12.2 adds shared `native_streaming` unit coverage and opt-in real CUDA dense
tests for `GpuDenseBufferDescriptor`, `GpuDenseStreaming` and the shared
`NativeStreaming*` types on top of the preserved R11/R12.x surfaces. R12.3
adds CPU `mul_mat_id`/CPU-refusal contract tests and opt-in real CUDA expert
tests (`cuda_expert_streaming_real`, 4 tests) for `GpuExpertStreaming`,
`GpuExpertBufferDescriptor`, `Context::gpu_expert_*` and the shared
`NativeStreaming*` types; the default CPU suite remains green and real CUDA
execution is ignored/opt-in as documented in `VERIFICATION.md`. The
NIGHT-DYNAMIC-EXPERT-2026-12-19 audit adds two `streaming_execution` cases
(12 total) for per-slot model-storage fallback on partial expert binding and
callback-scoped binding replacement, plus the fourth R12.3 CUDA test covering
native consumption-counter synchronization before model-level release; no
public contract version or C ABI changed. The 2026-12-19
NIGHT-CUDA-DEMAND-STREAMING campaign adds
`crates/forge-core/tests/cuda_expert_demand_streaming_real.rs` (3 opt-in RTX
3050 tests for callback upload/bind/consume/parity/corruption/replacement/
completion cleanup, failure/panic/release/sole-context rollback, and exact
partial/no-bind fallback counters) and updates `streaming_execution` fallback
assertions; native manifest/patch series was 13 patches / 29 files at that
milestone (14 after stabilization patch 0014). R12.4 adds
CPU-safe `gpu_paged_kv_cpu_contract` tests (layout validation and CPU/unpaged
refusal) and opt-in real CUDA paged-KV tests (`cuda_paged_kv_real`, 5 tests)
for `GpuPagedKv`, `GpuPagedKvLayout`, `Context::gpu_paged_kv_*` and the shared
`NativeStreaming*` types.


### R15 downstream safety contract tests

R15 adds CPU/failpoint unit coverage for bounded failure messages, epoch
monotonicity, terminal process latch, staging quarantine/resource retention,
shutdown/initialization gates, failed R13 operation retention and CPU
preservation after a GPU-only quarantine. Tests that latch process state run in
child processes. No hardware fault injection is claimed; existing real-CUDA
tests remain normal-path regressions. R15.1 adds child-process/CPU coverage for
event-destroy/native latch propagation, poll-quarantine transition latch,
post-submission completion-fence failure, public Backend/Graph/Plan CPU
preservation and GPU refusal, quarantined Context paged-KV/dispatch mutators,
idempotent copy/lease quarantine, streaming process-latch observations, plus an
opt-in RTX 3050 failed-operation wall-clock timestamp test. Historical R15
validation recorded 524 top-level passed, 0 failed, 67 ignored (the earlier 527
aggregate included three child-process result lines); R15.1 corrective
validation recorded workspace CPU **531 passed, 0 failed, 68 ignored**, strict
Clippy/rustfmt, safe RTX 3050 normal-path suites and the timestamp test 1/1.
No hardware fault injection, GPU reset, device-loss or same-process recovery
is claimed. See `docs/evidence/R15_NATIVE_OPERATION_SAFETY/` and
`docs/evidence/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS/`.

### Engineering stabilization contract tests (2026-12-19)

`ENGINEERING-STABILIZATION-HARMONIZATION` adds no public API or contract
version and no new contract-type surface. It adds RTX 3050 ignored regression
coverage in `cuda_expert_streaming_real`,
`cuda_expert_demand_streaming_real`, `cuda_paged_kv_real`,
`cuda_paged_kv_ownership_real`, `forge-staging` and the GPU foundation/async
suites for teardown ordering, pre-existing binding rollback, staging deferred
Drop/shared primary context, synchronous paged-KV lease retention and
cross-call state; unit tests cover keepalive shutdown rejection and
same-generation release-history rejection. See
[`ENGINEERING_STABILIZATION_REMEDIATION.md`](ENGINEERING_STABILIZATION_REMEDIATION.md)
and [`CROSS_REPOSITORY_CONTRACT_MATRIX.md`](CROSS_REPOSITORY_CONTRACT_MATRIX.md).
