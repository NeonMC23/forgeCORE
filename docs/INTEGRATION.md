# forgeCORE ecosystem integration assessment

**Date:** 2026-12-16 (updated for R11.8/R11.9 on 2026-12-17)
**Status:** current assessment (read-only audit of RAMforge and Studio docs; no
other repository was modified).
**Companion documents:** [architecture audit](audits/FORGECORE_ARCHITECTURE_AUDIT.md),
[development roadmap](roadmap/FORGECORE_DEVELOPMENT_ROADMAP.md).

## 1. Ecosystem identities and dependency direction

```text
RAMforge Studio  →  RAMforge  →  forgeCORE  →  llama.cpp/ggml  →  hardware
```

| Repository | URL | Role |
|---|---|---|
| RAMforge Studio | <https://github.com/NeonMC23/RAMforge-Studio> | Future model-engineering environment; orchestrates tools/workflows; consumes RAMforge only |
| RAMforge | <https://github.com/NeonMC23/RAMforge> | Main runtime product and source of truth for inference policy/lifecycle/CLI/interfaces |
| forgeCORE | <https://github.com/NeonMC23/forgeCORE> | Independent foundational native abstraction over pinned llama.cpp/ggml |

Non-negotiable rules:

- forgeCORE must not depend on RAMforge or Studio (verified: no such Cargo,
  build or source dependency exists in the audited tree).
- RAMforge must not call `forge-sys`/llama.cpp/ggml FFI directly; it consumes
  `forge-core`'s safe API through its adapter (`RAMforge/crates/ramforge-runtime/src/forgecore.rs`).
- Studio must not depend on forgeCORE directly; Studio reaches execution through
  RAMforge's stable interfaces (CLI JSON, local `serve --stdio` JSON-lines,
  future versioned API). Studio-side integration strategy is documented in
  `RAMforge-Studio/docs/studio/INTEGRATION_CONTRACT.md`; canonical ecosystem map
  is `RAMforge-Studio/docs/ECOSYSTEM.md`.

## 2. Responsibility matrix

| Responsibility | forgeCORE | RAMforge | Studio |
|---|---|---|---|
| Safe FFI/ABI boundary; native handle ownership; model/context/batch/graph/device/buffer primitives | **Owns** | Consumes | No |
| llama.cpp/ggml loading/execution/tokenizer/sampler/KV/state primitives and device capability facts | **Owns** | Consumes | No |
| Native pin, protected residency patch, layout/ABI validation, native error translation | **Owns** | Must not duplicate/patch | No |
| Runtime planning, memory budgets, residency/eviction/cache/placement/prefetch/scheduling policy, calibration, supervision, CLI, stable interfaces | No | **Owns** | Consumes via RAMforge |
| Model-engineering UI/workflows, pipelines, plugins, datasets/checkpoints, experiment tracking, tool orchestration | No | No | **Owns** |
| Upstream GGUF/native model execution and kernels | Wraps via pinned native API | Owns separate richer GGUF model parser (see §4) | No |

forgeCORE explicitly does **not** own: RAMforge budgets/accounting policy,
residency/eviction scheduling, placement/device-selection policy, generation
loops/chat templates, logging/diagnostics presentation, process supervision, or
Studio workflows/plugins.

## 3. Interfaces forgeCORE provides to RAMforge

RAMforge's adapter consumes the following safe surfaces (RAMforge baseline
pinned to forgeCORE `113d30febbec9542a14460d1033fd71aaea13908`; the R11.5 host
paged KV manager is not yet wired to R11.6/R11.7/R11.8; the read-only adapter
contracts are [`RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md`](RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md)
and [`RAMFORGE_STREAMING_EXECUTION_CONTRACT.md`](RAMFORGE_STREAMING_EXECUTION_CONTRACT.md)):

| Surface | API / purpose | Stability recommendation |
|---|---|---|
| Model lifecycle & metadata | `Model::{load, load_with_options}`, `ModelOptions` (check tensors, GPU layers, split mode/devices/tensor split, `load_mode`, `use_extra_bufts`), metadata getters, `effective_gpu_layers`, `layer_device_type`, `output_device_type`, `memory_breakdown`, `tensor_storage`, `layer_staging_plan`, `read_tensor_bytes` | Stable core (additive `#[non_exhaustive]` options) |
| Context & decoding | `Context::{open, decode, logits, embeddings, embeddings_seq, set_n_threads, set_causal_attn, synchronize, state_size, export_state, import_state, seq_state_size, export_seq_state, import_seq_state}`; `ContextOptions`; `BatchBuilder`/`Batch`; `Logits`/`Embeddings` | Stable core |
| KV/memory surgery | `Context::memory`, `Memory` sequence removal/copy/keep/shift/scale/position queries | Stable core |
| Tokenization/sampling | `Tokenizer`, `EncodeOptions`, `DecodeOptions`, `SpecialTokens`; `SamplerChain`, `SampleConfig` | Stable core (current subset) |
| Device/backend facts | `enumerate_devices`, `registered_backends`, `supports_gpu_offload`, `DeviceInfo`/`DeviceType`/`DeviceCaps`/`DeviceProps`, `OpSpec`/`supports_op` | Stable core |
| Tensor/graph/runtime ops | `Backend`, `Tensor`, `Graph`, `runtime::{add,...,concat}`, `DType`, `BufferType`/`Buffer` (facts) | Stable core for documented subset; `Buffer` placement is not yet wired |
| Residency/lifetime facts | `Model::{instance_id,lifetime_state,residency_contract_version,release_mapping_pages,tensor_mappings,release_tensor_pages,prefetch_tensor_pages,sample_tensor_pages}`, `Context::lifetime_state`, `ResidencyError`, `PageSample`/`PageReleaseResult` | Stable core Linux contract version 1; platform-unsupported explicit |
| Observation/diagnostics | `ContextTraceOptions`/`TraceEvent`, `NodeDispatchOptions`/events/summary, `ExpertRoutingOptions`/observations | Experimental/advanced; diagnostics-only, CPU/pin-specific |
| Expert boundary (R11.3) | `Model::{expert_info, expert_tensors}`, `Context::{bind_expert_slices, unbind_expert_slices, unbind_all_experts, expert_bindings, set_expert_demand_handler, expert_boundary_events, expert_lifecycle_state}`, `ExpertDemandHandler` and `expert` types | Advanced contract version 1, CPU host-slab static placement and actual-demand windows; no GPU/VRAM/async/prefetch claim |
| Paged KV boundary (R11.7, preserving R11.6) | `forge_core::paged_kv` descriptors/table/errors/execution types and `Context::{paged_kv_capabilities, export_paged_kv, import_paged_kv, observe_paged_kv, paged_kv_enabled, paged_kv_configure, paged_kv_register_blocks, paged_kv_unregister_block, paged_kv_set_sequence, paged_kv_remove_sequence, paged_kv_sequence_info, paged_kv_copy_block, paged_kv_execution_state}` plus `ContextOptions::paged_kv` | Advanced contract version 1: native CPU attention directly consumes external host blocks through per-sequence block tables (no contiguous KV allocation/copy/repack in paged mode), with F32/F16/BF16, multi-sequence/prefix/COW/truncation/lifecycle validation for validated standard-attention `llama`/`qwen2`/`qwen2moe`/`gptneox`; R11.6 synchronous copy/repack bridge retained. CPU only, no quantized KV/device KV/GPU claims (`PAGED_KV.md`, `RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md`) |
| Unified streaming execution (R11.8/R11.9) | `forge_core::streaming::{StreamingHostBuffer, StreamingError, StreamingResourceKind, StreamingPlacement, StreamingResourceObservation, StreamingBindOutcome, StreamingExecutionState, StreamingExpertHandler, StreamingExecution, STREAMING_CONTRACT_VERSION}` and `Context::{streaming_register_resource, streaming_register_dense_buffer, streaming_register_expert_buffer, streaming_bind_resource, streaming_bind_dense_buffer, streaming_bind_expert_resource, streaming_unbind_resource, streaming_unregister_resource, streaming_resources, streaming_state, streaming_resource_bytes, set_streaming_expert_demand_handler, clear_streaming_expert_demand_handler}` | Advanced contract version 1: unified CPU-only external host-buffer lifecycle for dynamic routed experts, dense unrepacked matrices and R11.7/R11.9 paged-KV observations; direct native consumption with `copied_bytes = 0`, generation/busy checks, callback rollback/cleanup. R11.9 validates all seven CPU combinations and simultaneous dense+expert+paged-KV deterministically on `tiny-qwen2moe.gguf`, plus real dense+experts on DeepSeek-Coder-V2-Lite and preserved real dense+paged on Qwen2.5-1.5B. No GPU/VRAM/async claims (`STREAMING_EXECUTION.md`, `RAMFORGE_STREAMING_EXECUTION_CONTRACT.md`, `R11_9_CPU_COMPLETION.md`) |
| CUDA staging lifecycle | `Context::{stage_layer_cuda, staged_layer_info, invalidate_graph, evict_layer_cuda, staging_state, stage_layer_pending_cuda, commit_pending_cuda, commit_pending_delta_cuda, discard_pending_cuda, set_staging_pool_limit, set_staging_standby_limit, ...}` and `forge_core::staging` (`Engine`, `StagingBuffer`, direct fd reads, batch H2D) | Experimental/backend-specific; CUDA-driver-specific, requires native patch and recorded GPU validation |
| GGUF inspection / quant geometry | `forge_core::gguf` (`inspect*`), `TensorDescriptor::storage_geometry`, `QuantFormat`, `block_spec`, `row_bytes`, `tensor_bytes` | Stable strict contract; MXFP4 32/17 descriptor geometry via `storage_geometry` (`QuantFormat` exhaustive enum unchanged; Q5_0 accepted); RAMforge has separate richer parser |

## 4. Deliberate overlap and current boundary decisions

- **GGUF readers:** RAMforge `ramforge-core::gguf` remains its richer
  metadata/tokenizer parser (accepts v1, serde-friendly model info);
  forgeCORE `forge_core::gguf` is a strict payload-lazy v2/v3 structural
  inspector aligned to the pinned native contract. The split is documented in
  [`GGUF_OWNERSHIP.md`](GGUF_OWNERSHIP.md); neither delegates silently to the
  other. Follow-up decision on RAMforge adopting `forge_core::gguf` descriptor
  validation remains open and should be resolved with shared fixture parity.
- **Legacy numerical path in RAMforge:** RAMforge retains its own legacy
  executor/reference math (`ramforge-core`/earlier `ramforge-runtime`) for its
  legacy backend and validation; that is runtime-owned historical behavior,
  not a duplicate native abstraction. forgeCORE's frozen `reference/` oracles
  are validation-only.
- **Advanced residency/staging:** the native patch series, page release,
  sampling, node-dispatch and CUDA staging primitives live in forgeCORE because
  they require native API access; policy/decision-making remains in RAMforge.
  This is correct by dependency direction, but these APIs are experimental and
  must not silently become part of a stable API guarantee without consumer
  contract tests and backend generalization.

## 5. Dependency pin and compatibility state

- RAMforge consumes `forge-core` through a pinned immutable Git revision
  (`113d30febbec9542a14460d1033fd71aaea13908`) with no local sibling `[patch]`
  override; the consumer-side contract is documented in RAMforge's
  `docs/FORGECORE_INTEGRATION.md`.
- forgeCORE has no tags/releases and all crates are `0.1.0`. **FC-2** establishes
  the consumption contract in [`API_COMPATIBILITY.md`](API_COMPATIBILITY.md):
  workspace metadata/MSRV (`1.88`), stable/advanced/internal surface classes,
  semver/error/feature/release policy, and the deterministic
  `public_api_contract` test. A first release tag remains a deliberate
  release-time action, not implied by local validation.
- forgeCORE depends on no consumer repository; RAMforge should continue to pin
  verified published Git revisions and avoid permanent local paths.
- Explicit contract versions are `RESIDENCY_CONTRACT_VERSION = 1`,
  `EXPERT_CONTRACT_VERSION = 1`, `PAGED_KV_CONTRACT_VERSION = 1` and
  `STREAMING_CONTRACT_VERSION = 1` (paged covers the R11.6 copy/repack
  boundary and R11.7/R11.9 native CPU external paged execution including
  `qwen2moe` and `gptneox`; streaming covers the R11.8/R11.9 unified external weight/KV
  lifecycle and observations; native paged capability is truthfully reported
  by `PagedKvCapabilities`). No general API/backend capability negotiation
  exists yet.

## 6. Required interface discipline for future work

1. **No reverse dependencies** from forgeCORE into RAMforge or Studio.
2. **Stable vs experimental classification** in docs/API: core model/context/
   batch/tokenizer/sampler/device/tensor/residency primitives vs CUDA staging/
   observation/research utilities.
3. **Versioned releases and compatibility checks:** semver tags, CHANGELOG,
   MSRV, feature flags (at minimum optional CUDA staging/C++ build), and a
   downstream contract test against the RAMforge-consumed surface.
4. **Structured errors:** either typed error categories or documented stable
   error-domain codes; preserve existing string behavior for compatibility until
   a versioned change.
5. **Backend-neutral boundaries:** do not add new generic features as
   CUDA-only names on `Context`; introduce explicit backend-specific extension
   modules/traits when a second backend or consumer requires it.
6. **Reproducible native contract:** build-time ABI/header verification,
   tracked patch update procedure, and reproducible native setup for any
   recorded backend validation (including Vulkan if that validation is cited).
7. **GGUF ownership follow-up:** decide whether RAMforge adopts
   `forge_core::gguf` for structural descriptor validation; require shared
   fixture parity before any consolidation.
8. **No premature policy migration:** keep planning/selection/budgets/eviction
   policy in RAMforge; add forgeCORE primitives only with a concrete consumer
   design.

## 7. Cross-repository references

- RAMforge README ecosystem role:
  <https://github.com/NeonMC23/RAMforge/blob/main/README.md>
- RAMforge adapter implementation:
  <https://github.com/NeonMC23/RAMforge/blob/main/crates/ramforge-runtime/src/forgecore.rs>
- RAMforge Studio ecosystem map:
  <https://github.com/NeonMC23/RAMforge-Studio/blob/main/docs/ECOSYSTEM.md>
- RAMforge Studio integration contract:
  <https://github.com/NeonMC23/RAMforge-Studio/blob/main/docs/studio/INTEGRATION_CONTRACT.md>
- forgeCORE native runbook: [`docs/NATIVE.md`](NATIVE.md)
