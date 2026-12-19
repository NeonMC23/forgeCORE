# Expert placement and streaming lifecycle

Status: **current reference** (R11.9, extended 2026-12-19 with callback-scoped
CUDA demand and native fallback accounting). Complements
[`EXPERT_BOUNDARY.md`](EXPERT_BOUNDARY.md), [`STREAMING_EXECUTION.md`](STREAMING_EXECUTION.md),
[`CUDA_EXPERT_DEMAND_STREAMING.md`](CUDA_EXPERT_DEMAND_STREAMING.md) and
[`R11_9_CPU_COMPLETION.md`](R11_9_CPU_COMPLETION.md).

## Placement modes

| Mode | APIs | Ownership | Native use | Validation |
|---|---|---|---|---|
| Model storage (default) | none | Native model mapping | `MUL_MAT_ID` reads `src0->data + expert * nb[2]` | Baseline for all expert tests |
| Static host-slab copy (R11.4, preserved) | `Context::{bind_expert_slices, unbind_expert_slices, unbind_all_experts, expert_bindings}`, `ExpertSlice` | Copied into native/model-owned 64-byte-aligned slab at bind; caller buffer may be dropped | `MUL_MAT_ID` slot table | `expert_boundary*` tests; DeepSeek static real validation |
| Dynamic external host buffers (R11.8/R11.9) | `StreamingExpertHandler`, `StreamingExecution::{register_expert_buffer, bind_expert_resource, unbind_resource, unregister_resource}`, `Context::streaming_*` | Model-owned `StreamingHostBuffer`, kept alive until native unregister or model drop | `MUL_MAT_ID` reads bound external pointer; per-resource atomic `consume_count`; `copied_bytes = 0` | `streaming_execution`, `r11_9_cpu_completion` (including Qwen2MoE all-three), real DeepSeek dense+dynamic experts |
| Callback-scoped CUDA external device buffers (2026-12-19) | `GpuExpertDemandHandler`, `GpuExpertDemandExecution<'_>`, `Context::set_gpu_expert_demand_handler`/`clear_gpu_expert_demand_handler`, `Context::gpu_expert_*` | R12.0 device allocation/view owned by caller; registered view/registry payload retained until native unregister; callback window resources auto-cleaned | Native CUDA `MUL_MAT_ID` reads bound external pointer; per-resource atomic `consume_count`; `copied_bytes = 0`; explicit targeted H2D upload report | `cuda_expert_demand_streaming_real` (3/3 RTX 3050 F32 tiny-qwen2moe), `streaming_execution` fallback assertions |

Static R11.4 slabs remain available and conflict-checked against streaming
expert bindings; the two modes cannot bind the same `(tensor, expert)` slot
simultaneously.

## Dynamic demand lifecycle (R11.9)

1. Native top-k executes for a MoE layer (`ffn_moe_topk-<layer>`), then the
   observer invokes `StreamingExpertHandler::on_expert_demand` with actual
   selected/unique expert ids, layer, token count and execution generation.
2. The handler obtains the actual selected routed slices into aligned
   `StreamingHostBuffer`s and calls `StreamingExecution::{register_expert_buffer,
   bind_expert_resource}` for those experts/tensors only (no full-expert-set
   prefetch or copy requirement). Native `MUL_MAT_ID` consumes the external
   pointer and increments `consume_count` on worker 0.
3. After the routed output node (`ffn_moe_out-<layer>`), `on_expert_release`
   observes resource identity/consume counts and unbinds/unregisters
   resources. The Rust trampoline automatically rolls back resources created
   during failed/panicked demand and retires remaining window resources after
   release error/panic/cancellation.
4. Callback-scoped mutations are allowed only for the sole active and in-flight
   context; other concurrent contexts or non-quiescent mutations return
   `Busy` without changing bindings. Raw cancellation after demand returns
   `Cancelled`, retires resources, and leaves the context retryable
   (`r11_9_native_cancel`).
5. **Per-slot fallback and native counters:** if a selected routed
   expert/tensor slot is not bound externally at native `MUL_MAT_ID`
   consumption time, the CPU or CUDA kernel reads model-owned storage for that
   slot even when other slots of the layer/tensor are externally bound. A
   bound resource's `consume_count > 0` proves that the external slice was
   consumed; it does not prove full external coverage of the layer. Patch 0013
   adds actual model-storage fallback counters (`EXPERT_FALLBACK_CONTRACT_VERSION
   = 1`): `Context::expert_fallback_observation`,
   `StreamingExecution::fallback_observation` and
   `GpuExpertDemandExecution::fallback_observation` report per-tensor
   `fallback_consumptions`/`fallback_bytes` plus current `bound_experts`/`total_experts`.
   Counters increment only on actual CPU/CUDA fallback branches and never for
   externally bound slots. For full coverage, the handler must bind every
   selected `(routed tensor, unique_expert)` pair before returning from
   `on_expert_demand`; partial binding can be intentional for hybrid placement.

## Callback-scoped CUDA demand (2026-12-19)

`Context::gpu_expert_streaming_open` + `Context::set_gpu_expert_demand_handler`
install the synchronous CUDA demand contract. Demand callbacks run on the
decode thread after actual top-k synchronization and before routed CUDA
`MUL_MAT_ID`; release callbacks run after routed output or cancellation. The
callback handle supports device allocation, synchronous targeted pinned-staging
H2D upload (`GpuExpertUploadReport` separate from `copied_bytes = 0`), register/
bind/unbind/release-with-completion, diagnostics and `fallback_observation`.
Callback-created resources are auto-rolled back/retired on demand error, panic,
release error/panic or cancellation; stale generations, invalid uploads and
non-sole-context mutation reject. Validated scope is F32 `tiny-qwen2moe` on
RTX 3050; F16/BF16/quantized callback parity and async overlap/cancellation are
not claimed. See [`CUDA_EXPERT_DEMAND_STREAMING.md`](CUDA_EXPERT_DEMAND_STREAMING.md).

## Supported and unsupported placement

- CPU routed `*_exps` tensors that are host-backed, contiguous, unrepacked and
  match model `n_expert` are bindable; exact slice bytes are `nb[2]`.
- Shared expert tensors (`*_shexp`) are classified/reportable but not
  externally bindable; the Qwen2MoE shared-expert branch remains model storage.
- Standalone R12.3 GPU/VRAM placement at a quiescent boundary is supported
  via `GpuExpertStreaming`/`Context::gpu_expert_*`; callback-scoped CUDA
  demand execution requires the matching decoder path and sole active/in-flight
  context. Repacked expert tensors, shared expert external binding, F16/BF16/
  quantized callback parity and architectures without the native MoE demand
  boundary are explicitly unsupported/not validated.
- Real-model evidence: DeepSeek-Coder-V2-Lite dense+dynamic experts parity
  `0.000000000` with independent dense/expert corruption diffs
  `1.831229687` / `15.349809647` and zero copied bytes; deterministic
  Qwen2MoE all-three fixture (`tiny-qwen2moe.gguf`) exercises dynamic experts,
  dense external matrix and external paged KV together.
