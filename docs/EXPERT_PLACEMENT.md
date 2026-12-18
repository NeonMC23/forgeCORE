# Expert placement and streaming lifecycle

Status: **current reference** (R11.9, 2026-12-17). Complements
[`EXPERT_BOUNDARY.md`](EXPERT_BOUNDARY.md), [`STREAMING_EXECUTION.md`](STREAMING_EXECUTION.md)
and [`R11_9_CPU_COMPLETION.md`](R11_9_CPU_COMPLETION.md).

## Placement modes

| Mode | APIs | Ownership | Native use | Validation |
|---|---|---|---|---|
| Model storage (default) | none | Native model mapping | `MUL_MAT_ID` reads `src0->data + expert * nb[2]` | Baseline for all expert tests |
| Static host-slab copy (R11.4, preserved) | `Context::{bind_expert_slices, unbind_expert_slices, unbind_all_experts, expert_bindings}`, `ExpertSlice` | Copied into native/model-owned 64-byte-aligned slab at bind; caller buffer may be dropped | `MUL_MAT_ID` slot table | `expert_boundary*` tests; DeepSeek static real validation |
| Dynamic external host buffers (R11.8/R11.9) | `StreamingExpertHandler`, `StreamingExecution::{register_expert_buffer, bind_expert_resource, unbind_resource, unregister_resource}`, `Context::streaming_*` | Model-owned `StreamingHostBuffer`, kept alive until native unregister or model drop | `MUL_MAT_ID` reads bound external pointer; per-resource atomic `consume_count`; `copied_bytes = 0` | `streaming_execution`, `r11_9_cpu_completion` (including Qwen2MoE all-three), real DeepSeek dense+dynamic experts |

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
5. **Per-slot fallback:** if a selected routed expert/tensor slot is not bound
   externally at native `MUL_MAT_ID` consumption time, the CPU kernel reads
   model-owned storage for that slot even when other slots of the layer/tensor
   are externally bound. A bound resource's `consume_count > 0` proves that the
   external slice was consumed; it does not prove full external coverage of the
   layer. For full coverage, the handler must bind every selected
   `(routed tensor, unique_expert)` pair before returning from
   `on_expert_demand`. Partial binding can be intentional for hybrid
   placement.

## Supported and unsupported placement

- CPU routed `*_exps` tensors that are host-backed, contiguous, unrepacked and
  match model `n_expert` are bindable; exact slice bytes are `nb[2]`.
- Shared expert tensors (`*_shexp`) are classified/reportable but not
  externally bindable; the Qwen2MoE shared-expert branch remains model storage.
- GPU/VRAM placement, device expert transfers, repacked expert tensors,
  shared expert external binding and architectures without the native MoE
  demand boundary are explicitly unsupported.
- Real-model evidence: DeepSeek-Coder-V2-Lite dense+dynamic experts parity
  `0.000000000` with independent dense/expert corruption diffs
  `1.831229687` / `15.349809647` and zero copied bytes; deterministic
  Qwen2MoE all-three fixture (`tiny-qwen2moe.gguf`) exercises dynamic experts,
  dense external matrix and external paged KV together.
