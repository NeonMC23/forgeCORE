# RAMforge paged-KV integration contract (read-only for RAMforge)

Status: **current contract** (R11.7 CPU path, updated R11.8/R11.9/R12.0/R12.1/R12.2/R12.3/R12.4 on 2026-12-17).
This document defines the paged-KV adapter boundary RAMforge may consume. No
RAMforge file was modified while producing R11.7/R11.8/R11.9/R12.0/R12.1; RAMforge's
manager and policies remain RAMforge-owned. R11.8 adds unified resource/state
observations over the same R11.7 blocks and R11.9 extends validated
architecture eligibility to standard-attention Qwen2MoE (patch 0008); see
[`RAMFORGE_STREAMING_EXECUTION_CONTRACT.md`](RAMFORGE_STREAMING_EXECUTION_CONTRACT.md)
for dense buffers and dynamic expert resources and the combined adapter flow.

R12.0 adds a separate provider-neutral GPU/device execution foundation
(`forge_core::gpu`, real CUDA driver API via `forge-staging`) with
runtime-minted device buffers, streams/events/fences, transfers and bindings.
It leaves this paged-KV contract and R11.7/R11.9 CPU paged execution
unchanged and does not add CUDA paged attention, device KV blocks or a device
paged-KV adapter. See [`R12_0_GPU_ARCHITECTURE.md`](R12_0_GPU_ARCHITECTURE.md).

R12.1 adds the `forge_core::gpu::backend` integration boundary mapping R12.0
devices to ggml registry devices, opening owned ggml backend sessions and
stating explicit buffer/stream/event non-import limitations; R12.1.1 validated
the pinned CUDA build/load and a real ggml CUDA F32 matmul proof. No CUDA paged
attention or device KV execution is added. See
[`R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md`](R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md)
and [`R12_1_1_CUDA_ENABLEMENT.md`](R12_1_1_CUDA_ENABLEMENT.md).

R12.2 adds a shared `forge_core::native_streaming` resource lifecycle and the
first real CUDA streaming path (`GpuDenseStreaming`, contiguous F32 external
dense weights via patch 0009). At R12.2 time it did not add CUDA paged
attention, CUDA device KV blocks, device block tables or any GPU KV execution
(R12.4 later adds them below). See
[`R12_2_CUDA_DENSE_STREAMING.md`](R12_2_CUDA_DENSE_STREAMING.md) and
[`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md).

R12.3 adds external CUDA dynamic-expert streaming (`GpuExpertStreaming` /
`Context::gpu_expert_*`, patch 0010) on the same shared resource substrate
without changing this CPU paged-KV contract; at R12.3 time CUDA paged
KV/attention remained future work (R12.4 later adds it below). See
[`R12_3_CUDA_EXPERT_STREAMING.md`](R12_3_CUDA_EXPERT_STREAMING.md).

R12.4 adds **CUDA external-device paged KV and native attention** (patch
0011): standalone `GpuPagedKv` and model-level `Context::gpu_paged_kv_*`
register external R12.0 CUDA device K/V blocks, bind per-sequence
logical-to-physical block tables and run metadata-only CUDA store/attention
kernels directly over the external pages (GQA, causal mask, partial pages,
F32/F16/BF16, zero K/V payload staging copies) with generation checks,
COW/immutable rejection, leases/deferred release and native observations.
Supported model-level scope is CUDA-offloaded standard-attention
llama/qwen2/qwen2moe/gptneox with homogeneous geometry, equal K/V dtype and
`offload_kqv=true`; prefill/decode/page-boundary append, multi-sequence
isolation and remapping are validated on the RTX 3050. The CPU R11.7 contract
below is unchanged. See
[`R12_4_CUDA_PAGED_KV_ATTENTION.md`](R12_4_CUDA_PAGED_KV_ATTENTION.md) and
[`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md).

## 1. Ownership split

- **RAMforge owns:** block allocation/eviction/budget policy, prefix discovery
  and sharing policy, COW policy and allocation, request/sequence lifecycle,
  device/host tier decisions, scheduling and diagnostics presentation.
- **forgeCORE owns:** safe validation/wrapping of host and CUDA device block
  registration and per-sequence logical-to-physical block tables, native
  context/block-table binding, direct native CPU or CUDA paged KV
  store/attention execution, explicit busy/stale/unsupported errors, and
  read-only execution counters. R11.8 exposes R11.7 host blocks through unified
  `streaming_resources`/`streaming_state` observations; R12.4 exposes external
  CUDA blocks through `GpuPagedKv`/`Context::gpu_paged_kv_*` observations and
  the same shared `native_streaming` registry.
- **Pinned llama.cpp/ggml (patched series through patch 0011):** performs CPU
  or CUDA attention directly against registered external host/device blocks
  for validated `llama`/`qwen2`/`qwen2moe` standard attention; it allocates no
  internal contiguous KV buffers in paged mode and never silently falls back
  to the contiguous cache.

Dependency direction remains `RAMforge → forge-core → forge-sys → native`.
RAMforge must not call `forge-sys`/llama.cpp directly.

## 2. Capabilities and preconditions (contract version 1)

- `forge_core::PagedKvCapabilities::current()` reports
  `native_attention_external_blocks = true`, `explicit_host_copy_boundary =
  true`, `host_block_storage = true`, `device_block_storage = false`.
- Open the context with `ContextOptions { paged_kv: true, flash_attn:
  FlashAttnType::Enabled | Disabled, ... }`. `FlashAttnType::Auto` is not a
  native paged-mode error by itself, but explicit selection is recommended for
  deterministic validation; paged mode works with both enabled and disabled
  flash semantics in the validated CPU path.
- Supported scope: CPU-placed `llama`/`qwen2`/`qwen2moe`/`gptneox` standard-attention
  models (R11.9 adds `qwen2moe` via patch 0008) with homogeneous
  geometry/heads/layers, no SWA/MLA/PLE/multi-position/ALiBi/soft-cap, equal
  paged layout format in `F32`, `F16` or `BF16`, and no quantized KV formats.
  Unsupported models/KV types fail context creation with an explicit error.
- The CPU R11.7 adapter above remains host-block-only. R12.4 adds a separate
  CUDA external-device paged-KV adapter (`GpuPagedKv` standalone and
  `Context::gpu_paged_kv_*` model-level, `CUDA_PAGED_KV_STREAMING_CONTRACT_
  VERSION = 1`) for CUDA-offloaded standard-attention llama/qwen2/qwen2moe/gptneox
  models with F32/F16/BF16 K/V and 128-byte aligned external R12.0 device
  blocks; it has zero K/V payload staging copy and its own explicit scope.
  Async completion/cancellation and quantized KV remain unclaimed on both
  paths.

## 3. Adapter sequence

1. **Configure layout:** after `Context::open(..., paged_kv: true)`, call
   `Context::paged_kv_configure(&PagedKvLayout)` with the model's
   `n_layer`, `n_head_kv`, `n_head`/head dims, format and chosen `block_tokens`.
   The call validates geometry/formats against native facts and returns
   `PagedKvExecutionState`. The native context creates metadata-only KV state.
2. **Register host blocks:** allocate aligned host byte buffers per block in
   the canonical layout `[layer][slot_in_block][kv_head][head_dim]` (K and V
   separate; exact byte sizes from `PagedKvLayout`) and call
   `Context::paged_kv_register_blocks(Vec<PagedKvExecutionBlock>)`. Each block
   carries a stable nonzero `PagedKvBlockId`, generation, immutable flag and
   owned aligned buffers. Registration is rejected while execution is in flight.
   For a zero-copy external allocator path, the native C ABI
   `llama_context_paged_kv_register_blocks` accepts caller-owned pointers with
   the same stable-address lifetime contract; the safe Rust API owns the moved
   aligned buffers until unregister.
3. **Bind a sequence:** call
   `Context::paged_kv_set_sequence(seq, generation, expected_generation,
   &block_ids, committed_tokens)`. `committed_tokens` must equal the sequence's
   committed native cell count (`0` for a new sequence); `expected_generation`
   is `0` for a new table or the current table generation otherwise.
4. **Decode:** use the ordinary `Batch`/`Context::decode` path. Native attention
   writes current-token K/V into the bound external blocks and reads all
   allowed KV cells directly from those blocks. Tokens in a batch must each
   have one sequence id; multi-seq-id coupled tokens are unsupported in paged
   mode and fail cleanly.
5. **COW before mutation:** shared prefix tables can share physical block ids
   (refcounted by native sequence tables); immutable blocks and any shared
   block reject writes before attention. The manager must copy the shared block
   bytes into a private writable block (`Context::paged_kv_copy_block` reads
   bytes), register it, and replace the sequence table with a new generation.
   The previous block id remains registered until unreferenced.
6. **Truncation:** use `Memory::remove_range(seq, start, None)`, then update the
   sequence table with `paged_kv_set_sequence` using the new committed count
   and expected current generation. The fragment beyond the new count is
   ignored by attention.
7. **Release lifecycle:** `Context::synchronize()` (or any output/logits access
   that synchronizes) is required before mutation/unregister; otherwise calls
   return `PagedKvError::Inflight` (native `LLAMA_PAGED_KV_BUSY`). Remove the
   sequence table first (`paged_kv_remove_sequence`) while blocks are still
   referenced; `paged_kv_unregister_block(id, generation)` then removes the
   block and drops its host buffers. Unregistering a referenced block fails
   with native BUSY; double-release/missing block fails explicitly.
   Context drop frees native state before registered Rust buffers are dropped.

### 3.1 CUDA external-device adapter sequence (R12.4)

1. Open the context with `ContextOptions { paged_kv: true, type_k == type_v in
   F32/F16/BF16, flash_attn: Disabled | Enabled, ... }` on a fully
   CUDA-offloaded standard-attention llama/qwen2/qwen2moe/gptneox model
   (`offload_kqv=true`), then call
   `context.gpu_paged_kv_open(&runtime, device, GpuPagedKvLayout)?` with
   matching model geometry. Mixed CPU/CUDA placement, unsupported
   architectures/geometry and CPU contexts fail explicitly.
2. Allocate external R12.0 CUDA device K/V blocks (128-byte aligned, exact
   derived `block_bytes_k`/`block_bytes_v` from `layout.validate()`), register
   them with `context.gpu_paged_kv_register_block(view_k, view_v,
   GpuPagedKvBlockDescriptor::new(...))?`, and bind sequence tables with
   `context.gpu_paged_kv_bind_sequence(seq, generation, expected_generation,
   &block_ids, committed_tokens)?`. Rebind with a new generation to append
   pages or change logical-to-physical mappings.
3. Decode with the ordinary `Batch`/`Context::decode` path using sequence ids
   and positions; native CUDA custom ops store K/V into and attend over the
   external device pages. Shared mutable/immutable block writes fail with a
   decode error requiring COW; mapped block release returns `Busy`.
4. Observe via `context.gpu_paged_kv_state()`, `resources()`, `sequence()` and
   `sequences()`; counters and metadata bytes are synchronized from native
   state, `copied_bytes` stays 0. Use lease methods for in-flight accounting
   and deferred release, then unbind, release blocks and shut down with zero
   leaks.
5. For standalone direct-page use, `GpuPagedKv::{store_layer, attn_layer}`
   accepts `[head_dim, n_head_kv, n_tokens]` K/V and
   `[head_dim, n_head, n_tokens]` Q tensors on the session backend, with the
   same block/sequence/lifecycle rules and `synchronize()` before reading
   outputs or mutating external pages.


### 3.2 Context paged-copy retirement contract (FC-CONTEXT-RETIREMENT, 2026-12-31)

`Context::gpu_paged_kv_copy_block` returns a caller-owned
`GpuPagedKvCopyOperation` intentionally unassociated with a session tracker.
RAMforge/provider code must:

- keep base R12.0 `GpuBuffer` owners alive until the operation reaches
  terminal disposition (queue `try_shutdown` succeeds, or failed-retained
  quarantine requires process restart);
- retire/drain the handle on the owner thread through
  `GpuOwnerRetirementQueue` or wait/drop it explicitly; never move it across
  threads;
- treat Context teardown as local Context cleanup only (no success-result API);
  it may occur before or after owner-thread queue drain because the operation
  retains its own transfers/fence, registry leases/view payloads/keepalive and
  pre-image scratch leases. Context drop cannot destroy operation-retained
  resources; it also does not prove operation completion;
- fail closed/quarantine on failed-retained queue outcomes and do not release
  budgeted memory before provider terminal proof. No automatic background drain
  or Context retirement registry is provided.

## 4. Error and observation mapping

- `PagedKvError::{SequenceOutOfRange, InvalidLayout, InvalidTable, MissingBlock,
  DuplicateBlock, StaleGeneration, Inflight, Unsupported, Allocation,
  NativeStatus, Native}` are the safe error surface. Decode-time validation
  failures (empty/missing table, capacity, writing immutable/shared block,
  unsupported token mapping) surface as `Error::decode`; the context remains
  usable after the failed batch.
- `Context::paged_kv_execution_state()` reports native geometry, registered
  blocks, active sequences, `native_attention_paged`, `total_block_reads`
  (native paged cell-head reads) and `total_token_writes` (per-layer token
  writes). Counters prove read/write path consumption and are not throughput
  claims.
- `Context::paged_kv_sequence_info(seq)` reports table generation, committed
  tokens, capacity tokens and block count.
- **R11.8 unified observations (additive, same block state):**
  `Context::streaming_resources(None)` (or
  `Some(StreamingResourceKind::PagedKv)`) lists paged blocks with
  `resource_id` = block id, generation, immutable/bound/refcount,
  `read_count`/`write_count` (sum `consume_count == read_count`) and
  `copied_bytes = 0`; `Context::streaming_state()` reports
  `paged_registered_blocks`, `paged_active_sequences`, `paged_block_reads`,
  `paged_token_writes`, `last_table_generation`, in-flight/synchronized state
  and weight-resource totals/copy bytes. Per-block sums equal the state
  totals. All R11.7 mutation/busy/generation rules are unchanged.

## 5. Compatibility and migration from R11.6

- R11.6 APIs remain intact: `Context::{paged_kv_capabilities,
  export_paged_kv, import_paged_kv, observe_paged_kv}` and the descriptor/
  table types remain available as an explicit host copy/repack bridge for
  migration/checkpoint scenarios and as the R11.6 baseline.
- That bridge does not make native attention consume external blocks; new
  integrations should use the native paged execution APIs above for attention.
- Contexts with `paged_kv = false` preserve the ordinary contiguous path;
  contexts with `paged_kv = true` must configure and bind tables before decode.

## 6. Evidence required for RAMforge adoption

- Deterministic integration tests `paged_kv_execution` (parity, block
  boundaries, multiple sequences, shared prefix/COW, truncation, failure
  recovery, lifecycle/inflight) and `paged_kv` (R11.6 bridge regression).
- Real-model parity evidence
  `docs/evidence/R11_7_PAGED_KV/real_qwen25_1_5b_native_paged.json` (Qwen2.5-
  1.5B Q4_0 CPU, four flash/format combinations, max abs logit diff 0.0).
- Native access counters/benchmark
  `docs/evidence/R11_7_PAGED_KV/paged_kv_native_benchmark.json` and native
  patch-series manifest `patches/native-manifest.json`.
- R11.8 unified streaming/paged evidence:
  `docs/evidence/R11_8_STREAMING_EXECUTION/{streaming_native_benchmark.json,
  real_qwen25_1_5b_dense_paged.json,real_deepseek_coder_v2_lite_dynamic_experts.json}`
  and deterministic `streaming_execution` tests; no RAMforge files modified.
- R11.9 Qwen2MoE all-three deterministic + lifecycle evidence:
  `docs/R11_9_CPU_COMPLETION.md`,
  `docs/evidence/R11_9_CPU_COMPLETION/{streaming_native_benchmark.json,
  real_deepseek_coder_v2_lite_dense_experts.json}`, `r11_9_cpu_completion` and
  `r11_9_native_cancel` tests. Real Qwen2.5-1.5B dense+paged evidence remains
  valid; real all-three remains blocked by no local standard-attention MoE
  model (DeepSeek uses MLA).
- R12.4 CUDA external-device paged KV/native attention evidence:
  `docs/evidence/R12_4_CUDA_PAGED_KV_ATTENTION/` (proof, benchmark, real
  tests, capability matrix) and
  `docs/R12_4_CUDA_PAGED_KV_ATTENTION.md`. Strict logit parity is claimed on
  F32-weight tiny-qwen2moe and standalone CPU references; Qwen2.5-1.5B Q4_0
  is validated behaviorally with exact remapping equality and corruption
  proof, not strict logit parity.
