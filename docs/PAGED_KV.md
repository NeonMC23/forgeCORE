# Paged KV execution and copy bridge

Status: **current reference** (R11.7 CPU contract, updated R11.8/R11.9/R12.2/R12.3/R12.4 on 2026-12-17; 2026-12-22 N2.2 baseline migration and N2.3 provider assurance; 2026-12-27 FC-PAGED-FORK-01 atomic populated model-level GPU paged-KV fork; 2026-12-28 FC-PAGED-KV-B2 mutation-integrity guards and native/mirror coherence; 2026-12-28 FC-PAGED-KV-D08 transactional copy/COW destination bytes; 2026-12-31 FC-PAGED-KV-D09 bounded transactional scratch pool; 2026-12-31 FC-PAGED-KV-D10 pressure-aware idle scratch reclamation; 2026-12-31 full B1/B2/B3/D08/D09/D10 validation on CPU/CUDA/RTX 3050; 2026-12-31 FC-REAL-MODEL-VALIDATION real Qwen2.5 parity patch 0017; 2027-01-01 FC-PAGED-KV-ARCHITECTURE-EXPANSION GPT-NeoX gate/flash-parity patches 0018-0019, NemoChonk hybrid rejection and tiny-gptneox fixture validation).

> **Architecture-expansion update (2027-01-01, FC-PAGED-KV-ARCHITECTURE-EXPANSION):**
> NemoChonk is rejected fail-closed because its actual 40-layer artifact is a
> recurrent SSM/Gated-DeltaNet + attention hybrid (32 recurrent layers with
> zero KV heads, 8 MQA attention layers, no RoPE) with a separate K-only QSA
> indexer cache (`llama_memory_hybrid_idx`); the model-level paged path is a
> single homogeneous `llama_kv_cache` and `n_head_kv()` is 0. Additive native
> patches 0018 (shared `llama_arch_supports_paged_kv` gate plus explicit
> nextn/MTP and indexer/sparse-cache rejection; adds `gptneox`) and 0019
> (baseline flash F16/F32 vector FMA accumulation and FMA softmax-sum parity)
> bring native provenance to **19 patches / 30 files** (manifest `5db2fecc...`,
> upstream `b13531` unchanged). Real GPT-NeoX-20B CPU paged-KV now matches
> `0.000000000` across flash/no-flash F16/F32; deterministic `tiny-gptneox.gguf`
> passes CPU and RTX 3050 CUDA paged-KV F32/F16/BF16; real Qwen2.5 remains
> exact. NemoChonk's next viable path is existing non-paged hybrid memory with
> CPU/CUDA placement and MoE cache; a hybrid paged-memory/indexer contract is
> separate. See
> [`evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md`](evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md).

> **Real-model validation update (2026-12-31, FC-REAL-MODEL-VALIDATION):**
> Real Qwen2.5-1.5B CPU native paged-KV exposed a current-baseline arithmetic
> divergence (flash/F16 logits off by ~0.52) not caught by the tiny fixture.
> Additive native patch 0017 fixes paged CPU attention to keep F32
> Q/softmax weights for F16 KV, use mixed F16×F32/BF16×BF16 dots, mirror the
> flash graph's F32→F16 K/V cast and accumulate flash V in F32. Real Qwen2.5
> now matches contiguous baseline `0.000000000` for flash/no-flash F16/F32
> and `streaming_native_real` combined dense+paged; RTX 3050
> `cuda_paged_kv_real` **6/0** includes the real Qwen model-level test. Real
> NemoChonk (hybrid/SSM) and DeepSeek (MLA) reject model-level paged-KV
> fail-closed as documented scope. See
> [`evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md`](evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md).

> **Validation update (2026-12-31):** the full FC-PAGED-KV series (B1/B2/B3/
> D08/D09/D10) was validated on isolated CPU and CUDA 13.5 native builds
> (16 patches/30 files on exact `b13531`) and RTX 3050: CPU and CUDA-linked
> workspace **589/0/90** each, 53 targeted GPU tests **53/0**, and
> `sh scripts/verify.sh --cuda` exit 0. See
> [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).
> Publication-time deferred/source-only statements below are superseded for
> those features; external-model Qwen2.5 test was not run (`FORGE_PAGED_KV_MODEL`
> unset), strict Clippy remains blocked by pre-existing warnings and manual
> validation is **NOT TESTED**.
Supersedes the R11.6 capability blocker while preserving the R11.6 public
copy-bridge APIs; R11.8 exposes the same external blocks through the unified
streaming resource/state observation contract ([`STREAMING_EXECUTION.md`](STREAMING_EXECUTION.md)),
and R11.9 extends validated architecture eligibility to standard-attention
Qwen2MoE ([`R11_9_CPU_COMPLETION.md`](R11_9_CPU_COMPLETION.md)).
Native pin is upstream tag `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5` (migrated by published N2.2);
native changes are isolated in the tracked patch series and manifest
([`NATIVE_BACKEND_MAINTENANCE.md`](NATIVE_BACKEND_MAINTENANCE.md),
[`patches/native-manifest.json`](../patches/native-manifest.json)).
N2.3 folded a multi-stream paged batching fix into patch 0006
(`split_simple` only for `n_stream == 1`, otherwise target `split_equal`), so
mixed multi-sequence paged batches match contiguous execution instead of
reaching the native per-stream assertion; see
[`docs/evidence/N23_PROVIDER_ASSURANCE_2026-12-22/`](evidence/N23_PROVIDER_ASSURANCE_2026-12-22/README.md).

## 1. Executive verdict

**COMPLETE for the validated R11.7 CPU scope:** native CPU attention in the
patched llama.cpp/ggml backend consumes externally managed host paged KV blocks
directly through a bound per-sequence block table, with no hidden contiguous
KV allocation, copy or repack during decode. The default contiguous path is
unchanged when paged mode is not requested. R11.6's explicit copy/repack bridge
remains available separately for migration/checkpoint scenarios.

Validated native scope:

- CPU-only `llama`/`qwen2`/`qwen2moe`/`gptneox` standard-attention models with
  homogeneous geometry and no SWA/MLA/PLE/multi-position/ALiBi/soft-cap
  extensions;
- host blocks in canonical `[layer][slot][kv_head][head_dim]` layout, F32/F16/
  BF16 equal layout format in the safe Rust API (native accepts separate
  K/V types from the same supported set);
- multiple sequences with independent block tables, shared immutable/shared
  prefix blocks with explicit COW before mutation, dynamic table updates,
  partial final blocks, truncation, failure recovery, and generation/stale/
  busy lifecycle validation;
- flash-attention enabled and disabled paths match the contiguous baseline
  bitwise on the validated deterministic and real-model cases (including
  F16/BF16 CPU dot/softmax/baseline arithmetic after native patches 0017 and 0019).

R12.1 adds the `forge_core::gpu::backend` R12.0↔ggml integration boundary
with explicit device mapping, separate buffer/stream/event ownership and safe
backend sessions/host-tensor copy bridge; R12.1.1 validated the clean pinned
CUDA build/load and real native ggml CUDA F32 matmul proof (R12.2–R12.4 scope
still excludes CUDA paged attention, device KV blocks or GPU model execution).
See
[`R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md`](R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md)
and [`R12_1_1_CUDA_ENABLEMENT.md`](R12_1_1_CUDA_ENABLEMENT.md).

R12.2 adds the shared `forge_core::native_streaming` resource substrate and
real CUDA external dense-weight streaming (`GpuDenseStreaming`, patch 0009).
R12.3 adds real CUDA external routed-expert streaming (`GpuExpertStreaming` /
`Context::gpu_expert_*`, patch 0010) on the same substrate; at R12.3 time
neither changed this CPU paged-KV cell or added CUDA paged KV/attention
(R12.4 later adds it below). See
[`R12_2_CUDA_DENSE_STREAMING.md`](R12_2_CUDA_DENSE_STREAMING.md),
[`R12_3_CUDA_EXPERT_STREAMING.md`](R12_3_CUDA_EXPERT_STREAMING.md) and
[`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md).

R12.4 adds **CUDA external-device paged KV and native attention** (patch 0011)
on the same shared registry: standalone `GpuPagedKv` and model-level
`Context::gpu_paged_kv_*` register external R12.0 CUDA device K/V blocks,
bind per-sequence logical-to-physical block tables, and run metadata-only
native CUDA store/attention kernels that read/write the external pages
directly with GQA, causal masking, partial pages, F32/F16/BF16 and zero K/V
payload staging copies. Model-level `paged_cuda` supports CUDA-offloaded
standard-attention llama/qwen2/qwen2moe/gptneox models with homogeneous geometry;
prefill, decode, incremental append across page boundaries, multi-sequence
isolation, COW/immutable rejection, remapping and leases/deferred release are
validated on the RTX 3050 (see
[`R12_4_CUDA_PAGED_KV_ATTENTION.md`](R12_4_CUDA_PAGED_KV_ATTENTION.md) and
`docs/evidence/R12_4_CUDA_PAGED_KV_ATTENTION/`). The CPU R11.7 contract above
is unchanged.

R12.0 adds a separate provider-neutral GPU/device execution foundation
(`forge_core::gpu`, real CUDA driver API via `forge-staging`) with device
buffers, streams/events/fences, transfers and `GpuStreamingBinding` resource
kinds. It does not change this paged-KV contract or add CUDA paged attention,
device KV blocks or device block tables; see
[`R12_0_GPU_ARCHITECTURE.md`](R12_0_GPU_ARCHITECTURE.md).

Explicit non-claims for the CPU R11.7 scope: no quantized KV format, no async
completion/fence guarantee, no general sparse-position or hybrid/SWA/MLA paged
memory, no throughput guarantee; the CUDA paged-KV tier added in R12.4 is
documented separately and also does not claim quantized KV, async
completion/cancellation, MLA/SWA/PLE/multi-position, mixed CPU/CUDA placement
or throughput/speedup. Unsupported configurations fail explicitly rather than
silently falling back.

## 2. Native architecture (R11.7)

`llama_context_params.paged_kv` opts in at context creation
(`ContextOptions::paged_kv = true` in forge-core). For supported models,
`llama_model::create_memory` creates `llama_kv_cache` in paged mode:

1. **Metadata-only cache:** sequence cells/positions still use
   `llama_kv_cache::v_cells`; internal contiguous K/V tensor buffers are skipped
   (no `ggml_backend_alloc_ctx_tensors_from_buft` allocation).
2. **External block registry:** `llama_context_paged_kv_register_blocks` stores
   stable caller host `k`/`v` pointers, byte sizes, block id, generation and
   immutable flag. Blocks live outside llama.cpp's contiguous cache.
3. **Per-sequence block table:** `llama_context_paged_kv_set_sequence` maps
   logical blocks to registered physical block ids with a table generation and
   refcounts. Tables cover capacity blocks; `committed_tokens` must match the
   native cell range.
4. **Direct native store and attention:** `llm_graph_context::build_attn` emits
   per-layer CPU custom ops:
   - a store op writes current-token K/V directly into
     `[layer][slot][kv_head][head_dim]` external host blocks;
   - a paged-attention op reads allowed KV cells directly from the sequence's
     block table, applies causal masking, performs attention, and writes the
     model attention output. There is no contiguous cache or copy bridge in
     this path.
   Attention arithmetic matches the contiguous CPU kernels (GGML vector dot,
   GGML softmax, F16/BF16 non-flash matrix-multiply accumulation and flash F16
   online accumulation) so validated logits match contiguous execution exactly.
5. **Validation/lifecycle:** before compute, paged ubatch validation rejects
   missing tables/blocks, capacity overrun, immutable/shared writes (COW
   required), stale mappings or unsupported token mappings. Native context
   control mutations return `LLAMA_PAGED_KV_BUSY` while a graph is in flight;
   unregister requires zero sequence references. Block ids and table
   generations reject stale/double-release handles.

Native C ABI (contract version 1, `llama_paged_kv_contract_version()`):

- `llama_context_paged_kv_configure(ctx, block_tokens)`
- `llama_context_paged_kv_register_blocks(ctx, blocks, n_blocks)`
- `llama_context_paged_kv_unregister_block(ctx, block_id, expected_generation)`
- `llama_context_paged_kv_set_sequence(ctx, seq_id, block_ids, n_blocks,
  token_count, generation, expected_generation)`
- `llama_context_paged_kv_fork_sequence(ctx, seq_id_src,
  expected_source_generation, seq_id_dst, generation,
  expected_destination_generation)` (FC-PAGED-FORK-01 / patch 0015; atomic
  populated model-level fork, additive symbol, contract version still 1)
- `llama_context_paged_kv_remove_sequence(ctx, seq_id, expected_generation)`
- `llama_context_paged_kv_state(ctx, out)` and
  `llama_context_paged_kv_sequence_info(ctx, seq_id, out)`

Status values: `OK=0`, `INVALID_ARGUMENT=-1`, `BUSY=-2`, `UNSUPPORTED=-3`,
`STALE_GENERATION=-4`, `MISSING_BLOCK=-5`, `ALLOCATION_FAILED=-6`,
`INVALID_STATE=-7`. Native structs are mirrored and ABI-probed by `forge-sys`.

### Context memory mutation integrity (FC-PAGED-KV-B2, 2026-12-28)

`PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION = 1` adds
`MemoryMutationPolicy`, `MemoryMutationIntegrityObservation`,
`Context::memory_mutation_integrity()`, `Memory::{mutation_policy,
mutation_integrity, try_clear}`, `GpuPagedKvMirrorCoherence`,
`GpuPagedKvMirrorIntegrityObservation`,
`Context::gpu_paged_kv_mirror_integrity()` and
`Context::gpu_paged_kv_sync_mirror()`.

While a model-level GPU paged-KV session is active:

- Generic `Context::memory()` mutations fail closed with typed `memory error:`
  refusals and zero native side effects (`clear` performs no native mutation
  and records the rejected attempt; `try_clear` returns the typed error);
  read-only `Memory` queries remain available.
- Legacy host paged-KV bridge mutation/export/import/observe calls and generic
  context state serialization/import fail closed before native calls.
- Provider operations and observations validate native/mirror coherence
  (registered-block/active-sequence counts, sequence generation/block count/
  capacity/committed bound, block resource generation/refcount/bound/
  immutable/size). Decode-owned committed-token lag (`mirror <= native`) is
  explicitly reported and reconciled by provider operations or
  `gpu_paged_kv_sync_mirror()`; structural disagreement fails closed with
  `GpuError::InvalidState`.
- Native provenance was unchanged for B2 (15 patches / 30 files, upstream
  `b13531`, no new C ABI symbol; subsequently FC-PAGED-KV-B3 adds additive
  native patch 0016 for model-level expert group atomicity — 16 patches /
  30 files — validated 2026-12-31 with the full campaign; see
  [`NATIVE_EXPERT_GROUP_ATOMICITY.md`](NATIVE_EXPERT_GROUP_ATOMICITY.md)).
  Validated on CPU/CUDA/RTX 3050 2026-12-31 (`native_cuda_model_paged_kv_mutation_integrity_guards`
  passed); see [`PAGED_KV_MUTATION_INTEGRITY.md`](PAGED_KV_MUTATION_INTEGRITY.md)
  and the full validation report.
- **Compile correction (2026-12-31, forgeCORE issue #25):** at public baseline
  `5e80585`, B2's borrowed operation label and two count-mismatch formatting
  calls caused five Rust compile errors (`E0521`/`E0502`) in
  `context/gpu_paged_kv.rs`. The operation-label helper now accepts `&str` and
  the count checks snapshot fields before mutating the observation; exact
  details, verdicts, public APIs/contracts and B1/B3/D08 semantics are
  unchanged. Correction `ba4c740` plus follow-up all-target test fixes
  `954bbb6` passed CPU workspace/check/Clippy/unit/contract validation on a
  separated temporary 16-patch CPU native tree; subsequent 2026-12-31 full
  validation also passed CUDA-linked workspaces and RTX 3050 suites. See
  [`evidence/FC_PAGED_KV_COMPILE_FIX_25_2026-12-31/README.md`](evidence/FC_PAGED_KV_COMPILE_FIX_25_2026-12-31/README.md)
  and [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

### Transactional copy and COW destination bytes (FC-PAGED-KV-D08, 2026-12-28)

Additive `CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1` and
`GpuOperationSafetyState::FailedRolledBack` add destination-byte transaction
semantics to `GpuPagedKv::copy_block`/`Context::gpu_paged_kv_copy_block` and
`cow_prepare_write`/`Context::gpu_paged_kv_cow_prepare_write`:

- all resources/leases are validated and acquired before any write;
  device-local K/V pre-images of every destination are staged and proven
  before commit; COW metadata commits only after all payload copies;
- failures proven quiescent restore only possibly-modified dirty ranges from
  pre-images and return the original error with exact pre-operation bytes,
  unchanged sequence block tables/refcounts/Rust mirror and
  `FailedRolledBack` safety (no quarantine); unproven quiescence or restoration
  fails closed (process latch/quarantine, retained pre-images/leases);
- `host_staging_bytes` remains 0; runtime `d2d_bytes` includes pre-image (and
  restoration on failure) copies, so successful direct-copy/single-copy COW
  D2D deltas include both pre-image and payload copies;
- existing `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1` signatures/structs
  and native 16-patch/30-file series are unchanged. Validated on CPU/CUDA/RTX
  3050 2026-12-31 (`native_cuda_paged_kv_byte_transaction_restores_destinations`
  passed); see
  [`PAGED_KV_COW_BYTE_TRANSACTIONS.md`](PAGED_KV_COW_BYTE_TRANSACTIONS.md)
  and the full validation report.

### Transactional scratch resource management (FC-PAGED-KV-D09, 2026-12-31)

Additive `CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION = 1` adds bounded
per-session reuse of D08 pre-image device-local scratch buffers (default
64 MiB / 32 idle buffers) through generic exclusive `GpuScratchPool` leases.
Compatible best-fit buffers are reused; active leases are never shared and are
held until async completion or verified restoration; full overwrite plus a
`staged` proof guard prevents stale scratch from being restored; allocation
failure returns before destination writes, and fail-closed forgotten
preimages never recycle leases. Additive
`GpuPagedKvScratchObservation` and
`GpuPagedKv::scratch_pool_observation` /
`Context::gpu_paged_kv_scratch_pool_observation` report active/cached/peak
bytes and reuse/allocation/failure/release/discard counters;
`set_scratch_cache_limit` / `set_gpu_paged_kv_scratch_cache_limit` bound or
disable the idle cache without affecting active leases. Existing public
signatures/layouts, B1/B2/B3/D08 `FailedRolledBack` versus
`FailedRetained`/`ProcessRestart` semantics and native provenance are
unchanged. CPU and CUDA-linked workspace validation plus RTX 3050 paged-KV
suites passed 2026-12-31 (see evidence); no performance/VRAM claim. See
[`PAGED_KV_TRANSACTIONAL_SCRATCH.md`](PAGED_KV_TRANSACTIONAL_SCRATCH.md)
and the full validation report.

### Pressure-aware transaction scratch reclamation (FC-PAGED-KV-D10, 2026-12-31)

Additive `CUDA_PAGED_KV_PRESSURE_RECLAMATION_CONTRACT_VERSION = 1` adds a
bounded pressure response to D09 `GpuScratchPool::acquire`: when a fresh
scratch allocation returns typed `GpuError::OutOfMemory` and idle cached
buffers exist for the same device/placement, those idle buffers are removed
under the pool lock, dropped outside the lock and one allocation retry is
attempted. Non-OOM errors and unhealthy/shutdown states do not retry; active,
forgotten, quarantined and transaction-retained resources are never in the
idle cache and are never reclaimed. `GpuPagedKvScratchObservation` adds
`allocation_retries`, `allocation_retry_failures`,
`pressure_reclaim_events`, `pressure_reclaimed_buffers` and
`pressure_reclaimed_bytes`; no existing signatures/contracts or D08/D09
staging/lease/fail-closed guarantees change. OOM-reclaim/single-retry
unit/failure-injection tests passed in CPU and CUDA-linked workspaces
2026-12-31; no real CUDA allocator-OOM pressure or measured VRAM/performance
claim. See [`PAGED_KV_PRESSURE_RECLAMATION.md`](PAGED_KV_PRESSURE_RECLAMATION.md)
and the full validation report.

### Populated model-level GPU paged-KV fork (FC-PAGED-FORK-01, 2026-12-27)

Model-level `Context::gpu_paged_kv_fork_sequence` uses the additive native
transaction `llama_context_paged_kv_fork_sequence` (patch 0015) instead of
`paged_kv_set_sequence` for fork. It shares the source block table/refs and
copies source cell/position membership to the destination with exact
source/destination generation validation, staged table/ref maps, cell/head
snapshot rollback on allocation failure, and Rust mirror source-committed-token
sync plus destination retention commit after native success. Empty and populated
sources and replacement of an existing destination mapping are supported.
`CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION = 1` is additive and the
existing ownership/streaming contract versions remain 1. The legacy
placeholder + `Context::memory().copy_seq` workaround is no longer required for
model-level CUDA paged KV and generic `Memory` surgery still carries the B2
mirror-divergence hazard. Native series is **15 patches / 30 changed files** on
unchanged pin `b13531`. Validated on CPU/CUDA/RTX 3050 2026-12-31
(`native_cuda_model_paged_kv_populated_fork` passed); see
[`PAGED_KV_POPULATED_FORK.md`](PAGED_KV_POPULATED_FORK.md),
[`evidence/FC_PAGED_FORK_01_2026-12-27/README.md`](evidence/FC_PAGED_FORK_01_2026-12-27/README.md)
and the full validation report.

## 3. Public API (`forge-core`)

R11.6 compatibility types and copy bridge remain re-exported from the crate
root and `forge_core::paged_kv`.

### Native execution surface (R11.7)

| Type / method | Purpose |
|---|---|
| `ContextOptions::paged_kv` | Opt-in flag (default `false`); true opens a native paged context requiring external blocks/tables before decode. |
| `Context::paged_kv_enabled()` | Whether this context was opened in paged mode. |
| `PagedKvHostBytes` | 8-byte-aligned owned host byte buffer (`zeroed`, `from_bytes`, `as_slice`, `as_mut_slice`) with stable heap address while registered. |
| `PagedKvExecutionBlock` | External host block descriptor: id, generation, immutable flag, aligned K/V buffers; `zeroed`/`validate`. |
| `PagedKvExecutionState` | Live geometry, formats, registered blocks, active sequences, `native_attention_paged`, total paged cell-head reads (`total_block_reads`) and per-layer token writes (`total_token_writes`). |
| `PagedKvSequenceInfo` | Sequence table generation, committed tokens, capacity tokens, block count. |
| `Context::paged_kv_configure(layout)` | Validate/configure layout once; native skips contiguous KV buffers; returns execution state. |
| `Context::paged_kv_register_blocks(blocks)` | Move host blocks into context registry and register native pointers (busy/validation checked). |
| `Context::paged_kv_unregister_block(id, generation)` | Release a block only when synchronized and unreferenced; drops host buffers. |
| `Context::paged_kv_set_sequence(seq, generation, expected_generation, ids, committed_tokens)` | Bind/replace a sequence table with generation validation; returns sequence info. |
| `Context::paged_kv_remove_sequence(seq, expected_generation)` | Remove a sequence table (after sync); releases refs; blocks remain registered. |
| `Context::paged_kv_sequence_info(seq)` | Read sequence table facts. |
| `Context::paged_kv_copy_block(id)` | Copy a registered block's metadata/bytes (for inspection or building a COW replacement block). |
| `Context::paged_kv_execution_state()` | Read live native execution state and access counters. |
| `Context::synchronize()` / `lifetime_state()` | Existing completion boundary; required before paged mutations/unregister after decode. |

`PagedKvError` now also exposes `NativeStatus { operation, status }` for
native control failures not mapped to a more specific variant; busy maps to
`Inflight`, stale table updates map to `StaleGeneration`, missing blocks to
`MissingBlock`, etc.

### R11.6 copy-bridge surface (preserved)

| Type / method | Purpose |
|---|---|
| `PAGED_KV_CONTRACT_VERSION` (`1`) | Paged-KV boundary contract version. |
| `PagedKvCapabilities` / `Context::paged_kv_capabilities()` | `native_attention_external_blocks = true`, `explicit_host_copy_boundary = true`, `host_block_storage = true`, `device_block_storage = false`. |
| `PagedKvFormat`, `PagedKvLayout`, `PagedKvBlockId`, `PagedKvBlockMapping`, `PagedKvBlockTable` | Provider-neutral format/layout/table descriptors with checked sizes and mapping lookup. |
| `PagedKvBlockMut<'a>` / `PagedKvBlockRef<'a>` | Borrowed byte slices for synchronous export/import. |
| `PagedKvTransferReport`, `PagedKvCompletion`, `PagedKvNativeObservation` | Copy-bridge byte/token counts and observation; `native_attention_consumed`/`native_attention_paged` remain `false` for copy-bridge calls because that operation itself copies rather than consuming blocks in attention. |
| `Context::export_paged_kv` / `Context::import_paged_kv` | Explicit synchronous native sequence-state copy/repack bridge (R11.6 semantics preserved). |
| `Context::observe_paged_kv` | R11.6 native sequence bounds/observation for the copy bridge. |

### Canonical block layout

Each physical block owns separate K and V host byte buffers of exact sizes:

```text
n_layer * block_tokens * n_kv_head * head_dim_side * element_bytes
```

Row order within each side is `[layer][slot_in_block][kv_head][head_dim]`.
No allocation, eviction, budget or prefix policy lives in forgeCORE; callers
own block supply, COW policy and release decisions.

## 4. Supported format/model preconditions

- CPU-placed `llama`/`qwen2` standard single-attention cache only; every model
  layer must own a homogeneous KV entry.
- Equal layout format in `{F32, F16, BF16}` via the safe Rust API; quantized KV
  types are rejected at context creation. Native direct API accepts separate
  K/V types from the same supported set.
- No SWA/dual-SWA, MLA, PLE, multi-position (MROPE/IMROPE), ALiBi, attention
  logit soft-capping, hybrid/recurrent/DSV4/MSA/DSA memory, or device KV tier.
- Batches in paged mode require one sequence id per token; coupled multi-seq-id
  tokens are rejected during paged ubatch validation.
- Blocks must be registered and the sequence table bound before decode;
  committed token positions and native cells must stay consistent.

## 5. Lifecycle, COW, truncation and failure semantics

- **Multiple sequences:** each sequence has its own block table; different
  tables can map to different physical blocks. Sequence 0 and sequence 1 tests
  also show independent logits matching contiguous baselines.
- **Shared prefix/COW:** On the R11.7 host paged-KV path, `Memory::copy_seq`
  (after `synchronize`) copies native cell metadata and shares paged block
  refs. On the model-level CUDA external paged-KV path, use
  `Context::gpu_paged_kv_fork_sequence` (FC-PAGED-FORK-01 provider-owned native
  fork for populated sources; do not use generic `Memory` mutation). Writing
  into an immutable block or any block referenced by more than one sequence
  fails before mutation. The caller creates/registers a private copy of the
  shared block bytes, replaces the sequence table with a new generation and
  expected old generation, then appends; immutable shared prefix blocks remain
  readable. Attempting to write a fresh sequence into an immutable block fails
  cleanly without consuming a native cell.
- **Dynamic updates:** `paged_kv_set_sequence` can expand capacity or replace
  mappings between decodes with generation checks; stale `expected_generation`
  is rejected and leaves the existing table intact.
- **Truncation:** `Memory::remove_range` truncates native cells; update the
  table with `paged_kv_set_sequence` at the new committed count. Attention only
  reads committed cells, so stale bytes past the count are ignored.
- **Failure recovery:** missing table, capacity overflow, immutable/shared
  writes and invalid mappings fail decode cleanly; the context remains usable
  after rebinding/expanding the table. Missing table/capacity failures leave
  committed token count unchanged.
- **Completion/release gate:** decode returns while native execution may still
  be in flight; `paged_kv_*` mutations and release return `Inflight`/BUSY until
  `synchronize()`/logits access completes execution. Unregister while a
  sequence references a block is rejected; double-release/use of an
  unregistered block is rejected explicitly.
- **Context drop:** native context is freed before registered Rust host buffers
  are dropped; native retains no pointers after unregister/context free.

## 6. Validation and evidence

Deterministic CPU tests (`crates/forge-core/tests/paged_kv_execution.rs`,
committed `tiny-llama.gguf` fixture):

- contiguous-vs-paged parity for F32/F16/BF16 with flash enabled and disabled
  across prompt + incremental next token;
- multiple block boundaries and partial final block, including untouched unused
  slots in external host buffers;
- multiple sequences with distinct block tables;
- shared prefix via `copy_seq`, COW replacement, immutable prefix/read-only and
  immutable write rejection;
- dynamic table update, stale generation rejection and truncation/re-append;
- failure recovery (missing table, capacity overflow, rebind) and block
  lifecycle (busy/in-flight, refs, unregister, double release, missing block);
- direct external-block writes and native read/write counters, block-table
  reorder changing attention output (proves table consumption), mixed
  multi-sequence unequal-length batches in split and unified modes with mixed
  continuation (parity per token and lifecycle), and unsupported
  architecture/KV-type explicit rejection.

R11.6 regression (`crates/forge-core/tests/paged_kv.rs`, 8 tests) and unit
tests remain green. R11.4 expert-boundary tests remain green; paged mode
rejects non-llama/qwen2/MoE models explicitly rather than interfering with the
expert boundary.

Real-model opt-in validation (`crates/forge-core/tests/paged_kv_native_real.rs`,
local Qwen2.5-1.5B-Instruct Q4_0, CPU, MmapNoPrefetch, no repacking, 4 threads,
prompt "The capital of France is", 5 tokens, `block_tokens=4`, 2 blocks):

| Case | Prompt max abs diff | Next-token max abs diff |
|---|---|---|
| flash attention / F16 blocks | `0.000000000` | `0.000000000` |
| flash attention / F32 blocks | `0.000000000` | `0.000000000` |
| non-flash / F16 blocks | `0.000000000` | `0.000000000` |
| non-flash / F32 blocks | `0.000000000` | `0.000000000` |

Evidence:
- [`docs/evidence/R11_7_PAGED_KV/real_qwen25_1_5b_native_paged.json`](evidence/R11_7_PAGED_KV/real_qwen25_1_5b_native_paged.json)
- [`docs/evidence/R11_7_PAGED_KV/paged_kv_native_benchmark.json`](evidence/R11_7_PAGED_KV/paged_kv_native_benchmark.json)
- R11.6 baseline evidence remains under `docs/evidence/R11_6_PAGED_KV/`.

Microbenchmark (`cargo run --quiet -p forge-core --example
paged_kv_native_bench --locked`, Intel i5-11400H, CPU, tiny-llama fixture,
F16/no-flash, 200 incremental decode-next samples plus 1000 table updates)
reports contiguous vs paged decode-next timings, prompt/next parity, block
counters and notes. It is a correctness-oriented microbenchmark, not a
throughput claim for larger models.

## 6b. R11.8 unified resource observations

R11.8 adds no change to the R11.7 paged-KV configuration, block-table or
lifecycle APIs. Registered paged blocks are now also enumerated by
`Context::streaming_resources(None)` /
`Context::streaming_resources(Some(StreamingResourceKind::PagedKv))` as
`StreamingResourceObservation` values with `resource_id` (block id),
`resource_generation`, `binding_generation` (last table generation),
`byte_size`, `immutable`, `bound`, `ref_count`, `read_count`, `write_count`,
`consume_count == read_count`, `placement = ExternalHost` and
`copied_bytes = 0`. Per-block counts are read from native atomic counters in
`llama_kv_cache`; their sums equal the unified
`StreamingExecutionState::{paged_block_reads, paged_token_writes}`, which also
reports registered/active counts and weight-consumption totals. **Verified:**
`streaming_execution::combined_external_paged_kv_and_dense_weight_execution_observes_both_resources`
and opt-in `streaming_native_real` (Qwen2.5-1.5B Q4_0 dense external layer
matrix + external paged blocks; four flash/format cases, max abs diff
`0.000000000`, both categories' consume/read/write counters positive).
Evidence is under `docs/evidence/R11_8_STREAMING_EXECUTION/`; R11.7 evidence
under `docs/evidence/R11_7_PAGED_KV/` remains valid. Paged mutation busy rules
and R11.6 bridge semantics are unchanged.

## 6c. R11.9 Qwen2MoE paged-KV eligibility

Patch `0008` extends the paged-KV architecture gate in
`llama_model::create_memory` and `llama_kv_cache` to `LLM_ARCH_QWEN2MOE`
while retaining every standard-attention/homogeneity/CPU/format check. The
deterministic `tiny-qwen2moe.gguf` fixture uses Qwen2MoE standard GQA
attention plus routed/shared MoE FFNs to exercise external dense matrices,
dynamic external experts and external paged KV blocks simultaneously. Native
parity on prompt + two autoregressive steps is `0.000000000` for F32/no-flash,
F16/flash and BF16/no-flash; external KV block swap after prompt changes
attention logits by `0.020414352`; paged block read/write sums match unified
state counters; copied bytes are zero. See
[`R11_9_CPU_COMPLETION.md`](R11_9_CPU_COMPLETION.md) and
`docs/evidence/R11_9_CPU_COMPLETION/`.

## 7. Contract coverage status

| Item | R11.7 status |
|---|---|
| P1 native attention consumption of external paged KV | **Achieved** for validated CPU llama/qwen2/qwen2moe/gptneox standard-attention scope; direct external-block custom store + attention ops, no contiguous cache/repack; bitwise parity on validated F32/F16/BF16, real Qwen, real GPT-NeoX, and deterministic Qwen2MoE all-three/GPT-NeoX cases. |
| P2 append/read/truncate | **Achieved:** incremental decode writes external blocks dynamically through the bound table; partial final blocks; truncation + table update; stale/generation/capacity failure tests. |
| P3 sharing/COW/lifecycle | **Achieved:** independent multi-sequence tables, shared prefix refs, explicit COW, immutable rejection, completion/EBUSY gate, refcounted release and double-release rejection. |
| P4 observation | **Achieved for facts:** execution state reports geometry, registered/active counts, native paged flag and read/write counters; no fabricated VRAM/device residency. |
| P5 device KV tier/transfer | **Not implemented / not claimed** (`device_block_storage=false`); host blocks only. |
| P6 additional/quantized formats | **Not implemented:** F32/F16/BF16 only; quantized KV rejected explicitly. |

## 8. Explicit limitations / non-claims

- R11.7 CPU paged execution contract (below) does not itself add CUDA paged
  attention or device blocks; R12.4 adds a separate CUDA external-device
  paged-KV/native-attention path with its own validated scope and non-claims
  (no quantized KV, no MLA/SWA/PLE/multi-position, no mixed placement, no
  async completion/cancellation, no cross-device transfer and no speedup
  claim).
- No quantized KV formats, no hybrid/SWA/MLA/recurrent/DSV4/PLE/MROPE/Alibi/
  soft-cap models. DeepSeek-Coder-V2-Lite (`deepseek2`, MLA) remains outside
  validated paged-KV scope; see [`R11_9_CPU_COMPLETION.md`](R11_9_CPU_COMPLETION.md)
  for the exact MLA work required for real all-three validation.
- Host block management, eviction, prefix deduplication policy, COW decision
  and budgets remain external (RAMforge); forgeCORE validates and executes.
- No throughput/long-context performance claim; the benchmark is a tiny
  fixture correctness-oriented microbenchmark.
- R11.6 explicit host copy/repack bridge remains a separate synchronous bridge
  and is not used by R11.7 native paged attention during decode.

See [`RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md`](RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md)
for the read-only RAMforge paged-KV adapter contract, and
[`RAMFORGE_STREAMING_EXECUTION_CONTRACT.md`](RAMFORGE_STREAMING_EXECUTION_CONTRACT.md)
for the R11.8 unified streaming/paged observation adapter contract.
