# Paged KV boundary and explicit native copy bridge (R11.6)

Status: **current reference** (R11.6, 2026-12-16). Native pin and protected
patch are unchanged (`v0.5.0`, `7fe450e19305b828c199d602c23a8337aaa1f03b`;
`patches/llama-model-residency.patch`). No llama.cpp/ggml source modification
was made for this milestone.

## 1. Executive verdict

**PARTIALLY COMPLETE — native PagedAttention is NOT implemented.**

The pinned native backend cannot consume externally managed paged KV blocks
during attention execution without a native source/graph/kernel change. forgeCORE
therefore does **not** expose or claim native PagedAttention. What R11.6
delivers is the strongest honest, safe and reusable boundary supported by the
pinned public C API:

1. a provider-neutral, validated **paged KV descriptor and block-table
   contract** matching an external manager's host block ownership model;
2. an explicit, synchronous **native sequence-state copy/repack bridge**
   (`Context::export_paged_kv` / `Context::import_paged_kv`) between caller-owned
   host paged blocks and native sequence KV state via the public
   `llama_state_seq_get_data` / `llama_state_seq_set_data` APIs;
3. truthful native observation (`Context::observe_paged_kv`) and capability
   reporting (`PagedKvCapabilities`), explicitly distinguishing the copy
   boundary from native paged-attention consumption.

Native attention still reads only the context-owned contiguous KV cache in
both the contiguous and copy-bridge paths. The copy bridge is useful for
external paged backing/migration/checkpoint-style ownership experiments and for
a well-defined future consumer contract, but it is not a paged-attention
engine and does not claim an inference-throughput improvement.

## 2. Backend capability audit (pinned revision)

Inspected `/home/neon/Documents/CODE LOCAL/forge/native/src` at
`7fe450e19305b828c199d602c23a8337aaa1f03b` (with the protected residency patch
applied):

- `llama_context_params` (`include/llama.h`) has no external KV buffer,
  block-table, provider callback or external KV-memory hook. `ctx_other` is a
  model-specific context sharing/linking hook (e.g. assistant/draft models), not
  an external block-storage interface.
- The internal memory abstraction (`src/llama-memory.h`) is C++-only. Its
  `llama_memory_i::init_batch`/`launch` flow computes internal slot indices and
  graph views; the public C API exposes only `llama_get_memory`,
  `llama_memory_clear`, `llama_memory_seq_*`, `llama_memory_can_shift`, and
  whole/sequence state serialization.
- `llama_kv_cache` (`src/llama-kv-cache.h/.cpp`) allocates its K/V tensors into
  backend buffers via `ggml_backend_alloc_ctx_tensors_from_buft`. It owns
  contiguous per-layer `ggml_tensor` storage `[n_embd_gqa, kv_size, n_stream]`.
  `get_k`/`get_v` return views into that contiguous internal storage; `cpy_k`/
  `cpy_v` apply `ggml_set_rows` into internal cache tensors; `llama_state_seq_*`
  serializes/restores cells into those internal buffers.
- There is no block-table indirection in graph construction or in the CPU
  attention kernels (`FLASH_ATTN_EXT`/`MUL_MAT`+softmax paths) that could consume
  non-contiguous external paged K/V slots.
- Other memory classes (`llama_memory_hybrid`, `llama_memory_recurrent`,
  `llama_kv_cache_iswa`, `llama_kv_cache_msa`, `llama_kv_cache_dsa`,
  `llama_kv_cache_dsv4`) are likewise internal and have distinct serialized
  layouts. They are rejected explicitly by the copy bridge.

**What native PagedAttention requires (future native extension, not done
here):**

1. a stable C ABI descriptor/handle for externally owned paged KV blocks with
   explicit K/V storage, layout, format, generation and lifetime callbacks;
2. native `llama_kv_cache`/memory integration that accepts that provider at
   context creation or graph build, replacing internal contiguous KV storage
   or binding external blocks with explicit validation;
3. graph/attention-kernel support for logical-to-physical block-table address
   resolution (or a documented paged gather primitive) so native attention reads
   K/V directly from externally owned blocks rather than a temporary contiguous
   copy;
4. a native graph/quiescence lifetime protocol that prevents release,
   modification or reuse while a graph can access a block, with explicit
   completion/cancel propagation;
5. truthful block-level residency/placement observation and, later,
   device-tier transfer/fences (P5) plus quantized-format validation (P6).

Implementing that path requires modifying the protected native source/patch;
this milestone deliberately leaves the native pin and patch untouched.

## 3. Public API (`forge_core::paged_kv`)

Root exports are available from `forge_core::paged_kv` and re-exported from the
crate root:

| Type / method | Purpose |
|---|---|
| `PAGED_KV_CONTRACT_VERSION` | Explicit native paged-KV boundary contract version (`1`). |
| `PagedKvCapabilities` / `Context::paged_kv_capabilities()` | Truthful capability declaration. `native_attention_external_blocks = false`, `explicit_host_copy_boundary = true`, `host_block_storage = true`, `device_block_storage = false`. |
| `PagedKvFormat` | Host block element format: `F32`, `F16`, `BF16` only. |
| `PagedKvLayout` | Homogeneous geometry: format, layers, KV heads, separate `head_dim_k`/`head_dim_v`, `block_tokens`; checked row/block byte sizes. |
| `PagedKvBlockId`, `PagedKvBlockMapping`, `PagedKvBlockTable` | Stable external block ids, logical-to-physical mapping, contiguous token positions `0..token_count`, generation, context/sequence identity, and `token_slot(position)` lookup. |
| `PagedKvBlockMut<'a>` / `PagedKvBlockRef<'a>` | Caller-owned borrowed K/V byte slices for one physical block. Slices are borrowed only for the synchronous call; no pointer escapes or is retained. |
| `PagedKvError` | Typed errors: layout/table, context/sequence mismatch, sequence range, stale generation, duplicate/missing block, block size, copy-on-write required, in-flight context, unsupported native layout, position mismatch, malformed native state, destination non-empty, allocation, native failure. |
| `PagedKvTransferReport`, `PagedKvCompletion` | Token/block/byte counts, native `v_transposed` fact, explicit `native_attention_consumed = false`, execution generation and synchronized completion. |
| `PagedKvNativeObservation` / `Context::observe_paged_kv(seq)` | Live native position bounds/token count plus `native_attention_paged = false` and `retained_external_blocks = 0`. |
| `Context::export_paged_kv(seq, layout, table, blocks_mut)` | Validate and copy native sequence KV state into caller-owned paged host blocks. |
| `Context::import_paged_kv(seq, layout, table, blocks_ref)` | Validate paged blocks and restore native sequence KV state into an empty destination sequence. |

### Canonical block layout

Each physical block carries two caller-owned host byte buffers (`k` and `v`),
each exactly:

```text
n_layer * block_tokens * n_kv_head * head_dim_side * element_bytes
```

Within each side the canonical row order is:

```text
[layer][slot_in_block][kv_head][head_dim]
```

K and V are separate. The bridge repacks between this canonical layout and the
pinned native serialization layout, including the transposed native V layout
used when flash attention is disabled. No allocation, policy, eviction or
budget logic lives in forgeCORE; the provider owns blocks, allocation, release
and COW policy.

## 4. Supported native path and explicit preconditions

The copy bridge supports only the standard single-attention-cache
`llama_kv_cache` layout with:

- standard single-position KV cache (no MROPE/IMROPE or PLE cell extensions);
- no MLA/DeepSeek-V4 custom memory, no hybrid/recurrent/iswa/dual-SWA memory;
- separate K and V caches (no MLA K-only cache), homogeneous across layers;
- equal K and V formats in `{F32, F16, BF16}` (no quantized KV cache in this
  boundary);
- context opened with explicit `FlashAttnType::Enabled` or
  `FlashAttnType::Disabled` (not `Auto`, because Auto resolution is not
  guessed; `Enabled` gives non-transposed native V, `Disabled` gives transposed
  V);
- sequence id `< n_seq_max`; for export/import the sequence's committed token
  positions are the contiguous range `0..token_count` (a sparse-position
  native paged extension is future work);
- import only into an **empty** destination sequence (`DestinationNotEmpty`
  otherwise).

Rejections:
- architecture metadata indicating MLA/DeepSeek-V4/PLE is rejected before
  native mutation; multi-position models are rejected;
- the empty destination state is probed through the public serializer and must
  match the exact standard header with zero cells and no trailing bytes, which
  rejects hybrid/recurrent/iswa/dsv4 memory classes before import;
- exported sequence state is parsed strictly (magic, stream count, cell
  metadata, exact layer/type/row sizes, exact end-of-buffer); any mismatch,
  extra memory component or unsupported type returns a typed error before any
  block write.

## 5. Lifetime, synchronization, concurrency and failure semantics

- `Context` remains `!Send + !Sync`; methods borrow `&mut Context` and block
  slices exclusively. Rust's borrow checker prevents concurrent mutation of a
  context or block slices.
- The bridge is **synchronous**. It requires the context to report
  `inflight == false` and `synchronized == true` (otherwise `Inflight`); it does
  not launch asynchronous work. `PagedKvCompletion` reports the observed
  execution generation and synchronized state.
- External blocks are never retained by forgeCORE or native code after a call
  returns. There is no raw pointer handoff, no callback reentrancy and no
  use-after-free/double-release window; `observe_paged_kv` truthfully reports
  zero retained external blocks.
- `PagedKvBlockTable` and per-block `generation` fields reject stale handles
  (`StaleGeneration`). Context identity and sequence identity are validated on
  every call.
- Export validates the entire native sequence state, layout, table, and every
  referenced block (presence, uniqueness, generation, exact size, writable/COW
  state) **before** copying any bytes. Immutable/shared prefix blocks return
  `CopyOnWriteRequired` and are never modified; callers must supply a writable
  COW block. Import accepts immutable/shared blocks as read-only sources.
- Import validates all descriptors and builds the complete native state
  transport blob before calling native import. A validation error leaves the
  destination empty and context state untouched. Native import can still reject
  an otherwise well-formed blob (for example capacity exhaustion); the
  destination remains empty and the context remains usable for ordinary decode
  (covered by the capacity-failure test).
- Sequence truncation uses existing `Memory::remove_range`; subsequent
  export/import reflects only committed positions. Re-appending after truncate
  works and matches native contiguous attention.
- Context drop frees native state; external blocks remain caller-owned. No
  native reference to external storage exists.
- The R11.4 expert boundary is unchanged and retains its own FFI/lifecycle
  tests.

## 6. R11.5 contract coverage status

| Contract item | Status in R11.6 |
|---|---|
| P1 native attention consumption of external paged KV | **Not achieved / blocked** by pinned backend; no native-source change permitted. P1's explicit validated copy/repack option is implemented as a synchronous bridge (not native paged attention). |
| P2 append/read/truncate boundary | Partial: native decode remains the append path; export/import move committed contiguous state; truncate via native `Memory`; exact position mapping and partial final blocks validated; failure/truncate/re-append behavior tested. No native per-token external append API. |
| P3 prefix sharing/COW/cancellation/shutdown | Partial: immutable shared blocks rejected for export (COW required), accepted for read-only import; generation validation; synchronous cancellation is not applicable; context teardown safe. Native attention does not consume shared block tables. |
| P4 residency/placement observation | Truthful observation of native sequence bounds and explicit `native_attention_paged=false`/`retained_external_blocks=0`; no fabricated native/VRAM residency. |
| P5 device KV tier/transfer | Not implemented; `device_block_storage=false`; host blocks only. |
| P6 additional/quantized KV formats | Not implemented; only F32/F16/BF16 accepted, quantized KV rejected. |

## 7. Validation and evidence

Deterministic CPU tests (`crates/forge-core/tests/paged_kv.rs`, committed
`tiny-llama.gguf` fixture):

- multi-block roundtrip (block_tokens=2, partial final block, unused slot left
  untouched) with flash attention enabled (F16, non-transposed native V) and
  disabled (F32, transposed native V) — next-token logits match contiguous
  baseline within 1e-5;
- truncate (`Memory::remove_range`) and re-append matches native contiguous
  truncation;
- validation/COW/no-partial-write checks: context/sequence mismatch, missing,
  stale, duplicate and wrong-size blocks, position/count mismatch, immutable
  block COW rejection with original bytes intact, COW export into fresh block,
  and read-only import of the same immutable prefix blocks into two independent
  contexts matching baseline;
- import rejection preserves existing non-empty destination and leaves empty
  destination usable; native capacity failure leaves destination empty and
  context usable;
- empty sequence roundtrip; explicit-FlashAttention precondition; capability
  truthfulness. Unit tests in `paged_kv.rs` cover geometry, table mapping and
  error classification.

Real-model opt-in validation (`crates/forge-core/tests/paged_kv_real.rs`) was
run with the existing local Qwen2.5-1.5B-Instruct Q4_0 model (CPU, MmapNoPrefetch,
no CPU repacking, 4 threads, prompt "The capital of France is", 5 prompt
tokens, `block_tokens=2`):

- flash attention enabled / F16 KV: native V non-transposed; export/import
  143,360 bytes; next-token logits max abs diff **0.000000000**;
- flash attention disabled / F32 KV: native V transposed; export/import
  286,720 bytes; next-token logits max abs diff **0.000000000**.

Machine-readable evidence:
- [`docs/evidence/R11_6_PAGED_KV/paged_kv_copy_bridge_benchmark.json`](evidence/R11_6_PAGED_KV/paged_kv_copy_bridge_benchmark.json)
- [`docs/evidence/R11_6_PAGED_KV/real_qwen25_1_5b_copy_bridge.json`](evidence/R11_6_PAGED_KV/real_qwen25_1_5b_copy_bridge.json)

Microbenchmark (`cargo run --quiet -p forge-core --example paged_kv_bench --locked`,
Intel i5-11400H, CPU backend, tiny-llama fixture, F16, block_tokens=2, 5
tokens/3 blocks) covers block-table lookup/construction, export, import,
observation, validation rejection (stale/COW) and contiguous-vs-restored
next-token native decode latency. See the JSON for raw nanosecond samples and
notes; it measures explicit copy/repack overhead and does not claim inference
speedup or native PagedAttention.

## 8. What RAMforge can consume next

RAMforge's R11.5 `KvCacheManager` remains the owner of host paged slots,
budgets, eviction, prefixes and COW policy. A future RAMforge adapter can map
its host blocks into `PagedKvBlockRef`/`PagedKvBlockMut` slices in the canonical
`[layer][slot][kv_head][head_dim]` layout and use `export_paged_kv`/
`import_paged_kv` for explicit bridge movement, while continuing to use native
contiguous decode for attention. This does not require forgeCORE to depend on
RAMforge types, and RAMforge must not treat it as native paged attention or as
a throughput optimization. True paged-attention consumption remains blocked on
the native extension in section 2 and should be a follow-up milestone with a
native-patch audit.

## 9. Explicit limitations / non-claims

- No native PagedAttention; native attention never reads external blocks.
- No device/VRAM KV storage, transfer, overlap, or residency claim.
- No quantized KV format support in the paged boundary.
- No incremental per-token external append API; append is native decode and the
  bridge moves committed state synchronously.
- No general sparse/non-contiguous position block-table support (contiguous
  `0..token_count` only).
- No inference-throughput or long-context claim from this milestone.
