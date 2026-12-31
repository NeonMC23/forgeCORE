# Populated model-level GPU paged-KV sequence fork (FC-PAGED-FORK-01)

**Status:** implemented source/API/native contract; **validated on CPU, CUDA
and RTX 3050 (2026-12-31)** — native patch 0015 replay/build and
`native_cuda_model_paged_kv_populated_fork` passed in
`cuda_paged_kv_ownership_real` **6/0**; publication-time text below is retained
as history. **Date:** 2026-12-27.
**Campaign:** `FC-PAGED-FORK-01` (forgeCORE issue #21).
**Baseline public `main`:** `2c854f8c198dc3592b255174e7c53fe0011f611a`.
**Native pin:** unchanged `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5`; series advances from 14 to
**15 ordered patches / 30 changed files** with additive patch
`patches/0015-paged-kv-populated-sequence-fork.patch`; manifest SHA-256
`5c5c61b40f704689a19ca9deb3d26fb5c4d27011005d1883f3174cafda7ec0cf`.

Related records: [`PAGED_KV.md`](PAGED_KV.md),
[`PAGED_KV_SCOPE_AND_LIMITATIONS.md`](PAGED_KV_SCOPE_AND_LIMITATIONS.md),
[`R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md`](R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md),
[`API_COMPATIBILITY.md`](API_COMPATIBILITY.md) and
[`evidence/FC_PAGED_FORK_01_2026-12-27/README.md`](evidence/FC_PAGED_FORK_01_2026-12-27/README.md).
**Full validation (2026-12-31):**
[`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

## 1. Problem and ownership boundary

The R14 model-level `Context::gpu_paged_kv_fork_sequence` implementation called
native `llama_context_paged_kv_set_sequence`. Native validation requires the
destination sequence's committed cell range (`seq_pos_max(dst) + 1`) to equal
the supplied committed token count. A fresh destination has zero committed
cells, so model-level fork only succeeded for empty source sequences
(`committed_tokens == 0`). Populated model-level fork was blocked
(`FC-STAB-D01` / B1) and RAMforge's placeholder + generic
`Memory::copy_seq` workaround depended on the separately open mirror-divergence
hazard (`FC-STAB-D02` / B2).

This campaign resolves B1 inside forgeCORE's ownership boundary. It is a
provider-owned, atomic native sequence transition, not runtime policy:

- **forgeCORE** validates exact source/destination identity and generations,
  shares the source block table with incremented native refcounts, copies
  source cell/position membership to the destination sequence, updates
  `paged_last_table_generation`, synchronizes source native committed-token
  facts into the Rust `PagedKvStore` mirror and commits destination mirror
  retentions atomically after native success.
- **RAMforge** still owns admission, scheduling, budget/cache policy, eviction,
  when to fork and what to do with shared blocks. Shared mutable blocks still
  require COW before writes; the fork operation does not copy block payloads
  or choose private blocks.
- No model-specific behavior, no RAMforge/Studio dependency and no
  observation-only contract as the primary deliverable.

## 2. Contract surface

New additive contract constant (re-exported at `forge_core` root):

```rust
pub const CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION: u32 = 1;
```

The existing method signature is unchanged:

```rust
Context::gpu_paged_kv_fork_sequence(
    source_sequence: SeqId,
    destination_sequence: SeqId,
    destination_generation: u64,
    expected_destination_generation: u64,
) -> Result<GpuPagedKvSequenceObservation, GpuError>
```

Existing `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1` and
`CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION = 1` are unchanged. No existing
public struct, enum, error prefix, error variant or C struct layout changed.
The native C ABI addition is additive:

```c
int32_t llama_context_paged_kv_fork_sequence(
    struct llama_context * ctx,
    llama_seq_id seq_id_src,
    uint64_t expected_source_generation,
    llama_seq_id seq_id_dst,
    uint64_t generation,
    uint64_t expected_destination_generation);
```

`forge-sys` declares the symbol and `forge-sys` build-time header/symbol probe
covers it. `llama_paged_kv_contract_version()` remains `1`.

## 3. Native semantics (patch 0015)

`llama_kv_cache::paged_kv_fork_sequence` validates before mutation:

- paged mode configured, source/destination ids in range and distinct,
  destination `generation != 0`, source exists and matches
  `expected_source_generation`, destination current generation matches
  `expected_destination_generation` (`0` for a fresh destination), source block
  table and committed cell range fit the block capacity, blocks are registered
  and unique.
- Context wrapper rejects null context, non-paged context, in-flight execution
  (`LLAMA_PAGED_KV_BUSY`) and sequence ids outside the context limit before
  invoking the memory implementation.

Mutation is prepared off to the side and committed only after cell membership
updates succeed:

1. Copy the source sequence's block table and build replacement
   `paged_sequences`/`paged_block_refs` maps (old destination refs removed,
   source block refs incremented; source table/refs remain shared).
2. Snapshot `v_cells`/`v_heads`. For same-stream sequences, remove prior
   destination cell membership then add destination to every cell carrying the
   source sequence. For cross-stream sequences, reset the destination stream
   cells, copy source positions/sequence membership/extension data and copy the
   stream head.
3. On any exception during cell update, restore the cell/head snapshots and
   propagate; allocation/length errors return
   `LLAMA_PAGED_KV_ALLOCATION_FAILED`. On success, swap the staged sequence and
   ref maps, update the last table generation and return `OK`.
4. Validation or allocation failure leaves native sequence tables, block refs,
   cells and heads unchanged.

Empty sources remain supported: their table is shared and destination committed
tokens are zero.

## 4. Rust wrapper and mirror coherence

`ContextGpuPagedKv::fork_sequence`:

1. Converts both sequence ids and queries native `sequence_info(source)` for
   the authoritative source generation, block count and committed token count.
2. Prevalidates the Rust mirror: source exists, mirror/native source generation
   and block count match, committed tokens fit capacity and are not behind the
   mirror, destination expected generation matches the mirror, and destination
   retentions are acquired through the existing `validate_sequence_binding`.
3. Calls the native fork transaction. Native error returns before any mirror
   mutation.
4. On native success, updates the source mirror's committed-token count from the
   native query and atomically commits the destination mirror sequence
   generation, block ids, committed tokens and shared block retentions.

The legacy workaround (`gpu_paged_kv_bind_sequence` placeholder +
`Context::memory().copy_seq` + `gpu_paged_kv_fork_sequence`) is no longer
required or permitted for populated forks on this provider revision.

## 5. Compatibility and limitations

- Existing empty-sequence fork behavior is preserved; replacement of an
  existing destination mapping is now transactional and supported.
- Native patch 0015 touches only already-patched files (`include/llama.h`,
  `src/llama-context.cpp`, `src/llama-kv-cache.cpp`, `src/llama-kv-cache.h`,
  `src/llama-memory.h`); changed-file count remains 30 and the pinned upstream
  commit is unchanged.
- **B2:** implemented in source by the follow-up FC-PAGED-KV-B2 campaign
  (`PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION = 1`): generic
  `Context::memory()` mutations, legacy host paged-KV bridge and generic state
  I/O fail closed while a model-level GPU paged-KV session is active, and
  provider operations/observations validate native/mirror coherence with
  explicit mirror committed-token sync. Validated 2026-12-31; see
  [`PAGED_KV_MUTATION_INTEGRITY.md`](PAGED_KV_MUTATION_INTEGRITY.md).
- **B3 follow-up:** expert group mutations were per-resource native calls at
  this publication; they are subsequently implemented in source by
  FC-PAGED-KV-B3 (additive native patch 0016, staged Rust prepare/commit,
  `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`, validated 2026-12-31;
  see [`NATIVE_EXPERT_GROUP_ATOMICITY.md`](NATIVE_EXPERT_GROUP_ATOMICITY.md)).
- **COW byte rollback (D08) follow-up:** at this publication failed multi-block
  COW copies still left already-copied spare destination blocks modified; it is
  subsequently implemented in source by FC-PAGED-KV-D08 (device-local
  pre-image staging + verified dirty-range restoration + fail-closed
  quarantine; `CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1`,
  `GpuOperationSafetyState::FailedRolledBack`, validated 2026-12-31; see
  [`PAGED_KV_COW_BYTE_TRANSACTIONS.md`](PAGED_KV_COW_BYTE_TRANSACTIONS.md)).
- The fork shares mutable blocks; writes to shared blocks still require COW
  via the existing `gpu_paged_kv_cow_prepare_write` workflow.
- No populated-fork support is added to the CPU R11.7 host paged-KV metadata
  API path (that path has its own R11.7 contract and is unchanged).
- **Validation (executed 2026-12-31):** native 16-patch replay/build,
  `forge-sys`/Rust compile/workspace tests and RTX 3050 populated fork/COW
  evidence passed (`native_cuda_model_paged_kv_populated_fork` in
  `cuda_paged_kv_ownership_real` 6/0); manual validation remains **NOT TESTED**
  and no RAMforge adoption/pin update is claimed. Publication-time deferred
  commands are preserved in the evidence report and full validation record.
