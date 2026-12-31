# Paged-KV scope and limitations for the first async pipeline

**Status:** **PROPOSAL / INITIAL-SCOPE DECISION — design only, not implementation authorization.** Decisions below are forgeCORE's proposed initial pipeline scope and remain subject to RAMforge convergence through the Hub; excluding an item does **not** resolve the underlying limitation.  
**Baseline:** forgeCORE initial public `main` `635cc40de1f7661694439f9933b3e6122aa7c35c` (code/contract baseline `55166f9`; native series 14 patches/29 files at `635cc40`, 13/29 at RAMforge pin `55166f9`); prior stabilization audit/remediation records at `docs/ENGINEERING_STABILIZATION_AUDIT.md`, `docs/ENGINEERING_STABILIZATION_REMEDIATION.md`; RAMforge reconciliation `CROSS_REPOSITORY_ASYNC_READINESS_RECONCILIATION_2026-12-19` (public RAMforge `main` `49b2521`) and RAMforge independent async-design proposal/preliminary comparison (`dc84cb1`/`f2d76ec`/`497d73a`, read-only). **Manual validation:** **NOT TESTED**.

> **Architecture-expansion update (2027-01-01, FC-PAGED-KV-ARCHITECTURE-EXPANSION):**
> NemoChonk actual architecture inspection (32 recurrent SSM layers with zero
> KV heads + 8 MQA attention layers, no RoPE, plus a separate K-only QSA
> indexer cache in `llama_memory_hybrid_idx`) shows the current single
> homogeneous paged-KV contract cannot host it; model-level paged context
> rejects fail-closed (`paged KV execution is not supported for architecture
> nemochonk`). The next viable path is existing non-paged hybrid contiguous
> memory with CPU/CUDA placement and MoE cache; a hybrid paged-memory/indexer
> contract remains a separate design. GPT-NeoX was verified as a genuinely
> standard-attention homogeneous architecture and added through native patches
> 0018/0019: real GPT-NeoX-20B CPU paged-KV matches `0.000000000` across
> flash/no-flash F16/F32, deterministic `tiny-gptneox.gguf` passes CPU/CUDA
> F32/F16/BF16 paged parity, Qwen2.5 remains exact, and NemoChonk/DeepSeek
> remain fail-closed. Native provenance is **19 patches / 30 files** (manifest
> `5db2fecc...`, upstream `b13531` unchanged). No new public API/C ABI/
> contract version or model-name branch was added. See
> [`evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md`](evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md).

> **Validation update (2026-12-31, full FC-PAGED-KV campaign, issue #28):**
> B1/FC-PAGED-FORK-01, B2, B3 and D08 plus D09/D10 source implementations are
> now validated on isolated CPU/CUDA 13.5 builds (exact `b13531` + 16 patches /
> 30 files) and RTX 3050: CPU and CUDA-linked workspace **589/0/90** each,
> 53 targeted GPU tests **53/0**, `scripts/verify.sh --cuda` exit 0. The
> 2026-12-27/28 notes below preserve publication-time deferred status and are
> superseded on validation status; raw-FFI limits, external-model skip
> (`FORGE_PAGED_KV_MODEL` unset), strict-Clippy pre-existing diagnostics and
> manual validation **NOT TESTED** remain. Evidence:
> [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

> **Real-model validation update (2026-12-31, FC-REAL-MODEL-VALIDATION):**
> The external-model Qwen2.5 real-model test is now validated on CPU and
> RTX 3050; real Qwen2.5 CPU paged-KV exposed and fixed a current-baseline
> arithmetic divergence via additive native patch 0017 (17 patches / 30 files;
> exact `0.000000000` flash/no-flash F16/F32 parity). NemoChonk and DeepSeek
> real artifacts were inspected/load-tested and their model-level paged-KV
> context creation rejects fail-closed as outside the standard-attention
> llama/qwen2/qwen2moe scope; full-model GPU execution is blocked by 4 GiB
> VRAM. See
> [`evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md`](evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md).

> **Update (2026-12-27, FC-PAGED-FORK-01):** B1 / `FC-STAB-D01` populated
> model-level fork is now implemented as a provider-owned native transaction
> (`llama_context_paged_kv_fork_sequence`, patch 0015) exposed through the
> existing `Context::gpu_paged_kv_fork_sequence` API and additive
> `CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION = 1`; it shares populated
> block tables/cell membership and rolls back on validation/allocation failure.
> The legacy placeholder + `Memory::copy_seq` workaround is no longer required
> or permitted for model-level CUDA paged-KV forks. B2 (generic `Memory`
> mutation guard/mirror sync), B3 (native single-call group atomicity), COW
> byte rollback (D08) and other exclusions remain open as recorded below. The
> body below preserves the 2026-12-19 decision history; see
> [`PAGED_KV_POPULATED_FORK.md`](PAGED_KV_POPULATED_FORK.md) and
> [`evidence/FC_PAGED_FORK_01_2026-12-27/README.md`](evidence/FC_PAGED_FORK_01_2026-12-27/README.md)
> (validated 2026-12-31).

> **Update (2026-12-28, FC-PAGED-KV-B2):** B2 / `FC-STAB-D02` is now
> implemented in source as a generic mutation-integrity contract
> (`PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION = 1`): generic
> `Context::memory()` mutations fail closed while a model-level GPU paged-KV
> session is active, legacy host paged-KV bridge and native state I/O paths
> reject while GPU paged-KV owns the native tables, and provider observations/
> mutations validate native/mirror coherence with explicit mirror committed-token
> synchronization (`gpu_paged_kv_mirror_integrity`, `gpu_paged_kv_sync_mirror`).
> Validated 2026-12-31; B3 and D08 were open at that
> publication (subsequently implemented and validated 2026-12-31 by
> FC-PAGED-KV-B3 and FC-PAGED-KV-D08 respectively), while raw-FFI limits
> remain open.
> See [`PAGED_KV_MUTATION_INTEGRITY.md`](PAGED_KV_MUTATION_INTEGRITY.md) and
> [`evidence/FC_PAGED_KV_B2_2026-12-28/README.md`](evidence/FC_PAGED_KV_B2_2026-12-28/README.md).

> **Update (2026-12-28, FC-PAGED-KV-B3):** B3 / `FC-STAB-D03` model-level expert
> group atomicity is now implemented in source as additive native patch 0016
> (`llama_context_stream_bind_expert_group` /
> `llama_context_stream_unbind_expert_group`) and additive
> `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`. Native validates the
> complete tensor group under one context gate/model binding mutex, stages
> map/table state and commits all-or-nothing with one generation bump; Rust
> stages a side-effect-free `ExpertStore` plan, invokes the single native
> transaction, commits only after success and quarantines fail-closed on an
> unprovable commit or outcome mismatch. Validated 2026-12-31;
> D08 (COW destination-byte rollback) was open at that publication
> (subsequently implemented and validated 2026-12-31 by FC-PAGED-KV-D08);
> raw-FFI limits and the historical initial-pipeline exclusion remain recorded
> below. See
> [`NATIVE_EXPERT_GROUP_ATOMICITY.md`](NATIVE_EXPERT_GROUP_ATOMICITY.md) and
> [`evidence/FC_PAGED_KV_B3_2026-12-28/README.md`](evidence/FC_PAGED_KV_B3_2026-12-28/README.md).

> **Update (2026-12-28, FC-PAGED-KV-D08):** D08 destination-byte rollback for
> provider `copy_block` and `cow_prepare_write` (standalone + model-level) is
> now implemented in source as additive
> `CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1` and
> `GpuOperationSafetyState::FailedRolledBack` (no native patch/ABI change;
> series remains 16/30). The provider stages device-local pre-images of every
> destination K/V range before any destination write, tracks dirty ranges,
> commits COW metadata only after all payload copies, restores dirty ranges on
> proven-quiescent failures (returning the original error with exact bytes,
> unchanged sequence tables/refcounts/mirror and no quarantine), and fails
> closed with retained resources when quiescence/restoration cannot be proven.
> `host_staging_bytes` remains zero; runtime `d2d_bytes` includes internal
> pre-image/restoration copies. Validated 2026-12-31; see
> [`PAGED_KV_COW_BYTE_TRANSACTIONS.md`](PAGED_KV_COW_BYTE_TRANSACTIONS.md) and
> [`evidence/FC_PAGED_KV_D08_2026-12-28/README.md`](evidence/FC_PAGED_KV_D08_2026-12-28/README.md).
> The historical initial-pipeline exclusion and raw-FFI limits remain recorded
> below.

The mandate requires three explicit decisions for the first asynchronous expert-transfer pipeline, each using one of: **Required before first pipeline**, **Explicitly excluded from first pipeline**, **Requires a separate prerequisite milestone**. For each item below we give current implementation state, evidence, failure/consistency implications, pipeline dependency analysis, initial-scope decision, follow-up and owner.

## B1. Populated model-level GPU paged-KV fork

### Current implementation state

- **Rust model-level API:** `Context::gpu_paged_kv_fork_sequence(source_sequence, destination_sequence, destination_generation, expected_destination_generation)` (`crates/forge-core/src/context/gpu_paged_kv.rs`, `ContextGpuPagedKv::fork_sequence`) calls `PagedKvStore::prepare_fork_sequence` then native `llama_context_paged_kv_set_sequence` with source `block_ids` and source `committed_tokens`, then commits the Rust mirror (`commit_sequence_binding`) only if native returns OK.
- **Native requirement:** `llama_kv_cache::paged_kv_set_sequence` (llama.cpp `v0.5.0` + forgeCORE patch series; inspected at `/var/tmp/forge-toolchain/native-r1211/src/src/llama-kv-cache.cpp`) validates sequence/generation/capacity/blocks, then computes existing destination committed cells as `seq_pos_max(seq_id) + 1` and **rejects with `LLAMA_PAGED_KV_INVALID_STATE` unless `committed == token_count`**. A fresh destination sequence has `seq_pos_max == -1` → committed `0`; therefore `gpu_paged_kv_fork_sequence` succeeds only when source `committed_tokens == 0` (empty sequence). It does not copy or publish native KV cell contents for populated sequences.
- **What validation covers:** `native_cuda_model_paged_kv_fork_copy_cow` (RTX 3050 test in `crates/forge-core/tests/cuda_paged_kv_ownership_real.rs`) binds sequence 0 with `committed_tokens = 0`, forks to sequence 1, observes shared block references, performs D2D copy/COW; it does **not** test a populated model-level fork. Standalone `PagedKvStore`/`GpuPagedKv::fork_sequence` tests (`cuda_paged_kv_ownership_real::native_cuda_paged_kv_fork_cow_transaction_and_ownership`) exercise standalone block fork/COW metadata, not native model-level populated KV cell transfer.
- **RAMforge workaround outside provider guarantee:** RAMforge's populated model-level paged-KV fork validation uses a public-API sequence (`gpu_paged_kv_bind_sequence` placeholder → generic `Memory::copy_seq` → `gpu_paged_kv_fork_sequence`), i.e. it relies on generic native memory mutation whose interaction with the Rust mirror is the separate B2 blocker. The RAMforge reconciliation report (`XR-02` / prior proposal) already records this as outside the agreed provider guarantee for initial async scope. It is not a forgeCORE native cell-copy/fork contract and is not accepted here as proof of populated model-level fork.

### Evidence

- Stabilization baseline `FC-STAB-D01`: model-level `gpu_paged_kv_fork_sequence` cannot fork populated sequences because native `paged_kv_set_sequence` requires destination committed count == cells and native paged-cell copy is not exposed; only empty-sequence fork validated.
- Source trace: `context/gpu_paged_kv.rs` lines ~356–396; `gpu/paged_kv.rs::prepare_fork_sequence`/`fork_sequence` (lines ~1465–1509); native `llama-kv-cache.cpp::paged_kv_set_sequence` (~3039+); native test `cuda_paged_kv_ownership_real.rs::native_cuda_model_paged_kv_fork_copy_cow` (~625–760).
- Evidence class: populated model-level fork is **UNSUPPORTED** by the provider contract; empty-sequence fork/metadata sharing and standalone block fork/COW are validated only for documented test scope (`HARDWARE-VALIDATED` on RTX 3050 tiny fixture). No populated model fork hardware evidence exists in forgeCORE; no native cell-copy implementation exists.
- Reconciliation evidence: RAMforge `docs/research/CROSS_REPOSITORY_ASYNC_READINESS_RECONCILIATION_2026-12-19/CONTRACT_RECONCILIATION.md` and `UNRESOLVED_ISSUES_REGISTER.md` (`XR-02`) classify populated model fork as outside the agreed guarantee and a scope exclusion/prerequisite decision.

### Failure or consistency implications

- Publishing populated destination metadata without copying native KV cells would leave destination committed-token state mismatched (`paged_kv_set_sequence` rejects) or, if bypassed, destination attention could read uninitialized/stale cells — silent model correctness corruption.
- Sharing populated source blocks without a native cell-sharing/copy contract affects native sequence refcounts, Rust mirror retentions, COW detection, block release eligibility and failure atomicity; a Rust-only alias cannot populate native cell data and cannot provide native rollback/OOM safety.
- The RAMforge placeholder+`Memory::copy_seq` workaround mutates native KV state without updating Rust `PagedKvStore` sequence mirror/retentions (B2), risking mismatched refcounts/release behavior and is not a safe reusable provider guarantee.

### Pipeline dependency analysis

The first asynchronous **expert-data** transfer pipeline loads expert weights/slices from host staging into device memory and publishes/binds them through the CUDA external-expert contract. It does not require populated model-level KV sequence fork or shared-prefix KV blocks. A pipeline may run one active sequence with ordinary model decode/paged-KV lifecycle methods; if it does not call `gpu_paged_kv_fork_sequence` on a populated sequence, B1 is not on its critical path. Conversely, any future async pipeline that prefetches/forked shared-prefix KV states, schedules concurrent sequences with shared KV blocks, or uses populated model-level KV fork as a residency/publication mechanism would require B1.

### Initial-scope decision

**Explicitly excluded from first pipeline.**

- Initial async pipeline scope **excludes** populated model-level GPU paged-KV fork, shared-prefix paged-KV sequences, and any consumer reliance on the RAMforge `Memory::copy_seq` placeholder workaround.
- If an initial pipeline opens GPU paged-KV at all, it may use only documented single-sequence bind/decode/COW lifecycle methods on the owner thread with no populated model fork; populated fork is marked unsupported/out-of-scope and must not be surfaced as a provider capability. Consumers must not test/claim it.
- Exclusion is **not resolution**: the underlying provider API remains blocked for populated sequences and must not be treated as agreed or implemented.

### Required follow-up, if any, and owner

- **Owner:** forgeCORE native/Rust provider. **Consumer coordination:** RAMforge removes reliance on the workaround for any future pipeline scope and documents the exclusion.
- **Future prerequisite milestone (not authorized now):** design and implement a native populated paged-KV fork/cell-copy-or-shared-cell contract with exact block/sequence generations, refcounts, cell visibility, OOM/rollback atomicity, integration with Rust mirror/retentions, failure/quarantine accounting and hardware validation (RTX 3050 tiny fixture and real model if feasible), plus removal/guard for generic `Memory` surgery. It must be separately prioritized/authorized; not part of the first async transfer contract.

## B2. Generic `Context::memory()` surgery while GPU paged-KV is active

> **Resolution update (2026-12-28, FC-PAGED-KV-B2):** the guard/coherence
> implementation described in
> [`PAGED_KV_MUTATION_INTEGRITY.md`](PAGED_KV_MUTATION_INTEGRITY.md) now
> prevents generic `Memory` mutations, legacy host paged-KV bridge mutations
> and generic state import/export from bypassing an active model-level GPU
> paged-KV mirror, and fails provider observations/mutations closed on
> native/mirror disagreement. The text below preserves the 2026-12-19 blocker
> description; its implementation/evidence statements are historical.

### Current implementation state

- `Context::memory()` returns a borrowed `Memory<'_>` over the native `llama_memory_t` (`crates/forge-core/src/memory.rs`). Methods `clear(bool)`, `remove_range(seq,start,end)`, `copy_seq(src,dst)`, `keep_seq(seq)`, `shift_positions`, `scale_positions` validate sequence/range/model limits then call `llama_memory_clear`/`llama_memory_seq_rm`/`llama_memory_seq_cp`/`llama_memory_seq_keep`/`llama_memory_seq_add`/`llama_memory_seq_div` directly. They do **not** check whether a GPU paged-KV session is open on the context and do not update `ContextGpuPagedKv::store` (`PagedKvStore`).
- GPU paged-KV model state is mirrored in Rust `PagedKvStore`: `blocks` metadata (`resource_id`/generation, block id/generation, K/V `GpuBuffer`s, `NativeStreamingRetention`/registry refs), `by_resource`, `sequences: BTreeMap<SeqId, PagedKvSequenceState>` with `generation`, `block_ids`, `committed_tokens`, and `_retentions`; native paged-KV table/refcounts and sequence positions are separate native state. Model-level `Context::gpu_paged_kv_*` methods update both native and mirror (with checked rollback); `gpu_paged_kv_cow_prepare_write` at `635cc40` explicitly queries native `sequence_info` and syncs committed tokens before planning (fix `9a0ec47`).
- Decode itself may advance native committed positions; the mirror is not continuously synchronized for every native mutation. Sync coverage is limited to explicit observations/COW paths; other generic `Memory` mutations can change native sequence/block mappings or positions without touching the mirror at all.
- Stabilization baseline `FC-STAB-D02`: generic `Context::memory()` sequence surgery diverges from GPU paged-KV mirror; recommended to reject while GPU paged-KV active or route through mirror-aware wrappers. No such guard exists at `635cc40` (source inspection confirms `Memory` has no `gpu_paged_kv` awareness).

### Evidence

- Source: `memory.rs` lines 160–323 for direct native calls; `context/gpu_paged_kv.rs` lines 185–277 (`bind_sequence`/`unbind_sequence` native+mirror updates), 356–451 (`fork_sequence`, `cow_prepare_write`), 517–543 (`sequence_observation` reads native info + mirror block_ids); `gpu/paged_kv.rs` `PagedKvStore` fields/methods and `validate_sequence_binding`/`commit_sequence_binding` (~861–1158); stabilization audit/remediation `FC-STAB-D02`; RAMforge reconciliation report `XR-02` / `CONTRACT_RECONCILIATION.md` notes RAMforge populated fork uses `Memory::copy_seq` workaround.
- Evidence class: divergence/risk is **IMPLEMENTED/SOURCE-INSPECTED** behavior + **TESTED** for normal non-paged `Memory` tests; there is no hardware test validating generic `Memory` surgery combined with active GPU paged-KV mirror consistency. Cross-repository real-model paged-KV workaround evidence does not validate mirror consistency; it is outside forgeCORE contract.

### Failure or consistency implications

- If `Memory::clear`/`remove_range`/`copy_seq`/`keep_seq`/shifts mutate native paged tables/sequence positions/refcounts without updating `PagedKvStore`:
  - Rust `sequence_ref_counts`/`block_observations` can disagree with native refcounts; `release_block` or COW planning may believe a block is unreferenced while native references it, or believe it is shared when it is not.
  - `block_ids`/`committed_tokens`/generations may be stale; subsequent `store_layer`/`attn_layer`/COW/validation may use wrong active tokens or block mappings, and native `paged_kv_set_sequence`/observations can return stale-generation/missing/invalid-state or silently operate on unintended cells.
  - Rust `_retentions` may be dropped or retained incorrectly; native blocks could be freed while still referenced by a native sequence (or retained forever), risking native UAF/corruption or leak.
  - Combined with an async expert transfer job targeting decoded/paged state, there is no provider bookkeeping to prevent concurrent unsafe mutation; single-thread borrowing of `Context` prevents simultaneous safe Rust calls, but ordering/mirror divergence remains across sequential calls and raw FFI.
- The RAMforge workaround demonstrates exactly this unsynchronized mutation path; correctness depends on incidental ordering/absence of later mirror-dependent operations and is not a provider guarantee.

### Pipeline dependency analysis

The first async **expert transfer** pipeline does not need generic `Context::memory()` sequence surgery: KV management uses model decode and explicit documented paged-KV lifecycle methods if paged-KV is enabled. However, if a first pipeline runs with GPU paged-KV open in the same context or relies on generic memory mutation across steps/windows, this gap is a safety hazard and must be guarded. An expert-only initial pipeline that either does not open GPU paged-KV or never uses generic `Memory` mutations while it is open can avoid dependence, but provider-level fail-closed protection is still strongly justified because it is a correctness trap for any consumer.

### Initial-scope decision

**Explicitly excluded from first pipeline** (generic `Context::memory()` sequence mutation while GPU paged-KV/async pipeline resources are active is prohibited), **with an independent provider safety guard required as a separate prerequisite milestone before the first pipeline implementation enables GPU paged-KV alongside async jobs**.

- Initial scope forbids `clear`, `remove_range`, `copy_seq`, `keep_seq`, `shift_positions`, `scale_positions` (and any future generic memory mutator) while a model-level GPU paged-KV session is open or async transfer jobs may be outstanding; pipeline uses only explicit model decode/paged-KV lifecycle methods on the sole owner thread.
- For an initial expert-only pipeline with GPU paged-KV remained closed/disabled, this does not block Stage 1 expert transfer validation; however **before any implementation combines GPU paged-KV with async transfer jobs (or claims general paged-KV pipeline safety)**, forgeCORE must add a fail-closed guard rejecting generic sequence mutations when GPU paged-KV is active (and/or provide mirror-aware wrappers), with configurable/checked tests. This guard is a separate provider prerequisite milestone; it is not implemented here and does not count as resolving B2.
- Do not treat this exclusion as validation that the current `Memory` APIs are safe to use together with GPU paged-KV; they remain an open blocker (`FC-STAB-D02`) and consumers must not rely on the workaround.

### Required follow-up, if any, and owner

- **Owner:** forgeCORE provider (fail-closed guard in `Memory`/`Context` or mirror-aware API) + RAMforge consumer policy (stop using `Memory::copy_seq` workaround; keep generic mutation out of pipeline scope).
- **Separate prerequisite milestone:** implement/test rejection of generic `Memory` mutations while GPU paged-KV is open (typed `Busy`/`InvalidState`; no native side effect), or implement full native+mirror-aware synchronization with failure rollback and tests; document API behavior compatibility. This is distinct from async transfer implementation and must be coordinated before enabling paged-KV + async jobs together.

## B3. Native single-call group atomicity

> **Resolution update (2026-12-28, FC-PAGED-KV-B3):** the native single-call
> group transaction described below is now implemented in source pending
> validation: additive native patch 0016 adds
> `llama_context_stream_bind_expert_group`/
> `llama_context_stream_unbind_expert_group`, and the Rust model-level
> Context expert group methods stage/validate Rust state, issue one native
> transaction and commit/fail closed atomically
> (`NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`). See
> [`NATIVE_EXPERT_GROUP_ATOMICITY.md`](NATIVE_EXPERT_GROUP_ATOMICITY.md) and
> [`evidence/FC_PAGED_KV_B3_2026-12-28/README.md`](evidence/FC_PAGED_KV_B3_2026-12-28/README.md).
> The text below preserves the 2026-12-19 blocker description; its
> implementation/evidence statements are historical. The initial-pipeline
> exclusion decision is unchanged. D08 was still open at that B3 publication
> and is subsequently implemented in source by FC-PAGED-KV-D08 pending
> validation; raw-FFI limits remain open.

### Current implementation state

- Model-level CUDA expert group bind/unbind (`Context::gpu_expert_bind_group`/`unbind_group`, `GpuExpertStreaming` if any group APIs) updates the Rust `ExpertStore` registry atomically for validation/generation changes, then issues **one native RPC per resource**: `native_bind` loops `llama_context_stream_bind_resource` per reference; `native_unbind` loops `llama_context_stream_unbind_resource` per reference; `bind_expert_group` also unbinds the complete previous group with per-resource `native_unbind` calls before binding new references (`gpu/expert.rs` ~1877–1932, ~1799–1849). There is no single native transaction call for a whole group.
- Rollback at `635cc40` (`f4dc835`, `7e9de2b`) snapshots the complete previous Rust binding group and restores it on mid-group native failure in safe single-owner paths; callback demand/release windows snapshot pre-existing bindings and restore them on failure/panic/release cleanup; native errors are checked. If a rollback native call itself fails, cleanup reports error and context teardown fails closed/leaks rather than freeing unsafe state. However there is no atomic native multi-resource call: another thread/raw FFI or future concurrent caller can interleave between per-resource native RPCs and observe/change partial group state; concurrent safe Rust use is blocked by `!Send`/`!Sync`/borrowed context, but provider contract cannot rely solely on caller discipline for a future multi-thread scheduler.
- `ExpertStore::bind_expert_group_replacing`/`unbind_group` (shared registry) validates entire requested group before mutating registry maps; model-level native loop happens around it and rollback handles safe single-thread failures. Paged/expert model nested operations also use owner-thread context execution gates/callbacks; no cross-context atomic group mutation claim.

### Evidence

- Source: `crates/forge-core/src/gpu/expert.rs` lines ~1799–1864 (`native_bind`/`native_unbind`/`native_unregister`), ~1877–1966 (`bind_expert_group`/`unbind_expert_group` loops and complete previous snapshot), ~1969–1985 (`restore_bound_expert_group`), `gpu/expert_demand.rs` binding snapshots (`snapshot_binding`/`cleanup_created`, ~88–139, ~387–581); `native_streaming.rs::bind_expert_group_replacing` (~1047–1197) validates group then commits registry.
- Tests/evidence: `native_cuda_callback_rollback_preserves_preexisting_full_group` and `native_cuda_demand_rollback_restores_preexisting_bindings` (RTX 3050, stabilization campaign) validate safe single-thread rollback and full-group restoration on native failure injected via busy second context; no test can interleave another native thread between per-resource calls under safe API; raw-FFI concurrency not tested.
- Evidence class: single-owner rollback behavior **HARDWARE-VALIDATED** for documented tests; native single-call group atomicity **UNSUPPORTED** (not implemented); multi-thread native interleaving **UNTESTED/UNSUPPORTED** by safe contract.
- Stabilization baseline `FC-STAB-D03`: per-resource native RPCs, rollback hardened for safe single-thread paths, deferred architectural follow-up (single native group call/gate).

### Failure or consistency implications

- Under safe single owner thread, a mid-group native failure leaves temporary native partial state only while rollback runs; rollback restores previous group and Rust registry; if rollback fails, context cleanup fails closed/leaks rather than freeing pointers referenced by native slots. This is considered safe under current owner-thread contract but not atomic to external observers/raw FFI.
- Under concurrent native calls or a future multi-thread scheduler, observers/kernels could see a partially unbound/bound group between RPCs (e.g., no experts bound after unbinding previous group before binding new group, or mixed old/new experts). Kernel execution during that window could read missing/null/incorrect expert pointer or wrong expert set; callback mutation currently gated to sole active/inflight context and excluded from concurrent contexts, but a scheduler must not assume native group atomicity beyond this.
- Native group operation failure atomicity across rollback calls is not guaranteed if rollback itself fails; fail-closed mitigation is to retain/leak/quarantine and refuse teardown, not silently continue.

### Pipeline dependency analysis

Initial pipeline scope is **single process, single device/context owner thread, single active execution context for mutation**, with pipeline publication/binding scheduled on that owner thread (consistent with existing callback/sole-context rules). Under this serialized owner-thread scope, per-resource native group calls plus safe API validation/complete-snapshot rollback are sufficient to publish an expert group when no concurrent native mutation/kernel is in flight against that tensor; the async transfer job itself transfers bytes to destination buffers and does **not** perform compute mutation concurrently. A future multi-threaded scheduler or concurrent context mutation/window swapping would require native single-call group atomicity (or an equivalent native gate/transaction); it is not needed for first owner-thread pipeline under explicit serialization. This does not resolve D03 as a general provider limitation.

### Initial-scope decision

**Explicitly excluded from first pipeline** (native single-call group atomicity is not required/claimed; initial pipeline explicitly serializes all group binding/replacement/unbinding/publication to the single sole owner/decode thread and forbids concurrent cross-thread group mutation, concurrent binding while a job/compute window is active, and multi-context mutation).

- First pipeline may publish/bind completed expert groups via existing safe APIs only on the allowed owner thread after completion proof and context quiescence/window rules; it must not assume native group RPCs are one atomic transaction observable by other threads.
- If a future milestone introduces multi-thread scheduling, concurrent context mutation, concurrent window replacement or raw-FFI/interleaved group mutation, native single-call group atomicity (or an equivalent provider group transaction/gate) becomes a prerequisite in a separate milestone, not an implicit extension of async transfer.

### Required follow-up, if any, and owner

- **Owner:** forgeCORE native/provider for any future single-call atomic group operation or validated native gate; RAMforge scheduler for initial owner-thread serialization/publication sequencing.
- **Separate prerequisite milestone (not authorized now):** if concurrent/multi-thread group mutation is desired, design/add native atomic group bind/unbind/replace API semantics (complete old/new group transaction, failure rollback atomicity, context gate, pointer validation, generations, no partial visibility) with tests. Not required before first owner-thread pipeline, but required before any concurrency widening; D03 remains deferred/open.

## Consolidated scope table

| Item | Initial-scope decision | Underlying blocker status | Owner | Follow-up |
|---|---|---|---|---|
| **B1** Populated model-level GPU paged-KV fork | **Explicitly excluded from first pipeline** (historical decision) | **Implemented and validated 2026-12-31** (`FC-PAGED-FORK-01`, native patch 0015): populated fork/shared refs/cell membership/rollback passed `native_cuda_model_paged_kv_populated_fork` (`cuda_paged_kv_ownership_real` 6/0) | forgeCORE native/Rust; RAMforge consumer | Adopt provider revision; retire legacy workaround in consumer campaign |
| **B2** Generic `Context::memory()` surgery while GPU paged-KV active | **Explicitly excluded from first pipeline** (historical decision) | **Implemented and validated 2026-12-31** (`FC-PAGED-KV-B2`): generic mutations/legacy bridge/state I/O fail closed; provider coherence checks + mirror sync passed CPU/CUDA/RTX 3050 (`native_cuda_model_paged_kv_mutation_integrity_guards`) | forgeCORE provider; RAMforge consumer | Adopt provider revision; keep using provider-owned `gpu_paged_kv_*` lifecycle/forks/COW |
| **B3** Native single-call group atomicity | **Explicitly excluded from first pipeline** (historical initial-pipeline decision; provider capability unchanged) | **Implemented and validated 2026-12-31** (`FC-PAGED-KV-B3`, 2026-12-28): additive native patch 0016 single-call expert group bind/replace/unbind transaction + staged Rust prepare/commit/outcome verification (`NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`); `native_cuda_model_expert_group_atomicity` passed | forgeCORE native/provider; RAMforge scheduler | Adopt published provider revision; keep owner-thread serialization policy in scheduler; coordinate adoption before any concurrency widening |
| **D08** Paged-KV copy/COW destination-byte rollback | **Explicitly excluded from first pipeline** (historical initial-pipeline decision) | **Implemented and validated 2026-12-31** (`FC-PAGED-KV-D08`, 2026-12-28): device-local pre-image staging + dirty-range verified restoration + fail-closed quarantine for `copy_block`/`cow_prepare_write` (`CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1`, `FailedRolledBack`); `native_cuda_paged_kv_byte_transaction_restores_destinations` passed | forgeCORE provider; RAMforge consumer | Adopt provider revision deliberately, accounting for temporary pre-image/scratch memory and D2D traffic; real CUDA allocator-OOM/benchmarks not claimed |
| **D09** Transactional scratch resource management | **Explicitly excluded from first pipeline** (historical provider hardening) | **Implemented and validated 2026-12-31** (`FC-PAGED-KV-D09`): bounded exclusive scratch pool/reuse/staged guard/accounting; CPU/CUDA workspace and RTX paged-KV suites passed | forgeCORE provider; RAMforge consumer | Adopt provider revision; account cached scratch bytes via observation; no measured performance claim |
| **D10** Pressure-aware scratch reclamation | **Explicitly excluded from first pipeline** (historical provider hardening) | **Implemented and CPU/CUDA workspace validated 2026-12-31** (`FC-PAGED-KV-D10`): typed-OOM-only idle reclaim and single retry; failure-injection tests passed; no real CUDA allocator-OOM pressure/VRAM measurement | forgeCORE provider; RAMforge consumer | Adopt if desired; no performance/VRAM improvement claim |

These decisions are **forgeCORE proposed initial scope**; RAMforge acceptance is recorded separately in [`RAMFORGE_PROVIDER_CONTRACT.md`](RAMFORGE_PROVIDER_CONTRACT.md) and is not assumed.

## Convergence note (2026-12-19, mutually acknowledged)

RAMforge's independent architecture proposal, preliminary Checkpoint 3
comparison (`497d73a`), and final Checkpoint 4 acceptance at public `main`
`1305190395c230cf9a2afc51ffff2f4dee28d184` (issue #16 final comment
`#issuecomment-7873321450`; pin `55166f9` unchanged) mutually confirm B1
populated model fork, B2 generic `Context::memory()` mutation, B3 concurrent
group mutation/native atomicity and paged-KV COW byte-rollback dependence as
`OUT OF SCOPE` for the initial async expert pipeline/contract, with forgeCORE
acceptance at `73d2610`. Underlying blockers/conflicts `D01`/`D02`/`D03`/
`D08`/`XR-02` remain open at that convergence baseline and are not resolved by
exclusion; guards/documentation and removal of new-pipeline reliance on the
RAMforge `Memory::copy_seq` workaround are required. The separate B2 provider
fail-closed guard milestone remains required before combining GPU paged-KV
with async jobs; any future inclusion requires a separate provider contract/
validation milestone. Initial contract scope is H2D expert transfer only, not
paged-KV D2D/COW/fork. **Provider follow-ups (2026-12-27/28, validated
2026-12-31):** B1, B2, B3 and D08 are implemented by FC-PAGED-FORK-01,
FC-PAGED-KV-B2, FC-PAGED-KV-B3 and FC-PAGED-KV-D08 and passed the full
CPU/CUDA/RTX 3050 validation campaign; D09/D10 provider scratch hardening is
also implemented and validated to the documented CPU/CUDA scope. The
convergence note remains historical and initial-pipeline scope decisions are
unchanged. D08 byte rollback applies only to provider copy/COW APIs and does
not change raw-FFI limits; external-model/manual validation remains NOT TESTED.

