# R14 extensions — Per-resource deferred-release completion and native Paged-KV copy/fork/COW

Status: **COMPLETE for the RAMforge M3 dependency scope** (2026-12-18;
populated model-level fork capability added by FC-PAGED-FORK-01 on 2026-12-27
and validated 2026-12-31). This delivery is the ownership/lifetime extension
requested after R13, not the overlapped-scheduler milestone from the earlier
roadmap. Both scopes are independent and additive; R11.4–R13 APIs, C ABI
layouts, contract versions and evidence are preserved. No RAMforge file was
modified; see [`PAGED_KV_POPULATED_FORK.md`](PAGED_KV_POPULATED_FORK.md) for
the later additive populated-fork contract and patch 0015.

## 1. Baseline and audit findings

- Repository `/home/neon/Documents/CODE LOCAL/forge/forgeCORE`, branch `main`.
- Initial/final upstream pin unchanged: `v0.5.0`
  `7fe450e19305b828c199d602c23a8337aaa1f03b`.
- Initial HEAD: `4308b6bce097d5d59d5a682c4a45c9da784cd5fb` (R13); remote
  `origin/main` matched; worktree clean.
- Native series remains **12 patches / 29 changed files** (no new ggml/llama
  patch was necessary). D2D copy reuses R12.0's native `cuMemcpyDtoDAsync`
  runtime path; completion/ordering reuses R13 CUDA event interop.
- Shared `native_streaming` registry remains the only resource registry.

Audit found:

1. R13 deferred release dropped payloads when the last `Rc<ResourceCore>`
   retention disappeared, but published no exact-generation public
   completion token or release-state observation. A released resource could
   not be queried for active/retired/destroyed progress, and re-requesting
   release was only a `NotFound` error.
2. R12.4 Paged-KV had external-block registration, sequence block tables,
   store/attention, leases and COW rejection (`Unsupported` when a write
   touched shared/immutable blocks), but no native block D2D copy, no sequence
   fork, no transactional COW remap, and no public shared-ownership
   observation beyond raw `sequence_refs`.
3. R12.0 already provides asynchronous D2D transfers between runtime device
   buffers and targeted events; R13 event interop lets native ggml streams
   wait on their completion. These are sufficient and safer than adding a
   second copy path or sharing streams.

## 2. Milestone A — per-resource deferred-release completion

New contract `NATIVE_STREAMING_RELEASE_COMPLETION_CONTRACT_VERSION = 1` in
`forge_core::native_streaming` (re-exported at crate root):

```rust
pub const NATIVE_STREAMING_RELEASE_COMPLETION_CONTRACT_VERSION: u32 = 1;

pub enum NativeStreamingReleaseState {
    Active,
    ReleaseRequested,
    Destroyed,
    Failed(String),
}
pub struct NativeStreamingReleaseObservation {
    pub contract_version: u32,
    pub resource_id: u64,
    pub resource_generation: u64,
    pub state: NativeStreamingReleaseState,
    pub release_requested: bool,
    pub retired: bool,
    pub destroyed: bool,
    pub deferred: bool,
    pub outstanding_operations: u32,
    pub outstanding_read_leases: u32,
    pub outstanding_write_leases: u32,
    pub outstanding_retained_references: u32,
}
pub struct NativeStreamingReleaseCompletion { /* exact id/generation tracker */ }
impl NativeStreamingReleaseCompletion {
    pub fn resource_id(&self) -> u64;
    pub fn resource_generation(&self) -> u64;
    pub fn query(&self) -> NativeStreamingReleaseObservation;
    pub fn observation(&self) -> NativeStreamingReleaseObservation;
    pub fn is_destroyed(&self) -> bool;
    pub fn wait_timeout(&self, timeout: Duration)
        -> Result<NativeStreamingReleaseObservation, GpuError>;
}
```

Semantics:

- `Active` → logical release requested: the entry is removed from the active
  registry, bindings are cleared, new lookups/uses fail; the payload is
  retired.
- If no retention remains, payload destruction happens synchronously before
  the release call returns and the completion reports `Destroyed`.
- If an operation lease, read/write lease or retained tensor reference remains,
  the state is `ReleaseRequested` with exact outstanding counts. `deferred` is
  true while waiting and clears when `Destroyed`; the original outcome's
  `deferred` value is preserved for deterministic repeated release results.
- The completion handle holds **only the release tracker**, never the payload,
  so polling/waiting cannot itself defer destruction.
- Physical `Destroyed` is recorded only after the payload has been dropped
  (`ResourceCore::drop` first takes/drops the payload, then updates state).
- Completion is keyed by exact `(resource_id, resource_generation)`. A stale
  handle keeps observing its old generation after id reuse (ABA-safe);
  `release_completion(id, wrong_generation)` returns `StaleGeneration` rather
  than binding to a newer allocation.
- `wait_timeout` is polling on local tracker state (`NotReady` on timeout, no
  CUDA/global device synchronization). `Failed` is returned if a reliable
  failure is recorded; current destruction is an infallible payload drop, and
  release-validation failures return typed `GpuError` without creating a
  release request.
- Existing `release_block` / `release_dense_resource` /
  `release_expert_resource` / model-level release methods retain their strict
  R12/R13 behavior. Additive `*_with_completion` methods return
  `(NativeStreamingReleaseOutcome, NativeStreamingReleaseCompletion)` and are
  repeatable for the same exact generation.

Public additive entry points:

- `GpuDenseStreaming::{release_dense_resource_with_completion, release_completion}`
- `GpuExpertStreaming::{release_expert_resource_with_completion, release_completion}`
- `GpuPagedKv::{release_block_with_completion, release_completion}`
- `Context::{gpu_paged_kv_release_block_with_completion,
  gpu_paged_kv_release_completion, gpu_expert_release_buffer_with_completion,
  gpu_expert_release_completion}`

## 3. Milestone B — native Paged-KV D2D copy, fork and COW

New contract `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1`.

### 3.1 Native block D2D copy

```rust
pub const CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION: u32 = 1;
pub enum GpuPagedKvCopyState { Pending, Completed, Failed }
pub struct GpuPagedKvCopyObservation {
    pub contract_version: u32,
    pub source_resource_id: u64,
    pub source_resource_generation: u64,
    pub source_block_id: u64,
    pub source_block_generation: u64,
    pub destination_resource_id: u64,
    pub destination_resource_generation: u64,
    pub destination_block_id: u64,
    pub destination_block_generation: u64,
    pub k_bytes: u64,
    pub v_bytes: u64,
    pub total_bytes: u64,
    pub async_d2d: bool,
    pub k_direction: GpuTransferDirection,
    pub v_direction: GpuTransferDirection,
    pub host_staging_bytes: u64,
}
pub struct GpuPagedKvCopyOperation { /* K/V transfers, fence, leases */ }
impl GpuPagedKvCopyOperation {
    pub fn observation(&self) -> &GpuPagedKvCopyObservation;
    pub fn completion_fence(&self) -> &GpuResourceFence;
    pub fn state(&self) -> GpuPagedKvCopyState;
    pub fn query(&mut self) -> Result<GpuPagedKvCopyState, GpuError>;
    pub fn wait_timeout(&mut self, timeout: Duration)
        -> Result<GpuPagedKvCopyState, GpuError>;
    pub fn wait(&mut self) -> Result<GpuPagedKvCopyState, GpuError>;
    pub fn transfer_reports(&self)
        -> Result<(GpuTransferReport, GpuTransferReport), GpuError>;
}
```

Implementation path:

1. `GpuPagedKv::copy_block(src_resource_id/gen, dst_resource_id/gen, stream)` /
   `Context::gpu_paged_kv_copy_block(...)` validate both blocks are registered
   in the same runtime/device, distinct, equal byte geometry; destination must
   be mutable, unmapped (`sequence_refs == 0`), and free of conflicting leases.
2. Acquires a shared `NativeStreamingOperationLease`, source shared-read lease
   and destination exclusive-write lease through the shared registry.
3. Submits two R12.0 transfers on the supplied CUDA stream using the exact
   external block K/V `GpuBuffer`s at their registered byte offsets. Native
   R12.0 selects `cuMemcpyDtoDAsync` on that stream (`DeviceToDevice`,
   asynchronous, not pinned-host). Host staging would be selected only for
   host-device endpoints; neither endpoint is host memory.
4. Records a `GpuResourceFence` after both submissions. `query`/`wait`/
   `wait_timeout` observe the transfer reports + fence; `completion_fence`
   orders native ggml attention/store streams via `GpuGgmlSession::wait_for_fence`
   without global synchronization.
5. Holds all leases/resources until completion is observed; `Drop` waits on
   the operation's own fence before dropping leases. A failed/mid-submission
   error drains any already-submitted transfer and returns typed errors without
   publishing any sequence mapping.

**Context-created operation lifetime (FC-CONTEXT-RETIREMENT, 2026-12-31):**
`Context::gpu_paged_kv_copy_block` returns the same caller-owned
`GpuPagedKvCopyOperation` without a session tracker association
(`retirement: None`). The operation independently retains its R12 transfers and
fence, operation/read/write leases over `PagedKvBlockPayload` view buffers and
runtime keepalive, and pre-image scratch leases. `Context::drop` has no success
status and only drops Context-local llama/store references, so it cannot destroy
resources retained by an unresolved operation; Context teardown and owner-thread
queue drain may occur in either order. Callers must keep base `GpuBuffer` owners
alive until operation/queue terminal disposition and use the owner-thread
retirement queue/explicit wait for completion/failure. See
[`evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md`](evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md).

### 3.2 Sequence fork

`GpuPagedKv::fork_sequence(source, destination, destination_generation,
expected_destination_generation)` and
`Context::gpu_paged_kv_fork_sequence(...)`:

- Source sequence must exist; source and destination sequences differ.
- Destination validation uses the same generation/retention validation as
  `bind_sequence`: destination generation and committed token count are copied
  from source, block ids are shared (retentions acquired), each sequence has
  independent metadata/generation and independent retention vector.
- For model-level paged KV the native llama sequence table is updated only
  after full store validation; a native error leaves the Rust and native
  destination unchanged. All retentions are acquired before the commit, and
  validation failures roll back nothing because no mutation occurred.
- **Update (2026-12-27, FC-PAGED-FORK-01):** populated model-level fork is now
  implemented by native patch 0015's atomic
  `llama_context_paged_kv_fork_sequence`, which shares the source block table
  and copies cell/position membership (replacing the historical
  `paged_kv_set_sequence`-only path that supported only empty sources). The
  existing method signature is preserved and
  `CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION = 1` is additive. See
  [`PAGED_KV_POPULATED_FORK.md`](PAGED_KV_POPULATED_FORK.md) and
  [`evidence/FC_PAGED_FORK_01_2026-12-27/README.md`](evidence/FC_PAGED_FORK_01_2026-12-27/README.md);
  validated 2026-12-31 (RTX 3050 populated-fork test passed).
- **Update (2026-12-28, FC-PAGED-KV-B2):** generic `Context::memory()` mutation
  and legacy host paged-KV bridge/state I/O paths now fail closed while a
  model-level GPU paged-KV session is active, and provider
  operations/observations validate native/mirror coherence
  (`PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION = 1`, validated 2026-12-31).
  **Update (2026-12-28, FC-PAGED-KV-B3):** model-level expert group
  bind/replace/unbind now use additive native patch 0016 single-call
  transactions and staged Rust prepare/commit
  (`NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`, validated 2026-12-31).
  **Update (2026-12-28, FC-PAGED-KV-D08):** provider `copy_block` and
  `cow_prepare_write` (standalone/model) now stage device-local destination
  pre-images before writes and restore dirty ranges on proven-quiescent
  failures or fail closed when quiescence/restoration is unproven
  (`CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1`,
  `GpuOperationSafetyState::FailedRolledBack`, validated 2026-12-31). See
  [`PAGED_KV_MUTATION_INTEGRITY.md`](PAGED_KV_MUTATION_INTEGRITY.md),
  [`NATIVE_EXPERT_GROUP_ATOMICITY.md`](NATIVE_EXPERT_GROUP_ATOMICITY.md) and
  [`PAGED_KV_COW_BYTE_TRANSACTIONS.md`](PAGED_KV_COW_BYTE_TRANSACTIONS.md).
  Full B1/B2/B3/D08/D09/D10 validation evidence is in
  [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).
- Shared blocks cannot be mutated directly: `store_layer`/`store_layer_async`
  reject immutable blocks and blocks with `sequence_refs > 1` with
  `Unsupported`; releasing a mapped block returns `Busy`.

### 3.3 Transactional atomic COW

```rust
pub struct GpuPagedKvCowDestination {
    pub source_block_id: u64,
    pub destination_resource_id: u64,
    pub destination_resource_generation: u64,
}
impl GpuPagedKvCowDestination { pub const fn new(...) -> Self; }
pub struct GpuPagedKvCowReport {
    pub contract_version: u32,
    pub changed: bool,
    pub sequence: GpuPagedKvSequenceObservation,
    pub copied_blocks: Vec<GpuPagedKvCopyObservation>,
    pub bytes_copied: u64,
    pub host_staging_bytes: u64,
}
```

`GpuPagedKv::cow_prepare_write(sequence, positions, destinations,
expected_sequence_generation, stream)` and model-level
`Context::gpu_paged_kv_cow_prepare_write(...)`:

1. Validate non-empty positions, sequence generation matches expected, bounds,
   and classify touched blocks needing COW (`immutable` or `sequence_refs > 1`).
   If none need COW, return `changed=false` with no copy (subsequent writes to
   a private block do not copy).
2. Validate every needed spare destination before submitting anything:
   registered, distinct, mutable, unmapped, not already in the sequence,
   same runtime/bytes, unique destination blocks; missing/reused/mapped
   destinations return typed errors with original mapping untouched.
3. Acquire new-mapping retentions via sequence-binding validation, then submit
   native D2D copies on `stream`; wait each via the copy operation's targeted
   completion fence. Any submission/copy failure stops before commit, drops
   all provisional retentions/leases, preserves original mapping and never
   publishes a destination.
4. For model-level KV, invoke native `llama_context_paged_kv_set_sequence`
   with the new block table and generation (expected = prior generation); a
   native failure returns before store commit with original mapping preserved.
5. Atomically replace the sequence state under a new generation; old
   sequence retentions are dropped only after commit, so source ownership is
   not decremented early and other sequences keep their shared blocks.
6. Report copied blocks, bytes (`k_bytes+v_bytes` per copied block),
   `host_staging_bytes=0`, and the new sequence observation. Then existing
   `store_layer` writes new K/V values into the now-private destination blocks;
   the original/other sequences retain their contents.

Shared ownership observation:

- `GpuPagedKvBlockObservation::{shared(), mutable_private()}`.
- `GpuPagedKv::shared_blocks()` /
  `Context::gpu_paged_kv_shared_blocks()` filter blocks with
  `sequence_refs > 1`; observations expose `sequence_refs`,
  `mapped_logical_blocks`, immutable flag and streaming observation.

## 4. Real RTX 3050 validation

Device: NVIDIA GeForce RTX 3050 Laptop GPU, compute capability 8.6, driver
620.85.02, CUDA UMD/driver API 13050, ggml `CUDA0`.

- `cuda_deferred_release_real` **2/2 passed**: dense async release with
  operation/read leases + retained output, deferred `ReleaseRequested`,
  `NotReady` timeout, destruction after output drop, repeated release
  determinism, completion lookup, generation ABA isolation, stale generation
  rejection; paged standalone + model-level deferred release with operation
  lease and repeated release/cleanup. Logged evidence:
  `outcome_deferred=true`, `ReleaseRequested -> Destroyed`,
  `generation_reuse_isolated=true`, zero leaks.
- `cuda_paged_kv_ownership_real` **3/3 passed**:
  - D2D copy + stream ordering: `bytes=128`, `d2d_delta=128`,
    `h2d_delta=0`, `d2h_delta=0`, `host_staging_bytes=0`; payload readback
    matches source K/V byte-for-byte; attention after `wait_for_fence`
    matches expected copied payload; negative mapped/immutable/same-block copy
    errors; release destination while copy pending deferred until copy leases
    drop.
  - Fork/COW: fork shared refs 2, stale/missing fork rollback, both sequences
    reject direct shared writes, release mapped `Busy`, COW copy
    `copied_blocks=1`, `bytes=128`, `d2d_delta=128`, `h2d_delta=0`,
    `d2h_delta=0`, `host_staging_bytes=0`; original sequence unchanged,
    copied payload attention parity, missing/mapped/stale COW rollback,
    subsequent private write `changed=false`, write changes only sequence 1,
    fork chain/release lifecycle, zero leaks.
  - Model-level Context fork/copy/COW: native sequence tables updated and
    observed; release completion clean, zero leaks.
- CPU-safe contract tests: `gpu_paged_kv_cpu_contract` 3/3 (new ownership
  contract version/destination test), `cuda_async_cpu_contract` 3/3;
  `forge-core` lib unit tests include 3 new deferred-release state/ABA tests.
- Full workspace CPU `scripts/verify.sh` and CUDA-enabled workspace suite:
  **518 passed, 0 failed, 67 ignored** (both).
- Preserved real regressions: R12.4 paged KV 5/5 (with local Qwen2.5-1.5B
  Q4_0 behavioral validation), R13 async 3/3, R12.3 expert 3/3, R12.2 dense
  2/2, R12.1 proof 1/1, R12.0 driver 7/7, staging 9/9.

## 5. Limitations and non-claims

- No new native llama.cpp/ggml patch was needed; series remains 12 patches /
  29 files. D2D copy uses R12.0 runtime transfers, not a new CUDA kernel.
- D2D copy is between registered paged-KV blocks only, not arbitrary host
  buffers; no host staging is performed or claimed.
- Direct `copy_block` destination must be mutable and unmapped. It does not
  automatically publish mappings; COW publication is `cow_prepare_write`.
- No CUDA fault injection: rollback is validated for validation/submission
  failures and mapping/native rollback paths; asynchronous CUDA transfer
  failure is reported as `Failed`/error and never published, but no artificial
  hardware fault was injected.
- `cow_prepare_write` waits on its copies' targeted completion fences before
  committing (blocking safe Rust call, no global device synchronization); it
  does not implement an overlapped scheduling policy or async commit queue.
- `NativeStreamingReleaseCompletion::Failed` exists for reliable future
  failure reporting; current payload destruction cannot fail, so validation
  errors are returned before a release request is created.
- No RAMforge policies/budgets/eviction, no shared stream/event adoption, no
  cancellation of CUDA kernels already in flight, no quantized KV/MLA/SWA/PLE
  or mixed placement claims beyond earlier milestones.

## 6. Reproduction

```sh
cargo test -p forge-core --lib native_streaming --locked
cargo test -p forge-core --test gpu_paged_kv_cpu_contract --locked
FORGE_LLAMA_BUILD_DIR=build-cuda \
  cargo test -p forge-core --test cuda_deferred_release_real --locked -- \
    --ignored --nocapture --test-threads=1
FORGE_LLAMA_BUILD_DIR=build-cuda \
  cargo test -p forge-core --test cuda_paged_kv_ownership_real --locked -- \
    --ignored --nocapture --test-threads=1
```

Evidence: `docs/evidence/R14_PAGED_KV_OWNERSHIP/README.md`. RAMforge M3
handoff: `docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md` section 2.6.
