# Context memory mutation integrity for model-level GPU paged KV (FC-PAGED-KV-B2)

**Status:** implemented provider capability; **validated on CPU, CUDA and RTX
3050 (2026-12-31)** — mutation guards/coherence checks passed full workspace
tests and `native_cuda_model_paged_kv_mutation_integrity_guards` in
`cuda_paged_kv_ownership_real` **6/0**; publication-time text below is retained
as history. **Date:** 2026-12-28.
**Campaign:** `FC-PAGED-KV-B2` (forgeCORE issue #22).
**Baseline public `main`:** `5cf13040fe104dd3c5780559f5b56eafdd694cfc`.
**Native provenance:** unchanged — upstream `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5`, 15 patches / 30 changed files,
manifest SHA-256
`5c5c61b40f704689a19ca9deb3d26fb5c4d27011005d1883f3174cafda7ec0cf`.
This capability uses existing native paged-KV state/sequence queries and does
not add or alter a native patch or C ABI symbol.

Related records: [`PAGED_KV.md`](PAGED_KV.md),
[`PAGED_KV_POPULATED_FORK.md`](PAGED_KV_POPULATED_FORK.md),
[`PAGED_KV_SCOPE_AND_LIMITATIONS.md`](PAGED_KV_SCOPE_AND_LIMITATIONS.md),
[`API_COMPATIBILITY.md`](API_COMPATIBILITY.md),
[`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md)
and
[`evidence/FC_PAGED_KV_B2_2026-12-28/README.md`](evidence/FC_PAGED_KV_B2_2026-12-28/README.md).
**Full validation (2026-12-31):**
[`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

## 1. Problem and mutation-path inventory

A model-level GPU paged-KV context (`Context::gpu_paged_kv_open`) invokes native
paged-KV configuration and attaches a Rust `PagedKvStore` mirror holding
registered block metadata/retentions, per-sequence generations, block-id
tables and retentions. The native `llama_kv_cache` separately holds sequence
block tables, block refcounts and cell/position membership. Before this
campaign, generic context paths could mutate or replace one side without the
other.

| Path | Native effect | Previous mirror behavior | B2 disposition |
|---|---|---|---|
| `Context::memory()` → `clear`, `remove_range`, `copy_seq`, `keep_seq`, `shift_positions`, `scale_positions` | Candidate to clear tables/cells, truncate, copy/share, remove or shift native paged state | No GPU paged-KV awareness; Rust mirror/retentions unchanged | **Guarded fail-closed** when GPU paged-KV active; read-only queries remain; generic behavior unchanged when inactive |
| Legacy R11.7 host bridge: `Context::{paged_kv_configure, paged_kv_register_blocks, paged_kv_unregister_block, paged_kv_set_sequence, paged_kv_remove_sequence, export_paged_kv, import_paged_kv, observe_paged_kv}` | Configures/registers blocks, mutates sequence tables or copies sequence state through the same native paged memory | Independent host-block registry; could bypass/contradict GPU mirror | **Guarded fail-closed** while GPU paged-KV active; read-only `paged_kv_enabled`, `paged_kv_capabilities`, `paged_kv_execution_state`, `paged_kv_sequence_info`, `paged_kv_copy_block` remain unchanged |
| `Context::{import_state, import_seq_state}` | Restores whole/sequence native KV cells/tables | Native throws for external paged KV; no provider precheck | **Guarded fail-closed** before native call |
| `Context::{state_size, export_state, seq_state_size, export_seq_state}` | Native state serialization | Native throws for external paged KV; no provider precheck | **Guarded fail-closed** before native call (prevents exception crossing the safe boundary) |
| `Context::decode` / `decode_observed` | Provider-owned native decode advances native cells and committed tokens for paged sequences | Mirror block table unchanged; mirror `committed_tokens` could lag native | **Provider-owned path preserved**. Coherence contract requires `mirror.committed <= native.committed`; `gpu_paged_kv_sequence(s)` report native committed counts; `gpu_paged_kv_sync_mirror()` reconciles mirror; COW/fork reconcile before use |
| `Context::gpu_paged_kv_{open,register_block,bind_sequence,unbind_sequence,release_block,release_block_with_completion,fork_sequence,copy_block,cow_prepare_write}` | Provider-owned native mutations | Intended to update both native and mirror | **Validated before native mutation** against native/mirror coherence; existing generation/retention/atomic mirror commit rules preserved |
| `Context::{gpu_paged_kv_state, gpu_paged_kv_resources, gpu_paged_kv_resource_observation, gpu_paged_kv_shared_blocks, gpu_paged_kv_sequence, gpu_paged_kv_sequences}` | Read-only native/mirror observation | Could combine native generations with stale/missing mirror entries | **Coherence-validated**; return `GpuError::InvalidState` on disagreement instead of fabricating a combined view |
| Raw `forge-sys` / native FFI mutation | Bypasses safe Rust | Out of safe API contract | Provider coherence observations/mutations detect resulting drift and fail closed; not a supported consumer path |

## 2. Enforcement model

### 2.1 Generic `Context::memory()` mutation guard

New additive contract
`PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION = 1` with:

```rust
#[non_exhaustive]
pub enum MemoryMutationPolicy {
    Native,
    ProviderOwnedPagedKv,
}

#[non_exhaustive]
pub struct MemoryMutationIntegrityObservation {
    pub contract_version: u32,
    pub context_id: u64,
    pub policy: MemoryMutationPolicy,
    pub direct_mutations_allowed: bool,
    pub provider_owned_mutations_required: bool,
    pub paged_kv_session_active: bool,
    pub rejected_generic_mutation_attempts: u64,
}
```

Additive methods:

- `Context::memory_mutation_integrity() -> MemoryMutationIntegrityObservation`.
- `Memory::mutation_policy() -> MemoryMutationPolicy`.
- `Memory::mutation_integrity() -> MemoryMutationIntegrityObservation`.
- `Memory::try_clear(&mut self, data: bool) -> Result<()>`.

Behavior:

- **Policy `Native`** (no model-level GPU paged-KV session): every existing
  `Memory` method behaves exactly as before, including `clear(&mut self, bool)`
  and `try_clear`.
- **Policy `ProviderOwnedPagedKv`** (model-level GPU paged-KV session open):
  - `remove_range`, `copy_seq`, `keep_seq`, `shift_positions`,
    `scale_positions` and `try_clear` return a typed `memory error: ...`
    refusal before validation or native calls; zero native side effects.
  - `clear(&mut self, bool)` retains its existing `()` signature. It performs
    **no native mutation** and increments `rejected_generic_mutation_attempts`
    (the counter is also incremented by the fallible refusals). Callers that
    need an explicit error use `try_clear`.
  - Read-only `seq_limit`, `pos_min`, `pos_max`, `can_shift` continue to work.
  - Rejected attempts never modify native paged state, mirror state or
    retentions; subsequent provider decode/operations remain usable.

### 2.2 Legacy host bridge and state I/O guards

While a model-level GPU paged-KV session is active:

- Legacy host paged-KV mutators and host copy bridge return
  `PagedKvError::Unsupported("legacy host paged-KV operation `...` is blocked
  while a model-level GPU paged-KV session is active; use Context::gpu_paged_kv_* ...")`.
- Generic state serialization/export/import return a typed `state error: ...`
  refusal before native calls (external paged KV state serialization is
  unsupported natively anyway and must not bypass provider state).
- `Context::gpu_paged_kv_open` refuses to create an empty mirror over an
  existing context that has legacy host blocks registered or native paged
  blocks/sequences (`GpuError::InvalidState`).

### 2.3 Native/mirror coherence contract

New types:

```rust
#[non_exhaustive]
pub enum GpuPagedKvMirrorCoherence {
    Coherent,
    Inconsistent,
}

#[non_exhaustive]
pub struct GpuPagedKvMirrorIntegrityObservation {
    pub contract_version: u32, // PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION
    pub coherence: GpuPagedKvMirrorCoherence,
    pub native_registered_blocks: u32,
    pub mirrored_registered_blocks: u32,
    pub native_active_sequences: u32,
    pub mirrored_sequences: u32,
    pub checked_sequences: u32,
    pub native_committed_tokens: u64,
    pub mirrored_committed_tokens: u64,
    pub committed_lag_sequences: u32,
    pub native_block_references: u64,
    pub mirrored_block_references: u64,
    pub detail: Option<String>,
}
```

Additive methods:

- `Context::gpu_paged_kv_mirror_integrity(&self) ->
  Result<GpuPagedKvMirrorIntegrityObservation, GpuError>` — read-only; returns
  a structured observation with `Coherent`/`Inconsistent` and first mismatch
  detail.
- `Context::gpu_paged_kv_sync_mirror(&mut self) ->
  Result<GpuPagedKvMirrorIntegrityObservation, GpuError>` — validates
  coherence, reconciles mirror `committed_tokens` from native sequence facts,
  and returns the post-sync observation.

Coherence invariants checked against existing native
`llama_context_paged_kv_state`, `llama_context_paged_kv_sequence_info` and
streaming paged-KV resource observations:

1. Native registered block count equals mirror block count; native active
   sequence count equals mirror sequence count.
2. Every mirror block has exactly one native paged-KV block resource with the
   same block id/generation, immutable flag, byte size, rollback-safe sequence
   reference count and `bound` flag.
3. Every mirror sequence exists natively with exact generation, block count and
   capacity (`n_blocks * block_tokens`); native committed tokens do not exceed
   capacity; mirror committed tokens never exceed native committed tokens.
4. Native decode progress may leave mirror committed tokens behind native
   (`committed_lag_sequences`); this is an explicitly bounded, observable lag,
   not incoherence. Provider-owned COW/fork paths reconcile native committed
   tokens before using them, and observations report native committed tokens.
5. Any disagreement makes strict provider operations fail with
   `GpuError::InvalidState("paged KV mirror integrity violation during ...")`
   before native mutation; no mirror/retention update is committed. Existing
   quarantine/safety behavior remains layered on top.

Provider mutation checks:

- `register_block`, `bind_sequence`, `unbind_sequence`, `release_block`,
  `release_block_with_completion`, `copy_block`, `fork_sequence` and
  `cow_prepare_write` validate coherence before native calls.
- `cow_prepare_write` validates native sequence generation/block count/capacity
  before synchronizing committed tokens, preventing a stale mirror from being
  overwritten by a mismatched native sequence.
- `fork_sequence` validates the source against native sequence facts before the
  atomic native fork, then commits the destination mirror.
- Observations (`state`, `resources`, `resource_observation`, `shared_blocks`,
  `sequence`, `sequences`) validate the relevant coherence invariants and fail
  closed rather than mixing native and stale mirror fields.

## 3. Compatibility and ownership

- Existing public signatures, error prefixes, C ABI/layouts, native pin/patch
  series and contract versions are unchanged. New public items are additive;
  new observation enums/structs are `#[non_exhaustive]`.
- `Memory::clear(&mut self, bool)` remains source-compatible; its refusal
  behavior under provider-owned paged KV is documented and observable through
  the observation counter and `try_clear`.
- Generic `Memory` mutations remain enabled for non-GPU-paged contexts (CPU
  host paged mode, contiguous models and ordinary `kv_state` workflows).
- No RAMforge or Studio edits; RAMforge still owns scheduling, admission,
  budgets, cache policy and supervision. ForgeCORE owns native state, mirror
  coherence, generations, retentions and fail-closed behavior.
- Native pin/provenance is preserved (no patch 0016): existing native paged-KV
  state/sequence/resource queries are sufficient.

## 4. Limits and remaining work

- **B3** (native single-call expert group atomicity) was not expanded here and
  remains out of scope for B2; it is subsequently implemented in source by
  FC-PAGED-KV-B3 (additive native patch 0016 + staged Rust prepare/commit,
  `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`, validated 2026-12-31;
  see [`NATIVE_EXPERT_GROUP_ATOMICITY.md`](NATIVE_EXPERT_GROUP_ATOMICITY.md)).
  **D08** (paged-KV copy/COW destination-byte rollback) is subsequently
  implemented in source by FC-PAGED-KV-D08 (device-local pre-image staging +
  dirty-range verified restoration + fail-closed quarantine for provider
  `copy_block`/`cow_prepare_write`;
  `CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1`,
  `GpuOperationSafetyState::FailedRolledBack`, validated 2026-12-31; see
  [`PAGED_KV_COW_BYTE_TRANSACTIONS.md`](PAGED_KV_COW_BYTE_TRANSACTIONS.md)).
- Raw FFI mutations are outside the safe provider contract; coherence checks
  detect their resulting drift at the next provider observation/mutation and
  fail closed rather than repairing it automatically.
- Post-publication validation (2026-12-31) passed CPU/CUDA workspace tests and
  RTX 3050 `native_cuda_model_paged_kv_mutation_integrity_guards`; no
  performance/failure-injection claim beyond executed tests is made, and manual
  validation remains **NOT TESTED**.

## 5. B2 compile correction (2026-12-31, forgeCORE issue #25)

A downstream compile check at public baseline `5e80585` exposed five Rust
diagnostics confined to this module's mirror-integrity implementation:

- `map_paged_status` required `&'static str` although `validate_sequence_mirror`
  accepts `&str` and `GpuError` stores owned formatted strings. It now accepts
  `&str`; error kinds, message text and status mapping are unchanged.
- The initial registered-block and active-sequence mismatch branches read
  `observation` fields inside `format!` while passing `&mut observation` to
  `record_mirror_issue`, causing two borrow conflicts per branch. A private
  `record_mirror_count_mismatches` helper now snapshots the fields before the
  mutable call, preserving exact details, first-detail-wins behavior and the
  `Inconsistent` verdict.

No public API, contract version, mirror-coherence invariant, guard, native
patch/ABI/pin, B1/B3 or D08 byte-transaction/safety behavior changed. Follow-up
all-target compile fixes (`954bbb6`) cover crate-private staged expert-group
`Debug`, corrected unbound/stale-generation tests and unit-returning
`synchronize` calls. CPU validation passed: workspace/all-targets check,
Clippy 0 errors, paged-KV unit 4/0, expert-group 14/0, CPU/API contracts 3/0
and 6/0, `forge-core --lib` 215/0/5, workspace 576/0/90; native pin/patches
verified. **GPU/CUDA hardware validation remains deferred / NOT TESTED.** See
[`evidence/FC_PAGED_KV_COMPILE_FIX_25_2026-12-31/README.md`](evidence/FC_PAGED_KV_COMPILE_FIX_25_2026-12-31/README.md).
