# FC-PAGED-KV-B2 — Context Memory Mutation Integrity

> **Post-publication validation addendum (2026-12-31):** this dated
> publication-time record is preserved as history. Full CPU/CUDA/RTX 3050
> validation is recorded in
> [`../FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](../FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md);
> that campaign supersedes the deferred/unexecuted validation status below and
> includes focused defect corrections `6fe9a7d`, `dc56d64` and `2b8a296`.

**Date:** 2026-12-28
**Repository:** forgeCORE (`NeonMC23/forgeCORE`), issue
[#22](https://github.com/NeonMC23/forgeCORE/issues/22)
**Baseline public `main`:** `5cf13040fe104dd3c5780559f5b56eafdd694cfc`
(FC-PAGED-FORK-01)
**Branch:** `campaign/paged-kv-memory-mutation-integrity`
**Status:** implementation/docs published as coherent commits; **compilation,
native replay/build, ABI probes, tests, benchmarks, hardware checks, GPU
workloads and verification scripts NOT EXECUTED** in this campaign per explicit
task constraint. Manual validation **NOT TESTED**. Evidence class: source
inspection + contract documentation only.

## 1. Investigation result

Mutation paths affecting model-level GPU paged-KV sequence state or the Rust
`PagedKvStore` mirror were traced through `memory.rs`, `context.rs`,
`context/paged_kv.rs`, `context/gpu_paged_kv.rs`, `gpu/paged_kv.rs` and the
unchanged native b13531 patched source:

1. Generic `Context::memory()` mutators (`clear`, `remove_range`, `copy_seq`,
   `keep_seq`, `shift_positions`, `scale_positions`) called native
   `llama_memory_*` directly with no paged-KV check, leaving native sequence
   tables/cells/refcounts and mirror block tables/retentions divergent.
2. Legacy R11.7 host paged-KV bridge methods (`paged_kv_configure`,
   `paged_kv_register_blocks`, `paged_kv_unregister_block`,
   `paged_kv_set_sequence`, `paged_kv_remove_sequence`, `export_paged_kv`,
   `import_paged_kv`, `observe_paged_kv`) operate on the same native paged
   memory and could bypass the GPU mirror.
3. `Context::{state_size, export_state, import_state, seq_state_size,
   export_seq_state, import_seq_state}` reach native paged state
   serialization/import; native paged memory throws for external paged KV and
   generic import would mutate cells without mirror synchronization.
4. `Context::decode` is provider-owned and advances native paged sequence
   cells/committed tokens; mirror block tables/refcounts are unchanged, while
   mirror `committed_tokens` may legitimately lag native until reconciled.
5. Provider-owned `Context::gpu_paged_kv_*` methods maintain both native and
   mirror, but observations and COW synchronization did not validate native
   sequence generation/block count or native resource refcounts against the
   mirror before combining/updating state.

## 2. Implementation

### 2.1 Mutation-integrity contract and generic Memory guard

- Added `PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION = 1`,
  `MemoryMutationPolicy` (`Native`, `ProviderOwnedPagedKv`),
  `MemoryMutationIntegrityObservation`, `Context::memory_mutation_integrity()`,
  `Memory::{mutation_policy, mutation_integrity, try_clear}`.
- `Context::memory()` retains read-only queries; under an active model-level
  GPU paged-KV session all generic mutation methods fail closed with typed
  `Error::memory` errors and zero native side effects. `Memory::clear`
  preserves its historical `()` signature, performs no native mutation and
  increments `rejected_generic_mutation_attempts`.
- Context tracks rejected generic mutation attempts in a shared `Rc<Cell<u64>>`
  exposed through the observation; no existing signature changed.

### 2.2 Legacy bridge and state I/O fail-closed guards

- Legacy host paged-KV mutation/copy-bridge methods return
  `PagedKvError::Unsupported` with an explicit provider-owned-API message while
  a model-level GPU paged-KV session is active.
- Whole/sequence state serialization/export/import return typed `state error`
  refusals before native calls while GPU paged-KV is active.
- `gpu_paged_kv_open` refuses host-block state or pre-existing native paged
  blocks/sequences, so a new mirror is only created over a clean native paged
  state.

### 2.3 Native/mirror coherence validation and observations

- Added `GpuPagedKvMirrorCoherence` (`Coherent`, `Inconsistent`),
  `GpuPagedKvMirrorIntegrityObservation`,
  `Context::gpu_paged_kv_mirror_integrity()` and
  `Context::gpu_paged_kv_sync_mirror()`.
- Coherence checks use existing native
  `llama_context_paged_kv_state`, `llama_context_paged_kv_sequence_info` and
  streaming paged-KV resource observations:
  - registered-block and active-sequence counts;
  - per-mirror-block native resource id/generation, refcount, bound flag,
    immutable flag and byte size;
  - per-mirror-sequence native generation, block count, capacity and
    committed-token bound (`mirror.committed <= native.committed`), with count
    of sequences lagging from decode progress and native/mirror committed sums.
- Provider mutations validate coherence before native mutation; COW validates
  native sequence facts before syncing committed tokens; fork validates source
  mirror/native generation, block count and committed facts; observations fail
  closed with `GpuError::InvalidState` on mismatch instead of mixing native and
  stale mirror fields.
- `gpu_paged_kv_sync_mirror()` reconciles mirror `committed_tokens` from native
  after decode progress; decode itself remains provider-owned and documented
  lag is bounded by `mirror <= native`.
- No native patch, pin, manifest or C ABI change: native series remains 15
  patches / 30 changed files (`b13531`, manifest `5c5c61b4...`).

### 2.4 Tests added (unrun)

- `crates/forge-core/tests/cuda_paged_kv_ownership_real.rs`
  `native_cuda_model_paged_kv_mutation_integrity_guards` (ignored GPU test):
  populated model-level paged decode, mirror coherence observation with
  committed-token lag, explicit mirror sync, generic `Memory` mutation
  refusals + `clear` no-op + rejection counter + read-only queries + state I/O
  and legacy bridge refusals, coherence after rejected attempts, and continued
  provider decode/unbind/release.
- `crates/forge-core/tests/public_api_contract.rs`: contract version constant,
  policy observation on a normal contiguous context and new enum exports.

## 3. Boundary / non-goals

- No RAMforge/Studio source change; no pin adoption claim.
- B3 native single-call group atomicity and D08 COW byte rollback remain open;
  not expanded here because source inspection showed no direct dependency.
- Raw `forge-sys`/native FFI mutations remain outside the safe contract; the
  new coherence checks detect resulting drift and fail closed.
- No new native patch was required; preserved upstream pin/patch provenance.

## 4. Deferred validation commands (NOT RUN)

Run from a fresh worktree of the published commit against a clean native tree;
do not run GPU workloads while the user's game occupies the GPU.

```sh
# Formatting/syntax only (no compile/test)
rustfmt --edition 2021 --check \
  crates/forge-core/src/memory.rs \
  crates/forge-core/src/context.rs \
  crates/forge-core/src/context/paged_kv.rs \
  crates/forge-core/src/context/gpu_paged_kv.rs \
  crates/forge-core/src/gpu/paged_kv.rs \
  crates/forge-core/src/lib.rs \
  crates/forge-core/tests/cuda_paged_kv_ownership_real.rs \
  crates/forge-core/tests/public_api_contract.rs

# CPU build/contracts (native tree already built for 15-patch/30-file series)
cargo check --workspace --all-targets --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test -p forge-core --test public_api_contract --locked
cargo test -p forge-core --lib --locked
cargo test --workspace --locked

# Existing + new ignored RTX 3050 validation (GPU required; deferred)
export FORGE_LLAMA_BUILD_DIR=build-cuda
cargo test -p forge-core --test cuda_paged_kv_ownership_real --locked -- \
  --ignored --nocapture --test-threads=1 \
  native_cuda_model_paged_kv_mutation_integrity_guards
cargo test -p forge-core --test cuda_paged_kv_ownership_real --locked -- \
  --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_paged_kv_real --locked -- \
  --ignored --nocapture --test-threads=1 \
  --skip native_cuda_model_paged_kv_qwen25_real_prefill_decode_append
cargo test -p forge-core --test cuda_paged_kv_ownership_real --locked -- \
  --ignored --nocapture --test-threads=1 \
  native_cuda_model_paged_kv_populated_fork

# Docs/fixtures
sh scripts/check-docs.sh
sh scripts/check-fixtures.sh
```

## 5. Unresolved risks / limitations

- **No compilation:** Rust type/borrow/lifetime correctness of the new context
  and `Memory` fields, mirror-integrity helpers and test code is unverified;
  `cargo check`/Clippy must run first.
- **Coherence validation semantics:** the added checks assume native
  `llama_context_paged_kv_state`/`sequence_info` and streaming paged-KV
  resources remain truthful/readable after quarantine and during synchronized
  provider calls; hardware tests must verify all legacy GPU paged-KV flows
  (`cuda_paged_kv_real`, `ownership_real`) still pass. `mirror_integrity`
  compares native resource `ref_count` to mirror sequence refs; any mismatch in
  native `streaming_kv_block_info` semantics for block ids/generations would
  need correction.
- **Mirror committed lag:** decode success does not eagerly rewrite mirror
  `committed_tokens`; the contract relies on `gpu_paged_kv_sequence(s)`/COW/fork
  reading native facts and on `gpu_paged_kv_sync_mirror()` for explicit
  reconciliation. New tests exercise lag and sync but are unrun.
- **Guard coverage:** generic `Memory` mutators and legacy bridge/state paths
  are guarded, but raw FFI callers can still mutate natively; coherence
  observations detect most drift, not necessarily an in-place raw replacement
  that preserves all counts/generations/refcounts and block count.
- **Native state exceptions:** guard blocks generic state I/O in safe Rust, but
  native API behavior for state export/import on paged contexts was not
  hardware-tested before/after; no native exception probe run.
- **B3/D08 open:** expert group atomicity and COW byte rollback remain
  unresolved and out of scope.
- **RAMforge:** no adoption or pin change; RAMforge must adopt provider/native
  validation in its own milestone before relying on mutation-integrity guards.
