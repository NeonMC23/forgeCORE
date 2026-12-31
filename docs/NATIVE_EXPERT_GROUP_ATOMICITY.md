# Native expert group atomicity (FC-PAGED-KV-B3)

**Status:** **validated on CPU, CUDA and RTX 3050 (2026-12-31)**; native patch
0016 replay/build on exact `b13531` and
`native_cuda_model_expert_group_atomicity` passed
(`cuda_expert_streaming_real` **8/0**), together with unit/public/workspace
coverage. Manual validation **NOT TESTED**; publication-time text below is
retained as history.
**Campaign:** `FC-PAGED-KV-B3` (forgeCORE issue
[#23](https://github.com/NeonMC23/forgeCORE/issues/23)).  
**Public baseline:** `bf02e85485c469c9ab45969cb370491e5dab5cb9`
(FC-PAGED-KV-B2).  
**Branch:** `campaign/native-expert-group-atomicity`.  
**Native pin:** upstream llama.cpp/ggml `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5` (unchanged); additive patch
`0016-expert-group-atomicity.patch`; series **16 patches / 30 changed files**,
manifest SHA-256
`68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`.  
**Evidence:** [`evidence/FC_PAGED_KV_B3_2026-12-28/README.md`](evidence/FC_PAGED_KV_B3_2026-12-28/README.md).
**Full validation (2026-12-31):**
[`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

## 1. Problem and scope selection

The B3 / `FC-STAB-D03` limitation recorded that model-level CUDA expert group
bind/replace/unbind validated and committed the Rust `ExpertStore` group
atomically but then issued **one native streaming RPC per resource**:

- `Context::gpu_expert_bind_group` (`ContextGpuExpertStreaming::bind_expert_group_with_backend`)
  committed Rust then unbound every previously bound reference with separate
  `llama_context_stream_unbind_resource` calls and bound each new reference
  with separate `llama_context_stream_bind_resource` calls;
- `Context::gpu_expert_unbind_group` (`unbind_expert_group_with_backend`) did
  the same for each requested unbind;
- rollback snapshotted the complete Rust group and restored native slots
  one-resource-at-a-time when a later call failed. Safe single-owner rollback
  was hardened, but there was no single native transaction for the group:
  another native/raw-FFI observer or future multi-thread caller could
  interleave or observe partially unbound/mixed old/new slots between calls,
  and a rollback failure left divergence until quarantine.

The B3 campaign therefore targets **model-level CUDA external-expert group
bind/replace and unbind** as the relevant multi-resource group operation:

- `Context::gpu_expert_bind_group` / `Context::gpu_expert_unbind_group`
  (and callback demand paths that call the same store methods);
- native model streaming resource bindings (`stream_expert_bindings`,
  `expert_tables` slot arrays, `tensor->expert_data`).

Other candidate group paths were checked and intentionally not expanded:

- Standalone `GpuExpertStreaming::bind_expert_group`/`unbind_expert_group`
  only update the shared Rust registry (no native model context), and were
  already atomic in `NativeStreamingRegistry`; they use the same staged
  prepare/commit split now.
- Model-level GPU paged-KV operations already issue single native calls or
  arrays: patch 0015 fork is one native transaction; block registration and
  sequence table replacement are single native calls with B2 coherence guards.
  No additional multi-resource paged-KV group RPC gap was found.
- D08 (COW destination-byte rollback on a later copy failure) has no direct
  dependency on expert group atomicity and remains out of scope.

## 2. Native contract (patch 0016)

### 2.1 Public C API (additive)

```c
LLAMA_API int32_t llama_context_stream_bind_expert_group(
        struct llama_context * ctx,
        const char * tensor_name,
        const struct llama_stream_resource_ref * refs,
        size_t n_refs,
        uint64_t expected_binding_generation,
        struct llama_stream_bind_result * out);

LLAMA_API int32_t llama_context_stream_unbind_expert_group(
        struct llama_context * ctx,
        const char * tensor_name,
        const struct llama_stream_resource_ref * refs,
        size_t n_refs,
        uint64_t expected_binding_generation,
        struct llama_stream_bind_result * out);
```

The existing single-resource C API, structs, enum values, error codes and
semantics are unchanged. `forge-sys` declares the two additive symbols; no C
struct layout changes.

### 2.2 Bind/replace transaction semantics

`llama_context::stream_bind_expert_group` acquires the normal context
`mutate_stream_resource(EXPERT, ...)` gate **once** for the whole group (same
in-flight/sole-context/callback and execution-gate rules as all expert
mutations), then `llama_model::stream_bind_expert_group` acquires the model
`expert_bind_mutex` once and:

1. validates arguments/nonempty tensor and references, tensor existence and
   routed expert dimension (`ne[2]` range), every reference kind Expert,
   resource existence, exact `(resource_id, generation)`, tensor ownership and
   expert index; rejects duplicate resource ids or duplicate expert slots
   (`LLAMA_STREAM_DUPLICATE`), legacy `expert_bindings` conflicts and
   inconsistent already-bound state (`LLAMA_STREAM_CONFLICT`), and honors
   optional `expected_binding_generation` (`LLAMA_STREAM_STALE_GENERATION`);
2. stages the complete replacement `stream_expert_bindings` map copy and the
   slot table if missing; all allocations (`std::bad_alloc`/`length_error`)
   happen before commit and return `LLAMA_STREAM_ALLOCATION_FAILED` after
   removing any newly inserted table; no native slot, table, binding map or
   generation changes on validation/allocation failure;
3. commits without fallible operations: clears old slots for the tensor,
   resets replaced/removed resource states, swaps the staged binding map,
   updates `tensor->expert_data = table.slots.data()`, attaches each new
   resource's pointer/consumption counter, marks new entries bound with one
   new `streaming_binding_generation`, and reports counts in `out`
   (`bound_count = n_refs`, `replaced_count`, `removed_count`,
   `copied_bytes = 0`, `released_bytes = 0`).

The complete old/new group is updated under one native lock; concurrent raw
FFI cannot observe a partial group between per-resource calls. The legacy
single-resource APIs remain available and preserve their prior semantics.

### 2.3 Unbind transaction semantics

`llama_context::stream_unbind_expert_group` uses the same single context gate
and model mutex. It validates every reference belongs to the exact currently
bound group for `tensor_name` (identity/generation/kind/tensor/expert, unique
resource and slot, matching `stream_expert_bindings` entry and `bound` state),
returning stale/not-found/not-bound/duplicate/conflict statuses **without any
state change** if any member fails. It stages the binding map removal before
commit; commit clears each slot, resets each state (`bound = false`,
`binding_generation = 0`, `slot = {nullptr, nullptr}`), swaps the binding map,
increments `streaming_binding_generation` once, and reports
`bound_count = 0`, `replaced_count = 0`, `removed_count = n_refs`,
`released_bytes = sum(resource bytes)`, `copied_bytes = 0`.

### 2.4 Concurrency and failure boundary

- The group call holds the context execution gate/mutation rules and the model
  expert binding mutex for validation plus commit. A concurrent safe/raw
  caller on another context either fails `LLAMA_STREAM_BUSY` (gate) or waits
  on the model mutex and observes the complete pre- or post-group state, never
  a partially updated group from a group call.
- Allocation, invalid argument, stale generation, duplicate, conflict,
  not-found and not-bound failures are side-effect free.
- Context teardown/unregister single-resource paths are unchanged; cleanup
  still fails closed on native errors.

## 3. Rust provider contract

### 3.1 Additive contract constant

`NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1` is exported at the
crate root (`forge_core::NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION`) from
`crates/forge-core/src/gpu/expert.rs`. Existing public method signatures,
`CUDA_EXPERT_STREAMING_CONTRACT_VERSION = 1`,
`CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION = 1`, error prefixes, B1/B2
contracts and native C layouts are unchanged.

### 3.2 Staged Rust registry plans

`NativeStreamingRegistry` now separates expert group validation from commit:

- `prepare_bind_expert_group_replacing(tensor_name, resources, expected_generation)`
  performs every ownership/kind/tensor/expert/duplicate/generation check and
  computes counts plus the full plan (`PreparedExpertBindGroup`) holding
  `Rc<ResourceCore>` keepalives; it does not mutate registry or resource state.
- `prepare_unbind_group(resources, expected_generation)` validates the exact
  bound group and returns `PreparedExpertUnbindGroup` with no mutation.
- `commit_bind_expert_group` / `commit_unbind_group` verify the registry has
  not shut down, quarantined or changed `binding_generation` since staging,
  then apply the complete plan infallibly and bump the Rust binding
  generation/counts exactly once. Commit failure leaves state untouched.
- Existing `bind_expert_group_replacing` / `unbind_group` wrap
  prepare+commit for standalone registry-only APIs.

### 3.3 Context model-level group flow

`ContextGpuExpertStreaming::bind_expert_group`/`unbind_expert_group` (used by
`Context::gpu_expert_bind_group`/`unbind_group` and callback demand/release
snapshot restoration) use `NativeModelBindingBackend`:

1. **Stage Rust plan** via `prepare_bind_expert_group_replacing` or
   `prepare_unbind_group` (validation failure leaves Rust and native untouched).
2. **One native transaction** via `llama_context_stream_bind_expert_group` /
   `llama_context_stream_unbind_expert_group`. Native failure (including a
   native busy gate, stale/identity mismatch or allocation failure) leaves
   native state untouched; the Rust plan is dropped without mutation and no
   per-resource rollback RPCs are issued.
3. **Commit prevalidated Rust plan** via `commit_*`. If this fails after
   native success, the registry is quarantined fail-closed with
   `mark_binding_inconsistency` and `GpuError::Internal`.
4. **Verify native outcome counts** (`bound_count`, `replaced_count`,
   `removed_count`, `copied_bytes`) against the Rust outcome; any mismatch
   quarantines the registry fail-closed. `released_bytes` is not compared
   because the Rust registry does not account per-resource payload bytes in
   binding outcomes.

The legacy per-resource rollback path remains only for non-native mock
backends used by existing unit tests (`supports_atomic_group_transaction() ==
false`), preserving existing rollback behavior tests. Native production paths
always take the single-call transaction branch.

Callback demand windows (`bind_expert_group` / `restore_bound_expert_group`
and cleanup) automatically inherit the single scheduled native group
transaction. Callback gate rules (sole active/in-flight context and no
concurrent blocker) are unchanged; a rejected callback group call leaves both
sides untouched and snapshots restore via the same atomic group call.

## 4. Tests added (unrun)

- `crates/forge-core/src/gpu/expert.rs` unit tests:
  - `context_atomic_group_transaction_uses_single_call_and_preserves_failure_state`:
    mock atomic backend confirms bind failure leaves staged Rust bindings
    untouched, success updates group counts, unbind failure preserves group,
    and no per-resource backend calls occur.
  - `expert_group_staging_is_side_effect_free_and_stale_commit_fails_closed`:
    invalid/stale prepare does not change generation/bindings; stale staged
    commit fails with `StaleGeneration`; staged unbind commits once and an
    invalid unbind group rejects all.
  - `context_group_outcome_mismatch_quarantines_registry_in_child`: child
    process test verifying native/Rust outcome count mismatch quarantines the
    registry and latches process recovery.
- `crates/forge-core/tests/public_api_contract.rs`: asserts additive
  `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION == 1`.
- `crates/forge-core/tests/cuda_expert_streaming_real.rs` ignored RTX 3050
  test `native_cuda_model_expert_group_atomicity` exercises atomic bind,
  rejected stale replacement/unbind with unchanged native/Rust state and
  generations, group replacement removing omitted experts, exact group
  unbind, release and clean runtime shutdown.

## 5. Affected ownership contracts and preserved invariants

- **Identity and ownership records:** registered expert resources are owned by
  the shared `NativeStreamingRegistry` keyed by exact
  `(resource_id, resource_generation)`; `ExpertStore` holds descriptor/spec
  metadata and the registry maps bindings `(kind, tensor, expert) -> (id,
  generation)`. Binding never transfers payload ownership. Model-level native
  state keeps `stream_resources`, `expert_tables`, and
  `stream_expert_bindings`; `legacy expert_bindings` are never overlapped by
  stream group bindings (conflict is rejected before mutation).
- **Staged keepalives:** `PreparedExpertBindGroup` and
  `PreparedExpertUnbindGroup` hold `Rc<ResourceCore>` keepalives while the
  native transaction runs, so the exact resource identities/payloads cannot be
  dropped, released or reused during native validation/commit. `ResourceCore`
  payload destruction remains governed by the existing deferred-release,
  lease/retention and quarantine rules; group staging does not alter refcount
  or release-completion semantics.
- **Failure preservation:** on validation, allocation or native error, the
  group transaction leaves unchanged:
  - native slot pointer data and per-slot consumption/fallback counters,
    `tensor->expert_data`, `expert_tables`, `stream_expert_bindings`,
    `streaming_binding_generation`, and every resource state's
    `bound`/`binding_generation`/`slot`;
  - Rust binding map entries, resource `bound`/`binding_generation`,
    `binding_generation`, `bound_resources`, `live_resources` and release
    completion trackers; the staged plan is dropped without mutation.
  - newly created native slot tables are removed on allocation/error exit; no
    rollback RPCs are required because failure is side-effect free.
- **Success preservation:** a successful bind/replace clears omitted previous
  slots/state, attaches the complete new group with exact pointers/counters,
  swaps the staged binding map and increments both native and Rust binding
  generations exactly once; unbind removes the exact validated group slots,
  maps and bound states once. Rust verifies native and Rust outcome counts
  before returning.
- **Paged-KV ownership remains untouched:** the expert group transaction does
  not modify `PagedKvStore` block records, `by_resource`, sequence block
  tables/membership, `committed_tokens`, `_retentions`, native paged block
  reference counts, or B1 fork/B2 mutation-integrity contracts. Paged-KV
  operations continue through their existing single-call/array native APIs
  (patch 0015 fork transaction, native register/set-sequence transactions) and
  B2 coherence guards; no separate paged-KV multi-resource metadata group
  requiring a new transaction was identified. D08 (destination-byte rollback
  on later COW/copy failure) is not changed by this contract; it is
  subsequently implemented in source by FC-PAGED-KV-D08
  (`CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1`; see
  [`PAGED_KV_COW_BYTE_TRANSACTIONS.md`](PAGED_KV_COW_BYTE_TRANSACTIONS.md)).
- **Allocation/native-error behavior:** native `std::bad_alloc`/`length_error`
  during staging returns `LLAMA_STREAM_ALLOCATION_FAILED` before commit with no
  native state change; status errors map through existing `GpuError`/prefix
  behavior; a post-native Rust commit failure or outcome count mismatch
  quarantines fail-closed instead of guessing or freeing uncertain state.

## 6. Compatibility, boundaries and remaining work

- No RAMforge or Studio edits; runtime scheduling/admission/policy remain
  RAMforge responsibilities; no model-specific behavior.
- No public API removal/rename/signature change; B1/B2 contracts preserved;
  native pin unchanged; additive patch 0016 preserves the existing 30 changed
  files.
- Raw `forge-sys`/native FFI callers remain outside the safe API contract and
  can still call single-resource APIs directly; group calls are atomic with
  respect to other native group/single calls through the context gate and
  model mutex, but raw callers bypass Rust registry accounting/coherence as
  documented in B2.
- **D08** (paged-KV COW destination-byte rollback on a later copy failure)
  was out of scope for B3 and is subsequently implemented in source by
  FC-PAGED-KV-D08 and validated 2026-12-31 (see
  [`PAGED_KV_COW_BYTE_TRANSACTIONS.md`](PAGED_KV_COW_BYTE_TRANSACTIONS.md)).
- Post-publication validation (2026-12-31) passed 16-patch replay/build,
  CPU/CUDA workspace tests and RTX 3050
  `native_cuda_model_expert_group_atomicity`; manual validation remains **NOT
  TESTED** and RAMforge adoption is not claimed. Publication-time deferred
  commands remain in the evidence report.
