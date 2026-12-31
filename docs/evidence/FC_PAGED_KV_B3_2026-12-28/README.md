# FC-PAGED-KV-B3 — Native Expert Group Atomicity

> **Post-publication validation addendum (2026-12-31):** this dated
> publication-time record is preserved as history. Full CPU/CUDA/RTX 3050
> validation is recorded in
> [`../FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](../FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md);
> that campaign supersedes the deferred/unexecuted validation status below and
> includes focused defect corrections `6fe9a7d`, `dc56d64` and `2b8a296`.

**Date:** 2026-12-28  
**Repository:** forgeCORE (`NeonMC23/forgeCORE`), issue
[#23](https://github.com/NeonMC23/forgeCORE/issues/23)  
**Baseline public `main`:**
`bf02e85485c469c9ab45969cb370491e5dab5cb9` (FC-PAGED-KV-B2)  
**Branch:** `campaign/native-expert-group-atomicity`  
**Status:** implementation/docs published as coherent commits; **compilation,
native patch replay/build, ABI probes, tests, benchmarks, hardware checks, GPU
workloads and verification scripts NOT EXECUTED** in this campaign at explicit
task direction. Manual validation **NOT TESTED**. Evidence class: source
inspection + contract documentation only.

## 1. Investigation result

The B3 limitation (`FC-STAB-D03`) was the model-level CUDA external-expert
group path:

- `Context::gpu_expert_bind_group` / `gpu_expert_unbind_group` validated and
  committed the Rust `ExpertStore` group atomically, then looped over
  references with separate `llama_context_stream_bind_resource` /
  `llama_context_stream_unbind_resource` calls; `bind_expert_group_with_backend`
  also unbound the complete previous group one resource at a time before
  binding new references. Rollback snapshotted the complete previous Rust
  group and restored native slots per resource.
- There was no single native transaction for the group; raw FFI/future
  multi-thread callers could interleave between per-resource calls or observe
  partially unbound/mixed old/new slots, and rollback failure left native/Rust
  divergence until quarantine.

Other candidate multi-resource paths were inspected and not expanded:

- Standalone `GpuExpertStreaming` group APIs only update the Rust registry
  (no native model context), already atomic in `NativeStreamingRegistry`.
- Model-level GPU paged-KV fork is one native transaction (patch 0015);
  block registration and sequence table replacement are single native calls
  with B2 coherence guards. No additional multi-resource paged-KV group gap
  requiring a B3 transaction was found.
- D08 (COW destination-byte rollback on a later copy failure) has no direct
  B3 dependency and remains out of scope.

## 2. Implementation

### 2.1 Native patch 0016

`patches/0016-expert-group-atomicity.patch` (additive; SHA-256
`3afbc3b6cab2111ae037cea6f136201231fa8dbead90ff8be0768deb7588abaa`) changes
`include/llama.h`, `src/llama-context.cpp`, `src/llama-context.h`,
`src/llama-model.cpp`, `src/llama-model.h`:

- Adds C API `llama_context_stream_bind_expert_group` and
  `llama_context_stream_unbind_expert_group` plus matching context/model
  methods.
- `llama_context` acquires its existing `mutate_stream_resource(EXPERT, ...)`
  gate once per group call (same inflight/sole-context/callback rules).
- `llama_model` holds `expert_bind_mutex` for validation + commit and validates
  the complete group before any mutation: tensor existence/routed dimension,
  refs kind Expert, resource existence/generation/kind/tensor/expert match,
  duplicate resource/slot rejection, legacy binding conflicts, consistent
  already-bound state, optional expected generation, and exact currently
  bound group membership for unbind.
- Bind/replace stages a copy of `stream_expert_bindings` and any missing
  `expert_tables` entry before commit; all fallible allocations return
  `LLAMA_STREAM_ALLOCATION_FAILED` with no native slot/table/binding/generation
  change and clean up a newly inserted table. Unbind stages map removal.
- Commit uses no fallible operations: clear old slots, update bindings map,
  attach `tensor->expert_data`, set pointers/consume counters, update state
  bound flags/generation once, report counts in `llama_stream_bind_result`.
- Existing single-resource APIs/structs/enums/error codes and B1 0015 changes
  are preserved. Manifest advances to **16 patches / 30 changed files** on
  unchanged upstream pin `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5`;
  manifest SHA-256
  `68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`.
  Updated applied file hashes: `include/llama.h`
  `8056ea7c...`, `src/llama-context.cpp` `30185c01...`,
  `src/llama-context.h` `f1cc7cea...`, `src/llama-model.cpp` `9af2d0db...`,
  `src/llama-model.h` `b813e376...`.

### 2.2 Rust provider

- Added `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1` (re-exported at
  crate root); `forge-sys` declares additive C bindings.
- `NativeStreamingRegistry` now exposes side-effect-free staged preparation
  (`prepare_bind_expert_group_replacing`, `prepare_unbind_group` returning
  `PreparedExpertBindGroup` / `PreparedExpertUnbindGroup` holding resource
  core keepalives) and infallible commit
  (`commit_bind_expert_group`, `commit_unbind_group`) that verifies
  generation/shutdown/quarantine state before applying the plan and bumps
  generation once. Existing `bind_expert_group_replacing` / `unbind_group`
  call prepare+commit.
- `ContextGpuExpertStreaming` model-level bind/unbind (`NativeModelBindingBackend`)
  now stage Rust validation, call one native group transaction, then commit
  the prevalidated Rust plan. Native failure leaves both sides untouched and
  no per-resource rollback calls are issued. Post-native Rust commit failure
  or native/Rust outcome count mismatch calls `mark_binding_inconsistency`
  and returns `GpuError::Internal` fail-closed.
- Legacy per-resource rollback path remains only for non-atomic mock backends
  used by existing unit tests; production native backend always uses the
  single transaction.
- Existing `CUDA_EXPERT_STREAMING_CONTRACT_VERSION = 1`,
  `CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION = 1`, public signatures/error
  prefixes and B2 mutation-integrity/paged-KV contracts remain unchanged.
  Callback demand paths inherit the atomic group transaction.

### 2.3 Tests added (unrun)

- `crates/forge-core/src/gpu/expert.rs`:
  `context_atomic_group_transaction_uses_single_call_and_preserves_failure_state`,
  `expert_group_staging_is_side_effect_free_and_stale_commit_fails_closed`,
  `context_group_outcome_mismatch_quarantines_registry_in_child`.
- `crates/forge-core/tests/public_api_contract.rs`: asserts
  `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION == 1`.
- `crates/forge-core/tests/cuda_expert_streaming_real.rs` (ignored GPU test):
  `native_cuda_model_expert_group_atomicity`.

### 2.4 Docs

Added `docs/NATIVE_EXPERT_GROUP_ATOMICITY.md`, this evidence report, and
updates to README/CHANGELOG/current reference/scope/handoff/matrix/readiness/
native/verification docs as recorded in the docs commit.

## 3. Boundary / non-goals

- No RAMforge/Studio source changes, no pin adoption claim, no
  model-specific behavior; scheduling/admission/policy remain RAMforge-owned.
- No generic transaction framework; native staging is limited to expert group
  map/table state and uses existing gate/mutex infrastructure.
- D08 COW destination-byte rollback remains open; no direct dependency shown.
- Raw `forge-sys`/native FFI callers remain outside safe contracts (they can
  still call legacy single-resource APIs; group calls serialize with them via
  context/model locks).

## 4. Deferred validation commands (NOT RUN)

Run from a fresh worktree of the published commit against a clean native tree;
do not run GPU workloads while the user's game occupies the GPU.

```sh
# Native manifest/patch static checks (called out as verification scripts in
# this campaign and therefore NOT RUN)
python3 scripts/native_patches.py hash-check

# Fresh replay/build on pinned b13531 + all 16 patches
export FORGE_LLAMA_DIR=/var/tmp/forge-native-fc-paged-b3
rm -rf "$FORGE_LLAMA_DIR"
sh scripts/setup-native.sh
python3 scripts/native_patches.py verify-applied "$FORGE_LLAMA_DIR/src"
python3 scripts/native_patches.py verify-series "$FORGE_LLAMA_DIR/src"
sh scripts/verify-native-pin.sh

# Rust formatting/compile/lint/contracts (CPU, no GPU tests)
cargo fmt --all -- --check
cargo check --workspace --all-targets --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test -p forge-sys --lib --locked
cargo test -p forge-core --lib --locked
cargo test -p forge-core --test public_api_contract --locked
cargo test --workspace --locked
sh scripts/check-docs.sh
sh scripts/check-fixtures.sh

# Native FFI allocation-failure/ABI validation for the additive symbols
sh scripts/test-native-stream-ffi-alloc-failure.sh

# CUDA native rebuild + RTX 3050 hardware validation (deferred; GPU required)
sh scripts/setup-native-cuda.sh
export FORGE_LLAMA_BUILD_DIR=build-cuda
cargo test -p forge-core --test cuda_expert_streaming_real --locked -- \
  --ignored --nocapture --test-threads=1 \
  native_cuda_model_expert_group_atomicity
cargo test -p forge-core --test cuda_expert_streaming_real --locked -- \
  --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_expert_demand_streaming_real --locked -- \
  --ignored --nocapture --test-threads=1
```

Note: `scripts/test-native-stream-ffi-alloc-failure.sh` build tool
`tools/native_stream_ffi_alloc_test.cpp` should be extended separately to
exercise the new group FFI wrappers; it was not edited in this source-only
campaign.

## 5. Unresolved risks / limitations

- **No compilation:** C++ compile/behavior of patch 0016 and Rust
  type/borrow/lifetime correctness of the staged plan, new trait methods,
  tests and forge-sys externs are unverified. `cargo check`/Clippy and native
  replay/build must run first.
- **Exception-safety coverage:** C++ staging copies of `stream_expert_bindings`
  and slot-table creation are intended to give a strong guarantee, but no
  allocation-failure injection test exists for these paths; copy cost for large
  expert groups is unmeasured.
- **ABI/header probe:** `forge-sys/build.rs` must accept the new `llama.h`
  declarations and link the symbols after native rebuild; this has not run.
- **Native outcome semantics:** Rust compares native and Rust
  `bound/replaced/removed/copied` counts; any divergence in table/binding
  bookkeeping (for example stale states from raw FFI) will quarantine
  fail-closed rather than repair. Hardware tests must verify callback demand
  rollback/restore and baseline CUDA expert streaming still pass under the
  atomic group path.
- **Raw FFI interleaving:** group calls are atomic under the context gate and
  model `expert_bind_mutex`, but external callers can still mutate legacy
  single-resource native state directly and bypass Rust registry accounting as
  in B2; safe API coherence checks remain the boundary.
- **D08 open:** paged-KV COW destination-byte rollback on later copy failure
  remains unresolved and out of scope.
- **Adoption:** RAMforge still pins an older provider revision and must adopt
  the 16-patch/native rebuild and new provider contract in its own validated
  milestone; no RAMforge/Studio edits or pin update were made.
