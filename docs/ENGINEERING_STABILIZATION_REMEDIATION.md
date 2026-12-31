# Engineering stabilization remediation and verification log

This file records every correction made during
`ENGINEERING-STABILIZATION-HARMONIZATION`, why it belongs to forgeCORE, the
affected public contract/consumer surface, the regression evidence and the
items intentionally deferred. The findings baseline is
[`ENGINEERING_STABILIZATION_AUDIT.md`](ENGINEERING_STABILIZATION_AUDIT.md).
The pipeline decision is in
[`ASYNC_PIPELINE_READINESS.md`](ASYNC_PIPELINE_READINESS.md).

**Public executable/contract baseline:** `55166f98327187c45be245c7b734e90555ab2192`
(tree `b553a9d2b781b3328baf583a88a68d48a0f099df`).  
**Starting public docs revision:** `6bf5e93b27394ea4f60f768d0d7c76c2fbef04fa`.  
**Native series:** 13 patches / 29 files at start; **14 patches / 29 files**
after additive patch `0014-paged-kv-metadata-stream-ordering.patch` (upstream
pin unchanged `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`).  
**Consumer pin:** RAMforge `main` `1bb3cfe94ad9a4e6fdbdf60f5485ae6823b38d3e`
still pins forgeCORE `55166f9`; no RAMforge/Studio/root edits were made.
**Manual validation:** NOT TESTED.

> **Post-publication validation addendum (2026-12-31):** sections below retain
> the 2026-12-19 remediation and 2026-12-27/28 implementation records. The full
> 2026-12-31 validation campaign passed CPU/CUDA/RTX 3050 validation for
> B1/FC-PAGED-FORK-01, B2, B3, D08 and provider D09/D10 (CPU and CUDA-linked
> workspace **589/0/90** each; 53 targeted GPU tests **53/0**;
> `verify.sh --cuda` exit 0). See
> [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).
> Manual and external-model validation remain NOT TESTED.

## 1. Corrections

### 1.1 Context teardown ordering and fail-closed cleanup (FC-STAB-001)

**Commit:** `f4dc835 fix(context,experts): synchronize teardown and preserve group rollback`

**Violated invariant:** native observers and model-level external-expert
payloads must remain valid until the native context is quiescent and native
observer clear/unbind/unregister has succeeded, or must be leaked
(quarantined) rather than freed.

**Failure mode:** `Context::drop` called `llama_free` after clearing observers
and cleaning the GPU expert store while the native execution lease from a
successful decode could still be held. Native unbind/unregister returned
`BUSY`, errors were ignored, and Rust dropped external payloads while the
native model slot table/observer callbacks still referenced them. The same
ordering could leave a dangling observer `user_data` if an active window was
cancelled by the native destructor.

**Why forgeCORE:** context/observer and external device-resource ownership are
forgeCORE native-safety responsibilities; consumers must not be required to
know native destructor ordering.

**Changes:**
- `Context::drop` synchronizes native execution first while all Rust observer
  and callback state is still alive; then clears native observers and checks
  the result; then runs GPU expert store cleanup and checks its result; only
  then drops pinned state and calls `llama_free`.
- Cleanup errors or failed native observer clear call a shared
  `leak_unsafe_teardown_state` path that retains the Rust observer/store/model
  state and skips unsafe destruction rather than freeing a referenced payload.
- `ContextGpuExpertStreaming::cleanup` now returns `Result<(), GpuError>`,
  checks every native unbind and unregister, and only calls registry shutdown
  after all native references are removed.

**Regression evidence:**
- RTX 3050 test `native_cuda_context_drop_without_sync_cleans_model_bindings`
  in `cuda_expert_streaming_real.rs`: decode without logits/synchronize, drop
  the context, verify native registered/bound counts are zero, and verify a
  fresh context produces baseline logits.
- Existing CPU/CUDA workspace and ignored CUDA tests pass after the change.

### 1.2 Expert subset-unbind rollback restores complete pre-call group (FC-STAB-004)

**Commit:** `f4dc835 fix(context,experts): synchronize teardown and preserve group rollback`

**Violated invariant:** an atomic tensor-group operation that returns an error
must leave Rust and native binding state identical to before the call.

**Failure mode:** `unbind_expert_group` snapshotted the complete previous
group only implicitly through the subset being unbound. On a mid-group native
failure, rollback called `bind_expert_group_replacing(tensor_name, resources)`
with the subset, removing omitted still-bound experts from Rust while native
still had them bound.

**Changes:** snapshot `store.bound_refs_for_tensor(tensor_name)` before the
mutation and restore that complete snapshot on native failure.

**Regression evidence:** RTX 3050 test
`native_cuda_callback_rollback_preserves_preexisting_full_group` binds a
complete two-expert group, calls subset unbind inside a callback with a second
active context (native `Busy`), and verifies both experts remain bound in Rust
and native observation after rollback.

### 1.3 Callback demand/release rollback covers pre-existing bindings (FC-STAB-005)

**Commit:** `7e9de2b fix(experts): restore pre-window expert bindings on callback rollback`

**Violated invariant:** failure/panic/release cleanup of a callback window must
leave no callback-installed binding mutation active, including mutations on
resources registered before the window.

**Failure mode:** `GpuExpertDemandExecution` tracked only resources created in
the current window. Binding or unbinding pre-registered resources inside a
failing demand/release callback remained active.

**Changes:** per-window `BTreeMap<String, Vec<NativeStreamingResourceRef>>`
binding snapshots captured before `bind_expert_group`, `unbind_expert_group`
or `unbind_expert_buffer`; snapshots persist with the window and are restored
before window-created resources are unregistered/released. Cleanup errors are
reported (combined with handler error text) instead of silently ignored.

**Regression evidence:** RTX 3050 test
`native_cuda_demand_rollback_restores_preexisting_bindings` has two phases:
failed callback replacing a pre-existing full group restores the full group;
failed callback binding with no pre-existing group returns to unbound.
Existing callback failure/panic/release/sole-context and parity tests pass.

### 1.4 Staging async failure retention, shared primary context and deferred Drop (FC-STAB-002, 006, 007)

**Commit:** `c1152ba fix(staging): retain buffers on async failure and release primary context retain`

**Violated invariants:** (a) memory referenced by enqueued asynchronous copies
must not become releasable until completion is proven; (b) a retained primary
CUDA context must be released with `cuDevicePrimaryCtxRelease`, never
destroyed while shared; (c) dropping a staging buffer during an in-flight copy
must not leak the native handle and wedge the Engine.

**Changes in `crates/forge-staging/native/staging.cpp` and `lib.rs`:**
- mark Engine/source/destination in-flight before submission; every
  post-submission failure calls `fail_transfer_locked`, which proves
  quiescence with a successful stream synchronize or keeps the buffers and
  engine in-flight/unreleasable and marks the engine unusable;
- `event_query`/`event_synchronize`/`event_elapsed` failures use the same
  quiescent-or-retain rule; completion-proven elapsed failure clears state but
  marks the engine unusable;
- buffer storage release is a shared checked helper that verifies CUDA
  unregister/free results before removing accounting; failures fail closed;
- new `fstage_buffer_drop`/`fstage_buffer_drop` FFI deferred-release path used
  by Rust `StagingBuffer::Drop`; deferred buffers are freed when completion
  drains them; `EngineInner::drop` best-effort waits before destroy;
- `fstage_engine_destroy` uses checked `cuDevicePrimaryCtxRelease` after
  checked event/stream destruction, and does not erase the Engine on failure.

**Evidence:** RTX 3050 forged staging CUDA suite **11/11 passed** including new
`drop_while_in_flight_defers_release_until_wait` and
`multiple_engines_share_primary_context_retain_safely`; existing
pin/device/pageable/validation/cancellation tests pass. Mid-batch CUDA fault
injection was not hardware-executed; those paths are source-audited fail-closed.

### 1.5 GPU runtime destroy/free fail-closed, quarantine gates and keepalive race (FC-STAB-008, 009, 010)

**Commit:** `5bc71f2 fix(gpu): fail closed on native free/destroy errors and close keepalive race`

**Violated invariants:** no live runtime handle may reference partially freed
CUDA objects; free/unregister failures must not be silently converted to
successful accounting; polling that raises quarantine must prevent later
destruction/submission; runtime keepalive must be atomic with shutdown.

**Changes:**
- `gpu_runtime.cpp`: `free_resource_memory` returns checked status and records
  quarantine on CUDA unregister/free failure, only erasing accounting after
  success; `fgpu_runtime_destroy` never returns early after destructive phase
  begins, records the first cleanup error, continues best-effort cleanup and
  erases the native runtime handle; `synchronize_stream_locked` returns
  `DEVICE_UNAVAILABLE` if polling raised quarantine; `fgpu_stream_release`
  and `fgpu_transfer_submit` recheck runtime/device quarantine before
  destructive or new-work actions.
- `gpu.rs`: `RuntimeInner::shutdown` probes a second destroy after a phase-2
  error so an erased runtime cannot remain marked alive; errors preserve the
  original diagnostic.
- `gpu.rs`: `runtime_streaming_keepalive` acquires the `alive` read lock,
  verifies open/non-quarantined state, increments the guard while holding it;
  expert and paged preparation acquire keepalive before native pointer
  extraction; `PreparedExpertSlice` carries the guard into the payload.
- `native_streaming.rs`: `register` rejects a resource id/generation that has
  release history, preventing old completion trackers from shadowing a new
  live allocation.

**Evidence:** `cargo test -p forge-core --lib` new tests
`streaming_keepalive_rejects_shutdown_runtime` and
`register_rejects_reusing_released_same_generation` pass; RTX 3050
`gpu_foundation_cuda` **7/7**, `cuda_async_real` **3/3**,
`cuda_deferred_release_real` **2/2**, `cuda_dense_streaming_real` **2/2**
pass. CUDA free/destroy error injection is not available in the public hooks
and remains a source-audited fail-closed path (**Untested hardware fault
injection**).

### 1.6 Paged-KV synchronous retention, copy failure, COW committed state and open/config hardening (FC-STAB-011..014)

**Commit:** `9a0ec47 fix(paged-kv): retain synchronous work and harden copy/COW failure paths`

**Violated invariants:** a queued paged kernel must keep input/output/block
storage alive until proven completion; a failed D2D submission must not drop
leases while a copy is in flight; COW commit must use native committed token
count; failed session/config/open must not leave divergent state.

**Changes:**
- `GpuPagedKv::store_layer`/`attn_layer` acquire an operation lease over
  touched blocks (which defers registry payload destruction) and retain
  cloned K/V/Q/positions/seq/output tensors in pending retention until a
  successful `synchronize()`; failed post-submission `record_io` leaves
  pending retained. Synchronous methods intentionally keep operation-lease
  lifetime safety rather than enforcing read/write conflict leases, preserving
  documented fence-ordered use with concurrent copy operations.
- `GpuPagedKv::synchronize` clears pending retentions only after session
  synchronization succeeds; `shutdown` propagates synchronize errors before
  clearing; `Drop` clears and requests registry shutdown only on successful
  synchronization (otherwise retention state is leaked rather than freed).
- D2D copy submission errors use `abort_submitted_copy`: it waits every
  submitted transfer; if completion cannot be proven it quarantines operation
  leases, latches process safety and forgets leases/operation so payloads stay
  alive.
- Model-level `gpu_paged_kv_cow_prepare_write` queries native
  `llama_context_paged_kv_sequence_info` and synchronizes Rust
  `committed_tokens` before COW planning/commit.
- `ContextGpuPagedKv::new` stores the runtime owner from open; model
  `gpu_paged_kv_open` constructs the Rust session before native configure;
  `paged_kv_configure` prechecks model layer/KV-head geometry before native
  configure. `cuda_paged_kv_ownership_real` now synchronizes before reading
  attn outputs as required by its documented contract.

**Evidence:** RTX 3050
`native_cuda_standalone_sync_store_and_attn_hold_leases_until_sync` passes
(store/attn dropped inputs, block released deferred until sync, payload
destroyed after sync); `cuda_paged_kv_real` **5/5** applicable tests pass
(F32/F16/BF16 standalone attention, multisequence COW, model Qwen2MoE
prefill/decode/append, GQA/head_dim=128; local Qwen2.5 model env test skipped
because no model path was supplied); `cuda_paged_kv_ownership_real` **3/3**
pass; `cuda_async_real` 3/3 and `cuda_deferred_release_real` 2/2 pass.
Post-decode model COW direct regression is not separately exercised; the
change is source-audited and existing model paged tests pass.

### 1.7 Native patch 0014 — stream-ordered paged-KV metadata (FC-STAB-003)

**Commit:** `6265757 fix(native): order paged-KV metadata upload and free on CUDA stream`

**Violated invariant:** metadata consumed by a CUDA kernel must be uploaded on
that kernel's stream before launch, and its device allocation must remain live
until stream-ordered kernel completion.

**Changes in `patches/0014-paged-kv-metadata-stream-ordering.patch`:**
per-operation `cudaMallocAsync` + `cudaMemcpyAsync(..., ctx.stream())` for
metadata upload, followed by `cudaFreeAsync(..., ctx.stream())` after kernel
launch. The existing per-op distinct allocation avoids metadata overwrite
between queued layers. Manifest adds patch order 14 and updates the resulting
hash (29 changed files; pin unchanged).

**Evidence:** native manifest `hash-check`/`verify-applied`/`verify-series`
pass (14 patches apply cleanly to `v0.5.0` and reproduce all 29 changed
files); CUDA build of `ggml-cuda` succeeds; RTX 3050 paged/async/ownership
suites pass (**5/5** applicable `cuda_paged_kv_real`, **3/3**
`cuda_paged_kv_ownership_real`, **3/3** `cuda_async_real`, **2/2**
`cuda_deferred_release_real`).

## 2. Deferred findings / explicit blockers

These were identified and are documented rather than silently weakened:

1. **Model-level populated GPU paged-KV fork (FC-STAB-D01):** *(Update
   2026-12-27, FC-PAGED-FORK-01: resolved in source by additive native patch
   0015 `llama_context_paged_kv_fork_sequence` and Rust mirror/source-fact
   synchronization; validated 2026-12-31; see
   [`PAGED_KV_POPULATED_FORK.md`](PAGED_KV_POPULATED_FORK.md).)*
   `Context::gpu_paged_kv_fork_sequence` at the historical baseline maps a
   source sequence's block table/cells using `paged_kv_set_sequence`; native
   requires destination committed cells to equal committed tokens. Empty
   sequence fork was tested; populated fork needed native paged cell/metadata
   copy. Do not use the legacy generic `Memory` workaround; B2 is now guarded
   and validated 2026-12-31 by FC-PAGED-KV-B2.
2. **Generic `Memory` operations during active model-level GPU paged KV
   (FC-STAB-D02):** *(Update 2026-12-28, FC-PAGED-KV-B2: implemented in source
   as fail-closed generic `Memory`/legacy-bridge/state-IO guards plus
   native/mirror coherence validation under
   `PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION = 1`; validated 2026-12-31,
   see [`PAGED_KV_MUTATION_INTEGRITY.md`](PAGED_KV_MUTATION_INTEGRITY.md).)*
   `clear`/`copy_seq`/`keep_seq`/`remove_range`/`shift` historically mutated
   native metadata without updating `PagedKvStore` mirror/refcounts. Use only
   `gpu_paged_kv_*` lifecycle methods on a GPU paged-KV context.
3. **Group atomicity across native RPCs (FC-STAB-D03):** *(Update
   2026-12-28, FC-PAGED-KV-B3: implemented and validated 2026-12-31 as
   additive native patch 0016 `llama_context_stream_bind_expert_group` /
   `llama_context_stream_unbind_expert_group` with staged Rust prepare/commit
   and fail-closed outcome verification under
   `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`; validated
   2026-12-31, see
   [`NATIVE_EXPERT_GROUP_ATOMICITY.md`](NATIVE_EXPERT_GROUP_ATOMICITY.md).)*
   At the historical baseline group bind/unbind issued one native resource
   call per member. Rollback was hardened for the safe single-thread paths,
   but raw FFI or future multi-thread callers could observe/interleave partial
   groups. A single native group transaction was the future contract-level
   fix.
4. **P2/P3 contract hardening (FC-STAB-D04..D11):**
   raw-FFI expert alignment enforcement at 128; context CUDA event
   ownership/device validation; completion-time counter promotion and CPU IQP
   dense counter/overflow; raw-FFI generation `0` wildcard; view/registration
   accounting split; host I/O drop-requested checks; **FC-PAGED-KV-D08
   (2026-12-28): COW/copy destination-byte transaction implemented in source
   and validated 2026-12-31 (pre-image staging, dirty-range verified restoration,
   fail-closed quarantine on unproven quiescence/restoration,
   `CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1` /
   `FailedRolledBack`; see
   [`PAGED_KV_COW_BYTE_TRANSACTIONS.md`](PAGED_KV_COW_BYTE_TRANSACTIONS.md))**;
   same-generation replacement/OOM atomicity; read-only
   paged block access validation and committed-range store semantics; legacy
   `g_buffers` tombstone retention. These are not safety regressions in the
   corrected public safe path but remain maintainability/contract-hardening
   work for a follow-up.

## 3. Validation summary (current tree)

| Validation | Result | Classification |
|---|---|---|
| `cargo fmt --all -- --check` | pass | formatting |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | pass, exit 0 (`final_clippy.log`) | static |
| `cargo test --workspace --locked` | **544 passed, 0 failed, 78 ignored** across 69 top-level summaries (includes new unit tests and after test-hygiene commit `eddaba5`) | CPU/default tests |
| `python3 scripts/native_patches.py hash-check / verify-applied / verify-series` | 14 patches / 29 files clean replay (`final_native.log`) | native manifest |
| RTX 3050 `forge-staging` ignored CUDA suite | **11/11 passed** | hardware |
| RTX 3050 `gpu_foundation_cuda` | **7/7 passed** | hardware |
| RTX 3050 `cuda_expert_demand_streaming_real` | **5/5 passed** | hardware |
| RTX 3050 `cuda_expert_streaming_real` | **5/5 passed** | hardware |
| RTX 3050 `cuda_paged_kv_real` (applicable env) | **5/5 passed**; local model-env test skipped (no model path supplied) | hardware / skipped |
| RTX 3050 `cuda_paged_kv_ownership_real` | **3/3 passed** | hardware |
| RTX 3050 `cuda_async_real` / `cuda_deferred_release_real` / `cuda_dense_streaming_real` / `gpu_backend_cuda_real` | async 3/3, deferred 2/2, dense 2/2, backend 1/1 | hardware |
| Real local DeepSeek Q4_K_M callback execution | RAMforge `docs/research/REAL_MOE_CUDA_VALIDATION_2026-12-19/` at `1bb3cfe`; not rerun by forgeCORE | consumer hardware evidence |

All final logs and the result table are preserved under
`docs/evidence/ENGINEERING_STABILIZATION_HARMONIZATION_2026-12-19/`.
Test-hygiene commit `eddaba5` satisfies strict Clippy and removes a
completion-timing race in the `cuda_async_real` lifecycle assertion without
weakening the lease-retention guarantee.

**Limitations:** no hardware fault injection/device reset, no live in-flight
cancellation hardware test, no real DeepSeek F32 artifact, no performance
claim, no model download/copy/relocation, no RAMforge/Studio/root edits.
Manual validation **NOT TESTED**.
