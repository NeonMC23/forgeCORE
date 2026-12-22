# FC-N23-07 — CUDA block-cleanup status-path investigation

**Historical status note (added 2026-12-23):** Sections 1–6 below are the
original post-publication investigation record, preserved as written at local
docs commit `b966392a19f986962df6eddc5804ad8e5cc155d4`. They describe the
pre-hardening published N2.3 tree and its then-current dispositions
(`FC-N23-07-A1/A2` unfixed, runtime failure paths untested). The subsequent
separately authorized correction and validation are recorded in
[§7](#7-post-investigation-hardening-and-final-disposition-2026-12-23); that
section is the current disposition.

**Date:** 2026-12-22. **Baseline examined:** published N2.3 public `main`
`8fe14e3df04bad9f980c8dba09a14942056d211e` (implementation
`9d11a9ecf10b9112e28b50b476067fc2f183da63`), native pin
`517de4be6d22b2a9d6612a384d8d4520ba519cd5` (`b13531`) + 14-patch series,
manifest SHA-256 `65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c`.

**Scope and method:** forgeCORE-only, source inspection of the published tree
and the applied native tree at `/var/tmp/forge-n23/pin/src`;
existing test sources and published N2.3 validation logs inspected. No source,
native patch, contract, manifest or public API was changed; no fault injection,
forced CUDA failure, device-loss simulation, multi-GPU experiment, real-model
execution or asynchronous pipeline work was performed. **No runtime or
hardware tests were run for this investigation**, and **manual validation
remains NOT TESTED**. Line numbers below refer to the applied N2.3 native tree
and the published forgeCORE source.

## 1. Bottom line

**FC-N23-07 is resolved as originally scoped: it is a confirmed latent
defensive/status-suppression gap, not a reachable active cleanup defect under
the current safe-API invariants.** The ignored native-unregister result at
`crates/forge-core/src/context/gpu_paged_kv.rs:172-181` is real, but the only
reachable post-native registration failures in aligned state occur after a
fresh, unreferenced, non-in-flight native block was inserted; consequently the
same-context, non-allocating native unregister deterministically returns `OK`
when no prior invariant violation exists.

The investigation **does** establish two adjacent, concrete native
exception-safety defects in the same paged-block lifecycle (source inspection;
the triggering allocation failure is untested and fault injection is outside
this authorization):

- **FC-N23-07-A1 (P2, confirmed by source inspection, unfixed):**
  `llama_kv_cache::paged_kv_set_sequence` (`src/llama-kv-cache.cpp:3549-3578`)
  mutates `paged_block_refs`/`paged_sequences` before all C++ allocations are
  guaranteed; a `std::bad_alloc`/`std::length_error` can return
  `LLAMA_PAGED_KV_ALLOCATION_FAILED` with partial refcount/table mutation.
  This affects CPU paged execution and model-level CUDA sequence
  bind/fork/COW paths.
- **FC-N23-07-A2 (P2, confirmed by source inspection, unfixed):**
  `llama_kv_cache::paged_kv_register_blocks` (`src/llama-kv-cache.cpp:3442-3491`)
  can partially insert a multi-block registration before returning
  `LLAMA_PAGED_KV_ALLOCATION_FAILED`. The CPU safe-API multi-block wrapper then
  returns an error while dropping the caller-owned host buffers, leaving native
  `paged_blocks` entries with stale pointers and IDs that the safe API cannot
  release. Model-level CUDA registration passes one block per Rust call, so it
  cannot trigger the multi-block partial-insert case through that wrapper.

A **separate, low-severity defensive gap** is the ignored unregister status
itself plus a missing regression test for the reachable post-native
registration-failure branch. No source change is authorized here; minimal
corrections and required validation are specified in §6.

## 2. Cleanup and status-propagation map

### 2.1 Model-level CUDA paged blocks (`ContextGpuPagedKv`)

1. **Register block** (`context/gpu_paged_kv.rs:110-183`):
   - Rust validates non-null raw context, runtime ownership, device-local
     K/V buffers, layout, byte ranges, alignment, nonzero IDs/generations and
     device match before native registration.
   - Native call: `llama_context_paged_kv_register_blocks(raw_ctx, &native, 1)`
     (`context/gpu_paged_kv.rs:151-155`). Native wrapper
     (`src/llama-context.cpp:7456-7472`) rejects null/invalid paged mode,
     `has_inflight_execution()` (`src/llama-context.cpp:1305-1307`) and calls
     `llama_kv_cache::paged_kv_register_blocks` under
     `llama_paged_kv_ffi_guard` (`src/llama-context.cpp:7425-7437`,
     `src/llama-kv-cache.cpp:3432-3493`). Status is mapped completely by
     `map_paged_status` (`context/gpu_paged_kv.rs:37-64`); non-`OK` is returned
     before Rust buffers/registry are taken.
   - On native `OK`, `PagedKvStore::register_block`
     (`gpu/paged_kv.rs:892-969`) validates Rust-only duplicate keys, creates
     the registry entry and inserts `blocks`/`by_resource`. On `Err`, the
     wrapper calls `llama_context_paged_kv_unregister_block` and discards the
     return with `let _ = ...` (`context/gpu_paged_kv.rs:172-181`).
2. **Release block** (`context/gpu_paged_kv.rs:251-276`) and
   **release with completion** (`279-321`):
   - Rust prechecks sequence references via its own mirror and returns
     `GpuError::Busy` if nonzero; otherwise calls native unregister first and
     maps every native status via `map_paged_status`.
   - Only after native `OK` does it call `PagedKvStore::release_block` /
     `release_block_with_completion` (`gpu/paged_kv.rs:1261-1340`), which
     removes the registry resource (possibly deferring payload destruction
     behind leases/retentions) and removes Rust block metadata.
   - If native unregister errors, Rust metadata, buffer ownership and native
     registry are left unchanged (native `paged_kv_unregister_block`: checks
     `paged_blocks` existence/generation/`paged_block_refs` before `erase`,
     `src/llama-kv-cache.cpp:3495-3512`; no allocation/CUDA work).
3. **Bind/unbind/fork/COW sequence tables**
   (`context/gpu_paged_kv.rs:185-249,356-451`):
   - Rust validates its mirror/retentions, calls native set/remove, maps
     statuses, and commits/removes Rust sequence state only after native `OK`.
   - `unbind_sequence` native removal (`src/llama-kv-cache.cpp:3582-3600`)
     performs cell removal, ref decrements and map erase without allocation;
     native error leaves both sides unchanged.
   - `bind_sequence`, `fork_sequence`, `cow_prepare_write` all end in native
     `paged_kv_set_sequence`; its allocation-failure exception safety is the
     A1 defect above.
4. **Open/state/observations** (`context/gpu_paged_kv.rs:457-542,593-871`):
   - `sync_from_native` reads native state and streaming resource counters;
     for each native block it calls `PagedKvStore::sync_native_io`
     (`gpu/paged_kv.rs:1364-1381`) and silently ignores only `NotFound` for
     native entries absent from the Rust store (`context/gpu_paged_kv.rs:477-486`).
     This is intentional for shared-model/other-state entries, but it also
     masks any orphan native block left by a failed rollback (A2 or an
     impossible-in-invariant FC-23-07 cleanup failure). `gpu_paged_kv_state`
     reports `registered_blocks` from the Rust store, while native
     `llama_context_streaming_state`/`streaming_kv_block_info`
     (`src/llama-context.cpp:1919-1923`, `src/llama-kv-cache.cpp:3652-3706`)
     report native `paged_blocks`; divergence would therefore be visible only
     in the mismatch between those two observation surfaces.
5. **Context teardown** (`context.rs:494-571`):
   - For a quarantined context, `leak_unsafe_teardown_state` forgets
     `gpu_paged_kv` and host paged state (`context.rs:480-487`), intentionally
     retaining ownership.
   - For a healthy context, `Context::drop` calls `llama_synchronize`
     (`context.rs:513` and again at `564`), then drops `gpu_paged_kv`
     (`565`), then `llama_free`. `llama_synchronize` is `void` and native
     `llama_context::synchronize` uses CUDA backend synchronization
     (`src/llama-context.cpp:1219-1264`); CUDA sync errors abort via
     `CUDA_CHECK` rather than returning a Rust status. No native per-block
     unregister is issued at context drop; native paged entries are POD records
     destroyed with the context, and the Rust store's payload drop releases the
     external `GpuBuffer` owners/views. Because the Rust store drops before
     `llama_free`, native records point at freed device memory during that
     window, but no safe path dereferences them after the synchronize/healthy
     invariant holds.

### 2.2 Native registry cleanup/statuses and CUDA metadata cleanup

- Native paged registry statuses are enumerated in `include/llama.h:2551-2560`
  (`OK`, `INVALID_ARGUMENT`, `BUSY`, `UNSUPPORTED`, `STALE_GENERATION`,
  `MISSING_BLOCK`, `ALLOCATION_FAILED`, `INVALID_STATE`). `llama_paged_kv_ffi_guard`
  maps C++ `bad_alloc`/`length_error` to `ALLOCATION_FAILED` and other
  exceptions to `INVALID_STATE` (`src/llama-context.cpp:7425-7437`).
- **Configure** (`src/llama-kv-cache.cpp:3372-3392`) has no cleanup/throw
  allocation path; status maps through `map_paged_error` in Rust.
- **Unregister block** has no CUDA calls: it only checks and erases the
  `paged_blocks` record. GPU buffer lifetime is owned by Rust `GpuBuffer`
  payloads; the actual device allocation release happens when Rust drops the
  last payload/owner (or `NativeStreamingRetention`/lease), not in native.
- **Set sequence** A1: old refs are removed (`:3563-3565`) before new refs are
  incremented (`:3569-3571`) and before `paged_sequences[seq_id]` insertion
  (`:3572`), both of which can allocate and throw after mutation. The catch
  returns `ALLOCATION_FAILED` with no rollback. Rust then returns a Rust-side `GpuError::OutOfMemory` or
  `PagedKvError::Allocation` without committing its own sequence mirror; native and Rust can disagree, and blocks can become permanently
  `BUSY`/releasable contrary to the Rust table.
- **Register blocks** A2: validation builds `validated`, then the insertion
  loop (`:3476-3488`) emplace each block; allocation/length failure after the
  first insertion returns `ALLOCATION_FAILED` with a prefix left in
  `paged_blocks`.
- **Remove sequence** (`:3582-3599`) is allocation-free and leaves state
  unchanged on status errors; after `seq_rm` its ref decrement/erase sequence
  is non-throwing. `clear()` calls `paged_clear_sequences`
  (`src/llama-kv-cache.cpp:3394-3398`) which has no failure status.
- **CUDA per-operation metadata cleanup** in `ggml-cuda.cu:2297-2431`:
  each paged store/attn op allocates metadata with `cudaMallocAsync`, copies
  with `cudaMemcpyAsync`, checks kernel launch with `cudaGetLastError()`, and
  queues `cudaFreeAsync(meta_dev, ctx.stream())`. Every step is wrapped in
  `CUDA_CHECK`, which calls `ggml_cuda_error` → `GGML_ABORT`
  (`common.cuh:150-158`, `ggml-cuda.cu:108-117`). A CUDA failure therefore
  terminates the process; it is **not** represented as a
  `llama_paged_kv_status` or `GpuError`, and there is no recoverable partial
  cleanup state to observe. This is native fatal-error convention, not an FC-23-07
  status-propagation defect. The legacy `paged_kv_meta_dev` fields
  (`common-context.cuh:197-199`) and `cudaFree(paged_kv_meta_dev)` branch in
  `ggml_backend_cuda_context` destructor (`ggml-cuda.cu:1026-1029`) are never
  assigned anywhere in the applied tree; the branch is dead code and does not
  execute on any current path.

### 2.3 Standalone `GpuPagedKv` and native-streaming registry cleanup

- Standalone `GpuPagedKv` never calls the native llama paged-KV registry; it
  uses `PagedKvStore` + CUDA kernels directly. `register_block`
  (`gpu/paged_kv.rs:2282-2313`) and `release_block`/`release_with_completion`
  (`2483-2518`) delegate to the registry/store; errors are returned before any
  payload is lost. Release is deferred behind operation/tensor leases until
  proven completion; the payload `PagedKvBlockPayload` keeps the `GpuBuffer`
  and runtime keepalive alive (`gpu/paged_kv.rs:689-693,892-969,1261-1340`).
- `NativeStreamingRegistry::register` (`native_streaming.rs:748-808`) checks
  descriptor validity, shutdown, duplicate live resource ID and released
  `(resource_id, generation)` history; errors are mapped without mutation.
  `release_core` (`1489-1570`) is non-allocating after validation and removes
  bindings/records a tracker; deferred destruction is based on strong `Rc`
  count. `ResourceCore::drop` (`435-465`) forgets payloads when quarantined /
  process restart is latched (`371`, `1807-1836`), which is fail-closed.
- `request_shutdown` (`1697-1729`) is infallible (`u32` count), ignores any
  per-resource `release` error, then clears bindings/released state and marks
  `shutdown`; callers `GpuPagedKv::shutdown`/`Drop` (`gpu/paged_kv.rs:3347-3389`),
  `GpuDenseStreaming::shutdown`/`Drop` (`gpu/streaming.rs:798-823`) and
  `GpuExpertStreaming` (`gpu/expert.rs:1509-1531`) intentionally discard the
  count. Under registry invariants `release` cannot fail for entries currently
  in `resources`; if an invariant were already violated, shutdown would still
  mark the registry shut down. This is the same latent defensive class as
  FC-23-07, not a currently reachable failure.
- Standalone `GpuPagedKv::drop` (`gpu/paged_kv.rs:3380-3389`) only clears
  pending tensors/operations when `session.synchronize()` is `Ok`; otherwise
  those fields are `ManuallyDrop` and remain retained, while `store`/session
  drops handle quarantine through their own fail-closed paths. `Context` model
  attachment Drop has no return value and no per-block native cleanup status;
  no cleanup error can be propagated from `Drop`.
- Adjacent pattern observed, outside this investigation's block scope:
  model-level `ContextGpuExpertStreaming::register_expert_buffer`
  (`gpu/expert.rs:1766-1796`) also discards native unregister status on a
  post-native Rust registration failure. Its broader semantics deserve the same
  preflight/rollback review if this class is hardened globally.

## 3. FC-N23-07 determination

### Reachable post-native failures in model-level block registration

`ContextGpuPagedKv::register_block` calls native first, then
`PagedKvStore::register_block`. With aligned mirrors, the reachable Rust-side
failures after native `OK` are:

1. duplicate `(resource_id, resource_generation)` for a different `block_id`
   (`gpu/paged_kv.rs:906-913`);
2. reuse of a live `resource_id` with a different generation (caught by
   `NativeStreamingRegistry::register` at `native_streaming.rs:762-766`);
3. reuse of a released `(resource_id, resource_generation)` (caught by
   `native_streaming.rs:768-777`).

In each case, native accepted a fresh single-block descriptor
(`n_blocks == 1`) and inserted it. The cleanup native unregister then checks:

- raw context is live and paged mode is still active (unchanged);
- `has_inflight_execution()` remains false: the preceding native register
  wrapper returned `OK` only when it was false, and `&mut Context` /
  single-threaded `!Send` ownership prevents another decode/control call from
  changing it between the two synchronous statements;
- `paged_blocks` contains the just-inserted ID with the same generation;
- `paged_block_refs` has no entry/reference for that fresh ID (no sequence
  binding can run between the two statements).

`paged_kv_unregister_block` (`src/llama-kv-cache.cpp:3495-3512`) is
allocation-free and has no other reachable failure condition. Therefore the
cleanup returns `OK`; the ignored return at `context/gpu_paged_kv.rs:173-179`
is a **confirmed status-suppression/defensive gap, not an active defect** on
the published path. The call also has no regression test for these duplicate/
reuse branches; all existing hardware tests exercise successful registration
or reject before native registration.

### Partial-failure consequences if an invariant is already broken

If the native cleanup ever did fail after a successful native registration,
the `let _ =` suppresses the only evidence of mismatch:

- Rust returns the original Rust-side registration error and drops its
  `GpuBuffer` handles; native keeps the orphan block record and its now-stale
  raw K/V pointers.
- The orphan block cannot be referenced through the safe API: Rust sequence
  binding/COW/copy validation rejects any unknown block before native sequence
  calls, and native attention kernels index only sequence-table-referenced
  block entries. Native CUDA metadata builders still copy all native block
  pointers, but an unreferenced orphan is not dereferenced by kernels.
- The orphan is nevertheless observable as native-only state through
  `llama_context_streaming_resource_count/`info` and native
  `paged_registered_blocks`, while `Context::gpu_paged_kv_state()` reports
  Rust store counts; `sync_from_native` ignores `NotFound` for the unknown
  block (`context/gpu_paged_kv.rs:477-486`). The orphan ID remains permanently
  rejected for re-registration by the native duplicate-ID check.
- No kernel dereference/UAF is demonstrated on safe paths, but the state is
  permanently inconsistent until context drop; this is why hardening is
  justified if code paths can reach it.

### Release and teardown partial-failure behavior

- **Release:** native unregister runs before Rust `store.release_block`
  (`context/gpu_paged_kv.rs:270-276`). If native errors, nothing mutates and
  the error propagates. If native succeeds and Rust release fails, native has
  no block while Rust retains block metadata/resource; a retry then receives
  native `MISSING_BLOCK`, and the payload survives until context drop. Under
  aligned invariants `store.release_block` cannot fail after its sequence-ref
  precheck because `registry.release` is lookup/remove/non-allocating and the
  resource/generation were just validated; this is a latent ordering hazard,
  not a currently reachable failure.
- **Context teardown:** healthy Drop synchronizes (CUDA failure aborts
  natively), drops the Rust store (releasing GPU buffer payloads), then frees
  the native context; no native per-block cleanup status exists. Quarantined
  teardown leaks the attached store/intentionally retains payloads. Standalone
  `GpuPagedKv::shutdown`/Drop synchronize before shutdown; failure paths retain
  pending lease/tensor state through `ManuallyDrop`/registry quarantine rather
  than freeing unproven resources.

## 4. Confirmed behavior vs assumptions and untested cases

| Claim | Evidence status |
|---|---|
| Native `paged_kv_unregister_block` checks existence, generation and refs before erase, and is non-allocating | Confirmed by source inspection (`src/llama-kv-cache.cpp:3495-3512`) |
| Native CUDA metadata cleanup errors abort via `CUDA_CHECK`/`GGML_ABORT`, not status values | Confirmed by source inspection (`ggml-cuda.cu:108-117,2297-2431`; `common.cuh:150-158`) |
| Model register rollback ignores unregister return | Confirmed by source inspection (`context/gpu_paged_kv.rs:172-181`) |
| Cleanup unregister is guaranteed `OK` for reachable post-native errors under aligned invariants | Source-derived proof (single-threaded `&mut Context`, wrapper postconditions, no allocations/throws in reference path) |
| A cleanup unregister failure leaves native orphan block with stale raw pointers | Source-derived consequence; not reproduced (would require forced failure/invariant break) |
| `paged_kv_set_sequence` can return `ALLOCATION_FAILED` after partial ref/table mutation | Confirmed by source inspection of mutation/allocation order (`src/llama-kv-cache.cpp:3549-3578`); runtime allocation failure **untested and disallowed here** |
| Multi-block `paged_kv_register_blocks` can partially insert on `ALLOCATION_FAILED` | Confirmed by source inspection (`src/llama-kv-cache.cpp:3442-3491`); CPU safe wrapper passes multiple blocks (`context/paged_kv.rs:993-1054`); runtime allocation failure **untested** |
| Native CUDA metadata cleanup failure leaves no Rust-observable recoverable state | Source-derived from fatal `CUDA_CHECK` abort; not fault-injected (disallowed) |
| Context Drop with live registered blocks is safe after successful sync | Source-derived ownership ordering; no new runtime test run; existing tests release blocks before context drop |
| Legacy `paged_kv_meta_dev` destructor cleanup | Confirmed dead: only declarations/check exist; never assigned in applied tree |
| Full cleanup-failure runtime behavior | **Untested/inconclusive by boundary** — requires fault injection/allocator failure or device error injection, not authorized here |

## 5. Existing test coverage

Existing suites inspected (published N2.3 logs: 44/44 RTX 3050 hardware tests;
CPU `paged_kv_execution` 10/10 and workspace 547/0/78):

- **Model-level CUDA paged KV:** `cuda_paged_kv_real.rs` model test covers
  successful registration, multi-sequence bind/mixed batch, unbind, mapped
  block release rejection (Rust precheck), deferred release via operation
  lease, final state counts, and context drop after releasing all blocks;
  `cuda_paged_kv_ownership_real.rs` model test covers fork, D2D copy, COW,
  mapped release precheck, unbind, release-with-completion and context drop.
  `gpu_paged_kv_cpu_contract.rs` covers layout/CPU/unprepared rejection and
  contract versions. None exercises a native-failing unregister cleanup,
  duplicate/resource-reuse registration after native success, or context drop
  while blocks remain registered/referenced.
- **Standalone CUDA paged KV:** `cuda_paged_kv_real.rs` covers successful
  store/attn/lifecycle, duplicate bind/overflow rejection, busy release with
  active sequence, deferred release, shutdown success; `cuda_paged_kv_ownership_real.rs`
  covers D2D copy/fork/COW failure rollback (foreign stream), deferred
  completion, shared refs, release/completion; `gpu/paged_kv.rs` unit test
  covers failed copy-operation quarantine/report retention. No forced native
  CUDA failure or failure during cleanup.
- **CPU paged execution:** `paged_kv_execution.rs` covers registration,
  multi-block boundaries, truncation/rebind, shared COW/immutable errors,
  failure recovery, busy/missing/stale unregister and sequence lifecycle.
  No registration allocation failure, native partial-insert observation,
  duplicate resource registration after native success, or `set_sequence`
  allocation-failure rollback test.
- **Native API test harness:** no committed test exercises `bad_alloc` paths in
  the native paged registry; such testing requires allocator/fault injection
  that is out of scope for this investigation.

## 6. Minimal justified next action

No source change is made here. The smallest justified follow-up is a separate
implementation decision with these bounded pieces:

1. **Native A1/A2 correction (requires authorized native patch 0006 change):**
   - Make `paged_kv_set_sequence` strongly exception-safe: allocate/prepare the
     replacement sequence entry and updated block-ref storage before mutating
     old refs/table, then commit with non-throwing swaps; on any allocation
     failure return `ALLOCATION_FAILED` with all native maps/cells unchanged.
   - Make `paged_kv_register_blocks` all-or-nothing: either stage validated
     blocks into a temporary map and swap, or track inserted IDs and erase them
     on allocation/length failure before returning `ALLOCATION_FAILED`.
   - Keep status codes and public C ABI unchanged; preserve existing behavior
     on all ordinary paths.
2. **Rust defensive cleanup registration path (FC-N23-07 hardening):**
   - Preflight Rust-side duplicate block/resource, live-resource-ID and
     released-history conditions before native registration, or otherwise make
     the post-native Rust commit infallible; if cleanup unregister can still
     fail, do not discard its status — latch fail-closed/quarantine and retain
     the buffers instead of leaving native dangling pointers.
   - Apply the same review to `ContextGpuExpertStreaming::register_expert_buffer`
     if the hardening is generalized.
3. **Validation required for that future authorization:**
   - Normal CPU regression: multi-block registration conflict/rollback; sequence
     set/fork/COW failure paths; existing `paged_kv_execution` and workspace
     suites; unchanged public API/ABI checks.
   - Normal RTX 3050 CUDA hardware regression: model-level registration
     duplicate/resource-reuse cleanup with native/Rust registered-block counts
     compared before/after, re-registration of the same block ID after cleanup,
     release/context-drop with live blocks, and existing 44 hardware suites.
   - For A1/A2 native `ALLOCATION_FAILED` paths specifically: a separately
     authorized native C++ test harness with controlled allocator failure
     injection (or equivalent approved failure mechanism), because ordinary
     API tests cannot trigger `std::bad_alloc` deterministically. **This
     investigation did not run/authorize such fault injection.**
   - No multi-GPU, real-model, NemoChonk, device-loss or asynchronous-pipeline
     validation is required for this bounded correction.

**Final status:** original FC-N23-07 **resolved as a latent defensive gap**;
adjacent native exception-safety defects **FC-N23-07-A1/A2 confirmed by source
inspection, unfixed pending separate authorization**; CUDA metadata fatal-error
cleanup behavior confirmed as process-abort convention; all runtime failure
semantics remain **untested**. **Manual validation: NOT TESTED.**

## 7. Post-investigation hardening and final disposition (2026-12-23)

## 7. Post-investigation hardening and final disposition (2026-12-23)

**Historical boundary:** §§1–6 above are the original investigation record,
preserved unchanged. This section records the later, separately authorized
hardening of the same bounded items; it preserves the N2.3 published
implementation/validation record and all public API/ABI/layout/contract
versions, the upstream pin `517de4be6d22b2a9d6612a384d8d4520ba519cd5`
(`b13531`) and the 14-patch / 30-changed-file series structure.

### 7.1 Implemented corrections

- **Native A1 — `llama_kv_cache::paged_kv_set_sequence`:** the complete
  replacement refcount map is now derived off to the side from
  `paged_block_refs` after all validation and input allocations. Old-sequence
  decrements and new-sequence increments are applied only to the staged map;
  the existing table entry (generation + block vector) or a new map entry is
  not mutated until all allocation work is complete. The commit then updates
  the sequence table and swaps the staged refcount map using non-throwing
  operations. `std::bad_alloc`/`std::length_error` return
  `LLAMA_PAGED_KV_ALLOCATION_FAILED` with the live refs and sequence table
  untouched; status and ordinary success-path behavior are unchanged.
- **Native FFI guard — `llama_paged_kv_ffi_guard`:** converted from a
  `const std::function<int32_t()> &` parameter to a function template. This
  removes the guard's own pre-`try` heap allocation/copy of the capture object,
  so an allocation failure in a wrapper-invoked mutation is caught by the
  guard and returned as `LLAMA_PAGED_KV_ALLOCATION_FAILED` instead of escaping
  the C ABI.
- **Native A2 — `llama_kv_cache::paged_kv_register_blocks`:** inserted IDs are
  tracked in a vector reserved during validation. Multi-block insertion rolls
  back every already-inserted ID on a duplicate result, `std::bad_alloc`,
  `std::length_error`, or any other exception (which is re-thrown after
  rollback); allocation/length failures return
  `LLAMA_PAGED_KV_ALLOCATION_FAILED`. The native registry is all-or-nothing, so
  the CPU multi-block wrapper can drop caller buffers on error without leaving
  native entries, IDs or stale pointers behind.
- **Rust model registration ordering — `ContextGpuPagedKv::register_block`:**
  all fallible Rust-side registration checks
  (`PagedKvStore::validate_block_registration` →
  `NativeStreamingRegistry::validate_registration`: descriptor validity,
  registry shutdown, duplicate block ID, duplicate resource/generation,
  duplicate live resource ID and released `(resource_id, generation)` history)
  now run **before** the native registration call. A failed native call leaves
  the Rust store untouched. After native `OK`,
  `PagedKvStore::commit_block_registration` /
  `NativeStreamingRegistry::register_prevalidated` commit the Rust mirror without returning a recoverable error, with
  precondition assertions that fail closed rather than overwriting an existing
  entry. The previous post-native rollback that discarded the native
  unregister status is removed entirely; no status is suppressed and no native
  orphan can be stranded by a Rust-side registration error.

### 7.2 Why failed operations preserve invariants

- Sequence replacement: every allocation (`new_blocks`, validation set,
  staged refcount map, replacement sequence entry) can fail only before any
  live mutation; fallible allocation for a new sequence entry happens while
  the live table/refs are still untouched. After that, the live table/refs
  mutation is non-throwing under the standard container allocator.
- Multi-block registration: validation allocations happen before insertion;
  the inserted-ID vector is reserved before the first insertion; every
  exception path erases the exact prefix already inserted, leaving pre-existing
  blocks, sequence refs and registrations unchanged.
- Model registration: preflight covers every expected Rust registration error
  before native mutation; native errors return before Rust buffers/registry are
  taken; native success is followed by an infallible Rust commit. Ownership is
  either uncommitted and dropped by the caller naturally on error, or retained
  in the committed registry payload on success. No native cleanup call with a
  discardable status remains.

### 7.3 Validation (classified)

- **Source review / compilation:** code-path review of the native/Rust state
  ordering, exact upstream pin and clean patch replay; CPU native build and
  CUDA 13.5 `llama` target build/link succeeded. `cargo fmt --check`, strict Clippy
  (`-D warnings`, Rust 1.100.1) and strict rustdoc passed.
- **Deterministic native allocation-failure regression**
  (`tools/native_paged_kv_alloc_test.cpp` via
  `scripts/test-native-paged-kv-alloc-failure.sh`, test-only global `operator
  new` override; CPU tiny-llama fixture, no runtime library hook):
  - successful multi-block registration + sequence update: pass;
  - A1 existing-sequence replacement [10,11]→[12,13]: allocations 0..8 failed
    with `LLAMA_PAGED_KV_ALLOCATION_FAILED`, each retaining generation-1
    table, old refcounts (10/11 = 1, 12/13 = 0) and aggregate state; allocation
    9 succeeded with generation 2 and refs 12/13 = 1; no allocation failure
    escaped the C ABI;
  - A1 new-sequence insertion: allocations 0..6 failed with no sequence/ref
    mutation; allocation 7 succeeded with generation 1 and expected ref;
  - A2 three-block registration onto existing baseline block 30: allocations
    0..8 failed with `REGISTERED_BLOCKS == 1`, baseline ref/status unchanged
    and every attempted ID (31/32/33) absent; allocation 9 succeeded with all
    four blocks registered; cleanup unregister succeeded.
- **Ordinary CPU regression:** MSRV Rust 1.88 workspace `cargo test --workspace
  --locked` **548 passed / 0 failed / 78 ignored**, including
  `paged_kv_execution` **11/11** (new
  `duplicate_registration_is_atomic_and_retryable`, existing successful
  multi-block/sequence tests unchanged), `paged_kv` **8/8**,
  `gpu_paged_kv_cpu_contract` **3/3**, `native_streaming_cpu_contract` **2/2**,
  `r11_9_cpu_completion` **14/14**, context unit tests **9/9** and `forge-sys`
  layout tests **13/13**.
- **RTX 3050 hardware validation (CUDA 13.5.37):** targeted suites **13/13
  passed**: `cuda_paged_kv_real` **5 passed / 0 failed** (1 Qwen2.5
  model-env test filtered), `cuda_paged_kv_ownership_real` **3/3**,
  `cuda_deferred_release_real` **2/2**, and `cuda_async_real` **3/3**. The
  modified model test rejected duplicate live resource-ID, released-generation
  reuse and duplicate block-ID registration before native mutation with
  native/Rust counts unchanged `(6,6)`, retried successfully `(7,7)` then
  released `(6,6)`, and passed multi-sequence parity (`seq0_diff=0.000000007`,
  `seq1_diff=0.000000022`, `mixed0_diff=0.000000007`,
  `mixed1_diff=0.000000007`, `single_diff=0.000000000`). Workspace CPU tests
  under the CUDA build also **548/0/78**; raw logs are under
  `logs/fc_n23_07_*.log`.
- **Fault-injection boundary:** only the deterministic test executable's
  allocation failures above were injected; no system-memory exhaustion,
  CUDA-driver/device-loss injection, general fault-injection campaign,
  multi-GPU, real-model, NemoChonk, async pipeline or RAMforge integration was
  attempted.

### 7.4 Untested paths retained as boundaries

CUDA metadata CUDA_CHECK/GGML_ABORT cleanup behavior and process-abort semantics
remain source-inspected only; context drop with live blocks, forced CUDA
runtime/allocation failures, context teardown failure, standalone GPU runtime
fault paths, `deepseek41`/`hy_v4_flash` runtime behavior, quantized paged-KV,
real-model/manual validation and multi-GPU placement remain **untested**. Manual
validation remains **NOT TESTED**.

### 7.5 Patch, manifest and Git/publication state

- Patch content changes folded into existing ordered patch 0006 and cleanly
  replayed through 0014; **14 patches / 30 changed files** and pin unchanged.
  Regenerated patches are 0006 (`SHA-256
  6d383e1502c07d0a131bf6fb3a702c748b8cd1fb5b228edfa6019f028a4a2563`) plus
  line-offset updates to 0007/0008/0011/0012/0013; manifest `sha256sum` is
  `5841c2bf3a63a229c48b2f37c2a60bf799a8364c5417dcc688a84df6e5e86bae`.
  Applied `src/llama-context.cpp` SHA-256
  `b9f05e8e54aca35984914226d1db4cbc2ecb18dba40d31013bd0774c5626ec5c` and
  `src/llama-kv-cache.cpp` SHA-256
  `c5b31f0cd049fa8839323c87c3868f0761f8867d8a3dcdcee0de8d841ba11426`.
  `hash-check`, clean apply, `verify-applied`, `verify-series` and
  `verify-native-pin.sh` pass.
- Local forgeCORE branch `campaign/fc-n23-07-hardening` (based on preserved
  local investigation commit `b966392a19f986962df6eddc5804ad8e5cc155d4`);
  implementation commit `98bcc85501fa8ac686d27e2a1bb0dcbbf5eac5ec` and the following evidence/docs commit on
  the same branch (exact SHA in the completion report). No push/publication
  has been performed; public
  `main`/N2.3 published history (`8fe14e3df04bad9f980c8dba09a14942056d211e`)
  remains unchanged pending review.
