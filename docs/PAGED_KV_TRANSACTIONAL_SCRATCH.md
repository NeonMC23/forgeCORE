# Transactional paged-KV scratch resource management (FC-PAGED-KV-D09)

**Status:** **validated on CPU, CUDA and RTX 3050 (2026-12-31)**; scratch
pool/reuse/lease/accounting and paged-KV rollback cleanup passed CPU/CUDA
workspace tests (**589/0/90** each) and the RTX 3050 paged-KV ownership/real
suites (ownership **6/0**). Manual validation **NOT TESTED**; no performance
claim. Publication-time text below is retained as history.
**Date:** 2026-12-31.
**Campaign:** `FC-PAGED-KV-D09` (forgeCORE issue
[#26](https://github.com/NeonMC23/forgeCORE/issues/26)).
**Public baseline:** `10ed781afb45f712b7628a8b024ed6c9d2a79a70`
(FC-PAGED-KV-COMPILE-25 follow-up, CPU-validated).
**Code commit:** `e8fad7ebf6e8c2364d75699db9d597e38624ed6d`
(`feat(paged-kv): reuse bounded transactional scratch buffers`).
**Native provenance:** unchanged — upstream `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5`, **16 patches / 30 changed
files**, manifest SHA-256
`68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`.
**Evidence:** [`evidence/FC_PAGED_KV_D09_2026-12-31/README.md`](evidence/FC_PAGED_KV_D09_2026-12-31/README.md).
**Full validation (2026-12-31):**
[`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

**D10 update (2026-12-31):** pressure-aware reclaim-and-single-retry on typed
`OutOfMemory` is documented in
[`PAGED_KV_PRESSURE_RECLAMATION.md`](PAGED_KV_PRESSURE_RECLAMATION.md).
Idle same-device/placement cached buffers may be reclaimed outside the pool
lock when a fresh scratch allocation fails with typed OOM; active/forgotten/
quarantined resources are never touched and non-OOM errors never retry. D09
pool/lease/staging guarantees remain unchanged.

## 1. Investigation result

D08 made copy/COW destination bytes transactional by staging a device-local
K and V pre-image for every destination block, then keeping those buffers alive
until the transaction reached a proven terminal state. The source audit of
that baseline confirmed a concrete resource-management overhead:

- Every direct `copy_block` transaction allocated two fresh device-local
  buffers (K and V), even when the same block sizes were copied repeatedly.
- A COW transaction with N destinations allocated 2N fresh device-local
  buffers before any payload write. On success those buffers were released at
  the end of the synchronous call; on proven rollback they were released after
  restoration.
- Each allocation went through `GpuRuntime::allocate_device` (`cuMemAlloc_v2`
  on CUDA) and each release went through deferred native buffer drop. Repeated
  copy/COW workloads therefore paid repeated allocator/metadata work and could
  create transient fragmentation even though the destination layouts were
  repeatedly compatible.
- The pre-image staging waits and D2D copy/restore ordering were already
  required for D08 correctness. Reuse does not remove a wait or a D2D copy;
  those synchronization and traffic costs remain intentional completion proofs.
  The avoidable cost is fresh allocation/free of the scratch buffers.

A bounded reusable scratch pool is therefore justified. The implementation is
generic over runtime, device, memory placement and byte size, and does not
depend on model identity, tensor naming, layer count or GPU configuration.

## 2. Bounded scratch pool

The new crate-private `gpu::scratch` module provides `GpuScratchPool` and
exclusive `GpuScratchLease` handles used by paged-KV byte transactions:

- **Runtime ownership:** a pool stores the runtime `Arc<RuntimeInner>` and
  rejects acquisition through a different runtime with
  `GpuError::InvalidArgument`. Buffers are always runtime-owned allocations
  with default alignment and read/write access.
- **Exclusive active ownership:** `acquire` removes a compatible idle buffer
  from the cache or allocates a fresh one, then returns a non-cloneable lease
  that owns the only live `GpuBuffer` handle for it. The pool state is behind a
  `Mutex`; two concurrent acquisitions can never receive the same buffer.
  Active leases are tracked separately from cached buffers and are never
  inserted into the idle cache until the lease is dropped.
- **Compatibility and reuse:** a cached buffer is reusable only for the same
  device and memory placement with capacity at least the requested byte length;
  the smallest fitting buffer is selected (best fit). Paged-KV uses
  `DeviceLocal`. A larger reused buffer counts its full capacity but transfers
  and restores only the exact requested K or V range.
- **Bounded idle cache:** the paged-KV session default is **64 MiB / 32 idle
  buffers** (`DEFAULT_SCRATCH_CACHE_BYTES`,
  `DEFAULT_SCRATCH_CACHE_BUFFERS`). A released buffer is cached only when the
  runtime is open, the process is not fail-closed/quarantined, and both bounds
  remain satisfied; otherwise it is released. The additive
  `GpuPagedKv::set_scratch_cache_limit` /
  `Context::set_gpu_paged_kv_scratch_cache_limit` API may lower, raise or
  disable (`0`) the retained cache and immediately discards entries exceeding
  the new bounds. Active transaction leases are unaffected.
- **Accounting:** the pool tracks active lease count, actual active capacity
  bytes, cached bytes/buffers, peak reserved bytes (active + cached), reuse
  count, allocation requests/failures, releases and discarded buffers. The
  additive `GpuPagedKvScratchObservation` and read-only
  `GpuPagedKv::scratch_pool_observation` /
  `Context::gpu_paged_kv_scratch_pool_observation` expose these facts under
  `CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION = 1`, with D10 additive
  pressure counters (`allocation_retries`, `allocation_retry_failures`,
  `pressure_reclaim_events`, `pressure_reclaimed_buffers`,
  `pressure_reclaimed_bytes`) under
  `CUDA_PAGED_KV_PRESSURE_RECLAMATION_CONTRACT_VERSION = 1`. Cached buffers remain
  runtime-owned allocations, so they remain visible in R12.0
  `GpuRuntimeStats::current_owned_bytes` and high-water accounting. The pool is
  dropped with its paged-KV session; active operations hold a pool reference
  independently until their leases finish.

## 3. D08 transaction integration

`PagedKvPreimage` now stores `GpuScratchLease` K and V handles instead of
freshly allocated `GpuBuffer` values and carries a `staged` proof flag:

1. **Validate and lease** destination resources exactly as before.
2. **Acquire scratch leases** for each destination's K and V ranges before any
   destination write. Allocation failure or resource exhaustion returns the
   pool/runtime error with no payload write; scratch acquired earlier in the
   failed staging attempt is released only while no transfer is outstanding.
   The destination remains byte-for-byte untouched.
3. **Stage and prove** by copying the exact destination K/V ranges into the
   leased scratch buffers on the transaction stream, verifying asynchronous
   D2D submission and waiting for both copies. Only then is `staged` set true.
   Every acquisition overwrites the full range that can subsequently be read
   as a pre-image; stale bytes in a reused buffer are neither exposed through
   any public API nor used as a restore source.
4. **Commit** payload transfers and metadata ordering remain exactly D08:
   direct copy returns an async operation retaining leases/pre-images until
   completion proof; COW completes all payload copies before native/Rust
   metadata commit.
5. **Release/recycle:** the scratch leases are dropped only when the operation
   or COW transaction reaches a proven success or proven rollback/restoration
   state. At that point all transfers that referenced the scratch buffer have
   completed and the lease returns the buffer to the bounded cache if allowed.
   The staging wait itself is still required; reuse adds no premature
   visibility assumption.
6. **Stale-content guard:** `restore_paged_kv_preimages` rejects the whole
   restore before writing any destination byte if any entry is not marked
   `staged` or if any scratch lease capacity is smaller than its destination
   range.
7. **Fail-closed retention:** if quiescence, commit completion or restoration
   cannot be proven, the existing D08 fail-closed path retains and forgets the
   `PagedKvPreimages` owner. Forgetting the preimages also prevents
   `GpuScratchLease::drop` from running, so quarantined scratch buffers are
   **never** recycled into the cache; they remain retained/leaked until process
   restart, matching `FailedRetained` / `ProcessRestart` semantics. A pool
   lease also refuses caching on release if the runtime is shut down or the
   process quarantine is latched.

B1 populated fork, B2 mutation integrity/mirror coherence, B3 expert-group
atomicity and D08 failure/rollback distinctions are unchanged. The exact D08
`FailedRolledBack` (proven restoration, no recovery requirement) versus
`FailedRetained`/`ProcessRestart` (unproven outcome) boundary is preserved.

## 4. Public additive contract

- `CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION = 1` (root re-export).
- `GpuPagedKvScratchObservation` (`#[non_exhaustive]`) with the accounting
  fields described in §2.
- `GpuPagedKv::scratch_pool_observation()` and
  `Context::gpu_paged_kv_scratch_pool_observation()`: read-only; submit no
  native work.
- `GpuPagedKv::set_scratch_cache_limit(max_cached_bytes,
  max_cached_buffers)` and
  `Context::set_gpu_paged_kv_scratch_cache_limit(...)`: additive cache-bound
  control; never changes active leases or in-flight transactions.

Existing `GpuPagedKvCopyOperation`, `GpuPagedKvCopyObservation`,
`GpuPagedKvCowReport`, `GpuPagedKvState`, `GpuOperationObservation` and all
existing public signatures/layouts are unchanged. `CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1`,
`CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1` and all other existing contract
versions remain `1`. Native C ABI, patch series, manifest and `forge-sys` are
unchanged.

## 5. Failure semantics and boundaries

| Situation | Scratch behavior | Destination/metadata behavior |
|---|---|---|
| Validation or resource-lease failure | No scratch acquired | Unchanged |
| Scratch allocation failure / exhaustion | Error returned; failure counted; no lease retained | No destination write |
| Pre-image staging submission/validation failure before commit | Outstanding transfers drained; scratch returned only after proven completion, or retained fail-closed if completion unproven | Destination bytes untouched |
| Successful direct copy / COW | Scratch retained until completion/commit proof, then returned to bounded cache or released | Normal D08 success |
| Proven rollback/restoration | All restore waits proven; scratch returned to bounded cache or released | Exact D08 pre-operation byte/metadata restoration |
| Quiescence, async completion or restoration unproven | Preimages/leases forgotten; fail-closed quarantine/latch; **no recycling** | D08 `FailedRetained`/`ProcessRestart`; no rollback claim |
| Runtime shut down or process quarantine latched | Lease release discards rather than caches; acquisition refuses after quarantine | No unsafe reuse |

The implementation does not add host staging, does not alter async
cancellation rules, and does not turn uncertain native/asynchronous outcomes
into successful rollback claims. It removes repeated scratch allocation/free
overhead for compatible transactions while retaining the same temporary
device-memory correctness boundary; peak active transaction working set is
still proportional to destination bytes, and cached idle memory is bounded.

## 6. Validation

CPU validation was executed against a separated temporary 16-patch CPU native
tree (`/var/tmp/ramforge-native-n50-cpu16`); the canonical native tree was not
modified. Results and exact commands are in
[`evidence/FC_PAGED_KV_D09_2026-12-31/README.md`](evidence/FC_PAGED_KV_D09_2026-12-31/README.md).
The subsequent 2026-12-31 full campaign also passed CUDA-linked workspace
**589/0/90** and RTX 3050 paged-KV ownership/real suites including scratch
accounting; benchmarks, real allocator-OOM pressure and manual validation
remain **NOT EXECUTED / NOT TESTED**. See
[`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).
