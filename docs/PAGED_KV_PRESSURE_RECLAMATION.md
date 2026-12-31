# Pressure-aware transactional scratch reclamation (FC-PAGED-KV-D10)

**Status:** **validated on CPU and CUDA-linked workspace (2026-12-31)**;
OOM-reclaim/single-retry unit and failure-injection tests passed in both
workspace runs (**589/0/90** each), and RTX 3050 paged-KV suites passed
(ownership **6/0**). No real CUDA allocator-OOM pressure, benchmark/VRAM
measurement or manual validation was performed; publication-time text below is
retained as history.
**Date:** 2026-12-31.
**Campaign:** `FC-PAGED-KV-D10` (forgeCORE issue
[#27](https://github.com/NeonMC23/forgeCORE/issues/27)).
**Public baseline:** `5a77040d6bc5fa2d6483ea38f02369a165cbc01f`
(FC-PAGED-KV-D09).
**Code commit:** `074d96d5e08dba009c59ed40155373e66d35615b`
(`feat(paged-kv): reclaim idle scratch buffers under OOM`).
**Native provenance:** unchanged — upstream `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5`, **16 patches / 30 changed
files**, manifest SHA-256
`68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`.
**Evidence:** [`evidence/FC_PAGED_KV_D10_2026-12-31/README.md`](evidence/FC_PAGED_KV_D10_2026-12-31/README.md).
**Full validation (2026-12-31):**
[`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

## 1. Investigation result

D09's scratch pool reuses compatible buffers, but its `acquire` path does the
following when no cached buffer matches `(device, placement, capacity >=
requested)`:

1. It releases the pool lock and calls `GpuRuntime::allocate` once.
2. On any error it increments `allocation_requests`/`allocation_failures` and
   returns the error.
3. It never inspects idle cached buffers again or retries after freeing them.

A concrete pressure gap therefore exists:

- **Allocation can fail while idle cached buffers remain.** D09 reuse requires
  capacity at least the requested size and matching placement. Paged-KV
  layouts allow different K and V byte sizes (and a COW transaction can need
  more simultaneous buffers than a direct copy). A larger V allocation can fail
  while smaller idle K-sized buffers remain cached on the same device;
  generic pool users can also have mixed capacities or placements. Freeing
  those idle buffers could make the requested allocation fit.
- **Only typed OOM is a safe reclamation trigger.** `GpuRuntime::allocate`
  maps native `FGPU_OUT_OF_MEMORY` to `GpuError::OutOfMemory`. The native
  driver maps `CUDA_ERROR_OUT_OF_MEMORY` (code 2) and host allocation failure
  to that status. Device loss, invalid state, invalid arguments, unsupported
  placement, quarantine and shutdown remain distinct errors
  (`DeviceUnavailable`, `DeviceNotInitialized`, `InvalidState`,
  `InvalidArgument`, `Unsupported`, etc.) and must not trigger reclaim/retry.
- **Idle cached buffers are safe to release.** Cached entries have no active
  lease, no forgotten/quarantined preimage owner and no transaction retention;
  those states are never inserted into the idle cache. Native
  `fgpu_buffer_drop` on an idle unbound scratch buffer reaches
  `cleanup_deferred_locked` / `free_resource_memory` synchronously; device
  physical memory is freed before `drop` returns unless native safety
  quarantine prevents cleanup. Reclaim is only attempted after checking the
  process/runtime is still open and healthy.
- **Locking permits safe reclamation.** The pool mutex only protects cache
  bookkeeping. Buffers are removed into a local vector while locked and
  dropped after unlocking; the allocator is never called while holding the
  pool lock. A single bounded retry preserves boundedness and avoids deadlock
  or holding locks across native allocation/free calls.

Reclamation is justified as a small generic provider capability. It does not
claim a measured VRAM or performance improvement; hardware measurements remain
unexecuted.

## 2. Bounded reclamation strategy

Only `GpuScratchPool::acquire` behavior changes in production; D08 staging,
leases, rollback/fail-closed paths and D09 cache bounds are otherwise
unchanged.

1. Keep the existing best-fit reuse check. If a compatible idle buffer exists,
   it is leased normally without allocation.
2. On cache miss, call the allocator outside the pool lock.
3. If allocation fails with a non-`OutOfMemory` error, record the failed
   attempt and return it unchanged. No cache modification or retry occurs.
4. If allocation fails with `OutOfMemory` and the runtime/process is still
   open and healthy, lock the pool once and remove **only idle cached buffers
   matching the exact requested device and placement**. Buffers for other
   devices or placements remain cached. The removed buffers, their count and
   total capacity are recorded in separate pressure counters; `discard_count`
   remains the D09 non-pressure trim/release counter.
5. Unlock the pool and drop the reclaimed buffers outside the lock. Native
   buffer drop is synchronous for idle buffers and frees the allocation before
   returning.
6. If no idle matching buffer was found, return the original `OutOfMemory`
   without retry. Otherwise set the retry flag and attempt the allocator
   **exactly once more** outside the lock.
7. If the retry succeeds, return a normal exclusive lease. If it fails, record
   the failure (and retry-failure counter) and return the error; the loop never
   performs a third attempt.

The operation is bounded by at most one reclamation pass over the idle cache
(itself bounded by the D09 session cache limit, default 32 buffers / 64 MiB)
and at most one retry allocation. It never runs recursively and never retries
on non-OOM or after a failed retry.

## 3. Ownership and D08/D09 guarantees

- **Idle only:** reclamation operates on `GpuScratchPoolState::cached` entries
  only. Active leases are removed from the cache at acquisition; forgotten
  fail-closed preimages never invoke `GpuScratchLease::drop` and therefore
  never enter the cache; process/runtime quarantine prevents caching on
  release; transaction-retained resources are active leases.
- **Device/placement compatibility:** matching requires both `entry.device ==
  device` and `entry.placement == placement`. Reclamation does not migrate or
  reinterpret buffers across devices or placements.
- **No lock across allocator/free:** allocate, drop reclaimed buffers and retry
  all occur with no pool mutex held. Cache state stays mutex-protected for
  concurrent acquisitions/releases.
- **No destination write before staging:** D08 still acquires all scratch
  leases before submitting any pre-image copy or destination payload write.
  Reclamation failure returns before any destination byte is changed.
- **D08 terminal proof preserved:** D09 lease release lifetimes are unchanged.
  Successful/proven-rolled-back transactions return leases only after all
  referencing transfers are proven complete; unproven quiescence/restoration
  continues to forget `PagedKvPreimages`, retaining scratch and reporting
  `FailedRetained` / `ProcessRestart` without claiming rollback.
- **No stale-content exposure:** D09 full-overwrite staging and `staged` proof
  guard remain in force; reclaimed idle buffers are not read as pre-images.
- **Quarantine/shutdown guard:** after an OOM error, if the runtime was shut
  down or process quarantine was latched, the error is returned immediately
  without reclaiming or retrying.

## 4. Additive observation and contract

Existing D09 `CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION = 1` remains. D10
adds:

- `CUDA_PAGED_KV_PRESSURE_RECLAMATION_CONTRACT_VERSION = 1` (root re-export).
- Five additive fields on the existing `#[non_exhaustive]`
  `GpuPagedKvScratchObservation`:
  - `allocation_retries`: bounded retry attempts initiated after pressure
    reclamation;
  - `allocation_retry_failures`: retry attempts that failed;
  - `pressure_reclaim_events`: successful idle-cache reclamation passes
    triggered by OOM (at most one retry per event);
  - `pressure_reclaimed_buffers`: total idle buffers removed by pressure
    reclamation;
  - `pressure_reclaimed_bytes`: total capacity bytes of those removed buffers.

Existing `allocation_requests` counts every runtime allocation attempt,
including failed attempts and bounded retries; `allocation_failures` counts all
failed allocation attempts; `cached_bytes`/`cached_buffers` reflect retained
memory after reclamation; `discard_count` remains D09 cache-bound/trim/ineligible
discard accounting and excludes pressure reclamation. Existing observation
method `GpuPagedKv::scratch_pool_observation` and
`Context::gpu_paged_kv_scratch_pool_observation` expose the new fields without
signature changes. `set_scratch_cache_limit` remains the way for consumers to
disable or bound idle retention.

No existing public signature/layout/contract version, B1/B2/B3/D08/D09
guarantee, native ABI or patch provenance changes. No RAMforge/Studio code is
modified.

## 5. Regression coverage (unexecuted)

All added tests are unexecuted under the explicit validation constraint:

- `scratch_pool_reclaims_idle_same_device_placement_on_oom_and_retries_once`:
  active lease remains valid and untouched; idle same-device/placement buffer
  is reclaimed on injected OOM; one retry succeeds; counters/accounting exact.
- `scratch_pool_oom_without_idle_cache_fails_without_retry`: OOM with empty
  cache returns error with zero reclaim/retry counters.
- `scratch_pool_bounded_retry_stops_after_second_oom`: two injected OOMs cause
  exactly one retry and then failure; no third attempt; reclaimed bytes and
  failure/retry-failure counters recorded.
- `scratch_pool_pressure_reclaim_preserves_device_and_placement_compatibility`:
  idle HostPageable buffer is not reclaimed for a DeviceLocal request or a
  different device; cached bytes and release count remain unchanged.
- `scratch_pool_non_oom_failure_does_not_reclaim_or_retry`: a real CPU
  `Unsupported` device-local error leaves idle HostPageable cache untouched and
  performs no reclaim/retry.
- `forgotten_scratch_lease_is_not_recycled_or_released` (child process):
  forgotten lease remains active during later OOM reclamation; only the idle
  buffer is reclaimed and recycled; forgotten buffer/capacity stays retained.
- Existing D08/D09 tests (staged-restore guard, released leases, fail-closed
  forgetting) remain unchanged; CPU contract constants updated.

Post-publication validation (2026-12-31) passed CPU and CUDA-linked workspace
check/tests (**589/0/90** each), including the OOM-reclaim/failure-injection
unit tests, plus RTX 3050 paged-KV suites. No real CUDA allocator-OOM pressure,
measured VRAM savings, allocation-time reduction or performance claim is made;
manual validation remains **NOT TESTED**. See
[`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).
