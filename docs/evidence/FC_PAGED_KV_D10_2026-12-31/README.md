# FC-PAGED-KV-D10 — Pressure-Aware Transaction Scratch Reclamation

> **Post-publication validation addendum (2026-12-31):** this dated
> publication-time record is preserved as history. Full CPU/CUDA/RTX 3050
> validation is recorded in
> [`../FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](../FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md);
> that campaign supersedes the deferred/unexecuted validation status below and
> includes focused defect corrections `6fe9a7d`, `dc56d64` and `2b8a296`.

**Date:** 2026-12-31
**Repository:** forgeCORE (`NeonMC23/forgeCORE`), issue
[#27](https://github.com/NeonMC23/forgeCORE/issues/27)
**Baseline public `main`:**
`5a77040d6bc5fa2d6483ea38f02369a165cbc01f` (FC-PAGED-KV-D09)
**Branch:** `campaign/paged-kv-pressure-reclamation`
**Code commit:** `074d96d5e08dba009c59ed40155373e66d35615b`
**Status:** source implementation and documentation committed; **compilation,
builds, tests, Clippy, benchmarks, ABI probes, native patch replay,
verification scripts and GPU workloads NOT EXECUTED** under explicit task
constraint. Manual validation **NOT TESTED**. Evidence class: source
inspection and contract documentation only.

## 1. Source-grounded investigation

Inspected D09 at public `5a77040`:

- `crates/forge-core/src/gpu/scratch.rs`: `GpuScratchPool::acquire` checks only
  compatible cached buffers (`same device/placement`, `capacity >= bytes`),
  releases the mutex, performs one `runtime.allocate`, records
  `allocation_requests`/`allocation_failures` on error, and returns immediately.
  It did not reclaim smaller/different-size idle cached buffers before failing.
- `crates/forge-staging/native/gpu_runtime.cpp`: `fgpu_buffer_allocate` maps
  host allocation failure and CUDA out-of-memory (`cuda_fail` rc 2) to
  `FGPU_OUT_OF_MEMORY`; device unavailable (101), not initialized (3/201),
  invalid argument, busy and unknown CUDA errors map to distinct statuses.
  `fgpu_buffer_drop` on an idle unbound buffer reaches
  `cleanup_deferred_locked` and `free_resource_memory` (including
  `cuMemFree_v2`) synchronously under the native runtime mutex when no users
  remain.
- `crates/forge-core/src/gpu.rs`: `FGPU_OUT_OF_MEMORY` maps to typed
  `GpuError::OutOfMemory`; device loss/state errors map to
  `DeviceUnavailable`/`DeviceNotInitialized`/`InvalidState`/`Cuda`, so the
  pool can distinguish recoverable pressure from other failures where the API
  preserves that distinction.
- `crates/forge-core/src/gpu/paged_kv.rs`: D08 staging acquires every
  destination K/V scratch lease before any pre-image or payload transfer.
  `PagedKvLayout` permits different K/V head dimensions, so K- and V-sized
  requests can differ; a pressure event can therefore occur while idle buffers
  of another size or placement remain cached. D08 fail-closed paths forget the
  preimage owner, so those leases are never in the idle cache.

This is a concrete provider-level opportunity, so D10 implements bounded
idle-buffer reclamation and a single retry rather than manufacturing a larger
scheduling or policy abstraction.

## 2. Implemented behavior

- `acquire` keeps best-fit reuse and normal allocation semantics.
- On `GpuError::OutOfMemory` only, if runtime/process remains healthy, it
  locks pool state once, removes all idle cached buffers matching exact
  `(device, placement)`, records pressure counters, unlocks, drops those
  buffers outside the lock, and retries allocation exactly once.
- If no idle matching buffer exists, the original OOM error is returned with
  no retry. Non-OOM errors (device loss, invalid state/argument, unsupported,
  shutdown, quarantine) and a failed retry return without further attempts.
- Other devices/placements stay cached. Active, forgotten, quarantined and
  transaction-retained resources are never in the idle cache and are not
  touched.
- Allocation retry happens with no pool mutex held; cached buffer drops occur
  outside the pool mutex.
- D08 pre-image staging, staged-proof restore guard, fail-closed forgetting,
  D09 lease lifetimes and cache bounds are unchanged.
- Added `CUDA_PAGED_KV_PRESSURE_RECLAMATION_CONTRACT_VERSION = 1` (root
  re-export) and five additive fields on non-exhaustive
  `GpuPagedKvScratchObservation`:
  `allocation_retries`, `allocation_retry_failures`,
  `pressure_reclaim_events`, `pressure_reclaimed_buffers`,
  `pressure_reclaimed_bytes`.
- `CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION = 1`, all existing public
  signatures/layouts, D08/D09/B1/B2/B3 contracts, and native provenance remain
  unchanged (`b13531`, 16 patches / 30 files, manifest
  `68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`).

## 3. Regression coverage added (unexecuted)

- `scratch_pool_reclaims_idle_same_device_placement_on_oom_and_retries_once`
  — verifies active lease preserved, idle same-placement buffer reclaimed,
  one retry succeeds, and all counters/accounting match.
- `scratch_pool_oom_without_idle_cache_fails_without_retry` — verifies OOM with
  empty cache does not retry.
- `scratch_pool_bounded_retry_stops_after_second_oom` — verifies exactly one
  retry and failure on second OOM (no third attempt), with retry-failure
  counters.
- `scratch_pool_pressure_reclaim_preserves_device_and_placement_compatibility`
  — verifies idle HostPageable buffer is not reclaimed for DeviceLocal or a
  different device request.
- `scratch_pool_non_oom_failure_does_not_reclaim_or_retry` — verifies a real
  CPU `Unsupported` device-local failure leaves idle cache untouched and
  records no reclamation/retry.
- Expanded child-process `forgotten_scratch_lease_is_not_recycled_or_released`
  — forgotten lease remains active through a later pressure reclaim; only the
  idle buffer is reclaimed/recycled.
- CPU contract tests updated to assert the additive D10 constant.
- Existing D08 `preimage_restore_rejects_unstaged_scratch_and_release_recycles_leases`
  and D09 forgotten-lease/fail-closed tests remain in place, unmodified in
  behavior.

## 4. Validation status

**NOT EXECUTED:** compilation, builds, unit/integration tests, Clippy,
benchmarks, ABI probes, native patch replay/build, verification scripts and
GPU/hardware workloads were not run under the explicit prohibition for this
campaign. No test results or runtime claims exist for this revision. Only
static source inspection and formatting/diff hygiene checks are permitted;
those were not used as evidence of compilation or runtime behavior.

Deferred commands once authorized:

```sh
# Static hygiene
rustfmt --edition 2021 --check \
  crates/forge-core/src/gpu/scratch.rs \
  crates/forge-core/src/gpu/paged_kv.rs \
  crates/forge-core/src/lib.rs \
  crates/forge-core/tests/gpu_paged_kv_cpu_contract.rs \
  crates/forge-core/tests/public_api_contract.rs
git diff --check

# CPU compile/unit/contract validation against a permitted native tree
cargo check --workspace --all-targets --offline --locked
cargo test -p forge-core --lib gpu::scratch::tests --offline --locked
cargo test -p forge-core --lib gpu::paged_kv::tests --offline --locked
cargo test -p forge-core --test gpu_paged_kv_cpu_contract --offline --locked
cargo test -p forge-core --test public_api_contract --offline --locked
cargo test --workspace --offline --locked
cargo clippy --workspace --all-targets --offline --locked

# Authorized GPU/failure-injection validation (not run)
# Force OOM while idle scratch is cached, verify reclaim/retry and no active
# lease disturbance; force second OOM and verify single-retry failure; verify
# device-loss/non-OOM errors do not reclaim; exercise D08 fail-closed retention.
```

## 5. Risks and deferred questions

- **Uncompiled source:** all new Rust logic (test-only injected allocation
  failure hook, reclaim/retry loop and observation fields) is unverified by a
  compiler until authorization. A compile error must be corrected before
  publication is treated as ready.
- **No hardware pressure evidence:** no measurement of VRAM savings, allocator
  fragmentation, reclamation latency or concurrency behavior under real CUDA
  OOM exists. This report claims only a bounded source-level strategy.
- **Synchronous free assumption:** safe retry usefulness depends on idle
  buffer drop freeing device memory before retry, as source indicates for
  normal healthy runtime; if native free fails/quarantines, the retry returns
  the original/second error without destination writes and no rollback claim.
- **Cache trade-off:** reclaiming all idle same-device/placement buffers on OOM
  may discard buffers that could have been reused by smaller future requests;
  this is intentional to maximize one-shot allocation success under pressure.
  Consumers can bound/disable idle cache with existing `set_scratch_cache_limit`.
- **No policy expansion:** no automatic RAMforge admission/scheduling change,
  no vendor-specific or model-specific behavior, no retries outside typed
  `OutOfMemory`.
