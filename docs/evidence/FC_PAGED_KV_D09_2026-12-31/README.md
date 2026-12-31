# FC-PAGED-KV-D09 — Transactional Scratch Resource Management

> **Post-publication validation addendum (2026-12-31):** this dated
> publication-time record is preserved as history. Full CPU/CUDA/RTX 3050
> validation is recorded in
> [`../FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](../FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md);
> that campaign supersedes the deferred/unexecuted validation status below and
> includes focused defect corrections `6fe9a7d`, `dc56d64` and `2b8a296`.

**Date:** 2026-12-31
**Repository:** forgeCORE (`NeonMC23/forgeCORE`), issue
[#26](https://github.com/NeonMC23/forgeCORE/issues/26)
**Baseline public `main`:**
`10ed781afb45f712b7628a8b024ed6c9d2a79a70` (FC-PAGED-KV-COMPILE-25 CPU
follow-up)
**Branch:** `campaign/paged-kv-transactional-scratch`
**Code commit:** `e8fad7ebf6e8c2364d75699db9d597e38624ed6d`
**Status:** implementation, tests and documentation published; **CPU
validation passed** on the separated 16-patch CPU native tree. **CUDA/GPU
hardware validation, hardware failure injection, benchmarks and manual
validation NOT EXECUTED / NOT TESTED.**

## 1. Investigation result

D08's pre-image implementation allocated fresh device-local buffers for every
destination K/V range on every transaction and released them only after
success or proven rollback. For a direct copy this was two fresh allocations
per call; for COW with N destinations it was 2N fresh allocations before any
payload write. Repeated copy/COW workloads therefore paid repeated
`cuMemAlloc`/deferred-release work despite identical block geometry.

The staging waits and D2D copy/restore ordering are correctness proofs and were
not removed. The concrete avoidable cost was repeated allocation/release and
potential transient fragmentation of scratch memory. A bounded pool scoped to
the paged-KV session (and its runtime) provides reuse without model-specific
keys or GPU-specific assumptions.

## 2. Implementation summary

- Added generic crate-private `crates/forge-core/src/gpu/scratch.rs`:
  - `GpuScratchPool` tied to one `RuntimeInner`, keyed by device, placement and
    best-fit capacity; default idle cache **64 MiB / 32 buffers**.
  - Exclusive, non-cloneable `GpuScratchLease` owning the only live buffer
    handle while checked out; mutex-protected pool state; peak/active/cached
    accounting; reuse/allocation/failure/release/discard counters.
  - `set_cache_limit` trims excess idle entries immediately and leaves active
    leases untouched.
  - Release caches only when runtime is open, process is not quarantined and
    bounds fit; otherwise releases the buffer. Forgotten leases (fail-closed
    transactions) are never recycled.
- Integrated into paged-KV D08 pre-images:
  - `PagedKvPreimage` stores K/V scratch leases plus a `staged` proof flag.
  - `stage_paged_kv_preimages` acquires from the session pool; allocation
    failure/exhaustion returns before any destination write.
  - Scratch staging copies the exact destination K/V range and waits for both
    copies before marking `staged = true`.
  - `restore_paged_kv_preimages` rejects the entire restore before any write if
    any entry is not staged or capacity is smaller than the destination range,
    preventing stale scratch contents from being treated as a pre-image.
  - Success/proven rollback drops leases after all referencing transfers are
    proven complete, returning buffers to the bounded cache. Unproven
    quiescence/restoration still uses the D08 fail-closed path that forgets
    `PagedKvPreimages`, so leases are retained/never recycled and
    `FailedRolledBack` versus `FailedRetained`/`ProcessRestart` semantics are
    unchanged.
- Added additive contract `CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION = 1`,
  non-exhaustive `GpuPagedKvScratchObservation`, read-only
  `GpuPagedKv::scratch_pool_observation` /
  `Context::gpu_paged_kv_scratch_pool_observation`, and cache-limit controls
  `GpuPagedKv::set_scratch_cache_limit` /
  `Context::set_gpu_paged_kv_scratch_cache_limit`.
- No existing public signature/layout/contract version changed; B1/B2/B3/D08
  behavior and native provenance are unchanged. Native pin remains `b13531`
  `517de4be6d22b2a9d6612a384d8d4520ba519cd5`, **16 patches / 30 changed files**,
  manifest SHA-256
  `68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`.

## 3. Tests added/updated

- `gpu/scratch.rs` unit tests (CPU host-placement pool coverage):
  - `scratch_pool_reuses_compatible_buffer_after_release` — size compatibility,
    same buffer ID reuse, accounting/counter checks.
  - `scratch_pool_enforces_exclusive_active_ownership_and_cache_bounds` —
    concurrent active leases are distinct; 64-byte/1-buffer bound trims and
    discards excess.
  - `scratch_pool_zero_cache_limit_discards_released_buffer` — disabled cache
    allocates fresh next time.
  - `scratch_pool_records_allocation_failure_without_lease` — failed
    device-local allocation on CPU returns typed error, increments failure
    counters and leaves no active/cached lease.
  - `forgotten_scratch_lease_is_not_recycled_or_released` (child process) —
    fail-closed forgotten lease remains active, zero cached/release count.
  - `scratch_pool_validates_size_runtime_and_limit_trim` — zero-size/foreign
    runtime rejection and cache-limit trimming.
- `gpu/paged_kv.rs` unit test
  `preimage_restore_rejects_unstaged_scratch_and_release_recycles_leases`:
  unstaged scratch cannot restore, and releasing transaction preimages returns
  scratch leases to the bounded pool.
- `gpu_paged_kv_cpu_contract.rs` / `public_api_contract.rs` assert the additive
  scratch-pool contract version `1`.
- `cuda_paged_kv_ownership_real.rs` ignored CUDA tests now assert scratch
  accounting on successful async copy (active lease/capacity while pending,
  cached buffers after completion, reuse on next copy) and on D08 rollback
  (failed COW/direct copy recycle after proven restoration, cache-limit trim
  and cleanup). **These GPU tests were not executed.**

## 4. Executed CPU validation

Environment: `FORGE_LLAMA_DIR=/var/tmp/ramforge-native-n50-cpu16`,
`FORGE_LLAMA_BUILD_DIR=build`; native tree is a separated 16-patch CPU build;
canonical native tree was not modified. Default `cargo` was rustc 1.88.0 via
the isolated toolchain for check/tests.

```sh
cargo check --workspace --all-targets --offline --locked
cargo test -p forge-core --lib gpu::scratch::tests --offline --locked
cargo test -p forge-core --lib gpu::paged_kv::tests --offline --locked
cargo test -p forge-core --lib context::gpu_paged_kv::tests --offline --locked
cargo test -p forge-core --test gpu_paged_kv_cpu_contract --offline --locked
cargo test -p forge-core --test public_api_contract --offline --locked
cargo test -p forge-core --lib --offline --locked
cargo test --workspace --offline --locked
cargo clippy --workspace --all-targets --offline --locked
sh scripts/check-docs.sh
sh scripts/check-fixtures.sh
FORGE_LLAMA_DIR=/var/tmp/ramforge-native-n50-cpu16 sh scripts/verify-native-pin.sh
python3 scripts/native_patches.py hash-check
rustfmt --edition 2021 --check <touched Rust files>
git diff --check
```

Results:

- **Check:** exit 0; 2 pre-existing warnings in `gpu/paged_kv.rs` (unused
  `PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION` import and unused
  `mark_failed_from_error`).
- **Focused tests:** scratch pool **6 passed / 0 failed**; paged-KV unit
  **3 passed / 0 failed**; context mirror unit **4 passed / 0 failed**;
  `gpu_paged_kv_cpu_contract` **3 passed / 0 failed**;
  `public_api_contract` **6 passed / 0 failed**.
- **`forge-core --lib`:** **222 passed / 0 failed / 5 ignored**.
- **Workspace:** **583 passed / 0 failed / 90 ignored across 61 top-level test
  binaries** (76 result blocks including 15 nested child-process runs).
- **Clippy:** exit 0, 0 errors; 7 library warning lines + 1 ignored ownership
  test warning line, all pre-existing source patterns (unused/dead-code,
  manual-saturating-arithmetic, large-error, `?`-rewrite suggestions and
  needless-range-loop). No new D09 scratch warning. Note: Clippy was invoked
  with the host Rust 1.100.1 component because the isolated 1.88.0 toolchain
  does not have Clippy installed; check/tests ran on the isolated 1.88.0
  toolchain.
- **Docs/fixtures/provenance/static checks:** `check-docs.sh` verified 821
  relative links across 159 files with 0 missing; `check-fixtures.sh` verified
  28 structural fixtures and all model fixture hashes; `verify-native-pin.sh`
  verified 16 patches apply cleanly to `b13531` and reproduce 30 changed files;
  `native_patches.py hash-check` verified 16 patch hashes; touched-file
  `rustfmt --check` and `git diff --check` exit 0.

## 5. Deferred validation / remaining risks

- **NOT EXECUTED:** CUDA/GPU hardware tests, hardware copy/restore failure
  injection, device-loss/timeout behavior, benchmarks, native patch
  replay/build, ABI probes and verification scripts beyond static/docs checks.
  The canonical native tree remains untouched.
- **Hardware-specific behavior:** CPU tests use host-pageable buffers to
  exercise pool exclusivity, bounds, accounting, failure, forgotten-lease
  retention and stale staging rejection. CUDA device-local async copy/restore
  behavior, real CUDA allocator fragmentation reduction and actual usage
  counters require authorized RTX/CUDA validation.
- **Bound trade-off:** the default session cache can retain up to 64 MiB / 32
  idle device buffers until session drop or `set_scratch_cache_limit` trimming.
  Active scratch memory is still proportional to in-flight transaction
  destinations; consumers should account for cached bytes in admission policy
  using the additive observation. GPU timing/fragmentation measurements are
  not yet collected.
- **D08 deferred risks remain:** D08 hardware failure-injection and benchmark
  risks are unchanged; this change preserves D08 failure semantics but does
  not retroactively validate them.
- **Consumer boundary:** RAMforge adoption/pin bump is separate; no RAMforge or
  Studio files were modified.

## 6. Commands for deferred GPU validation

Run only when authorized against an appropriate CUDA native tree/GPU:

```sh
cargo test -p forge-core --test cuda_paged_kv_ownership_real --offline --locked -- \
  --ignored --nocapture --test-threads=1 native_cuda_paged_kv_d2d_copy_and_stream_ordering
cargo test -p forge-core --test cuda_paged_kv_ownership_real --offline --locked -- \
  --ignored --nocapture --test-threads=1 native_cuda_paged_kv_byte_transaction_restores_destinations
cargo test -p forge-core --test cuda_paged_kv_ownership_real --offline --locked -- \
  --ignored --nocapture --test-threads=1
```

Deferred hardware follow-up should also force scratch allocation failure before
commit, drop/parser uncertainty during a pending direct copy, and restoration
failure after a dirty destination write to confirm fail-closed leases remain
retained and never re-enter the cache.
