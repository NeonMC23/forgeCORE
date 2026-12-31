# FC-PAGED-KV-D08 — Transactional paged-KV Copy and COW Destination Bytes

> **Post-publication validation addendum (2026-12-31):** this dated
> publication-time record is preserved as history. Full CPU/CUDA/RTX 3050
> validation is recorded in
> [`../FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](../FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md);
> that campaign supersedes the deferred/unexecuted validation status below and
> includes focused defect corrections `6fe9a7d`, `dc56d64` and `2b8a296`.

**Date:** 2026-12-28  
**Repository:** forgeCORE (`NeonMC23/forgeCORE`), issue
[#24](https://github.com/NeonMC23/forgeCORE/issues/24)  
**Baseline public `main`:**
`5dc46bfb8b175473baa30bfc55b1bc06509863af` (FC-PAGED-KV-B3 docs follow-up)  
**Branch:** `campaign/paged-kv-cow-byte-transaction`  
**Status:** implementation/tests/docs published as coherent commits;
**compilation, native patch replay/build, ABI probes, tests, benchmarks,
hardware checks, GPU workloads and verification scripts NOT EXECUTED** in this
campaign at explicit task direction. Manual validation **NOT TESTED**.
Evidence class: source inspection + contract documentation only.

## 1. Investigation result

The D08 gap was confirmed in the R12.0-backed paged-KV copy/COW paths:

- `GpuPagedKv::copy_block` / `Context::gpu_paged_kv_copy_block` →
  `submit_paged_kv_block_copy` submitted K then V D2D transfers directly into
  the destination block. If V submission/validation or completion failed after
  K was submitted, destination K bytes could already be changed with no
  pre-image or restoration; failures after asynchronous completion uncertainty
  likewise left bytes modified.
- `GpuPagedKv::cow_prepare_write` / `Context::gpu_paged_kv_cow_prepare_write`
  → `prepare_cow_write_transaction` completed copies sequentially. If a later
  copy failed, earlier destination spares were modified while metadata/mirror
  stayed on the original mapping. If `native_commit`
  (`llama_context_paged_kv_set_sequence`) failed after all copies, every
  destination was modified while metadata/refcounts/mirror were unchanged.
- Sources are read-only under copy/COW rules and stayed unchanged. Paged-KV
  metadata/refcount/mirror rollback was already transactionally staged; D08
  was specifically missing destination-byte preservation.

B3 expert group atomicity was unrelated and did not solve this; B1/B2/B3
contracts are preserved.

## 2. Implementation

### 2.1 Transaction and pre-image staging

- Added `CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1` (root
  re-export); native series unchanged **16 patches / 30 changed files**,
  manifest SHA-256
  `68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`.
- Added `GpuOperationSafetyState::FailedRolledBack` to the existing
  `#[non_exhaustive]` safety enum; `GpuPagedKvCopyState` and all public method
  signatures/layouts remain unchanged.
- Implemented `PagedKvPreimages` / `PagedKvPreimage`:
  - validate destination blocks are device-local, same runtime/device;
  - allocate fresh runtime-owned device-local backup K/V buffers per
    destination;
  - copy exact destination K/V byte ranges into backups on the supplied stream
    and wait each transfer with targeted waits before any destination write.
  - All allocation/submission/validation failures before destination commit
    release backups/leases cleanly (or fail closed if completion of a backup
    copy cannot be proven). No host staging is introduced
    (`host_staging_bytes = 0`).
- `submit_paged_kv_block_copy` now acquires one operation lease plus source
  read/destination write leases, stages pre-images, submits K/V commit
  transfers, and returns an operation owning the pre-images. `prepare_cow_write_transaction`
  acquires leases/retentions for the complete plan, stages pre-images for all
  destinations, tracks per-copy dirty K/V ranges, commits payload copies, then
  commits native metadata and Rust mirror only after all copies succeed.
- Added restore helper `restore_paged_kv_preimages`: restores only dirty K/V
  ranges from backups (using the caller stream for COW, runtime default stream
  after quiescence for direct-operation failures), proving each restore
  transfer completed.
- Direct operation failure handling (`GpuPagedKvCopyOperation`):
  - `handle_commit_failure_with` first waits both commit transfers to prove
    quiescence; if proven, restores all dirty ranges and calls
    `mark_failed_restored` (state `Failed`, safety `FailedRolledBack`,
    recovery `None`, leases/pre-images released, no process latch).
  - If quiescence or restoration is not proven, calls `mark_failed`
    fail-closed (quarantine leases, latch process, retain/leak
    pre-images/fence/leases via `FailedRetained`/`ProcessRestart`).
  - `query`/`wait`/`wait_timeout`/`transfer_reports`/`Drop` all route failures
    through this handler; `Drop` leaks retained state only for unproven
    fail-closed failures and cleans up for completed or rolled-back states.
- COW failure handling:
  - commit submission failures proven quiescent restore dirty ranges and
    return the original error with original metadata/mirror/refcounts;
  - commit completion failures with unproven quiescence fail closed directly;
  - metadata commit failures restore all destination ranges, returning the
    original metadata error only when restoration is proven, otherwise fail
    closed with `Internal` and latched/quarantined retained resources.
- Runtime `d2d_bytes` stats include pre-image staging copies (and restores on
  failure); `bytes_copied`/`copied_blocks` remain payload copy accounting.
  Successful direct copy and single-copy COW runtime D2D delta is now
  `2 * payload` (pre-image + commit). Temporary device memory overhead is one
  destination K/V pre-image set while an operation/transaction is active.

### 2.2 Tests added/updated (unrun)

- `crates/forge-core/src/gpu/paged_kv.rs` child test
  `restored_copy_failure_releases_resources_without_quarantine`: asserts
  `FailedRolledBack`, `None` recovery, zero retained leases/transfers, no
  process latch; existing fail-closed test remains for `FailedRetained`.
- `crates/forge-core/tests/gpu_paged_kv_cpu_contract.rs` and
  `crates/forge-core/tests/public_api_contract.rs`: additive contract
  constant and safety-state distinction.
- `crates/forge-core/tests/cuda_paged_kv_ownership_real.rs`:
  - updated success assertions to `2 * payload` D2D delta for direct copy and
    COW;
  - added ignored RTX test `native_cuda_paged_kv_byte_transaction_restores_destinations`:
    sentinel-filled destination blocks, second destination V view read-only to
    fail V after K submission; two-destination COW failure restores dirty
    destination K/V exactly, preserves sequence generation/mapping/refcounts,
    source bytes, and Healthy session; direct copy to same destination
    restores K exactly and leaves V untouched; cleanup asserts zero owned
    bytes/operations.

### 2.3 Commits

- `ddc1379` feat(paged-kv): make copy and COW destination bytes transactional
- `f857e85` test(paged-kv): cover transactional copy byte restoration contract
- docs/evidence commit recorded in `git log` (this file/contract updates)

## 3. Boundaries / non-goals

- No RAMforge/Studio edits, no model-specific behavior, no native patch/ABI
  change, no pin/manifest hash change.
- No generic transfer API changes/cancellation/host staging; existing
  `store_layer`/`attn_layer` and B1/B2/B3 contracts untouched.
- D08 is resolved for provider `copy_block` and `cow_prepare_write` (standalone
  and model-level) only; raw FFI calls and arbitrary block batches outside
  these APIs are not covered. No claim beyond source/contract until hardware
  validation runs.

## 4. Deferred validation commands (NOT RUN)

Run from a fresh worktree of the published commit against a clean native tree;
do not run GPU workloads while the user's game occupies the GPU.

```sh
# Formatting/diff checks only (already run on touched Rust files: rustfmt)
rustfmt --edition 2021 --check \
  crates/forge-core/src/gpu/paged_kv.rs \
  crates/forge-core/src/gpu/safety.rs \
  crates/forge-core/src/lib.rs \
  crates/forge-core/tests/gpu_paged_kv_cpu_contract.rs \
  crates/forge-core/tests/public_api_contract.rs \
  crates/forge-core/tests/cuda_paged_kv_ownership_real.rs

# CPU compile/lint/contract/unit tests (native tree currently 16-patch series)
cargo check --workspace --all-targets --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test -p forge-core --lib --locked
cargo test -p forge-core --test gpu_paged_kv_cpu_contract --locked
cargo test -p forge-core --test public_api_contract --locked
cargo test --workspace --locked

# Native manifest/provenance verification (deferred; no native changes here)
python3 scripts/native_patches.py hash-check
sh scripts/check-docs.sh
sh scripts/check-fixtures.sh

# CUDA native rebuild + RTX 3050 byte-transaction validation (GPU required)
sh scripts/setup-native-cuda.sh
export FORGE_LLAMA_BUILD_DIR=build-cuda
cargo test -p forge-core --test cuda_paged_kv_ownership_real --locked -- \
  --ignored --nocapture --test-threads=1 \
  native_cuda_paged_kv_byte_transaction_restores_destinations
cargo test -p forge-core --test cuda_paged_kv_ownership_real --locked -- \
  --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_paged_kv_real --locked -- \
  --ignored --nocapture --test-threads=1
```

Deferred failure-injection requirements on hardware (not run):

1. Force asynchronous K/V copy failure after destination mutation (device
   error/forced quarantine or test fault hook) and verify operation transitions
   to `FailedRetained`/`ProcessRestart` without claiming byte restoration.
2. Force restoration copy failure after a successful dirty-range write and
   verify fail-closed latch, retained leases/pre-images and no metadata mirror
   commit.
3. Drop a direct copy operation while pending with both completion success and
   forced failure; verify restore/proven `FailedRolledBack` vs fail-closed
   retention.
4. Fault metadata commit failure after COW copies complete and verify all
   destination bytes return to sentinel values and sequence generation/refcounts
   remain unchanged.
5. Verify read-only/same-underlying destination validation remains pre-mutation
   and `host_staging_bytes` remains zero on all paths.

## 5. Unresolved risks / limitations

- **No compilation/tests:** Rust borrow/type correctness of the `RefCell` copy
  operation state machine, pre-image helper ownership, tests and updated
  assertions is unverified; `cargo check`/Clippy and native replay/build must
  run first.
- **CUDA failure semantics:** actual asynchronous copy failure/device loss can
  make quiescence/restore unprovable; implementation latches fail-closed and
  retains/leaks state rather than claiming rollback. No hardware
  failure-injection evidence exists yet.
- **Performance/memory:** pre-image staging adds one destination-sized
  device-memory allocation set per active transaction and D2D copy traffic
  (2× payload on successful direct copy/single COW, more on multi-destination
  COW and restore). Timings/peak-memory impact are unmeasured; callers must
  budget temporary device headroom.
- **Stream visibility:** restore on the runtime default stream for direct
  operation failures relies on completed-transfer visibility after targeted
  waits; validate on RTX 3050. COW uses the caller stream throughout.
- **Read-only destination failure injection:** the new RTX regression uses
  read-only V views (D10-known acceptance) to force V submission failure; if
  backend behavior changes to reject registration of read-only views, fault
  injection must use a controlled runtime fault hook instead.
- **Scope:** D08 applies to provider copy/COW operations only; raw native/FFI
  writes and arbitrary direct writes remain outside this byte transaction.
- **Adoption:** RAMforge remains on its older provider pin and must adopt this
  revision and validate on hardware separately. Manual validation **NOT
  TESTED**.
