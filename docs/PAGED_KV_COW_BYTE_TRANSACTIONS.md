# Transactional paged-KV copy and COW destination bytes (FC-PAGED-KV-D08)

**Status:** **validated on CPU, CUDA and RTX 3050 (2026-12-31)**; D08
destination-byte staging/restoration and fail-closed paths passed the full
validation campaign (`cuda_paged_kv_ownership_real` **6/0**, including
`native_cuda_paged_kv_byte_transaction_restores_destinations`; CPU/CUDA
workspace **589/0/90** each). Manual validation **NOT TESTED**; no performance
claim. The publication-time status below is retained as history.
**Campaign:** `FC-PAGED-KV-D08` (forgeCORE issue
[#24](https://github.com/NeonMC23/forgeCORE/issues/24)).  
**Public baseline:** `5dc46bfb8b175473baa30bfc55b1bc06509863af`
(FC-PAGED-KV-B3 ownership clarification).  
**Branch:** `campaign/paged-kv-cow-byte-transaction`.  
**Native provenance:** unchanged — upstream `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5`, **16 patches / 30 changed
files**, manifest SHA-256
`68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`.
**Evidence:** [`evidence/FC_PAGED_KV_D08_2026-12-28/README.md`](evidence/FC_PAGED_KV_D08_2026-12-28/README.md).
**Full validation (2026-12-31):**
[`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

**D09 update (2026-12-31):** pre-image scratch buffers are now leased from a
bounded per-session reusable pool instead of being freshly allocated for every
transaction; see
[`PAGED_KV_TRANSACTIONAL_SCRATCH.md`](PAGED_KV_TRANSACTIONAL_SCRATCH.md).
All D08 destination-byte, restore, dirty-range, synchronization and fail-closed
guarantees described below are unchanged. D10 pressure-aware reclaim/retry of
idle D09 scratch buffers is documented in
[`PAGED_KV_PRESSURE_RECLAMATION.md`](PAGED_KV_PRESSURE_RECLAMATION.md); it
occurs only before staging commits and never weakens these guarantees.

## 1. Investigation result

The D08 limitation was real and concrete in the Rust provider's R12.0 paged-KV
copy/COW paths:

- `GpuPagedKv::copy_block` / `Context::gpu_paged_kv_copy_block` call
  `submit_paged_kv_block_copy`, which submits K and V device-to-device copies
  directly into the registered destination block. If V submission, validation,
  fence recording or asynchronous completion fails after K was submitted, the
  destination K bytes can already be modified; the destination had no
  pre-operation byte snapshot and no restoration path.
- `GpuPagedKv::cow_prepare_write` / `Context::gpu_paged_kv_cow_prepare_write`
  call `prepare_cow_write_transaction`, which loops over `plan.copies`
  sequentially, completing each copy before starting the next. If copy N
  succeeds and copy N+1 fails (submission or completion), copies already
  completed have modified their spare destination blocks while the original
  sequence mapping is preserved. If `native_commit`
  (`llama_context_paged_kv_set_sequence`) fails after all copies completed, all
  destination bytes are already modified while the sequence metadata/mirror and
  block refcounts remain unchanged. The old code restored metadata only and did
  not claim byte rollback.
- Source blocks are read-only under the existing copy/COW ownership rules
  (shared or immutable source blocks; destinations must be mutable and
  unmapped). Source data was not modified by the gap and remains unchanged.
- Paged-KV metadata/refcount/mirror state was already transactional: plan
  validation is side-effect free, native `set_sequence` validates/stages before
  commit, and Rust `commit_sequence_binding` runs only after native success.
  The missing piece was destination data bytes.

Direct `copy_block` is asynchronous; COW `cow_prepare_write` is synchronous but
spanning multiple K/V transfers and a metadata commit. Both were included in
the fix because both can expose modified destination bytes after a failed
operation. Paged-KV `store_layer`/`attn_layer` and B1 fork/B2/B3 contracts are
not changed.

## 2. Transaction boundary and byte-preservation strategy

The provider implements a reusable byte transaction around existing R12.0
device-to-device transfer primitives; no new native patch or CUDA kernel was
needed. The transaction is bounded to paged-KV block copies/COW:

### 2.1 Preflight and staging (before any destination write)

1. **Validate plan/metadata first** using the existing `validate_copy_blocks` /
   `plan_cow_write` rules (identities, generations, block ownership,
   immutable/unmapped destination, distinct destinations, same runtime and byte
   sizes, sequence generation and committed-token facts). No destination bytes
   or metadata change on validation failure.
2. **Acquire one operation lease covering all source/destination resources and
   shared-read leases on all sources plus exclusive-write leases on all
   destinations** before any transfer is submitted. Lease conflicts fail
   before destination mutation. All leases and registry retentions are retained
   through byte staging, commit and rollback.
3. **Stage device-local pre-image snapshots** (`PagedKvPreimages`): for every
   destination block, lease runtime-owned device-local K/V scratch buffers from
   the bounded D09 session pool (or allocate when no compatible idle buffer is
   available) and copy the destination's exact K and V byte ranges
   (`destination -> backup`) on the caller stream. Each backup copy is verified
   as asynchronous D2D and awaited with a targeted transfer wait; only then is
   the pre-image marked staged. Any allocation, validation or pre-image copy
   failure leaves every destination byte unchanged and releases staged
   backups/leases cleanly; if backup completion itself cannot be proven, the
   transaction enters fail-closed quarantine/retention (below) and never
   recycles its scratch leases.
4. Pre-image staging uses device-local buffers, not host staging:
   `host_staging_bytes` remains 0. `GpuPagedKvCopyObservation.bytes_copied` and
   `GpuPagedKvCowReport.bytes_copied` continue to count payload destination
   writes; R12.0 `d2d_bytes` accounting additionally includes internal
   pre-image staging copies (and restoration copies on failure), which is
   truthful runtime accounting and documented as such.

### 2.2 Commit phase

- **Direct `copy_block`:**
  1. After all pre-images are proven, submit K then V source-to-destination
     D2D transfers on the caller stream and record the completion fence. The
     returned `GpuPagedKvCopyOperation` holds the pre-images, leases and
     transfers until terminal state.
  2. Normal completion (`query`/`wait` observes both transfers completed and
     fence complete) proves destination bytes committed; the operation marks
     `Completed`, drops pre-images and releases leases.
  3. On a detected failure before or during asynchronous completion, the
     operation first attempts to prove both commit transfers quiescent. If
     proven quiescent and pre-images exist, it restores every destination K/V
     range from its pre-image on the runtime default stream and proves every
     restore transfer completed. If restoration is proven, the operation
     records the failure, releases leases/pre-images, marks state `Failed`,
     and exposes `GpuOperationSafetyState::FailedRolledBack` with
     `recovery = None` and zero retentions; the triggering call returns the
     original error and subsequent `transfer_reports` return the failure.
  4. If quiescence or restoration cannot be proven, the operation calls
     `mark_failed` fail-closed: it latches process quarantine, retains
     leases/pre-images/fence (leaked in `Drop`), reports
     `GpuOperationSafetyState::FailedRetained` / `ProcessRestart`, and does not
     claim byte rollback.
- **COW `cow_prepare_write`:**
  1. After all pre-images are proven, copy each source block to its destination
     K/V pair in plan order and prove each pair completed before proceeding.
  2. Only after **all** payload copies complete successfully call the supplied
     native metadata commit callback (`llama_context_paged_kv_set_sequence` for
     model contexts; no-op for standalone), then commit the Rust sequence
     mirror/retentions. On success, drop pre-images/leases and return the
     report.
  3. A commit-submission failure that is proven quiescent restores only the
     destination byte ranges that could have been written so far. Per-copy
     dirty tracking distinguishes K-only (`V` submission failed before writing)
     from K+V; untouched ranges (for example an untouched read-only destination
     V) are not written or restored. Earlier completed copies have both ranges
     marked dirty.
  4. A metadata commit failure after all copies completed restores every
     destination K/V range from its pre-image; if restoration is proven, the
     original metadata error is returned with original bytes and unchanged
     block mappings/refcounts/mirror. If restoration or commit-transfer
     quiescence cannot be proven, the transaction enters explicit fail-closed
     state (latch/quarantine, retained leases/pre-images) and returns
     `GpuError::Internal`; it does not claim restored destination bytes.
  5. A commit transfer that was submitted but whose completion cannot be
     proven (asynchronous failure/timeout) is not followed by a blind restore;
     the operation fails closed because a pending transfer could overwrite a
     restore.

## 3. Public contract

- **Additive** `CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1`
  (re-exported at crate root). Existing
  `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1`,
  `CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION = 1`,
  `CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION = 1`,
  `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`,
  `PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION = 1` and all public method
  signatures/struct layouts remain unchanged.
- **Additive non-exhaustive safety state:**
  `GpuOperationSafetyState::FailedRolledBack` (in the existing
  `#[non_exhaustive]` enum). `GpuPagedKvCopyState` remains
  `Pending/Completed/Failed`; a restored failure is `Failed` with
  `FailedRolledBack` safety, no recovery requirement and zero retained
  leases/transfers; an unproven failure is `Failed` with `FailedRetained`,
  `ProcessRestart` and retained resources.
- `GpuPagedKvCowReport.contract_version` and
  `GpuPagedKvCopyObservation.contract_version` remain
  `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1` for source compatibility; the
  additive byte-transaction constant advertises the new guarantee.
- Native C ABI, patch series/manifest, `forge-sys` bindings and paged-KV
  ownership structs are unchanged. No new native symbol is required.

## 4. Failure semantics summary

| Failure point | Destination bytes | Metadata/mirror/refcounts | Reported state |
|---|---|---|---|
| Validation/plan/lease failure | untouched | unchanged | typed existing error; no operation retained |
| Pre-image allocation or staging submission/validation failure (proven completed) | untouched | unchanged | original error; backups/leases released |
| Pre-image staging completion unproven | untouched (backup only) | unchanged | fail-closed `Internal` + process latch; leases/backups retained |
| Commit submission failure before any write (clean) | untouched | unchanged | original error; resources released |
| Commit submission failure after K or earlier block wrote, commit transfers proven quiescent, restoration proven | exact pre-operation bytes restored (only dirty ranges restored) | unchanged | original error; `FailedRolledBack` for direct op (or clean error for COW) |
| COW metadata commit failure, copies completed, restoration proven | exact pre-operation bytes restored | original mapping/refcounts/Rust mirror unchanged | original metadata error; backups/leases released |
| Commit completion unproven or restoration failed | not claimed | not committed (COW) / unchanged | fail-closed `Internal` + process latch; resources/pre-images retained |
| Direct op `Drop` while pending, completion fails but restoration proven | exact pre-operation bytes restored | unchanged | `Failed` + `FailedRolledBack`; leases released |
| Direct op `Drop` while pending, completion/restoration unproven | not claimed | unchanged | fail-closed latch; `FailedRetained` retained fields leaked |
| Success | new bytes visible after completion proof | COW metadata+mapping committed coherently after all copies | `Completed` / `CowReport` |

Source blocks are only read; all copy/restore operations are D2D on
device-local allocations. `host_staging_bytes` remains zero. No partial write
is ever reported as a successful destination state.

## 5. Ownership implications

- Pre-image buffers are provider runtime-owned device-local `GpuBuffer`s held
  through exclusive D09 scratch leases until completion or proven restoration;
  they may then return to the bounded session scratch cache. They are not
  registered as streaming resources and never enter the sequence block table
  or Rust block map. Fail-closed transactions forget their preimages/leases and
  never recycle them.
- Destination/source metadata clones in `PagedKvPreimages` hold
  `Rc<GpuBuffer>`/resource identities, preserving payload lifetime while the
  transaction is active and while deferred release is pending. Operation and
  read/write leases are acquired before staging and held through commit or
  rollback; on success or proven rollback they are released normally; on
  fail-closed they are quarantined/forgotten and pre-images/fence are leaked
  until process exit, consistent with R15 fail-closed ownership.
- COW sequence retentions built by `plan_cow_write` are only moved into the
  sequence mirror on success; on failure they are dropped (refcounts unchanged)
  while destination block bytes are restored if proven.
- Exact-generation identity, block immutability/mapped checks, native model
  sequence coherence (B2), populated fork (B1) and expert group atomicity (B3)
  are untouched. Model-level `gpu_paged_kv_copy_block` and
  `gpu_paged_kv_cow_prepare_write` automatically use the same transaction and
  rollback before returning errors.
- **Context copy teardown (FC-CONTEXT-RETIREMENT, 2026-12-31):** the operation
  returned by `Context::gpu_paged_kv_copy_block` remains caller-owned and
  unassociated (`retirement: None`); it retains its own transfers/fence,
  operation/read/write leases over registered-view payloads and keepalive, and
  pre-image scratch leases. Dropping Context only drops Context-local store
  references; it cannot destroy operation-retained pre-images/views or report
  operation completion. Both Context/queue teardown orders and failed-retained
  operation behavior are covered in
  [`evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md`](evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md).

## 6. Tests added (unrun)

- `crates/forge-core/src/gpu/paged_kv.rs` unit test
  `restored_copy_failure_releases_resources_without_quarantine` (child
  process): verifies `FailedRolledBack` safety state, `None` recovery, zero
  retained leases/transfers and no process latch for proven restoration.
  Existing `failed_copy_operation_quarantines_once_and_guards_reports` keeps
  covering fail-closed `FailedRetained` behavior.
- `crates/forge-core/tests/gpu_paged_kv_cpu_contract.rs` and
  `public_api_contract.rs`: additive contract constant and
  `FailedRolledBack != FailedRetained` assertions.
- `crates/forge-core/tests/cuda_paged_kv_ownership_real.rs` ignored RTX 3050
  test `native_cuda_paged_kv_byte_transaction_restores_destinations`:
  - registers source blocks and two sentinel-filled destination blocks, with
    the second destination's V view read-only so V submission fails after K was
    submitted/written;
  - runs a two-destination COW transaction and asserts the first destination
    K/V and second destination K are restored exactly, V is untouched, original
    sequence generation/mapping/refcounts stay unchanged, source bytes stay
    unchanged, and session health stays Healthy;
  - runs a direct `copy_block` to the same destination and verifies K is
    restored, V untouched, metadata unchanged, and session healthy;
  - checks zero remaining owned bytes/operations after cleanup.
- Existing successful direct-copy/COW RTX tests updated to expect runtime
  `d2d_bytes` to include both pre-image staging and payload commit copies
  (`2 * payload bytes` on success).

## 7. Validation and unresolved risks

- **Executed 2026-12-31:** CPU/CUDA workspace check/tests (**589/0/90** each),
  native 16-patch replay/build, and RTX 3050
  `native_cuda_paged_kv_byte_transaction_restores_destinations` passed. Manual
  validation remains **NOT TESTED**; benchmarks and arbitrary CUDA driver fault
  injection are not claimed. Publication-time deferred commands are recorded in
  the evidence report and full validation record.
- **Compile/type risk:** the new `PagedKvPreimages`/RefCell-based copy
  operation state machine, helper ownership transfers, and new tests are
  uncompiled; `cargo check`/Clippy and the native Docker/RTX suites must run
  before relying on them.
- **Hardware failure-injection coverage:** the new RTX test deterministically
  induces V submission failure via a read-only V destination view; actual
  asynchronous CUDA copy failure, device-loss, mid-transfer fault and
  restoration-failure injection remain untested. Deferred validation should
  add a controlled fault/force-quarantine test for `restore` failure and
  `Drop` while pending.
- **Performance/memory cost:** every direct copy/COW pre-images destination
  K/V bytes on device (temporary 1× destination byte overhead; successful D2D
  traffic includes extra pre-image copies). Timings and peak memory impact are
  unmeasured; callers with large COW destination sets need admission headroom.
  This is a deliberate correctness trade-off; no host staging is used.
- **CUDA semantics:** restore uses the runtime default stream for direct
  operation failures (after commit transfer quiescence is proven) and the
  caller stream for COW; cross-stream ordering assumptions rely on the
  runtime's completed-transfer visibility semantics and must be validated on
  hardware.
- **Raw FFI/other paths:** direct `store_layer`/`attn_layer` writes and raw
  native paged-KV calls are outside this byte transaction; B2 coherence guards
  and existing ownership contracts still apply. D08 is resolved for the
  provider `copy_block` and `cow_prepare_write` APIs only; no arbitrary
  block-copy batch API is added.
- **Adoption:** RAMforge has not adopted this provider revision; no RAMforge
  or Studio edits were made. Validation and adoption remain separate.

## 8. Deferred validation commands

See
[`evidence/FC_PAGED_KV_D08_2026-12-28/README.md`](evidence/FC_PAGED_KV_D08_2026-12-28/README.md)
for exact commands (formatting, CPU unit/contract tests, native replay/build,
CUDA rebuild, ignored RTX byte-restoration test, failure-injection
requirements and scripts to run only when authorized).
