# FC-PAGED-KV-COMPILE-25 — B2 Mirror-Integrity Compile Correction

> **Post-publication validation addendum (2026-12-31):** this dated
> publication-time record is preserved as history. Full CPU/CUDA/RTX 3050
> validation is recorded in
> [`../FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](../FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md);
> that campaign supersedes the deferred/unexecuted validation status below and
> includes focused defect corrections `6fe9a7d`, `dc56d64` and `2b8a296`.

**Date:** 2026-12-31
**Repository:** forgeCORE (`NeonMC23/forgeCORE`), issue
[#25](https://github.com/NeonMC23/forgeCORE/issues/25)
**Baseline public `main`:**
`5e805850d0e1eed7a5d6023e69f474b028791665` (FC-PAGED-KV-D08)
**Branch:** `fix/fc25-paged-kv-compile` (follow-up validation on published
`fix/issue-25-paged-kv-compile`)
**Status:** B2 compile correction (`ba4c740`) and follow-up all-target compile
fixes (`954bbb6`) committed; **CPU check, Clippy, focused unit/contract tests,
library tests and full workspace tests PASSED** in the follow-up campaign
(section 7). **GPU/CUDA hardware validation remains deferred / NOT TESTED**;
RAMforge adoption is separate.

## 1. Reported failure

RAMforge integration at its `26a4970` baseline, which pins forgeCORE
`5e805850d0e1eed7a5d6023e69f474b028791665`, reported five Rust diagnostics
while compiling the `forge-core` library in
`crates/forge-core/src/context/gpu_paged_kv.rs`:

| Diagnostic | Site | Cause |
|---|---|---|
| `E0521` (1) | `validate_sequence_mirror` → `map_paged_status(operation, other)` | `validate_sequence_mirror` accepts `operation: &str`, but `map_paged_status` required `operation: &'static str`. `GpuError` owns formatted `String` messages and does not retain the label. |
| `E0502` (4) | `mirror_integrity` initial registered-block and active-sequence mismatch calls (two field reads in each of two `format!` calls) | `record_mirror_issue(&mut observation, format!(... observation.field ...))` creates a mutable borrow of `observation` in the first argument while later arguments read fields from `observation`. |

The four `E0502` diagnostics are two source sites with two conflicting field
reads each. The reported RAMforge-side macro hygiene issue in
`inference_service.rs::clear_kv_or_fail!` is outside forgeCORE and was fixed
in RAMforge commit `ef5fb7a`; it is not part of this correction.

## 2. Root-cause assessment

All five diagnostics are compile-time Rust API/borrow defects in the B2
mirror-integrity code introduced by FC-PAGED-KV-B2 commit `4dd5bbf`:

1. **Over-constrained helper API:** `map_paged_status` had existed since the
   R12.4 provider work with a `&'static str` operation label. B2 added
   `validate_sequence_mirror(operation: &str)` and forwarded that borrowed
   label without relaxing the helper. The narrow lifetime was never required
   because every returned `GpuError` formats the label into an owned string.
2. **Borrow overlap in argument evaluation:** the new initial-count mismatch
   checks passed `&mut observation` while also reading fields of `observation`
   in the same `format!` argument list. The runtime logic is single-threaded
   and has no aliasing state-machine defect; Rust correctly rejects the
   simultaneous mutable and immutable borrow at the call site.

The five diagnostics do **not** reveal an ownership, generation, lease,
transaction-state or API-contract defect in the B1 populated fork, B2
mutation-integrity policy, B3 expert-group atomicity or D08 byte-transaction
state machine. They share a single process cause: B2 source and its newly
added mirror-integrity branches were published without compilation validation.
No broader D08 copy/COW state machine or rollback logic required change.

## 3. Correction

Committed in `ba4c7403df5d587a8bbe824b0f4ecff9b93cf08f`:

- Relax `map_paged_status(operation: &'static str, ...)` to
  `map_paged_status(operation: &str, ...)`. All existing static callers remain
  valid, and borrowed operation labels from B2 validation now compile. Error
  kind, message wording and status mapping are unchanged.
- Move the initial count-mismatch checks into private helper
  `record_mirror_count_mismatches(&mut GpuPagedKvMirrorIntegrityObservation)`.
  The helper copies the registered-block and active-sequence count pairs into
  locals before the mutable `record_mirror_issue` call, preserving the exact
  detail strings, first-detail-wins behavior and `Inconsistent` verdict.
- Add unit tests in `context/gpu_paged_kv.rs` (unrun):
  - `paged_status_accepts_non_static_operation_labels` passes a runtime-built
    `&str` label through `map_paged_status` and checks the `Busy` error text.
  - `mirror_count_mismatches_record_registered_block_detail` and
    `mirror_count_mismatches_record_active_sequence_detail` exercise both
    initial-count mismatch paths and assert the unchanged details/verdict.
  - `mirror_count_matches_leave_observation_coherent` verifies matching counts
    leave coherence and detail untouched.

## 4. Contract and ownership preservation

- **No public API or type layout changes:** no public signatures, constants,
  structs or enum variants changed. The two modified helpers are private.
- **Contract versions unchanged:** B1/B2/B3/D08 contract versions remain `1`,
  including `PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION = 1` and
  `CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1`.
- **B1/B2/B3 preserved:** populated fork transactions, provider-owned mutation
  integrity and mirror coherence, and native expert-group atomicity are
  untouched; the correction only restores compile validity and existing
  observation behavior for the B2 mirror checks.
- **D08 preserved:** destination-byte pre-images, dirty-range tracking,
  operation/read/write leases, generation/resource retention, proven
  rollback (`FailedRolledBack`) versus unproven recovery
  (`FailedRetained`/`ProcessRestart`), quarantine/fail-closed behavior and
  asynchronous copy/COW completion handling are untouched. This change makes
  no new rollback or recovery claim.
- **Native provenance preserved:** upstream `b13531`
  `517de4be6d22b2a9d6612a384d8d4520ba519cd5`, 16 patches / 30 changed files,
  manifest SHA-256
  `68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`.
  No native patch, manifest, C ABI or `forge-sys` change.
- **Consumer boundary preserved:** RAMforge and Studio were not modified by
  this forgeCORE correction. RAMforge must pin and validate a published
  revision separately; this report does not claim integration is unblocked in
  practice until authorized compilation/tests confirm it.

## 5. Validation classification

**Executed (static hygiene only):**

```sh
rustfmt --edition 2021 --check crates/forge-core/src/context/gpu_paged_kv.rs
git diff --check
```

**NOT EXECUTED (deferred):** compilation, native patch replay/build, ABI
probes, unit/contract/integration tests, Clippy, benchmarks, verification
scripts, hardware/GPU workloads and consumer validation. No compiler output
exists yet for this revision. Manual validation **NOT TESTED**.

Deferred commands to run only after explicit authorization:

```sh
# Formatting checks
rustfmt --edition 2021 --check \
  crates/forge-core/src/context/gpu_paged_kv.rs

# ForgeCORE compile/lint/contract/unit validation
cargo check --workspace --all-targets --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test -p forge-core --lib --locked context::gpu_paged_kv::tests
cargo test -p forge-core --test public_api_contract --locked
cargo test --workspace --locked

# Existing native/GPU suites remain relevant to the untouched B1/B2/B3/D08 paths
# (run only when authorized against an appropriate native tree/device)
cargo test -p forge-core --test cuda_paged_kv_ownership_real --locked -- \
  --ignored --nocapture --test-threads=1
```

For RAMforge handoff confirmation, a separate adoption change must update its
forgeCORE pin/lock/docs and run its authorized compile/check/tests and
validation campaigns. Those actions are outside this repository and were not
performed here.

## 6. Remaining risks and blockers

- **Compilation unproven:** even though the five reported diagnostics are
  addressed by source inspection, the corrected tree has not been compiled.
  `cargo check`/Clippy must confirm there are no follow-on type, borrow or
  lint diagnostics.
- **Tests unrun:** the new unit tests and existing contract/GPU suites have not
  been executed; runtime mirror-integrity behavior is not validated by this
  campaign.
- **Consumer integration:** RAMforge remains pinned/validated against the
  reported failing revision until a separate consumer adoption and authorized
  validation occur. Issue #25 remains a coordination handoff pending that
  confirmation.
- **D08 deferred validation:** the previously documented D08 compilation,
  native replay, hardware failure-injection and performance/memory risks are
  unchanged and still unverified.

## 7. Executed CPU validation and all-target compile follow-up (2026-12-31)

Sections 1–6 preserve the original source-only publication record. This
addendum records the subsequent authorized CPU validation and the additional
all-target compile corrections found after `ba4c740`:

- Baseline `cargo check --workspace --all-targets --offline --locked` at
  public `5e80585` failed with the five `forge-core` library errors plus three
  test-target errors: `PreparedExpertBindGroup` / `PreparedExpertUnbindGroup`
  lacked `Debug` for `expect_err` formatting, and the expert-group test
  asserted nonexistent `GpuError::NotBound(_)` instead of the existing
  `GpuError::InvalidState` mapping.
- Follow-up commit `954bbb6` adds `#[derive(Debug)]` to the crate-private
  staged expert-group types, corrects the unbound-member assertion/input to
  exercise stale generation with resource `181`/generation `2` (resource
  `182`/generation `2` tripped duplicate-ID validation first), and removes
  `.unwrap()` from two ignored ownership-test calls to `Context::synchronize`
  (which returns `()`). No public API, native patch/ABI, safety invariant or
  behavior changed.
- The canonical sibling native tree was not modified; CPU validation used the
  separated temporary 16-patch tree `/var/tmp/ramforge-native-n50-cpu16`
  (manifest `68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`).

Executed on the rebased branch `fix/fc25-paged-kv-compile` (`954bbb6`):

- `cargo check --workspace --all-targets --offline --locked`: **exit 0**.
- `cargo test -p forge-core --lib context::gpu_paged_kv::tests --offline --locked`:
  **4 passed / 0 failed**.
- `cargo test -p forge-core --lib gpu::expert::tests --offline --locked`:
  **14 passed / 0 failed**.
- `cargo test -p forge-core --test gpu_paged_kv_cpu_contract --offline --locked`:
  **3 passed / 0 failed**.
- `cargo test -p forge-core --test public_api_contract --offline --locked`:
  **6 passed / 0 failed**.
- `cargo test -p forge-core --lib --offline --locked`: **215 passed / 0
  failed / 5 ignored** (plus child-process test invocations reported within
  the run).
- `cargo test --workspace --offline --locked`: **576 passed / 0 failed / 90
  ignored across 61 test binaries** (74 result blocks including 13 nested
  child-process runs).
- `cargo clippy --workspace --all-targets --offline --locked`: **exit 0, 0
  errors**, 11 pre-existing warning lines (manual saturating arithmetic, large
  error variants, range loop); none introduced by this follow-up.
- `rustfmt --edition 2021 --config skip_children=true --check` on touched Rust
  files: exit 0; `git diff --check`: exit 0;
  `FORGE_LLAMA_DIR=/var/tmp/ramforge-native-n50-cpu16 sh scripts/verify-native-pin.sh`:
  exit 0; `sh scripts/check-docs.sh`: exit 0 (804 links, 0 missing);
  `sh scripts/check-fixtures.sh`: exit 0.

**Deferred / Not tested:** CUDA/GPU workloads, RTX paged-KV/expert scenarios,
CUDA native rebuild/artifact digest verification, benchmarks, hardware fault
injection and manual validation. ForgeCORE CPU compile/test health is
validated; RAMforge pin adoption and integrated validation are a separate
consumer step.
