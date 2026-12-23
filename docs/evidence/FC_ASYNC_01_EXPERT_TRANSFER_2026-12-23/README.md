# FC-ASYNC-01 — asynchronous expert-transfer job primitive

**Campaign:** FC-ASYNC-01 (forgeCORE-only additive provider primitive on local
FC-N15 branch).
**Date:** 2026-12-23.
**Starting point:** `campaign/fc-n15-expert-lifecycle` HEAD
`b49fbaa7d4846073275052f5190a23606fd7147b`; public `main`
`a0a826abae9d2b7d087082cbdada5a8239b689ff`; upstream pin
`517de4be6d22b2a9d6612a384d8d4520ba519cd5` (`b13531`, 14 patches / 30 files,
manifest SHA-256 `c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c`).
**Branch:** `campaign/fc-async-01-expert-transfer`.
**Status:** local implementation and validation complete; **not pushed/published**;
no public issue, Project, RAMforge or Studio state was modified.
**Manual validation:** **NOT TESTED**.

Implementation commit: `7d3aef658b7436ebe59909a9f865e6a6e63571ce` (evidence added in the following
commit). This record distinguishes source/implementation facts, compilation,
deterministic CPU tests, RTX 3050 execution and limits; it does not claim a
pipeline, overlap, performance or production capability.

## 1. Scope implemented

- New additive module `crates/forge-core/src/gpu/expert_transfer.rs` with root
  exports: `GPU_EXPERT_TRANSFER_CONTRACT_VERSION = 1`,
  `MAX_EXPERT_TRANSFER_HISTORY = 64`, `GpuExpertTransferJob`,
  `GpuExpertTransferJobId`, `GpuExpertTransferState`,
  `GpuExpertTransferSnapshot`, `GpuExpertTransferCapabilities`,
  `GpuExpertTransferStats`; `GpuRuntime::{submit_expert_transfer,
  expert_transfer_capabilities, expert_transfer_stats,
  expert_transfer_history, expert_transfer_record, transfer_accounting,
  runtime_epoch}` and `GpuTransferAccounting`.
- Initial scope: owned runtime-minted `HostPinned` source → owned writable
  `DeviceLocal` destination H2D on one runtime/device/owner thread. Explicitly
  rejected: borrowed `GpuExternalHostBuffer` sources, external registrations,
  views, pageable sources, D2H/D2D/H2H job variants, raw caller streams/events,
  active-operation/lease/binding conflicts, in-flight cancellation support.
- Lifecycle: pre-submission validation with no job side effects; explicit
  native handle retention (`fgpu_buffer_retain` / reference-counted drop) plus
  source-read/destination-write native operation refs; provider-owned transfer
  stream and completion fence; submission returns `Pending`; targeted
  `query`/`wait`/`wait_timeout`; completion requires native transfer report
  plus completion-fence proof; retentions released exactly once; terminal
  snapshots stable/idempotent; failed-retained leaks ownership and latches
  process safety; pending Drop waits, failed Drop leaks fail-closed.
- Identity/epoch: unique runtime incarnation epoch, monotonic job id,
  job generation; history lookup rejects foreign epoch (`InvalidArgument`) and
  mismatched generation (`StaleGeneration`); repeated terminal observation
  does not double-release/account.
- Cancellation/timeout: pending `cancel` returns `CancellationUnsupported`
  without state/resource change; timeout returns `NotReady` and leaves pending;
  completed/failed cancel is terminal/idempotent.
- Shutdown/drain: runtime shutdown refuses `Busy` while any job is unresolved;
  `safety_observation().can_shutdown` follows the gate; clean drain after
  completion permits shutdown; failed/quarantined job remains unresolved and
  shutdown stays refused. Legacy raw `GpuTransfer` auto-drain shutdown behavior
  is preserved unchanged.
- Bounded history: Rust terminal metadata history capped at 64 entries with
  oldest eviction and `history_evictions`; native operation metadata is released
  and pruned on completion, with a 4096-record hard cap; failed/quarantined
  operation records remain retained.
- Completion-time accounting: job submitted/completed/failed/unknown byte
  accounting and `GpuRuntime::transfer_accounting` native counters promoted only
  on proof; existing `GpuRuntimeStats.transfer_*` remain documented legacy
  request counters. Dense async, expert async, paged async and synchronous
  paged store/attention consumption/read/write counters promote on proven
  completion/synchronize only; weighted per-block paged I/O is attached to the
  retained operation lease.
- F07 hardening: Context CUDA event APIs validate event active state, runtime
  epoch and CUDA device ordinal against the context before native interop.

## 2. Requirement / finding coverage

| Requirement / finding | Implementation | Evidence class / test |
|---|---|---|
| Additive versioned contract; preserve existing API/ABI/versions | New module/types/constant; existing APIs/contract versions/layouts unchanged; `forge-staging` GPU runtime C ABI additions only; llama series/manifest unchanged | Source + compilation + CPU/CUDA regressions; `native_patches.py` / pin checks |
| F01 pending source/destination ownership | Owned pinned source only; borrowed host rejected; native handle retain/refcount + operation refs; mutation/release/binding/conflict rejection; deferred caller drop | Deterministic validation/retention unit + RTX lifecycle/deferred-release tests |
| F02 job identity/epoch | Runtime epoch + job id/generation; stale/foreign rejection; stable terminal records | Synthetic identity/history unit + RTX record lookup tests |
| F03 cancellation request semantics | Pending unsupported non-destructive; terminal idempotent; no false `Cancelled` | Synthetic lifecycle unit + RTX pending cancel test |
| F04 completion-time accounting | Job/runtime byte accounting; dense/expert/paged completion-time consumption/IO; failed zero | Weighted completion-IO unit + CPU transfer-accounting test + RTX async/dense/paged tests + failure-injection accounting assertion |
| F05 bounded history | 64-entry Rust metadata ring with eviction; native release/prune + cap; live handle snapshot stable | Synthetic bounded-history unit + CUDA native operation-count pruning unit + RTX history bound test |
| F06 shutdown/drain | Busy guard while unresolved; clean drain after completion; failed drop/latch remains Busy | Synthetic shutdown guard/drain unit + child failure tests + RTX shutdown Busy/clean drain tests |
| F07 event ownership/device validation | Context validates event active/epoch/CUDA ordinal before native record/wait/fence | CPU truthful-Unsupported contract + RTX mismatch/foreign-runtime event test with healthy context check |
| Contract/version validation; validation no side effects | Public validation order before retention/submit; capabilities/version exported | CPU validation unit + RTX validation/borrowed-host/ranges/conflicts test |
| Success/failure lifecycle, timeout, cancel unsupported, stale/duplicate/foreign handles | State machine + cached terminal snapshot/error | Synthetic unit + child synthetic failure + RTX lifecycle/failure tests |
| Device/generation mismatch, exactly-once accounting, deferred release, cleanup/quarantine | Exact resource ids/gens in snapshots/report validation; process latch + leak fail-closed; native cleanup on proven completion | RTX lifecycle/deferred release; forced-quarantine child test; native/memory counters |
| Native failure injection | Internal existing `fgpu_test_force_device_quarantine` seam in child process after job submit; post-submit poll failure/retention/process latch/shutdown refusal | RTX 3050 child test (`cuda_expert_transfer_failure_injection...`) |
| Existing regressions | R12/R13/R14/R15 CPU/CUDA suites unchanged/passing | Workspace CPU tests + targeted RTX suites |

## 3. Validation executed (2026-12-23)

Environment: Ubuntu Linux, x86_64; RTX 3050 Laptop GPU (4096 MiB advertised,
3790 MiB CUDA-visible), compute capability 8.6, NVIDIA driver 620.85.02;
CPU native build at `/var/tmp/forge-n22/native/build-clean`, CUDA native build at
`/var/tmp/forge-n22/native/build-cuda`; upstream pin `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5`; Rust 1.100.1 (rapid/rustfmt
1.11.0/clippy 0.1.100) and MSRV Rust 1.88.0.

### Source / compilation / deterministic CPU

- Strict `cargo fmt --all -- --check`: pass (`logs/fmt_check.log`).
- Strict CPU Clippy `-D warnings` for `forge-core` + `forge-staging` tests:
  pass (`logs/clippy_cpu_strict.log`).
- Strict CUDA-build Clippy `-D warnings`: pass (`logs/clippy_cuda_strict.log`).
- `cargo doc --workspace --no-deps` with `RUSTDOCFLAGS="-D warnings"`: pass
  (`logs/rustdoc.log`).
- Workspace CPU tests (`cargo test --workspace --offline --locked`, CPU build,
  Rust 1.100.1): **562 passed / 0 failed / 84 ignored** top-level tests
  (646 total tests; `logs/workspace_cpu.log`). New deterministic coverage:
  5 `gpu::expert_transfer::tests` synthetic/child tests (+2 CUDA-ignored unit
  tests), weighted completion-I/O unit test, and CPU transfer-accounting
  contract test.
- MSRV Rust 1.88.0 workspace tests: pass
  (`logs/workspace_cpu_msrv.log`); workspace check also passed.
- Documentation links (`676` relative links, `144` files, 0 missing) and fixture
  hashes: pass (`logs/check_docs.log`, `logs/check_fixtures.log`).

### RTX 3050 hardware execution (CUDA build)

Targeted suites run with `--ignored --nocapture --test-threads=1`; **38 tests
passed, 0 failed**:

- `logs/hw_cuda_targeted_broad.log` (24): `cuda_async_real` 3/3 (updated
  dense/expert/paged completion-time assertions + Context event ownership
  mismatch rejection), `cuda_expert_transfer_real` 2/2 (H2D lifecycle,
  accounting, retention, validation, fence ordering, shutdown, deferred release,
  bounded history), `cuda_deferred_release_real` 2/2,
  `cuda_dense_streaming_real` 2/2, `cuda_expert_demand_streaming_real` 5/5,
  `cuda_expert_streaming_real` 7/7, `cuda_paged_kv_ownership_real` 3/3.
- `logs/hw_cuda_expert_transfer_real.log`: standalone rerun of the 2 new job
  contract tests, 2/2.
- `logs/hw_cuda_foundation_cuda.log`: `gpu_foundation_cuda` 7/7 (including
  legacy pending-transfer shutdown auto-drain preserved).
- `logs/hw_cuda_paged_kv_real_skip_model_env.log`: 5/5 applicable paged-KV
  tests (including updated synchronous store/attention completion-time
  accounting); `native_cuda_model_paged_kv_qwen25_real_prefill_decode_append`
  was filtered out because `FORGE_PAGED_KV_MODEL` was not provided (not a new
  test and no claim made for that external-model path).
- `logs/hw_cuda_expert_transfer_unit_ignored.log`: 2/2 CUDA unit tests —
  forced-device-quarantine failure injection/process latch/shutdown refusal
  (child) and native operation metadata pruning.

### Native manifest/series verification

- `logs/verify_native_pin.log` and `logs/verify_series.log`: 14 patches / 30
  changed files apply cleanly to `b13531`
  `517de4be6d22b2a9d6612a384d8d4520ba519cd5` and reproduce the applied tree;
  `logs/hash_check.log`: 14 patch hashes verified;
  `logs/native_build_tree_hashes.log`: all 30 applied build-tree files match
  manifest hashes. The pinned llama.cpp series was not modified; native GPU
  runtime changes are within `forge-staging/native/gpu_runtime.{h,cpp}`.

## 4. Limits, untested behavior and non-claims

- **No unresolved failing checks** in the executed CPU/CUDA scope above.
- **Not implemented / out of scope:** RAMforge adapter/policy integration,
  Hub/public status updates, scheduler/prefetch/backpressure/cache policy,
  publication/binding automation, D2H/D2D/H2H jobs, borrowed-host sources,
  device views, cross-device/peer transfers, and legacy staging integration.
- **Not proven:** live in-flight cancellation (explicitly unsupported),
  hardware device-loss/reset/recovery, CUDA-error injection at every native
  call, failed free/destroy injection, populated model paged-KV fork, generic
  `Context::memory()` surgery with GPU paged-KV, cross-thread group atomicity
  (B1/B2/B3/COW exclusions remain).
- **Failure injection scope:** deterministic child tests cover synthetic
  failure retention/latch and real RTX post-submission forced device quarantine
  (`fgpu_test_force_device_quarantine`). This is test-seam injection, not a
  hardware device-loss/fault-injection matrix; process restart remains the
  terminal recovery boundary.
- **Manual validation:** **NOT TESTED**. No real-model/pipeline/overlap or
  performance claim is made. Readiness verdicts for async contract
  implementation, pipeline, overlap and production remain **No-Go**.

## 5. Log index

All logs are under `logs/`:

- `fmt_check.log`, `clippy_cpu_strict.log`, `clippy_cuda_strict.log`,
  `rustdoc.log`, `check_docs.log`, `check_fixtures.log`
- `workspace_cpu.log`, `workspace_cpu_msrv.log`
- `hw_cuda_targeted_broad.log`, `hw_cuda_expert_transfer_real.log`,
  `hw_cuda_foundation_cuda.log`, `hw_cuda_paged_kv_real_skip_model_env.log`,
  `hw_cuda_expert_transfer_unit_ignored.log`
- `verify_native_pin.log`, `verify_series.log`, `hash_check.log`,
  `native_build_tree_hashes.log`
