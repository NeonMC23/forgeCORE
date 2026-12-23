# FC-ASYNC-02 — Provider assurance of FC-ASYNC-01 async expert-transfer contract

**Campaign:** FC-ASYNC-02 (forgeCORE provider workstream; RAMforge consumer work and Hub coordination recorded in RAMforge evidence and Project #6).
**Date:** 2026-12-23.
**Starting provider state:** branch `campaign/fc-async-01-expert-transfer` at `e6612ef142063308e7fac953b1ca216d7d4a0a3e`; baseline public `main` observed at `a0a826abae9d2b7d087082cbdada5a8239b689ff`; upstream pin `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (`b13531`), 14 patches / 30 files, manifest SHA-256 `c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c`.
**Provider implementation commit:** `6b030494efe47facbb3a296d0cae5112142ba785` (`fix(async-transfer): harden FC-ASYNC-01 lifecycle accounting and docs`). Evidence is committed in the immediately following branch-tip commit; that exact branch-tip commit is the published provider candidate recorded in the RAMforge pin and Hub handoff.
**Provider contract:** `GPU_EXPERT_TRANSFER_CONTRACT_VERSION = 1` (additive; no existing public Rust API, C layout or contract version changed). Native llama.cpp series/pin unchanged; `forge-staging` GPU runtime C ABI changes are additive (`fgpu_buffer_retain`, `fgpu_transfer_release`, `fgpu_runtime_get_transfer_accounting`, `fgpu_runtime_operation_count`, `fgpu_transfer_accounting`) plus internal validation hardening.
**Manual validation:** **NOT TESTED**. **Pipeline/overlap/production readiness:** **NO-GO** (unchanged).

## 1. Independent assurance scope and findings

The review traced `GpuRuntime::submit_expert_transfer` through retention, provider
stream/fence creation, `GpuTransfer`/native operation ownership, completion
observation, timeout/cancel/failure, retained-handle drop, runtime shutdown,
history eviction/identity lookup, accounting promotion, and native operation
pruning/hard caps. The review inspected the R12.0 native runtime changes and
Context event ownership validation as well.

| Finding | Severity / consequence | Resolution and evidence |
|---|---|---|
| **FC-ASYNC-02-F01 — mixed clock domains** | `GpuExpertTransferSnapshot.submitted_ns` used native steady-clock `submit_ns` while `terminal_ns` used Unix wall time; the two timestamps were not comparable. | Snapshot submission time is captured as Unix wall-clock nanoseconds before native submission; fields documented as Unix-epoch nanoseconds. Synthetic and RTX tests assert sanitized Unix timestamp bounds and `terminal_ns >= submitted_ns`. |
| **FC-ASYNC-02-F02 — shutdown guard race** | Unresolved-job guard was incremented only after native submit/fence, so concurrent runtime shutdown could auto-drain an in-progress submission before the guard existed. | Guard is acquired before retention/native submission; clean pre-submit failures abort/decrement it; uncertain/post-submit failures leave it active fail-closed; successful jobs inherit it. Shutdown refusal and clean drain tests pass. |
| **FC-ASYNC-02-F03 — job ID wrap/reuse** | `fetch_add` allocation could wrap to zero/reuse an identity after `u64::MAX` despite the exhaustion check. | Compare-exchange allocation never wraps past `u64::MAX-1`; exhaustion returns `Busy` and cannot reuse prior ids. Monotonicity and evicted-stale-ID tests added. |
| **FC-ASYNC-02-F04 — inconsistent concurrent stats** | Job stats/history and unresolved atomic were updated in different orders, allowing transient inconsistent observations from another thread. | State/history updates and unresolved counter transition are coherent under the job-state lock; read-only stats/history/record lookups take the same lock. |
| **FC-ASYNC-02-F05 — live view/publication exclusion gap** | Base device buffer with live views was accepted as destination, and views could be created/bound while an operation was pending, weakening explicit view/publication exclusions. | Job validation rejects live views on both endpoints; native device-view creation refuses retained/active owners; native binding creation checks underlying owner pending operations/accesses. RTX test covers pre-submit existing view rejection and pending view creation refusal. |
| **FC-ASYNC-02-F06 — completed synthetic safety observation** | Test-only synthetic completed job reported a retained transfer operation in `safety()`. | Completed synthetic jobs report no retained operation; native completed handles already reported none. |
| **FC-ASYNC-02-F07 — stale design/readiness docs** | Multiple design/readiness docs still described all async contract work as unimplemented/no-go without separating the locally implemented provider primitive from pipeline readiness. | Documentation now distinguishes locally implemented/tested provider H2D contract from outstanding integration, publication/adoption, device-loss limits and pipeline/overlap/production NO-GO verdicts. |

No unresolved high-severity defect was found in the enabled initial H2D scope.
Explicit unchanged limits: borrowed host registrations/views/D2H/D2D/H2H
excluded; live in-flight cancellation unsupported; hardware device-loss/reset
and fault injection at every native call untested; B1/B2/B3/COW exclusions
remain; manual acceptance remains NOT TESTED.

## 2. Validation executed (2026-12-23)

Environment: Ubuntu Linux x86_64; RTX 3050 Laptop GPU (compute capability 8.6,
NVIDIA driver 620.85.02); CPU native tree
`/var/tmp/forge-n22/native/build-clean`, CUDA build `build-cuda`; upstream pin
`517de4be6d22b2a9d6612a384d8d4520ba519cd5` + candidate manifest `c6a3ac...`
(14 patches / 30 files); Rust 1.100.1; prior MSRV checks at Rust 1.88.0.

| Evidence class | Result |
|---|---|
| Source review | Findings F01–F07 identified and resolved above; native operation pruning/hard-cap/quarantine and legacy `GpuTransfer` shutdown paths source-traced; no remaining high-severity issue identified in enabled scope. |
| Compilation/Clippy | Strict CPU and CUDA-build Clippy `-D warnings` for `forge-core` + `forge-staging` tests passed; `cargo fmt --all -- --check` passed; strict rustdoc passed. Logs: `logs/clippy_cpu_strict.log`, `logs/clippy_cuda_strict.log`, `logs/fmt_check.log`, `logs/rustdoc.log`. |
| Deterministic CPU tests | Workspace CPU tests **562 passed / 0 failed / 84 ignored** (`logs/workspace_cpu.log`); includes updated `gpu::expert_transfer::tests` synthetic lifecycle/history/validation/failure child tests and weighted completion-I/O/accounting regressions. |
| RTX 3050 CUDA execution | Targeted CUDA tests **15 passed / 0 failed**: `cuda_expert_transfer_real` 2/2 (updated timestamps/view checks), `gpu_foundation_cuda` 7/7, `cuda_async_real` 3/3, plus CUDA-only unit tests 3/3 (forced-quarantine failure child + native operation pruning). Logs: `logs/hw_cuda_targeted.log`, `logs/hw_cuda_unit_ignored.log`. |
| Native provenance | Pin/series replay and applied build-tree hashes verified: 14 patches apply cleanly to `b13531`, reproducing 30 files; all manifest hashes match. Logs: `logs/verify_native_pin.log`, `logs/verify_series.log`, `logs/hash_check.log`, `logs/native_build_tree_hashes.log`. |
| Docs/fixtures | Relative documentation links 680 checked / 0 missing; fixture generator/manifest checks passed. Logs: `logs/check_docs.log`, `logs/check_fixtures.log`. |

Provider publication: the branch `campaign/fc-async-01-expert-transfer` is pushed
to the public forgeCORE repository after the evidence commit; the exact
branch-tip SHA is recorded in the RAMforge pin commit, RAMforge evidence and
Hub handoff. No force-push, history rewrite or native pin change was performed.

## 3. Log index

- `logs/fmt_check.log`, `logs/clippy_cpu_strict.log`, `logs/clippy_cuda_strict.log`, `logs/rustdoc.log`
- `logs/workspace_cpu.log`
- `logs/hw_cuda_targeted.log`, `logs/hw_cuda_unit_ignored.log`
- `logs/verify_native_pin.log`, `logs/verify_series.log`, `logs/hash_check.log`, `logs/native_build_tree_hashes.log`
- `logs/check_docs.log`, `logs/check_fixtures.log`
