# FC-ASYNC-03 — Bounded transfer pipeline semantics and failure assurance (forgeCORE provider)

**Campaign:** FC-ASYNC-03 (coordinated forgeCORE provider + RAMforge consumer
campaign; this record owns the forgeCORE provider workstream; consumer evidence
is in RAMforge `docs/research/FC_ASYNC_03_TRANSFER_PIPELINE_SEMANTICS_2026-12-23/README.md`
and Project #6).
**Date:** 2026-12-23.
**Starting baseline:** published FC-ASYNC-02 provider
`692d6003f1ef6461106a968399090fa7bff758fb`; native upstream pin `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5`; native manifest
`c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c`
(14 patches / 30 files). No native patch, upstream pin or manifest change.
**Provider implementation commit:** `8d7a2c524f08aae9c66061e741daf4ed1f2e5562` (`fix(async-transfer): harden multi-job failure accounting and pipeline assurance`); evidence/docs commit
follows on branch `campaign/fc-async-03-expert-transfer-pipeline` and public
`main`. Final branch/main HEAD and RAMforge consumer pin are recorded in the
Hub issue/Project #6 and RAMforge evidence.
**Contract:** unchanged additive `GPU_EXPERT_TRANSFER_CONTRACT_VERSION = 1`
(existing public Rust API/C ABI/layouts/existing contract versions preserved).
**Manual validation:** **NOT TESTED**. **Pipeline overlap / scheduler / prefetch
/ performance / production readiness:** **NO-GO** (unchanged).

## 1. Multi-transfer lifecycle and publication model (provider boundary)

- **Coexisting jobs:** multiple `GpuExpertTransferJob` handles may be pending on
  one runtime/device when each uses distinct owned pinned-host source and owned
  writable device-local destination buffers in the documented H2D scope. Each
  job owns an independent identity (`runtime_epoch`, non-wrapping monotonic
  `job_id`, `job_generation`), explicit source/destination handle retentions and
  native operation read/write references, provider-owned transfer stream and
  completion fence. Reusing a pending endpoint or submitting a conflicting
  duplicate is rejected `Busy` before side effects.
- **Independent completion:** each job completes/fails independently and releases
  only its own retentions once. Terminal history is bounded
  (`MAX_EXPERT_TRANSFER_HISTORY = 64`, metadata only, eviction counters). Stats
  track submitted/completed/failed bytes, inflight jobs, unresolved jobs,
  retained failed jobs and history eviction coherently under the job-state lock.
- **Failure retention:** post-submission failure/uncertainty is terminal
  `FailedRetained`: process safety latch, full failed bytes, zero completed
  bytes, all ownership leaked/retained without destructors, no publication/
  binding, and runtime shutdown refusal. A failed sibling leaves
  `unresolved_jobs` nonzero even after another job completes; the process latch
  also refuses strict release of unrelated caller handles until restart
  (fail-closed), while a cleanly completed sibling releases only its own job
  retentions.
- **Explicit publication boundary:** provider completion never binds/publishes a
  destination. Provider jobs retain/validate resources only; RAMforge owns
  completion observation, registration, group progress, publication/discard and
  inference visibility. A completed transfer is not safe to expose until the
  consumer validates registration and explicitly publishes at a quiescent
  boundary.
- **Shutdown:** runtime shutdown refuses `Busy` while any unresolved job or
  process latch exists; clean shutdown succeeds only after every job has proven
  completion and retentions are released. Failed-retained drops leave the gate
  closed. No auto-drain completion proof is fabricated.

## 2. Cancellation model by stage

| Stage | Provider semantics |
|---|---|
| Before submission | Pure validation failures have no provider identity/retention/GPU/accounting side effect; nothing to cancel |
| Pending provider work | `cancel()` returns typed `CancellationUnsupported`, state/resources/accounting unchanged; timeout returns `NotReady` and leaves pending/retained |
| Provider completion observed (unpublished) | Job is terminal `Completed`, retentions released once; `cancel()` returns `Completed` (not cancellation); publication remains consumer-owned/excluded |
| Failed-retained / quarantine | Stable terminal typed error; ownership retained/leaked; shutdown refused; process restart required; no cancellation/release |
| Consumer registered/published/discarded | Provider job is immutable terminal metadata; consumer unbinds/discards/releases through RAMforge; no fabricated `Cancelled` state |

Safe in-flight cancellation requires a future versioned provider contract with
native proof that no source read/destination write remains (or explicit
quarantine of unproven resources), compatibility migration and hardware
validation. Version 1 remains honest: no in-flight cancellation is claimed.

## 3. Provider implementation changes (`8d7a2c524f08aae9c66061e741daf4ed1f2e5562`)

- `crates/forge-core/src/gpu/expert_transfer.rs`:
  - allocates the monotonic job identity before retention/submission and records
    submitted/inflight accounting only after native submission + completion
    fence succeed; clean pre-submit failures abort the unresolved guard and
    release temporary ownership without job accounting residue;
  - on uncertain native submission failure or post-submit completion-fence
    failure, records a `FailedRetained` snapshot (reserved identity, full failed
    bytes, zero completed/inflight bytes, retained endpoints, bounded failure
    record, history/stat promotion) while leaking potentially referenced owners
    and keeping the unresolved guard/process latch fail-closed;
  - converts `wait_timeout` deadline overflow into typed `InvalidArgument`
    instead of panic;
  - adds deterministic multi-job and partial-failure child tests plus a
    test-only completion-fence-failure injection seam (compiled only under
    `cfg(test)`) used by an RTX 3050 child regression.
- `crates/forge-core/src/gpu.rs`: test-only `fail_expert_transfer_fence_once`
  flag for deterministic post-submit fence-failure regression; no production
  behavior or public API change.
- `crates/forge-core/tests/cuda_expert_transfer_real.rs`: adds real RTX 3050
  two-job concurrent lifecycle test covering distinct identities/retentions/
  streams/events/operation ids, pending endpoint conflicts, completion-order
  independence, stats/accounting deltas, duplicate observation idempotence,
  independent completion-fence ordering and D2H byte verification, plus clean
  shutdown.

## 4. Validation executed

Environment: Linux x86_64; RTX 3050 Laptop GPU compute 8.6, driver 620.85.02,
3790 MiB visible; Rust 1.100.1; cached CUDA 13.5.37; native tree
`/var/tmp/forge-async02-native` built from `b13531` + manifest `c6a3ac77...`.

| Check | Result | Log |
|---|---|---|
| Provider unit CPU (`gpu::expert_transfer::tests`) | **7 passed / 0 failed / 3 ignored**; includes two-job independent lifecycle and partial-failure child retention/accounting | `logs/provider_unit_cpu.log` |
| Workspace CPU tests | **576 passed / 0 failed / 86 ignored** (raw test-result summaries, includes child-process summaries) | `logs/workspace_cpu.log` |
| Strict CPU Clippy (`-D warnings`) | exit 0 | `logs/clippy_cpu_strict.log` |
| Strict CUDA-build Clippy (`-D warnings`) | exit 0 | `logs/clippy_cuda_strict.log` |
| Formatting / rustdoc | `cargo fmt --all -- --check` exit 0; strict rustdoc exit 0 | `logs/fmt_check.log`, `logs/rustdoc.log` |
| RTX 3050 provider CUDA integration (`cuda_expert_transfer_real`) | **3 passed / 0 failed** (2 FC-ASYNC-01/02 + new multi-job test) | `logs/hw_cuda_expert_transfer_real.log` |
| RTX 3050 provider CUDA unit ignored tests | **3 passed / 0 failed** (native operation pruning, device-quarantine failure injection, new post-submit fence-failure accounting injection) | `logs/hw_cuda_unit_ignored.log` |
| RTX 3050 adjacent provider CUDA regression (`gpu_foundation_cuda`, `cuda_async_real`) | **10 passed / 0 failed** (7 + 3) | `logs/hw_cuda_adjacent.log`, `logs/hw_cuda_gpu_foundation.log`, `logs/hw_cuda_async_real.log` |
| Docs/fixtures | **682 relative links in 146 files, 0 missing**; fixture manifest/checks passed | `logs/check_docs.log`, `logs/check_fixtures.log` |
| Native provenance | manifest/pin/series/hash replay unchanged from FC-ASYNC-02 (14 patches / 30 files at `b13531`; candidate manifest `c6a3ac77...`) | `logs/native_provenance.log` |

Additional deterministic failure scenarios exercised:
pre-submission validation no side effect; timeout leaving pending; unsupported
pending cancellation unchanged; post-submit fence failure retained accounting;
multi-job partial failure with failed sibling retained/unresolved and completed
sibling idempotently completed; duplicate terminal observations; stale/foreign
identity rejection; bounded history eviction; unresolved runtime shutdown
refusal; caller release refusal under process latch; real multi-job concurrent
H2D retention/ordering/D2H parity.

Not exercised/unsupported: hardware device-loss/reset, CUDA error injection at
every native call, in-flight cancellation, multi-GPU/peer transfers, D2H/D2D/H2H
job variants, borrowed host/views, quantized/F16/BF16 async experts, multi-thread
mutation, real-model inference, overlap/prefetch/performance, manual validation.

## 5. What is safe to build upon and next handoff

The provider version-1 contract is now backed by multi-job retention/
accounting/failure evidence and a clear cancellation-stage model. RAMforge may
build bounded owner-thread multi-transfer admission/registration/publication
groups and consumer-side failure handling on this provider contract without a
provider contract extension. Consumer-side publication/discard semantics,
group progress, cleanup barriers and real post-submit registration-failure
injection are recorded in RAMforge FC-ASYNC-03 evidence. The next stage
(overlap/scheduler/prefetch/performance) is **not authorized** and remains
NO-GO; device-loss/recovery and live cancellation require separate contract
decisions and validation.

## 6. Log index

Logs under `logs/`: `provider_unit_cpu.log`, `workspace_cpu.log`,
`clippy_cpu_strict.log`, `clippy_cuda_strict.log`, `fmt_check.log`,
`rustdoc.log`, `hw_cuda_expert_transfer_real.log`, `hw_cuda_unit_ignored.log`,
`hw_cuda_adjacent.log`, `hw_cuda_gpu_foundation.log`, `hw_cuda_async_real.log`,
`check_docs.log`, `check_fixtures.log`, `native_provenance.log`.
