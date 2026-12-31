# FC-TRANSFER-CANCELLATION validation (2026-12-31)

**Repository:** forgeCORE (`NeonMC23/forgeCORE`)
**Tracking issue:** [#30](https://github.com/NeonMC23/forgeCORE/issues/30)
**Baseline public `main`:** `7ae55d96bbab2a9cdc4412e5fbee9fd196eebeb9`
(FC-TRANSFER-LIFECYCLE validation evidence)
**Branch/worktree:** `campaign/transfer-cancellation` /
`/var/tmp/forgecore-transfer-cancellation`
**Validated code HEAD:** `fbc704e`
**Correction commits:**

- `224316a` — `feat(cancellation): add explicit cancel and abandon contract`
- `2167c86` — `fix(gpu): reject overflowing deferred-release timeout`
- `9ff7c7f` — `test(cuda): accept honest completion race in expert cancel lifecycle`
- `fbc704e` — `refactor(cancellation): simplify abandonment polling loops`

**Native provenance:** unchanged upstream `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5`, **16 ordered patches / 30 changed
files**, manifest SHA-256
`68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`.
**Status:** CPU, CUDA-linked, repository CUDA smoke and available RTX 3050
hardware validation **passed**. External-model Qwen2.5 test was not run;
manual/real-model/performance validation is **NOT TESTED**; strict Clippy
remains blocked by the same 7 pre-existing library diagnostics.

## 1. Result summary

| Area | Result |
|---|---|
| CPU check | Exit 0; 2 pre-existing warnings in `gpu/paged_kv.rs` |
| CPU workspace tests | **604 passed / 0 failed / 93 ignored** across 61 top-level binaries |
| CUDA-linked check | Exit 0; same 2 pre-existing warnings |
| CUDA-linked workspace tests | **604 passed / 0 failed / 93 ignored** across 61 top-level binaries |
| RTX 3050 targeted suites | **56 passed / 0 failed** across 11 suites (one external-model test filtered) |
| RTX 3050 ignored `forge-core` lib transfer tests | **3 passed / 0 failed** |
| Repository CUDA smoke | `sh scripts/verify.sh --cuda` exit 0: accelerator probe 1/1, offload smoke 1/1, staging 11/11 |
| Formatting/docs/fixtures/provenance | `rustfmt` 0; docs 900 links/164 files/0 missing; fixtures 28 structural + 5 model hashes; native pin/hash/diff checks pass |
| Clippy | Standard exit 0 with same 7 pre-existing library warning lines + 1 ownership-test warning line; strict `-D warnings` exit 101 on the same 7 pre-existing library diagnostics; no new warning from touched code |
| Not run | `native_cuda_model_paged_kv_qwen25_real_prefill_decode_append` (`FORGE_PAGED_KV_MODEL` unset) |

## 2. Source-grounded findings

CUDA copies, kernels and events already submitted to a stream cannot be
interrupted safely through the available CUDA driver/backend APIs. The review
therefore focused on truthful cancellation stages and safe caller abandonment:

1. **Completion-before-cancellation misclassification:** `GpuExpertTransferJob::cancel`
   inspected only the cached Rust state and `fgpu_transfer_cancel` inspected the
   native operation state without polling; a copy that had already completed on
   the device could be reported `CancellationUnsupported` until a separate
   query. `GpuPagedKvCopyOperation` had no cancellation entry point at all.
2. **No reusable pre-submission cancellation contract:** synchronous submission
   had no token/gate for cancelling before native enqueue, and existing
   `cancel()` APIs returned only error/success states with no explicit
   distinction among pre-submission cancellation, non-interruptible pending
   requests, completion-before-request, safe cleanup, abandonment and
   fail-closed retention.
3. **No explicit nonblocking caller abandonment:** `Drop` of pending expert
   jobs, ggml async handles and paged-KV copy handles blocks on completion;
   `GpuTransfer` nonblocking `Drop` was implicit and unobservable. There was no
   explicit way to return immediately while provider-owned retention continues
   to completion/failure.
4. **Deferred-release timeout overflow:** `NativeStreamingReleaseCompletion::wait_timeout`
   still used unchecked `Instant::now() + timeout` and could panic on a large
   duration.

## 3. Additive cancellation/abandonment contract

Public additive types are root re-exported:

- `GPU_CANCELLATION_CONTRACT_VERSION = 1`
- `GpuCancellationOutcome` (non-exhaustive):
  - `CancelledBeforeSubmission`
  - `CancelledResourcesReleased`
  - `CancellationRequestedNotInterruptible`
  - `CompletedBeforeCancellation`
  - `AbandonedPendingCompletion`
  - `FailedRolledBack`
  - `FailedRetained`
- `GpuCancellationRequest`: shareable/clonable pre-submission token; atomic
  armed/requested/committed transitions. `request_cancel()` returns
  `CancelledBeforeSubmission` or, once committed,
  `CancellationRequestedNotInterruptible`; `is_cancelled()` reports only a
  winning pre-submission cancellation.
- `GpuCancellableSubmission<T>`: `Submitted(T)` or `Cancelled(outcome)`.

### 3.1 Pre-submission cancellation

- `GpuRuntime::submit_transfer_cancellable(stream, request, token)` runs full
  validation first, then atomically commits the token before native submission.
  A token that wins cancellation before commit returns
  `Cancelled(CancelledBeforeSubmission)` with no native operation, no transfer
  accounting increment and no resource reservation.
- `GpuRuntime::submit_expert_transfer_cancellable(source, ..., token)` runs all
  validation/device checks, temporary identity/reservation/stream setup, then
  atomically commits the token before native submission. If cancellation wins
  before commit, all temporary endpoint reservations and the temporary provider
  stream are released, no job accounting/unresolved guard remains, and
  `Cancelled(CancelledResourcesReleased)` is returned.
- A committed token rejects later cancellation as
  `CancellationRequestedNotInterruptible` and rejects reuse with
  `InvalidState`. A request racing submission linearizes through the token's
  atomic commit; a test exercises 256 two-thread race iterations.

### 3.2 In-flight cancellation requests

- `GpuTransfer::request_cancel()` polls native completion first
  (`fgpu_transfer_cancel` now calls `poll_all_locked` before classifying). A
  completed copy returns `CompletedBeforeCancellation`; a genuinely pending copy
  returns `CancellationRequestedNotInterruptible` and remains pending/retained;
  failed/quarantined operations return `FailedRetained` where safety proves it.
- `GpuExpertTransferJob::request_cancel()` polls `query()` first. Completion
  returns `CompletedBeforeCancellation`; pending returns
  `CancellationRequestedNotInterruptible`; terminal failure returns
  `FailedRetained`. Legacy `cancel()` keeps `Completed`/`CancellationUnsupported`/
  stable-error behavior but now observes completion first.
- `GpuAsyncOperation::request_cancel()` and `GpuAsyncTensor::request_cancel()`
  poll completion/failure before classifying; pending in-flight ggml CUDA work
  remains pending/retained. Existing `cancel()` is preserved.
- `GpuPagedKvCopyOperation::request_cancel()` and new legacy-shaped `cancel()`
  distinguish completion-before-request, non-interruptible pending in-flight
  copy, proven D08 rollback (`FailedRolledBack`) and fail-closed
  `FailedRetained`. Pending requests do not latch process quarantine or mutate
  metadata/preimages/scratch leases.
- `GpuEvent` remains a completion primitive; there is no false event
  cancellation. Timing out/dropping a wait does not cancel the recorded event.

### 3.3 Explicit caller abandonment

- `GpuTransfer::abandon(self)` and `GpuExpertTransferJob::abandon(self)` return
  immediately with `AbandonedPendingCompletion` when the operation is pending.
  Provider-owned background observers poll completion/failure without holding
  the native runtime mutex during waits. Endpoint reservations, retained
  handles, stream/event fences and native memory stay retained until completion
  is proven; completion releases ownership and updates accounting/history, while
  failure retains ownership fail-closed and keeps shutdown refused.
- Already-completed abandonment returns `CompletedBeforeCancellation`; already
  failed-retained abandonment returns `FailedRetained`.
- `GpuExpertTransferJob` no longer carries the `!Send` marker so the provider
  worker can own an abandoned job; the handle remains single-owner (`query`/
  `wait` require `&mut self`) and is move-safe for provider retirement.
- `GpuAsyncOperation`, `GpuAsyncTensor` and `GpuPagedKvCopyOperation` own
  non-`Send` per-resource leases/tensors tied to the owner-thread streaming
  registry. They do not provide nonblocking abandonment; their pending `Drop`
  still drains/waits and fails closed on unproven completion. This boundary is
  documented rather than faking detachment.
- Deferred-release completion is not cancellable; `wait_timeout` overflow now
  returns `InvalidArgument`, and dropping a completion observer does not alter
  tracked release state.

### 3.4 Existing release/lease/quarantine semantics preserved

- Endpoint reservation, retained-handle accounting, generic-transfer rejection
  while reserved, binding/lease/view/host-I/O rejection, D08 preimage restore,
  D09 scratch leases and D10 idle reclamation are unchanged.
- No public signature was removed or changed; existing `cancel()` methods keep
  their result shapes. No C ABI/layout, contract version 1, upstream pin or
  native llama patch changed. `forge-staging` gpu runtime changed only native
  `fgpu_transfer_cancel` to poll completion before classification.

## 4. Validation environment and commands

Isolated worktree `/var/tmp/forgecore-transfer-cancellation` was created from
public `7ae55d96`. The verified isolated native CPU/CUDA trees under
`/var/tmp/forgecore-paged-validation-native` were reused because upstream pin
and the 16-patch series are unchanged; Rust and `forge-staging` native code
were rebuilt from this worktree. Canonical forgeCORE, canonical native,
RAMforge and Studio were not modified.

- GPU: NVIDIA GeForce RTX 3050 Laptop GPU, driver `620.85.02`, compute
  capability 8.6, 4096 MiB total / 3790 MiB visible to CUDA tests. Only
  `kwin_wayland` held ~7 MiB; it was not disturbed.
- Toolchains: isolated Rust 1.88.0 for check/tests, host Rust 1.100.1 for
  Clippy/fmt, GCC/G++ 16.2.1, CMake 4.5.1, CUDA toolkit 13.5.37.
- CPU variables: `CARGO_HOME=/var/tmp/forge-toolchain/cargo`,
  `RUSTUP_HOME=/var/tmp/forge-toolchain/rustup`,
  `CARGO_TARGET_DIR=/var/tmp/forgecore-paged-validation-target/cpu-msrv`,
  `FORGE_LLAMA_DIR=/var/tmp/forgecore-paged-validation-native`,
  `FORGE_LLAMA_BUILD_DIR=build`,
  `LD_LIBRARY_PATH=/var/tmp/forgecore-paged-validation-native/build/bin`.
- CUDA variables: same except
  `CARGO_TARGET_DIR=/var/tmp/forgecore-paged-validation-target/cuda-msrv`,
  `FORGE_LLAMA_BUILD_DIR=build-cuda`, `CUDA_VISIBLE_DEVICES=0`,
  `LD_LIBRARY_PATH=/var/tmp/forgecore-paged-validation-native/build-cuda/bin:/home/neon/.cache/ramforge-toolchain/root/opt/cuda/lib64`.

Commands run at code HEAD `fbc704e`:

```sh
cargo check --workspace --all-targets --offline --locked
cargo test --workspace --offline --locked
cargo test -p forge-core --test cuda_paged_kv_ownership_real --offline --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_expert_streaming_real --offline --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_expert_demand_streaming_real --offline --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_async_real --offline --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_deferred_release_real --offline --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test gpu_foundation_cuda --offline --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test gpu_backend_cuda_real --offline --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_dense_streaming_real --offline --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_expert_transfer_real --offline --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-staging --lib --offline --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_paged_kv_real --offline --locked -- --ignored --nocapture --test-threads=1 --skip native_cuda_model_paged_kv_qwen25_real_prefill_decode_append
cargo test -p forge-core --lib gpu::expert_transfer::tests --offline --locked -- --ignored --nocapture --test-threads=1
sh scripts/verify.sh --cuda
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --offline --locked
cargo clippy --workspace --all-targets --offline --locked -- -D warnings
sh scripts/check-docs.sh
sh scripts/check-fixtures.sh
FORGE_LLAMA_DIR=/var/tmp/forgecore-paged-validation-native sh scripts/verify-native-pin.sh
python3 scripts/native_patches.py hash-check
git diff --check
```

### 4.1 CPU and CUDA workspace results

- CPU check and CUDA-linked check: exit 0 each; same two pre-existing warnings
  in `crates/forge-core/src/gpu/paged_kv.rs`.
- CPU workspace: **604 passed / 0 failed / 93 ignored** across 61 top-level
  result blocks (76 result blocks including nested child runs sum to 619
  passed / 0 failed / 93 ignored).
- CUDA-linked workspace: **604 passed / 0 failed / 93 ignored** across 61
  top-level result blocks (76 result blocks including nested child runs sum to
  619 passed / 0 failed / 93 ignored).

### 4.2 RTX 3050 targeted suites

| Suite | Result |
|---|---|
| `cuda_paged_kv_ownership_real` | **6 / 0** |
| `cuda_expert_streaming_real` | **8 / 0** |
| `cuda_expert_demand_streaming_real` | **5 / 0** |
| `cuda_async_real` (new cancellation/abandonment test included) | **4 / 0** |
| `cuda_deferred_release_real` | **2 / 0** |
| `gpu_foundation_cuda` | **7 / 0** |
| `gpu_backend_cuda_real` | **1 / 0** |
| `cuda_dense_streaming_real` | **2 / 0** |
| `cuda_expert_transfer_real` (new cancellable/cancel/abandon test included) | **5 / 0** |
| `forge-staging --lib --ignored` | **11 / 0 / 2 filtered** |
| `cuda_paged_kv_real` (external-model test skipped) | **5 / 0 / 1 filtered** |

Total targeted RTX 3050 evidence: **56 passed, 0 failed**. Filtered test:
`native_cuda_model_paged_kv_qwen25_real_prefill_decode_append` because
`FORGE_PAGED_KV_MODEL` was unset; no model was accessed.

Ignored unit tests in `gpu::expert_transfer::tests` passed **3 / 0** on RTX
3050. `sh scripts/verify.sh --cuda` exited 0 (accelerator probe **1/0**,
offload smoke **1/0**, staging **11/0/2 filtered**).

### 4.3 Static and documentation checks

- `cargo fmt --all -- --check`: exit 0.
- `check-docs.sh`: 900 relative links in 164 files, 0 missing.
- `check-fixtures.sh`: 28 structural files and 5 model hashes OK.
- `verify-native-pin.sh` and `native_patches.py hash-check`: unchanged
  `b13531` + 16 patches/30 files verified; `git diff --check`: exit 0.
- Standard Clippy exit 0 with the same 7 pre-existing library warning lines and
  1 ownership-test warning line; strict `-D warnings` exit 101 on the same 7
  pre-existing library diagnostics. No new warning from touched code (the
  abandonment loops were simplified during review to avoid introducing
  `while_let_loop` warnings).

## 5. Regression coverage added

- `gpu::cancellation::tests::{pre_submission_cancel_is_idempotent_and_commit_after_cancel_is_rejected,
  committed_token_reports_non_interruptible_and_rejects_reuse,
  cancel_commit_race_is_atomic_and_consistent}` — token state machine and
  256-iteration concurrent cancel/commit consistency.
- `gpu_foundation::gpu_transfer_pre_submission_cancellation_and_abandon_contracts`
  — CPU generic-transfer pre-cancel no-op/no-accounting, committed-token reuse
  rejection, completion-before-cancel, legacy cancel and completed abandon.
- `gpu::expert_transfer::tests`:
  `expert_transfer_job_is_send_for_provider_abandonment_worker`,
  `synthetic_cancel_polls_completion_and_pending_request_is_non_interruptible`
  (includes timeout-before-cancel and unobserved completion),
  `synthetic_abandon_completed_returns_completed_before_cancellation`,
  `synthetic_abandon_pending_retains_until_provider_worker_completes`
  (gate-controlled deterministic retention/shutdown/completion), and existing
  failed-retained child test now asserts `FailedRetained` cancellation outcome.
- `gpu::async_exec::tests::completed_async_operation_cancel_reports_completion_before_cancellation`
  and existing failed-retained child test asserts `FailedRetained`.
- `gpu::paged_kv::tests::paged_copy_cancel_reports_completed_and_rolled_back_failures`
  (and existing failed-retained child asserts `FailedRetained`).
- `native_streaming::tests::deferred_release_wait_timeout_rejects_overflowing_duration`.
- RTX 3050
  `expert_transfer_cancellable_cancel_and_abandon_contracts` — pre-submission
  `CancelledResourcesReleased` with reservation/stream release and zero job
  residue; token commit/non-interruptible; direct-fence completion observed
  before cancel; 64 MiB pending abandonment retained through worker completion
  and shutdown refusal.
- RTX 3050 `native_cuda_transfer_cancel_completion_race_and_abandon_contracts`
  — generic H2D completion-before-cancel without prior query; timeout followed
  by repeated pending cancel requests; 64 MiB pending abandonment with
  reservation retention, stream synchronization completion and clean release.
- Existing CUDA async lifecycle test now asserts `CompletedBeforeCancellation`
  / `CancellationRequestedNotInterruptible` outcomes on the racing inflight
  handle. Existing expert lifecycle test accepts the honest completion race
  instead of assuming a fast copy must still be pending at cancel.

## 6. Explicitly not run / limitations

- External-model
  `native_cuda_model_paged_kv_qwen25_real_prefill_decode_append` filtered
  (`FORGE_PAGED_KV_MODEL` unset); no external model accessed.
- In-flight CUDA copy/kernel interruption is **not supported** and not
  claimed: CUDA stream operations already enqueued are left to complete or
  fail; cancellation requests are recorded/reported truthfully only.
- Manual/real-model inference, NemoChonk, benchmarks/VRAM measurements,
  hardware device-loss/reset/power-loss/soak and arbitrary CUDA driver fault
  injection beyond existing test seams are **NOT TESTED/not claimed**.
- Nonblocking caller abandonment is available only for provider-scheduled
  `GpuTransfer` and `GpuExpertTransferJob` handles. Lease/tensor-owning
  `GpuAsyncOperation`/`GpuAsyncTensor`/`GpuPagedKvCopyOperation` handles remain
  owner-thread-retained; their pending Drop waits/drains and fails closed if
  completion is unproven.
- Deferred release completion and `GpuEvent` are not cancellable operations;
  timeout/observer abandonment does not cancel or mutate them.
- RAMforge scheduling/admission/cancellation policy and consumer adoption/pin
  advancement remain separate and are not claimed.

## 7. Evidence log index

Raw logs retained at `/var/tmp/forgecore-transfer-cancellation-evidence/`
(temporary location; commands/results above are the durable record):

- `cpu-check.log`, `cpu-workspace-tests.log`, `cuda-check.log`,
  `cuda-workspace-tests.log`.
- `gpu-paged-kv-ownership.log`, `gpu-expert-streaming.log`,
  `gpu-expert-demand.log`, `gpu-async.log`, `gpu-deferred-release.log`,
  `gpu-gpu-foundation.log`, `gpu-gpu-backend.log`, `gpu-dense-streaming.log`,
  `gpu-expert-transfer.log`, `gpu-forge-staging.log`, `gpu-paged-kv-real.log`,
  `gpu-unit-expert-transfer-ignored.log`, `verify-cuda.log`.
- `rustfmt-check.log`, `clippy.log`, `clippy-strict.log`, `check-docs.log`,
  `check-fixtures.log`, `verify-native-pin.log`, `native-hash-check.log`,
  `diff-check.log`.

## 8. Conclusion

Cancellation and abandonment now have explicit, distinguishable semantics.
Pre-submission cancellation is safely accepted and releases temporary resources;
already-completed work is distinguished from pending non-interruptible CUDA
work; in-flight cancellation never claims success; pending caller abandonment
returns immediately while provider-owned observation retains resources until
safe completion; and unproven completion/failure remains fail-closed. All
available CPU/CUDA workspace, RTX 3050 targeted, CUDA smoke and static checks
pass at `fbc704e`.
