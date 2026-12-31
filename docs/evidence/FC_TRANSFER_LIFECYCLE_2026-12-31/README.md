# FC-TRANSFER-LIFECYCLE validation (2026-12-31)

**Repository:** forgeCORE (`NeonMC23/forgeCORE`)
**Tracking issue:** [#29](https://github.com/NeonMC23/forgeCORE/issues/29)
**Baseline public `main`:** `f329a44123b09651dbb846dbfca306c0b6161233`
(FC-PAGED-KV full validation evidence)
**Branch/worktree:** `campaign/transfer-lifecycle` /
`/var/tmp/forgecore-transfer-lifecycle`
**Validated code HEAD:** `3b26f1d2355f677b685f0e57815c9f7c5c874f81`
**Correction commits:**

- `92576c4` — `fix(gpu): reserve transfer endpoints atomically`
- `3b26f1d` — `fix(gpu): reject overflowing wait timeouts`

**Native provenance:** unchanged upstream `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5`, **16 ordered patches / 30 changed
files**, manifest SHA-256
`68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`. No llama.cpp
patch, upstream pin, public Rust API signature, contract version or public C
struct layout changed.

**Status:** CPU, CUDA-linked, repository CUDA smoke and available RTX 3050
hardware validation **passed** for the corrections. External-model Qwen2.5
test was not run; manual/real-model/performance validation is **NOT TESTED**;
strict Clippy remains blocked by the same 7 pre-existing library diagnostics.

## 1. Result summary

| Area | Result |
|---|---|
| CPU check | Exit 0; 2 pre-existing warnings in `gpu/paged_kv.rs` |
| CPU workspace tests | **593 passed / 0 failed / 91 ignored** across 61 top-level binaries |
| CUDA-linked check | Exit 0; same 2 pre-existing warnings |
| CUDA-linked workspace tests | **593 passed / 0 failed / 91 ignored** across 61 top-level binaries |
| RTX 3050 targeted suites | **54 passed / 0 failed** across 11 suites (one external-model test filtered) |
| RTX 3050 ignored `forge-core` lib transfer tests | **3 passed / 0 failed** (native operation pruning, forced device quarantine, post-submit fence failure) |
| Repository CUDA smoke | `sh scripts/verify.sh --cuda` exit 0: accelerator probe 1/1, offload smoke 1/1, staging 11/11 |
| Formatting/docs/fixtures/provenance | `rustfmt` 0; docs 892 links/163 files/0 missing; fixtures 28 structural + 5 model hashes; native pin/hash/diff checks pass |
| Clippy | Standard exit 0 with 7 pre-existing library warning lines + 1 ownership-test warning line; strict `-D warnings` exit 101 on those 7 pre-existing library errors; no new warning from touched code |
| Defects corrected | Non-atomic endpoint reservation/retention gap; overflowing timeout arithmetic panics in four wait paths |
| Not run | `native_cuda_model_paged_kv_qwen25_real_prefill_decode_append` (`FORGE_PAGED_KV_MODEL` unset) |

## 2. Source-grounded findings and corrections

### 2.1 Non-atomic transfer endpoint reservation

**Observed contract gap:** `GpuRuntime::submit_expert_transfer` validated
`release_eligible` through `GpuBuffer::info()` and then called
`GpuBuffer::retain_for_job()` in a separate native operation. Native
`fgpu_buffer_retain` previously only checked drop/quarantine and incremented
`handle_refs`; it did not atomically require that the endpoint was unretained,
unreserved and view-free. `handle_refs > 1` was also not a durable reservation
signal because dropping the caller's original handle while a job was pending
decremented `handle_refs` to `1` even though the job still retained the backing
memory.

Consequences supported by source trace:

- Concurrent submissions could both pass Rust preflight and retain the same
  endpoint. For a shared source, native generic transfer ordering permits
  concurrent read-read operations from different streams, so both jobs could
  be accepted despite the contract requiring exclusive source/destination reuse
  rejection while pending.
- Binding creation, explicit lease acquisition and host read/write did not
  consistently check job retention/reservation; in the window after retention
  and before transfer submission they could act on a reserved endpoint.
- Ordinary `GpuRuntime::submit_transfer` did not reject a job-reserved endpoint,
  allowing a concurrent generic transfer to race the job's own submission.

**Correction (`92576c4`, `fix(gpu): reserve transfer endpoints atomically`):**

- Native `Resource` now records `job_reservations` separately from
  `handle_refs`.
- `fgpu_buffer_retain` performs an atomic exclusive reservation under the
  runtime mutex: it requires a base allocation, no live views, the sole live
  caller handle (`handle_refs == 1`), no existing job reservation, no active
  operations/leases/bindings, no drop request and healthy safety state. It
  increments both `handle_refs` and `job_reservations`; duplicate/concurrent
  retention fails `Busy`.
- Additive internal native symbol `fgpu_buffer_release_retained` releases a
  job reservation/handle separately from ordinary caller drop
  (`fgpu_buffer_drop`). This preserves exclusive reservation if either the
  caller handle or the job handle drops first and frees only after both are
  gone. Rust `GpuBuffer` carries a private `retained_for_job` flag used by
  `Drop`/deferred release to select the correct native operation.
- `fgpu_buffer_get_info.release_eligible`, strict release, view creation,
  binding creation, explicit/binding lease acquisition and host read/write all
  reject or report a reserved resource.
- Generic `fgpu_transfer_submit` rejects endpoints reserved by an active job.
  Additive internal native symbol `fgpu_transfer_submit_reserved` is the
  dedicated path for the job's own submission; Rust exposes it only as
  crate-private `GpuRuntime::submit_transfer_reserved`, called by
  `submit_expert_transfer`. Ordinary public `submit_transfer` cannot acquire
  reserved endpoints.
- Completion/failed-retention cleanup continues to release or forget job
  handles exactly once. No public Rust signature, contract version, C ABI
  struct layout or upstream native patch changed.

**Regression coverage:**

- CPU unit
  `gpu::expert_transfer::tests::job_reservation_is_exclusive_and_blocks_mutation_binding_leases_and_generic_transfer`
  deterministically verifies second-retain rejection, `release_eligible=false`,
  host read/write `Busy`, explicit lease `Busy`, binding `Busy`, strict release
  `Busy`, generic transfer `Busy`, partial reservation release, and successful
  generic H2H transfer plus host mutation after both reservations release. It
  would fail on the pre-fix native retain path because a second retain was
  accepted and mutation/binding/generic transfers were not blocked by the
  reservation.
- RTX 3050
  `expert_transfer_endpoint_reservations_are_exclusive_across_threads_and_generic_ops`
  verifies reservation rejection of generic transfer/lease/binding on a live
  job, acceptance after completion, and a two-thread barrier race sharing one
  source with distinct destinations: exactly one thread completes a job and the
  other receives `Busy`.
- Existing
  `expert_transfer_deferred_release_pending_drop_and_history_bound` validates
  caller-handle drop while a job is pending and confirms backing memory is
  freed only after job completion; existing
  `expert_transfer_multiple_jobs_retain_distinct_resources_and_complete`
  verifies disjoint multi-job coexistence; existing CPU
  `retained_job_handle_marks_buffer_not_release_eligible` continues to pass.

### 2.2 Overflowing wait timeout arithmetic

**Observed contract gap:** `GpuEvent::wait_timeout`,
`GpuTransfer::wait_timeout`, `GpuPagedKvCopyOperation::wait_timeout` and
`GpuAsyncOperation::wait_timeout` computed `Instant::now() + timeout` directly.
A very large `Duration` (for example `Duration::MAX`) panicked instead of
returning a typed error. The expert-transfer job path already used
`checked_add`; the generic transfer/event and async/paged handles did not.

**Correction (`3b26f1d`, `fix(gpu): reject overflowing wait timeouts`):**
all four paths now use `Instant::now().checked_add(timeout)` and return
`GpuError::InvalidArgument` before polling/mutating state when the deadline
cannot be represented.

**Regression coverage:**

- CPU integration
  `gpu_foundation::oversized_event_and_transfer_wait_timeouts_return_invalid_argument`
  covers completed CPU event and transfer handles with `Duration::MAX`, plus a
  bounded transfer wait that succeeds.
- Unit
  `gpu::async_exec::tests::oversized_async_operation_wait_timeout_is_rejected_before_polling`
  and
  `gpu::paged_kv::tests::oversized_paged_copy_wait_timeout_is_rejected_without_mutating_state`
  cover pending async-operation and paged-copy handles and assert state remains
  unchanged (pending) after the rejected timeout.

## 3. Validation environment and commands

Isolated worktree `/var/tmp/forgecore-transfer-lifecycle` was created from
public `f329a441`. The previously validated isolated native trees
`/var/tmp/forgecore-paged-validation-native/{build,build-cuda}` were reused
because upstream pin and 16-patch series are unchanged; `forge-staging` native
C++ and Rust crates were rebuilt from this worktree. Canonical forgeCORE,
canonical native, RAMforge and Studio were not modified.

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

Commands run at code HEAD `3b26f1d`:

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

### 3.1 CPU and CUDA workspace results

- CPU check exit 0; CUDA-linked check exit 0. Both report only the two
  pre-existing warnings in `crates/forge-core/src/gpu/paged_kv.rs`.
- CPU workspace exit 0: **593 passed / 0 failed / 91 ignored** across 61
  top-level result blocks (76 result blocks including nested child-process runs
  sum to 608 passed / 0 failed / 91 ignored).
- CUDA-linked workspace exit 0: **593 passed / 0 failed / 91 ignored** across
  61 top-level result blocks (76 result blocks including nested child runs sum
  to 608 passed / 0 failed / 91 ignored).

### 3.2 RTX 3050 targeted hardware suites

| Suite | Result |
|---|---|
| `cuda_paged_kv_ownership_real` | **6 / 0** |
| `cuda_expert_streaming_real` | **8 / 0** |
| `cuda_expert_demand_streaming_real` | **5 / 0** |
| `cuda_async_real` | **3 / 0** |
| `cuda_deferred_release_real` | **2 / 0** |
| `gpu_foundation_cuda` | **7 / 0** |
| `gpu_backend_cuda_real` | **1 / 0** |
| `cuda_dense_streaming_real` | **2 / 0** |
| `cuda_expert_transfer_real` | **4 / 0** (new reservation/concurrency test included) |
| `forge-staging --lib --ignored` | **11 / 0 / 2 filtered** |
| `cuda_paged_kv_real` (external-model test skipped) | **5 / 0 / 1 filtered** |

Total targeted RTX 3050 evidence: **54 passed, 0 failed**. The filtered
paged-KV test is `native_cuda_model_paged_kv_qwen25_real_prefill_decode_append`
because `FORGE_PAGED_KV_MODEL` was unset; no external model was accessed.

Ignored unit tests in `gpu::expert_transfer::tests` also passed **3 / 0** on
RTX 3050: native operation history pruning, forced device quarantine failure
retention/shutdown refusal, and post-submit completion-fence failure
accounting. `sh scripts/verify.sh --cuda` exited 0 with accelerator probe
**1/0**, offload smoke **1/0**, and staging **11/0/2 filtered**.

### 3.3 Static/doc/lint status

- `cargo fmt --all -- --check`: exit 0.
- `check-docs.sh`: 892 relative links in 163 files, 0 missing.
- `check-fixtures.sh`: 28 structural files and 5 model fixture hashes OK.
- `verify-native-pin.sh`: 16 patches apply cleanly to `b13531`
  `517de4be...` and reproduce 30 files; `native_patches.py hash-check`: 16
  patch hashes verified; `git diff --check`: exit 0.
- Standard Clippy exit 0: same 7 pre-existing library warning lines (unused
  import, dead method, two manual-saturating arithmetic, large `Err` variant,
  two `?`-rewrite suggestions) and 1 ownership-test `needless_range_loop`
  warning line. Strict `-D warnings` exit 101 on the 7 pre-existing library
  errors. No new warning was introduced by the touched files.

## 4. Explicitly not run / limitations

- External-model
  `native_cuda_model_paged_kv_qwen25_real_prefill_decode_append` was filtered
  because `FORGE_PAGED_KV_MODEL` was unset; no model was downloaded or loaded.
- Manual validation, real-model inference, NemoChonk, benchmark/throughput/VRAM
  measurements and production readiness are **NOT TESTED/not claimed**.
- Hardware device-loss/reset, power-loss, long-duration soak and arbitrary CUDA
  driver fault injection beyond the existing test seams are not claimed.
- In-flight cancellation remains explicitly unsupported and was not added.
- The reservation is an exclusive per-endpoint provider job reservation;
  multiple jobs continue to coexist only with disjoint endpoints. Scheduling,
  admission, queueing and timeout policy remain RAMforge-owned.
- Raw `forge-sys`/native FFI callers remain outside the safe Rust provider
  contract; the additive `fgpu_buffer_release_retained` and
  `fgpu_transfer_submit_reserved` symbols are internal `forge-staging` runtime
  support, not a new public Rust API or contract version.
- Strict Clippy remains blocked by the same pre-existing warnings; no unrelated
  warning cleanup was folded into this campaign.
- RAMforge consumer adoption/pin advancement is separate and not claimed.

## 5. Evidence log index

Raw logs retained during the campaign at
`/var/tmp/forgecore-transfer-validation-evidence/` (temporary location; exact
commands/results above are the durable record):

- `environment.txt`, `cpu-check.log`, `cpu-workspace-tests.log`,
  `cuda-check.log`, `cuda-workspace-tests.log`.
- `gpu-paged-kv-ownership.log`, `gpu-expert-streaming.log`,
  `gpu-expert-demand.log`, `gpu-async.log`, `gpu-deferred-release.log`,
  `gpu-gpu-foundation.log`, `gpu-gpu-backend.log`, `gpu-dense-streaming.log`,
  `gpu-expert-transfer.log`, `gpu-forge-staging.log`, `gpu-paged-kv-real.log`,
  `gpu-unit-expert-transfer-ignored.log`, `verify-cuda.log`.
- `rustfmt-check.log`, `clippy.log`, `clippy-strict.log`, `check-docs.log`,
  `check-fixtures.log`, `verify-native-pin.log`, `native-hash-check.log`,
  `diff-check.log`.

## 6. Conclusion

The transfer lifecycle correction closes a concrete concurrent-submission
trust gap: endpoint reservation is now atomic and exclusive in the native
runtime, survives caller-handle drop, and blocks generic transfers, bindings,
leases, views and host mutation while a job owns the endpoint. The timeout
overflow correction removes panic paths from all four generic wait helpers.
All available CPU/CUDA workspace, targeted RTX 3050, CUDA smoke, and
static/provenance checks pass; remaining non-runs and pre-existing lint limits
are recorded above.
