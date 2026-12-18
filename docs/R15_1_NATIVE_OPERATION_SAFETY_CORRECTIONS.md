# R15.1 — Native operation safety corrections

Status: **implemented and validated for the stated CPU/mock/child and safe
RTX 3050 scope (2026-12-18)**.

This record closes the R15.1 corrective work against the prior R15 audit
verdict (`R15 not verified`). R15 and R15.1 add the additive
`GPU_SAFETY_CONTRACT_VERSION = 1` contract while preserving the public R13/R14
contract versions, existing C layouts and the unchanged 12-patch / 29-file
native series. RAMforge remains pinned to
`52dd15a949915c27042aa3f603487ee4bf8dffba`; no RAMforge adoption or integration
is claimed.

- Public base: `c35f08b23c0b8c5105e31c4d62f1b943f4cfe298` (R13/R14 code baseline
  `52dd15a949915c27042aa3f603487ee4bf8dffba` preserved)
- R15 implementation commits: `75b7562`, `a7eacbb`, `7bc2000`, `e39fa9a`,
  `f4241a2`
- R15.1 corrective commits: `78462ae`, `3a1f917`, `b79288b`, `42eaa91`,
  `06a4ba0`, `134c729`
- R13/R14 public contract versions and existing C layouts preserved; R15 adds
  `GPU_SAFETY_CONTRACT_VERSION = 1` additively; R15.1 makes no further public
  API or functional milestone expansion.

## Per-finding record

| Finding | Original defect confirmed in current source | Correction | Regression test / evidence | Status |
|---|---|---|---|---|
| **C1** event destroy swallows synchronization failure | `fgpu_event_destroy` discarded the `cuEventSynchronize` result and could destroy/erase an event while completion was uncertain; Rust `GpuEvent::destroy`/`Drop` did not latch an uncertain destroy error. | Native event destroy now checks/records `cuEventSynchronize` (and context/destroy errors) before destroying or erasing anything, returns an error and quarantines the device. Rust `destroy`/`Drop` record uncertain errors and poll transitions through `RuntimeInner`. | `gpu::safety::tests::event_destroy_native_failure_latches_process_in_child` (Rust latch on native destroy refusal after forced local quarantine); C++ branch reviewed; no hardware fault injection seam added. | **Fixed** |
| **C2** missing latch/quarantine propagation | `GpuRuntime::submit_transfer`, stream release/Drop, event record/wait/elapsed/info/destroy and runtime shutdown/Drop could ignore uncertain errors; poll-driven native quarantine (`fgpu_stream_synchronize`, event query/synchronize, transfer submit, runtime destroy) could leave Rust process state unlatched; operation wait context failure did not quarantine the operation; completion-fence failures were not recorded. | Added `RuntimeInner` native-safety snapshot/transition checks and uncertain-result helpers; all affected wrappers latch from native failure records or poll transitions; native wait context failure and device-quarantined poll mark operations quarantined with timestamps; `record_completion_or_drain` records post-submission failure and latches. | Child tests: `poll_quarantine_transition_latches_process_in_child`, `event_destroy_native_failure_latches_process_in_child`, `completion_fence_failure_latches_and_quarantines_session_in_child`; existing latch/CPU tests remain green. | **Fixed** |
| **C3** completion drain bypass / premature release | `record_completion_or_drain` called admission-gated `session.synchronize()` as a fallback, ignored its error, then callers dropped output/input leases and tensors although completion was unproven; `GpuPagedKvCopyOperation::Drop` could leave a still-pending copy leaked without entering `Failed`. | Removed the gated synchronize fallback; post-submission fence failure records/latches and callers retain all owned outputs, inputs/tensors and leases until process exit (including cloned K/V/Q handles where not in the output history). Paged-copy Drop marks a still-pending operation failed and retains ownership. | `completion_fence_failure_latches_and_quarantines_session_in_child`; source/test inspection of streaming/expert/paged-KV callers; existing async retension test; no destructive GPU event-interop failure injection performed. | **Fixed** |
| **C4** public Backend/Graph/session bypass | `Backend::open_device`, `Backend::synchronize`, `Graph::compute`, `Plan::compute`, eager tensor ops, tensor transfers and `GpuGgmlSession` host transfers could invoke GPU work after the process latch; `session.backend()` exposed that path. | Added non-CPU execution gating on `BackendInner`, `Backend::open_device`, `Graph::compute`, `Plan::compute`, `runtime::finish_impl`, Tensor allocation/transfer/fill/copy methods and session host transfers; `synchronize` becomes a no-op for non-CPU backends after quarantine while CPU remains usable. Public `backend()` borrow remains for compatibility but executing methods are gated. | Extended `process_latch_preserves_cpu_context_and_blocks_gpu_model_load` child test covers CPU tensors/Graph/Plan still working, fake GPU `Backend::open_device` refusal, and `ensure_device_execution_allowed` CPU/GPU behavior. | **Fixed** |
| **H1** Context mutators not fully gated | `paged_kv_configure`, `paged_kv_register_blocks`, `paged_kv_unregister_block`, `paged_kv_set_sequence`, `paged_kv_remove_sequence` and `set_dispatch_observer` could mutate native state after context quarantine. | Added `ensure_usable()` to the paged-KV synchronized-mutation gate and before dispatch observer synchronize/native mutation. | `context::tests::quarantined_context_refuses_paged_kv_and_dispatch_mutators` child test exercises all six mutators on a quarantined page-enabled context. | **Fixed** |
| **M1** copy/operation counter drift | Repeated `mark_failed` on paged-KV copy operations re-quarantined the retained operation lease and incremented metrics; `transfer_reports` lacked a Failed guard; `safety().retained_transfer_operations` reported 0 while pending instead of the two retained transfer handles; `GpuAsyncOperation::mark_failed_with` lacked an idempotent guard; `NativeStreamingOperationLease::quarantine` incremented on each call. | Made failure marking/quarantine idempotent for async operations, operation leases and paged copy operations; Failed copy reports return a cached error without re-quarantine; retained transfer count is 2 while pending/failed and 0 after completion. | `gpu::paged_kv::tests::failed_copy_operation_quarantines_once_and_guards_reports` (child process), `native_streaming::tests::operation_lease_quarantine_is_idempotent_and_updates_resource_safety`. | **Fixed** |
| **M2** resource observation / registry safety | `NativeStreamingRegistry::resource_safety` ignored process-latch quarantine; streaming observation under a process latch undercounted quarantined live resources; Registry Drop only special-cased its own quarantine; native operation failure timestamp used `submit_ns` and failed-operation query/cancel could expose stale `g_last_cuda_result`. | Resource safety and streaming observations now include process-latch health/failure/counts; Registry Drop holds cores under process latch too; native operations store wall-clock failure observation time, reset/propagate raw CUDA result consistently, and mark device-quarantined pending ops failed. | `native_streaming::tests::process_latch_quarantines_streaming_resource_observation_in_child`; RTX 3050 `gpu::safety::tests::cuda_failed_operation_timestamp_is_wall_clock_not_submit_time_in_child` (local quarantine hook, no hardware fault injection). | **Fixed** |
| **L1** ownership omission on quarantined Context Drop | Quarantined `Context::Drop` leaked native context/GPU stores/observers but dropped `paged_kv_state`, freeing host block allocations whose raw pointers the leaked native context still references. | `Context::Drop` now forgets `paged_kv_state` with the rest of the quarantined ownership. | H1 child test populates `paged_kv_state` and drops the quarantined context through the new branch; allocation-free observation of a leak is not directly instrumented, so this is verified by code path plus source review. | **Fixed** |
| **L2** timestamps/diagnostics semantics | Operation failure `observed_ns` copied the steady-clock submission timestamp instead of wall-clock observation time; failed-operation query/cancel left `g_last_cuda_result` stale. Native manual failure paths also lacked explicit failure timestamps. | Added `failure_observed_ns` set at failure detection (wall-clock Unix ns) across operation failure paths and used by `fgpu_operation_safety_get`; failed operation query/cancel reset `g_last_cuda_result` to the failure code only for CUDA-driver causes, otherwise 0. | RTX 3050 ignored test `cuda_failed_operation_timestamp_is_wall_clock_not_submit_time_in_child` passed: failed operation timestamp differs from submit time and is Unix wall-clock ns; last raw CUDA result is 0 for non-CUDA-cause quarantine. | **Fixed and CUDA-verified** |

## Validation evidence (classification)

Evidence is under
`docs/evidence/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS/`:

- `workspace_cpu_summary.log`: `FORGE_LLAMA_DIR=<native-pin-checkout>
  FORGE_LLAMA_BUILD_DIR=build cargo test --workspace --locked` — **531 passed,
  0 failed, 68 ignored** across 59 test-binary summaries (lib tests: 175
  passed, 2 ignored). The ignored count includes the new opt-in CUDA test and
  pre-existing hardware-dependent tests.
- `clippy_strict.log`: `cargo clippy --workspace --all-targets --locked -- -D
  warnings` — passed; `cargo fmt --all -- --check` — passed.
- `cpu_r151_regression_tests.log`: named R15.1 CPU/child regression results;
  process-latch tests run in child processes so CPU-only suites remain
  unaffected.
- `cuda_operation_timestamp.log`: RTX 3050 (driver 620.85.02, 3790 MiB
  visible) opt-in L2 test — **1/1 passed**; uses the existing hidden
  `fgpu_test_force_device_quarantine` test seam after an asynchronous
  submission; no hardware reset/device-loss or destructive fault injection.
- `cuda_regression_suites.log`: normal-path RTX 3050 regressions — 
  `gpu_foundation_cuda` 7/7, `gpu_backend_cuda_real` 1/1,
  `cuda_dense_streaming_real` 2/2, `cuda_expert_streaming_real` 3/3,
  `cuda_async_real` 3/3, `cuda_deferred_release_real` 2/2,
  `cuda_paged_kv_ownership_real` 3/3.
- `cuda_paged_kv_real.log`: normal-path RTX 3050 — **4/4** non-model-env tests
  passed (the Qwen2.5 external-model test was excluded by its documented
  environment requirement; no model was downloaded).

No new native patch was added; the native pin/patch series remains `v0.5.0`
`7fe450e…`, **12 patches / 29 changed files**. No public API expansion or
contract-version bump occurred beyond the additive R15 safety contract. No
RAMforge, RAMforge Studio or dependency checkout was modified, and no RAMforge
pin update or downstream adoption is claimed.
