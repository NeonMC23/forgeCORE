# FC-N15 — ExpertStreaming lifecycle integrity and async readiness

**Campaign:** FC-N15 (forgeCORE-only follow-up on local FC-N14 branch).
**Date:** 2026-12-23.
**Starting point:** `campaign/fc-n14-expert-registration` HEAD
`2ce951d0c52d4ee274589009e0d215b6aa810772`; public `main`
`a0a826abae9d2b7d087082cbdada5a8239b689ff`; upstream pin
`517de4be6d22b2a9d6612a384d8d4520ba519cd5` (`b13531`).
**Status:** local implementation and validation complete; **not pushed/published**;
no public issue, Project or RAMforge state was modified during implementation.
**Manual validation: NOT TESTED.**

## 1. Scope and review method

The complete ExpertStreaming lifecycle was traced from public Rust entry points
(`GpuExpertStreaming`, `Context::gpu_expert_*`, `GpuExpertDemandExecution`) through
the native model/context streaming registry, callback windows, leases,
retention, deferred release, shutdown and teardown. FC-N14 registration,
defensive store rollback and stream-FFI guard guarantees were independently
rechecked as part of the broader review; no FC-N14 regression was found.

Every failure path was classified by practical consequence: memory safety /
invalid GPU access, ownership / generation / state consistency, recoverability
and cleanup, and lower-priority diagnostics. Confirmed defects were corrected;
unreachable or out-of-scope boundaries are listed explicitly in §8.

## 2. Lifecycle architecture and guarantees after FC-N15

- **Single model-level owner:** one `Context` owns model-level GPU expert
  streaming at a time (`ModelInner` ownership lease). A second context receives
  `GpuError::Busy`; clean owner teardown releases the lease so a later context
  can open it. Leaked/quarantined teardown deliberately retains ownership.
  Read-only other contexts remain possible, but cannot create a second
  `ExpertStore` over the model-scoped native registry.
- **Registration:** all fallible Rust checks (descriptor, layout, device/pointer,
  tensor-spec consistency, slice metadata, registry shutdown/duplicate/released
  generation/bound-table metadata, FFI C-string conversion) run before native
  `llama_context_stream_register_resource`. Native success is followed by an
  infallible Rust commit; native failure leaves all Rust state and caller buffer
  view untouched. Policy is unchanged: failed attempts do not consume
  resource IDs/generations.
- **Native FFI boundaries:** the stream wrappers use the FC-N14 templated
  `llama_stream_ffi_guard`. The CUDA proc called directly across the Rust C ABI
  (`ggml_backend_cuda_buffer_from_expert_ptrs`) now contains all C++ allocations
  in `try/catch`, frees a partially constructed context on failure and returns
  `nullptr` instead of throwing across C.
- **Binding/unbinding:** every mutation validates Rust state first, snapshots
  the complete tensor binding group, then applies native per-resource calls.
  On mid-group failure both native and Rust are compensated in reverse order.
  Only a fully successful compensation returns the original error; an incomplete
  compensation latches a terminal safety quarantine (registry health +
  process restart) and returns a combined `Internal` error. The context cannot
  continue or free payloads against a divergent native/Rust binding state.
- **Demand callbacks:** binding snapshots are recorded only after the first
  successful mutation of a tensor in a window (pre-window state preserved).
  Window ownership metadata is removed only after the store is available.
  Cleanup attempts every restore/unbind/release step and reports all failures;
  errors/panics/cancellations still abort decode and retain metadata when a
  cleanup step cannot be proven.
- **Release model-level:** all fallible Rust checks (live exact generation,
  expert kind, unbound model resource, slice/spec metadata) run before
  `sync_from_native`. Native consumption counters are synchronized, then native
  unregister runs, then the Rust registry/metadata commit is infallible
  (`release_prevalidated` / `release_with_completion_prevalidated`). No native
  unregister is followed by a recoverable Rust error. A released exact
  generation remains rejected; a fresh generation succeeds.
- **Runtime store:** `NativeStreamingRegistry` rejects registration, binding and
  unbinding once quarantined (registry or process latch). Removing a bound
  resource by release advances the store `binding_generation`, invalidating
  stale expected-generation callers. Release with deferred completion keeps
  exact-generation identity and destruction semantics.
- **Shutdown/teardown:** `ExpertStore::request_shutdown` releases live
  resources and clears slice/spec metadata only when shutdown is actually
  recorded. Model-context cleanup verifies that every observed live resource was
  released, unbinds/unregisters newest-first and fails closed (Context retained,
  native context not freed) on any failure. `Context::drop` rechecks quarantine
  after teardown synchronization (which can run release callbacks) and leaks all
  native/Rust owners rather than touching uncertain state. Teardown that reaches
  `llama_free` releases the model-level owner lease.
- **Adjacent API isolation:** the R11.8 CPU weight-streaming mutation API
  (`streaming_register_*`, `streaming_bind_*`, `streaming_unbind_*`,
  `streaming_unregister_*`) rejects GPU-offloaded models with `Unsupported`;
  read-only `streaming_resources`/`streaming_state` remain available. This
  prevents bypassing the GPU `ExpertStore` identity/binding/release state.
- **Async execution:** standalone `mul_mat_id_selected_async` retains its
  operation/read leases, tensors and completion fence in `GpuAsyncTensor`.
  Selected-expert consumption is now recorded by the operation lease only when
  the completion fence proves completion (exactly once); failed/quarantined
  operations record zero consumption. Deferred release and registry shutdown
  while the handle is pending keep the payload alive and still account
  consumption at eventual completion. Existing synchronous `mul_mat_id_selected`
  keeps its post-success consumption accounting.

## 3. Findings and dispositions

| ID | Severity | Finding / root cause | Disposition |
|---|---|---|---|
| FC-N15-F01 | High (state consistency) | `ContextGpuExpertStreaming::release_expert_buffer[_with_completion]` ran native unregister before a fallible `ExpertStore::release*`; a post-native Rust error would orphan native state, and `sync_from_native` silently ignored same-id/different-generation conflicts. | **Fixed.** Preflight release (live exact generation, expert kind, unbound requirement, slice/spec metadata), explicit native/Rust ordering, infallible prevalidated registry/store commit; same-id stale-generation sync now returns `Internal`. |
| FC-N15-F02 | High (state consistency / invalid GPU access risk) | Model bind/unbind compensation ignored every rollback native/store status; an incomplete rollback returned only the original error and left the context usable with divergent native `expert_data` slots vs Rust bindings. Demand snapshots were also taken before failed mutations. | **Fixed.** Every compensation step is attempted and recorded; incomplete compensation returns a combined `Internal`, quarantines the registry and latches process restart. Demand snapshots are committed only after successful mutation. Unit fake-backend tests cover successful and failed compensation (child process for quarantine). |
| FC-N15-F03 | High (ownership / cross-context corruption) | Native expert resources/bindings are model-scoped, while the safe `ExpertStore` was context-scoped. Two contexts could open model-level streaming, bind over each other's slots, and fail cleanup/release with diverged mirrors. | **Fixed.** Model-level single-owner lease (`GpuExpertStreamingOwner`) with busy rejection and clean-teardown release; leak/quarantine paths retain ownership. Unit owner test and RTX 3050 second-context/reopen test. |
| FC-N15-F04 | High (invariant bypass) | R11.8 CPU weight-streaming bind/unbind/unregister methods only called native model APIs, so they could mutate GPU external expert resources without updating `ContextGpuExpertStreaming`; GPU model registration was rejected natively but mutation of registered resources was not. | **Fixed.** CPU weight-streaming mutations now reject GPU-offloaded models with `Unsupported` before native calls; read/query APIs unchanged. Unit guard test + RTX 3050 cross-API rejection test. |
| FC-N15-F05 | High (FFI safety/leak) | `ggml_backend_cuda_buffer_from_expert_ptrs` is invoked directly via a Rust function pointer; `ggml_backend_cuda_buffer_type`/`new`/`std::vector::assign`/`ggml_backend_buffer_init` could throw `std::bad_alloc` or `length_error` across the C ABI and leak a partially built context. | **Fixed in native patch 0010.** Entire allocation path is inside `try/catch`; catch deletes any context and returns `nullptr`. Deterministic CUDA-build harness fails all 3 allocation points and checks non-escape, null return, exact-pointer recovery and zero leaked C++ allocations. |
| FC-N15-F06 | Medium (completion semantics) | Async expert consumption was incremented after fence creation (before GPU completion), included a post-fence fallible accounting loop and could count failed/uncertain work. | **Fixed.** `GpuAsyncOperation` optionally records lease consumption only on proven completion; `mul_mat_id_selected_async` uses it. Failed child test asserts zero consumption; CPU contract test verifies pending=0, completed=1 once, deferred-release and shutdown-while-pending accounting; RTX async suite passes. |
| FC-N15-F07 | Medium (generation semantics) | Releasing a bound resource removed the binding but left `binding_generation` unchanged; a stale expected-generation binder could still mutate after the binding set changed. | **Fixed.** Bound release advances registry/store `binding_generation` and records it on the release outcome; stale expected generation rejects with `StaleGeneration`. Unit and dense-RTX regressions updated/added. |
| FC-N15-F08 | Medium (fail-closed admission) | A quarantined registry still accepted registration, bind and unbind; only lease acquisition/begin-operation checked quarantine. | **Fixed.** `validate_registration`, `bind_group`, `bind_expert_group_replacing` and `unbind_group` reject `Busy` when registry or process quarantine is active; release remains allowed for retiring owned resources. Unit test added. |
| FC-N15-F09 | Medium (cleanup integrity) | Demand release trampoline removed window resource metadata before acquiring the store; a failed borrow discarded the only tracking record. Cleanup reported only the first error and non-missing observation errors were silently skipped. | **Fixed.** Window state is removed only after the store borrow succeeds; cleanup attempts all steps and reports every failure with reasons; non-missing observation errors are surfaced. Existing RTX failure/panic/release/rollback suites pass. |
| FC-N15-F10 | Medium (teardown safety) | `Context::drop` checked quarantine only before `llama_synchronize`; release callbacks during teardown sync could latch quarantine and teardown would continue mutating/freeing. Cleanup ignored the shutdown release count; `ExpertStore::request_shutdown` left slices/specs behind. | **Fixed.** Drop rechecks quarantine after synchronization and leaks all owners if latched. Cleanup verifies `request_shutdown` released all observed resources. ExpertStore shutdown clears metadata when shutdown is recorded. Unit tests added. |
| FC-N15-F11 | Low (diagnostics) | Read-lease acquisition failure in `mul_mat_id_selected[_async]` discarded the underlying `GpuError`. | **Fixed.** Error now preserves the selected resource ID and cause. |

FC-N14 follow-up verification: preflight/commit split, defensive `ExpertStore`
rollback (`specs` cleanup/preservation), and the templated stream FFI guard are
present and covered by the passing FC-N14 tests and new FC-N15 regressions. No
additional registration-ordering defect was found.

## 4. Tests added or extended

- `crates/forge-core/src/native_streaming.rs`:
  `quarantined_registry_rejects_registration_and_binding_mutations`,
  `prevalidated_release_commits_fallible_preconditions_without_post_mutation_failure`,
  updated bound-release generation assertions in
  `bind_replacement_generations_and_id_reuse`.
- `crates/forge-core/src/gpu/expert.rs`: five new `ExpertStore`/binding tests:
  `expert_store_release_preflight_and_prevalidated_commit_clean_metadata`,
  `expert_store_shutdown_clears_metadata_and_blocks_new_registration`,
  `context_bind_rollback_restores_native_and_rust_binding`,
  `context_unbind_rollback_restores_native_and_rust_binding`,
  `context_bind_rollback_failure_quarantines_registry_in_child`.
- `crates/forge-core/src/gpu/async_exec.rs`:
  `completion_consumption_is_recorded_once_after_proven_completion` (includes
  deferred release and registry shutdown while pending) and zero-consumption
  assertion in the existing failed-operation child test.
- `crates/forge-core/src/model.rs`:
  `gpu_expert_streaming_owner_is_single_owner_and_releasable`.
- `crates/forge-core/src/context/streaming.rs`:
  `cpu_weight_streaming_mutations_are_rejected_for_gpu_models`.
- `crates/forge-core/tests/cuda_expert_streaming_real.rs`:
  `native_cuda_model_expert_lifecycle_owner_release_and_cross_api_guard`
  (second-context Busy, bound-release preflight, CPU-API rejection, stale
  generation, release, clean owner teardown and successor open).
- `crates/forge-core/tests/cuda_dense_streaming_real.rs`: updated stale/current
  binding-generation unbind expectations after bound release.
- `tools/native_cuda_expert_buffer_alloc_test.cpp` +
  `scripts/test-native-cuda-expert-buffer-alloc-failure.sh`: deterministic
  allocation-failure coverage for the CUDA expert pointer-table proc.

## 5. Validation results and evidence classes

Commands were run with native source at `/var/tmp/forge-n22/native` (branch
`n23-expert-lifecycle`), CPU build `build-clean`, CUDA build `build-cuda`; the
RTX 3050 runs used the CUDA build with the matching CUDA runtime library path.
Logs are under `logs/`.

| Check | Evidence class | Result | Log |
|---|---|---|---|
| `native_patches.py hash-check` | Source/patch integrity | **14 patch hashes verified** | `logs/hash_check.log` |
| `verify-applied /var/tmp/forge-n23/pin/src` | Patch integrity | **all 30 applied files match manifest** | `logs/verify_applied.log` |
| `verify-series /var/tmp/forge-n23/pin/src` | Clean replay | **14 patches reproduce 30 files from b13531** | `logs/verify_series.log` |
| `verify-native-pin.sh` | Pin/manifest integrity | **pin `517de4be...` verified** | `logs/verify_native_pin.log` |
| Native CPU build `cmake --build build-clean --target llama` | Compile/link | **passed** | `logs/native_cpu_build.log` |
| Native CUDA build `cmake --build build-cuda --target llama` | Compile/link | **rebuilt CUDA `ggml-cuda.cu`/library and `llama`; passed** (compile tail and final up-to-date run) | `logs/native_cuda_build_compile_tail.log`, `logs/native_cuda_build.log` |
| CUDA expert buffer allocation harness | Deterministic FFI failure injection (RTX/CUDA library) | **PASS, 3 failing allocation points, no exception/leak** | `logs/native_cuda_expert_buffer_alloc.log` |
| Stream FFI allocation harness (CPU + CUDA build) | Deterministic FFI failure injection | **PASS / PASS** | `logs/native_stream_ffi_alloc_cpu.log`, `logs/native_stream_ffi_alloc_cuda_build.log` |
| Paged-KV allocation harness regression | Deterministic failure injection | **PASS** | `logs/native_paged_kv_alloc.log` |
| `gpu::expert::tests` | Deterministic CPU unit | **11 passed / 0 failed** (includes child-process quarantine) | `logs/expert_store_unit_tests.log` |
| Workspace `cargo test --workspace --locked` (CPU build, Rust 1.100.1) | Deterministic CPU integration/unit | **555 passed / 0 failed / 80 ignored** (top-level test-binary summaries; nested child-process summaries excluded) | `logs/workspace_cpu.log` |
| Workspace tests (CPU build, MSRV Rust 1.88.0) | Deterministic CPU/MSRV | **555 passed / 0 failed / 80 ignored** | `logs/workspace_cpu_msrv.log` |
| Workspace tests (CUDA build) | Deterministic CPU under CUDA build | **555 passed / 0 failed / 80 ignored** | `logs/workspace_cuda_build.log` |
| `cargo fmt --all -- --check` | Formatting | **passed** | `logs/fmt_check.log` |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | Static analysis | **passed** | `logs/clippy_strict.log` |
| `RUSTDOCFLAGS=-D warnings cargo doc --workspace --no-deps --locked` | Documentation compile | **passed** | `logs/rustdoc.log` |
| `scripts/check-docs.sh` / `scripts/check-fixtures.sh` | Docs/fixtures | **663 links/142 files, 0 missing / fixtures OK** | `logs/check_docs.log`, `logs/check_fixtures.log` |
| RTX 3050 `cuda_expert_streaming_real` | Hardware CUDA | **7 passed / 0 failed** (includes new lifecycle/owner/cross-API test) | `logs/hw_cuda_expert_streaming_real.log` |
| RTX 3050 `cuda_expert_demand_streaming_real` | Hardware CUDA | **5 passed / 0 failed** (expected deliberate panic text in injected-panic test) | `logs/hw_cuda_expert_demand_streaming_real.log` |
| RTX 3050 `cuda_async_real` | Hardware CUDA | **3 passed / 0 failed** | `logs/hw_cuda_async_real.log` |
| RTX 3050 `cuda_deferred_release_real` | Hardware CUDA | **2 passed / 0 failed** | `logs/hw_cuda_deferred_release_real.log` |
| RTX 3050 `cuda_dense_streaming_real` | Hardware CUDA | **2 passed / 0 failed** | `logs/hw_cuda_dense_streaming_real.log` |

Hardware device in logs: NVIDIA GeForce RTX 3050 Laptop GPU, compute capability
8.6, 3790 MiB VRAM. Targeted RTX 3050 total: **19 passed / 0 failed**.

Evidence classes are kept separate: deterministic CPU unit/integration tests,
deterministic allocation-failure harnesses, compilation/native patch integrity,
and RTX 3050 hardware CUDA tests. The workspace CPU count includes ignored
hardware tests (80 ignored). Manual validation, real-model inference,
NemoChonk, multi-GPU, CUDA driver/device-loss recovery and general fault
injection were **not tested**; no claim is made for them.

## 6. Native patch and manifest changes

- Upstream pin unchanged: `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (`b13531`).
- Series unchanged at **14 patches / 30 changed files**.
- Manifest SHA-256 changed from
  `f496f358c815475f6216991f1b5ef0d6eb0d9a6303e37de510f8cafa811af56a` to
  **`c6a3ac772b6828d941c0095bb9c30700a15397338966987d911af40b3866aa9c`**.
- Patch `0010` (`8da8041fb8377934b87772a8e2f162210885edab55f3a10deb7d5778007df828`)
  now contains the try/catch cleanup around
  `ggml_backend_cuda_buffer_from_expert_ptrs`.
- Patches `0011`–`0014` were regenerated for downstream
  `ggml-cuda.cu` blob index/hunk-line-offset updates (their `+/-` payloads are
  unchanged):
  `0011` `b4e80123...`, `0012` `fc64f976...`, `0013` `80d2fabc...`,
  `0014` `66396433...`.
- Applied `ggml/src/ggml-cuda/ggml-cuda.cu` SHA-256:
  `364cb4f63945a7dbbd745fed4b6ba46510f7d1565ff893f60f3ab38c82778e82`.
- No other applied file changed. No public Rust API, C ABI, data layout or
  contract version changed.

## 7. Async readiness assessment

### Guaranteed now for ExpertStreaming

- Exact `(resource_id, resource_generation)` identity, duplicate live-ID
  rejection, released-exact-generation history rejection and fresh-generation
  retry; one model-level owner context prevents cross-context store clobbering.
- Payload retention across asynchronous execution via operation/read leases,
  tensor history retentions and deferred release; completion handles are bound
  to exact generations and survive ID reuse.
- Async `MUL_MAT_ID` consumption is recorded only after the completion fence is
  proven complete; a failed/quarantined operation records zero consumption and
  retains resources/leases until process restart. Registry shutdown/deferred
  release while an operation is pending preserves the payload and accounting.
- Release ordering is preflight-before-native with infallible Rust commit;
  binding compensation is complete or fail-closed quarantine; cleanup/teardown
  errors are surfaced and fail closed.
- Direct ExpertStreaming CUDA pointer-table FFI cannot leak a C++ exception
  across the Rust C ABI.

### Still required before an asynchronous pipeline

1. **New additive async transfer-job contract:** owned/leased pinned host
   staging + external device destination + explicit stream/event ordering +
   completion handle, separate from the synchronous callback contract. This
   campaign does not implement queued H2D jobs, overlapped prefetch/decode or
   scheduler policy.
2. **Completion/failure semantics for the remaining async primitives:**
   dense/paged async accounting and transfer byte counters are still
   enqueue-time (`FC-ASYNC-F04`); pending transfer source/destination ownership
   (`F01`), job identity/epoch (`F02`), cancellation state machine (`F03`),
   bounded terminal history (`F05`), job-aware runtime shutdown (`F06`), event
   ownership validation (`F07`) and device-loss/fault-injection policy (`F09`)
   remain open. ExpertStreaming async consumption is closed by this campaign,
   but the other primitives are not.
3. **Publication boundary:** completion proof must precede mutation; binding
   publication remains a synchronous owner-thread step under the sole
   active/inflight context rule. There is no native single-call group atomicity
   (`B3`/`D03`); concurrent cross-thread or multi-context mutation is excluded.
   Raw C ABI model-scoped mutation remains caller-serialized; the safe Rust
   owner lease does not replace a native owner check.
4. **Paged-KV/async blockers:** populated model paged-KV fork (`B1`), generic
   `Context::memory()` surgery while GPU paged KV is active (`B2`), COW
   spare-byte/sequence rollback and NemoChonk/MXFP4 provider coverage remain
   separate prerequisites.
5. **Consumer policy and evidence:** RAMforge owns scheduling/cache/admission,
   budgets, prefetch/eviction policy and pin adoption; a real artifact,
   hardware failure-injection matrix and manual validation remain required.

**Concrete next engineering milestone:** define and version an additive
**Async Expert Transfer Job** provider primitive (owned pinned staging and
device destination, completion-fence ownership, completion-time accounting,
explicit failure/retention semantics) without implementing the RAMforge
scheduler/policy; pair it with bounded operation history and dense/paged
completion-time accounting. Overall async pipeline verdict remains **Go with
prerequisites / No-Go for implementation today**; `ASYNC_PIPELINE_READINESS.md`
has the dated FC-N15 addendum.

## 8. Remaining risks, boundaries and untested behavior

- **Adjacent non-expert FFI proc:** `ggml_backend_cuda_buffer_from_device_ptr`
  (dense R12.2 path, patch 0009) still has a pre-existing allocation-exception
  boundary without the FC-N15 try/catch treatment. It is outside the
  ExpertStreaming subsystem and was not modified; treat as a follow-up finding.
- **Raw C ABI multi-context mutation:** the native model registry is
  model-scoped with no native owner-context field; direct C callers remain
  responsible for serialization, while the Rust `Context` enforces a single
  owner. No raw-C concurrency claim is made.
- **Release callback error during a native void `synchronize()`:** Rust records
  the cleanup error and now fails closed on teardown/cleanup; the native
  `llama_synchronize` C API cannot return the callback status. Live decode
  abort paths surface the recorded error through typed decode errors.
- **No device-loss / driver-failure validation:** rollback-failure quarantine,
  allocator failure, wrong generation and deterministic store failures are
  tested; hardware CUDA allocation failure, physical cleanup failure and CUDA
  driver/device-loss recovery are not hardware-injected.
- **No real-model/NemoChonk/multi-GPU/manual validation.** F32 tiny-qwen2moe is
  the hardware scope; quantized/F16/BF16 expert parity and arbitrary models are
  not claimed.
- **No async pipeline implementation:** no async job API, scheduler, overlap,
  live in-flight cancellation or production readiness claim.
- **Manual validation: NOT TESTED.**

## 9. Git and evidence state

- Branch: `campaign/fc-n15-expert-lifecycle`.
- Implementation commit: `298539da0e051835592a328907023e25a883c833` —
  `fix(expert-streaming): harden lifecycle ownership, rollback, release and async accounting`.
- Evidence/docs commit follows on the same branch (HEAD); see final report for
  exact HEAD.
- Public `origin/main` remains `a0a826abae9d2b7d087082cbdada5a8239b689ff`;
  changes are local/unpublished; worktree is clean after the evidence commit.
- No public issue/Project/Hub/RAMforge modification was performed.
