# NIGHT-CUDA-DEMAND-STREAMING-2026-12-19 — forgeCORE callback CUDA demand and fallback evidence

Campaign: **NIGHT-CUDA-DEMAND-STREAMING — RAMforge × forgeCORE** (`NIGHT-CUDA-DEMAND-STREAMING-2026-12-19`).  
Repository: `NeonMC23/forgeCORE` (forgeCORE only; no RAMforge/Studio/root-Forge edits).  
Public base before this campaign: `98dfd56e73ace4dd47bbe22f1877c5af538b28ca`.  
Exact published forgeCORE commit: reported in forgeCORE tracking issue https://github.com/NeonMC23/forgeCORE/issues/3 and Hub contract registry after safe push.  
RAMforge public `main` observed read-only: `40f3a29422df865ac798a7335f78c32735f336fa`; dependency pin remains R14 `52dd15a949915c27042aa3f603487ee4bf8dffba` (unchanged; no pin change/adoption claimed).  
forgeCORE tracking/handoff issue: https://github.com/NeonMC23/forgeCORE/issues/3  
Related RAMforge handoff: https://github.com/NeonMC23/RAMforge/issues/10 (issued requirements).

## Environment and classification

- Rust/Cargo `1.100.1`.
- Native pin: llama.cpp/ggml `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`; ordered series **13 patches / 29 changed files** after adding `0013-expert-fallback-coverage-counters.patch`.
- Build: CPU `FORGE_LLAMA_BUILD_DIR=build`; CUDA `FORGE_LLAMA_BUILD_DIR=build-cuda`; cached CUDA/runtime libraries from the existing toolchain.
- GPU: NVIDIA GeForce RTX 3050 Laptop GPU, compute capability 8.6, driver `620.85.02` (`nvidia-smi` reports 4096 MiB total; CUDA init logs report 3790 MiB visible).
- Model: committed synthetic F32 `tiny-qwen2moe.gguf` (2 MoE layers, 6 routed tensors, 4 experts each / 24 total). No model downloads; no hardware fault-injection/reset; manual validation **NOT TESTED**.
- Classification: native CPU/default tests; opt-in normal-path RTX 3050 hardware tests; no simulated/blocked evidence is presented as hardware success. No quantized/F16/BF16 callback or real-model (non-fixture) hardware validation.

## Implemented design and changes

- `crates/forge-core/src/gpu/expert_demand.rs` + `context/gpu_expert.rs`:
  additive callback-scoped CUDA demand contract:
  - `GpuExpertDemandHandler`, `GpuExpertDemandExecution<'_>`, `GpuExpertUploadReport`,
    `CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION = 1`;
  - `Context::{set_gpu_expert_demand_handler, clear_gpu_expert_demand_handler}`;
  - callback-scoped `device`, `allocate_device_buffer`, synchronous targeted
    `upload_host_bytes` (temporary pinned staging + default-stream H2D wait),
    `register_expert_buffer`, `bind_expert_group`, `unbind_expert_group`,
    `unbind_expert_buffer`, `release_expert_buffer`,
    `release_expert_buffer_with_completion`, `resource_observation`,
    `resources`, `state`, `bound_expert_ids`, `fallback_observation`.
- `crates/forge-core/src/streaming.rs` + `context/streaming.rs` + `gpu/expert_demand.rs`:
  `EXPERT_FALLBACK_CONTRACT_VERSION = 1`,
  `ExpertFallbackObservation`, `ExpertFallbackTensorObservation`,
  `Context::expert_fallback_observation`,
  `StreamingExecution::fallback_observation`,
  `GpuExpertDemandExecution::fallback_observation`.
- `crates/forge-core/src/gpu.rs`: internal `GpuRuntime::from_inner` views are
  non-owning so temporary internal views (notably callback H2D upload) cannot
  shut down the shared R12.0 runtime; only the original public runtime handle
  shuts down on drop.
- Native patch `patches/0013-expert-fallback-coverage-counters.patch`:
  - tracked routed-expert slot tables carry per-slot fallback counters;
  - all routed tensors get tracking tables on first expert stream resource
    registration;
  - CPU `ggml-cpu.c`, repack and IQP `MUL_MAT_ID` paths and CUDA synchronized
    `MUL_MAT_ID` increment a slot's counter only when that slot executes
    (external resource consume counter when bound; fallback counter when
    model-storage fallback); CUDA tracked tables take the synchronized
    `MUL_MAT_ID` path and bypass fast fusion/graph paths so fallback is counted;
  - additive C API `llama_context_expert_fallback_state`,
    `llama_context_expert_fallback_tensor_count`,
    `llama_context_expert_fallback_tensor_info`.
- Existing R11.8/R12.3/R13/R14/R15 public contract versions and C struct
  layouts are unchanged; native series remains 29 changed files.

## Verification results

| Command / suite | Exit | Result |
|---|---:|---|
| `python3 scripts/native_patches.py hash-check / verify-applied / verify-series` | 0 | **13 patches verified**, clean replay to `v0.5.0` reproduces all 29 changed files (`native_manifest.log`) |
| native CPU + CUDA `make` rebuild | 0 | both builds succeeded after patch 0013 (`native_build_cpu.log`, `native_build_cuda.log`) |
| `sh scripts/check-docs.sh` | 0 | 365 relative links in 65 files, 0 missing (`docs_links.log`) |
| `sh scripts/check-fixtures.sh` | 0 | 28 structural + 5 model fixture hashes OK (`fixtures.log`) |
| `cargo fmt --all -- --check` | 0 | passed (`rustfmt.log`) |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | 0 | passed (`clippy_strict.log`) |
| `cargo test --workspace --locked` | 0 | **533 passed, 0 failed, 72 ignored** across 60 top-level test-binary/doc-test summaries (child-process result lines excluded; `workspace_cpu_summary.log`) |
| `cargo test -p forge-core --test streaming_execution --locked` | 0 | **12/12 passed** incl. full-binding fallback=0 and partial-binding positive fallback/bytes (`streaming_execution.log`) |
| `cargo test -p forge-core --test public_api_contract --locked` | 0 | **6/6 passed** incl. new fallback/upload public types/constants (`public_api_contract.log`) |
| `cargo test -p forge-core --test cuda_expert_demand_streaming_real -- --ignored --nocapture --test-threads=1` | 0 | **3/3 passed on RTX 3050** (`gpu_regressions.log`) |
| `cargo test -p forge-core --test cuda_expert_streaming_real -- --ignored --nocapture --test-threads=1` | 0 | **4/4 passed on RTX 3050** R12.3 regression (`gpu_regressions.log`) |
| `cuda_async_real` (ignored) | 0 | **3/3 passed** (`gpu_regressions.log`) |
| `cuda_deferred_release_real` (ignored) | 0 | **2/2 passed** (`gpu_regressions.log`) |
| `cuda_paged_kv_ownership_real` (ignored) | 0 | **3/3 passed** (`gpu_regressions.log`) |
| `gpu_backend_cuda_real` (ignored) | 0 | **1/1 passed** (`gpu_regressions.log`) |
| `gpu_foundation_cuda` (ignored) | 0 | **7/7 passed** (`gpu_regressions.log`) |
| `cuda_dense_streaming_real` (ignored) | 0 | **2/2 passed** (`cuda_dense_streaming_real.log`) |

## Real RTX 3050 callback evidence (F32 `tiny-qwen2moe`)

### 1. Upload, bind, native consume, parity, corruption, replacement and completion

`native_cuda_callback_scoped_demand_upload_bind_consume_and_parity` (passed):

- 4 callback demand/release windows (two MoE layers × two decodes), execution
  generation positive and monotonic; request layers `[0, 1, 0, 1]`,
  `n_tokens` 2 then 1, selected ids match `n_tokens * n_expert_used`, unique
  experts sorted/deduplicated.
- 28 callback-created resources across windows, including one deliberately
  wrong replacement probe; **27 native external consumptions** and zero
  consumption of the replaced probe. Replaced probe unbound and never consumed.
- Logit parity: GPU `diff_gpu = 0`, CPU `diff_cpu = 0.000015847385`; next-token
  logits GPU `0`, CPU `0.000020736828`.
- Mutating all callback-uploaded slices with a finite `0.5` pattern changes
  logits by `0.04974506`, proving native CUDA `MUL_MAT_ID` consumed the
  callback-uploaded device payload (not model storage or a cached copy).
- Upload reports: `contract_version=1`, matching session device, `offset=0`,
  nonempty `byte_length == host_staging_bytes`; native resource
  `copied_bytes = 0` throughout (explicit upload is accounted separately).
- Validation/rejection in callback: empty upload (`InvalidArgument`),
  out-of-range upload (`SizeMismatch`), stale binding generation
  (`StaleGeneration`), stale resource generation (`StaleGeneration`).
- Replacement: atomic bind of real selected group after probe; good resources
  consumed, probe zero consumed/unbound.
- Release/cleanup: automatic trampoline cleanup tested; explicit manual
  unbind + `release_expert_buffer_with_completion` tested for every manual
  resource with `completion.is_destroyed() == true`; after each decode
  live/bound resources 0, destroyed equals created, R12.0 runtime
  owned/registered/in-flight bytes/operations 0.
- Full callback binding fallback counter remained exactly **0**
  (`fallback_consumptions=0`, `fallback_bytes=0`), proving fallback increments
  only on actual model-storage fallback while external `consume_count` was
  non-zero.

### 2. Failure, panic, release error and sole-context rollback

`native_cuda_callback_scoped_failure_panic_release_and_sole_context_safety` (passed):

- Demand returns error after partial register+bind: decode returns typed error
  containing injected message; no release window recorded; resources rolled
  back; state live/bound/consumed 0; same context retry matches baseline.
- Panic after partial register+bind: caught at FFI trampoline; error contains
  panic detail; resources rolled back; retry matches baseline.
- Release callback returns error: decode aborts; release handler ran once and
  cleanup still retired all resources; retry matches baseline.
- Second active context on same model: callback register rejected with `Busy`
  (sole active/in-flight context rule), no resource created and rollback clean;
  dropping blocker context lets same callback context decode with parity.
- Final runtime owned/registered/in-flight counts zero.

### 3. Native fallback/coverage counters (partial and no-bind)

`native_cuda_callback_scoped_partial_fallback_counters` (passed):

- First decode with 4 tokens, binding one selected expert on only one of the
  three routed tensors per layer:
  - external consumptions = **2** (one bound slice per layer);
  - fallback = **13** consumptions / **6656** bytes, matching exact per-tensor
    expected counts (including unbound tensors and unbound selected experts),
    including fallback snapshots queried inside release callbacks after layer
    compute synchronized.
- Second decode on same model/context with no external bindings:
  - external consumptions stayed **2** (unchanged);
  - cumulative fallback rose to **25** (per-tensor byte totals verified in test;
    first_bytes=6656 reflected mixed slice sizes), matching exact selected
    unique expert counts × 3 routed tensors × 2 layers;
  - all callback windows had empty resource sets; zero live/bound resources.
- `tracked_tensors=6`, `total_routed_tensors=6`, `total_experts=24`,
  `bound_experts=0` after cleanup; fallback bytes equal per-tensor
  `fallback_consumptions * slice_bytes` sum.

### 4. CPU deterministic fallback checks

`streaming_execution` (12/12):

- Full binding: fallback `0`, tracked 6 routed tensors, 12 total experts,
  external consumptions >0.
- Partial tensor binding: fallback >0 and >0 bytes, exactly 4 unbound routed
  tensors had positive fallback, tracked=6, total_experts=12, per-tensor
  bytes = consumptions × slice_bytes, bound experts 0 after cleanup, external
  consumptions preserved.

## Explicit limitations / non-claims

- Callback-scoped CUDA execution is validated only on F32 `tiny-qwen2moe` on
  the RTX 3050; F16/BF16/quantized callback CUDA parity, arbitrary models and
  real-model F32 callback validation were not performed.
- Upload is synchronous targeted H2D (no async overlap, no in-flight
  cancellation, no hidden global sync claim beyond native scheduler boundary
  synchronization); dense/non-routed shared expert fallback is not counted.
- Callback mutations require sole active/in-flight context; concurrent
  contexts/thread handoff/multi-threaded same-context use are not supported.
- No hardware fault-injection/device-loss/reset/manual hardware tests; manual
  validation `NOT TESTED`.
- RAMforge pin remains `52dd15a`; adoption/integration and any pin update are
  separate RAMforge-owned decisions.
