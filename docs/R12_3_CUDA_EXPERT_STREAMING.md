# R12.3 CUDA dynamic expert streaming

> **Historical R12.3 snapshot:** This document records the R12.3 submission
> state; statements that R12.4 CUDA paged KV/attention is not started describe
> that milestone. R12.4 later adds external-device CUDA paged KV and native
> attention (patch 0011); see
> [`R12_4_CUDA_PAGED_KV_ATTENTION.md`](R12_4_CUDA_PAGED_KV_ATTENTION.md).

Status: **COMPLETE for the R12.3 scope** (2026-12-17). R12.3 delivers
externally managed CUDA routed-expert buffers that are dynamically selected,
atomically bound, and consumed directly by native ggml CUDA `MUL_MAT_ID` with
real RTX 3050 execution, standalone and model-level validation, lifecycle
safety, numerical parity and benchmark evidence. CUDA paged KV/attention
(R12.4) is **not started** and remains unsupported.

## 1. Scope, baseline and boundary

- Repository: `/home/neon/Documents/CODE LOCAL/forge/forgeCORE`, branch `main`.
- R12.3 initial HEAD: `a3538b131be44a153f15ddfee936e168f504cd20` (R12.2
  completion); worktree was clean.
- Upstream pin unchanged: `v0.5.0`, commit
  `7fe450e19305b828c199d602c23a8337aaa1f03b`.
- Existing patches `0001`–`0009` are preserved; one additive patch
  `0010-cuda-external-expert-streaming.patch` touches four upstream files
  (`ggml/include/ggml-cuda.h`, `ggml/src/ggml-cuda/ggml-cuda.cu`,
  `include/llama.h`, `src/llama-model.cpp`). The series is now **10 ordered
  patches / 26 changed upstream files** (patch 0010 hash
  `eac158e6c83bc59ed58b49c18afab94f9d2be018bfc9b6ce912398b94806a2a0`).
- No package installation, system configuration change, driver change,
  RAMforge/root-forge modification, model-weight modification or pinned
  upstream revision change.
- Existing CPU/CUDA contracts and versions are preserved:
  `STREAMING_CONTRACT_VERSION = 1`, `PAGED_KV_CONTRACT_VERSION = 1`,
  `GPU_RUNTIME_CONTRACT_VERSION = 1`,
  `NATIVE_STREAMING_RESOURCE_CONTRACT_VERSION = 1`; new
  `CUDA_EXPERT_STREAMING_CONTRACT_VERSION = 1`. No existing struct layout was
  changed.
- Shared substrate reuse: both standalone `GpuExpertStreaming` and model-level
  `Context::gpu_expert_*` use the same `ExpertStore` and
  `forge_core::native_streaming::NativeStreamingRegistry`; no second resource
  registry was introduced.

## 2. Native patch 0010

### 2.1 Exports and validation

`ggml/include/ggml-cuda.h` adds two exported functions:

```c
ggml_backend_buffer_t ggml_backend_cuda_buffer_from_expert_ptrs(
    int device, void * const * dev_ptrs, size_t n_experts, size_t virtual_size);
void * ggml_backend_cuda_buffer_get_expert_ptr(
    ggml_backend_buffer_t buffer, size_t index);
```

Both are also published through the CUDA backend registry proc-address table
under `"ggml_backend_cuda_buffer_from_expert_ptrs"` and
`"ggml_backend_cuda_buffer_get_expert_ptr"` so dynamically loaded backends can
resolve them without changing the static link surface. `scripts/cuda_backend_check.py`
now requires both symbols plus the R12.2 `ggml_backend_cuda_buffer_from_device_ptr`.

In `ggml-cuda.cu`:

- `ggml_backend_cuda_buffer_context` gains `external_expert_ptrs`. A context
  is created with `owns_device_ptr = false` and stores the caller's per-expert
  device pointers; it never copies, allocates or frees any expert allocation.
- `ggml_backend_cuda_buffer_from_expert_ptrs` rejects an invalid device or
  buffer type, `n_experts == 0` or `n_experts > 1048576`, a zero virtual size,
  and any non-null pointer not aligned to 128 bytes. Null entries are allowed
  as unbound slots. The wrapper uses the standard CUDA buffer type/interface
  and returns a non-owning context over the caller's pointers.
- `ggml_backend_cuda_buffer_init_tensor` takes an early path for external
  expert buffers: it rejects views and requires `tensor->ne[2] == n_experts`,
  skips quantized padding initialization (which must not write past an
  external slice), and returns success without touching pointer data.
- `ggml_cuda_tensor_has_external_experts` recognizes either an external
  pointer-table buffer or non-null `tensor->expert_data[i].data` (the
  model-level attachment path).
- For external experts, `ggml_cuda_mul_mat_id_needs_sync` returns true and the
  existing fast vector/quantized/MMF branches are disabled. The native fallback
  path builds a per-expert slice whose `data` is replaced with the exact
  external pointer and calls the normal native CUDA matmul on that slice. Null,
  out-of-range or misaligned selected pointers abort; selected experts are
  sorted/permuted through the existing ggml `MUL_MAT_ID` machinery.
- For model-level `expert_data` slots, a successful native `MUL_MAT_ID` atomic-
  increments `expert_data[i].consume_counter` (only when present). The shared
  Rust observations read those native counters back through
  `llama_context_streaming_resource_info`.
- `ggml_cuda_try_fuse` skips `MUL_MAT_ID` fusion when an external expert source
  is present so the direct fallback path is preserved.

No new CUDA kernel was added and no parallel compute engine exists; native
`MUL_MAT_ID` semantics and numerical path remain ggml's own.

### 2.2 Model-level external-device placement

`include/llama.h` adds additive placement/flag constants:

```c
enum llama_stream_placement {
    LLAMA_STREAM_PLACEMENT_MODEL_STORAGE   = 0,
    LLAMA_STREAM_PLACEMENT_EXTERNAL_HOST   = 1,
    LLAMA_STREAM_PLACEMENT_EXTERNAL_DEVICE = 2,
};
#define LLAMA_STREAM_RESOURCE_FLAG_EXTERNAL_DEVICE (1ULL << 0)
```

`llama-model.cpp` stores each streaming resource's placement and, for the
external-device flag, validates that the descriptor is an `Expert` resource
with read access, a GPU-offloaded model (`effective_gpu_layers > 0`), a
bindable routed CUDA tensor (`n_expert > 1`, `ne[2] == n_expert`, contiguous,
CUDA buffer name), and matching expert bounds/bytes. The placement is reported
through resource info instead of always reporting `EXTERNAL_HOST`.
`llama_model::stream_bind_resource` continues to attach the exact `data`
pointer to the model routed tensor's `expert_data` slot; no model weight copy is
made.

## 3. Public R12.3 API

Root exports (also available through `forge_core::gpu::expert` and
`forge_core::native_streaming`):

- `GpuExpertStreaming::open(&GpuRuntime, GpuDeviceId) -> Result<Self, GpuError>`
  — opens a mapped CUDA ggml backend, validates CUDA device/buffer type,
  resolves patch 0010 procs, and returns an explicit `GpuError` (no CPU
  fallback) when unavailable. `CUDA_EXPERT_STREAMING_CONTRACT_VERSION = 1`.
- `GpuExpertBufferDescriptor::new(resource_id, resource_generation,
  tensor_name, layer, expert, n_expert, dtype, [ne0, ne1])` — immutable
  descriptor at byte offset 0 for one routed expert slice.
- `GpuExpertStreaming::{register_expert_buffer, bind_expert_group,
  unbind_expert_group, bound_expert_ids, acquire_read_lease,
  acquire_operation_lease, mul_mat_id_selected, release_expert_resource,
  resource_observation, resources, state, synchronize, session, mapping,
  resource_contract, backend_name, cuda_ordinal, shutdown}`.
- `forge_core::mul_mat_id(&weights, &activation, &ids) -> Result<Tensor>`
  — the shared backend-owned contiguous `MUL_MAT_ID` operation (F32 weights
  `[K, M, n_expert]`, F32 activation `[K, 1, n_tokens]` or `[K]`, I32 ids
  `[n_expert_used, n_tokens]` or `[n_expert_used]`); used as the contiguous
  baseline and by the standalone direct expert path.
- `Context::{gpu_expert_streaming_open, gpu_expert_register_buffer,
  gpu_expert_bind_group, gpu_expert_unbind_group, gpu_expert_release_buffer,
  gpu_expert_resource_observation, gpu_expert_resources, gpu_expert_state,
  gpu_expert_bound_ids}` — model-level integration on a `Context::open` GPU
  model. `Drop` cleanup unbinds, unregisters and shuts down the shared store.
- `StreamingPlacement::ExternalDevice` and native constants
  `RESOURCE_FLAG_EXTERNAL_DEVICE = 1`, `PLACEMENT_EXTERNAL_DEVICE = 2`.
- Shared observations/lifecycle: `NativeStreamingObservation`,
  `NativeStreamingState`, `NativeStreamingLease`,
  `NativeStreamingOperationLease`, `NativeStreamingReleaseOutcome`,
  `NativeStreamingResourceRef`, `NativeStreamingPlacement::ExternalDevice`.
  `NativeStreamingObservation` continues to expose `consume_count`, `bound`,
  `binding_generation`, `active_readers`, `inflight_operations`, `placement`,
  `ownership`, `direct_pointer_binding_verified`, `copied_bytes`, etc.

### 3.1 Supported descriptor scope

Supported: immutable routed expert tensor names `blk.<layer>.*_exps.weight`
with matching `layer`, `expert < n_expert`, `n_expert` in `1..=1048576`,
nonzero `[ne0, ne1]`, quantized `ne0` a multiple of the dtype block length,
and one of the accepted ggml dtypes (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`,
`Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`). The external
storage must be a 128-byte-aligned device-local CUDA buffer/view belonging to
the same `GpuRuntime` and mapped CUDA device, with `byte_offset + slice_bytes <=`
buffer length. All slices registered under the same tensor name must agree on
layer, `n_expert`, dtype and shape.

**Hardware-validated scope:** the RTX 3050 proof and model tests validate F32
routed experts. Quantized/F16/BF16 metadata validation is implemented, but no
CUDA execution/parity claim is made for quantized expert slices in R12.3.

Unsupported (typed errors, no fallback): mutable or non-immutable expert
weights, non-routed/non-`_exps.weight` names, unsupported dtypes/layouts or
misaligned pointers, host-placement or foreign-runtime buffers, duplicate or
stale resources/generations, selecting an unbound/missing expert, CPU device
sessions for GPU expert API, CPU fallback, multiple writer leases, and CUDA
paged KV/full model streaming. `GpuExpertStreaming` and `Context` are
single-threaded handles (`!Send + !Sync`).

### 3.2 Binding, leases and lifetime semantics

- `bind_expert_group(tensor_name, &[refs], expected_generation)` atomically
  validates and replaces the complete bound expert group for that tensor.
  Resources must be registered `Expert` resources of that tensor, unique by
  resource id and expert id; stale expected generations fail with
  `GpuError::StaleGeneration` without changing state. Previous bindings not in
  the new group are unbound and reported in `replaced_count`/`removed_count`.
  A failed native bind rolls back both native and Rust binding state.
- Model-level bounded replacement clears all previous native `expert_data`
  slots before binding the new group, so an omitted expert cannot remain
  attached or counted in native state and can be released normally.
- `unbind_expert_group` atomically unbinds the listed bound resources.
- `mul_mat_id_selected` validates tensor/backend ownership, activation dtype
  and shape, ids count/bounds/duplicate-per-token rules, and that every selected
  expert is bound before executing native `MUL_MAT_ID`. It holds an operation
  lease plus shared-read leases on selected resources, records consumption only
  after native success, and returns `[M, n_expert_used, n_tokens]` F32.
- `release_expert_resource` removes the resource from active registry/binding
  state immediately and reports `deferred` when operation leases/output tensor
  histories still retain the payload; physical destruction happens only after
  the last retention drops. Model-level release requires the resource to be
  unbound and calls native unregister first.
- Multiple sessions may share one owner allocation through independent R12.0
  read-only device views (one registry resource per session); releasing one
  session's resource does not invalidate another session's view or native
  consumption of the shared immutable bytes.
- `GpuExpertStreaming::shutdown` synchronizes, requests registry shutdown,
  clears cached tensors and reports aggregate state; `Drop` does the same
  best-effort. `GpuRuntime::shutdown()` remains `Busy` while any streaming
  keepalive guard is alive.

## 4. Real RTX 3050 proof

Device: NVIDIA GeForce RTX 3050 Laptop GPU, compute capability 8.6, PCI
`0000:01:00.0`, driver 620.85.02, CUDA UMD/driver API 13050, ggml `CUDA0` via
`PciBusId`. Evidence:
`docs/evidence/R12_3_CUDA_EXPERT_STREAMING/native_expert_proof.json` and
`native_expert_test.log`.

### 4.1 Standalone direct-consumption proof

`cuda_expert_streaming_proof` on `blk.0.ffn_gate_exps.weight` (K=16, M=8,
4 experts, 2 selected per token, 3 tokens, F32):

1. Four R12.0 device-local allocations are wrapped in read-only device views
   and registered **before** weight data is uploaded. Registration verifies
   pointer identity through the patch 0010 native table
   (`direct_pointer_binding_verified=true`, `copied_bytes=0`).
2. Experts `[0, 2]` are bound as a bounded group; native CUDA `MUL_MAT_ID`
   runs with a contiguous F32 activation and ids selecting only those experts.
   CPU scalar reference parity is `max_abs_diff=4.8e-7` (tolerance `1e-4`);
   each selected resource reports `consume_count=1`, `copied_bytes=0`.
3. Both external allocations are updated in place through R12.0 without
   rebinding. The second native execution matches the updated CPU reference
   (`4.8e-7`) and differs from the first output by `4.10771751`.
4. The bound group is atomically replaced with `[1, 3]`; a stale expected
   generation is rejected with `StaleGeneration`, the replacement reports
   `bound_count=2, removed_count=2`, generation 2, and native
   `MUL_MAT_ID` parity is `4.8e-7`. Each replacement resource is consumed once.
5. While an operation lease is held, releasing one resource reports
   `deferred=true`; destruction remains zero until the lease/output retention
   drops, then occurs (`destroyed_after_output_drop=1`). Shutdown reports
   `live_resources=0`, `bound_resources=0`, `copied_bytes=0`,
   `destroyed_resources=4`; R12.0 owned/registered bytes and in-flight
   operations are all zero and runtime shutdown succeeds.

`native_cuda_external_mul_mat_id_consumption_and_dynamic_selection` extends this
with upload-after-registration, multi-expert parity, in-place update,
replacement, stale-generation report, atomic failure rollback, read/operation
leases, deferred release, ID reuse with a new generation, and zero-leak cleanup.

### 4.2 Model-level proof

`native_cuda_model_external_experts_real_qwen2moe` loads the committed
`tiny-qwen2moe.gguf` fixture fully CUDA-offloaded and compares three execution
paths over two decode tokens (`[1, 2]`):

- CPU baseline (`GpuLayers::Cpu`);
- normal CUDA-offloaded baseline;
- CUDA-offloaded context with R12.3 external expert streaming open.

The fixture has 2 MoE layers x 3 routed tensors x 4 experts = **6 routed
tensors / 24 external F32 expert slices**. Each slice is registered from an
R12.0 device allocation/view, then real model expert bytes are uploaded into
the external allocation after registration. All four experts per tensor are
bound as groups; observations report placement `ExternalDevice`,
`copied_bytes=0`, and zero consumption before execution.

Results (`parity_gpu=0`, `parity_cpu=0.000015847385`):

- External model decode logits match the normal CUDA baseline exactly (`0.0`)
  and the CPU baseline within `1.5847385e-5` (CPU tolerance `1e-3`; GPU
  tolerance `1e-4`).
- `15` of the 24 resources were natively consumed across 15 native
  `MUL_MAT_ID` consumptions; shared streaming observations and native llama
  counters agree (`consume_count` synced from native `expert_data` counters).
- All external routed-expert allocations are overwritten in place with a
  finite `0.5f32` byte pattern while model-owned weights stay untouched. A
  second decode changes logits by `0.04974506`, raises native consumptions to
  `30`, and still reports `copied_bytes=0`; this proves native CUDA
  `MUL_MAT_ID` reads the external allocations themselves (no hidden fallback,
  cache or model-weight copy).
- A bounded replacement of one tensor group with experts `[0, 1]` clears the
  omitted native slots; `gpu_expert_bound_ids` returns `[0, 1]` and the omitted
  expert resources release cleanly (verifying the fix for stale native slots).
- Unbind, release, shutdown and owner cleanup leave zero live/bound resources,
  `copied_bytes=0`, `destroyed_resources=24`, all owner view counts zero, R12.0
  owned/registered bytes and in-flight operations zero, and runtime shutdown
  succeeds.

`native_cuda_external_experts_shared_sessions_validation_and_release` validates
two sessions sharing owner allocations through independent read-only views
(`view_count=2`), independent group binding/native consumption, releasing
session A without invalidating session B, strict validation errors (name,
layer, bounds, immutability, unsupported layout/dtype, too-small buffer,
misaligned pointer, duplicate id), bad selection/unbound-expert rejection with
zero counter increments, explicit release, and clean shutdown/R12.0 cleanup.

### 4.3 Shared-session and error coverage summary

| Test (`cuda_expert_streaming_real`, 3/3 passed) | Key coverage |
|---|---|
| `native_cuda_external_mul_mat_id_consumption_and_dynamic_selection` | Standalone external registration after upload, parity, in-place update, replacement, stale generation, failed-bind atomicity, leases/deferred release, ID reuse, cleanup |
| `native_cuda_model_external_experts_real_qwen2moe` | Real 24-expert GPU model, CPU/GPU parity, direct external read proof via in-place overwrite, bounded model-level replacement, lifecycle cleanup |
| `native_cuda_external_experts_shared_sessions_validation_and_release` | Shared immutable allocation across two sessions, session release isolation, validation and bad-selection errors, zero-leak cleanup |

The CPU-safe contract tests (`native_streaming_cpu_contract`, 2 passed) cover
`mul_mat_id` reference parity/layout rejection and explicit `Unsupported` for
CPU expert streaming, with no fallback.

## 5. Benchmark

Command/evidence:
`docs/evidence/R12_3_CUDA_EXPERT_STREAMING/cuda_expert_streaming_benchmark.json`
(RTX 3050, F32 `MUL_MAT_ID`, K=128, M=64, 4 experts, 2 used per token, 16
tokens, slice 32,768 bytes, total weights 131,072 bytes; host wall-clock
medians unless noted).

| Measurement | Value |
|---|---:|
| Register 4 expert slices (total) | 315,331 ns |
| Initial upload of 4 slices (total, post-registration) | 2,822,867 ns |
| Bind selected expert group `[0, 2]` | 71,105 ns |
| Direct external `MUL_MAT_ID` end-to-end (p50, 16 iterations) | 4,596,836 ns |
| Bind replacement group `[1, 3]` | 41,996 ns |
| Rebound `MUL_MAT_ID` once | 4,165,696 ns |
| Unbind replacement group | 28,810 ns |
| Release 4 slices (total) | 35,664 ns |
| Contiguous CUDA weight tensor upload (p50, 5 iterations) | 33,305 ns |
| Contiguous baseline `MUL_MAT_ID` end-to-end (p50, 16 iterations) | 1,398,639 ns |
| Resource observation p50 | 222 ns |
| Idle session synchronize p50 | 421 ns |

Parity: external vs CPU scalar reference `max_abs_diff=0.00318861`, replacement
same, contiguous baseline same, external vs contiguous `0.0` (tolerance `0.01`;
native F32 Ampere mma path for this shape uses TF32-like rounding). Direct
consumption reports `registered_before_uploads=true`,
`device_pointer_identity_verified=true`,
`native_pointer_table_identity_verified=true`, `copied_bytes=0`,
`selected_consumed_operations=18`; cleanup reports
`shutdown_live_resources=0`, `bound_resources=0`, `destroyed_resources=4`,
`copied_bytes=0`, all R12.0 bytes/in-flight operations zero.

**No speedup is claimed.** The external fallback path is slower than the
contiguous baseline on this workload because it forces `MUL_MAT_ID` sync and
per-expert dispatch; its demonstrated benefit is zero execution-time staging
copy and RAMforge-owned external placement/lifetime.

## 6. Build, toolchain and validation

Clean isolated native tree: `/var/tmp/forge-toolchain/native-r1211/src` at pin
`7fe450e19305b828c199d602c23a8337aaa1f03b` with all ten patches applied. Cached
toolchain only: CUDA 13.5.37, CMake 4.5.1, GCC 16.2.1, driver 620.85.02;
nothing installed or modified outside the workspace/native tree.

- Clean CUDA build artifact `libggml-cuda.so.0.25.1` SHA-256:
  `6fa91d5b6bacda5ea2d5de5e7cc65f3daa2679715cfff72aa3c9c23d943c221c`.
  Artifact verification checked structure, required exports (including both
  patch 0010 procs), config and load dependencies; dynamic load/runtime probe
  registered `CUDA0` and `CPU`; CUDA Runtime smoke passed.
- Clean CPU native build `/var/tmp/forge-toolchain/native-r1211/build` passed.

| Validation | Result |
|---|---|
| `native_patches.py hash-check / verify-series` | 10 patches clean, 26 changed files |
| Clean 10-patch CUDA build + artifact + load | passed (SHA above; `CUDA0`+`CPU`) |
| Clean 10-patch CPU native build | passed |
| R12.3 real RTX 3050 expert tests (`cuda_expert_streaming_real`, ignored) | **3 passed, 0 failed** |
| R12.3 standalone proof JSON (`cuda_expert_streaming_proof`) | `complete`, `executed_on_gpu=true`, parity `4.8e-7` |
| R12.3 benchmark JSON (`cuda_expert_streaming_bench`) | `complete`, parity/cross-check within tolerance, zero-leak cleanup |
| CPU contract tests (`native_streaming_cpu_contract`) | 2 passed |
| R12.2 dense regression (`cuda_dense_streaming_real`) | 2 passed |
| R12.1 native CUDA proof regression (`gpu_backend_cuda_real`) | 1 passed |
| R12.0 CUDA driver regression (`gpu_foundation_cuda`) | 7 passed |
| Legacy `forge-staging` ignored driver tests | 9 passed, 0 failed (2 filtered) |
| CUDA-enabled default workspace suite | **509 passed, 0 failed, 54 ignored** |
| Full CPU `scripts/verify.sh` on isolated ten-patch tree | passed; **509 passed, 0 failed, 54 ignored** |
| fmt, strict Clippy (`-D warnings`), docs links, fixtures, native replay | passed |
| MSRV Rust 1.88 `cargo check --workspace --locked --all-targets` | passed |

The default-suite delta from R12.2 is +3 CPU passed (two `mul_mat_id`/CPU
contract tests plus the new shared-registry test) and +3 ignored real GPU tests;
all prior R12.0–R12.2 evidence directories are unchanged.

## 7. Capability matrix update

Machine-readable:
`docs/evidence/R12_3_CUDA_EXPERT_STREAMING/capability_matrix.json`.
R12.3 moves the `cuda_experts` column from `unsupported` to
`validated_for_f32_external_routed_experts`; `cuda_dense` remains
`validated_for_f32_external_matrices` (with `real_model_proof` unsupported for
dense); CPU rows are preserved; `cuda_paged_kv` remains `unsupported`.

| Capability | CPU dense | CUDA dense | CPU experts | CUDA experts | CPU paged KV | CUDA paged KV |
|---|---|---|---|---|---|---|
| External registration | validated | validated | validated | validated | validated | unsupported |
| Native consumption | validated | validated | validated | validated | validated | unsupported |
| Dynamic replacement | validated | validated | validated | validated | validated | unsupported |
| Generation validation | validated | validated | validated | validated | validated | unsupported |
| In-flight leases | unsupported | validated | validated | validated | unsupported | unsupported |
| Deferred release | unsupported | validated | validated | validated | unsupported | unsupported |
| Native observations | validated | validated | validated | validated | validated | unsupported |
| Numerical parity | validated | validated | validated | validated | validated | unsupported |
| Real-model proof | validated | unsupported | validated | validated | validated | unsupported |

## 8. RAMforge handoff

Exact API usage, lifetime/ownership rules and acceptance criteria are in
[`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md).
Summary for R12.3:

- **Usable now:** standalone `GpuExpertStreaming` for externally managed
  immutable F32 routed-expert slices, and model-level
  `Context::gpu_expert_*` for a CUDA-offloaded model's routed expert tensors.
  RAMforge supplies R12.0 device allocations/views (no raw foreign pointers),
  registers slices before/after upload, binds complete expert groups with
  generation checks, calls native `MUL_MAT_ID` directly, observes native
  consumption, unbinds/releases and shuts down with zero leaks.
- **Still unsupported:** CUDA paged KV/attention (R12.4), quantized external
  expert CUDA execution validation, mutable expert resources, asynchronous
  completion/cancellation tokens, arbitrary full-model GPU inference, and
  foreign pointer/stream adoption.
- RAMforge retains policy ownership (budgets, selection policy, when to
  bind/replace/release); forgeCORE owns validation, native pointer identity,
  generations, leases, deferred destruction and observations. No hidden copy
  or CPU fallback is permitted.

## 9. Unsupported items and explicit non-claims

- **Hardware-scope limit:** RTX 3050 (4,096 MiB reported / 3,790 MiB ggml
  visible) validated standalone F32 expert slices and the tiny-qwen2moe
  fixture. Local DeepSeek-Coder-V2-Lite Q4_K_M (~9.7 GB, 64 experts) does not
  fit fully in the 4 GiB GPU, so it was not used for full expert residency;
  no model was downloaded or modified.
- **Quantized/F16/BF16 experts:** accepted by descriptor metadata validation
  but not hardware/parity validated in R12.3.
- **No full model/architecture claim:** model-level proof is the committed
  tiny-qwen2moe fixture; full llama-model streaming/inference across arbitrary
  architectures is out of scope.
- **No async/cancellation claim:** execution is eager/synchronous; shared
  stream/event adoption remains absent (`shared_stream=false`,
  `shared_event_or_fence=false`).
- **No R12.4 claim:** CUDA paged KV/attention, device KV blocks and CUDA
  paged-KV native consumption are unsupported and R12.4 was not started.
- **No hidden copy/fallback:** no CPU fallback, staging copy, hidden weight
  copy or model-weight modification is used in the validated path.

## 10. Native patch maintenance / rebase guide

Patch `0010-cuda-external-expert-streaming.patch` is additive and isolated to
four upstream files. To rebase on a future upstream revision: replay patches
`0001`–`0009`, then re-apply patch 0010's semantic changes in order—(1) add
the external-expert pointer table to the CUDA buffer context with non-owning
wrapper/proc exports, (2) bypass quantized padding/view initialization for
external expert buffers, (3) recognize external experts in `MUL_MAT_ID`,
force the synced fallback, consume the external pointer table/`expert_data`
with native consumption counters, and bypass CUDA graph/fusion fast paths, and
(4) add the external-device placement constant/flag and llama-model validation.
If upstream adds an equivalent external-expert buffer contract, adopt it and
retire this patch rather than keeping a parallel path. Regenerate manifest
patch/applied hashes with `scripts/native_patches.py hash-check`, `apply`,
`verify-applied`, and `verify-series` on a fresh pinned checkout. The current
series remains **10 patches / 26 changed files**; patch 0010 SHA-256 is
`eac158e6c83bc59ed58b49c18afab94f9d2be018bfc9b6ce912398b94806a2a0`.

## 11. Evidence directory

All machine-readable/log evidence is under
`docs/evidence/R12_3_CUDA_EXPERT_STREAMING/` (see its `README.md`):
patch replay, clean CPU/CUDA builds, environment inspection/check, runtime
smoke, artifact verification, backend load, standalone proof/benchmark, real
expert tests, workspace/CPU verification, regressions, MSRV, capability matrix
and toolchain summary.

## FC-N15 lifecycle addendum (2026-12-23)

The ExpertStreaming lifecycle was hardened without changing the R12.3 public
API, ABI, layout or contract version: model-level streaming has one owner
context per model; registration and release complete all fallible Rust checks
before native mutation and commit Rust state infallibly after native success;
bind/unbind compensation is complete or fails closed with terminal quarantine;
demand cleanup preserves/report cleanup status; CPU R11.8 weight-streaming
mutations reject GPU-offloaded models; the direct CUDA expert pointer-table FFI
proc isolates C++ allocations and returns `nullptr` on failure (patch 0010
regenerated; pin/manifest verified); and async ExpertStreaming consumption is
recorded only after proven completion. Overall R12.3 capability boundaries and
non-claims remain; see
[`docs/evidence/FC_N15_EXPERT_LIFECYCLE_2026-12-23/README.md`](evidence/FC_N15_EXPERT_LIFECYCLE_2026-12-23/README.md).

## FC-PAGED-KV-B3 addendum (2026-12-28)

Model-level `Context::gpu_expert_bind_group`/`gpu_expert_unbind_group` no
longer issue per-resource native calls at the current provider head: additive
native patch `0016-expert-group-atomicity.patch` adds
`llama_context_stream_bind_expert_group`/
`llama_context_stream_unbind_expert_group` and additive
`NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`; Rust stages a
side-effect-free `ExpertStore` plan, invokes one native transaction and commits
only after native success, quarantining fail-closed on unprovable outcome.
Existing R12.3 public APIs, error prefixes and layouts are unchanged.
Post-publication validation (2026-12-31) passed 16-patch native replay/build,
CPU/CUDA workspace tests and RTX 3050
`native_cuda_model_expert_group_atomicity`; see
[`NATIVE_EXPERT_GROUP_ATOMICITY.md`](NATIVE_EXPERT_GROUP_ATOMICITY.md),
[`evidence/FC_PAGED_KV_B3_2026-12-28/README.md`](evidence/FC_PAGED_KV_B3_2026-12-28/README.md)
and [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).
This historical R12.3 snapshot otherwise remains as written.
