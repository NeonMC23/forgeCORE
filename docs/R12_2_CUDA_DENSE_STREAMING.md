# R12.2 CUDA dense streaming and shared native resource architecture

> **Historical R12.2 snapshot:** This document records the R12.2 submission
> state; statements that R12.3 CUDA experts are not implemented describe that
> milestone. R12.3 later adds CUDA dynamic expert streaming (patch 0010); see
> [`R12_3_CUDA_EXPERT_STREAMING.md`](R12_3_CUDA_EXPERT_STREAMING.md). R12.4
> later adds CUDA paged KV/native attention (patch 0011); see
> [`R12_4_CUDA_PAGED_KV_ATTENTION.md`](R12_4_CUDA_PAGED_KV_ATTENTION.md).

Status: **COMPLETE for the R12.2 scope** (2026-12-17). R12.2 delivers real
external CUDA device-buffer registration and direct native ggml CUDA `MUL_MAT`
consumption for contiguous F32 dense weight matrices, backed by a shared
native streaming resource substrate prepared for R12.3 dynamic CUDA experts and
R12.4 CUDA paged KV. R12.3/R12.4 native execution is **not implemented or
claimed** by this milestone.

## 1. Scope, initial state and boundaries

- Repository: `/home/neon/Documents/CODE LOCAL/forge/forgeCORE`, branch `main`.
- R12.2 initial HEAD: `ed4a306843fa6da3958867de6dbdc5b15bd69c5e` (R12.1.1
  completion); worktree clean; remote `main` matched.
- Upstream pin unchanged: `v0.5.0`, commit
  `7fe450e19305b828c199d602c23a8337aaa1f03b`.
- Existing native series preserved: patches `0001`–`0008` unchanged, with one
  additive patch `0009` (non-owning external CUDA device buffer wrapper):
  **9 ordered patches, 26 changed upstream files**, manifest hashes and clean
  replay verified.
- No package installation, system configuration change, driver change,
  RAMforge/root-forge modification, model-weight modification or pinned
  upstream revision change.
- Existing CPU streaming/paged-KV contracts and versions are preserved:
  `STREAMING_CONTRACT_VERSION = 1`, `PAGED_KV_CONTRACT_VERSION = 1`,
  `GPU_RUNTIME_CONTRACT_VERSION = 1`, `NATIVE_STREAMING_RESOURCE_CONTRACT_VERSION = 1`.
  Existing C ABI struct layouts were not changed.

## 2. Native investigation and patch 0009

The R12.1 integration correctly reported that the base pinned CUDA backend did
not expose an implicit external device-pointer import or shared stream/event
adoption. Re-inspecting `ggml/src/ggml-cuda/ggml-cuda.cu` at the pin showed:

- ggml CUDA device buffers are `ggml_backend_cuda_buffer_context` objects
  carrying a device ordinal, device pointer and names; the standard CUDA buffer
  type has interface `ggml_backend_cuda_buffer_interface` and `ggml_backend_cuda_buffer_type(device)`.
- CUDA graph compute asserts nodes' buffers use the standard CUDA buffer type
  (or CUDA host buffer for integrated GPUs), and buffer checks compare the
  standard CUDA buffer free callback/type.
- The only missing piece for direct external dense weights was a way to wrap a
  caller-owned CUDA device pointer in that standard buffer type without taking
  ownership of, copying, or freeing the allocation.

Patch `0009-cuda-non-owning-external-device-buffer.patch` adds:

1. `ggml_backend_cuda_buffer_context::owns_device_ptr` (default `true`), with
   the destructor calling `cudaFree` only for allocator-owned buffers.
2. Exported C API
   `ggml_backend_buffer_t ggml_backend_cuda_buffer_from_device_ptr(int device, void * dev_ptr, size_t size)`
   in `ggml/include/ggml-cuda.h` and `ggml-cuda.cu`. It validates ordinal,
   non-null pointer and nonzero size, uses the standard CUDA buffer type and
   interface, and sets `owns_device_ptr = false` so freeing the buffer frees
   only the wrapper context — never the external device allocation.
3. Registry proc address `"ggml_backend_cuda_buffer_from_device_ptr"` in
   `ggml_backend_cuda_reg_get_proc_address` so dynamically loaded backends can
   resolve it without changing the static link surface.

No CUDA kernel was added or duplicated: native `MUL_MAT` continues to run
through the normal ggml CUDA backend kernels and graph path.

## 3. Shared native streaming resource architecture

`forge_core::native_streaming` is the single shared resource lifecycle used by
R12.2 CUDA dense streaming and designed for R12.3 CUDA experts and R12.4 paged
CUDA KV. `forge_core::gpu::streaming` is the dense CUDA engine built on it.

### 3.1 Domain concepts and relationships

- **Resource** (`NativeStreamingResourceDescriptor` /
  `NativeStreamingObservation`): model/session-scoped identity
  (`resource_id`, `resource_generation`), kind (`Dense`, `Expert`, `PagedKv`),
  optional tensor/expert/layer metadata, byte size, alignment, placement
  (`ModelStorage`, `ExternalHost`, `ExternalHostPinned`, `ExternalDevice`),
  ownership (`RuntimeOwned`, `Registered`, `Borrowed`, `BackendOwned`),
  immutability and optional device id. The registry owns a type-erased payload
  (for CUDA dense: the R12.0 buffer/view plus a runtime keepalive guard).
- **Binding** (`StreamingBindOutcome` and observation `bound` /
  `binding_generation`): generation-validated association of a dense/expert
  resource with its tensor name. Binding a replacement for the same tensor name
  marks the previous resource unbound and increments `replaced_count` and the
  global binding generation. Stale expected binding generations fail with
  `StaleGeneration`. Paged-KV blocks use sequence block tables rather than
  weight bindings.
- **Native execution lease**:
  - `NativeStreamingLease` is a shared-read or exclusive-write RAII lease with
    multiple-reader support and mutation exclusion; immutable dense resources
    reject exclusive-write leases.
  - `NativeStreamingOperationLease` is an in-flight native operation token that
    covers one or more resources `(resource_id, resource_generation)` and holds
    their payloads alive until drop. In `matmul_bound`, the operation token and
    shared-read lease are active across the native matmul; consumption counters
    increment only after the kernel returns success.
- **Native operation**: actual native ggml CUDA graph execution (`MUL_MAT`)
  reading the exact external device pointer. Unsafe raw pointers remain inside
  the native/FFI boundary.
- **Completion event**: R12.2 dense execution uses eager `ggml_backend_graph_compute`
  (which synchronizes the CUDA backend before returning). R12.0 streams/events/
  fences remain the transfer/synchronization primitives; no asynchronous
  completion token is claimed for dense execution.
- **Release request** (`release_dense_resource` / registry release): removes
  the resource from the active registry and binding immediately, prevents new
  leases/operations, marks `release_requested`, and returns `deferred: true`
  when an operation lease, output tensor history or other retention still holds
  the shared core alive. Physical payload destruction occurs only when the last
  retention drops. A release request never implies physical destruction while a
  native operation or tensor still references the resource.

### 3.2 Lifetime and shutdown safety

- R12.0 `GpuBuffer` values are moved into the resource payload; the ggml CUDA
  buffer wrapper is non-owning. A read-only device view keeps the underlying
  R12.0 owner allocation alive via the R12.0 view count; the owner cannot be
  freed while the view/resource lives.
- Each registered dense resource takes an internal R12.0 runtime keepalive
  guard. Explicit `GpuRuntime::shutdown()` returns `Busy` while any external
  streaming resource is live, preventing native runtime destruction while a
  raw external pointer is still reachable by a tensor/graph. Dropping the last
  retention releases the guard; the runtime then tears down normally.
- `Tensor` allocations hold a `NativeStreamingRetention` that keeps the
  resource core/payload alive through every downstream op result (ggml history
  tape), so an output tensor from `matmul_bound` safely defers destruction even
  after the input resource was released and the session's tensor map entry was
  removed.
- `GpuDenseStreaming::shutdown` synchronizes the backend, requests release of
  all live resources, clears session tensor references and reports aggregate
  state; `Drop` performs the same drain best-effort.
- Error paths validate before mutating registry/binding state; failed native
  matmuls do not increment consumption counters. Resource ID reuse after
  release is accepted only with a new generation; old generations fail stale
  checks. Unsupported configurations return typed `GpuError` variants.

### 3.3 Reuse for R12.3/R12.4

- Expert readiness: resources can carry `StreamingResourceKind::Expert`,
  expert index and layer, immutable shared payloads, generation-validated bind/
  replace/unbind, read leases, operation tokens and deferred release. R11.4
  expert callback-window semantics remain unchanged on CPU. R12.2 does **not**
  add a CUDA `MUL_MAT_ID` expert path; R12.3 will bind expert resource groups to
  ggml CUDA tensors using this same lifecycle.
- KV readiness: resources can carry `StreamingResourceKind::PagedKv` identity/
  placement/generation/leases; R11.7 block tables and native CPU paged attention
  remain unchanged. R12.2 does **not** add CUDA paged attention or device KV
  blocks; R12.4 will map physical block resources and sequence tables onto the
  same lease/observation substrate.
- Both future domains have a concrete demonstrated requirement (shared
  identity/generation/leases/deferred release/observations), and the shared
  registry is exercised for all three descriptor kinds by compiled/run unit
  tests (`native_streaming` module tests). No generic abstraction was added
  without these uses.

## 4. Public R12.2 API

Root exports (also in `forge_core::gpu::streaming` /
`forge_core::native_streaming`):

- `GpuDenseStreaming::open(&GpuRuntime, GpuDeviceId) -> Result<Self, GpuError>`
  — validates mapped CUDA ggml backend/default CUDA buffer type, derives the
  CUDA ordinal, resolves patch 0009 proc, and fails explicitly (no CPU
  fallback) when unavailable.
- `GpuDenseBufferDescriptor::{new..., f32_matrix(...)}` — `resource_id`,
  `resource_generation`, `tensor_name`, `dtype`, ggml-order `shape [K, M]`,
  `byte_offset`, `immutable`.
- `register_dense_buffer(GpuBuffer, GpuDenseBufferDescriptor) -> Result<NativeStreamingObservation, GpuError>`
  — consumes the R12.0 device buffer/view, wraps its exact device pointer with
  patch 0009, creates the ggml tensor bound to that buffer and records pointer
  identity (`direct_pointer_binding_verified`).
- `bind_dense_resource(id, generation, expected_binding_generation) -> Result<StreamingBindOutcome, GpuError>`.
- `unbind_dense_resource(...) -> Result<StreamingBindOutcome, GpuError>`.
- `matmul_bound(id, generation, &Tensor) -> Result<Tensor, GpuError>` — native
  ggml CUDA `MUL_MAT` with the bound external weight; increments native
  consumption only after success; no hidden weight copy.
- `acquire_read_lease(id, generation) -> Result<NativeStreamingLease, GpuError>`.
- `acquire_operation_lease(&[NativeStreamingResourceRef]) -> Result<NativeStreamingOperationLease, GpuError>`.
- `release_dense_resource(id, generation) -> Result<NativeStreamingReleaseOutcome, GpuError>`.
- `resource_observation`, `resources`, `state`, `synchronize`, `session`,
  `mapping`, `resource_contract`, `backend_name`, `cuda_ordinal`, `shutdown`.
- Shared observation/lifecycle types: `NativeStreamingObservation`,
  `NativeStreamingPlacement`, `NativeStreamingOwnership`,
  `NativeStreamingLeaseMode`, `NativeStreamingResourceRef`,
  `NativeStreamingReleaseOutcome`, `NativeStreamingState`,
  `NATIVE_STREAMING_RESOURCE_CONTRACT_VERSION = 1`.

Supported dense scope is deliberately narrow:

- **Supported:** contiguous rank-2 F32 matrices named `blk.<layer>.*.weight` or
  `output.weight`, on the mapped CUDA device, with 128-byte-aligned external
  pointer/offset, immutable read-only registration, `MUL_MAT` with F32
  activations of shape `[K, N]` producing `[M, N]`.
- **Unsupported (typed error):** quantized or other non-F32 dtypes, repacked
  layouts, ranks other than 2, mutable dense weights, unsupported tensor names,
  host-placement buffers, misaligned pointers, size mismatches, other devices,
  CPU fallback, CUDA experts, CUDA paged KV, full model streaming.

The API is single-threaded (`!Send + !Sync`, like `Tensor` and ggml handles)
and must be used on the thread that opened the backend; no thread-safety claim
is made for concurrent calls. Safe Rust never receives a raw device pointer.

## 5. Direct native CUDA consumption proof

Evidence: `docs/evidence/R12_2_CUDA_DENSE_STREAMING/native_dense_proof.json`
and `native_dense_test.log` on the RTX 3050 Laptop GPU (driver 620.85.02,
CUDA UMD/driver API 13050, PCI `0000:01:00.0`, `CUDA0` via `PciBusId`).

Proof sequence:

1. R12.0 allocates a device-local allocation and a read-only device view of it;
   the view is registered **before** uploading weight data. Registration
   reports `direct_pointer_binding_verified=true`, meaning the native CUDA
   buffer base equals the R12.0 device pointer, and `copied_bytes=0`.
2. R12.0 uploads weight matrix W1 into that same external device allocation
   (post-registration H2D). A registration-time copy of zeros would fail.
3. `bind_dense_resource` then `matmul_bound` runs native ggml CUDA F32 matmul
   `A[32,16] * B[32,12] -> C[16,12]`. CPU scalar reference parity:
   `max_abs_diff=7.2e-7` (tolerance `1e-4`); `consume_count=1`, `copied_bytes=0`.
4. The same external allocation is updated in place to W2 with no rebinding;
   a second native matmul matches CPU reference `max_abs_diff=6e-7` and differs
   from the first output by `5.35384035` — direct proof the kernel reads the
   updated external allocation, not a copied/cached weight.
5. Two shared read leases succeed simultaneously (`active_readers=2`), then
   release; an operation lease plus held output history makes
   `release_dense_resource` return `deferred=true` with no payload destruction
   until the output history drops; shutdown reports zero live/in-flight
   resources, zero copies; R12.0 view count/owned bytes/registered bytes/inflight
   operations all return to zero and runtime shutdown succeeds.

`native_dense_test.log` additionally validates registration-after-upload
ordering, replacement with a second external buffer and a third weight matrix,
stale binding generations, unbind while in flight, release while in flight,
ID reuse with a new generation and stale-generation rejection, host/dtype/name/
mutable/size/misaligned errors, failed-matmul non-counting, direct owner
`RuntimeOwned` registration versus read-only view `Registered` registration,
runtime shutdown `Busy` while resources live, and full cleanup.

## 6. Benchmark

Command/evidence:
`docs/evidence/R12_2_CUDA_DENSE_STREAMING/cuda_dense_streaming_benchmark.json`
(RTX 3050 Laptop GPU, `K=128, M=64, N=64`, F32 weight 32,768 bytes, 16 timed
iterations for matmuls; host wall-clock p50 unless noted).

| Measurement | p50 |
|---|---:|
| External alloc + view + register + release cycle | 15,966 ns |
| Warm external registration | 18,706 ns |
| Post-registration H2D weight upload (32 KiB) | 40,413 ns |
| Bind dense resource | 408 ns |
| Unbind dense resource | 531 ns |
| Direct external-buffer matmul end-to-end | 40,039 ns |
| Contiguous CUDA weight tensor upload (32 KiB, baseline setup) | 14,921 ns |
| Contiguous baseline matmul end-to-end | 35,636 ns |
| Resource observation | 180 ns |
| Idle session synchronize | 315 ns |
| Release request with held output history | 10,489 ns |

Parity: direct external `max_abs_diff=3.34e-6`, contiguous baseline
`3.34e-6`, tolerance `1e-4`, `within_tolerance=true`; observation reports
`consume_count=18`, `read_count=18`, `copied_bytes=0`, direct pointer match
true, `execution_staging_copy_bytes=0`; cleanup reports deferred release and
zero R12.0 view/registered/owned/inflight bytes. The direct external path is
not claimed faster than the contiguous baseline; the direct path's measured
benefit is zero execution-time weight copy and RAMforge-owned placement/lifetime.

## 7. Validation summary

Final validation on the clean nine-patch tree (`/var/tmp/forge-toolchain/native-r1211`)
using cached CUDA 13.5.37/CMake 4.5.1 (no package install; artifact SHA-256
`bf38e9f0d7446229bd17dabda22918f7675bde43db00c974827dca983687b34e`):

| Category | Result |
|---|---|
| Patch replay `verify-series` | 9 patches clean, 26 changed files |
| CUDA Runtime smoke | passed (RTX 3050, 1 MiB H2D/D2H/sync) |
| Clean CUDA build artifact + load | passed (`CUDA0`+`CPU`, required 0009 proc present) |
| Real R12.2 dense CUDA tests (`cuda_dense_streaming_real`, ignored) | **2 passed** |
| Real R12.1 native ggml proof (`gpu_backend_cuda_real`, ignored) | **1 passed** |
| Real R12.0 driver tests (`gpu_foundation_cuda`, ignored) | **7 passed** |
| Legacy `forge-staging` ignored driver tests | **9 passed** |
| CUDA-enabled default workspace suite | **506 passed, 0 failed, 51 ignored** |
| Full CPU `scripts/verify.sh` on isolated nine-patch tree | passed; **506 passed, 0 failed, 51 ignored** |
| fmt, strict Clippy (`-D warnings`), docs, fixtures, native pin replay | passed |
| MSRV Rust 1.88 `cargo check --workspace --locked --all-targets` | passed |
| README/doc examples (`devices`, proof/benchmark JSON) | passed |

The new default-suite count includes 5 shared `native_streaming` unit tests
(dense/expert/paged metadata, bind replacement/id reuse/stale generations,
multiple readers/mutation exclusion, in-flight deferred destruction, immediate/
shutdown release) plus 2 ignored real CUDA dense tests (the previous 501
passed/49 ignored baseline is preserved).

## 8. Three-domain capability matrix

Machine-readable: `docs/evidence/R12_2_CUDA_DENSE_STREAMING/capability_matrix.json`.
States are evidence-backed: **validated** means executable evidence exists in
this repository; **unsupported** means not implemented/not available for that
domain (not inferred from an API declaration). `cuda_dense` state is
`validated_for_f32_external_matrices`; the matrix entry `real_model_proof` is
`unsupported` because R12.2 proves deterministic external dense matrices
through real ggml CUDA kernels, not full llama-model CUDA streaming/inference.

| Capability | CPU dense | CUDA dense | CPU experts | CUDA experts | CPU paged KV | CUDA paged KV |
|---|---|---|---|---|---|---|
| External registration | validated | validated | validated | unsupported | validated | unsupported |
| Native consumption | validated | validated | validated | unsupported | validated | unsupported |
| Dynamic replacement | validated | validated | validated | unsupported | validated | unsupported |
| Generation validation | validated | validated | validated | unsupported | validated | unsupported |
| In-flight leases | unsupported | validated | validated | unsupported | unsupported | unsupported |
| Deferred release | unsupported | validated | validated | unsupported | unsupported | unsupported |
| Native observations | validated | validated | validated | unsupported | validated | unsupported |
| Numerical parity | validated | validated | validated | unsupported | validated | unsupported |
| Real-model proof | validated | unsupported | validated | unsupported | validated | unsupported |

Notes: CPU dense/paged paths enforce native busy/quiescence gates rather than
lease tokens/in-flight deferred release; CPU expert callback-scoped windows
enforce sole in-flight context authorization and rollback. GPU expert (R12.3)
and GPU paged KV (R12.4) have protocol/contract readiness only, not native
execution. See `docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md` for RAMforge usage.

## 9. Native patch maintenance / rebase guide

Patch `patches/0009-cuda-non-owning-external-device-buffer.patch` is
intentionally minimal and isolated to two upstream files:

- `ggml/include/ggml-cuda.h`: declaration and ownership contract comment.
- `ggml/src/ggml-cuda/ggml-cuda.cu`: `owns_device_ptr` flag in
  `ggml_backend_cuda_buffer_context`, wrapper constructor
  `ggml_backend_cuda_buffer_from_device_ptr` using the standard buffer type/
  interface, and proc-address registration.

To rebase on a future upstream revision: keep existing patches 0001–0008
replayed first, then re-apply this semantic change by (1) carrying an ownership
flag in the CUDA buffer context destructor, (2) adding the wrapper constructor
returning `ggml_backend_buffer_init` with the standard CUDA buft/interface,
and (3) publishing it under the same proc name. Do not alter kernel code; if
upstream adds a native device-pointer constructor, adopt it and retire this
patch rather than maintaining a parallel path. Manifest hashes and the
26-file applied state must be regenerated with `scripts/native_patches.py`
`hash-check`, `apply`, `verify-applied`, and `verify-series` on a fresh pinned
checkout.

## 10. Remaining R12.3/R12.4 requirements

- **R12.3 dynamic CUDA experts:** CUDA `MUL_MAT_ID`/expert-slice registration,
  per-expert generations and grouped bindings, demand-window callback on CUDA,
  actual CUDA expert consumption observations, rollback/cancellation and parity
  on real MoE weights. The shared descriptor/registry/lease semantics are ready
  to use, but no CUDA expert kernel or binding is claimed.
- **R12.4 CUDA paged KV:** CUDA device KV block registration, sequence block
  tables, prefix sharing/COW, native CUDA attention read/write leases and
  per-block observations; no CUDA attention paged-KV path is claimed.
- **Full model CUDA streaming/inference:** llama-model integration of external
  CUDA dense weights (beyond standalone ggml tensors), asynchronous dense
  completion/cancellation tokens, and performance claims remain future work.
