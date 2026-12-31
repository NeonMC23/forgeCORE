# R12.0 provider-neutral GPU/device execution foundation

Status: **current reference** (R12.0, 2026-12-17). Native pin unchanged at
`7fe450e19305b828c199d602c23a8337aaa1f03b`; R12.0 required the eight-patch
series in `patches/` (`patches/0001`..`0008`, 24 changed files, manifest clean
replay). R12.2 subsequently adds patch 0009 for non-owning external CUDA device
buffers (nine patches, 26 changed files) without changing the R12.0 runtime
contract or this foundation's non-claims; see
[`R12_2_CUDA_DENSE_STREAMING.md`](R12_2_CUDA_DENSE_STREAMING.md).

R12.0 adds a shared, provider-neutral device execution foundation on real
native CUDA driver primitives. It does **not** implement dense, expert or
paged-KV CUDA kernels and makes no real-model CUDA inference claim. The
existing R11.4/R11.6/R11.7/R11.8/R11.9 CPU APIs and behavior are preserved.

## 1. Ownership and module architecture

```text
RAMforge policy (future consumer; not modified)
        │  safe API, no raw CUDA handles
        ▼
forge-core::gpu  (safe provider-neutral runtime/handles/observations)
        │  runtime-minted opaque ids only
        ▼
forge-staging::gpu_driver  (hidden raw C ABI bridge + layout tests)
        │  dlopen("libcuda.so.1"), dynamic CUDA driver symbols
        ▼
forge-staging/native/gpu_runtime.{h,cpp}
        │  real cuMem* / cuStream* / cuEvent* / cuMemHost* driver calls
        ▼
NVIDIA driver (RTX 3050 Laptop GPU, driver 620.85.02, CUDA UMD 13.5)
```

- **`forge-core::gpu`** is the public, safe API. It exposes no CUDA context,
  stream, event, device or host pointers. Handles are lightweight values
  carrying runtime-minted identifiers and generation checks. Every mutable
  handle shares `Arc` runtime ownership protected by an alive/read-write gate,
  so explicit shutdown and handle `Drop` cannot race native destruction.
- **`forge-staging::gpu_driver`** is a `#[doc(hidden)]` low-level FFI bridge
  matching the C header byte-for-byte; it includes Rust layout/offset tests
  covering every struct and the contract version. `forge-staging::Engine` and
  its R11.4/R11.6 staging behavior are unchanged.
- **`forge-staging/native/gpu_runtime.{h,cpp}`** implements the native driver
  layer without CUDA toolkit headers, `nvcc` or `libcudart`: it declares only
  the ABI scalar types and dynamically loads `libcuda.so.1` symbols through
  `<dlfcn.h>`. A CPU-only machine compiles and links the same code normally;
  runtime creation simply reports the CPU host device and no CUDA devices.
- **`forge-core` vs RAMforge:** forgeCORE owns validation, native lifetime and
  synchronization gates, explicit placement and truthful observations.
  RAMforge (future consumer) owns budgets, eviction/cache policy, placement
  selection and scheduling policy. No RAMforge, Studio, root-forge or upstream
  file was modified by R12.0.

Contract version: `GPU_RUNTIME_CONTRACT_VERSION = 1` (also exposed by
`forge_core::GpuRuntime::contract_version()` and `fgpu_runtime_contract_version()`).

## 2. Public `forge_core::gpu` API summary

Root exports (`forge_core::{...}`):

- Runtime and identity: `GpuRuntime`, `GpuDeviceId`, `GpuResourceId`,
  `GPU_RUNTIME_CONTRACT_VERSION`, `DEFAULT_GPU_BUFFER_ALIGNMENT`, `GpuError`.
- Devices: `GpuBackend`, `GpuDeviceKind`, `GpuDeviceState`, `GpuDeviceInfo`,
  `GpuDeviceCapabilities`, `GpuCapability`, `GpuDriverInfo`, `GpuMemoryInfo`.
- Memory: `GpuMemoryPlacement` (`HostPageable`, `HostPinned`, `DeviceLocal`,
  `PeerDevice`), `GpuMemoryAccess` (`ReadOnly`, `ReadWrite`),
  `GpuMemoryOwnership` (`Owned`, `ExternalRegistered`), `GpuBuffer`,
  `GpuBufferInfo`, `GpuExternalHostBuffer<'a>`.
- Execution ordering: `GpuStream`, `GpuStreamKind` (`Default`, `Compute`,
  `Transfer`), `GpuStreamInfo`, `GpuStreamState`, `GpuSyncReport`, `GpuEvent`,
  `GpuEventInfo`, `GpuEventState`, `GpuResourceFence`.
- Transfers: `GpuTransferRequest`, `GpuTransferEndpoint`,
  `GpuTransferDirection`, `GpuTransfer`, `GpuTransferReport`.
- Leases/bindings: `GpuLeaseMode`, `GpuResourceLease`, `GpuResourceKind`,
  `GpuStreamingBinding`, `GpuBindingInfo`, `GpuBindingState`; integrates
  existing `StreamingResourceKind::{Dense, Expert, PagedKv}` plus explicit
  `Staging`.
- Observations: `GpuRuntimeStats`, `GpuObservation`.

### 2.1 Devices and lifecycle

`GpuRuntime::new()` discovers a virtual CPU host device (index 0, pageable
host and host-to-host capability only) plus every CUDA device reported by the
driver. A discovered CUDA device reports backend/ordinal/kind/name/UUID,
compute capability, total memory, truthful capability bits and state
`Discovered`. `initialize_device` retains the primary context, queries memory
availability, creates a non-blocking default stream and transitions the
device to `Available`; failures are typed (`DeviceUnavailable`,
`DeviceNotInitialized`, `Cuda`) and never silently fall back to CPU.

Capabilities are advertised only for implemented primitives: `HostPageable`,
`HostPinned`, `DeviceMemory`, `AsyncTransfers`, `DeviceToDevice`, `Streams`,
`Events`, `HostRegistration`, `DeviceRegistration`, `HostToHost`. Peer
device-to-peer and unified-memory capability bits are not advertised and
`GpuMemoryPlacement::PeerDevice` returns typed `Unsupported`; cross-device
D2D copies and peer access allocations are explicitly unsupported.

### 2.2 Placement, allocations and external registration

- `Runtime::allocate(device, placement, bytes, alignment, access)` validates
  power-of-two alignment, non-zero size and device state, and returns a
  generation-checked `GpuBuffer`. Placement policies:
  - `HostPageable`: owned aligned `posix_memalign` host memory; usable as
    synchronous H2D/D2H/H2H.
  - `HostPinned`: CUDA `cuMemAllocHost_v2` pinned host memory (requires an
    initialized CUDA device); aligned by overallocation and slicing.
  - `DeviceLocal`: CUDA `cuMemAlloc_v2` device memory; aligned by
    overallocation and slicing; host-inaccessible.
  - `PeerDevice`: explicit `Unsupported`.
  - Convenience helpers `allocate_host_pageable`, `allocate_host_pinned`,
    `allocate_device` use 256-byte default alignment.
- `Runtime::register_host(device, &mut [u8])` and
  `register_host_read_only(device, &[u8])` register an existing host slice
  with `cuMemHostRegister_v2(PORTABLE)` without copying. The returned
  `GpuExternalHostBuffer<'a>` dereferences to `GpuBuffer` and borrows the
  host slice for its lifetime, preventing use-after-unregister aliasing. The
  CUDA driver on the validated system accepts both page-aligned and unaligned
  host ranges; no hidden copy or pointer rewrite occurs. Registration counts
  in `current_registered_bytes`; release unregisters directly.
- `GpuBuffer::device_view(offset, bytes, access)` mints an opaque external
  device region view over a base `DeviceLocal` allocation. Views validate
  bounds, owner liveness, non-broadening access, reject views-of-views and
  inherit the owner's runtime-minted `backend_allocation_id` /
  `backend_allocation_generation` provenance (never a raw CUDA pointer).
  Owner and view share access/lease/pending accounting and drop deferral.
- Strict and deferred release semantics: `release(&mut self)` is strict and returns
  `Busy` while readers/writers, operations, leases, bindings or (for owners)
  views remain; the handle stays usable for retry. `drop_deferred`/`Drop`
  mark the native resource dropping and free memory only after all users
  drain. `info()` reports active counts, pending ops, `release_deferred`,
  `release_eligible` and view count.
  - **Exclusive transfer/job reservation (FC-TRANSFER-LIFECYCLE, 2026-12-31):**
    a provider transfer job reserves each endpoint atomically under the native
    runtime mutex. A reserved endpoint reports `release_eligible = false` and
    rejects duplicate retention, generic transfers, bindings, leases, views and
    host read/write with `Busy`; job-retained handle release is tracked
    separately from caller-handle drop so reservation survives deferred caller
    release until completion or fail-closed retention. The job's own transfer
    uses the internal reserved path; ordinary public submission cannot use
    reserved endpoints. Overflowing `wait_timeout` durations return
    `InvalidArgument` rather than panicking.

### 2.3 Streams, events and fences

- Every initialized device has a non-blocking default stream; user streams
  are `Default`/`Compute`/`Transfer` non-blocking streams. Releasing a user
  stream drains pending operations safely before destroying the native
  stream; the default stream cannot be released explicitly and lives with the
  runtime. `GpuStream::synchronize` reports completed operation count and
  wait nanoseconds.
- Events support record, stream wait, non-blocking query
  (`NeverRecorded`/`Pending`/`Complete`), synchronize, elapsed-time
  milliseconds and info/destroy. `GpuResourceFence` wraps a recorded event
  and supports cross-stream handoff (`wait_on_stream`), polling, blocking wait
  and elapsed time. Every event records a snapshot of its stream's ordering
  dependencies.
- Stream ordering and lease conflict rules:
  - Operations on the same stream are ordered and may reuse the same buffers
    while earlier operations are still pending.
  - A stream that waits on an event/fence snapshot is ordered after all
    operations on the recorded stream up to that snapshot, transitively
    through previous waits. Such ordered cross-stream reuse is accepted.
  - Unordered concurrent access from another stream conflicts (`Busy`).
  - Explicit `GpuResourceLease`s conflict with every active access and obey
    shared-read/exclusive-write semantics.
- Transfer policy:
  - `HostPinned -> DeviceLocal` (H2D) and `DeviceLocal -> HostPinned` (D2H)
    use asynchronous driver copies (`cuMemcpy*Async_v2`) with CUDA start/end
    events for truthful duration; report `asynchronous=true`,
    `pinned_host=true`.
  - `HostPageable -> DeviceLocal` / `DeviceLocal -> HostPageable` are
    synchronous driver copies (`cuMemcpyHtoD_v2`/`cuMemcpyDtoH_v2`) while
    preserving stream order by synchronizing the target stream first; report
    `asynchronous=false`, `pinned_host=false`.
  - Same-device `DeviceLocal -> DeviceLocal` is asynchronous; cross-device
    device copies are `Unsupported`.
  - Host-to-host is a synchronous `memmove` on a live stream; on a CUDA
    stream it synchronizes the stream first to preserve order.
  - Transfer submissions auto-acquire internal operand accesses (read source,
    write destination, pending operations on endpoint and underlying owner).
    They are released when the operation completes and are reflected in
    `pending_operations`, `active_readers`/`active_writers` and `Busy`
    release/drop-deferral behavior. Explicit `GpuResourceLease` and
    `GpuStreamingBinding` leases are tracked separately in the lease table;
    `GpuRuntimeStats::{lease_acquires,lease_releases,active_leases}` count
    these explicit leases, while operation accesses are counted by
    `transfer_requests`/`inflight_operations` and buffer active counters.
  - In-flight cancellation is explicitly unsupported: `GpuTransfer::cancel`
    returns `GpuError::CancellationUnsupported` (native status
    `FGPU_CANCELLATION_UNSUPPORTED`) and leaves the operation unchanged;
    completed operations return their report after native cancel polls
    completion first. Additive `request_cancel()` reports
    `CompletedBeforeCancellation` or `CancellationRequestedNotInterruptible`
    (or fail-closed retention), and `abandon()` explicitly detaches a pending
    caller to provider-owned completion retention. Query/wait returns complete
    reports with byte counts, direction, asynchronous/pinned flags,
    submit/wait/duration nanoseconds and truthful GPU event timing.
  - Owner-thread retirement for non-`Send` ggml-backed operation handles
    (`GpuAsyncOperation`, `GpuAsyncTensor`, `GpuPagedKvCopyOperation`) is
    provided by the additive `!Send + !Sync` `GpuOwnerRetirementQueue`
    (`GPU_OWNER_RETIREMENT_CONTRACT_VERSION = 1`): `retire_*` stops waiting
    without moving handles across threads; pending fences/leases/tensors and
    pre-images stay retained until an owner-thread `drain()` proves completion
    or applies fail-closed failure disposition. Wrong-thread access is
    rejected, queue Drop on the owner thread preserves existing safe handle
    Drop, and non-`Send` handles are never destroyed on a background thread.
    Session-created handles additionally carry an internal owner-thread
    tracker association: dense/expert/paged sessions expose
    `retirement_observation()` and retryable `try_shutdown`, refusing `Busy`
    for pending associated retirement and `DeviceUnavailable` for retained
    failure before synchronization/registry teardown. Queue/session lifetimes
    remain independent; no session owns or drains the queue. Model-level
    `Context::gpu_paged_kv_copy_block` operations are intentionally
    caller-owned/unassociated; the operation retains its transfers/fence,
    leases/views/keepalive and pre-images, and Context Drop (no result API)
    only tears down Context-local references, so either Context teardown or
    owner-thread queue drain may happen first safely.
    See [`evidence/FC_TRANSFER_RETIREMENT_2026-12-31/README.md`](evidence/FC_TRANSFER_RETIREMENT_2026-12-31/README.md),
    [`evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md`](evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md)
    and [`evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md`](evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md).
- `GpuStreamingBinding`: binds a runtime buffer to `GpuResourceKind`
  (`Dense`, `Expert`, `PagedKv`, `Staging`; existing
  `StreamingResourceKind` maps to the first three). It uses the same lease
  table, active-lease enforcement on strict release and deferred binding drop
  while leases are active. It is a foundation binding only and does not claim
  CUDA dense/expert/paged-KV execution.

### 2.4 Observations, statistics and shutdown

- `GpuRuntime::stats()` returns cumulative counters: allocations/releases,
  current/high-water owned/registered/device/pinned/pageable bytes,
  registrations, transfer requests/completed/failed/bytes and per-direction
  counts, async/sync requests, explicit leases, bindings, streams/events
  created/destroyed, `inflight_operations` and host read/write bytes.
- `GpuRuntime::observe()` returns a point-in-time typed snapshot of devices,
  resources, streams, bindings and counters without allocating GPU memory or
  copying buffers. It uses public enumeration/info queries only.
- `GpuRuntime::shutdown()` (and `Drop`) takes the runtime write gate, letting
  in-flight calls finish, then natively drains contexts/streams/operations,
  destroys streams/events, frees/unregisters all resources, releases primary
  contexts and marks all outstanding handles shut down (`GpuError::Shutdown`).
  Dropping runtime/stream/event/buffer/lease/binding handles is safe in any
  order. Deferred resources remain observable until active users drain.

### 2.5 Typed errors

`GpuError` variants map one-to-one onto native statuses:
`InvalidArgument`, `NotFound`, `StaleGeneration`, `Unsupported`,
`DeviceUnavailable`, `DeviceNotInitialized`, `OutOfMemory`, `Busy`,
`NotHostAccessible`, `NotDeviceAccessible`, `Misaligned`, `SizeMismatch`,
`Cuda`, `Internal`, `NotReady`, `CancellationUnsupported`,
`AlreadyReleased`, `InvalidState`, plus `Shutdown` for closed runtime calls.
Each error implements `Display`/`Error` and reports its native status code.
No error path silently retries on CPU or claims GPU placement.

## 3. Native implementation details

`crates/forge-staging/native/gpu_runtime.{h,cpp}` defines the `fgpu_*` C ABI
(contract version 1). The native layer owns:

- Dynamic `CudaApi` symbol loader (`cuInit`, driver/device queries, primary
  context retain/release, context push/pop/sync, memory alloc/free/host
  alloc/register/unregister, synchronous and asynchronous HtoD/DtoH/DtoD
  copies, stream create/destroy/sync/wait-event, event
  create/destroy/record/sync/query/elapsed, error text, peer query, UUID).
- A global mutex plus thread-local last-error buffer; all handles/generations
  are validated under lock. Runtime, resource, stream, event, operation,
  lease and binding tables are runtime-scoped and monotonically minted.
- Device contexts pushed per operation via RAII `ContextGuard`; CPU virtual
  device requires no CUDA context. Memory allocations/frees/unregisters are
  executed inside the matching device context.
- Per-resource active reader/writer totals, explicit lease counters, operation
  access lists with stream/dependency ordering, pending operation counts,
  view/binding counts and deferred cleanup. A cleanup fixed point removes
  dropped views/resources/bindings only when active users reach zero and
  frees owned/unregistered memory.
- Operation table with CUDA start/end events, polling, wait, cancellation
  refusal and runtime-destroy draining. Stream release and event destroy
  synchronize safely when recorded/pending work exists.
- Layout-compatible FFI structs and exported `fgpu_*` functions mirrored by
  `forge-staging/src/gpu_driver.rs`; Rust layout tests pass and were
  cross-checked against C++ `sizeof`/`offsetof` values.

## 4. Validation and evidence

### 4.1 Environment and blocked CUDA toolkit build

Validated on 2026-12-17:

- GPU: `NVIDIA GeForce RTX 3050 Laptop GPU`, UUID
  `GPU-ef7fd340-4f63-82d1-0104-881539800c41`, compute capability `8.6`,
  3,974,103,040 bytes device total (~3,846,963,200 free during benchmark).
- Driver: `620.85.02`, CUDA UMD `13.5`; driver API version reported `13050`;
  `/usr/lib/libcuda.so.1` works through `dlopen`.
- Missing: `nvcc`, CUDA toolkit headers / `/usr/local/cuda*`, and CUDA runtime
  libraries `libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`.
  Consequently at R12.0 submission the pinned ggml CUDA backend build/load
  (`native/build-cuda`) was **BLOCKED**: the old artifact could not load
  because those runtime libraries were missing and the backend could not be
  rebuilt without a toolkit. R12.1.1 later found a pre-existing cached CUDA
  13.5.37/CMake toolchain and completed the clean build/load/proof (section 7).
  This affects only ggml's CUDA backend (dense/expert/paged kernel execution
  remains deferred); the CUDA **driver API** works without any toolkit and is
  what R12.0 validates.

### 4.2 Automated tests

- `crates/forge-core/tests/gpu_foundation.rs` — CPU-safe default tests (4)
  exercising runtime/device discovery, CPU host operations, H2H transfer,
  typed placement/argument errors, leases, bindings, observations, deferred
  drop and shutdown with live handles. These run in ordinary CPU-only CI
  without `libcuda`.
- `crates/forge-core/tests/gpu_foundation_cuda.rs` — 7 opt-in/ignored real
  CUDA driver tests (run with `cargo test -p forge-core --test
  gpu_foundation_cuda --locked -- --ignored --nocapture --test-threads=1`):
  1. discovery/initialization/capabilities/default stream/peer query;
  2. pinned async H2D/D2D/D2H, pageable synchronous H2D/D2H, H2H on CUDA
     stream, measured event durations, data verification and counter drain;
  3. external host registration (no copy, aligned), read-only registration,
     device views (offset/read-only/access checks, views-of-views rejection,
     owner `Busy` while views live, deferred cleanup);
  4. explicit leases, bindings, `Busy` release, deferred binding/resource
     drop observations, multiple resource kinds;
  5. streams/events/fences, cross-stream fence handoff, elapsed time, stream
     release with pending work, default stream release rejection;
  6. same-stream buffer reuse while pending, unordered cross-stream conflict
     `Busy`, waited fence handoff;
  7. transfer cancellation refusal with non-destructive wait, typed OOM for a
     huge device allocation, repeated allocate/transfer/release churn with all
     counters returning to zero, and shutdown with pending work.
- `crates/forge-staging/src/gpu_driver.rs` unit tests add 2 CPU-safe tests
  for FFI struct layout/offsets and contract version availability. Existing
  `forge-staging` 9 ignored real driver tests remain green.
- No dense/expert/paged-KV CUDA execution is tested or claimed; the seven
  real tests validate only the shared device/runtime foundation.

### 4.3 Benchmark evidence

Reproducible benchmark:

```sh
cargo run --quiet -p forge-core --example gpu_foundation_bench --locked \
  > docs/evidence/R12_0_GPU_FOUNDATION/gpu_foundation_benchmark.json
```

Evidence file: [`docs/evidence/R12_0_GPU_FOUNDATION/gpu_foundation_benchmark.json`](evidence/R12_0_GPU_FOUNDATION/gpu_foundation_benchmark.json)
(real RTX 3050 run, schema version 1, all copies byte-verified, final stats
`current_owned_bytes=0`, `current_registered_bytes=0`,
`inflight_operations=0`, `active_leases=0`, `active_bindings=0`).

Selected median (p50) observations from that run (device/driver-specific,
microbenchmark values only):

| Measurement | p50 |
|---|---:|
| Pageable allocate / release (4 MiB) | 1,612 ns / 998 ns |
| Pinned host allocate / release (4 MiB) | 1,099,231 ns / 355,591 ns |
| Device-local allocate / release (4 MiB) | 140,785 ns / 35,209 ns |
| Host register / unregister (4 MiB) | 104,186 ns / 32,190 ns |
| Device view create / release | 1,071 ns / 1,318 ns |
| Pinned H2D 1 MiB (async) | 98,751 ns (~10.62 GB/s) |
| Pinned D2H 1 MiB (async) | 90,783 ns (~11.55 GB/s) |
| Pinned H2D 32 MiB (async) | 2,975,775 ns (~11.28 GB/s) |
| Pinned D2H 32 MiB (async) | 2,688,960 ns (~12.48 GB/s) |
| Pageable H2D 1 MiB (sync) | 162,443 ns (~6.46 GB/s) |
| Pageable D2H 1 MiB (sync) | 491,151 ns (~2.13 GB/s) |
| Pageable H2D 32 MiB (sync) | 4,627,120 ns (~7.25 GB/s) |
| Pageable D2H 32 MiB (sync) | 5,886,989 ns (~5.70 GB/s) |
| D2D 32 MiB (async) | 370,687 ns (~90.52 GB/s) |
| H2H 32 MiB (sync) | 3,565,602 ns (~9.41 GB/s) |
| Idle stream synchronize | 1,840 ns |
| Event create / destroy / record / synchronize (completed) | 571 / 455 / 1,162 / 5,602 ns |
| Event query completed / fence record / fence wait | 1,639 / 1,838 / 5,603 ns |
| `observe()` snapshot / `stats()` | 33,636 ns / 256 ns |
| Two 16 MiB independent pinned H2D copies, single stream wall | 2,893,884 ns |
| Two 16 MiB independent pinned H2D copies, dual stream wall | 3,147,413 ns |
Multi-stream wall-clock behavior is measured host wall time for two
independent pinned copies only; in the stored run the dual-stream median was
~8.8% higher than single-stream (measured ratio ~0.919, single effective
~11.59 GB/s vs dual ~10.66 GB/s; `observed_wall_time_reduction=false`). This
is a measured host-time observation, not evidence of overlap or speedup;
repeat runs vary with device clocks/system load. No deterministic overlap,
kernel concurrency, PCIe saturation or model throughput claim is made. The
pinned/pageable timing differences are measured behavior on this
driver/device; pageable H2D uses the synchronous driver path rather than the
helper's asynchronous path.

## 5. Non-claims and deferred work

- No CUDA dense/expert/paged-KV kernels, no GPU model offload, no GPU KV or
  device block table, no device expert tier and no async model completion.
- No peer-to-peer allocation/transfer, unified-memory placement, multi-GPU
  scheduling, stream priorities or concurrency guarantees; capability bits
  and errors are explicit.
- No cancellation of in-flight copies; the only truthful result is explicit
  unsupported.
- No hidden copies for external registration and no raw pointer exposure in
  the safe API.
- No upstream pin bump and no new native patch; eight patches remain cleanly
  replayable at R12.0 time. At R12.1.1 the pinned ggml CUDA backend was cleanly
  rebuilt and loaded using a pre-existing cached CUDA 13.5.37/CMake 4.5.1
  toolchain (section 7); no upstream patch changed.
- Existing R11.9 CPU completion evidence and all earlier evidence directories
  are untouched.


## 6. R12.1 backend integration follow-up (2026-12-17)

R12.1 extends this foundation with `forge_core::gpu::backend`: PCI bus id
queries via `cuDeviceGetPCIBusId`, explicit R12.0↔ggml device identity
mapping, truthful resource/ownership non-import facts, `GpuGgmlSession`
lifecycle and owner-API host-buffer↔F32-tensor bridges. The R12.0 C ABI struct
layouts and `GPU_RUNTIME_CONTRACT_VERSION = 1` are unchanged. Native ggml CUDA
build/load/execution proof was subsequently completed in R12.1.1 using the
cached CUDA 13.5.37/CMake 4.5.1 toolchain (see section 7 and
[`R12_1_1_CUDA_ENABLEMENT.md`](R12_1_1_CUDA_ENABLEMENT.md)); the original R12.1
blocker narrative is in
[`R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md`](R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md).


## 7. R12.1.1 enablement closure (2026-12-17)

R12.1.1 discovered a pre-existing extracted CUDA 13.5.37 + CMake 4.5.1
toolchain in the user cache, built the pinned ggml CUDA backend cleanly in an
isolated checkout, loaded `CUDA0`, and executed native ggml CUDA F32 matmul on
the RTX 3050 with CPU/GPU parity (`2.4e-7` proof, `3.34e-6` benchmark) and
zero-leak cleanup. No new native patch or public API change was needed. See
[`R12_1_1_CUDA_ENABLEMENT.md`](R12_1_1_CUDA_ENABLEMENT.md).


## 8. R12.2 shared resource foundation update (2026-12-17)

R12.2 keeps the R12.0 `GPU_RUNTIME_CONTRACT_VERSION = 1` and all existing
struct layouts unchanged, adds an internal-only device-pointer FFI
(`fgpu_buffer_device_ptr`) used by native engines through the safe boundary, and
introduces one runtime keepalive guard that makes explicit `GpuRuntime::shutdown()`
return `Busy` while an external streaming resource still references an R12.0
device allocation. The shared `forge_core::native_streaming` registry and
`GpuDenseStreaming` consume R12.0 allocations/views/streams as the external
dense storage and transfer path; see
[`R12_2_CUDA_DENSE_STREAMING.md`](R12_2_CUDA_DENSE_STREAMING.md) and
[`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md).


## 9. R12.3 CUDA dynamic expert streaming update (2026-12-17)

R12.3 reuses the R12.0 runtime allocations, views, streams and keepalive
guards unchanged and adds patch 0010 for external CUDA routed-expert pointer
tables/`MUL_MAT_ID` consumption plus model-level external-device placement.
`GpuExpertStreaming` / `Context::gpu_expert_*` register immutable F32 routed
expert slices and consume them directly in native ggml CUDA `MUL_MAT_ID`
(zero staging copy, pointer/table identity verified, RTX 3050 standalone and
real `tiny-qwen2moe` proof, parity `0` vs normal GPU, lifecycle/zero-leak
cleanup). R12.3 does not change `GPU_RUNTIME_CONTRACT_VERSION = 1`, R12.0 C ABI
layouts, R12.2 dense streaming or CPU streaming contracts; at R12.3 time CUDA
paged KV/attention (R12.4) remained unsupported/not started (R12.4 later adds
it in section 10). See
[`R12_3_CUDA_EXPERT_STREAMING.md`](R12_3_CUDA_EXPERT_STREAMING.md) and
[`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md).

## 10. R12.4 CUDA paged KV and native attention update (2026-12-17)

R12.4 reuses the R12.0 runtime allocations, views, streams and keepalive
guards unchanged and adds patch 0011 for external-device CUDA paged KV and
native attention. `GpuPagedKv` / `Context::gpu_paged_kv_*` register external
R12.0 device K/V blocks, bind per-sequence block tables and run metadata-only
CUDA store/attention kernels directly over the external pages (GQA, causal
mask, partial pages, F32/F16/BF16, zero K/V payload staging copies). RTX 3050
validation covers standalone parity/append/lifecycle/remap/corruption, real
tiny-qwen2moe model prefill/decode/append and multi-sequence/COW/error
coverage, and Qwen2.5-1.5B Q4_0 behavioral/remapping/corruption validation.
R12.4 does not change `GPU_RUNTIME_CONTRACT_VERSION = 1`, R12.0 C ABI layouts,
R12.2 dense streaming, R12.3 expert streaming or CPU streaming contracts. See
[`R12_4_CUDA_PAGED_KV_ATTENTION.md`](R12_4_CUDA_PAGED_KV_ATTENTION.md) and
[`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md).
