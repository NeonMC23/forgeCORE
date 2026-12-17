# R12.1 CUDA native backend integration

> **Historical R12.1 snapshot:** R12.2/R12.3 later add CUDA dense and
> dynamic-expert streaming; statements about future milestones below describe
> the R12.1 submission state.

Status: **COMPLETE via R12.1.1** (2026-12-17; originally submitted as
PARTIALLY COMPLETE on 2026-12-17). R12.1 delivered the build/inspection
pipeline, native device identity bridge, safe ggml backend session, explicit
resource/ownership/resource-bridge contracts, CPU-safe tests and proof
plumbing. **R12.1.1 completed the remaining enablement and validation:** a
pre-existing cached CUDA 13.5.37 + CMake 4.5.1 toolchain was discovered outside
PATH, activated via environment variables (no package installation),
verified with CUDA Runtime smoke, used for a clean isolated build of the pinned
tree + eight patches, loaded as ggml CUDA0, and used to execute real native
ggml CUDA matmul on the RTX 3050 Laptop GPU with CPU/GPU parity and resource
cleanup. See [`R12_1_1_CUDA_ENABLEMENT.md`](R12_1_1_CUDA_ENABLEMENT.md) and
`docs/evidence/R12_1_1_CUDA_ENABLEMENT/` for current results; the R12.1
blocker narrative below is preserved as historical context. No native patch
was added, the upstream pin is unchanged, and the eight existing patches
replay cleanly.

## 0. R12.1.1 completion summary (current state)

- Clean isolated checkout: `/var/tmp/forge-toolchain/native-r1211/src` at pin
  `7fe450e19305b828c199d602c23a8337aaa1f03b` + eight patches (24 files verified).
- Toolchain: pre-existing `/home/neon/.cache/ramforge-toolchain/root`
  (`cuda-13.5.0`, `CMake 4.5.1`, CUDA Runtime 13.5 `CUDART_VERSION 13050`,
  GCC 16.2.1 host compiler); no packages installed or system files changed.
- CUDA Runtime API smoke: real `cudaMalloc`/1 MiB H2D/D2H/sync verified on RTX
  3050 (`runtime_version=driver_version=13050`).
- Clean CUDA build artifact: `libggml-cuda.so.0.25.1` SHA-256
  `1a1f6d7bbaf111edccecd11e0481ee0f7dbca9fbd530b9b926a1638c20ee4207`, config
  `GGML_CUDA=ON`/`GGML_CPU=ON`/`GGML_CPU_REPACK=ON`/CUDA FA+graphs on/NCCL off,
  arch `86-real`, 1116 exported symbols, all required CUDA exports present,
  not stale, dynamic load + runtime initialization pass with devices
  `CUDA0` and `CPU`.
- Integration mapping: R12.0 CUDA device PCI `0000:01:00.0` → ggml `CUDA0`
  (`identity_match=PciBusId`); opened backend name `CUDA0`, device type `Gpu`,
  default buffer type name `CUDA0`.
- Native execution proof: F32 matmul `K=16, M=4, N=8` through ggml CUDA using
  R12.0 pinned host buffers via the safe bridge; CPU reference
  `max_abs_diff=2.4e-7` (tolerance `1e-4`); R12.0 H2D/D2H roundtrip verified;
  repeated operations, second-session reopen and shutdown verified; owned
  bytes/inflight operations zero after cleanup.
- Benchmark evidence: `cuda_backend_benchmark.json` (backend open/sync, R12.0
  alloc/16 MiB H2D/D2H, ggml upload/matmul/download/sync medians, parity
  `max_abs_diff=3.34e-6`, zero-leak cleanup).
- Existing R12.1 blocker narrative in sections 1–6 below refers to the initial
  audit before the cached toolchain was found.

No dense/expert/paged-KV CUDA kernels or full GPU model inference are claimed.
This milestone establishes the backend integration boundary and execution
proof path required by R12.2/R12.3/R12.4; it is not R12.1-complete without the
toolkit prerequisites below.

## 1. Environment audit (original R12.1 submission; historical — superseded by R12.1.1 section 0)

| Item | Observed |
|---|---|
| Repository | `main`, clean worktree at R12.0 HEAD `514838396a8e055beb47ddce6b7489a8162546f7` (initial audit) |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, PCI `00000000:01:00.0` (driver canonical `0000:01:00.0`), compute capability 8.6, 4096 MiB VRAM (~3745 MiB free) |
| Driver | `620.85.02`; CUDA UMD `13.5`; `/usr/lib/libcuda.so.1` works; Driver API `cuInit(0)` succeeds, API version `13050` (13.5), 1 device |
| CUDA Toolkit | **Absent**: no `nvcc`, no `cuda_runtime.h`, no `cuda.h` CUDA toolkit header, no `/usr/local/cuda*` or `/opt/cuda*` roots |
| CUDA runtime libraries | **Absent**: no `libcudart.so*`, `libcublas.so*`, `libcublasLt.so*` in loader paths/toolkit dirs |
| Build tools | `gcc`/`g++` 16.2.1, `clang`/`clang++` 23 available; `cmake` **absent**, `ninja` **absent**, `make` available |
| Rust | rustc/cargo 1.100.1 stable; pass-through MSRV 1.88 toolchain available under `/var/tmp/forge-toolchain/rustup` |
| Environment vars | No `CUDA_HOME`/`CUDA_PATH`/`CUDA_ROOT`; `CUDA_DISABLE_PERF_BOOST=1`; no CUDA toolkit env |
| Native source | `/home/neon/Documents/CODE LOCAL/forge/native/src` at pin `7fe450e19305b828c199d602c23a8337aaa1f03b`; `patches/native-manifest.json` 8 patches; `verify-applied`/`verify-series` pass |
| Existing CUDA artifact | Prebuilt `native/build-cuda/bin/libggml-cuda.so.0.25.1` exists (SHA-256 `2145d762fb7be3b0cbc8b021ce48cefebfdab332be1d8da5bb1444024b227a8a`), built Nov 21 from an earlier tree state; it exposes `ggml_backend_cuda_reg` and related symbols but is **stale** relative to the current patched source (newest source mtime Dec 17) and **cannot load** because `libcudart.so.13`, `libcublas.so.13` and `libcublasLt.so.13` are missing |
| ggml CPU native build | `native/build` CPU-only works; loaded backends `CPU (1)`; no CUDA device registered |
| Patch replay | Pin `v0.5.0`/`7fe450e...`; 8 patches; 24 changed files; clean replay verified; upstream files untouched by R12.1 |

**Exact blocker:** CMake plus a CUDA development toolkit providing `nvcc`,
CUDA headers and `libcudart.so.13`/`libcublas.so.13`/`libcublasLt.so.13`
(compatible with driver 620.85.02 / CUDA UMD 13.5 and a supported host GCC/
Clang) are required to configure/build/load the pinned ggml CUDA backend and run
native GPU compute. Installation requires explicit approval and was not
performed.

## 2. Separated build/load pipeline delivered

`scripts/cuda_backend_check.py` (Python stdlib, no packages) and the extended
`scripts/setup-native-cuda.sh` provide deterministic stages with distinct
exit codes:

| Stage / command | Behavior | Exit code |
|---|---|---|
| `--inspect [--json FILE]` | Inspect tools, compiler versions, driver/nvidia-smi and Driver API probe, toolkit directories/headers/libraries, source pin/patch verification, existing artifact presence and `ldd` missing dependencies; outputs human diagnostics and optional machine JSON | `0` |
| `--check [--json FILE]` | Same full prerequisite inspection; fails if any skill/toolkit/header/runtime library/source prerequisite is missing; reports all missing items together | `0` ready, `2` missing prerequisites (shell exits 1 after diagnostics) |
| `--configure-only` | Preflight then CMake configure only (CUDA+CPU build tree) | `0` / non-zero |
| default build | Preflight, configure, build, verify artifact, verify dynamic load/runtime initialization | `0` / stage-specific |
| `--clean-build` | Safety-checks that build dir is inside `FORGE_LLAMA_DIR` and not source/root; runs source/preflight checks first, then removes only that external CUDA build tree and performs a fresh build (missing prerequisites leave any existing artifact untouched) | `0` / non-zero |
| `--verify-artifact [--json FILE] [--expected-sha256 HEX]` | Undertakes artifact discovery, SHA-256, mtime/staleness vs patched source, CMake config (`GGML_CUDA=ON`, interior flags, CUDA compiler version), required exported symbols (`nm -D`), ELF `NEEDED` + `ldd` runtime dependency resolution; optional expected hash for reproducible rebuild comparison | `0` artifact structure/symbols/config verified (even if linker deps missing; reported), `3` missing/corrupt artifact/config/symbols |
| `--verify-load [--json FILE]` | Isolated Python/ctypes subprocess with `LD_LIBRARY_PATH=build/bin`: loads `libggml.so` or artifact, invokes `ggml_backend_load_all`/optional dynamic load, enumerates backend devices; distinguishes dynamic load failure from runtime initialization failure | `0` runtime CUDA device present, `4` missing library/load failure, `5` runtime init failure, `3` artifact missing |

The build path retains CPU (`GGML_CPU=ON`, `GGML_CPU_REPACK=ON`), CUDA flash
attention/graphs enabled, NCCL off (single-GPU), explicit `-real` architecture
for the detected GPU, and leaves the CPU `build/` tree untouched. It never
installs packages or changes the pinned checkout. `--expected-sha256` and
`--clean-build` enable reproducibility checks across clean rebuilds:
`data clean rebuild -> verify-artifact --json ...` records the artifact hash to
compare on the next clean rebuild.

### Actual validation of the pipeline on the original R12.1 host (historical; see section 0 for R12.1.1 results)

- `scripts/setup-native-cuda.sh --inspect --json docs/evidence/R12_1_CUDA_NATIVE_BACKEND/environment_inspection.json`
  → status `blocked`; missing CMake, `nvcc`, CUDA headers, `libcudart`,
  `libcublas`, `libcublasLt`; Driver API available 13.5/1 GPU; source pin
  verified; existing artifact missing libraries listed.
- `scripts/setup-native-cuda.sh --check` → exit `1` (Python stage `2`) with the
  same complete diagnostics; no configure/build attempted.
- `scripts/setup-native-cuda.sh --verify-artifact --json docs/evidence/R12_1_CUDA_NATIVE_BACKEND/existing_artifact_verification.json`
  → exit `0`: artifact discovery present, SHA-256 matched, `GGML_CUDA=ON`, `GGML_CPU=ON`, `GGML_CPU_REPACK=ON` config, all required CUDA exports present, `GGML_BACKEND_DL=OFF`,
  CUDA compiler 13.2.51 recorded; `link_dependencies_complete=false` with
  missing `libcublas.so.13`, `libcublasLt.so.13`, `libcudart.so.13`;
  `artifact_older_than_newest_source=true` (prebuilt artifact is stale).
- `scripts/setup-native-cuda.sh --verify-load --json docs/evidence/R12_1_CUDA_NATIVE_BACKEND/existing_artifact_load_probe.json`
  → exit `4`, stage `dynamic_load`, error
  `libcudart.so.13: cannot open shared object file: No such file or directory`.
- Reproducibility/guard checks exercised: `--verify-artifact
  --expected-sha256 2145d762...` → exit `0`; wrong digest → exit `3` with
  mismatch detail; `--clean-build` with a build path outside `FORGE_LLAMA_DIR`
  → exit `1` refusal without deletion.
- `cargo run --quiet -p forge-core --example cuda_backend_proof --locked`
  → exit `2`, structured blocked JSON
  `docs/evidence/R12_1_CUDA_NATIVE_BACKEND/native_backend_proof_blocked.json`:
  Driver runtime available with 1 CUDA device; ggml registry has CPU only;
  status `driver_runtime_only`; `executed_on_gpu=false`; artifact present but
  load-verification recorded false. No GPU native compute claim is made.

## 3. Native backend integration architecture

### 3.1 Files added/changed

- `crates/forge-staging/native/gpu_runtime.{h,cpp}`: added
  `fgpu_device_pci_bus_id` Driver API query via `cuDeviceGetPCIBusId` (no
  existing struct layout changed) and `Device::pci_bus_id` discovery field.
- `crates/forge-staging/src/gpu_driver.rs`: raw binding for
  `fgpu_device_pci_bus_id`.
- `crates/forge-core/src/gpu.rs`: safe `GpuRuntime::device_pci_bus_id` method
  returning canonical device fact (`None` for CPU).
- `crates/forge-core/src/gpu/backend.rs`: new R12.1 safe backend integration
  module (device mapping, resource contract, session, host-buffer bridge).
- `crates/forge-core/src/gpu.rs` / `src/lib.rs`: `pub mod backend` and root
  re-exports for new types.
- `crates/forge-core/src/device.rs` + `crates/forge-sys/src/lib.rs`: bind/query
  `ggml_backend_dev_backend_reg` to read each ggml registry device's backend
  registration name (`CPU`/`CUDA`).
- `crates/forge-core/tests/gpu_backend_integration.rs` (3 CPU-safe tests),
  `crates/forge-core/tests/gpu_backend_cuda_real.rs` (1 ignored real CUDA
  proof test), `crates/forge-core/examples/cuda_backend_proof.rs` (machine JSON
  proof/blocker example).
- `scripts/cuda_backend_check.py`, `scripts/setup-native-cuda.sh`.
- Evidence under `docs/evidence/R12_1_CUDA_NATIVE_BACKEND/`.
- Documentation updates listed in section 7.
- **No upstream llama.cpp/ggml file or patch file changed.** The R11.9
  eight-patch series (`patches/0001..0008` + manifest) remains the source of
  truth.

### 3.2 Explicit device identity mapping

`GpuRuntime::ggml_integration()` enumerates the R12.0 device list and the ggml
backend registry devices, including each ggml device's backend registration
name. It emits one `GpuGgmlDeviceMappingState` per R12.0 device:

- **CPU** R12.0 virtual device → ggml `CPU` device by type/backend
  (`GpuGgmlIdentityMatch::CpuHost`).
- **CUDA** R12.0 device → ggml `CUDA` GPU/IGPU device:
  - canonicalize both sides' PCI bus IDs to lower-case `dddd:bb:dd.f`;
  - require exact PCI equality when the ggml device reports a PCI id
    (`PciBusId`), avoiding mis-association even if ordinals differ;
  - only when the ggml device reports no PCI id, allow exact
    `CUDA<ordinal>` name match (`OrdinalNameFallback`);
  - otherwise return an explicit unmapped reason, never guess.

Overall status is explicit:
`NativeCudaAvailable { mapped_devices }`, `DriverRuntimeOnly { reason }`,
`NoCudaDeviceAvailable { reason }` or `DeviceMappingMismatch { reason }`.
On this host the runtime has 1 CUDA device while the ggml registry has CPU only,
so status is `DriverRuntimeOnly` and opening a CUDA ggml backend returns typed
`GpuError::Unsupported(reason)`.

### 3.3 Ownership, resources, streams, events and explicit non-import

`GpuGgmlResourceContract` records the pinned backend facts rather than
pretending cross-runtime sharing:

| Contract fact | Value | Reason |
|---|---:|---|
| `forgecore_owned_device_buffers` | `true` | R12.0 driver allocations (`GpuBuffer`) remain owned by the driver runtime |
| `ggml_owned_device_buffers` | `true` | ggml CUDA buffers are allocated/freed by ggml's `ggml_backend_cuda_buffer_type` / `ggml_cuda_device_malloc` |
| `forgecore_external_host_registration` | `true` | R12.0 `register_host`/`register_host_read_only` uses `cuMemHostRegister_v2` |
| `ggml_host_buffer_type_available` | observed from ggml CUDA caps | CUDA host buffer type exists when not disabled by env |
| `external_device_pointer_import` | `false` | Pinned `ggml-cuda.cu` has no constructor wrapping an external device pointer into a ggml buffer |
| `external_host_pointer_import` | observed (`false` for pinned CUDA) | CUDA device props report `buffer_from_host_ptr = false`; `ggml_backend_cuda_device_interface.buffer_from_host_ptr = NULL` |
| `shared_stream` | `false` | R12.0 creates driver API streams; ggml CUDA owns its own runtime streams; no API lets ggml adopt an R12.0 stream |
| `shared_event_or_fence` | `false` | R12.0 events/fences and ggml events are distinct objects; no cross-runtime record/wait API exists at this pin |
| `cross_runtime_buffer_sharing` | `false` | no import path in either direction; owners are intentionally separate |
| `copy_between_owners_required` | `true` | safe data movement uses each owner's copy API |

Per mapping, `context_model` documents that CUDA Driver API R12.0 and ggml's
CUDA Runtime API both address the per-device CUDA primary context while owning
separate streams/events/allocations (`CudaPrimaryContextPerDevice`; CPU uses
`CpuHostMemory`). The integration does not claim shared handles.

`GpuGgmlSession` (opened via `GpuRuntime::open_ggml_backend(device)`) owns the
ggml `Backend` returned by native `Backend::open_device` on the mapped registry
entry. Tensor allocations remain owned by ggml and tensors keep the backend
`Rc` alive through existing `Tensor`/`History` rules. `session.synchronize()`
checks the R12.0 runtime alive gate, synchronizes the ggml backend and reports
`wait_ns`; `Drop` synchronizes the backend before releasing it. R12.0 shutdown
invalidates `synchronize()` with `GpuError::Shutdown` while still allowing safe
session drop. The safe bridge copies F32 data only through owner APIs:

- `GpuGgmlSession::upload_tensor_from_host_buffer(&Tensor, &GpuBuffer, offset)`
  reads an R12.0 host-accessible buffer on the mapped device and uploads bytes
  through ggml `Tensor::upload_bytes`;
- `GpuGgmlSession::download_tensor_to_host_buffer(&Tensor, &GpuBuffer, offset)`
  downloads ggml tensor bytes and writes through R12.0 `GpuBuffer::write_host`.

No raw CUDA pointer crosses the safe API; both methods validate session,
runtime-open state, mapped device and tensor backend/dtype identity.

### 3.4 Native execution proof path (ready; executed in R12.1.1 — see section 0)

`cuda_backend_proof` and the ignored `gpu_backend_cuda_real` test are wired to
prove all required items when the CUDA backend can load:

1. Map R12.0 CUDA device ↔ ggml CUDA device (PCI/ordinal identity).
2. Initialize R12.0 device and open ggml CUDA backend (`Backend::open_device`
   through the native CUDA registration path).
3. R12.0 pinned H2D → device-local → D2H roundtrip with pattern verification
   and counters/drain checks.
4. Deterministic F32 `matmul` (`K=16, M=4, N=8`, fixed formula inputs) through
   `ggml_backend_graph_compute`/ggml CUDA kernels using tensors uploaded from
   R12.0 pinned host buffers and result downloaded into an R12.0 pinned buffer.
5. CPU scalar dot-product reference comparison with tolerance `1e-4`.
6. Explicit ggml `synchronize()` and R12.0 transfer completion/synchronization.
7. Release R12.0 buffers/stream, drop ggml tensors/session, assert runtime
   counters return to zero/inflight 0.
8. Emit JSON with physical GPU name/UUID/PCI, backend name/device type,
   identity match, R12.0 transfer reports, operation shapes, max absolute
   difference, timings, resource contract and cleanup observations.

At the original R12.1 submission the example emitted blocked JSON and exited
`2` because the CPU-only ggml build had no CUDA backend and the prebuilt
artifact could not load. In R12.1.1 the same example ran through step 8 and
emitted `status=complete`, `executed_on_gpu=true` (`max_abs_diff=2.4e-7`);
see section 0 and [`R12_1_1_CUDA_ENABLEMENT.md`](R12_1_1_CUDA_ENABLEMENT.md).

## 4. Validation summary

- Default workspace suite after R12.1 additions: **501 passed, 0 failed, 49
  ignored** (existing 498/48 plus 3 new CPU-safe backend integration tests and
  1 new ignored real CUDA backend proof test; see `docs/VERIFICATION.md`).
- R12.0 CPU-safe GPU tests remain green (4); existing R11.4–R11.9 suites remain
  green; `sh scripts/verify.sh` passes including native pin/eight-patch replay,
  docs/fixture checks, formatting, strict Clippy and rustdoc `-D warnings`.
- Real R12.0 CUDA driver tests remain green (7/7) including new PCI bus id query
  validation; existing `forge-staging` ignored driver tests remain green (9/9).
- MSRV 1.88 `cargo check --workspace --locked --all-targets` passes using the
  isolated `/var/tmp/forge-toolchain/rustup` toolchain.
- Pipeline evidence/commands in section 2; native patch manifest verified, no
  new patch.
- R12.1.1 current result: clean pinned ggml CUDA build/load passed (`CUDA0` +
  CPU), native ggml CUDA F32 matmul proof passed with CPU parity
  `max_abs_diff=2.4e-7`, R12.0 H2D/D2H verified, repeated operations/session
  reopen/shutdown/cleanup passed, CUDA build default suite 501/0/49, and
  benchmark evidence recorded. See section 0 and
  `docs/evidence/R12_1_1_CUDA_ENABLEMENT/`. The original R12.1 stale prebuilt
  artifact was not used as proof.

## 5. Benchmark and observability

- R12.0 `gpu_foundation_bench` remains the reproducible device-primitive
  benchmark (alloc/release, registration, transfers, sync/events, observation)
  with evidence at `docs/evidence/R12_0_GPU_FOUNDATION/gpu_foundation_benchmark.json`.
- R12.1 `cuda_backend_proof` records timing fields when execution is available:
  `backend_open`, `r12_alloc_release`, R12.0 H2D/D2H `duration_ns`,
  `ggml_upload_matmul_download`, `ggml_synchronize_wait` and
  `ggml_synchronize_wall`, plus verification/cleanup fields.
- R12.1.1 ran `cuda_backend_proof` and `cuda_backend_bench` on the real CUDA
  backend; evidence is under `docs/evidence/R12_1_1_CUDA_ENABLEMENT/` and
  original R12.1 blocked evidence remains under
  `docs/evidence/R12_1_CUDA_NATIVE_BACKEND/`. Existing R12.0 benchmark evidence
  is preserved. No overlap claim is made.

## 6. Minimal action originally required (superseded by R12.1.1 completion)

With explicit approval to install packages, provide CMake and a CUDA 13.x
toolkit compatible with driver 620.85.02 / CUDA UMD 13.5:

```sh
# Example only; this campaign did not install anything.
# Install a CUDA 13 development toolkit (nvcc, headers, libcudart/libcublas/
# libcublasLt shared and link libraries) and CMake, with a supported host g++.
sh scripts/setup-native-cuda.sh --check
sh scripts/setup-native-cuda.sh --clean-build
sh scripts/setup-native-cuda.sh --verify-artifact --json docs/evidence/R12_1_CUDA_NATIVE_BACKEND/cuda_artifact_verified.json --expected-sha256 <hash>
FORGE_LLAMA_DIR=... FORGE_LLAMA_BUILD_DIR=build-cuda \
  cargo test -p forge-core --test gpu_backend_cuda_real --locked -- --ignored --nocapture --test-threads=1
FORGE_LLAMA_DIR=... FORGE_LLAMA_BUILD_DIR=build-cuda \
  cargo run --quiet -p forge-core --example cuda_backend_proof --locked \
  > docs/evidence/R12_1_CUDA_NATIVE_BACKEND/native_backend_proof.json
```

Expected completion proof: example exits `0`, JSON has
`"status":"complete"`, `"executed_on_gpu":true`, `within_tolerance: true`,
non-empty `max_abs_diff`, backend name `CUDA*`, and zero runtime owned/inflight
counters after release. Also rerun the full CPU/cuda suites and record artifact
hash across a second clean rebuild to establish reproducibility. If any native
backend cannot accept R12.0 buffers/streams at a future pin, update the explicit
resource contract rather than assuming compatibility; a new ordered native
patch may be justified only with a concrete API need and reproducible build.

## 7. Documentation updates

- New: `docs/R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md` (this file),
  `docs/evidence/R12_1_CUDA_NATIVE_BACKEND/`.
- Updated: `docs/R12_0_GPU_ARCHITECTURE.md`, `docs/API_COMPATIBILITY.md`,
  `docs/NATIVE.md`, `docs/NATIVE_BACKEND_MAINTENANCE.md`,
  `docs/STREAMING_EXECUTION.md`, `docs/PAGED_KV.md`,
  `docs/RAMFORGE_STREAMING_EXECUTION_CONTRACT.md`,
  `docs/RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md`, `docs/VERIFICATION.md`,
  `docs/PROJECT_STATE.md`, `docs/roadmap/FORGECORE_DEVELOPMENT_ROADMAP.md`,
  `docs/README.md`, `README.md`, `CHANGELOG.md`.

## 8. Remaining work by milestone

- **R12.2 Dense Streaming (future):** requires CUDA backend build + external
  dense buffer import design/native patch (pinned CUDA has no external device
  pointer buffer import); demand-paged host→device streaming over R12.0
  streams/leases; CUDA dense kernel consumption; parity/evidence. Current
  R12.1 gives device mapping, session, ownership contract, bridge copies and
  proof scaffolding only.
- **R12.3 Expert Streaming (implemented later in R12.3):** requires dynamic expert GPU slice
  binding/import contract (not supported by pinned CUDA backend), per-expert
  lifetime streams/leases, mixed dense/expert scheduling and real MoE GPU
  evidence.
- **R12.4 Paged KV & Attention (future):** requires GPU KV block allocation,
  external/device block transfer and paged-attention kernel integration
  (pinned ggml CUDA attention uses internal KV/backends; CPU R11.7 paged-KV
  contract is not device execution), plus quantization/format scope and real
  model evidence.
- Also deferred: toolkit build reproducibility on a CUDA-equipped host;
  end-to-end model offload smoke/offload real model tests; multi-GPU; CUDA
  graph capture validation beyond existing ggml backend support.
- R12.2 follow-up: adds an explicit non-owning external CUDA device-buffer
  wrapper (patch 0009) and the first real CUDA streaming path
  (`GpuDenseStreaming`). The R12.1 ownership facts and historical evidence are
  preserved; `GpuGgmlResourceContract` now also reports
  `explicit_non_owning_device_buffer_wrap` (implicit
  `external_device_pointer_import` and stream/event adoption remain false). See
  [`R12_2_CUDA_DENSE_STREAMING.md`](R12_2_CUDA_DENSE_STREAMING.md).
