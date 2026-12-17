# R12.1.1 CUDA toolchain enablement and native GPU execution validation

Status: **COMPLETE** (2026-12-17; historical milestone — R12.2 later adds
patch 0009 and external CUDA dense streaming, see
[`R12_2_CUDA_DENSE_STREAMING.md`](R12_2_CUDA_DENSE_STREAMING.md)).

R12.1.1 closes the R12.1 CUDA enablement gap without installing packages or
changing the pinned upstream revision. A compatible extracted CUDA 13.5 toolkit
and CMake installation was found in the existing user cache, activated through
environment variables, verified with a minimal CUDA Runtime program, used to
build the pinned ggml CUDA backend from a clean checkout with all eight native
patches, loaded successfully, and used to execute genuine native ggml CUDA
computation on the NVIDIA GeForce RTX 3050 Laptop GPU. CPU/GPU numerical parity
and resource cleanup are demonstrated.

No packages were installed, no system configuration was changed, no driver was
modified or replaced, and no RAMforge or root-forge files were touched.

## 1. Repository and initial state

- Branch: `main`.
- Initial/final R12.1 HEAD before R12.1.1 work:
  `af82037b79b8bb65aa75c025192e6052ee1de619`.
- Worktree clean; remote `main` matched.
- Native pin verified: `v0.5.0` / `7fe450e19305b828c199d602c23a8337aaa1f03b`.
- Native manifest: 8 ordered patches, 24 patched files, hashes and clean replay
  verified (`native_patches.py hash-check`, `verify-applied`, `verify-series`).

## 2. Toolchain/environment audit and dependency plan

### 2.1 Hardware and driver

- GPU: `NVIDIA GeForce RTX 3050 Laptop GPU`, PCI `00000000:01:00.0`
  (driver API form `0000:01:00.0`), compute capability `8.6`, 4096 MiB VRAM.
- Driver: `620.85.02`, CUDA UMD `13.5`; `/usr/lib/libcuda.so.1` works;
  `cuInit(0)` succeeds and reports API version `13050` (13.5), 1 device.
- OS: CachyOS Linux; `pacman`/`yay` present; no package manager transaction
  was performed.

### 2.2 Existing compatible toolkit discovery (no installation required)

The initial R12.1 audit looked only at system/PATH locations. A read-only R12.1.1
audit found a **pre-existing extracted user-cache toolchain** at:

`/home/neon/.cache/ramforge-toolchain/root`

Contents verified read-only:

| Component | Path/version |
|---|---|
| CUDA toolkit | `/home/neon/.cache/ramforge-toolchain/root/opt/cuda`, package `cuda-13.5.0-1-x86_64.pkg.tar.zst` |
| `nvcc` | `.../opt/cuda/bin/nvcc`, `Cuda compilation tools, release 13.5, V13.5.37` |
| CUDA headers | `.../opt/cuda/include/cuda_runtime.h`, `.../opt/cuda/include/cuda.h` (`CUDART_VERSION 13050`) |
| CUDA runtime | `libcudart.so.13.5.37`, `libcublas.so.13.10.0.20`, `libcublasLt.so.13.10.0.20` under `.../opt/cuda/lib64` (symlink to `targets/x86_64-linux/lib`) |
| CMake | `.../usr/bin/cmake`, version `4.5.1` (requires `.../usr/lib` on `LD_LIBRARY_PATH` for `libjsoncpp`/`librhash`/`libcppdap`) |
| Cached packages | `cuda-13.5.0-1`, `cmake-4.5.1-1.1`, `cccl-3.5.0-1`, `jsoncpp`, `rhash`, `cppdap`, plus Vulkan/SPIR-V headers — no installation performed |

Selected toolchain activation for every command in this campaign:

```sh
CACHE="/home/neon/.cache/ramforge-toolchain/root"
export CUDA_HOME="$CACHE/opt/cuda"
export CUDA_PATH="$CACHE/opt/cuda"
export CUDAToolkit_ROOT="$CACHE/opt/cuda"
export PATH="$CACHE/usr/bin:$CACHE/opt/cuda/bin:$PATH"
export LD_LIBRARY_PATH="$CACHE/opt/cuda/lib64:$CACHE/opt/cuda/targets/x86_64-linux/lib:$CACHE/usr/lib:/var/tmp/forge-toolchain/native-r1211/build-cuda/bin:${LD_LIBRARY_PATH:-}"
export FORGE_LLAMA_DIR="/var/tmp/forge-toolchain/native-r1211"
export FORGE_LLAMA_BUILD_DIR="build-cuda"
```

**Compatibility decision:** CUDA 13.5.37 matches the installed CUDA UMD 13.5 /
driver 620.85.02, matches the pinned ggml CUDA backend's CUDA 13.2+ APIs
(`CUDA_CUDART` `.so.13`, `CUDART_VERSION >= 11.8`, `GGML_CUDA_COMPRESSION_MODE`
supported since CUDA 12.8), and supports the available host compiler
`g++ (GCC) 16.2.1`. `g++-15` is not installed; `nvcc -ccbin /usr/bin/g++`
compiled successfully and CMake recorded `/usr/bin/g++` as
`CMAKE_CUDA_HOST_COMPILER`.

**Package changes:** none. No `pacman` install/upgrade/remove was executed; the
only write outside `/tmp` was the clean isolated native checkout/build under
`/var/tmp/forge-toolchain/native-r1211` (external to the repository).

### 2.3 Toolchain verification (Phase C)

Minimal reproducible CUDA Runtime program `scripts/cuda_runtime_smoke.cu`
compiled with `nvcc` and run through
`scripts/setup-native-cuda.sh --runtime-smoke`:

- compile rc `0`; run rc `0`;
- `device_count=1`;
- `device_name=NVIDIA GeForce RTX 3050 Laptop GPU`;
- `compute_capability=8.6`;
- `total_global_mem_bytes=3974103040`;
- `runtime_version=13050`, `driver_version=13050`;
- `cudaMalloc` + 1 MiB H2D + D2H + `cudaDeviceSynchronize` byte verification
  `allocation_transfer_sync_ok=true`.

Evidence: `docs/evidence/R12_1_1_CUDA_ENABLEMENT/cuda_runtime_smoke.json`.

## 3. Clean native ggml CUDA build (Phase D)

- Fresh isolated checkout: `/var/tmp/forge-toolchain/native-r1211/src`
  (local clone of the pinned git object store, detached at
  `7fe450e19305b828c199d602c23a8337aaa1f03b`, clean worktree).
- Applied all eight patches with `scripts/native_patches.py apply`; verified
  all 24 patched file hashes and clean replay.
- Build command:

  ```sh
  FORGE_LLAMA_DIR=/var/tmp/forge-toolchain/native-r1211 \
    sh scripts/setup-native-cuda.sh --clean-build
  ```

  The script ran preflight (ready), configured CMake with `GGML_CUDA=ON`,
  `GGML_CPU=ON`, `GGML_CPU_REPACK=ON`, `GGML_CUDA_FA=ON`,
  `GGML_CUDA_GRAPHS=ON`, `GGML_CUDA_NCCL=OFF`,
  `CMAKE_CUDA_ARCHITECTURES=86-real`, CUDA compiler 13.5.37, host compiler
  `/usr/bin/g++`, then built and verified artifact/load.
- Build tree: `/var/tmp/forge-toolchain/native-r1211/build-cuda`.
- Artifact: `build-cuda/bin/libggml-cuda.so.0.25.1`.
- SHA-256: `1a1f6d7bbaf111edccecd11e0481ee0f7dbca9fbd530b9b926a1638c20ee4207`.
- Required exported symbols present (`ggml_backend_cuda_reg`,
  `ggml_backend_cuda_init`, `ggml_backend_cuda_buffer_type`,
  `ggml_backend_cuda_host_buffer_type`, `ggml_backend_is_cuda`,
  `ggml_backend_cuda_get_device_count`; 1116 defined dynamic symbols total).
- Missing runtime libraries: none. Artifact mtime is newer than the newest
  patched source file; `artifact_older_than_newest_source=false` (not stale).
- Backend dynamic load/runtime probe (`--verify-load`): status `ok`, stage
  `runtime_initialization`, backend devices `CUDA0` (type GPU/1, description
  NVIDIA GeForce RTX 3050 Laptop GPU) and `CPU` (type CPU/0), 1 CUDA device.
- Build log and summary:
  `docs/evidence/R12_1_1_CUDA_ENABLEMENT/native_cuda_build.log`,
  `toolchain_and_build_summary.json`, `artifact_verification.json`,
  `backend_load.json`, `environment_inspection.json`.

## 4. forgeCORE ↔ ggml integration validation (Phase E)

- R12.0 runtime discovers CPU device + 1 CUDA device; `device_pci_bus_id`
  reports `0000:01:00.0`, matching the ggml CUDA device's PCI `device_id`.
- `GpuRuntime::ggml_integration()` status is `NativeCudaAvailable` with
  `mapped_devices=1`; mapping identity is `PciBusId`, ggml device `CUDA0`,
  backend registration `CUDA`, device type `Gpu`.
- `GpuRuntime::open_ggml_backend(cuda_device)` opens the actual native ggml
  CUDA backend (`Backend::open_device`), name `CUDA0`, device type `Gpu`,
  default buffer type name `CUDA0`.
- Explicit resource contract verified: R12.0 and ggml own separate buffers;
  `external_device_pointer_import=false`, `external_host_pointer_import=false`,
  `shared_stream=false`, `shared_event_or_fence=false`,
  `cross_runtime_buffer_sharing=false`, `copy_between_owners_required=true`.
  Source audit of the pinned backend confirms why: the CUDA device interface
  sets `buffer_from_host_ptr = false`/NULL, has no constructor taking an
  external CUDA device pointer, and exposes no API to adopt an external
  stream/event. No speculative native patch was added for R12.1.1.
- Safe host-buffer ↔ F32-tensor bridge succeeded in both directions using R12.0
  pinned host buffers and ggml CUDA tensors (`upload_tensor_from_host_buffer`,
  `download_tensor_to_host_buffer`); raw pointers remain internal.
- Error/cleanup/shutdown behavior: repeated session open/synchronize/drop,
  runtime shutdown after proof, resource counters return to zero.

## 5. Real native GPU execution proof (Phase F)

Commands:

```sh
# Fresh CUDA build environment exported as in section 2.2
cargo test -p forge-core --test gpu_backend_cuda_real --locked -- \
  --ignored --nocapture --test-threads=1
cargo run --quiet -p forge-core --example cuda_backend_proof --locked \
  > docs/evidence/R12_1_1_CUDA_ENABLEMENT/native_backend_proof.json
```

Observed proof (`native_backend_proof.json`):

- Physical GPU: NVIDIA GeForce RTX 3050 Laptop GPU, UUID
  `ef7fd3404f6382d10104881539800c41`, PCI `0000:01:00.0`.
- Actual native backend: ggml `CUDA0`, device type `Gpu`, default buffer type
  `CUDA0`; mapped from R12.0 device index 1 via `PciBusId`.
- R12.0 driver path on the same GPU: 64 KiB pinned async H2D/D2H roundtrip,
  both completed, data byte-verified, operations drained
  (`inflight_after=0`, `owned_bytes_after_release=0`).
- Native ggml CUDA operation: F32 matmul, `K=16, M=4, N=8`,
  input A `[16,4]`, input B `[16,8]` (B packed `[n,k]` as ggml requires),
  output `[4,8]` = 32 elements. Inputs uploaded from R12.0 pinned host buffers
  through the safe bridge; result downloaded into an R12.0 pinned host buffer;
  scalar CPU dot-product reference compared:
  - max absolute difference = `0.00000024` (`2.4e-7`);
  - tolerance `0.0001`; `within_tolerance=true`, `parity=true`.
- Timing fields in proof (single run): backend open `204,577 ns`; R12.0
  alloc/release `572,843 / 249,921 ns`; ggml upload+matmul+download
  `55,813,131 ns`; explicit synchronize wait `830 ns`; wall `1,321 ns`.
- Resource cleanup: runtime owned bytes `0`, inflight operations `0`; repeated
  test also verified 3 repeated matmuls, second backend session open/sync/drop,
  runtime shutdown and `GpuError::Shutdown` on post-shutdown stats.
- The test/proof fails if the opened backend is not a CUDA GPU backend or if
  buffer type is not CUDA; no CPU fallback can satisfy the proof.

`native_proof_test.log` records the ignored integration test passing:
`native CUDA proof OK: gpu=NVIDIA GeForce RTX 3050 Laptop GPU
pci=Some("0000:01:00.0") backend=CUDA0 buffer_type=CUDA0 mapping=PciBusId
shape=[16,4]x[16,8] max_abs_diff=0.00000023841858 compute_ns=81406119
sync_wait_ns=979`.

## 6. Regression validation (Phase G)

Validation categories are intentionally separate:

| Category | Result |
|---|---|
| CPU-only default workspace suite (CPU native build, R11.4–R12.1) | **501 passed, 0 failed, 49 ignored** |
| CUDA-enabled build default workspace suite (CPU tests + R12.1 CPU-safe backend tests) | **501 passed, 0 failed, 49 ignored** |
| ForgeCORE R12.0 real CUDA **Driver API** tests (`gpu_foundation_cuda`) | **7 passed** |
| ForgeCORE R12.0 legacy `forge-staging` **Driver API** tests (`--ignored`) | **9 passed** |
| `forge-core` R12.1 CPU-safe backend integration tests (`gpu_backend_integration`) | **3 passed** |
| **CUDA Runtime API** smoke (`runtime-smoke`) | **1 compiled + 1 run passed** |
| ggml CUDA backend build/artifact/load verification | **build / artifact / load passed** |
| **Native ggml CUDA computation** proof test + example | **1 passed, example status complete, `executed_on_gpu=true`** |
| Native pin and eight-patch clean replay | **passed, 24 files** |
| `cargo fmt --all -- --check`, strict Clippy, rustdoc `-D warnings` | passed |
| `sh scripts/check-docs.sh`, `check-fixtures.sh` | passed |
| MSRV Rust 1.88 `cargo check --workspace --locked --all-targets` | passed (isolated toolchain) |
| `sh scripts/verify.sh` (CPU-only build) | passed |

The ignored CUDA backend proof test remains `#[ignore]` so ordinary CPU-only CI
stays green; it is executed explicitly with a CUDA-enabled native build and the
toolchain/runtime environment above.

## 7. Benchmark and evidence (Phase H)

Command:

```sh
cargo run --quiet -p forge-core --example cuda_backend_bench --locked \
  > docs/evidence/R12_1_1_CUDA_ENABLEMENT/cuda_backend_benchmark.json
```

Measured median values (p50, host wall/event time on this RTX 3050 Laptop GPU;
16 iterations for ggml op, 9 for 16 MiB transfers, 5 for backend open):

| Measurement | p50 |
|---|---:|
| ggml CUDA backend open (native init) | 144,104 ns |
| backend session synchronize (idle) | 1,881 ns |
| R12.0 allocate pair (4 MiB pinned + 4 MiB device) | 840,321 ns |
| R12.0 release pair | 287,686 ns |
| R12.0 pinned H2D 16 MiB (event duration) | 5,575,232 ns |
| R12.0 pinned D2H 16 MiB (event duration) | 5,033,696 ns |
| ggml bridge upload A+B (K=128/M=64/N=64, 64 KiB total) | 44,679 ns |
| ggml CUDA `matmul` end-to-end (`Tensor` safe op) | 46,035 ns |
| ggml bridge download result (16 KiB) | 19,195 ns |
| explicit synchronize after compute | 508 ns |
| ggml idle synchronize | 285 ns |

Parity for the benchmark matrix (`K=128, M=64, N=64`, 16 timed iterations plus
warmups): `max_abs_diff=0.00000334` (`3.34e-6`), tolerance `1e-4`,
`within_tolerance=true`. Cleanup: before release owned bytes `81920`, inflight
`0`; after release owned bytes `0`, inflight `0`, active leases `0`.

Interpretation limits: `ggml_matmul_end_to_end` is host wall time for the
existing safe `Tensor` matmul call (includes ggml graph dispatch and backend
synchronization inside the op); upload, compute, download, and sync are
recorded separately. R12.0 and ggml own independent streams/buffers; no
shared-stream, asynchronous overlap or sustained model throughput claim is
made. Single-run proof timings (section 5) differ from warm benchmark medians.

Evidence directory: `docs/evidence/R12_1_1_CUDA_ENABLEMENT/`:

- `environment_inspection.json` / `.log`, `setup_check.json` / `.log`
- `cuda_runtime_smoke.json` / `.log`
- `toolchain_and_build_summary.json`
- `native_cuda_build.log`
- `artifact_verification.json` / `.log`
- `backend_load.json` / `.log`
- `native_backend_proof.json`, `.stderr`, `native_proof_test.log`
- `cuda_backend_benchmark.json`, `.stderr`

Existing R12.0/R12.1 evidence directories are unchanged.

## 8. Pipeline additions/improvements in R12.1.1

- Added `scripts/cuda_runtime_smoke.cu` and `runtime-smoke` command in
  `scripts/cuda_backend_check.py` + `--runtime-smoke` in
  `scripts/setup-native-cuda.sh` to compile and run the minimal CUDA Runtime
  allocation/transfer/synchronization probe and emit JSON.
- Existing `--inspect`, `--check`, `--clean-build`, `--verify-artifact`,
  `--verify-load` worked against the discovered cached toolchain without code
  changes; `--verify-artifact --expected-sha256 <hash>` validated the fresh
  artifact hash.
- Added `crates/forge-core/examples/cuda_backend_bench.rs`, strengthened
  `gpu_backend_cuda_real` with default-buffer-type CUDA validation, repeated
  operations, second-session reopen and shutdown checks, and strengthened
  `cuda_backend_proof` with default buffer type evidence.
- No public Rust API changes, no `GpuError` variant changes, no C ABI changes,
  no native patch changes. Pinned upstream revision and all eight patches remain
  byte-identical.

## 9. Reproducibility and next steps

On this host, source the environment from section 2.2 and run:

```sh
sh scripts/setup-native-cuda.sh --check
sh scripts/setup-native-cuda.sh --runtime-smoke --json /tmp/cuda-runtime-smoke.json
# build from a clean checkout containing the pinned source + eight patches:
FORGE_LLAMA_DIR=/var/tmp/forge-toolchain/native-r1211 \
  sh scripts/setup-native-cuda.sh --clean-build
sh scripts/setup-native-cuda.sh --verify-artifact --json /tmp/artifact.json \
  --expected-sha256 1a1f6d7bbaf111edccecd11e0481ee0f7dbca9fbd530b9b926a1638c20ee4207
sh scripts/setup-native-cuda.sh --verify-load --json /tmp/load.json
cargo test -p forge-core --test gpu_backend_cuda_real --locked -- --ignored --nocapture --test-threads=1
cargo run --quiet -p forge-core --example cuda_backend_proof --locked
cargo run --quiet -p forge-core --example cuda_backend_bench --locked
```

On a host without the cached user toolchain, install CMake and a CUDA 13.5
development toolkit compatible with the driver (nvcc, headers,
`libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`, supported host g++)
or point `CUDA_HOME`/`PATH`/`LD_LIBRARY_PATH` at an existing installation, then
all commands above apply unchanged. The build is single clean build from the
clean isolated checkout and records artifact hashes; a repeat clean build can
be compared with `--verify-artifact --expected-sha256 <recorded-hash>`.

R12.1.1 closes R12.1 native backend integration. It does **not** implement
dense/expert/paged-KV CUDA streaming or full GPU model inference; those remain
R12.2/R12.3/R12.4 (R12.2/R12.3 were subsequently implemented; R12.4 remains future).
