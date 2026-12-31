# Native llama.cpp/ggml dependency — runbook

ForgeCore dynamically links a pinned upstream llama.cpp/ggml build. The
native tree always lives **outside the workspace** under
`$FORGE_LLAMA_DIR` (default `/var/tmp/forge-native`):

```text
$FORGE_LLAMA_DIR/
  src/      pinned upstream checkout (tag b13531) + tracked patch series
  build/    CMake tree; shared libs land in build/bin/
  tools/    ephemeral cmake binary (if the system has none)
  models/   optional local test fixtures (never in the repo)
  probes/   ephemeral C harnesses (e.g. the P6 abort battery; never in the repo)
```

`/var/tmp` is the default instead of `/tmp` because `/tmp` is a ~1 GB
tmpfs in this environment while `/var/tmp` sits on the main disk. Both
are outside the persisted workspace, so the native tree is rebuilt per
session. Override `FORGE_LLAMA_DIR` if needed, but never point it under
`/home/user/`.

## Prerequisites

- `git`, `gcc`/`g++`, `make` on `PATH`.
- `cmake` on `PATH`. If the system has none, install the ephemeral
  binary (outside the repo):

```sh
mkdir -p "$FORGE_LLAMA_DIR/tools" && cd "$FORGE_LLAMA_DIR/tools"
curl -sSfL https://github.com/Kitware/CMake/releases/download/v4.1.2/cmake-4.1.2-linux-x86_64.tar.gz -o cmake.tar.gz
tar xzf cmake.tar.gz && rm cmake.tar.gz
```

`sourcing scripts/env.sh` picks this cmake up automatically.

## Quickstart

```sh
. /home/user/forgeCORE/scripts/env.sh
sh /home/user/forgeCORE/scripts/setup-native.sh   # clone (pinned) + CMake build
cd /home/user/forgeCORE && cargo test --workspace
```

`setup-native.sh` clones `--depth 1 --branch b13531`, verifies the
checkout resolves to commit `517de4be6d22b2a9d6612a384d8d4520ba519cd5`
(aborting otherwise), applies the ordered, hash-verified series listed in
[`patches/native-manifest.json`](../patches/native-manifest.json) via
`scripts/native_patches.py`, configures with `BUILD_SHARED_LIBS=ON` and
tests/examples/tools off, and builds with all cores. Re-running it reuses the
checkout, verifies/skips an already-applied series, and rebuilds incrementally.
See [`NATIVE_BACKEND_MAINTENANCE.md`](NATIVE_BACKEND_MAINTENANCE.md) for the
series layout, manifest hashes, upgrade and conflict-porting procedures.

**Current series (2027-01-01, N2.2 baseline + N2.3 assurance +
FC-PAGED-FORK-01 + FC-PAGED-KV-B3 + FC-REAL-MODEL-VALIDATION +
FC-PAGED-KV-ARCHITECTURE-EXPANSION):**
**19 ordered patches / 30 changed files**, manifest SHA-256
`5db2fecc52d1099b815a346d77540f1bc68e28c0502b6a76d41f55cbabb390d0`, on pinned
target tag **`b13531`** `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (migrated
from `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`). Patches 0001–0014
are the N2.2/N2.3 semantically re-authored target series (split model
classes/memory transactions/split CUDA sources; obsolete `iqp.cpp` hunks
retired; added `n_rot_k`/`n_rot_v` KV fields handled internally; patch 0006
paged multi-stream splitter fix; `deepseek41`/`hy_v4_flash` Rust bound
detection fixes). Additive patch 0015 adds atomic model-level populated GPU
paged-KV sequence fork (`llama_context_paged_kv_fork_sequence`); additive patch
0016 adds atomic model-level expert group bind/replace/unbind
(`llama_context_stream_bind_expert_group`,
`llama_context_stream_unbind_expert_group`); additive patch 0017 aligns CPU
paged-attention arithmetic with the current `b13531` baseline; additive patch
0018 centralizes paged-KV architecture admission (`llama`/`qwen2`/`qwen2moe`/
`gptneox`) and explicitly rejects nextn/MTP layers and separate indexer/
sparse-attention caches; additive patch 0019 matches the baseline flash
numerical accumulation path for CPU paged attention (see
[`evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md`](evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md) and
[`evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md`](evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md)).
Raw `forge-sys` mirrors/probes cover the additive symbols. N2.3 historical
validation: clean CPU/CUDA builds pass; workspace CPU **547/0/78**; RTX 3050
hardware suites **44/44** (staging 11/11, gpu_foundation_cuda 7/7, CUDA native
26/26 incl. 5 applicable paged-KV tests with mixed multi-sequence assertion;
Qwen2.5 model-env test skipped); strict Clippy/fmt/rustdoc pass. See
[`docs/evidence/N23_PROVIDER_ASSURANCE_2026-12-22/`](evidence/N23_PROVIDER_ASSURANCE_2026-12-22/README.md),
[`docs/evidence/N22_NATIVE_BASELINE_ADVANCEMENT_2026-12-22/`](evidence/N22_NATIVE_BASELINE_ADVANCEMENT_2026-12-22/README.md),
[`docs/PAGED_KV_POPULATED_FORK.md`](PAGED_KV_POPULATED_FORK.md) and
[`docs/NATIVE_EXPERT_GROUP_ATOMICITY.md`](NATIVE_EXPERT_GROUP_ATOMICITY.md).
**FC-PAGED-KV-ARCHITECTURE-EXPANSION validation was executed on 2027-01-01**
on the exact 19-patch / 30-file series: CPU and CUDA-linked workspace
**623/0/105** top-level each; `paged_kv_execution` **12/0** including
`tiny-gptneox.gguf` F32/F16/BF16 flash/no-flash CPU parity; real GPT-NeoX-20B
CPU paged-KV all four cases `0.000000000`; Qwen2.5 CPU/CUDA paged-KV
revalidated; RTX 3050 `cuda_paged_kv_real` **7/0** including tiny GPT-NeoX
model-level CUDA paged-KV and `cuda_paged_kv_ownership_real` **10/0**. NemoChonk
and DeepSeek remain fail-closed (NemoChonk is a recurrent/attention hybrid
with a separate sparse indexer cache); see
[`evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md`](evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md).
**FC-PAGED-FORK-01, FC-PAGED-KV-B3 and patch 0017 validation was executed on
2026-12-31** on the exact 17-patch / 30-file series: fresh CPU and CUDA 13.5
native builds, workspace **622/0/104** top-level each and RTX 3050 paged-KV
suites **16/0** including populated fork, expert-group atomicity and real
Qwen2.5 CUDA paged-KV; see
[`docs/evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md)
and [`docs/evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md`](evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md)
(published historical campaigns remain in
[`docs/evidence/FC_PAGED_FORK_01_2026-12-27/README.md`](evidence/FC_PAGED_FORK_01_2026-12-27/README.md)
and [`docs/evidence/FC_PAGED_KV_B3_2026-12-28/README.md`](evidence/FC_PAGED_KV_B3_2026-12-28/README.md)).
Historical milestone paragraphs below mentioning `v0.5.0`, 11/12/13/14/15/16
patches or 29/30 files describe their milestone state.

The tracked series adds several narrow capabilities:

- **Paged-KV architecture capability gate (patch 0018, 2027-01-01):**
  `llama_arch_supports_paged_kv` is the single admission point for `llama`,
  `qwen2`, `qwen2moe` and verified standard-attention `gptneox` (44 layers,
  64/64 heads, head dim 96, partial RoPE 24, fused QKV, parallel residual,
  single homogeneous KV cache); `llama_kv_cache` also explicitly rejects
  nextn/MTP layers and separate indexer/sparse-attention caches. NemoChonk
  (32 recurrent SSM layers + 8 attention layers + separate K-only indexer
  cache) and DeepSeek (MLA) remain fail-closed.
- **Flash paged-attention numerical parity (patch 0019, 2027-01-01):**
  matches baseline flash F16/F32 vector FMA V accumulation (AVX-512/AVX2 with
  scalar fallback) and FMA-contracted softmax sum update; fixes real
  GPT-NeoX-20B flash logits divergence (~0.63) and preserves exact Qwen2.5
  parity (`0.000000000` across flash/no-flash F16/F32).
- **CPU paged-attention baseline parity (patch 0017, 2026-12-31):**
  `src/llama-kv-cache.cpp` paged CPU attention keeps F32 query vectors/softmax
  weights for F16 KV, uses mixed F16-storage × F32-query and BF16×BF16 dots,
  emulates the flash graph's F32→F16 K/V cast and accumulates flash V in F32.
  Fixes real-model logits divergence introduced by the current baseline's
  arithmetic; no ABI or changed-file count change. Validated on real Qwen2.5
  CPU paged-KV (`0.000000000` parity) and RTX 3050 CUDA paged-KV.
- **Atomic model-level populated GPU paged-KV fork (patch 0015, 2026-12-27):**
  `llama_context_paged_kv_fork_sequence` shares a source sequence's block
  table/refs and copies its cell/position membership into the destination
  sequence with exact source/destination generation validation and staged
  allocation-failure rollback. Exposed through the existing
  `Context::gpu_paged_kv_fork_sequence` API and additive
  `CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION = 1`; no upstream pin or
  changed-file count change (still 30 files). Validation deferred in
  FC-PAGED-FORK-01; see [`PAGED_KV_POPULATED_FORK.md`](PAGED_KV_POPULATED_FORK.md).
- `LLAMA_LOAD_MODE_MMAP_NO_PREFETCH = 5`, which passes `prefetch=false` to the
  existing `init_mappings` path.
- Read-only effective placement (`llama_model_effective_gpu_layers`,
  `llama_model_layer_device_type`, `llama_model_output_device_type`). It
  reports the devices assigned by the loader after initialization; it does
  not prove allocation, residency, or actual execution. A CPU-only load
  reports zero offloaded layers and CPU layer devices.
- `llama_model_release_pages()`, which walks only that model's own
  file-backed mappings and calls Linux `madvise(MADV_DONTNEED)` on their
  mapped fragments. It does not unmap memory or invalidate tensor pointers.
  Other platforms return `ENOTSUP`.
- An execution-quiescence gate. A context acquires a shared lock before
  asynchronous graph submission and releases it only after
  `llama_synchronize` (or context destruction) observes completion. Page
  release takes the exclusive side with `try_to_lock` and returns `EBUSY`
  instead of blocking while any context has work in flight. This protects the
  physical page-release boundary; it is not an intra-decode lifetime proof.
- Model/context lifetime diagnostics: a process-local model instance id,
  active/in-flight context counts, a point-in-time quiescent flag, per-context
  id and execution generation, and residency contract version 1. No native
  pointer is exposed.
- Tensor-to-mapping metadata (`llama_model_tensor_mapping_count` /
  `llama_model_tensor_mapping`) and `llama_model_release_tensor_pages()`,
  which validates tensor indices against exact model-owned mapping fragments.
  Pages shared with unselected file-backed tensors are skipped conservatively.
  Names are borrowed from the model; forgeCORE copies them immediately.
- `llama_model_prefetch_tensor_pages()` as a bounded Linux
  `MADV_WILLNEED` hint over validated tensor pages. It is not a synchronous
  read or a residency guarantee. It may share the execution gate because it
  never removes pages, but it serializes against an exclusive release.
- Read-only tensor graph helpers (`llama_tensor_op_name`,
  `llama_tensor_src_count`, `llama_tensor_src_name`) used by forgeCORE's
  bounded scheduler eval trace. The trace callback itself uses the pinned
  public `llama_context_params.cb_eval`; no native execution behavior changes
  when tracing is disabled.
- CPU node-dispatch observer support in `ggml/src/ggml-cpu` and
  `llama_context_set_node_dispatch_observer()`. It is opt-in, emits once per
  non-empty compute-enabled node from worker 0, and adds a barrier after event
  publication only while installed. It is a dispatch-start observation, not a
  tensor read or residency proof.
- Mapping identity and sampling metadata: `llama_tensor_mapping` carries
  mapping id/generation, file path/size, and validated page bounds;
  `llama_model_sample_tensor_pages()` performs bounded Linux `mincore()` over
  a named file-backed tensor range. A mapping-range API supports merged
  dispatch ranges after the caller has validated the mapping id/generation.
  Unsupported platforms and invalid/stale mappings return explicit status; no
  pointer is exposed.
- Static MoE expert placement and pre-layer actual-expert demand boundary
  (R11.3): `llama_model_expert_info` / `llama_model_expert_tensor_desc`
  classify routed vs shared expert tensors and layout facts;
  `llama_context_bind_expert_slices` validates and copies selected routed
  expert slices into model-owned aligned host slabs consumed by the CPU
  `MUL_MAT_ID` kernels (per-slice consume counter; explicit unbind/generation;
  device/repacked layouts rejected explicitly). `llama_context_set_expert_demand_observer`
  isolates `ffn_moe_topk-<layer>` and `ffn_moe_out-<layer>` through the
  scheduler callback, reads actual top-k ids after synchronization before MoE
  weight consumption, aborts cleanly on callback failure/cancel, and reports
  lifecycle counters. A scheduler callback returning false now aborts graph
  compute rather than silently continuing later splits. The `ggml_tensor`
  trailing padding field was replaced by an optional `expert_data` pointer
  (same struct size); `llama_model_params` layout is unchanged. Expert FFI
  entry points and scheduler callbacks translate C++ allocation/other
  exceptions into explicit errors/clean aborts rather than unwinding across C;
  bind batches pre-allocate all slot tables before committing, and
  callback-scoped binding is only allowed when the context is the sole active
  and in-flight context. See [`EXPERT_BOUNDARY.md`](EXPERT_BOUNDARY.md).
- R11.7 external paged-KV execution (CPU, opt-in `paged_kv`): metadata-only
  `llama_kv_cache` (no internal contiguous KV buffer allocation), external host
  block registry and per-sequence block-table C ABI, direct K/V store and paged
  attention graph custom ops with no contiguous copy/repack, completion/busy
  lifecycle and generation/COW validation. Supported models are CPU `llama`/
  `qwen2`/`qwen2moe`/`gptneox` standard-attention graphs with F32/F16/BF16 host
  blocks; unsupported models/configs fail explicitly. See [`PAGED_KV.md`](PAGED_KV.md) and
  [`RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md`](RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md).
- R11.8 unified streaming execution (CPU, patch 0007): model-scoped external
  resource registry and C ABI v1 for direct host dense-matrix `MUL_MAT` and
  callback-scoped routed-expert `MUL_MAT_ID` consumption (`copied_bytes = 0`),
  dense layout/alignment validation, unified resource/state observations and
  per-block paged-KV read/write counters. R11.4 host-slab and R11.7/R11.6
  paged-KV APIs are preserved. See [`STREAMING_EXECUTION.md`](STREAMING_EXECUTION.md).
- R11.9 complete CPU streaming (patch 0008): paged-KV eligibility extended to
  standard-attention `qwen2moe` (no MLA/SWA/PLE/multi-position), enabling
  deterministic all-three execution on `tiny-qwen2moe.gguf`; real dense+experts
  validation on DeepSeek-Coder-V2-Lite and full seven-combination lifecycle
  matrix. See [`R11_9_CPU_COMPLETION.md`](R11_9_CPU_COMPLETION.md).
- R12.0 provider-neutral GPU/device foundation (no upstream patch): the
  existing `forge-staging` native driver layer (`native/gpu_runtime.{h,cpp}`)
  dynamically loads `libcuda.so.1` and implements safe runtime-minted device,
  buffer, external host registration, device-view, stream/event/fence,
  transfer, lease/binding, observation and shutdown primitives exposed through
  `forge_core::gpu` (`GPU_RUNTIME_CONTRACT_VERSION = 1`). It needs no CUDA
  toolkit headers, `nvcc` or `libcudart`, leaves the eight-patch native series
  and pin unchanged, and preserves the legacy staging APIs. Real CUDA driver
  validation and benchmark evidence are in
  [`R12_0_GPU_ARCHITECTURE.md`](R12_0_GPU_ARCHITECTURE.md); no GPU model
  execution or dense/expert/paged-KV CUDA kernels are claimed.
- Build-time ABI verification: `forge-sys/build.rs` requires the pinned
  headers unconditionally, checks every bound `llama_*`/`ggml_*` declaration
  against those headers, compiles a small C probe against the actual headers,
  and generates compile-time Rust assertions for every mirrored `#[repr(C)]`
  struct size/field offset and bound enum constant. Any header/patch/ABI drift
  fails `cargo check`/tests before linking.

It does not change `llama_model_params` layout or the default `AUTO`/`MMAP`
behavior. The upstream checkout HEAD remains the pinned SHA; the native
extensions are tracked as the ordered patch series plus machine-readable
manifest in this repository so the native tree is reproducible.

## Pin management

The pin is `LLAMA_TAG`/`LLAMA_SHA` at the top of
`scripts/setup-native.sh`, mirrored in `patches/native-manifest.json`
(`upstream.tag`/`commit`). To bump:

1. Edit the tag and expected SHA in `scripts/setup-native.sh` and the manifest.
2. Port/refresh the ordered series against the new checkout; keep changes
   minimal and update patch/file hashes in the manifest
   ([`NATIVE_BACKEND_MAINTENANCE.md`](NATIVE_BACKEND_MAINTENANCE.md)).
3. `rm -rf "$FORGE_LLAMA_DIR/src" "$FORGE_LLAMA_DIR/build"` and re-run
   the script.
4. Re-run `forge-sys` build (unconditional header/symbol check + C ABI probe),
   `sh scripts/verify-native-pin.sh` (clean-checkout series replay must
   reproduce the active tree), the full validation suite and MSRV check; if the
   C API changed, update `forge-sys` bindings/layout metadata and this doc and
   `docs/PIVOT.md`.

## Backend selection

The Rust API enumerates whatever the native build registered.
`registered_backends()` reports backend names and device counts;
`enumerate_devices()` reports individual devices. The default workspace
`build/` tree is CPU-only (`GGML_CUDA=OFF`). A separate `build-cuda/` tree can
be configured with the CUDA script below; running it requires CUDA runtime
libraries (for example `libcudart.so.13` and `libcublas.so.13`) on the loader
path in addition to the driver. To enable accelerators, reconfigure the native
tree with the ggml backend flags, e.g. `-DGGML_CUDA=ON` (see upstream
`ggml/CMakeLists.txt` for the full list), rebuild, and re-run the suite —
`enumerate_devices`, `registered_backends`, and the GPU probe test pick new
backends up with no Rust changes.

A CUDA build additionally requires a driver/kernel-module match, the CUDA
toolkit (`nvcc`), and compatible host compilers. Device discovery alone is not
proof of usable offload; check `registered_backends()`, device enumeration,
and the effective-placement readback after loading with a non-zero
`GpuLayers` request.

Prepare and build the separate CUDA tree with:

```sh
sh scripts/setup-native-cuda.sh --check            # driver/toolkit preflight
sh scripts/setup-native-cuda.sh --configure-only   # CMake configure only
sh scripts/setup-native-cuda.sh                    # configure + build
export FORGE_LLAMA_BUILD_DIR=build-cuda
```

The script preserves the pin and the manifested patch series, keeps `GGML_CPU=ON` and
`GGML_CPU_REPACK=ON`, disables NCCL (single-GPU), and verifies that
`libggml-cuda.so` exports `ggml_backend_cuda_reg`. It refuses to run when
`nvidia-smi` or `nvcc` is unusable.

## Validated CUDA build (2026-11-21)

A CUDA build was compiled and physically validated on the reference machine:

- GPU: NVIDIA GeForce RTX 3050 Laptop GPU, compute capability 8.6, 4 GiB VRAM.
- Driver/NVML: 620.70.06; CUDA toolkit 13.2.51; host compiler `g++-15`.
- Build: `native/build-cuda`; artifact `libggml-cuda.so.0.25.1` with SM 86
  cubins and exported `ggml_backend_cuda_reg`.
- Runtime: `registered_backends()` returns CUDA (1 device) and CPU (1 device);
  CUDA0 reports 3,974,103,040 bytes total.
- Physical model load and generation succeeded with 1, 8, and 31 requested
  layers. Native readback reported 8 effective layers (7 transformer + output)
  and 31 effective layers (30 transformer + output).
- CPU-only execution remains functional with the same CUDA build.

Use `FORGE_LLAMA_BUILD_DIR=build-cuda` when running forgeCORE or downstream
crates against the CUDA tree. The default `build` tree remains CPU-only.

### R12.0 driver-API validation versus then-blocked ggml CUDA build (2026-12-17; resolved by R12.1.1)

On the 2026-12-17 validation host an RTX 3050 Laptop GPU (driver 620.85.02,
CUDA UMD 13.5, `/usr/lib/libcuda.so.1`) is present, but `nvcc`, CUDA toolkit
headers / `/usr/local/cuda*` and runtime libraries
`libcudart.so.13`/`libcublas.so.13`/`libcublasLt.so.13` are absent. The
existing `native/build-cuda` artifact at that time could not load without those
runtime libraries and could not be rebuilt without the toolkit; the pinned ggml
CUDA backend build/load was **BLOCKED** at R12.0 submission and was later
resolved in R12.1.1 by discovering the existing cached CUDA 13.5.37/CMake
toolchain (see the R12.1.1 section below). The R12.0
provider-neutral GPU runtime uses only the CUDA **driver API** through
`dlopen("libcuda.so.1")`, so it works without the toolkit and was validated
against the real GPU (7 opt-in CUDA driver tests plus benchmark JSON under
`docs/evidence/R12_0_GPU_FOUNDATION/`). See
[`R12_0_GPU_ARCHITECTURE.md`](R12_0_GPU_ARCHITECTURE.md). To reproduce the
driver-level validation:

```sh
cargo test -p forge-core --test gpu_foundation --locked
cargo test -p forge-core --test gpu_foundation_cuda --locked -- --ignored --nocapture --test-threads=1
cargo run --quiet -p forge-core --example gpu_foundation_bench --locked
```

### R14 ownership extension — deferred release and paged-KV copy/fork/COW (2026-12-18, no new patch)

No new llama.cpp/ggml patch: R14 reuses R12.0 async D2D transfers and R13 CUDA
event interop. Adds exact per-resource deferred-release completion
(`NativeStreamingReleaseCompletion`, `*_with_completion` APIs), native
`GpuPagedKvCopyOperation`/`copy_block` (device-side D2D, `host_staging_bytes=0`),
atomic `fork_sequence`, transactional `cow_prepare_write` with native sequence
table updates for model contexts, and shared-block observations. Series remains
**12 patches / 29 changed files**; upstream pin unchanged. Real RTX 3050 tests:
`cuda_deferred_release_real` 2/2, `cuda_paged_kv_ownership_real` 3/3;
workspace CPU/CUDA **518 passed, 0 failed, 67 ignored**. See
[`R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md`](R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md),
handoff section 2.6 and `docs/evidence/R14_PAGED_KV_OWNERSHIP/`.

```sh
cargo test -p forge-core --lib native_streaming --locked
FORGE_LLAMA_BUILD_DIR=build-cuda cargo test -p forge-core --test cuda_deferred_release_real --locked -- --ignored --nocapture --test-threads=1
FORGE_LLAMA_BUILD_DIR=build-cuda cargo test -p forge-core --test cuda_paged_kv_ownership_real --locked -- --ignored --nocapture --test-threads=1
```

### R13 CUDA asynchronous execution foundation (patch 0012, 2026-12-18)

R13 adds explicit R12.0↔ggml CUDA event interop and targeted completion
fences. Native patch `0012-cuda-async-event-interop.patch` adds
`ggml_backend_cuda_record_event`/`ggml_backend_cuda_stream_wait_event` and
`llama_context_cuda_record_event`/`llama_context_cuda_stream_wait_event` for
single-CUDA-backend contexts, without sharing stream/event objects. Rust adds
`GpuRuntime::stage_host_from_file`, `wait_timeout` on events/fences/transfers,
`GpuGgmlSession` CUDA event/fence methods, `GpuAsyncOperation`/`GpuAsyncTensor`
(leases and tensors retained until completion; `cancel` returns
`CancellationUnsupported` in flight), async variants for dense/expert/paged-KV,
and `Context::cuda_record_event`/`cuda_wait_for_event`/
`cuda_record_completion_fence`/`cuda_wait_for_fence`. Series is now
**12 patches / 29 changed files**; upstream pin unchanged `v0.5.0`
(`7fe450e19305b828c199d602c23a8337aaa1f03b`). Clean CUDA artifact
`libggml-cuda.so.0.25.1` SHA-256
`64c614ddb7d64d018861fc3d6efe36383e2643d6ba6d51a57217736c430cb192`. Real
RTX 3050 validation: `cuda_async_real` 3/3, proof `status=ok` (async dense
vs sync diff `0.0`, expert parity `4.768e-7`, paged-KV parity `8.941e-8`,
model fence parity `0.0`, zero copies/leaks), CPU contract 3/3; no shared
streams/events, no in-flight cancellation, no multi-tier or overlapped
scheduler claim. See [`R13_CUDA_ASYNC_EXECUTION.md`](R13_CUDA_ASYNC_EXECUTION.md),
[`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md)
and `docs/evidence/R13_CUDA_ASYNC_EXECUTION/`.

```sh
cargo test -p forge-core --test cuda_async_cpu_contract --locked
FORGE_LLAMA_BUILD_DIR=build-cuda \
  cargo test -p forge-core --test cuda_async_real --locked -- --ignored --nocapture --test-threads=1
cargo run --quiet -p forge-core --example cuda_async_proof --locked
cargo run --quiet -p forge-core --example cuda_async_bench --locked
```

### R12.4 CUDA paged KV and native attention (patch 0011, 2026-12-17)

R12.4 reuses the shared `forge_core::native_streaming` registry for externally
managed CUDA paged KV blocks. Standalone `GpuPagedKv` and model-level
`Context::gpu_paged_kv_*` register external R12.0 device K/V blocks, bind
per-sequence logical-to-physical block tables and run native CUDA store and
attention kernels directly over the external pages with GQA, causal masking,
partial pages, F32/F16/BF16 and zero K/V payload staging copies. Real RTX 3050
validation covers standalone F32/F16/BF16 GQA parity, append/lifecycle,
tiny-qwen2moe F32/F16/BF16 model prefill/decode/page-boundary append,
multi-sequence/COW/error coverage, and Qwen2.5-1.5B Q4_0 behavioral/remapping/
corruption proof (exact `0.0` remapped logits, corruption diff `13.0`).

Native patch `0011-cuda-native-paged-kv-attention.patch` adds the optional
CUDA custom-op callback (`ggml_custom_4d_cuda`), paged-KV descriptor/exported
procs (`ggml_cuda_paged_kv_store/attn`,
`ggml_backend_cuda_paged_kv_store/attn`), metadata-only direct external-page
store/attention kernels, `LLAMA_PAGED_KV_BLOCK_FLAG_EXTERNAL_DEVICE` and llama
`paged_cuda` mode/graph emission/`EXTERNAL_DEVICE` placement. Series is now
**11 patches / 29 changed files**; upstream pin unchanged `v0.5.0`
(`7fe450e19305b828c199d602c23a8337aaa1f03b`). Clean CUDA artifact
`libggml-cuda.so.0.25.1` SHA-256
`73436fe3d063f07f2764ca8e7a2c1dd4cb7056cad6405b13414d3d9beb90d2fd`. See
[`R12_4_CUDA_PAGED_KV_ATTENTION.md`](R12_4_CUDA_PAGED_KV_ATTENTION.md),
[`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md)
and `docs/evidence/R12_4_CUDA_PAGED_KV_ATTENTION/`.

```sh
# R12.4 real GPU external paged KV/attention (Qwen2.5 model optional but required for that test):
FORGE_PAGED_KV_MODEL=/path/to/qwen2.5-1.5b-instruct-q4_0.gguf \
  cargo test -p forge-core --test cuda_paged_kv_real --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test gpu_paged_kv_cpu_contract --locked -- --nocapture
cargo run --quiet -p forge-core --example cuda_paged_kv_proof --locked
cargo run --quiet -p forge-core --example cuda_paged_kv_bench --locked
```

### R12.3 CUDA dynamic expert streaming and patch 0010 (2026-12-17)

R12.3 reuses the shared `forge_core::native_streaming` registry for externally
managed CUDA routed experts. Standalone `forge_core::GpuExpertStreaming` and
model-level `Context::gpu_expert_*` register immutable routed
`blk.<layer>.*_exps.weight` slices from R12.0 device allocations/views,
atomically bind/replace selected expert groups, and execute native ggml CUDA
`MUL_MAT_ID` directly over the external device pointers with zero staging copy
and native consumption counters. Real RTX 3050 validation covers standalone
F32 expert slices (parity `4.8e-7`, in-place update/replacement, stale
generation, deferred release) and the CUDA-offloaded `tiny-qwen2moe` fixture
(24 external experts; GPU parity `0`, CPU parity `0.000015847385`; in-place
external overwrite changes logits by `0.04974506`).

Native patch `0010-cuda-external-expert-streaming.patch` adds non-owning
expert-pointer-table buffer procs
(`ggml_backend_cuda_buffer_from_expert_ptrs` /
`ggml_backend_cuda_buffer_get_expert_ptr`), native `MUL_MAT_ID` external
pointer consumption/counters plus CUDA graph/fusion bypass, and external-device
placement validation/reporting (`LLAMA_STREAM_PLACEMENT_EXTERNAL_DEVICE`).
Series is now **10 patches / 26 changed files**; upstream pin unchanged
`v0.5.0` (`7fe450e19305b828c199d602c23a8337aaa1f03b`). Clean CUDA artifact
`libggml-cuda.so.0.25.1` SHA-256
`6fa91d5b6bacda5ea2d5de5e7cc65f3daa2679715cfff72aa3c9c23d943c221c`.
At R12.3 time CUDA paged KV (R12.4) remained unsupported/not started (later
added above). See
[`R12_3_CUDA_EXPERT_STREAMING.md`](R12_3_CUDA_EXPERT_STREAMING.md),
[`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md)
and `docs/evidence/R12_3_CUDA_EXPERT_STREAMING/`.

```sh
# R12.3 real GPU external expert streaming:
cargo test -p forge-core --test cuda_expert_streaming_real --locked -- --ignored --nocapture --test-threads=1
cargo run --quiet -p forge-core --example cuda_expert_streaming_proof --locked
cargo run --quiet -p forge-core --example cuda_expert_streaming_bench --locked
```

### R12.2 CUDA dense streaming and patch 0009 (2026-12-17)

R12.2 adds `forge_core::GpuDenseStreaming` and the shared
`forge_core::native_streaming` resource lifecycle. It registers an external
R12.0 CUDA device allocation or read-only device view as a dense F32 weight
matrix (`blk.N.*.weight` / `output.weight`, contiguous rank-2, 128-byte aligned),
binds it with generation validation, and executes native ggml CUDA `MUL_MAT`
directly over that external device pointer with zero staging copy, native
consumption counters, shared-read/operation leases, deferred release and CPU
parity on the RTX 3050.

Native patch `0009-cuda-non-owning-external-device-buffer.patch` adds the
non-owning `ggml_backend_cuda_buffer_from_device_ptr` wrapper and exposes it
through the CUDA backend registry proc table. The series is now **9 patches /
26 changed files**; the upstream pin remains `v0.5.0`
(`7fe450e19305b828c199d602c23a8337aaa1f03b`). At R12.2 time CUDA experts
(R12.3) and CUDA paged KV (R12.4) remained unsupported (both later added
above). See
[`R12_2_CUDA_DENSE_STREAMING.md`](R12_2_CUDA_DENSE_STREAMING.md),
[`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md)
and `docs/evidence/R12_2_CUDA_DENSE_STREAMING/`.

### R12.1 CUDA backend build/load pipeline and integration status (2026-12-17)

R12.1 adds `scripts/cuda_backend_check.py` and extends
`scripts/setup-native-cuda.sh` with separated environment inspection, preflight
(`--check`), configure/build, artifact verification
(`--verify-artifact`), dynamic load/runtime probe (`--verify-load`) and safe
`--clean-build`, plus JSON output and `--expected-sha256` for reproducibility
comparisons. The pipeline reports stages independently: missing prerequisite
(Python exit 2), artifact discovery/config/symbol failure (3), dynamic load
failure (4), runtime initialization failure (5). It never installs packages or
modifies the pinned checkout.

`forge_core::gpu::backend` maps R12.0 devices to ggml registry devices by PCI
bus id/ordinal and opens an owned ggml backend session for a mapped device. The
pinned ggml CUDA backend does not support external device-pointer buffer import
or adopting R12.0 streams/events; the safe API exposes these limits explicitly
and bridges data only by owner-API copies. No upstream patch was needed. On the
original R12.1 audit CMake/CUDA toolkit were not on PATH, but R12.1.1 found
the pre-existing extracted toolchain under
`/home/neon/.cache/ramforge-toolchain/root` (CUDA 13.5.37 + CMake 4.5.1) and
activated it via `CUDA_HOME`/`CUDAToolkit_ROOT`/PATH/LD_LIBRARY_PATH without
installing packages. `scripts/cuda_backend_check.py runtime-smoke`
(`scripts/setup-native-cuda.sh --runtime-smoke`) compiles/runs the CUDA Runtime
smoke program; clean build from an isolated checkout at the pin + eight patches
produced `libggml-cuda.so.0.25.1` SHA-256
`1a1f6d7bbaf111edccecd11e0481ee0f7dbca9fbd530b9b926a1638c20ee4207`; load probe
registered `CUDA0`+`CPU`; real native ggml CUDA F32 matmul proof passed with
CPU parity `2.4e-7` and benchmark cleanup zero. Driver API R12.0 validation
remains green. See
[`R12_1_1_CUDA_ENABLEMENT.md`](R12_1_1_CUDA_ENABLEMENT.md) and
[`R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md`](R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md);
evidence under `docs/evidence/R12_1_1_CUDA_ENABLEMENT/` and historical R12.1
evidence under `docs/evidence/R12_1_CUDA_NATIVE_BACKEND/`.

```sh
sh scripts/setup-native-cuda.sh --inspect --json /tmp/cuda-inspect.json
sh scripts/setup-native-cuda.sh --check
sh scripts/setup-native-cuda.sh --runtime-smoke --json /tmp/cuda-runtime-smoke.json
sh scripts/setup-native-cuda.sh --verify-artifact --json /tmp/cuda-artifact.json
sh scripts/setup-native-cuda.sh --verify-load --json /tmp/cuda-load.json
# R12.2 real GPU external dense streaming:
cargo test -p forge-core --test cuda_dense_streaming_real --locked -- --ignored --nocapture --test-threads=1
cargo run --quiet -p forge-core --example cuda_dense_streaming_proof --locked
cargo run --quiet -p forge-core --example cuda_dense_streaming_bench --locked
```

### Memory breakdown bridge

The pinned native context already computes model, KV/context, and compute byte
totals per backend buffer type. A minimal read-only C bridge copies names and
sizes (`llama_context_memory_breakdown_count` /
`llama_context_memory_breakdown_entry`); no C++ container or pointer escapes.
forgeCORE exposes it as `Context::memory_breakdown()` and
`Model::memory_breakdown()` (model-only, before a context exists).

Graph-integrated staging (`llama_context_stage_layer_cuda`) allocates every
`blk.N` weight in an independent CUDA buffer through the context's CUDA backend,
exposes each tensor's device pointer for a single-writer transfer, and rewrites
graph-node weight sources after each new graph build but before scheduler
allocation. `llama_context_staged_layer_info` reports tensor count, device bytes,
and substitution count. No tensor/buffer pointer is rebound behind the
scheduler.

Staged sources are mutable only between executions through an explicit
lifecycle contract:

- `llama_context_invalidate_graph()` synchronizes scheduler backends, releases
  the execution gate, clears the reusable graph marker, calls
  `llm_graph_result::reset()` on every cached graph (destroying all nodes and
  substituted `src` pointers), and calls `ggml_backend_sched_reset()`.
- `llama_context_evict_layer_cuda(layer)` releases one staged buffer only after
  invalidation and returns typed `busy`/`not_staged` errors otherwise.
- `llama_context_staging_state()` reports graph phase, invalidation state,
  resident layers/bytes, allocation/release/reuse counts, invalidation, rebuild
  and scheduler-reset counts, quiescence and graph-build durations, and
  capability flags. `llama_context_staged_layer_count/_at()` enumerate resident
  layers without exposing pointers.

forgeCORE exposes these as `Context::invalidate_graph()`,
`Context::evict_layer_cuda()`, `Context::staging_state()`,
`Context::staged_layer_count()` and `Context::staged_layer_at()`.

Bounded allocation reuse is implemented
(`llama_context_set_staging_pool_limit`). Eviction moves a buffer into a
best-fit pool; new staging recreates tensor metadata over a pooled buffer when
capacity is sufficient. The pool never exceeds its limit and reports bytes,
buffer count and `reuse_count`.

A bounded VRAM standby cache retains removed layers:
`llama_context_set_staging_standby_limit`, `standby_layer_count/at`, and a
`promoted_from_standby` flag. Staging a layer that exists in standby moves its
metadata and allocation into pending without a new allocation or transfer.

Partial transactions use
`llama_context_commit_pending_delta_cuda(remove_layers, n_remove)`. It validates
the complete delta before mutation, recycles only removed active layers and
appends pending layers, preserving shared active layer metadata and device
pointers. It requires the same invalidation and quiescence contract as the full
pending commit.

Pending double buffering (`llama_context_stage_layer_pending_cuda`) allocates a
complete next selection in a slot that active graphs do not reference, so it may
be filled while the active selection executes.
`llama_context_commit_pending_cuda()` requires successful invalidation and no
in-flight execution; it recycles the old active buffers and activates the
pending selection. `llama_context_discard_pending_cuda()` preserves the active
selection.

Direct host staging reads are available through
`fstage_buffer_read_fd()`: positional reads into a pinned buffer with EINTR and
short-read handling. This avoids the pageable intermediate copy used by the
legacy path and works with split GGUF files when driven by native tensor
mappings.

forge-staging adds one coarse async batch API
(`fstage_transfer_submit_batch_to_ptr`) that enqueues all tensor copies on a
private low-priority stream, plus `fstage_transfer_wait_started` for the start
event. `query`/`wait` report event-measured duration and host wait time.

This remains an explicit staging mode and is not used by normal inference.

Read-only tensor ownership introspection
(`llama_model_tensor_storage_count/_entry`) adds tensor name, buffer type,
device name, quantization type, parsed `blk.N` layer, stable first-seen buffer
index, host/file-backed flags, tensor bytes, offset, and containing buffer
size. It never exposes a pointer. forgeCORE exposes it as
`Model::tensor_storage()`.

Example on the RTX 3050 with one offloaded layer, 128 context:

```text
CUDA_Host device=CUDA0 model=0       context=0       compute=658,944
CUDA0     device=CUDA0 model=30,083,840 context=0    compute=27,040,256
CPU_Mapped device=     model=103,666,176 context=0   compute=0
CPU        device=     model=0       context=5,898,240 compute=0
```

Entries are grouped by buffer type and are disjoint internally. Do not sum
across buffer types or devices without respecting the native grouping. The
bridge is a point-in-time snapshot; it is not an allocation/deallocation
counter or a transfer counter.

## Runtime loader path

`crates/forge-core/build.rs` records an rpath to
`$FORGE_LLAMA_DIR/$FORGE_LLAMA_BUILD_DIR/bin` (default `build`), so `cargo test`
binaries find `libggml`/`libllama` without extra setup. Set
`FORGE_LLAMA_BUILD_DIR=build-cuda` to test a CUDA build without replacing the
CPU build tree. (`cargo:rustc-link-arg` does
not propagate across crates, which is why the rpath lives in
`forge-core`'s build script rather than only in `forge-sys`.)

Downstream crates linking `forge-core` (e.g. RAMforge) must arrange
their own loader path — an rpath on their final binaries or
`LD_LIBRARY_PATH=$FORGE_LLAMA_DIR/build/bin` at runtime.

## Committed test model fixtures

The deterministic model fixtures are committed under
`crates/forge-core/tests/fixtures/gguf/` and are used by default by the
integration tests (no environment variables required):

| Fixture | Default env override | Contents |
|---|---|---|
| `tiny-llama.gguf` | `FORGE_TEST_MODEL` | 1-layer LLAMA decode fixture (vocab 32, 1176 params) |
| `tiny-tok.gguf` | `FORGE_TEST_MODEL_TOK` | SPM tokenizer fixture (vocab 269, `<0xXX>` byte pieces, BOS+EOS) |
| `tiny-bpe.gguf` | `FORGE_TEST_MODEL_BPE` | GPT-2-style BPE fixture (vocab 11, explicit merge ranks) |
| `tiny-dsv4.gguf` | `FORGE_TEST_MODEL_DSV4` | Minimal `deepseek4` KV-cache architecture fixture |
| `tiny-qwen2moe.gguf` | `FORGE_TEST_MODEL_QWEN2MOE` | Minimal standard-attention Qwen2MoE fixture (2 layers, 4 routed experts / 2 used, shared expert) for R11.9 dense+expert+paged-KV matrix |
| `tiny-gptneox.gguf` | `FORGE_TEST_MODEL_GPTNEOX` | Minimal standard-attention GPT-NeoX fixture (2 layers, fused QKV, partial RoPE 4/8, parallel residual) for paged-KV gate/parity and CUDA model-level coverage |

An explicit `FORGE_TEST_MODEL*` variable overrides the committed fixture. The
files are padded to a 4096-byte boundary so page-sampling tests see a
page-aligned mapping; `SHA256SUMS` pins their exact bytes. Tests for fixtures
not present in the repository (real GPT-NeoX, MoE routing, disk-backed
prefetch, repacked Q4_0 anonymous tensors, CUDA staging) are `#[ignore]` and
document their required environment variables in `docs/VERIFICATION.md`.

To regenerate the committed model fixtures (requires `numpy` and `gguf`
installed outside the repository):

```sh
. scripts/env.sh
sh scripts/generate-gguf-fixtures.sh
sh scripts/check-fixtures.sh
```

The generator is deterministic for fixed script/dependency versions and writes
only synthetic content; see `docs/LICENSING.md`. The equivalent individual
commands (useful for ad-hoc fixtures under `$FORGE_LLAMA_DIR/models`) are:

```sh
. scripts/env.sh
PYTHONPATH="$FORGE_LLAMA_DIR/py" python3 scripts/make-tiny-gguf.py \
    "$FORGE_LLAMA_DIR/models/tiny-llama.gguf"
PYTHONPATH="$FORGE_LLAMA_DIR/py" python3 scripts/make-tiny-gguf.py --tok \
    "$FORGE_LLAMA_DIR/models/tiny-tok.gguf"
PYTHONPATH="$FORGE_LLAMA_DIR/py" python3 scripts/make-tiny-gguf.py --bpe \
    "$FORGE_LLAMA_DIR/models/tiny-bpe.gguf"
PYTHONPATH="$FORGE_LLAMA_DIR/py" python3 scripts/make-tiny-gguf.py --dsv4 \
    "$FORGE_LLAMA_DIR/models/tiny-dsv4.gguf"
```

Structural (non-model) GGUF fixtures and malformed-input coverage are
documented in `docs/VERIFICATION.md`; they are generated by
`scripts/make-structural-fixtures.py` with no third-party dependencies.

## Troubleshooting

- `forge-sys: libggml.so not found …`: run `setup-native.sh` first, or
  export the correct `FORGE_LLAMA_DIR`.
- `SHA mismatch`: the checkout is not the pinned revision — delete
  `src/` and re-run the script (never force it).
- `cmake not found`: install the ephemeral binary (above) and re-source
  `scripts/env.sh`.
- `No space left on device` under `/tmp`: point `FORGE_LLAMA_DIR` and
  `FORGE_TOOLCHAIN_ROOT` at `/var/tmp` (the current defaults).
- GPU present but probe skips: the native build likely lacks that
  backend — reconfigure with the matching `GGML_*` flag.

## Licensing

Upstream is MIT-licensed; see `docs/LICENSING.md` for terms,
attribution, and what is (not) copied into this tree.


## Callback-scoped CUDA expert demand and native fallback (patch 0013, 2026-12-19)

NIGHT-CUDA-DEMAND-STREAMING-2026-12-19 adds patch
`0013-expert-fallback-coverage-counters.patch`; the ordered series is now
**13 patches / 29 changed files** on the unchanged `v0.5.0` pin. Patch 0013
tracks model-storage fallback per routed expert/tensor slot and exposes
`llama_context_expert_fallback_state`/`..._tensor_count`/`..._tensor_info`;
Rust adds `GpuExpertDemandHandler`, `GpuExpertDemandExecution`,
`Context::set_gpu_expert_demand_handler`/`clear_gpu_expert_demand_handler`,
`Context::expert_fallback_observation` and related types under
`CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION = 1` /
`EXPERT_FALLBACK_CONTRACT_VERSION = 1`. See
[`CUDA_EXPERT_DEMAND_STREAMING.md`](CUDA_EXPERT_DEMAND_STREAMING.md).

```sh
python3 scripts/native_patches.py hash-check
python3 scripts/native_patches.py verify-applied "$FORGE_LLAMA_DIR/src"
python3 scripts/native_patches.py verify-series "$FORGE_LLAMA_DIR/src"
FORGE_LLAMA_BUILD_DIR=build-cuda \
  cargo test -p forge-core --test cuda_expert_demand_streaming_real --locked \
    -- --ignored --nocapture --test-threads=1
```

## Stream-ordered paged-KV metadata (patch 0014, 2026-12-19)

`ENGINEERING-STABILIZATION-HARMONIZATION` adds additive patch
`0014-paged-kv-metadata-stream-ordering.patch` on the same 29 changed files.
The CUDA paged-KV metadata allocation, upload and free now use
`cudaMallocAsync` / `cudaMemcpyAsync(..., ctx.stream())` /
`cudaFreeAsync(..., ctx.stream())` so metadata is visible before the kernel
launched on that stream and remains alive until stream-ordered completion,
including non-blocking streams. The ordered series at that milestone was **14 patches / 29
changed files** on the unchanged `v0.5.0` pin. See
[`ENGINEERING_STABILIZATION_REMEDIATION.md`](ENGINEERING_STABILIZATION_REMEDIATION.md)
for the P0 trace and RTX 3050 regressions.

## Populated paged-KV sequence fork (patch 0015, 2026-12-27)

`FC-PAGED-FORK-01` adds additive patch
`0015-paged-kv-populated-sequence-fork.patch` on top of the b13531 14-patch
series, keeping **30 changed files** and pin `517de4be6d22b2a9d6612a384d8d4520ba519cd5`.
The patch adds `llama_context_paged_kv_fork_sequence` and the
`llama_memory_i`/`llama_kv_cache` fork transaction for populated model-level
paged-KV sequences. Rust `Context::gpu_paged_kv_fork_sequence` reads native
source committed-token facts, validates the mirror/generations, invokes the
native transaction and commits mirror retentions atomically. Patch 0015
validation (16-patch manifest replay, CPU/CUDA builds and RTX populated-fork
test) passed on 2026-12-31; see
[`PAGED_KV_POPULATED_FORK.md`](PAGED_KV_POPULATED_FORK.md),
[`evidence/FC_PAGED_FORK_01_2026-12-27/README.md`](evidence/FC_PAGED_FORK_01_2026-12-27/README.md)
and [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).
