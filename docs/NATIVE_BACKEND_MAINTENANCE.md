# Native backend maintenance and patch-series runbook

Status: **current reference** (2027-01-01 FC-PAGED-KV-ARCHITECTURE-EXPANSION
additive patches 0018/0019 paged-KV capability gate + GPT-NeoX flash parity
update on 2026-12-31 FC-REAL-MODEL-VALIDATION additive patch 0017 CPU
paged-attention parity update on 2026-12-28 FC-PAGED-KV-B3 expert group
atomicity update on 2026-12-27 FC-PAGED-FORK-01 populated paged-KV fork on
2026-12-22 N2.2 migration/N2.3 provider assurance: pinned upstream `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5`; **19 patches / 30 changed files**;
manifest SHA-256
`5db2fecc52d1099b815a346d77540f1bc68e28c0502b6a76d41f55cbabb390d0`; previous
baseline `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + 14 patches / 29
files preserved as historical evidence; patches 0015-0019 and the full
FC-PAGED-KV/real-model/architecture-expansion series validated 2026-12-31 and
2027-01-01 on CPU/CUDA/RTX 3050). Covers the pinned
llama.cpp/ggml backend, the tracked native patch series, its machine-readable
manifest, verification/reproduction, upstream upgrades and conflict/porting
procedures. See [`NATIVE.md`](NATIVE.md) for build/cuda runbooks,
[`PAGED_KV.md`](PAGED_KV.md) for the paged-KV contract,
[`STREAMING_EXECUTION.md`](STREAMING_EXECUTION.md) for the unified streaming
contract, [`R11_9_CPU_COMPLETION.md`](R11_9_CPU_COMPLETION.md) for the
complete CPU combination matrix and evidence, and
[`R12_0_GPU_ARCHITECTURE.md`](R12_0_GPU_ARCHITECTURE.md) for the R12.0
provider-neutral GPU/device foundation and
[`R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md`](R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md)
for the R12.1 ggml CUDA integration pipeline (both with no new patch); the
R12.1.1 toolkit enablement and native GPU proof are in
[`R12_1_1_CUDA_ENABLEMENT.md`](R12_1_1_CUDA_ENABLEMENT.md); R12.2 adds patch 0009
(non-owning external CUDA device buffer) and direct dense streaming, see
[`R12_2_CUDA_DENSE_STREAMING.md`](R12_2_CUDA_DENSE_STREAMING.md); R12.3 adds patch
0010 (external CUDA expert pointer-table streaming), see
[`R12_3_CUDA_EXPERT_STREAMING.md`](R12_3_CUDA_EXPERT_STREAMING.md); R12.4 adds
patch 0011 (CUDA native paged KV/attention), see
[`R12_4_CUDA_PAGED_KV_ATTENTION.md`](R12_4_CUDA_PAGED_KV_ATTENTION.md); R13 adds
patch 0012 (CUDA async event interop), see
[`R13_CUDA_ASYNC_EXECUTION.md`](R13_CUDA_ASYNC_EXECUTION.md); the
2026-12-19 NIGHT-CUDA-DEMAND-STREAMING campaign adds patch 0013 (native
routed-expert model-storage fallback/coverage counters), see
[`CUDA_EXPERT_DEMAND_STREAMING.md`](CUDA_EXPERT_DEMAND_STREAMING.md) and
[`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md);
`ENGINEERING-STABILIZATION-HARMONIZATION` adds patch 0014 (stream-ordered
paged-KV metadata), see
[`ENGINEERING_STABILIZATION_REMEDIATION.md`](ENGINEERING_STABILIZATION_REMEDIATION.md);
`FC-PAGED-FORK-01` adds patch 0015 (atomic populated model-level GPU paged-KV
sequence fork), see
[`PAGED_KV_POPULATED_FORK.md`](PAGED_KV_POPULATED_FORK.md); `FC-PAGED-KV-B3`
adds patch 0016 (atomic model-level expert group bind/replace/unbind), see
[`NATIVE_EXPERT_GROUP_ATOMICITY.md`](NATIVE_EXPERT_GROUP_ATOMICITY.md);
`FC-REAL-MODEL-VALIDATION` adds patch 0017 (CPU paged-attention arithmetic
parity with the current baseline), see
[`evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md`](evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md);
`FC-PAGED-KV-ARCHITECTURE-EXPANSION` adds patch 0018 (central paged-KV
architecture capability gate, GPT-NeoX eligibility and nextn/indexer
rejections) and patch 0019 (baseline flash F16/F32 FMA accumulation and
softmax-sum parity), see
[`evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md`](evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md).

## 1. Pin and source-of-truth layout

- Upstream repository: `https://github.com/ggml-org/llama.cpp`
- Pin: tag `b13531`, commit `517de4be6d22b2a9d6612a384d8d4520ba519cd5`
  (migrated 2026-12-22 from `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`)
- Native checkout (outside the Rust workspace): `$FORGE_LLAMA_DIR/src`
- Native build tree: `$FORGE_LLAMA_DIR/build` (CPU) and optional `build-cuda`
- Tracked series: `patches/0001-*.patch` … `patches/0019-*.patch`
- Machine-readable manifest: `patches/native-manifest.json`
- Verification/apply helper: `scripts/native_patches.py`

The upstream checkout HEAD **always remains the pinned commit**. Native
extensions are tracked exclusively as the ordered patch series. No fork
revision or rewritten upstream history is used.

## 2. Patch series and manifest

The series replaces the former single `llama-model-residency.patch` monolith
with ordered subsystem patches:

| Order | Patch | Scope |
|---|---|---|
| 1 | `0001-ggml-backend-observability-and-expert-hooks.patch` | GGML CPU node-dispatch observer, scheduler abort propagation, host expert-slice override hooks |
| 2 | `0002-llama-mmap-load-mode-and-page-control.patch` | `mmap-no-prefetch`, page release/prefetch/mincore sampling, mapping-range helpers |
| 3 | `0003-llama-model-residency-and-expert-contracts.patch` | Model lifetime/residency contracts, tensor-mapping metadata, memory breakdown, MoE expert-slice binding |
| 4 | `0004-llama-context-runtime-staging-and-expert.patch` | Context lifetime gate, node observation, expert demand/release boundary, CUDA staging/pooling contracts, C wrappers |
| 5 | `0005-llama-public-api-contracts.patch` | Public C ABI declarations/structs for the above contracts |
| 6 | `0006-paged-kv-native-execution.patch` | R11.7 opt-in external paged-KV registry, per-sequence block tables, direct paged K/V store + attention custom ops, metadata-only KV cache, C ABI; N2.3 multi-stream paged batch grouping fix |
| 7 | `0007-streaming-execution-resources.patch` | R11.8 model-scoped external expert/dense resource registry, direct CPU `MUL_MAT`/`MUL_MAT_ID` pointer consumption, callback-scoped expert gate, dense layout validation, unified streaming C ABI and per-block paged-KV read/write counters |
| 8 | `0008-paged-kv-qwen2moe.patch` | R11.9 extend validated CPU external paged-KV architecture eligibility to standard-attention `qwen2moe` (keeps MLA/SWA/PLE/multi-position/format/homogeneity rejections) |
| 9 | `0009-cuda-non-owning-external-device-buffer.patch` | R12.2 non-owning CUDA device buffer wrapper `ggml_backend_cuda_buffer_from_device_ptr`, `owns_device_ptr` flag in the CUDA buffer context and registry proc exposure for external dense-device consumption |
| 10 | `0010-cuda-external-expert-streaming.patch` | R12.3 external CUDA expert streaming: non-owning expert-pointer-table wrapper (`ggml_backend_cuda_buffer_from_expert_ptrs`, `ggml_backend_cuda_buffer_get_expert_ptr`), `MUL_MAT_ID` external pointer consumption/counters and graph/fusion bypass, llama-model external-device placement validation/reporting |
| 11 | `0011-cuda-native-paged-kv-attention.patch` | R12.4 CUDA paged KV and native attention: optional CUDA custom-op callback (`ggml_custom_4d_cuda`), paged-KV descriptor/exported procs (`ggml_cuda_paged_kv_store/attn`, `ggml_backend_cuda_paged_kv_store/attn`), metadata-only direct external-page store/attention kernels, `LLAMA_PAGED_KV_BLOCK_FLAG_EXTERNAL_DEVICE`, llama `paged_cuda` cache mode/graph emission/`EXTERNAL_DEVICE` placement |
| 12 | `0012-cuda-async-event-interop.patch` | R13 CUDA asynchronous execution foundation: backend event record/wait procs (`ggml_backend_cuda_record_event`, `ggml_backend_cuda_stream_wait_event`) exposed through the CUDA registry proc table and `llama_context_cuda_record_event`/`llama_context_cuda_stream_wait_event` C API for single-CUDA-backend contexts; explicit R12.0↔ggml ordering and targeted completion fences without global synchronization |
| 13 | `0013-expert-fallback-coverage-counters.patch` | Native routed-expert model-storage fallback/coverage accounting: per-slot fallback counters on tracked expert slot tables (incremented only on actual CPU/CUDA `MUL_MAT_ID` fallback branches), eager tables for all routed tensors at first expert stream registration, synchronized CUDA path for tracked tables, and additive `llama_context_expert_fallback_state`/`_tensor_count`/`_tensor_info` C API |
| 14 | `0014-paged-kv-metadata-stream-ordering.patch` | Engineering stabilization: CUDA paged-KV metadata allocation/upload/free use stream-ordered `cudaMallocAsync`/`cudaMemcpyAsync(..., ctx.stream())`/`cudaFreeAsync(..., ctx.stream())` so metadata is visible before and retained until completion on the compute stream (including non-blocking streams) |
| 15 | `0015-paged-kv-populated-sequence-fork.patch` | FC-PAGED-FORK-01: atomic model-level populated GPU paged-KV sequence fork (`llama_context_paged_kv_fork_sequence`/`paged_kv_fork_sequence`) sharing source block table/refs and cell/position membership with exact generation validation and staged allocation-failure rollback; validated 2026-12-31 (16-patch replay/build and RTX populated-fork test passed) |
| 16 | `0016-expert-group-atomicity.patch` | FC-PAGED-KV-B3: atomic model-level expert group bind/replace/unbind (`llama_context_stream_bind_expert_group`/`llama_context_stream_unbind_expert_group`) with complete group validation under one context gate/model mutex, staged binding-map/slot-table state, all-or-nothing commit and allocation-failure cleanup; validated 2026-12-31 (17-patch replay/build and RTX expert-group atomicity test passed) |
| 17 | `0017-paged-kv-cpu-attention-baseline-parity.patch` | FC-REAL-MODEL-VALIDATION: CPU paged-KV attention arithmetic matches current `b13531` baseline kernels (F32 query/softmax weights for F16 KV, mixed F16×F32/BF16×BF16 dots, graph-equivalent F32→F16 flash K/V cast, F32 flash V accumulation); real Qwen2.5 CPU parity `0.000000000` and RTX 3050 suites validated 2026-12-31 |
| 18 | `0018-paged-kv-architecture-capability-gate.patch` | FC-PAGED-KV-ARCHITECTURE-EXPANSION: centralize paged-KV architecture admission in `llama_arch_supports_paged_kv` (`llama`/`qwen2`/`qwen2moe`/`gptneox`), replace three allowlist gates, and reject nextn/MTP layers and separate indexer/sparse-attention caches fail-closed; NemoChonk hybrid and DeepSeek MLA remain rejected; validated 2027-01-01 |
| 19 | `0019-paged-kv-flash-f16-accumulation-parity.patch` | FC-PAGED-KV-ARCHITECTURE-EXPANSION: match baseline flash CPU paged attention numerical path (AVX-512/AVX2 F16/F32 vector FMA V accumulation with scalar fallback, graph-equivalent F32→F16 V cast, FMA-contracted softmax sum update); real GPT-NeoX-20B and Qwen2.5 CPU parity `0.000000000`, tiny GPT-NeoX CPU/CUDA validated 2027-01-01 |

Patches apply **in manifest order** to a clean checkout of the pinned commit.
Each entry records its path, SHA-256, file list and summary. The manifest also
records the **30** changed paths and their resulting file SHA-256 hashes after
the whole series is applied. The N2.2 target adaptation replaces removed
`ggml-cpu/iqp.cpp` hunks with target stock/tiled/repack hooks, moves CUDA
non-owning/expert/paged-KV/event/fallback hunks onto the split target CUDA tree
(`common-context.cuh`, `fusion.cu`, `mm.cu`, `mm.cuh`), and guards unsupported
architectures at context construction so target model-class `create_memory`
overrides cannot bypass paged-KV rejection. See
[`docs/evidence/N22_NATIVE_BASELINE_ADVANCEMENT_2026-12-22/`](evidence/N22_NATIVE_BASELINE_ADVANCEMENT_2026-12-22/README.md)
for the complete reconciliation matrix and validation record.

**N2.3 assurance fold (2026-12-22):** the N2.3 provider-assurance campaign
folded a one-line fix into patch 0006 (`llama_kv_cache::init_batch` selects
`split_simple` only for `n_stream == 1`, so multi-stream paged contexts use
target `split_equal` grouping and no longer hit the native per-stream
assertion on mixed batches). Patches 0007/0008/0011 changed only their
`src/llama-kv-cache.cpp` blob index line; all other patches remain
byte-identical to N2.2. The manifest remains 14 patches / 30 changed files
with updated hashes and replay verification at that milestone; see
[`docs/evidence/N23_PROVIDER_ASSURANCE_2026-12-22/`](evidence/N23_PROVIDER_ASSURANCE_2026-12-22/README.md).
**FC-PAGED-FORK-01 (2026-12-27) / FC-PAGED-KV-B3 (2026-12-28) /
FC-REAL-MODEL-VALIDATION (2026-12-31):** add patches 0015, 0016 and 0017 on top
of the b13531 14-patch series; changed-file count remains 30, manifest SHA-256
is `3fb01a724d1d60d63180556d6c6865e1090c952fe9b40e48cdb3240181fb24ea`, and
2026-12-31 validation replayed/built the 17-patch series on both CPU and CUDA
native trees and passed RTX 3050 hardware coverage including real Qwen2.5
CUDA paged-KV. See
[`PAGED_KV_POPULATED_FORK.md`](PAGED_KV_POPULATED_FORK.md),
[`NATIVE_EXPERT_GROUP_ATOMICITY.md`](NATIVE_EXPERT_GROUP_ATOMICITY.md),
[`evidence/FC_PAGED_FORK_01_2026-12-27/README.md`](evidence/FC_PAGED_FORK_01_2026-12-27/README.md),
[`evidence/FC_PAGED_KV_B3_2026-12-28/README.md`](evidence/FC_PAGED_KV_B3_2026-12-28/README.md),
[`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md)
and [`evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md`](evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md).
**FC-PAGED-KV-ARCHITECTURE-EXPANSION (2027-01-01):** adds patches 0018 and
0019 on top of the 17-patch series; changed-file count remains 30, manifest
SHA-256 is
`5db2fecc52d1099b815a346d77540f1bc68e28c0502b6a76d41f55cbabb390d0`;
clean replay and CPU/CUDA builds verified, real GPT-NeoX-20B CPU paged-KV
`0.000000000`, tiny GPT-NeoX CPU/CUDA paged-KV F32/F16/BF16 passed, and
NemoChonk/DeepSeek remain fail-closed. See
[`evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md`](evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md).

`scripts/native_patches.py` commands:

```sh
python3 scripts/native_patches.py hash-check
python3 scripts/native_patches.py apply "$FORGE_LLAMA_DIR/src"
python3 scripts/native_patches.py verify-applied "$FORGE_LLAMA_DIR/src"
python3 scripts/native_patches.py verify-series "$FORGE_LLAMA_DIR/src"
```

- `hash-check` validates manifest schema, ordering and patch hashes.
- `apply` requires a clean pinned checkout (or an already fully applied tree),
  applies patches in order, and verifies all resulting file hashes.
- `verify-applied` verifies HEAD, no unexpected untracked/modified files, and
  every manifest file hash.
- `verify-series` additionally materializes a clean upstream tree from `git
  archive`, applies the full 19-patch series in order, and compares the result
  byte for byte with the active native checkout (ignoring `.git`, `__pycache__`,
  `*.pyc`).

`scripts/setup-native.sh` calls `apply`; `scripts/verify-native-pin.sh` calls
`verify-series`; `scripts/setup-native-cuda.sh` calls `verify-applied`.

## 3. R11.7 native design summary

`llama_context_params.paged_kv` opts a context into external paged execution.
For supported `llama`/`qwen2` standard-attention CPU models,
`llama_model::create_memory` creates a `llama_kv_cache` in paged mode:

- metadata (`v_cells` position/sequence bookkeeping) is retained;
- internal contiguous K/V tensor buffers are **not allocated**;
- CPU-only layer/output placement and homogeneous attention geometry are
  required; SWA/MLA/PLE/multi-position/ALiBi/soft-cap/hybrid/recurrent models
  and quantized KV types are rejected explicitly at context creation;
- `llama_graph_context::build_attn` emits two CPU custom ops per layer: a K/V
  store op writing directly into external `[layer][slot][kv_head][head_dim]`
  host blocks, and a paged-attention op consuming the bound per-sequence block
  table. There is no contiguous-cache copy or repack during decode;
- the paged attention arithmetic reuses the same CPU vector/softmax kernels
  (`ggml_vec_dot_*`, `ggml_vec_soft_max_f32`, tinyBLAS-equivalent F16/BF16 dot
  behavior and flash-style F16 online accumulation when flash attention is
  selected) so contiguous-vs-paged logits are bitwise identical on validated
  formats and models;
- lifecycle mutations (`configure`, block register/unregister, sequence
  table/remove) are rejected with `LLAMA_PAGED_KV_BUSY` while a graph is in
  flight; block unregister also requires zero sequence references;
- unsupported model/config errors are explicit and never fall back silently to
  the contiguous path.

Native C ABI additions live in `include/llama.h` under the paged-KV contract
version 1 section and `src/llama-context.cpp` wrappers. Mirroring Rust
bindings/layout probes are in `crates/forge-sys`; safe API is in
`crates/forge-core/src/paged_kv.rs` and `context/paged_kv.rs`.

### R11.8 unified streaming execution summary (patch 0007)

- `llama_model::impl` owns the model-scoped streaming resource map
  (`stream_resources`) plus dense and `(tensor, expert)` binding maps, binding
  generation and retired consume totals. Dense resources use the trailing
  `ggml_tensor::expert_data[0]` slot as a read-only external pointer override;
  expert resources use the existing per-expert `expert_data` slot tables.
- CPU `ggml_compute_forward_mul_mat` (generic vector-dot, llamafile paths and
  chunk kernel) and IQP `MUL_MAT` read the external dense pointer and increment
  its atomic consume counter on worker 0; expert `MUL_MAT_ID` slots already do
  the same. Kernel execution allocates/copies no weight bytes (`copied_bytes =
  0`).
- Dense validation requires CPU placement, host-buffer-backed contiguous
  unrepacked (`extra == nullptr`), rank-2 (`ggml_n_dims == 2`) model matrices
  named `blk.N.*.weight` or `output.weight`; `token_embd.weight` and 1-D norm
  tensors reject with `LLAMA_STREAM_UNSUPPORTED_LAYOUT`. Exact byte size,
  pointer alignment and read-only access are checked before mutation. Expert
  registration validates routed bindable layout, expert range and exact
  `nb[2]` slice size.
- `llama_context::mutate_stream_resource` enforces the native gate: dense
  mutations require quiescence/exclusive execution gate; expert mutations are
  also allowed inside the native demand/release callback only for the sole
  active and in-flight context. Stale resource/binding generations, duplicates,
  bound unregister, not-bound unbind and competing legacy host-slab conflicts
  return explicit streaming statuses without partial mutation; bind map updates
  are allocation-exception safe. Legacy R11.4 copy-slab APIs remain and check
  both directions for conflicts.
- `llama_streaming_contract_version() == 1`; C ABI declarations/structs live in
  `include/llama.h` and wrappers in `src/llama-context.cpp`. `llama_kv_cache`
  adds per-block atomic read/write counters exposed through the unified
  observation/state queries. Rust mirrors/probes are in `crates/forge-sys`;
  safe API is in `crates/forge-core/src/streaming.rs` and
  `context/streaming.rs`.

### R11.9 paged-KV Qwen2MoE eligibility (patch 0008)

Patch `0008-paged-kv-qwen2moe.patch` changes only the architecture gates in
`src/llama-model.cpp` (`llama_model::create_memory`) and
`src/llama-kv-cache.cpp` (`llama_kv_cache` constructor) from `llama`/`qwen2`
to `llama`/`qwen2`/`qwen2moe`. All existing paged checks remain: CPU
layer/output placement, homogeneous non-zero GQA geometry, no SWA/MLA/PLE/
multi-position embeddings, F32/F16/BF16 KV only, no ALiBi/soft-cap. Qwen2MoE's
generic `build_attn_inp_kv`/`build_attn` path emits the same direct external
K/V store and paged-attention custom ops, while its routed MoE graph uses the
existing R11.8 external expert/dense overrides. This enables the deterministic
`tiny-qwen2moe.gguf` all-three fixture; no upstream pin or GPU path changed.

### Paged-KV architecture capability gate (patch 0018) and flash numerical parity (patch 0019)

Patch `0018-paged-kv-architecture-capability-gate.patch` introduces the single
`llama_arch_supports_paged_kv(llm_arch)` admission helper used at context,
cache-construction and `create_memory` boundaries (`llama`, `qwen2`,
`qwen2moe`, `gptneox`) and adds fail-closed rejection of `n_layer_nextn != 0`
and separate indexer/sparse-attention caches. NemoChonk is a recurrent SSM +
attention hybrid with its own K-only indexer cache and is intentionally not
admitted; no model-name branch exists. Patch
`0019-paged-kv-flash-f16-accumulation-parity.patch` changes only the paged CPU
flash accumulation to use baseline-equivalent F16/F32 vector FMA helpers and
FMA-contracted softmax-sum update, fixing amplified real GPT-NeoX-20B flash
divergence while preserving Qwen2.5 exact parity. Neither patch changes C ABI,
public Rust API or contract versions.

### R12.4 CUDA paged KV and native attention (patch 0011)

R12.4 adds patch `0011-cuda-native-paged-kv-attention.patch` touching twelve
upstream files: `ggml/include/ggml-cuda.h`, `ggml/include/ggml.h`,
`ggml/src/ggml-cpu/ggml-cpu.cpp`, `ggml/src/ggml-cpu/ops.cpp`,
`ggml/src/ggml-cuda/common.cuh`, `ggml/src/ggml-cuda/ggml-cuda.cu`,
`ggml/src/ggml-impl.h`, `ggml/src/ggml.c`, `include/llama.h`,
`src/llama-graph.cpp`, `src/llama-kv-cache.cpp`, `src/llama-kv-cache.h`. It
extends `GGML_OP_CUSTOM` with an optional CUDA callback and
`ggml_custom_4d_cuda` (CPU rejection, CUDA dispatch, graph-capture bypass),
adds paged-KV descriptor/exported store/attn procs and registry proc
addresses, adds metadata-only CUDA store/attention kernels reading/writing
caller-owned external device K/V pages through the bound block table (GQA,
causal mask, partial pages, F32/F16/BF16, no payload copy), adds
`LLAMA_PAGED_KV_BLOCK_FLAG_EXTERNAL_DEVICE` and llama `paged_cuda` mode with
block/geometry validation, metadata builder, counters and `EXTERNAL_DEVICE`
placement, and emits CUDA custom paged store/attn callbacks in the llama graph
while leaving CPU paged execution unchanged. At R12.4 the series was
**11 patches / 29 changed files** (patches 0009/0010/0011 overlap CUDA/llama
files as an ordered series); R13 adds patch 0012 on the same 29 files
(**12 patches / 29 changed files**). Rebase guidance is in
[`R12_4_CUDA_PAGED_KV_ATTENTION.md`](R12_4_CUDA_PAGED_KV_ATTENTION.md)
section 10. `scripts/cuda_backend_check.py` now requires all four new procs.

### R13 CUDA asynchronous execution foundation (patch 0012)

R13 adds patch `0012-cuda-async-event-interop.patch` touching four already
patched files: `ggml/include/ggml-cuda.h`, `ggml/src/ggml-cuda/ggml-cuda.cu`,
`include/llama.h`, `src/llama-context.cpp`. It adds
`ggml_backend_cuda_record_event` / `ggml_backend_cuda_stream_wait_event`
(CUDA backend current-stream `cudaEventRecord` / `cudaStreamWaitEvent`, no
global synchronization, registry proc exposure) and
`llama_context_cuda_record_event` / `llama_context_cuda_stream_wait_event`
(single-CUDA-backend scheduler lookup with explicit status codes for
invalid/no-CUDA/multi-CUDA/backend errors). The series is now **12 patches /
29 changed files**; the artifact verification script requires both new
symbols. Rebase guidance is in
[`R13_CUDA_ASYNC_EXECUTION.md`](R13_CUDA_ASYNC_EXECUTION.md) section 8.

### Callback-scoped expert demand and fallback counters (patch 0013, 2026-12-19)

NIGHT-CUDA-DEMAND-STREAMING-2026-12-19 adds patch
`0013-expert-fallback-coverage-counters.patch` on the same 29 changed files
(no new upstream files, no pin change). It initializes expert slot tables
with per-slot fallback counters, increments them in CPU `ggml-cpu.c`/repack/IQP
and CUDA `MUL_MAT_ID` only on the actual model-storage fallback branch (never
for externally bound slots), creates tracking tables for all routed tensors on
the first expert stream registration, forces the synchronized CUDA
`MUL_MAT_ID` path for tracked tensors so fallback is counted, and adds
`llama_context_expert_fallback_state`, `..._tensor_count` and
`..._tensor_info`. At that milestone the series was **13 patches / 29
changed files** (now 14 after patch 0014). Manifest replay (`verify-series`)
reproduces all 29 applied hashes. Rust API
(`CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION = 1`,
`EXPERT_FALLBACK_CONTRACT_VERSION = 1`) and RTX 3050 evidence are in
[`CUDA_EXPERT_DEMAND_STREAMING.md`](CUDA_EXPERT_DEMAND_STREAMING.md).

### Stream-ordered paged-KV metadata (patch 0014, 2026-12-19)

`ENGINEERING-STABILIZATION-HARMONIZATION` adds patch
`0014-paged-kv-metadata-stream-ordering.patch` on the same 29 changed files
(no new files, no pin change). It replaces default-stream metadata
allocation/copy/free in the CUDA paged-KV attention path with per-operation
`cudaMallocAsync` / `cudaMemcpyAsync(..., ctx.stream())` /
`cudaFreeAsync(..., ctx.stream())`, ordering metadata before the compute
kernel and deferring its release until stream completion. The series is now
**14 patches / 29 changed files**; `hash-check`, `verify-applied` and
`verify-series` pass. Details and evidence are in
[`ENGINEERING_STABILIZATION_REMEDIATION.md`](ENGINEERING_STABILIZATION_REMEDIATION.md).

### R12.3 external CUDA expert streaming (patch 0010)

R12.3 adds patch `0010-cuda-external-expert-streaming.patch` touching four
upstream files: `ggml/include/ggml-cuda.h`, `ggml/src/ggml-cuda/ggml-cuda.cu`,
`include/llama.h`, `src/llama-model.cpp`. It adds non-owning per-expert
pointer-table wrappers (`ggml_backend_cuda_buffer_from_expert_ptrs`,
`ggml_backend_cuda_buffer_get_expert_ptr`, registry proc exposure), skips
quantized padding/view initialization for external expert tables, makes CUDA
`MUL_MAT_ID` consume external table/`expert_data` pointers through its synced
fallback with atomic consumption counters and null/alignment/range rejection,
bypasses CUDA graph/fusion fast paths for external experts, and adds
`LLAMA_STREAM_PLACEMENT_EXTERNAL_DEVICE` / `LLAMA_STREAM_RESOURCE_FLAG_EXTERNAL_DEVICE`
placement validation/reporting in llama-model. It changes no CUDA kernel and
adds no parallel engine; at R12.3 time manifest applied hashes covered 26
changed files (R12.4 later adds three new files for 29 total; patches
0009/0010/0011 touch overlapping CUDA/model files as an ordered series). Rebase guidance is in
[`R12_3_CUDA_EXPERT_STREAMING.md`](R12_3_CUDA_EXPERT_STREAMING.md) section 10.
`scripts/cuda_backend_check.py` now requires both new exports.

### R12.2 non-owning external CUDA device buffer (patch 0009)

R12.2 adds patch `0009-cuda-non-owning-external-device-buffer.patch` touching
only `ggml/include/ggml-cuda.h` and `ggml/src/ggml-cuda/ggml-cuda.cu`:

- `ggml_backend_cuda_buffer_context` gains `owns_device_ptr` (default `true`);
  the destructor calls `cudaFree` only when true.
- `ggml_backend_cuda_buffer_from_device_ptr(int device, void * dev_ptr, size_t size)`
  validates device/pointer/size and returns `ggml_backend_buffer_init` with the
  standard CUDA buft/interface and `owns_device_ptr=false` (no copy, no free).
- `ggml_backend_cuda_reg_get_proc_address` exposes it as
  `"ggml_backend_cuda_buffer_from_device_ptr"`.

`forge-core` resolves this proc at runtime (no new static link dependency),
verifies the ggml buffer base equals the R12.0 device pointer, and uses the
standard CUDA backend kernels unchanged. `scripts/cuda_backend_check.py`
requires the new export during artifact verification. Rebase instructions are
in [`R12_2_CUDA_DENSE_STREAMING.md`](R12_2_CUDA_DENSE_STREAMING.md) section 9:
carry the ownership flag, wrapper constructor and proc registration forward;
do not alter kernels or add a parallel engine.

### R12.0 GPU/device foundation (no new native patch)

R12.0 adds provider-neutral device execution primitives in the existing
`forge-staging` native driver layer
(`crates/forge-staging/native/gpu_runtime.{h,cpp}`) and safe Rust API
`forge_core::gpu`. It requires **no upstream llama.cpp/ggml change**, so the
tracked series stays at eight patches (`0001`..`0008`, 24 changed files) and
`patches/native-manifest.json` + pin are unchanged. The new C ABI `fgpu_*` is
runtime-minted/opaque and lives in `forge-staging`, not in the pinned
upstream headers; dynamic `libcuda.so.1` loading avoids CUDA toolkit headers,
`nvcc` and `libcudart`. The legacy `forge-staging::Engine` APIs are unchanged.
The foundation provides discovery/init, CPU virtual host device,
pageable/pinned/device allocations, external host registration, device views,
streams/events/fences, transfers, leases/bindings, deferred drop, observations
and safe shutdown. It does not add dense/expert/paged-KV CUDA kernels.
For R12.1, no upstream file change was necessary or made: the pinned CUDA
backend is integrated through its public ggml backend registry/device APIs and
the existing `forge-staging` driver layer. The safe `forge_core::gpu::backend`
module maps R12.0 PCI/ordinal device identity to ggml CUDA device ids, exposes
explicit ownership/non-import facts (pinned CUDA has
`buffer_from_host_ptr=false`, no external device-pointer import, no shared
stream/event API), opens owned ggml backend sessions, and bridges host buffers
via owner-API copies. Build/load verification now runs through
`scripts/cuda_backend_check.py` and `scripts/setup-native-cuda.sh`
(`--inspect`, `--check`, `--verify-artifact`, `--verify-load`,
`--clean-build`, `--expected-sha256`). If future milestones (R12.2–R12.4, all subsequently
added) need external CUDA buffer/stream/event adoption, add a focused new ordered patch
with manifest hashes and clean-replay verification per sections 5–7; keep the
explicit contract truthful until then.
On the 2026-12-17 validation host, real CUDA driver validation passed via
`cargo test -p forge-core --test gpu_foundation_cuda --locked -- --ignored`
(7 tests) and `cargo run --quiet -p forge-core --example
gpu_foundation_bench --locked`; the original R12.1 audit lacked toolkit/CMake
on PATH. R12.1.1 discovered the pre-existing extracted CUDA 13.5.37 + CMake
4.5.1 cache root, verified runtime smoke, built the pinned tree + eight patches
cleanly in `/var/tmp/forge-toolchain/native-r1211`, verified artifact SHA-256
`1a1f6d7bbaf111edccecd11e0481ee0f7dbca9fbd530b9b926a1638c20ee4207`, loaded
`CUDA0`+`CPU`, and executed real ggml CUDA F32 matmul with CPU parity and
zero-leak cleanup. No upstream files changed; no new patch. See
[`R12_0_GPU_ARCHITECTURE.md`](R12_0_GPU_ARCHITECTURE.md),
[`R12_1_1_CUDA_ENABLEMENT.md`](R12_1_1_CUDA_ENABLEMENT.md) and evidence under
`docs/evidence/R12_0_GPU_FOUNDATION/` and
`docs/evidence/R12_1_1_CUDA_ENABLEMENT/`.

## 4. Reproducing the native build

```sh
. scripts/env.sh                         # optional: picks up ephemeral cmake
sh scripts/setup-native.sh
sh scripts/verify-native-pin.sh
```

Fresh rebuild:

```sh
rm -rf "$FORGE_LLAMA_DIR/src" "$FORGE_LLAMA_DIR/build"
sh scripts/setup-native.sh
sh scripts/verify-native-pin.sh
```

`setup-native.sh` refuses a dirty/partially modified checkout (use a fresh
checkout or reset only the external `$FORGE_LLAMA_DIR/src` tree, never the
Rust repository). It does not modify RAMforge or forgeCORE's Rust lockfile.

## 5. Adding or changing a native patch

1. Start from the pinned checkout with the current series applied.
2. Make the focused native change; avoid unrelated formatting/comments.
3. Regenerate only the affected patch (or append a new numbered patch). Ensure
   patches remain ordered and each patch has a clear subsystem name.
4. Update `patches/native-manifest.json`:
   - patch `sha256` (and `files`/summary) for every changed patch;
   - `applied_state.changed_files` and `files_sha256` from `git -C
     "$FORGE_LLAMA_DIR/src" diff --name-only` and the working files.
5. Update `include/llama.h` mirrors/ABI specs in `crates/forge-sys/build.rs`
   and `crates/forge-sys/src/lib.rs` if C ABI/layout changed; add layout tests.
6. Run `python3 scripts/native_patches.py verify-series "$FORGE_LLAMA_DIR/src"`,
   rebuild native, run forgeCORE tests, real-model validation if applicable,
   strict Clippy, fmt, MSRV and docs checks.
7. Update this file, `NATIVE.md`, `PAGED_KV.md`/API docs, evidence and
   `CHANGELOG.md` in the same commit.

## 6. Upgrading the upstream pin

1. Pick the new upstream tag/commit and update `LLAMA_TAG`/`LLAMA_SHA` in
   `scripts/setup-native.sh` **and** `upstream.tag`/`commit` in
   `patches/native-manifest.json` together.
2. Clone/checkout the new pinned commit into a fresh external native tree.
3. Apply the series in order and resolve conflicts per patch:
   - port behavior into the new upstream structure rather than replacing
     upstream files wholesale;
   - preserve R11.7 external-block/no-internal-cache guarantees, R11.8
     direct external dense/expert pointer consumption with zero hidden copies,
     R11.9 standard-attention `qwen2moe`/`gptneox` paged eligibility, the
     centralized capability gate and the explicit unsupported-feature rejections;
     R12.0's `forge-staging` GPU driver
     foundation is independent of the upstream tree and must keep working;
   - refresh each patch diff and manifest hashes.
4. Rebuild `forge-sys` (its build script compiles a C ABI probe against the
   actual headers and fails on layout/symbol drift).
5. Validate native integrity with a fresh `setup-native.sh` and
   `verify-series`, then run the full CPU/R11.4/R11.6/R11.7/R11.8/R11.9/
   expert/residency suites,
   optional real-model validation, benchmarks, MSRV, docs and CI.
6. Record the pin bump and conflict-porting decisions in `CHANGELOG.md` and the
   verification evidence. Do not claim unchanged upstream behavior where the
   port changed it.

## 7. Conflict resolution and porting rules

- Resolve conflicts in the **patch**, never by editing only the external
  checkout and skipping manifest regeneration.
- Keep upstream layering: public C API (`include/llama.h`) + `src/llama-context.cpp`
  wrappers; model/cache logic in `src/`; generic GGML hooks in `ggml/`.
- Preserve existing contracts: R11.2 residency/lifetime, R11.3/R11.4 expert
  boundary and concurrency guarantees, R11.6 copy bridge, R11.7/R11.9 native
  paged execution and R11.8 unified streaming resources/observations. If an
  upstream API forces a contract change, bump the native contract version and
  document the breaking change.
- Never add hidden fallback from paged to contiguous attention; keep explicit
  status/error returns (`LLAMA_PAGED_KV_*`).
- For unsupported CPU SIMD/architecture paths, keep the documented scalar/ggml
  fallback explicit and validate parity on the reference x86_64 CPU build;
  CUDA/GPU paged execution is not claimed.

## 8. Verification commands

```sh
sh scripts/verify-native-pin.sh
sh scripts/verify.sh
cargo test -p forge-core --test streaming_execution --locked
cargo test -p forge-core --test r11_9_cpu_completion --locked
cargo test -p forge-core --test r11_9_native_cancel --locked
FORGE_PAGED_KV_MODEL=/path/to/model.gguf \
  cargo test -p forge-core --test paged_kv_native_real --locked -- --ignored --nocapture
FORGE_STREAMING_NATIVE_MODEL=/path/to/qwen2.5-1.5b-instruct-q4_0.gguf \
  cargo test -p forge-core --test streaming_native_real --locked -- --ignored --nocapture
FORGE_STREAMING_EXPERT_MODEL=/path/to/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf \
  cargo test -p forge-core --test streaming_expert_native_real --locked -- --ignored --nocapture
cargo run --quiet -p forge-core --example paged_kv_native_bench --locked
cargo run --quiet -p forge-core --example streaming_native_bench --locked
cargo test -p forge-core --test gpu_foundation --locked
cargo test -p forge-core --test gpu_foundation_cuda --locked -- --ignored --nocapture --test-threads=1
cargo run --quiet -p forge-core --example gpu_foundation_bench --locked
cargo test -p forge-core --test gpu_backend_integration --locked
# Requires CUDA-enabled native build + runtime libraries + GPU:
cargo test -p forge-core --test gpu_backend_cuda_real --locked -- --ignored --nocapture --test-threads=1
cargo run --quiet -p forge-core --example cuda_backend_proof --locked
cargo run --quiet -p forge-core --example cuda_backend_bench --locked
sh scripts/setup-native-cuda.sh --inspect
sh scripts/setup-native-cuda.sh --check
sh scripts/setup-native-cuda.sh --runtime-smoke
sh scripts/setup-native-cuda.sh --verify-artifact
sh scripts/setup-native-cuda.sh --verify-load
```
