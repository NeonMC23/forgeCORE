# N2 — MXFP4 representation, transfer and computation assessment

**Campaign:** `N2-NEMOCHONK-EXECUTION-GAP-ANALYSIS-DESIGN` (2026-12-20).
**Baseline:** forgeCORE public `main` `0f254cb6f3dcf61e9781e78e48ed8bf220533bee`
(code baseline `635cc40...`); native pin `v0.5.0` `7fe450e...` + 14 patches;
RAMforge pin `55166f9...` (13/29).
**Upstream comparison (read-only):** llama.cpp `master`
`9a618ae3ffc12abc4a205b6413cd7935d1c617c1`, NemoChonk commits `80ca635...`,
`3ea58b1...`, `b8cf501...`.
**Scope:** source audit/design only; no model artifact access/load, no
inference, no CUDA/hardware validation, no implementation change. Manual
validation **NOT TESTED**.

## 1. Representation

### 1.1 Native layout (pinned baseline)

- `GGML_TYPE_MXFP4 = 39` (`ggml/include/ggml.h` 429); `QK_MXFP4 = 32`
  (`ggml/src/ggml-common.h` 214); `block_mxfp4` is `uint8_t e` (E8M0 scale) +
  `qs[16]` packed 4-bit values = **17 bytes per 32 values**
  (`ggml-common.h` 214–219; static assert 219).
- `NVFP4` is a separate type id 40 with 64 values / 36 bytes (4 E4M3 sub-block
  scales + 32 packed bytes; `ggml-common.h` 221–227; `ggml.h` 430). It must not
  be conflated with MXFP4.
- `general.file_type = 38` is **`LLAMA_FTYPE_MOSTLY_MXFP4_MOE`** in
  `include/llama.h` 117–162 (156). The loader reads `general.file_type`
  (`src/llama-model-loader.cpp` 793–797) and `llama_ftype_name` recognizes
  "MXFP4 MoE" (`llama-model-loader.cpp` 33–75, 47). It is metadata at load;
  actual tensor dtype id 39 drives kernels. (Clarifies RAMforge N0's note that
  38 is outside the older `ggml_ftype` 0–28 enum.)
- NemoChonk artifact tensor mix (RAMforge N0/N1 metadata facts): 598 F32
  tensors (187,001,404 B), 394 Q8_0 tensors (5,260,836,864 B), 56 MXFP4 tensors
  (corrected 47,915,728,896 B); total corrected payload 53,363,567,164 B
  (49.70 GiB) in 53,382,844,864 B (49.72 GiB) across two GGUF v3 shards.

### 1.2 forgeCORE provider representation gaps

- `crates/forge-core/src/dtype.rs`: `DType` 10–34 has no MXFP4; `from_ggml`
  43–67 rejects id 39 (`unsupported ggml type id 39`).
- `crates/forge-sys/src/lib.rs`: `ggml_type` 75–96 has no MXFP4 constant (or
  build-time assertion).
- `crates/forge-core/src/quant.rs`: `QuantFormat` 50–83 has no MXFP4;
  `from_dtype` 110–128 omits `DType::Q5_0` despite `QuantFormat::Q5_0` 32/22
  geometry at 195; `dtype()` 130–146 maps Q5_0 but `from_dtype` cannot reach it.
- `crates/forge-core/src/gguf.rs`: descriptor parse reads raw dtype and calls
  `DType::from_ggml` (569–573); `TensorDescriptor::quant_format` (205–209) and
  parse-time `QuantFormat::from_dtype` (~620) reject MXFP4 (id 39) and Q5_0.
- `Model::tensor_storage` (1073–1116) returns native `type_name` strings and
  byte sizes; `ExpertTensorInfo` (`expert.rs` 54–74) returns raw
  `tensor_type: i32`, so a loaded model could report id 39 as a raw fact even
  though `DType` cannot represent it.
- Upstream NemoChonk conversion emits MXFP4 routed-expert tensors
  (`conversion/nemochonk.py` 131–138 `_mxfp4_expert_tensor`, `raw_dtype=
  GGMLQuantizationType.MXFP4`); upstream loader/graph consumes them through
  native ggml. No MXFP4 layout change was observed in the audited upstream
  files; the representation gap is provider-side, not a new GGUF format.

### 1.3 Consequence for canonical native execution

For canonical native execution (native GGUF loader + native ggml MXFP4 kernels,
no external expert callback and no `forge_core::gguf::inspect`), forgeCORE
`DType`/`QuantFormat` representation of MXFP4 is **not required**: `Model::load`
passes the path to native libllama, `ContextOptions::type_k/type_v` are KV cache
types (not expert weight types), and `Model::tensor_storage`/`ExpertTensorInfo`
use native strings/raw ids. The gap matters for provider structural inspection
(`gguf::inspect`) and for safe external expert streaming descriptors, where
`DType` is part of the public API.

## 2. Transfer and streaming

### 2.1 CPU path

- Static host-slab binding (`Context::bind_expert_slices`,
  `context/expert.rs` 120–168) validates raw slice bytes/layout natively and
  copies into model-owned aligned host slabs; CPU `MUL_MAT_ID` reads bound
  pointers (`ggml/src/ggml-cpu/ggml-cpu.c` 1696–1707). It does not require a
  provider `DType::MXFP4` for the raw slice bytes, but it requires a loaded
  model, CPU placement, bindable routed tensors and exact native `nb[2]` slice
  bytes (`docs/EXPERT_BOUNDARY.md` 68–96).
- Callback-scoped CPU streaming (`StreamingExpertHandler`/`StreamingExecution`,
  `streaming.rs` 156–540; `docs/EXPERT_BOUNDARY.md` 125–149) registers external
  host buffers and binds selected experts after top-k; direct native pointer
  consumption (`copied_bytes = 0`); sole active/in-flight context rule. It is
  synchronous on the decode thread; no device transfer or overlap.
- No CPU NemoChonk execution or host-slab MXFP4 binding was performed; whether
  a 49.72 GiB model can be loaded via mmap-no-prefetch and bound within host
  memory is unvalidated (see [`STREAMING_ASYNC_LIFECYCLE_ASSESSMENT.md`](STREAMING_ASYNC_LIFECYCLE_ASSESSMENT.md)).

### 2.2 CUDA external expert path

- Patch `0010-cuda-external-expert-streaming.patch` adds:
  - `ggml_backend_cuda_buffer_from_expert_ptrs`/`get_expert_ptr` non-owning
    device pointer table (patch lines 5–16, 53–120);
  - `ggml_cuda_tensor_has_external_experts` (lines 110–128) and external/table
    sync gating in `ggml_cuda_mul_mat_id_needs_sync` (lines 131–140);
  - synchronized fallback loop in `ggml_cuda_mul_mat_id` (lines 152–183,
    native `ggml-cuda.cu` 2026–2207): fast path skipped when external experts
    or expert table exists; per-expert slice calls `ggml_cuda_mul_mat` (2196);
    external pointers must be 128-byte aligned (2144–2155).
- Patch `0013-expert-fallback-coverage-counters.patch` adds slot tables/fallback
  counters and forces synchronized `MUL_MAT_ID` loop whenever a slot table
  exists, even if no slot is externally bound (patch lines 52–109; native
  `ggml-cuda.cu` 1996–1998, 2042–2043, 3968–3970).
- forgeCORE validation: `GpuExpertBufferDescriptor` (`gpu/expert.rs` 81–124)
  requires `dtype: DType`; `supported_expert_dtype` (194–211) accepts
  F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K and
  **rejects MXFP4**; `validate_expert_descriptor` (227–297) enforces tensor
  name `blk.<layer>.*_exps.weight`, immutable, `n_expert` range, dtype set,
  block divisibility, row/slice bytes; `prepare_expert_slice` (299–346)
  requires device-local memory, bounds and 128-byte alignment;
  `GpuExpertStreaming::register_expert_buffer` (920–973) verifies same runtime/
  device and native pointer identity.
- Callback upload: `GpuExpertDemandExecution::upload_host_bytes`
  (`gpu/expert_demand.rs`; `gpu/expert.rs` 1583–1661) allocates temporary
  pinned host staging, submits one default-stream H2D transfer, waits only that
  transfer, returns `GpuExpertUploadReport`; native execution copy accounting
  remains zero for direct external pointers. It is **synchronous** and
  callback-scoped; no owned async staging buffer or job handle.
- Validated dtype scope (historical): `docs/CUDA_EXPERT_DEMAND_STREAMING.md`
  274–308 and `docs/REAL_MOE_CUDA_COMPATIBILITY.md` 26–50, 154–168 record
  RTX 3050 validation for F32 tiny-qwen2moe and synthetic Q4_K/Q5_0/Q8_0/MLA
  probes, plus later RAMforge real DeepSeek-Coder-V2-Lite Q4_K_M partial
  offload (F32/Q4_K/Q5_0/Q8_0 validated consumer matrix). MXFP4 is outside
  both the validated matrix and the current provider accepted set. **No local
  MXFP4 external-expert test was performed in N2.**

### 2.3 Implication for NemoChonk

- NemoChonk routed experts are 56 MXFP4 tensors (47,915,728,896 B). Full-model
  GPU residency is impossible on 4 GiB VRAM and full-model RAM residency is
  impossible on 15.39 GiB host RAM (`[RAMFORGE-N0/N1]`).
- The recommended first-smoke path in RAMforge N2 is native
  mmap-no-prefetch + tiny context (no RAMforge dynamic CUDA callback), because
  dynamic expert streaming/async overlap is deferred and not required for that
  smoke (RAMforge issue #21). On that path, provider MXFP4 external-expert
  descriptor changes are **not** required; native pin advancement/rebase is.
- If later GPU/external MXFP4 expert streaming is desired, provider needs at
  minimum: `DType::MXFP4` + `QuantFormat::MXFP4` (32/17) + `forge-sys` constant,
  `supported_expert_dtype` admission after native validation, and rebased
  patch 0010/0013; CPU host-slab/streaming raw-slice paths also need validation
  for MXFP4 layout/bindability. This is future, separately authorized work.

## 3. Computation

### 3.1 CPU (source-level, pinned and upstream)

- Pinned `ggml/src/ggml-cpu/ggml-cpu.c` type traits `[GGML_TYPE_MXFP4]`
  (287–292): `quantize_row_mxfp4`, `vec_dot_mxfp4_q8_0`, `vec_dot_type=Q8_0`.
- CPU `ggml_compute_forward_mul_mat_id` (`ggml-cpu.c` 1488–1760) selects
  per-expert pointer (1696–1707) and uses the generic chunked matmul path with
  the type's `vec_dot`; source-level support exists, but no NemoChonk CPU
  execution/parity was run.
- Upstream `nemochonk.cpp` `build_moe` (319–342) calls `build_moe_ffn` with
  `ffn_up_exps`/`ffn_down_exps`, which lowers to `MUL_MAT_ID`; source-level
  alignment only.

### 3.2 CUDA (source-level, pinned)

- `ggml/src/ggml-cuda/ggml-cuda.cu` `supports_op` includes MXFP4 for
  `MUL_MAT`/`MUL_MAT_ID` (5751–5782) and `GET_ROWS` (5815–5818).
- MXFP4 kernels: dequant `convert.cu` 240–243, 372–374, 534–535, 594–595,
  651–652; `dequantize.cuh` 439–450; `getrows.cu` 403–404; `mmvq.cu` 19, 49,
  78, 161, 182, 1319–1320 and `get_mmvq_mmid_max_batch` 285+; `mmq.cu` 73–74,
  297; `mmq.cuh` 49, 74, 407, 671, 692, 835; Ampere MMQ configs
  `mmq-config-ampere.cuh` 348–363 (and other GPU configs).
- External expert fallback path calls `ggml_cuda_mul_mat` per expert
  (`ggml-cuda.cu` 2196) after sorting/slicing; external/table path forces
  synchronization and disables CUDA graphs (`needs_sync` returns true for
  external/table; graph fusion skipped at 3968–3970), so it is a correctness
  fallback, not an async/overlap path. Whether MXFP4 per-expert slices execute
  correctly through this fallback is **not validated locally**; provider
  admission currently blocks it anyway.
- Upstream PR #35028 (`[UPSTREAM-PR]`) reports real NemoChonk Nano 95B-A7B
  (Metal) and Flash 422B-A24B (Metal/CUDA) chat/tool/OCR tests and retrieval;
  PR #35052 reports Metal slice MTP tests. These are upstream claims at
  upstream commits, not local artifact/RTX 3050 validation and not reproduced
  in N2.

## 4. Conclusions

| Question | Conclusion | Evidence |
|---|---|---|
| Does pinned native represent MXFP4? | Yes, `GGML_TYPE_MXFP4=39`, 32/17, CPU/CUDA source kernels; no NemoChonk wiring | `[SOURCE-PIN]` |
| Does forgeCORE safe API represent MXFP4? | No — `DType`/`forge-sys`/`QuantFormat`/`gguf::inspect` reject id 39; Q5_0 `from_dtype` omission also rejects Q5_0 | `[SOURCE-PIN]` |
| Is provider representation required for canonical native NemoChonk execution? | No (native loader/kernels handle weights); needed for `gguf::inspect` and external expert descriptor/streaming APIs | `[SOURCE-PIN]`, `[SOURCE-UPSTREAM]` |
| Is MXFP4 transfer validated for external expert streaming? | No — provider accepted/validated dtype sets exclude MXFP4; external CUDA path exists but forces sync fallback; no local MXFP4 test | `[SOURCE-PIN]`, `[HISTORICAL]` |
| Is MXFP4 computation ready? | Source-level CPU/CUDA support exists at pin and upstream; upstream PR reports real Nano/Flash tests; **no local validation**; first-smoke path is canonical native (not external streaming) | `[SOURCE-PIN]`, `[SOURCE-UPSTREAM]`, `[UPSTREAM-PR]` |
| Is async transfer/overlap ready? | No — design-only GO WITH PREREQUISITES; implementation/overlap NO-GO; deferred for first smoke | `[HISTORICAL]` Stage 0/async docs |
