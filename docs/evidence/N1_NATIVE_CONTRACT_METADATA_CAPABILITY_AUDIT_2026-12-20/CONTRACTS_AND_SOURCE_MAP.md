# N1 audit — contracts and source paths inspected

**Campaign:** `N1-NATIVE-CONTRACT-METADATA-CAPABILITY-AUDIT` (forgeCORE-only audit, 2026-12-20).
**Audited revision:** forgeCORE public `main`
`e241cabadf88e10c20b265c0fd4bb6600bfc4b4c` (code/contract baseline
`635cc40de1f7661694439f9933b3e6122aa7c35c`; `635cc40..e241cab` docs-only).
**Native pin:** upstream llama.cpp/ggml `v0.5.0`
`7fe450e19305b828c199d602c23a8337aaa1f03b`; forgeCORE public manifest 14
patches / 29 files including patch 0014; RAMforge pin `55166f9` is 13 patches /
29 files (patch 0014 absent; unchanged by this audit).
**Scope:** read-only source audit plus focused CPU unit/contract tests that do not
load models or exercise hardware. No implementation, API/ABI, native patch, pin or
provider behavior was changed. No model loading/inference or hardware-validation
claim is made. Manual validation: **NOT TESTED**.

## 1. Evidence labels used in this audit

- **`[SOURCE]`** — inspected in forgeCORE source or pinned native source/patches at
  the exact revisions above; not runtime-validated here.
- **`[TEST]`** — campaign-run automated test in this audit (CPU-only, no model
  loading, no hardware execution); logs under `logs/`.
- **`[HISTORICAL]`** — existing committed evidence from earlier campaigns, cited
  only as historical context, not as N1 campaign execution.
- **`[NO-HW]`** — no hardware validation was performed by this audit; hardware
  execution claims are outside N1 scope.

## 2. forgeCORE public contract surfaces inspected

| Area | Public contracts / types | Source paths | Key anchors |
|---|---|---|---|
| GGUF structural inspection | `GgufInspection`, `TensorDescriptor`, `MetadataValue`, `GgufValueType`, `inspect*` | `crates/forge-core/src/gguf.rs`, root re-exports in `crates/forge-core/src/lib.rs` | module contract lines 1–17; constants 29–42; `TensorDescriptor` 171–210; `GgufInspection` 212–249; `inspect*` 251–274; parse 445–709; tests 725–1090 |
| Safe dtype mirror | `DType`, `ggml_type`, `from_ggml`, `is_quantized`, `block_len`, `type_size`, `name` | `crates/forge-core/src/dtype.rs`; `crates/forge-sys/src/lib.rs`; `crates/forge-sys/build.rs` | `DType` 10–34; `from_ggml` 43–67; native getters 69–92; tests 120–175; `ggml_type` constants `forge-sys/src/lib.rs` 76–95; build-time constants `build.rs` 575–593 |
| Checked quantization geometry | `QuantFormat`, `BlockSpec`, `block_spec`, `tensor_bytes`, `row_bytes` | `crates/forge-core/src/quant.rs`; root re-exports `lib.rs` 147; frozen oracle duplicate `crates/forge-core/src/reference/quant.rs` | `QuantFormat` 50–83; `from_dtype` 110–128; `dtype` 130–146; `block_spec` 149–212; `tensor_bytes` 214–239; `row_bytes` 241–258; tests 658–689; reference oracle diff noted below |
| Model loading and metadata | `Model`, `ModelOptions`, `ModelLoadMode`, `GpuLayers`, `SplitMode` | `crates/forge-core/src/model.rs` | `ModelOptions` 311–417 (policy boundary 347–350); `n_params` 574–578; `description` 593–622; `size_bytes` 624–628; metadata getters 952–1031; `n_head`/`n_head_kv` 1206–1218 |
| Model memory/tensor facts | `BufferMemory`, `TensorStorageInfo`, `LayerStagingPlan`, `TensorMappingInfo`, `PageSample`, `PageReleaseResult` | `crates/forge-core/src/model.rs`, `crates/forge-core/src/context.rs`, `crates/forge-core/src/residency.rs` | `BufferMemory` `context.rs` 355–376; `TensorMappingInfo` `model.rs` 206–232; `LayerStagingPlan`/`TensorStorageInfo` 392–417; `tensor_mappings` 732–807; `memory_breakdown` 1034–1071; `tensor_storage` 1073–1116; `layer_staging_plan` 1183–1204; `Context::memory_breakdown` `context.rs` 914–953; `state_size` 1382–1399; page sample/release 815–950 |
| Expert boundary and layout facts | `ModelExpertInfo`, `ExpertTensorInfo`, `ExpertTensorKind`, `ExpertSlice`, `ExpertBindingInfo`, `ExpertPlacement`, `ExpertBoundary*` | `crates/forge-core/src/expert.rs`, `crates/forge-core/src/model.rs`, `crates/forge-core/src/context/expert.rs` | `ModelExpertInfo` 41–52; `ExpertTensorInfo` 54–74; parsing 685–721; `Model::expert_info`/`expert_tensors` 1143–1181; `Context::bind_expert_slices` 120–168; native contract in `include/llama.h` 897–940 |
| Streaming/expert observations | `StreamingHostBuffer`, `StreamingResourceObservation`, `StreamingExecutionState`, `ExpertFallbackObservation`, `NativeStreamingObservation`, `NativeStreamingState`, `GpuExpertBufferDescriptor`, `GpuExpertUploadReport`, `GpuDenseBufferDescriptor` | `crates/forge-core/src/streaming.rs`, `native_streaming.rs`, `gpu/expert.rs`, `gpu/expert_demand.rs`, `gpu/streaming.rs`, `context/streaming.rs` | `streaming.rs` 269–366, 808–914; `native_streaming.rs` 63–127; `gpu/expert.rs` 44–124, 194–297; `gpu/streaming.rs` 127–183; `context/streaming.rs` 18–200 |
| Paged KV layout/capabilities | `PagedKvFormat`, `PagedKvLayout`, `PagedKvCapabilities`, `PagedKvExecutionState`, `GpuPagedKvLayout`, `GpuPagedKvState`, `GpuPagedKvLayoutDerived` | `crates/forge-core/src/paged_kv.rs`, `gpu/paged_kv.rs`, `context/gpu_paged_kv.rs`, `context/paged_kv.rs` | `PagedKvFormat` 48–103; `PagedKvLayout` 247–330; `PagedKvExecutionState`/`Capabilities` 712–780; `GpuPagedKvLayout`/`validate` `gpu/paged_kv.rs` 115–217; model-level open `context/gpu_paged_kv.rs` 589–659 |
| GPU runtime memory facts | `GpuDeviceInfo`, `GpuMemoryInfo`, `GpuBufferInfo`, `GpuRuntimeStats`, `GpuObservation`, `GpuHostStageReport`, `GpuTransferReport` | `crates/forge-core/src/gpu.rs`, `crates/forge-staging/native/gpu_runtime.cpp` | `GpuDeviceInfo`/`GpuMemoryInfo` 594–656; `GpuBufferInfo` 878–902; stats 1087–1183; `devices`/`device_info` 1407–1432; `device_memory` 1475–1495; allocation 1643–1718; native host memory 317–333; device refresh 1351–1368; device info 1776–1792; device memory 1921–1941 |
| Context options / KV dtype | `ContextOptions` (`type_k`, `type_v`, `paged_kv`, `kv_unified`, etc.), `Context` | `crates/forge-core/src/context.rs` | `ContextOptions` 192–279; context getters 904–967; state size note 1382–1399; `memory_breakdown` 914–953 |

## 3. Native source/patches inspected (pinned tree, read-only)

Pinned upstream source used for read-only inspection:
`/var/tmp/forge-toolchain/stage0-audit-2026-12-20/src` (clean replay of
`v0.5.0` `7fe450e...` + 14 patches; no changes made).

| Native area | Paths / anchors | Finding supported |
|---|---|---|
| ggml type enum/geometry | `ggml/include/ggml.h` 389–434, 769–790; `ggml/src/ggml-common.h` 214–235; `ggml/src/ggml.c` 752–767, 1300–1360 | `GGML_TYPE_MXFP4=39`, `block_mxfp4` 17 bytes/32 values; `NVFP4=40` separate 64/36; native `ggml_blck_size`/`ggml_type_size`/`ggml_row_size`/`ggml_nbytes` behavior |
| MXFP4 native support | `ggml/src/ggml-cpu` quant/dequant/dot/repack; `ggml/src/ggml-cuda` dequant/mmq/mmvq/getrows source references | Native ggml has MXFP4 type/CPU+CUDA source paths; no execution/parity claim made here; architecture support absent |
| Model loading/size/params | `src/llama-model-loader.cpp` 586–594, 652–660, 703–711; `src/llama-model.cpp` 2398–2400, 5228–5253 | `llama_model_size` = `ml.n_bytes` sum of `ggml_nbytes(cur)` over GGUF tensor descriptors; `llama_model_n_params` = sum `ggml_nelements` |
| Model memory breakdown | `src/llama-model.cpp` 2423–2440, 3474–3504; `src/llama-context.cpp` 4789–4812, 5926–5960; `src/llama-ext.h` 66–84 | Model-only and context model/context/compute totals grouped by backend buffer type; bridge copies names/sizes; `no_alloc` branch uses estimated sizes |
| Tensor storage | `src/llama-model.cpp` 3506–3606; `include/llama.h` 816–838 | Per-tensor name, buffer/device/type names, parsed `blk.N` layer, buffer index, host/file flags, `ggml_nbytes`, buffer size |
| Expert descriptors/layout | `src/llama-model.cpp` 3626–3788, 3839–3990, 4190–4351, 4727–4807; `include/llama.h` 897–940 | Routed classification from loaded model layer fields; `ne[2]==n_expert`, `ne[3]==1`, contiguous, `ggml_nbytes == nb[2]*ne[2]`; `slice_bytes = nb[2]`; raw `tensor_type`; host-slab bindability; CUDA external expert bindability |
| Model metadata/hparams | `src/llama-model.cpp` 4918–4928, 5163–5265; `src/llama-hparams.cpp` 50–64; `src/llama-hparams.h` 402–410 | `n_head`/`n_head_kv` getters use default `il=0`; per-layer arrays exist internally; `llama_model_meta_val_str` returns string metadata; architecture list has no `nemochonk` |
| Patches adding provider APIs | `patches/0003-llama-model-residency-and-expert-contracts.patch`, `0005-llama-public-api-contracts.patch`, `0010-cuda-external-expert-streaming.patch`, `0013-expert-fallback-coverage-counters.patch` | Model memory breakdown/tensor storage/expert descriptor/bindability/fallback APIs are forgeCORE native-patch additions, not upstream-only APIs |

## 4. Documentation inspected

- `docs/GGUF_OWNERSHIP.md` — deliberate split: forgeCORE payload-lazy structural
  GGUF v2/v3 inspector vs RAMforge richer model/tokenizer parser (v1 accepted);
  no current RAMforge consumption of `forge_core::gguf`; shared fixture contract.
- `docs/API_COMPATIBILITY.md` — public surface classes, GGUF/quant geometry,
  model metadata, expert/streaming/GPU contracts; format coverage described as
  documented subset/limitations.
- `docs/PROJECT_STATE.md` — capability inventory including payload-lazy GGUF
  inspection, quantization geometry, expert boundary and memory breakdown bridge.
- `docs/NATIVE.md` 460–555 — memory breakdown bridge, tensor storage
  introspection, staging/streaming notes, warning not to sum across buffer types.
- `docs/PIVOT.md` 68–120 — native binding/layout and model metadata role.
- `docs/RAMFORGE_STREAMING_EXECUTION_CONTRACT.md`,
  `docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md`,
  `docs/RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md` — consumer/provider boundary,
  validated dtype/layout scopes and non-claims.
- `docs/RAMFORGE_PROVIDER_CONTRACT.md`, `docs/RESOURCE_OWNERSHIP_AND_COMPLETION.md`,
  `docs/ASYNC_PIPELINE_READINESS.md` — provider/consumer responsibility split and
  evidence taxonomy (historical design context).
- `docs/evidence/ASYNC_STAGE_0_PROVIDER_BASELINE_ADOPTION_2026-12-20/` — Stage 0
  baseline audit (code baseline, manifest, lifecycle, API/ABI, validation,
  adoption prerequisites). Stage 0 did not audit N1 tensor geometry/MXFP4 gaps;
  this N1 audit adds those findings.

## 5. RAMforge N1 inputs reviewed read-only

- RAMforge tracking issue #18 (`N1 — GENERALIZED METADATA & ADMISSION HARDENING`),
  Project item `PVTI_lAHOBCifs84BwXpczhTQl9w`.
- RAMforge coordination issue #19 (`[Coordination → forgeCORE] N1 generalized
  metadata & admission hardening — cross-repository questions`), Project item
  `PVTI_lAHOBCifs84BwXpczhTQl-w`, shared campaign parent
  `PVTI_lAHOBCifs84BwXpczhTQmEs`.
- RAMforge N0 report under
  `docs/research/NEMOCHONK_95B_TARGET_ASSESSMENT/` (read-only at public `main`
  `0b9f38f...`) for diagnostic context; N0 is not treated as a provider contract
  or as N1 authorization.
- No RAMforge files, issues, Project fields or implementation were modified by
  this audit.

## 6. Source-audit conclusion

The exact paths above establish that:

1. forgeCORE exposes a **bounded subset** of GGML types/geometry through
   `DType`/`QuantFormat`/`gguf::inspect`, not a universal GGUF/native type
   registry; MXFP4 (and Q5_0 via `QuantFormat::from_dtype`) are not accepted by
   the structural GGUF inspector.
2. forgeCORE exposes **native layout facts** for loaded models (tensor storage,
   memory breakdown, expert descriptors, GPU/streaming observations), with
   specific documented semantics and caveats; it does not own model-level
   metadata interpretation, planning, budgets or admission policy.
3. The pinned native tree has MXFP4 type/geometry support in ggml but no
   `nemochonk` architecture support; forgeCORE safe APIs cannot represent/execute
   MXFP4 routed experts and do not claim NemoChonk compatibility.
4. RAMforge N1 can proceed independently using its own metadata/planning layer;
   the provider gaps identified here are inputs for separately authorized future
   provider work, not blockers for N1 and not authorization for N2.
