# N1 audit — model metadata, per-layer geometry and MoE expert layout

**Evidence basis:** `[SOURCE]` inspection of forgeCORE and pinned native source;
`[TEST]` focused CPU tests in this audit (no model load/hardware); `[NO-HW]` no
hardware validation in this audit.

## 1. GGUF metadata interpretation split

`docs/GGUF_OWNERSHIP.md` records the deliberate two-reader split:

- **forgeCORE `forge_core::gguf`**: payload-lazy structural inspector; GGUF
  versions 2/3 only; typed metadata values and tensor descriptors; checked file
  ranges/alignment/rank/name limits; quantization geometry; never copies/decodes
  payloads and never calls native code. No tokenizer/model/topology layer.
- **RAMforge `ramforge_core::gguf`**: richer runtime metadata/tokenizer parser;
  accepts GGUF v1 as well; exposes model-level metadata used by planning,
  tokenization and file-backed data source.
- The document states the readers are not interchangeable, must not be mixed
  silently, and no RAMforge code currently consumes `forge_core::gguf`; future
  consolidation requires feature parity/tokenizer fixture parity/shared-fixture
  tests.

**Confirmed forgeCORE `gguf::inspect` behavior (`[SOURCE]`):**

- Returns `metadata: BTreeMap<String, MetadataValue>` with typed scalars and
  homogeneous non-nested arrays (`MetadataValue::Array { element_type, values }`);
  nested arrays rejected (`gguf.rs` 98–168, 400–445).
- `TensorDescriptor.dimensions` is the on-disk GGUF `ne[0]..ne[n]` order; no
  model-level semantics (layer/expert/tensor-family interpretation) is attached
  (`gguf.rs` 171–190). `MAX_DIMENSIONS = 4`; names < 64 bytes; dimensions and
  element counts must fit native `int64_t` (`gguf.rs` 30–34, 520–583).
- Metadata is read before tensor descriptors, but `inspect*` returns `Result` and
  fails if any tensor dtype is unsupported (MXFP4 id 39, Q5_0 via `from_dtype`
  omission, Q4_1/Q5_1/Q8_1/I8/I16/I32/F64, IQ/TQ, etc.) or if offsets/ranges are
  invalid (`gguf.rs` 569–573, 620–699). Therefore **a GGUF containing MXFP4 cannot
  be inspected through `forge_core::gguf` at all**, including its metadata map.
- There is no public `forge_core::gguf` API to inspect metadata while ignoring
  tensor descriptors, nor a raw-type fallback. Callers needing metadata-only
  inspection of such files must use RAMforge's parser (or a future provider
  extension).

**Consequence for N1:** RAMforge N1's generic metadata hardening is correctly
RAMforge-owned and can proceed independently. forgeCORE `gguf::inspect` is not a
drop-in replacement for RAMforge's parser and currently cannot serve as a
generic MXFP4-capable metadata source. `docs/GGUF_OWNERSHIP.md`'s split remains
valid; the MXFP4/Q5_0 coverage gap should be recorded as a provider limitation
and optional future provider work, not as an N1 blocker.

## 2. Loaded-model metadata surface in forgeCORE

### 2.1 Fixed getters, no public generic metadata map

`Model` (`crates/forge-core/src/model.rs`) exposes fixed metadata getters:

`n_params`, `vocab_size`, `description`, `size_bytes`, `n_ctx_train`, `n_embd`,
`n_embd_inp`, `n_embd_out`, `n_cls_out`, `has_encoder`, `n_layer`,
`effective_gpu_layers`, `layer_device_type`, `output_device_type`, `n_head`,
`n_head_kv`, `memory_breakdown`, `tensor_storage`, `tensor_mappings`,
`layer_staging_plan`, `read_tensor_bytes`, `expert_info`, `expert_tensors`,
plus residency/safety APIs (`model.rs` 574–1218).

- `Model::description()` returns a human-readable upstream string (architecture,
  type, file type) (`model.rs` 593–622); there is no structured
  `architecture()` getter on `Model`.
- `forge-sys` binds `llama_model_meta_val_str` (`forge-sys/src/lib.rs` 1803–1814),
  but forgeCORE uses it only internally for `general.architecture` detection in
  `Context::open` (DeepSeek-V4 special case; `context.rs` 807–827) and
  `context/paged_kv.rs` metadata-key checks (`context/paged_kv.rs` 19–35). There
  is **no public `Model::metadata_value`/meta-key enumeration** API; the generic
  metadata map exists only in `forge_core::gguf::GgufInspection`.
- Pinned native `llama_model_meta_val_str`/`meta_count`/`meta_key_by_index`/
  `meta_val_str_by_index` return string metadata from `model->gguf_kv`
  (`llama-model.cpp` 5163–5218); forgeCORE does not expose those beyond the
  internal architecture check.

### 2.2 Scalar getters and per-layer array caveat

Native llama internally stores per-layer hparams arrays:
`llama_hparams::n_head_arr`, `n_head_kv_arr`, `n_ff_arr`, `n_expert_used_arr`
(`llama-hparams.h` 79–114; `n_head(il)`, `n_head_kv(il)`, `n_ff(il)`,
`n_expert_used(il)` default `il = 0`; `llama-hparams.h` 402–410,
`llama-hparams.cpp` 50–90). The native public C getters used by forgeCORE are:

- `llama_model_n_head(model)` -> `hparams.n_head()` (default `il=0`)
- `llama_model_n_head_kv(model)` -> `hparams.n_head_kv()` (default `il=0`)
  (`llama-model.cpp` 4918–4928).
- `llama_model_expert_info` -> `out->n_expert_used = hparams.n_expert_used()`
  (default `il=0`), `n_expert = hparams.n_expert`, `n_layer = hparams.n_layer()`
  (`llama-model.cpp` 3716–3739).

Therefore:

- `Model::n_head()`/`Model::n_head_kv()` expose **layer 0's scalar value only**,
  not a per-layer array, min/max, or homogeneous guarantee. For a model with
  heterogeneous `attention.head_count_kv` arrays (such as the N0-observed
  NemoChonk metadata), a single `Model::n_head_kv()` value is insufficient for
  per-layer KV planning and can mislead a consumer that assumes homogeneity.
- `Model::expert_info().n_expert_used` similarly reflects layer 0's value; it is
  not a per-layer top-k map or max across layers.
- forgeCORE has **no public per-layer KV-head/head-dim/FFN/expert-used getter**,
  no explicit `key_length`/`value_length` per-layer getter, and no
  SSM/indexer/hybrid-state geometry or state-size getter. `ContextOptions`
  exposes caller choices (`type_k`, `type_v`, `n_ctx`, `n_ctx_seq`, `kv_unified`,
  `paged_kv`, etc.; `context.rs` 192–279), and its docs note there is no native
  getter for effective KV types (`context.rs` 254–262).
- `PagedKvLayout` and `GpuPagedKvLayout` are **caller-supplied homogeneous**
  layouts (`paged_kv.rs` 247–330; `gpu/paged_kv.rs` 115–217). They are not
  derived from per-layer GGUF metadata; the model-level GPU open path checks only
  `layout.n_head == model.n_head()` and native config head count
  (`context/gpu_paged_kv.rs` 589–659), with native validation of geometry.
  Heterogeneous per-layer KV/SSM/indexer/hybrid models are outside the supported
  paged-KV scope (`docs/API_COMPATIBILITY.md` 140–149 explicitly lists
  SWA/MLA/recurrent/hybrid/DSV4/PLE/MROPE/Alibi/soft-cap as unsupported).

**Consequence for N1:** RAMforge must parse per-layer arrays and explicit
`key_length`/`value_length` and non-KV state metadata in its own GGUF layer, and
represent ambiguity/unsupported state explicitly (as N1 plans). It must not use
`Model::n_head_kv()`/`expert_info().n_expert_used` as if they were per-layer or
homogeneous facts. Provider/native facts do not supply authoritative
architecture-specific KV/SSM/indexer semantics for unsupported architectures;
the pinned native tree has no `nemochonk` architecture support (zero references;
`LLM_ARCH_*` has no entry).

## 3. MoE expert tensor layout facts

### 3.1 Provider/native convention (`[SOURCE]`)

Native provider contract (patches 0003/0005/0010/0013; applied source
`llama-model.cpp` 3626–3788, 3839–3990, 4190–4351, 4727–4807):

- Expert tensors are classified from the **loaded model's layer fields**:
  routed = `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`, `ffn_gate_up_exps`;
  shared = `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp`
  (`llama-model.cpp` 3626–3686).
- Routed tensor layout validation requires:
  - `hparams.n_expert > 1`
  - `tensor->ne[2] == hparams.n_expert` and `tensor->ne[3] == 1`
  - host buffer, not repacked (`extra == nullptr`), contiguous
  - `tensor->nb[2] != 0`
  - `ggml_nbytes(tensor) == nb[2] * ne[2]`
  - CPU model (`effective_gpu_layers == 0`) for host-slab bindability
  (`llama_model.cpp` 3688–3714).
- `ExpertTensorInfo` (forgeCORE `expert.rs` 54–74; native struct
  `llama.h` 909–923) exposes:
  `name`, `layer`, `kind`, `tensor_type: i32` (raw native ggml type id),
  `n_expert` (routed: `tensor->ne[2]`; shared: `1`), `ne[4]`, `nb[4]`,
  `slice_bytes` (routed: `tensor->nb[2]`; shared: `ggml_nbytes`),
  `tensor_bytes` (`ggml_nbytes`), `host_buffer`, `repacked`, `contiguous`,
  `bindable` (routed + host original layout + CPU only) (`llama-model.cpp`
  3751–3788; `expert.rs` 698–721).
- `ModelExpertInfo` exposes `is_moe`, `n_expert`, `n_expert_used`, `n_layer`,
  routed/shared tensor counts, binding generation, contract version
  (`expert.rs` 41–52).
- Static host-slab binding (`Context::bind_expert_slices`) copies raw bytes;
  native validates routed kind, expert range, CPU model, bindability, and exact
  `request.size == tensor->nb[2]` (`llama-model.cpp` 3839–3990). It does not
  map the raw type through safe `DType`.
- Unified CPU streaming (`StreamingExecution`/`Context::streaming_*`) registers
  raw host buffers; native validates routed layout, bindability, and
  `desc.byte_size == nb[2]` (`llama-model.cpp` 4270–4351). CUDA external expert
  registration (`gpu/expert.rs`) is different: it requires safe `DType`,
  descriptor `shape = [ne0, ne1]` per expert, computes
  `slice_bytes = ggml_row_size(type, ne0) * ne1`, supports the validated dtype
  matrix set (194–211), and rejects unsupported dtypes such as MXFP4.

**Expert axis convention:** the expert axis is **`ne[2]`** (third GGUF dimension,
i.e. `dimensions[2]`), with trailing `ne[3] == 1`; it is **not** the last/outermost
dimension `ne[3]`. For routed tensors `n_expert = ne[2]`, `slice_bytes = nb[2]`,
and `tensor_bytes == slice_bytes * n_expert` (tests assert this:
`expert_boundary.rs` 149–163; `streaming_execution.rs` 457–473). Shared tensors
have `n_expert=1`, `slice_bytes=tensor_bytes`, and `bindable=false`.

### 3.2 Relevance to N0/NemoChonk diagnostics and RAMforge N1

N0 recorded NemoChonk routed expert tensors with dimensions
`[4096, 768, 512, 1]` and `[768, 4096, 512, 1]` (56 MXFP4 tensors = 28 MoE
layers × up/down), i.e. `ne[2] = 512` experts and trailing `ne[3] = 1`. This
**matches** the provider/native routed layout convention (`ne[2]` expert axis,
trailing `1`), while RAMforge's `moe catalog` N0 observation failed because
`weight_streaming.rs` checked `dimensions.last()` instead of the expert axis.
RAMforge N1 should align generic expert-axis interpretation to `ne[2]` with
trailing `ne[3]==1` (and fail explicitly for other layouts), not assume the last
dimension is the expert count.

Limits for metadata-only planning:

- `Model::expert_tensors()`/`expert_info()` require a **loaded native model**;
  the pinned native loader cannot load `nemochonk`, so these APIs cannot supply
  metadata for NemoChonk/N1 planning. `forge_core::gguf::inspect` exposes raw
  `dimensions` in `ne` order but no expert-axis interpretation, and rejects
  MXFP4 files.
- `ExpertTensorInfo.tensor_type` is a raw `i32`; there is no safe `DType` mapping
  for MXFP4 (39) and no block-geometry helper on `ExpertTensorInfo`. `slice_bytes`
  is native-layout-derived and would reflect native block geometry if a model
  loaded; it is not available metadata-only.
- CUDA external expert (`GpuExpertStreaming`/demand) requires safe `DType` and
  excludes MXFP4; CPU host-slab/callback paths require loaded model and raw
  bytes; neither is a metadata-only inspection contract nor a NemoChonk support
  claim.

**N1 responsibility:** RAMforge owns generic GGUF descriptor interpretation,
expert-axis handling, per-expert byte slicing estimates, and explicit
unsupported-layout diagnostics. forgeCORE need not add model-level expert
interpretation for N1; a future provider geometry extension (MXFP4 type/block
spec) and documentation of the `ne[2]` convention are reasonable separately
authorized follow-ups if provider-level metadata inspection or N2 work needs them.

## 4. Cross-repository assumptions / clarifications

1. **Do not assume `forge_core::gguf` can inspect NemoChonk GGUF at this
   revision.** It rejects MXFP4 id 39 before returning descriptors/metadata.
   RAMforge N1 must use its own parser; `docs/GGUF_OWNERSHIP.md`'s split remains
   correct.
2. **Do not assume `Model::n_head_kv()`/`n_expert_used` are per-layer/homogeneous
   facts.** They are layer-0 scalar getters backed by native default `il=0`.
   RAMforge must interpret per-layer arrays itself and mark unknown/unsupported
   hybrid/SSM/indexer state explicitly.
3. **Expert axis is `ne[2]`, trailing `ne[3]==1`** per provider/native convention;
   `dimensions.last()` is not the expert axis. `Model::expert_tensors`/native
   bindability require a loaded model and CPU host original layout.
4. **Raw `tensor_type`/type-name strings are not safe geometry.** Native
   `tensor_storage` reports `type_name` as a string (e.g. `"mxfp4"` if a loaded
   model had it) and `ExpertTensorInfo` reports raw `tensor_type` id; forgeCORE
   safe `DType`/`QuantFormat` currently lacks MXFP4, so consumers must not infer
   safe format support from a string/raw id.
5. **No provider/native `nemochonk` semantics exist at the pin.** Pinned llama
   has no `nemochonk` architecture; provider/native facts cannot validate
   architecture-specific KV/SSM/indexer/hybrid behavior. N1 must record these as
   unknown/unsupported; N2 is separate authorization.

See [`RAMFORGE_N1_COORDINATION_AND_BOUNDARIES.md`](RAMFORGE_N1_COORDINATION_AND_BOUNDARIES.md)
for the direct answers to RAMforge issue #19 and responsibility split.
