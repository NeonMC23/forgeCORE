# N1 audit — tensor format and storage geometry

**Evidence basis:** `[SOURCE]` inspection of forgeCORE and pinned native source at
the exact revisions in [`CONTRACTS_AND_SOURCE_MAP.md`](CONTRACTS_AND_SOURCE_MAP.md);
`[TEST]` campaign-run focused CPU unit/contract tests (no model load/hardware);
`[NO-HW]` no hardware validation in this audit.

## 1. What forgeCORE exposes today

### 1.1 `DType` (safe mirror subset)

`crates/forge-core/src/dtype.rs` defines `DType` with discriminants matching a
subset of native `ggml_type` ids: F32(0), F16(1), Q4_0(2), Q4_1(3), Q5_0(6),
Q5_1(7), Q8_0(8), Q8_1(9), Q2_K(10), Q3_K(11), Q4_K(12), Q5_K(13), Q6_K(14),
Q8_K(15), I8(24), I16(25), I32(26), F64(28), BF16(30). `DType::from_ggml` rejects
all other ids with `Error::unsupported("ggml type id <id>")` (`dtype.rs` 43–67).
`DType::is_quantized`, `block_len`, and `type_size` delegate to native
`ggml_is_quantized`/`ggml_blck_size`/`ggml_type_size` (`dtype.rs` 69–92).

`crates/forge-sys/src/lib.rs` `ggml_type` constants and `crates/forge-sys/build.rs`
build-time constant checks contain the same 19-type subset (no MXFP4/NVFP4/IQ/TQ/
I64/Q1_0/Q2_0). `DType` therefore is **not** a complete mirror of upstream
`enum ggml_type` despite the module's "mirror" wording; coverage is explicitly a
subset with documented format limitations (`docs/API_COMPATIBILITY.md` 68–70).

### 1.2 `QuantFormat` and block geometry

`crates/forge-core/src/quant.rs` defines 12 `QuantFormat` variants:
F32, F16, BF16, Q4_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_0, Q5_K, Q6_K, Q8_K
(lines 50–83). `block_spec` (lines 149–212) hardcodes values-per-block and
bytes-per-block; `tensor_bytes` (214–239) and `row_bytes` (241–258) compute
checked byte sizes and require whole-block element counts. `from_dtype`
(110–128) is the safe-DType-to-inspection-geometry bridge; `dtype` (130–146)
maps back.

**Consistency checks (`[SOURCE]`):**

| Format | forgeCORE `block_spec` | Native `ggml-common.h`/`ggml.c` | Consistent? |
|---|---|---|---|
| F32 | 1 value / 4 bytes | `float` / type_size 4 | yes |
| F16 | 1 / 2 | 2 bytes | yes |
| BF16 | 1 / 2 | 2 bytes | yes |
| Q4_0 | 32 / 18 | `2 + 16 = 18` | yes |
| Q8_0 | 32 / 34 | `2 + 32 = 34` | yes |
| Q2_K | 256 / 84 | `2*2 + 16 + 64 = 84` | yes |
| Q3_K | 256 / 110 | `2 + 64 + 32 + 12 = 110` | yes |
| Q4_K | 256 / 144 | `4 + 12 + 128 = 144` | yes |
| Q5_0 | 32 / 22 | `2 + 4 + 16 = 22` | yes (but see `from_dtype` gap) |
| Q5_K | 256 / 176 | `4 + 12 + 128 + 32 = 176` | yes |
| Q6_K | 256 / 210 | `2 + 16 + 192 = 210` | yes |
| Q8_K | 256 / 292 | `4 + 256 + 32 = 292` | yes |
| **MXFP4** | **absent** | **32 / 17** (`block_mxfp4`: 1 E8M0 scale byte + 16 E2M1 nibble bytes) | **not represented** |
| **NVFP4** | **absent** | **64 / 36** (4 E4M3 scale bytes + 32 packed bytes; separate type id 40) | **not represented** |
| Q4_1/Q5_1/Q8_1 | absent from `QuantFormat` | 32/20, 32/24, 32/36 | `DType` maps but geometry/GGUF inspection rejects |
| IQ/TQ/Q1_0/Q2_0/I64 | absent | present in native enum/type_traits | not represented |

`QuantFormat::from_dtype` omission: `QuantFormat::Q5_0` exists with correct
32/22 geometry and `QuantFormat::dtype()` maps `Q5_0 -> DType::Q5_0`, but
`from_dtype` match arms omit `DType::Q5_0` (`quant.rs` 110–128). Consequently
`QuantFormat::from_dtype(DType::Q5_0)` returns an unsupported error and
`gguf::inspect` rejects a GGUF tensor of native type id 6 (Q5_0) with
`dtype Q5_0 is unsupported by the inspection contract`, even though the geometry
table contains Q5_0. `tests/quant_backend_graph.rs` tests `DType::Q5_0` native
facts (32/22), and `quant_contract.rs` tests `block_spec(Q5_0)` on the separate
frozen oracle, but no existing test exercises `QuantFormat::from_dtype(Q5_0)`.
This is a **provider contract inconsistency/limitation** (source-level finding;
not runtime-tested in this audit).

**Frozen oracle duplication:** `crates/forge-core/src/reference/quant.rs` is a
separate frozen scalar oracle with its own `QuantFormat` enum (no F32/Q2_K/Q3_K;
includes Q5_0/F16/BF16) and different `row_bytes` zero handling; `quant_contract.rs`
imports `forge_core::reference::quant`, while the public root exports
`crate::quant` (`lib.rs` 147). Public `quant::tests` (36 tests) and
`quant_contract` (5 tests) both pass `[TEST]`, but consumers should use the root
`forge_core::quant` contract; the oracle is validation-only and must not be
treated as a second public geometry source. This duplication is a maintenance
risk if formats are added later.

### 1.3 `forge_core::gguf` structural inspector

`crates/forge-core/src/gguf.rs` contract (`[SOURCE]`):

- Payload-lazy, pure Rust, never calls native code; reads only header, metadata
  and tensor descriptors; never copies/decodes tensor payloads (lines 1–17,
  251–274, test `bounded_reader_never_reads_tensor_payload`).
- Accepts GGUF versions 2 and 3; rejects v1 and v4+ (lines 9–12, 463–466).
- Metadata supports all GGUF scalar types plus homogeneous non-nested arrays
  (lines 44–169, 400–445); nested arrays rejected; duplicate keys rejected;
  key/string/array/tensor bounds enforced; owned allocation budget 64 MiB.
- Tensor descriptors carry `name`, `dimensions` (on-disk `ne[0]..ne[n]` order),
  `dtype`, `element_count`, relative `offset`, absolute `file_offset`, checked
  `byte_length`; max 4 dimensions, name < 64 bytes, dimensions/element counts
  must fit native `int64_t` (lines 171–210, 520–583).
- Tensor dtype must map through `DType::from_ggml` **and**
  `QuantFormat::from_dtype`; otherwise inspection fails (lines 569–573,
  620–626). It checks first-dimension block divisibility and contiguous padded
  offsets; computes `byte_length` from `block_spec`/`tensor_bytes` (lines
  627–699).
- **MXFP4 GGUF failure:** a tensor with native type id 39 (`GGML_TYPE_MXFP4`)
  fails at `DType::from_ggml(39)` with `gguf error: unsupported tensor dtype id 39`
  (lines 569–573). Because descriptors are parsed as part of `inspect*`, the
  entire inspection returns an error; callers cannot retrieve metadata from a
  GGUF file containing MXFP4 via `forge_core::gguf`. The same occurs for Q5_0
  (via the `from_dtype` omission) and other unmapped/unsupported types.
- Supported inspection formats are therefore F32/F16/BF16/Q4_0/Q8_0/Q2_K/Q3_K/
  Q4_K/Q5_K/Q6_K/Q8_K (11 formats; Q5_0 variant exists but is unreachable from
  `DType` conversion). `tests/gguf_structural_fixtures.rs` pins valid v2/v3/
  zero-tensor/empty-tensor/metadata matrix and invalid fixtures including
  unsupported dtype/geometry; `gguf::tests` pins geometry table and rejection of
  unsupported dtype id 3 (`[TEST]`; 12 unit + 5 structural fixture tests passed).

## 2. Native MXFP4 facts at the pinned revision (`[SOURCE]`)

At upstream `v0.5.0` `7fe450e...` (and the 14-patch public tree):

- `ggml/include/ggml.h` 389–434: `GGML_TYPE_MXFP4 = 39`, `GGML_TYPE_NVFP4 = 40`,
  `GGML_TYPE_Q1_0 = 41`, `GGML_TYPE_Q2_0 = 42`, `GGML_TYPE_COUNT = 43`.
- `ggml/src/ggml-common.h` 214–219:
  `#define QK_MXFP4 32`; `typedef struct { uint8_t e; uint8_t qs[QK_MXFP4/2]; }
  block_mxfp4;` with `static_assert(sizeof(block_mxfp4) == 1 + 16)` -> **17 bytes
  per 32 values**.
- `ggml/src/ggml.c` 752–759: `type_traits[GGML_TYPE_MXFP4]` has `type_name
  "mxfp4"`, `blck_size = 32`, `type_size = sizeof(block_mxfp4)` (17),
  `is_quantized = true`, `to_float`/`from_float_ref` decoders.
  `ggml_blck_size`/`ggml_type_size`/`ggml_row_size`/`ggml_nbytes` use this
  table (1327–1360, 1305–1320).
- `block_nvfp4` is a **separate** type: `QK_NVFP4 = 64`, 4 scale bytes + 32
  packed bytes = **36 bytes** (`ggml-common.h` 221–227). It must not be
  conflated with MXFP4.
- Native source contains MXFP4 references in CPU quant/dequant/dot/repack and
  CUDA dequant/mmq/mmvq/getrows/convert/quantize code (source-level presence
  only). This audit makes **no** runtime/parity/hardware validation claim for
  those kernels.
- **No alternate or versioned MXFP4 block layout** was found in the inspected
  pinned native tree. The only `block_mxfp4` definition/type id is the 17-byte
  layout above. Any future upstream pin change must re-verify this fact; RAMforge
  N1 should record the pinned 17-byte layout and re-check on pin change.
- **Architecture support is separate:** the pinned llama source contains zero
  `nemochonk` references and `LLM_ARCH_*` has no `nemochonk` entry
  (`src/llama-arch.h`). MXFP4 ggml type support does not imply a NemoChonk
  loader/graph/kernels/tokenizer/KV/SSM/indexer implementation; that is N2 scope
  and not authorized by N1 or this audit.

## 3. Provider safe-API capability for MXFP4/expert formats

- `GpuExpertBufferDescriptor.dtype` is `DType` (`gpu/expert.rs` 81–96), and
  `supported_expert_dtype` (194–211) accepts only F32, F16, BF16, Q4_0, Q4_1,
  Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K (not Q8_K, not MXFP4/NVFP4/IQ/TQ).
  `validate_expert_descriptor` computes `slice_bytes = ggml_row_size(type, ne0)
  * ne1` using native block geometry and rejects unsupported dtypes (227–297).
  `DType` cannot represent MXFP4, so CUDA external expert registration cannot be
  used for MXFP4 without a future provider change (and even then execution
  support/validation would be separate).
- `GpuDenseStreaming` accepts contiguous rank-2 **F32 only** (`gpu/streaming.rs`
  127–183).
- `GpuPagedKvLayout` accepts F32/F16/BF16 only for K/V, caller-supplied
  homogeneous geometry, head dims <= 256, `n_head % n_head_kv == 0`
  (`gpu/paged_kv.rs` 115–217).
- CPU host-slab / unified streaming paths (`ExpertTensorInfo.tensor_type: i32`,
  `Context::bind_expert_slices`, `StreamingExecution` host resources) carry raw
  bytes and native layout facts; native `bind_expert_slices`/`stream_register_resource`
  validate routed tensor layout and exact `nb[2]`/`ggml_nbytes` byte size but do
  not map type ids through safe `DType` (`llama-model.cpp` 3839–3990,
  4270–4351). These APIs require a **loaded native model** and cannot be used
  for metadata-only inspection of an unsupported architecture. No MXFP4/NemoChonk
  execution claim follows from source-level raw-byte acceptance.

## 4. Conclusion for N1

1. **ForgeCORE `QuantFormat` block geometry is consistent with native geometry
   for all 12 listed formats** (including Q5_0 32/22), verified against pinned
   native `ggml-common.h`/`ggml.c`.
2. **ForgeCORE does not represent MXFP4** in `DType`, `forge-sys` constants,
   `QuantFormat`, `block_spec`, or `gguf::inspect`; a GGUF containing MXFP4
   cannot be inspected by `forge_core::gguf` at this revision. This is a genuine
   provider contract coverage gap for generalized metadata inspection, but it
   does **not** block RAMforge N1 because RAMforge owns its richer GGUF parser
   and N1 does not require `forge_core::gguf` consumption.
3. **Q5_0 `from_dtype` omission** is a source-level internal inconsistency;
   geometry exists but GGUF inspection rejects Q5_0. It is a provider hygiene
   fix candidate for a separately authorized provider change.
4. **Native MXFP4 type/17-byte geometry exists at the pin**, while native
   `nemochonk` architecture support is absent and forgeCORE safe execution APIs
   exclude MXFP4. RAMforge N1 should use 17 bytes per 32 values in its own
   metadata/accounting and must not infer execution support from the type's
   presence.
5. Proposed future provider work (not authorized/implemented here) is specified
   in [`PROPOSED_FOLLOWUPS.md`](PROPOSED_FOLLOWUPS.md).
