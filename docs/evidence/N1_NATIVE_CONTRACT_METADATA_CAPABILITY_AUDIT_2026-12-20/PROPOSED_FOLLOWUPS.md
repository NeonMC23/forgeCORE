# Proposed provider/native follow-ups (not authorized, not implemented)

**Campaign:** `N1-NATIVE-CONTRACT-METADATA-CAPABILITY-AUDIT` (audit-only, 2026-12-20).
**Status:** proposals for separately authorized future work. Nothing below was
implemented; no source/API/ABI/native patch/pin changed; N1 does not authorize N2,
pin adoption, native rebuild or model loading. Manual validation **NOT TESTED**.

## P1 — Additive safe geometry support for MXFP4 (and fix Q5_0 bridge)

**Observed gap (`[SOURCE]`):** Native pinned tree defines `GGML_TYPE_MXFP4=39`
with `block_mxfp4` = 17 bytes/32 values, but forgeCORE `DType`, `forge-sys`
`ggml_type` constants/build checks, `QuantFormat`/`block_spec`, and
`gguf::inspect` do not represent it; any GGUF containing MXFP4 is rejected at
descriptor parse. Separately, `QuantFormat::from_dtype` omits `DType::Q5_0`
even though `QuantFormat::Q5_0` and 32/22 geometry exist, so Q5_0 GGUF files are
also rejected.

**Proposed behavior (future):**

1. Add `MXFP4` to `forge-sys::ggml_type` constants and `forge-sys/build.rs`
   build-time constant assertions (native id 39 already declared in pinned
   headers; no native patch needed for geometry).
2. Add `DType::MXFP4 = 39`, `from_ggml(39)`/`name()`, native `is_quantized`/
   `block_len`/`type_size` behavior (native already returns 32/17).
3. Add `QuantFormat::MXFP4` with `block_spec = { values_per_block: 32,
   bytes_per_block: 17 }`, `name()`, `dtype()`, and `from_dtype(DType::MXFP4)`.
4. Map `DType::Q5_0` in `QuantFormat::from_dtype` to existing `Q5_0` (32/22) so
   the geometry table and GGUF inspection contract agree.
5. Add synthetic tests (no model load): `DType` id/block/type assertions against
   native functions; `QuantFormat` geometry/`row_bytes`/`tensor_bytes` for
   MXFP4 and Q5_0; GGUF structural fixtures with MXFP4 tensors (valid 17-byte
   payload, divisibility by 32, padded offsets, invalid block/range rejection);
   update `docs/API_COMPATIBILITY.md` format coverage note.
6. Optionally make `gguf::inspect` reject unsupported dtype with an error that
   names the native type id/name where available (e.g. "unsupported tensor dtype
   id 39 (MXFP4)") without claiming support.

**Rationale:** Provides truthful physical geometry for provider-level GGUF
structural inspection/planning and removes the Q5_0 internal inconsistency,
without implementing model-level interpretation or NemoChonk execution. It is a
pre-1.0 additive Rust API extension (existing API/layout/contract versions
unchanged) and does not require a native patch because native ggml already
defines the type/block geometry at the pin. It does not change RAMforge N1
requirements (RAMforge still owns its parser/accounting/policy).

**Affected contract:** `forge-sys` `ggml_type`/build probe constants; `forge-core`
`DType`, `QuantFormat`, `block_spec`, `tensor_bytes`/`row_bytes`, `gguf::inspect`
(additive variants/arms); docs/tests. Existing `#[repr(i32)]` discriminant
addition is additive for pre-1.0, but exhaustive matches in consumers would need
new arms—release note required.

**Validation implications:** CPU unit/contract/structural-fixture tests only;
native manifest/pin unchanged (no new patch); no hardware/CUDA/model-loading
claim; verify `DType::block_len/type_size/is_quantized` agree with native
`ggml_*` for id 39/6; verify fixture payload/range checks; confirm existing
format tests and docs links; manual validation NOT TESTED.

**Explicit non-goals:** No `nemochonk` architecture loader/graph/tokenizer/KV/
SSM/indexer, no MXFP4 CUDA/CPU execution/parity claim, no dynamic expert MXFP4
support, no pin adoption. Those belong to N2/separate authorization.

## P2 — Provider documentation clarity for scalar/layer-0 and memory-fact semantics

**Observed ambiguity (`[SOURCE]`):** `Model::n_head()`/`n_head_kv()` and
`expert_info().n_expert_used` are layer-0 scalar getters; docs do not currently
warn about heterogeneous per-layer arrays. `Model::size_bytes`/`tensor_storage`/
`layer_staging_plan`/`memory_breakdown` have precise native meanings and caveats
in source comments, but consumer-facing docs could state them more explicitly
(payload sum vs file/allocation; buffer-type grouping; CPU virtual device
snapshot; `state_size` serialization only). `QuantFormat::from_dtype` docs and
Q5_0 comment could be corrected with P1.

**Proposed behavior (future docs-only or additive docs):** Clarify in
`docs/API_COMPATIBILITY.md`/`docs/NATIVE.md` (and doc comments) that
`n_head`/`n_head_kv`/`n_expert_used` return layer-0 values, that per-layer/
heterogeneous metadata interpretation is RAMforge-owned, and that memory facts
are native snapshots with the caveats above. Optionally add an additive per-layer
metadata getter only if a concrete future provider need is demonstrated and
authorized; do not move model-level policy/parser into forgeCORE.

**Rationale:** Prevents consumer misinterpretation without changing behavior.
No native patch/pin change.

**Validation implications:** docs link check; no runtime change; if an additive
getter is later proposed, synthetic/heterogeneous fixture tests and contract
version/additive policy review are required.

## P3 — Optional metadata-only expert/type facts for loaded-model/provider inspection

**Observed limitation (`[SOURCE]`):** `ExpertTensorInfo` provides native layout
facts (`ne[2]` expert axis, `nb[2]` slice bytes, raw `tensor_type`) only for a
loaded model; metadata-only GGUF inspection has no expert-axis interpretation
and currently rejects MXFP4. `TensorStorageInfo.type_name` is a string; no raw
type id/block geometry is attached.

**Proposal (optional, only if future provider/consumer need is justified):**
After P1 (if authorized), document the `ne[2]`/`ne[3]==1` convention in
consumer docs; if provider-level metadata inspection is needed, consider an
additive helper that exposes raw type id + checked `block_spec` geometry for a
descriptor/dtype (fact only, no model/architecture policy). Do not add
architecture-specific expert/topology logic to forgeCORE; RAMforge N1/N2 planning
should own model-level interpretation. No implementation is justified by N1
itself.

**Validation implications:** CPU unit/fixture tests; no native patch/pin change;
no hardware/model-loading claim.

## P4 — N2 native architecture/execution work (separate authorization; not proposed for implementation by N1)

**Observed gap (`[SOURCE]`):** Pinned native llama source has zero `nemochonk`
references/no `LLM_ARCH_NEMOCHONK`; native ggml has MXFP4 type/CPU+CUDA source
paths but no provider safe MXFP4 execution path; forgeCORE CUDA expert validated
dtype set excludes MXFP4; tokenizer/KV/SSM/indexer/hybrid semantics are absent.
N0/N2 characterize this as provider/native blocker.

**Proposal:** Any `nemochonk` architecture/hybrid graph/MXFP4 routed
compute/tokenizer/KV/SSM/indexer support, native patch series update, pin
adoption, hardware validation and RAMforge integration requires a **separate
explicitly authorized N2 milestone** with its own native contract, manifest/pin
decision, validation matrix and adoption handoff. N1 and this audit do not
authorize it, do not implement it, and make no compatibility/execution claim.

## Summary

| Proposal | Needed for RAMforge N1? | Native patch/pin change? | Authorization status |
|---|---|---|---|
| P1 MXFP4 safe geometry + Q5_0 bridge | No (N1 uses own parser/table) | No native patch; additive Rust API/tests | Proposed only; not authorized |
| P2 Docs clarity (layer-0/memory facts) | Helpful, not blocking | No | Proposed docs-only follow-up |
| P3 Optional metadata-only expert/type facts | No | No | Optional; not justified for N1 |
| P4 N2 NemoChonk/native execution | No (N1 is metadata-only; N3 blocked by N1+N2) | Yes (native architecture/execution; separate milestone) | Not authorized; separate N2 |
