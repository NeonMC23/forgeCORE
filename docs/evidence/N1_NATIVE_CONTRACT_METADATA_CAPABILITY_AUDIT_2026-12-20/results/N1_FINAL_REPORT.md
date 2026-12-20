# N1 final report — NATIVE CONTRACT & METADATA CAPABILITY AUDIT

**Campaign:** `N1-NATIVE-CONTRACT-METADATA-CAPABILITY-AUDIT` (forgeCORE-only
audit, synchronized counterpart to RAMforge N1
`N1-GENERALIZED-METADATA-ADMISSION-HARDENING`).
**Date:** 2026-12-20.
**Audited revision:** forgeCORE public `main`
`e241cabadf88e10c20b265c0fd4bb6600bfc4b4c` (code/contract baseline
`635cc40de1f7661694439f9933b3e6122aa7c35c`; docs-only above it); native pin
`v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`; public manifest 14 patches /
29 files (patch 0014); RAMforge pin `55166f9` 13 patches / 29 files unchanged.
**Status:** complete (audit/docs/coordination only).
**Manual validation:** **NOT TESTED**.

## 1. Executive conclusion

**RAMforge N1 can use the current forgeCORE provider boundary to make informed
architectural decisions and can proceed with its own generic metadata/geometry/
accounting/admission hardening without any forgeCORE change.** No provider
implementation, API/ABI, native patch, pin or behavior change is required or
authorized by N1.

The audit found **genuine provider contract limitations** that are important for
the shared campaign and any future provider work, but none is an N1 blocker
because RAMforge owns model-level metadata interpretation, planning, budgets and
admission (and currently uses its own richer GGUF parser):

1. **MXFP4 is absent from forgeCORE safe geometry/inspection.** Native ggml at
   the pin defines `GGML_TYPE_MXFP4 = 39`, `QK_MXFP4 = 32`, `block_mxfp4` = 17
   bytes (1 E8M0 scale + 16 packed bytes), and `type_traits` 32/17 with
   `is_quantized=true`. forgeCORE `DType`, `forge-sys` constants, `QuantFormat`
   and `gguf::inspect` do not represent it; `gguf::inspect` rejects an
   MXFP4-containing GGUF at `DType::from_ggml(39)` (`unsupported tensor dtype id
   39`). Native also has a separate NVFP4 type (id 40, 64 values/36 bytes), not
   MXFP4. No alternate/versioned MXFP4 layout was found at the pinned revision.
2. **Q5_0 geometry exists but `from_dtype` omits it.** `QuantFormat::Q5_0` and
   `block_spec` 32/22 match native, and `dtype()` maps back, but
   `QuantFormat::from_dtype` lacks `DType::Q5_0`; `gguf::inspect` therefore
   rejects Q5_0 GGUF tensors. All 12 `QuantFormat` block geometries otherwise
   match pinned native geometry.
3. **Per-layer metadata is not exposed through loaded-model getters.**
   `Model::n_head()`/`n_head_kv()` and `Model::expert_info().n_expert_used` use
   native defaults `il=0` (layer 0 only); no public per-layer heterogeneous KV/
   SSM/indexer/hybrid geometry/state API exists. `forge_core::gguf::inspect`
   exposes typed metadata/homogeneous arrays for v2/v3 but fails on MXFP4 (and
   Q5_0), so it cannot serve as N1's NemoChonk metadata source.
4. **Expert layout convention is `ne[2]`.** Native/provider routed layout checks
   `ne[2] == n_expert`, `ne[3] == 1`, contiguous, `ggml_nbytes == nb[2]*ne[2]`;
   `slice_bytes = nb[2]`; `ExpertTensorInfo` exposes raw `tensor_type: i32`, `ne`,
   `nb`, `slice_bytes`, `tensor_bytes`, `bindable` (CPU host-slab only) for
   **loaded** models. No metadata-only expert-axis helper exists; native loader
   has zero `nemochonk` architecture support; CUDA external expert validated
   dtype set excludes MXFP4. N0's NemoChonk routed tensors
   (`[4096,768,512,1]` / `[768,4096,512,1]`) match `ne[2]` expert axis, while
   RAMforge's N0 `moe catalog` checked the last dimension.
5. **Memory facts are native snapshots, not admission policy.** `Model::size_bytes`
   is sum `ggml_nbytes` over loaded GGUF tensor descriptors (not file size/padding/
   allocation/residency); `Model::n_params` is sum `ggml_nelements`;
   `tensor_storage`/`layer_staging_plan` give per-tensor/per-layer payload bytes
   and buffer grouping; `memory_breakdown` gives model/context/compute totals
   grouped by backend buffer type (disjoint within entry, not a unique physical
   ledger/process-wide GPU measurement); `state_size` is serialization size only;
   CPU virtual device total/free is a creation-time `sysconf` snapshot; CUDA
   `device_memory` refreshes via `cuMemGetInfo`; `GpuRuntimeStats` covers only
   provider runtime allocations. RAMforge owns estimates, budgets, reservations,
   admission and policy (`ModelOptions` docs explicitly say so).
6. **Capability taxonomy:** forgeCORE has evidence classes in audit/design docs,
   capability bits/resource contracts/typed unsupported errors/non-claims, but no
   RAMforge-style five-level consumer taxonomy; RAMforge should keep its taxonomy
   local and align provider wording as implemented/tested/hardware-validated vs
   unsupported/untested/non-claim.

## 2. Exact contracts and implementation paths inspected

Detailed source anchors are in [`CONTRACTS_AND_SOURCE_MAP.md`](../CONTRACTS_AND_SOURCE_MAP.md).
Key paths:

- **forgeCORE public contracts:** `crates/forge-core/src/gguf.rs`,
  `dtype.rs`, `quant.rs`, `reference/quant.rs`, `model.rs`, `expert.rs`,
  `context.rs`, `context/expert.rs`, `context/streaming.rs`,
  `context/paged_kv.rs`, `context/gpu_paged_kv.rs`, `paged_kv.rs`,
  `gpu.rs`, `gpu/expert.rs`, `gpu/expert_demand.rs`, `gpu/streaming.rs`,
  `gpu/paged_kv.rs`, `streaming.rs`, `native_streaming.rs`, `lib.rs`;
  `crates/forge-sys/src/lib.rs`, `build.rs`;
  `crates/forge-staging/native/gpu_runtime.cpp`.
- **Native pinned tree (read-only, clean 14-patch replay at
  `/var/tmp/forge-toolchain/stage0-audit-2026-12-20/src`):**
  `ggml/include/ggml.h`, `ggml/src/ggml-common.h`, `ggml/src/ggml.c`,
  ggml CPU/CUDA MXFP4 source references, `src/llama-model.cpp`,
  `src/llama-model-loader.cpp`, `src/llama-hparams.cpp`, `src/llama-hparams.h`,
  `src/llama-context.cpp`, `src/llama-ext.h`, `include/llama.h`,
  `src/llama-arch.h`, plus patches 0003/0005/0010/0013.
- **Docs inspected:** `docs/GGUF_OWNERSHIP.md`, `docs/API_COMPATIBILITY.md`,
  `docs/PROJECT_STATE.md`, `docs/NATIVE.md`, `docs/PIVOT.md`,
  `docs/RAMFORGE_STREAMING_EXECUTION_CONTRACT.md`,
  `docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md`,
  `docs/RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md`, Stage 0 audit evidence.
- **RAMforge inputs read-only:** issues #18/#19, N0 report at public `0b9f38f`,
  shared N1 item; no RAMforge edits.

## 3. Confirmed guarantees and limitations

| Area | Confirmed guarantee / fact | Confirmed limitation |
|---|---|---|
| Tensor format geometry | 12 `QuantFormat` block specs match pinned native geometry (F32/F16/BF16/Q4_0/Q8_0/Q2_K/Q3_K/Q4_K/Q5_0/Q5_K/Q6_K/Q8_K); checked `tensor_bytes`/`row_bytes` enforce block divisibility; native MXFP4 geometry 32/17 | `DType`/forge-sys/QuantFormat/gguf::inspect lack MXFP4, NVFP4, IQ/TQ/Q1_0/Q2_0/I64 and several DType-mapped formats (Q4_1/Q5_1/Q8_1/I8/I16/I32/F64); `from_dtype` omits Q5_0; `reference::quant` duplicate oracle differs |
| GGUF structural inspection | Payload-lazy pure-Rust v2/v3 parser; typed metadata incl. homogeneous arrays; checked dimensions/names/offsets/alignment/ranges/byte lengths; no payload read; rejects invalid/truncated/unsupported | Rejects v1/v4+; nested arrays rejected; rejects any file with unsupported tensor dtype (including MXFP4/Q5_0) before returning metadata; no native metadata/architecture semantics; no tokenizer/model interpretation |
| Loaded model metadata | Fixed getters for n_params/vocab/description/size/context/embd/layer/head/head_kv/effective placement; native residency/mapping facts; internal meta lookup for `general.architecture` | No public generic metadata map/key enumeration; no structured architecture getter; `n_head`/`n_head_kv`/`n_expert_used` are layer-0 scalar only; no per-layer arrays/explicit K/V dims/SSM/indexer/hybrid state facts; model load requires native-supported architecture (no `nemochonk`) |
| Expert layout | Native convention `ne[2]==n_expert`, `ne[3]==1`, contiguous, `ggml_nbytes==nb[2]*ne[2]`; `ExpertTensorInfo` exposes name/layer/kind/raw type/n_expert/ne/nb/slice_bytes/tensor_bytes/host/repacked/contiguous/bindable; `slice_bytes=nb[2]` routed, `tensor_bytes` shared; CPU host-slab bindability checks | Requires loaded model; no metadata-only expert-axis helper; raw `tensor_type` not safe DType/block geometry; CUDA expert requires safe DType and excludes MXFP4; CPU raw-byte paths require loaded model and native layout validation; no `nemochonk` support |
| Memory accounting facts | `n_params` sum elements; `size_bytes` sum `ggml_nbytes`; `tensor_storage` per-tensor payload/buffer facts; `memory_breakdown` model/context/compute by buffer type; mapping/page facts; GPU device_memory/stats/buffer facts; streaming observations/upload reports; paged layout/state | None is an estimate/budget/admission policy; `size_bytes` not file/allocation/residency; `tensor_bytes` not allocation; `buffer_bytes` repeated per shared buffer; `BufferMemory` not process-wide and don't sum across buffer types blindly; `state_size` serialization only; CPU virtual device memory creation snapshot; runtime stats provider-only; no per-layer/hybrid state geometry; paged layout caller-supplied homogeneous F32/F16/BF16 only |
| Capability/validation taxonomy | Evidence classes in audit docs; capability bits/resource contracts; typed `Unsupported` errors; explicit documented non-claims | No public five-level consumer taxonomy; no runtime metadata/planning preflight; must not conflate native type presence with execution/validation |

## 4. Direct answers to RAMforge issue #19

Full answers with source anchors are in
[`RAMFORGE_N1_COORDINATION_AND_BOUNDARIES.md`](../RAMFORGE_N1_COORDINATION_AND_BOUNDARIES.md):

1. **MXFP4 variants:** one pinned layout (`GGML_TYPE_MXFP4=39`, `QK_MXFP4=32`,
   `block_mxfp4` = 17 bytes); NVFP4 is a separate 64/36 type; no alternate
   MXFP4 layout found at the pin; forgeCORE safe geometry lacks MXFP4; RAMforge
   N1's 17-byte table is correct for the pin; no provider change requested.
2. **Expert axis:** `ne[2]` (third dimension) with trailing `ne[3]==1`, not last
   dimension; `slice_bytes=nb[2]`; provider exposes these via loaded-model
   `ExpertTensorInfo`; metadata-only RAMforge must implement axis handling itself
   using this convention and fail explicitly for other layouts; no provider API
   change requested.
3. **Per-layer KV/non-KV state:** native internally has arrays, but forgeCORE
   public getters return layer-0 scalars only; no per-layer/SSM/indexer/hybrid
   metadata API; `gguf::inspect` exposes arrays only for supported v2/v3 files
   and rejects MXFP4; paged layouts are caller-supplied homogeneous F32/F16/BF16;
   pinned native has no `nemochonk` architecture; RAMforge must parse arrays/
   explicit dims/state metadata and represent unknown/unsupported explicitly; no
   provider change requested.
4. **Capability taxonomy:** no equivalent public five-level taxonomy; provider
   evidence classes/capability bits/typed unsupported errors/non-claims exist;
   align provider wording with implemented/tested/hardware-validated vs
   unsupported/untested; RAMforge keeps its consumer taxonomy/preflight.

## 5. Responsibilities and cross-repository alignment

- **RAMforge owns:** model-level metadata/tokenizer/topology/per-layer arrays/
  explicit KV dims/non-KV state interpretation; generic format geometry/byte
  accounting including MXFP4; estimates/budgets/reservations/planning/admission/
  cache/offload policy; capability taxonomy/preflight; N1 implementation/tests/
  docs/report.
- **forgeCORE owns:** native provider primitives/allocations/identities/leases/
  retention/synchronization/completion/safety; supported subset format geometry
  and payload-lazy GGUF structural inspection; native model/context allocation/
  tensor storage/memory breakdown/mapping/GPU/streaming facts for supported
  loaded models; explicit typed errors/non-claims; native patch/pin integrity.
- **Do not move model-level policy into forgeCORE.** The provider boundary is
  intentional (`ModelOptions` docs; `GGUF_OWNERSHIP.md`; provider/consumer
  design contract). N1's generic improvements belong in RAMforge.
- **Cross-repo assumptions to align:** MXFP4 not covered by forgeCORE safe
  geometry/GGUF inspector; expert axis `ne[2]` vs last-dimension bug; layer-0
  scalar getters vs per-layer arrays; native type presence ≠ architecture/
  execution support; provider memory facts ≠ estimates/admission; pin mismatch
  (`55166f9` 13/29 vs public `e241cab`/`635cc40` 14/29 patch 0014) unchanged by
  N1; Q5_0 `from_dtype`/oracle duplication hygiene.

## 6. Proposed follow-ups (not implemented, not authorized)

Details/rationale/affected contract/validation implications in
[`PROPOSED_FOLLOWUPS.md`](../PROPOSED_FOLLOWUPS.md):

- **P1 (optional future provider geometry):** add MXFP4 to `forge-sys`/`DType`/
  `QuantFormat`/`block_spec`/`gguf::inspect` and fix `from_dtype(DType::Q5_0)`;
  synthetic CPU/fixture tests; no native patch needed for geometry (native already
  defines id 39/17 bytes); no NemoChonk execution claim. Not required for N1.
- **P2 (docs clarity):** document layer-0 scalar semantics and memory-fact
  caveats in consumer-facing docs; optional additive per-layer facts only if a
  concrete future need is authorized.
- **P3 (optional):** metadata-only type/block-geometry facts or raw type id in
  tensor storage; only if justified, no architecture policy in forgeCORE.
- **P4 (separate N2, not authorized):** native `nemochonk` architecture/hybrid
  graph/MXFP4 routed compute/tokenizer/KV/SSM/indexer support, native patch/pin
  update, validation/adoption; N1 does not authorize it.

## 7. Validation evidence and limitations

- **`[SOURCE]`:** exact contracts/paths/lines documented; source-level findings
  include MXFP4/Q5_0 coverage gaps, layer-0 scalar getters, expert layout
  convention, memory-fact semantics and native MXFP4-vs-architecture support.
- **`[TEST]`:** campaign-run focused CPU unit/contract tests **60 passed, 0
  failed** (`quant::tests` 36, `dtype::tests` 2, `gguf::tests` 12,
  `quant_contract` 5, `gguf_structural_fixtures` 5); no model loading or
  hardware execution; logs under `logs/`.
- **`[NO-HW]`:** no hardware validation in this audit; no CUDA/RTX execution, no
  model load/inference, no manual validation. Historical RTX/real-model evidence
  from earlier campaigns is not N1 validation.
- **Manual validation:** **NOT TESTED**.

## 8. Git state, preservation and Hub/issue synchronization

- **Campaign worktree/branch:** `/tmp/opencode/forgeCORE-n1-native-contract-audit`
  on `campaign/n1-native-contract-metadata-capability-audit`, started from public
  `main` `e241cabadf88e10c20b265c0fd4bb6600bfc4b4c`.
- **Changes:** docs-only audit evidence under
  `docs/evidence/N1_NATIVE_CONTRACT_METADATA_CAPABILITY_AUDIT_2026-12-20/` plus
  minimal `docs/README.md` evidence index row; coherent docs-only commit
  fast-forward from `e241cab`; exact final HEAD recorded in Hub/issue #8 final
  comment/readback. No `crates/`, `patches/`, `scripts/`, `Cargo.*`, build,
  tests/fixtures or native changes; implementation remained unchanged.
- **Preserved state:** original local forgeCORE `main`
  `33765e3244c8e33b4dc66cebc79a583768666c19` + dirty
  `docs/roadmap/R13_R17_NATIVE_EXECUTION_ROADMAP.md`; all prior worktrees/branches
  (`forgeCORE-async-pipeline-design` `ed24ac2`,
  `forgeCORE-engineering-stabilization` `635cc40`,
  `forgeCORE-night-cuda-demand-streaming` `55166f9`,
  `forgeCORE-night-dynamic-expert` `98dfd56`,
  `forgeCORE-real-moe-cuda-validation` `6bf5e93`, `forgeCORE-r15-prep` `c114752`,
  `forgeCORE-stage0-provider-adoption` `e241cab`); native toolchain trees
  inspected read-only; no RAMforge files/issues/Project fields/implementation
  modified; RAMforge pin `55166f9` unchanged; no model path accessed.
- **Coordination:** forgeCORE issue #8
  https://github.com/NeonMC23/forgeCORE/issues/8, Project item
  `PVTI_lAHOBCifs84BwXpczhTQlw4`; factual response posted to RAMforge #19 (no
  RAMforge implementation change); Hub README updated with N1 audit status/
  findings/handoff and readback; shared N1 campaign item
  `PVTI_lAHOBCifs84BwXpczhTQmEs`/RAMforge items remain owned by their
  conversations. N1 is distinct from Stage 0 provider-baseline adoption
  (complete, adoption not complete) and does not authorize N2/native/pin/
  async/pipeline/model-loading work.

## 9. Final conclusion

- **RAMforge N1:** can proceed independently; current provider boundary is
  sufficient for informed architectural decisions; no forgeCORE change required.
- **Provider gaps:** MXFP4/Q5_0 safe geometry/inspection, layer-0 scalar
  metadata caveats, metadata-only expert/hybrid-state facts, memory-fact
  semantics/caveats are documented; proposed P1–P4 are future separately
  authorized work only.
- **Implementation unchanged; no N2 authorization; manual validation NOT TESTED.**
