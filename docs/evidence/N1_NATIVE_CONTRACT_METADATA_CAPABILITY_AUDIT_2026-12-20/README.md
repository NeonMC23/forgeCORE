# N1 — NATIVE CONTRACT & METADATA CAPABILITY AUDIT — evidence record (2026-12-20)

**Campaign:** `N1-NATIVE-CONTRACT-METADATA-CAPABILITY-AUDIT` (forgeCORE-only
audit; synchronized counterpart to RAMforge N1
`N1-GENERALIZED-METADATA-ADMISSION-HARDENING`).
**Date:** 2026-12-20.
**Audited revision:** forgeCORE public `main`
`e241cabadf88e10c20b265c0fd4bb6600bfc4b4c` (code/contract baseline
`635cc40de1f7661694439f9933b3e6122aa7c35c`; docs-only above it). Native pin:
upstream `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`; public manifest 14
patches / 29 files including patch 0014; RAMforge pin `55166f9` is 13 patches /
29 files (unchanged).
**Scope:** read-only repository-level audit of forgeCORE's existing native
contracts, tensor format/geometry facts, model metadata interpretation, memory
accounting facts and admission-relevant capabilities, with a factual response to
RAMforge N1 coordination issue #19. No implementation, API/ABI, version, native
patch, pin or provider behavior change; no llama.cpp/ggml or RAMforge edits; no
model loading/inference or hardware-validation claim; no N2 authorization.
**Manual validation:** **NOT TESTED**.

## Status and conclusion

- **N1 audit status:** complete (docs/coordination only).
- **Bottom line:** RAMforge N1 can proceed independently using its own generic
  metadata/geometry/accounting/planning layer and the documented provider/consumer
  boundary; **no forgeCORE change is required for N1**.
- **Genuine provider contract gaps/limitations found (future separate work, not
  N1 blockers):**
  1. forgeCORE `DType`/`forge-sys`/`QuantFormat`/`gguf::inspect` do not represent
     **MXFP4** (native `GGML_TYPE_MXFP4=39`, 32 values / 17 bytes); a GGUF with
     MXFP4 cannot be inspected via `forge_core::gguf` at this revision.
  2. `QuantFormat::from_dtype` omits `DType::Q5_0` despite `QuantFormat::Q5_0`
     existing with correct 32/22 geometry, so Q5_0 GGUF files are also rejected
     by `gguf::inspect`; geometry table otherwise matches native for all 12
     listed formats.
  3. Loaded-model metadata getters `Model::n_head()`/`n_head_kv()` and
     `expert_info().n_expert_used` expose **layer-0 scalar values only**; no
     public per-layer heterogeneous KV/SSM/indexer/hybrid metadata API exists.
  4. `Model::expert_info`/`expert_tensors` provide native layout facts only for
     loaded models, with routed convention **`ne[2] == n_expert`, `ne[3] == 1`,
     `slice_bytes = nb[2]`**, raw `tensor_type: i32`, CPU host-slab bindability;
     no metadata-only expert-axis helper; CUDA external expert validated dtype
     set excludes MXFP4; pinned native tree has zero `nemochonk` architecture
     support.
  5. Memory facts (`size_bytes`, `tensor_storage`, `layer_staging_plan`,
     `memory_breakdown`, `state_size`, mapping/page facts, GPU runtime
     device_memory/stats/streaming observations) are native facts with specific
     caveats; they are **not** model-level estimates, budgets or admission
     policy. CPU virtual device memory is a creation-time `sysconf` snapshot;
     CUDA `device_memory` refreshes via `cuMemGetInfo`; `BufferMemory` is grouped
     by backend buffer type and is not a process-wide GPU measurement.
  6. Capability taxonomy: forgeCORE has evidence classes/capability bits/typed
     unsupported errors, not a RAMforge-style five-level consumer taxonomy.
- **No native implementation is justified or authorized by N1.** Proposed
  follow-ups (P1 additive MXFP4 safe geometry/Q5_0 bridge; P2 docs clarity; P3
  optional metadata facts; P4 separate N2 native execution) are recorded in
  [`PROPOSED_FOLLOWUPS.md`](PROPOSED_FOLLOWUPS.md); none is implemented here.
- **Hardware/model validation:** none performed; manual validation **NOT TESTED**.

## Deliverables

| Document | Content |
|---|---|
| [`CONTRACTS_AND_SOURCE_MAP.md`](CONTRACTS_AND_SOURCE_MAP.md) | Exact forgeCORE/native contracts, files, line anchors, patches and docs inspected; evidence labels; RAMforge N1 inputs |
| [`TENSOR_FORMAT_GEOMETRY_AUDIT.md`](TENSOR_FORMAT_GEOMETRY_AUDIT.md) | `DType`/`QuantFormat`/`gguf::inspect` coverage, native block geometry comparison, MXFP4 32/17 facts, Q5_0 omission, native vs safe-API capability |
| [`METADATA_AND_EXPERT_LAYOUT_AUDIT.md`](METADATA_AND_EXPERT_LAYOUT_AUDIT.md) | GGUF ownership split, loaded-model metadata surface, layer-0 scalar caveats, per-layer array limits, routed expert `ne[2]`/`ne[3]` convention, N0/NemoChonk axis alignment |
| [`MEMORY_ACCOUNTING_AND_ADMISSION_AUDIT.md`](MEMORY_ACCOUNTING_AND_ADMISSION_AUDIT.md) | Native model/context/tensor/mapping/GPU/streaming memory facts, caveats, what is outside forgeCORE responsibility, facts vs estimates/admission |
| [`RAMFORGE_N1_COORDINATION_AND_BOUNDARIES.md`](RAMFORGE_N1_COORDINATION_AND_BOUNDARIES.md) | Direct factual answers to RAMforge #19 Q1–Q4, responsibility separation, cross-repository assumptions/mismatches, coordination record |
| [`PROPOSED_FOLLOWUPS.md`](PROPOSED_FOLLOWUPS.md) | P1–P4 proposals with behavior/rationale/affected contract/validation implications; explicitly not authorized/implemented |
| [`VALIDATION_AND_GIT_STATE.md`](VALIDATION_AND_GIT_STATE.md) | Source/test/hardware evidence classes, campaign-run test results, Git state, preservation, Hub synchronization |
| [`results/N1_FINAL_REPORT.md`](results/N1_FINAL_REPORT.md) | Final audit report and conclusion |

Validation logs are under [`logs/`](logs/).

## Validation summary (campaign-run)

- Focused CPU unit/contract tests: **60 passed, 0 failed** — `quant::tests`
  36/36, `dtype::tests` 2/2, `gguf::tests` 12/12, `quant_contract` 5/5,
  `gguf_structural_fixtures` 5/5. No model loading or hardware execution.
- Documentation links: **544 relative links in 102 files, 0 missing**; diff-scope
  check confirms only `docs/` paths changed. Details/logs in
  [`VALIDATION_AND_GIT_STATE.md`](VALIDATION_AND_GIT_STATE.md) and `logs/`.
- No hardware validation was performed; existing RTX/real-model evidence is
  historical and not presented as N1 validation.

## Coordination

- forgeCORE tracking issue #8 (Project item `PVTI_lAHOBCifs84BwXpczhTQlw4`).
- RAMforge N1 tracking issue #18 (item `PVTI_lAHOBCifs84BwXpczhTQl9w`),
  coordination issue #19 (item `PVTI_lAHOBCifs84BwXpczhTQl-w`), shared campaign
  item `PVTI_lAHOBCifs84BwXpczhTQmEs`. RAMforge implementation/repository were
  not modified; #19 receives factual acknowledgment/answers.
- Hub README updated with N1 audit status, findings and handoff; exact final
  commit/readback recorded in issue #8 final report and Hub readback.
- Distinct from Stage 0 provider-baseline adoption (complete, adoption not
  complete) and from N2 native implementation (not authorized).
