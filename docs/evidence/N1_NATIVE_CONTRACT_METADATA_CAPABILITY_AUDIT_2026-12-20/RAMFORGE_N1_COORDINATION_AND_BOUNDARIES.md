# RAMforge N1 coordination, direct answers and responsibility boundary

**Campaign:** `N1-NATIVE-CONTRACT-METADATA-CAPABILITY-AUDIT` (forgeCORE-only audit,
2026-12-20).
**RAMforge counterpart:** issue #18
(`N1 — GENERALIZED METADATA & ADMISSION HARDENING`, Project item
`PVTI_lAHOBCifs84BwXpczhTQl9w`) and coordination issue #19
(`[Coordination → forgeCORE] N1 generalized metadata & admission hardening —
cross-repository questions`, Project item `PVTI_lAHOBCifs84BwXpczhTQl-w`), under
shared campaign item `PVTI_lAHOBCifs84BwXpczhTQmEs`.
**Scope:** acknowledgment/factual answers only. RAMforge N1 implementation, tests,
docs and final report remain RAMforge-owned. No forgeCORE change is requested or
authorized by RAMforge N1; no RAMforge files/implementation were changed by this
audit. Manual validation: **NOT TESTED**.

## 1. Direct answers to RAMforge issue #19

### Q1 — MXFP4 geometry variants

At the pinned native revision `v0.5.0`
`7fe450e19305b828c199d602c23a8337aaa1f03b` (and the forgeCORE public 14-patch
tree), there is **one** MXFP4 type/layout in the inspected native source:

- `GGML_TYPE_MXFP4 = 39` (`ggml/include/ggml.h` 389–434).
- `QK_MXFP4 = 32`; `block_mxfp4` is `{ uint8_t e; uint8_t qs[QK_MXFP4/2]; }`,
  with `static_assert` 1 scale byte + 16 data bytes = **17 bytes per 32 values**
  (`ggml/src/ggml-common.h` 214–219).
- `type_traits[GGML_TYPE_MXFP4]`: `blck_size = 32`, `type_size = 17`,
  `is_quantized = true` (`ggml/src/ggml.c` 752–759); `ggml_blck_size`/
  `ggml_type_size`/`ggml_row_size`/`ggml_nbytes` use that table (1327–1360,
  1305–1320).
- No alternate/versioned MXFP4 block layout was found in the pinned tree. Native
  also defines a **separate** NVFP4 type (`GGML_TYPE_NVFP4 = 40`, 64 values per
  block, 4 E4M3 scale bytes + 32 packed bytes = 36 bytes; `ggml-common.h`
  221–227) — do not conflate it with MXFP4. Any future pin change must re-verify
  this source fact.
- **forgeCORE safe API caveat:** `DType`/`forge-sys`/`QuantFormat`/`gguf::inspect`
  do not currently represent MXFP4 (id 39); `forge_core::gguf::inspect` rejects
  an MXFP4 tensor at `DType::from_ggml(39)` with `unsupported tensor dtype id 39`.
  RAMforge N1's own 17-byte table aligns with the native pin and is the correct
  source for N1 metadata-only accounting. No provider change is requested.

### Q2 — MoE expert tensor layout / expert-axis facts

Provider/native convention (patches 0003/0005/0010/0013; applied source
`llama-model.cpp` 3626–3788, 3839–3990, 4190–4351):

- Routed expert tensors are loaded model 3D weight tensors with
  **`ne[2] == n_expert`** and **`ne[3] == 1`**, contiguous, not repacked, with
  `ggml_nbytes(tensor) == nb[2] * ne[2]`. The expert axis is **`ne[2]`** (the
  third dimension in GGUF `ne[0..3]` order, i.e. `dimensions[2]`), **not** the
  last/outermost `ne[3]`. `slice_bytes = nb[2]` for routed tensors; shared expert
  tensors have `n_expert = 1`, `slice_bytes = tensor_bytes`, and are not
  host-slab bindable.
- Public facts: `Model::expert_info()` (`is_moe`, `n_expert`, `n_expert_used`,
  `n_layer`, routed/shared counts, binding generation, contract version) and
  `Model::expert_tensors()` (`name`, `layer`, `kind`, raw `tensor_type: i32`,
  `n_expert`, `ne[4]`, `nb[4]`, `slice_bytes`, `tensor_bytes`, `host_buffer`,
  `repacked`, `contiguous`, `bindable`). `bindable` requires routed + host buffer
  + original contiguous layout + `ne[2]`/`ne[3]` checks + CPU model execution
  (`effective_gpu_layers == 0`).
- Limits: `Model::expert_info`/`expert_tensors` require a **loaded native
  model** and only classify tensors recognized in loaded model layers; the pinned
  native loader has no `nemochonk` architecture, so these APIs cannot provide
  metadata for NemoChonk/N1 planning. `forge_core::gguf::inspect` returns raw
  on-disk `dimensions` in `ne` order but no expert-axis helper, and rejects
  MXFP4 files. CUDA external expert streaming (`GpuExpertBufferDescriptor`)
  requires safe `DType` and its validated dtype set excludes MXFP4; CPU host-slab
  and unified streaming paths accept raw bytes after native layout/size
  validation, still requiring a loaded model.
- N0's `[4096, 768, 512, 1]` and `[768, 4096, 512, 1]` routed-expert tensors have
  `ne[2] = 512` experts and trailing `ne[3] = 1`, matching the native/provider
  convention. RAMforge's `moe catalog` N0 defect checked `dimensions.last()`;
  RAMforge N1 should use `ne[2]`/explicit trailing-`1` validation and fail with a
  precise unsupported-layout diagnostic for other encodings, not assume the last
  dimension is the expert count. No provider API change is requested by N1.

### Q3 — Per-layer heterogeneous KV and non-KV state metadata

- Native llama internally stores per-layer hparams arrays (`n_head_arr`,
  `n_head_kv_arr`, `n_ff_arr`, `n_expert_used_arr`; `llama-hparams.h` 79–114,
  402–410). However forgeCORE public `Model::n_head()`/`Model::n_head_kv()` call
  native `llama_model_n_head`/`n_head_kv`, which use the default `il = 0`
  (`llama-model.cpp` 4918–4928; `llama-hparams.cpp` 50–64). They expose **layer
  0 scalar values only**, not per-layer arrays/min/max or homogeneity. Similarly
  `Model::expert_info().n_expert_used` uses `hparams.n_expert_used()` default
  layer 0 (`llama-model.cpp` 3716–3739).
- forgeCORE exposes no public per-layer KV-head/head-dim/FFN/expert-used getter,
  no explicit per-layer `key_length`/`value_length` getter, and no SSM/indexer/
  hyper-connection/hybrid-state geometry or state-size getter. `ContextOptions`
  exposes caller knobs (`type_k`, `type_v`, `n_ctx`, `kv_unified`, `paged_kv`,
  etc.) but no effective-KV-type getter (`context.rs` 192–279).
- `forge_core::gguf::inspect` can represent typed GGUF metadata including
  homogeneous arrays (`MetadataValue::Array`) for v2/v3 files, but at this
  revision it rejects any file containing MXFP4 (and Q5_0 via the `from_dtype`
  omission), so it cannot inspect the NemoChonk GGUF even for metadata. RAMforge's
  own parser remains required for N1.
- `PagedKvLayout`/`GpuPagedKvLayout` are **caller-supplied homogeneous** layouts
  (standard attention, F32/F16/BF16 K/V, head_dim <= 256, `n_head %
  n_head_kv == 0`), not per-layer metadata interpreters; heterogeneous/hybrid/
  SSM/indexer/quantized-KV models are explicit unsupported/non-claims
  (`docs/API_COMPATIBILITY.md` 140–149).
- The pinned native tree has **zero `nemochonk` references** and no
  `LLM_ARCH_NEMOCHONK`; there are no authoritative provider/native semantics for
  NemoChonk hybrid KV/SSM/indexer state at this pin. RAMforge N1 should represent
  per-layer arrays/explicit K/V dims and non-KV state metadata in its own model
  and mark unsupported/unknown state explicitly (as N1 plans). Do not use
  `Model::n_head_kv()`/`n_expert_used` as per-layer or homogeneous facts.
  Clarifying the layer-0 semantics in provider docs is a reasonable future
  documentation follow-up (see `PROPOSED_FOLLOWUPS.md` P2), but no provider
  change is needed for N1.

### Q4 — Capability/validation taxonomy

forgeCORE does not define a public five-level consumer taxonomy equivalent to
RAMforge's recognized metadata / supported planning / execution preflight /
implemented execution / validated execution. What exists:

- Documentation/evidence classes used in provider audit/design records:
  `IMPLEMENTED`, `TESTED`, `HARDWARE-VALIDATED`, `PARTIALLY-VALIDATED`,
  `UNTESTED`, `UNSUPPORTED`, `PROPOSED`, `INCONCLUSIVE` (see Stage 0/design
  evidence records). These are evidence/claim classifications, not a runtime API.
- Capability and support wording in `docs/API_COMPATIBILITY.md`: stable core vs
  advanced/experimental vs unsupported/non-claims; explicit validated scope
  lists for dense/expert/paged-KV/GPU/streaming surfaces.
- Runtime facts: `GpuDeviceCapabilities`/`GpuCapability` bits,
  `GpuGgmlResourceContract` flags, `PagedKvCapabilities`, `ExpertTensorInfo.bindable`,
  typed explicit errors (`Error::unsupported`, `GpuError::Unsupported`,
  `StreamingError::Unsupported`/`UnsupportedLayout`, `PagedKvError::Unsupported`),
  and model load success/failure.

Suggested alignment: RAMforge owns the consumer-facing five-level taxonomy and
preflight; forgeCORE records provider-side facts as **implemented/tested/
hardware-validated (for documented scope)**, **unsupported/typed-refused**, or
**untested/non-claim**. Do not equate metadata recognition, native type presence
(e.g. MXFP4 in ggml) or a raw-byte helper with execution capability/validation.
No provider code/API change is requested for N1; terminology alignment can be
handled in docs/evidence and future provider handoffs.

## 2. Responsibility separation (must remain explicit)

| Responsibility | Owner | Notes |
|---|---|---|
| Model-level GGUF metadata interpretation: architecture/topology, per-layer `head_count_kv` arrays, explicit key/value dims, expert-axis interpretation, non-KV SSM/indexer state, tokenizer metadata, capability registry/preflight | **RAMforge** | N1 scope; RAMforge parser/planner is authoritative; must fail closed/explicit unknown on unsupported layouts/state |
| Generic tensor format geometry and byte accounting for all needed formats (including MXFP4 32/17) | **RAMforge** for N1; provider subset only for existing safe APIs | forgeCORE `QuantFormat` covers 12 formats; MXFP4/Q5_0/others not accepted by `gguf::inspect`; RAMforge owns generic table/estimates |
| Memory estimates, budgets, reservations, planning, admission, cache/eviction/offload policy, multi-device orchestration | **RAMforge** | Explicit policy boundary (`ModelOptions` docs; `GGUF_OWNERSHIP`; provider/consumer design contract) |
| Provider native primitives: allocations, identities/generations, leases/retention, synchronization/completion, deferred release, safety/quarantine, native layout/allocation/observation facts for supported loaded models | **forgeCORE** | Existing R11–R15 contracts; no N1 changes |
| Native GGUF structural inspector (`forge_core::gguf`) | **forgeCORE** | Payload-lazy v2/v3; limited dtype coverage (no MXFP4/Q5_0 at this revision); separate from RAMforge parser |
| Native model/context memory breakdown, tensor storage/mapping facts, GPU runtime memory/stats, streaming/paged-KV facts | **forgeCORE** | Point-in-time native facts with documented caveats; not a budget/admission ledger |
| Native `nemochonk` architecture/hybrid graph/MXFP4 routed compute/tokenizer/KV/SSM/indexer execution support | **Not implemented / N2 separate authorization** | Not N1; not authorized by this audit; requires separate native/provider milestone and adoption |
| Async transfer-job contract/pipeline/overlap | **Not implemented / separate Stage 1+ authorization** | Stage 0 audit complete; adoption not complete; remains NO-GO for implementation |

## 3. Cross-repository assumptions needing alignment

1. **forgeCORE pin vs public HEAD:** RAMforge pin is `55166f9` (13 patches / 29
   files, no patch 0014); public forgeCORE HEAD is `e241cab`/code baseline
   `635cc40` (14 patches / 29 files including patch 0014). N1 does not change the
   pin; Stage 0 adoption remains a separate RAMforge-owned milestone.
2. **MXFP4 coverage:** Native ggml type/geometry exists (17 bytes/32 values), but
   forgeCORE `DType`/`QuantFormat`/`gguf::inspect` do not cover MXFP4; RAMforge
   N1 must not assume `forge_core::gguf` can inspect MXFP4 files. If provider
   inspection is later desired, add MXFP4 geometry (P1) separately from N2
   execution support.
3. **Expert axis:** Native/provider convention is `ne[2]` with trailing
   `ne[3] == 1`; N0 RAMforge `moe catalog` checked last dimension. Align N1 to
   `ne[2]` and explicit unsupported-layout errors. Metadata-only provider expert
   helper does not exist.
4. **Per-layer KV/state:** `Model::n_head_kv`/`expert_info().n_expert_used` are
   layer-0 scalar getters; no per-layer/hybrid/SSM/indexer metadata API. RAMforge
   must parse/represent these itself; no scalar MHA assumption.
5. **Memory facts vs estimates:** `Model::size_bytes` = native tensor byte sum;
   `tensor_storage`/`layer_staging_plan` = payload bytes; `memory_breakdown` =
   buffer-type grouped snapshot (not process-wide; do not sum blindly);
   `state_size` = serialization size; CPU virtual device memory = creation-time
   `sysconf` snapshot; CUDA `device_memory` = refreshed `cuMemGetInfo`; runtime
   stats = provider runtime only. These are not admission budgets or estimates.
6. **Capability taxonomy:** RAMforge five-level taxonomy is consumer-owned;
   provider uses evidence classes/explicit unsupported errors/non-claims. Align
   wording; do not infer execution/validation from metadata or native type
   presence.
7. **Q5_0 `from_dtype` omission / frozen oracle duplication:** provider
   source-level inconsistency/hygiene issue; not an N1 blocker; future provider
   fix/test candidate (P1/P2). Consumers should use public root `forge_core::quant`,
   not `reference::quant`.

## 4. Coordination record and N1 status

- forgeCORE N1 audit tracking issue:
  https://github.com/NeonMC23/forgeCORE/issues/8 (Project item
  `PVTI_lAHOBCifs84BwXpczhTQlw4`).
- RAMforge N1 coordination issue #19 is acknowledged with the factual answers
  above; RAMforge N1 implementation/tests/docs/final report remain RAMforge-owned
  and were not modified. This audit does not block on RAMforge response and does
  not authorize N2, pin adoption, native changes or model loading.
- Hub README updated with N1 audit status, findings, links and shared campaign
  relationship; final readback recorded in issue #8 final report/closeout.
- **N1 outcome:** RAMforge N1 can rely on the provider boundary as documented
  (provider facts vs consumer policy) and should proceed independently. The
  genuine provider gaps (MXFP4/Q5_0 in safe metadata geometry, layer-0 scalar
  caveats, absence of metadata-only expert/hybrid-state facts, memory-fact
  caveats) are recorded for separately authorized future provider work; none
  requires moving model-level policy into forgeCORE.
