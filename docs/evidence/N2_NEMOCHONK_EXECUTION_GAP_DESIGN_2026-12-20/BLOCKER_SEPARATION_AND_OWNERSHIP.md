# N2 — blocker separation and ownership

**Campaign:** `N2-NEMOCHONK-EXECUTION-GAP-ANALYSIS-DESIGN` (2026-12-20).
**Baseline:** forgeCORE public `main` `0f254cb6f3dcf61e9781e78e48ed8bf220533bee`
(code baseline `635cc40...`); native pin `v0.5.0` `7fe450e...` + 14 patches;
RAMforge pin `55166f9...` (13/29).
**Upstream comparison (read-only):** llama.cpp `master` `9a618ae...` and
candidate commits `80ca635...`, `3ea58b1...`, `b8cf501...`, `78feec0...`.
**Scope:** audit/design/coordination only; no implementation/pin/patch/model
change; manual validation **NOT TESTED**.

## 1. Blockers by owner

### 1.1 llama.cpp/ggml native pin and patch series (provider/native-owned)

| Blocker | Current pinned baseline (`v0.5.0` + 14) | Upstream candidate | Required action (separate authorization) |
|---|---|---|---|
| `nemochonk` architecture | **Absent**: zero refs; `llama_model_create` rejects unknown arch; no model class/hparams/tensor loader | **Present** in `80ca635...` + `3ea58b1...` + later `b8cf501...`; source-level keys/tensors align with N0/N1 | Advance native pin to an audited candidate commit and rebase forgeCORE patch series; not done in N2 |
| `tekken-num3` tokenizer pre | **Absent**: only exact `tekken`; throws unknown pre-tokenizer | **Present** since `78feec0...` (v0.9.0+); regex + mapping; conversion writes it | Included in pin advancement; validate tokenizer/chat-template behavior separately |
| NemoChonk hybrid memory/state | No NemoChonk memory filter; `paged_kv` restricted to llama/qwen2/qwen2moe; generic recurrent/hybrid/idx primitives exist | `nemochonk.cpp` `get_memory_layers` + base per-layer arrays + `llama-hparams` state formulas | Validate native memory allocation/state accounting after pin advancement; no local model access in N2 |
| NemoChonk graph/MoE/indexer/SSM | No NemoChonk graph/model class | `nemochonk.cpp` graph implements hyper-connections, GDP/SSM, MQA+indexer mask, dense/MoE, shared/routed/latent MoE, MTP | Validate synthetic `test-llama-archs -a nemochonk` CPU/CUDA and later real smoke under separate authorization |
| MXFP4 compute kernels | CPU/CUDA source paths exist (`GGML_TYPE_MXFP4=39`, 32/17; CPU type traits; CUDA dequant/getrows/mmq/mmvq/supports_op) | Upstream master includes evolved kernels; upstream PR #35028 reports real Nano/Flash Metal/CUDA tests (external) | No local CUDA/hardware validation; verify after pin rebase/build; external expert path needs patch 0010/0013 rebase + provider MXFP4 admission |
| ForgeCORE native patch rebase | 14 patches / 29 files based on v0.5.0; v0.5.0 is ~2,298 commits behind `80ca635`, ~2,405 behind current master | Not applicable | Rebase/re-author patches 0001–0014 (external expert, paged KV, async events, fallback counters, stream ordering), update manifest/checksums, `forge-sys` bindings/ABI probes; clean CPU/CUDA build/test; unproven |
| `general.file_type=38` | Valid `LLAMA_FTYPE_MOSTLY_MXFP4_MOE`; loader reads it; not a blocker | Same | No special provider change needed beyond candidate pin; verify loader behavior |
| Upstream test evidence | None for NemoChonk at pin | Upstream PR #35028: Nano 95B-A7B (Metal) chat/tool/OCR/retrieval/tok/s; Flash 422B-A24B (Metal/CUDA) tests; PR #35052 Metal slice MTP tests; synthetic `test-llama-archs` NEMOCHONK case | External evidence only; do not claim local artifact/RTX 3050 validation; reproduce under separate authorization |

### 1.2 forgeCORE provider (safe Rust/FFI contract-owned)

| Item | Current state | Is it an N3 blocker? | Proposed handling |
|---|---|---|---|
| `DType`/`forge-sys`/`QuantFormat`/`gguf::inspect` MXFP4 | Missing: id 39 rejected; `QuantFormat::from_dtype` also omits Q5_0 | **No** for canonical native execution (native loader/kernels handle weights; `Model::load` passes path; `tensor_storage` uses strings; `ExpertTensorInfo` raw `i32`); **yes** for provider `gguf::inspect`/structural validation | Optional separately authorized P1 (additive MXFP4 32/17 + Q5_0 bridge; no native patch; CPU tests) |
| CUDA external expert dtype validation | `GpuExpertBufferDescriptor.dtype: DType`; `supported_expert_dtype` excludes MXFP4; validated matrix F32/Q4_K/Q5_0/Q8_0 | **No** for canonical native mmap first smoke; **yes** if dynamic MXFP4 CUDA expert streaming is later pursued | Only after native pin adoption/validation; add MXFP4 to DType and validated matrix with synthetic/real tests; no change in N2 |
| Per-layer KV/SSM/indexer/hybrid metadata | `n_head`/`n_head_kv`/`n_expert_used` are layer-0 scalar getters; no per-layer state layout/byte API | **Not required** for native load/execution; affects provider-reported metadata/admission facts | Keep RAMforge-owned metadata parser/unknowns; optional additive provider facts only if concrete need after pin adoption; no change in N2 |
| Memory facts/admission | `size_bytes`/`tensor_storage`/`layer_staging_plan`/`memory_breakdown`/`state_size`/device memory/runtime stats are snapshots, not admission policy | **No** — RAMforge owns admission/budgets/preflight | Keep boundary; do not move policy into forgeCORE |
| Async expert job/overlap | Not implemented; design-only; `FC-ASYNC-F01..F10` open; Stage 0 adoption not complete | **No** for first smoke (deferred); **yes** for any future async pipeline | Separate contract/milestone after prerequisites; no change in N2 |
| Provider pin/API/ABI compatibility with candidate upstream | Current forgeCORE bindings target v0.5.0 APIs; upstream master has API/header changes (e.g., llama.cpp 1.2.0/ggml 1.3.0, model/context/graph changes) | **Yes** — required for any pin advancement | Update `forge-sys` bindings/ABI probes/build checks as part of separately authorized native pin-adoption milestone; no change in N2 |

### 1.3 RAMforge runtime/policy (RAMforge-owned; read-only coordination)

| Item | Current state | Required follow-up | N2 boundary |
|---|---|---|---|
| Metadata/accounting/capability | N1 complete: MXFP4 17/32 exact, expert `ne[2]` alignment, per-layer KV zero refusal, SSM/indexer unknown, capability assessment non-executable | Keep as input; update capability/preflight after provider pin adoption | ForgeCORE does not edit RAMforge |
| Memory admission/planning | N0/N1 metadata-only; 49.72 GiB artifact vs 15.39 GiB RAM / 4 GiB VRAM; active estimate 5.945 GiB before state/runtime; mmap-no-prefetch/tiny-context candidate first-smoke path proposed in RAMforge #21 | Measure native allocations/state; enforce typed capacity refusal if admission fails; no forced load | RAMforge owns policy; forgeCORE provides only native facts after pin adoption |
| Capability/preflight gate | `InferenceService::load` does not enforce capability registry gate per RAMforge #21; static plan legacy-oriented | Ensure N3 uses explicit provider execution evidence/preflight | RAMforge-owned; no forgeCORE authorization |
| Pin adoption / native rebuild | RAMforge pin `55166f9` 13/29; public forgeCORE HEAD 14/29; candidate upstream pin not adopted | Separate authorized RAMforge pin-adoption/native-rebuild milestone; no mixed 13/14/15 tree | ForgeCORE N2 does not change pins |
| Tokenizer alignment / N3 harness | RAMforge heuristic BPE not validated against Tekken; upstream native `tekken-num3` support exists | Prefer native tokenizer via adopted pin; validate plain text/token IDs; chat template can be deferred | RAMforge owns harness/validation |
| N3 first bounded inference | Blocked/not authorized | Only after native pin adoption + provider validation + RAMforge admission/preflight; tiny context, finite logits, determinism/cleanup, explicit non-claims | N2 does not access artifact or run inference |

## 2. Ownership boundary statement

- **llama.cpp/ggml + forgeCORE native patches** own architecture/tokenizer/
  graph/memory/kernels. The pinned baseline lacks NemoChonk; upstream master has
  an implementation; adopting it requires pin advancement and patch rebase.
- **forgeCORE provider** owns safe FFI/ABI contracts, model/context/tokenizer
  wrappers, expert/streaming lifecycle, memory facts and native manifest
  verification. N2 finds no forgeCORE source/API/ABI/native-patch/pin change
  justified *inside N2*; provider binding/ABI updates are part of the separate
  pin-adoption increment; optional P1 MXFP4/Q5_0 geometry is separately proposed
  only for provider inspection/external streaming.
- **RAMforge** owns metadata interpretation, accounting/admission policy,
  capability/preflight, cache/placement/scheduling policy, N3 harness and pin
  adoption decision. RAMforge N2 reports runtime requirements/policy; forgeCORE
  reports provider/native facts/proposals; neither authorizes the other.
- **Shared Hub/Project #6** tracks status/handoffs; N2 issue #9 and RAMforge
  issues #20/#21 remain separate ownership records.

## 3. Blocker classification summary

| Class | Examples | Status for N3 |
|---|---|---|
| **Hard native pin blocker** | Pinned v0.5.0 lacks `nemochonk` and `tekken-num3`; forgeCORE patches based on v0.5.0 | Must be resolved by separate native pin advancement + 14-patch rebase/adoption; **not done** |
| **Native validation blocker** | Upstream candidate not adopted/built/tested locally; upstream PR evidence external; no local CUDA/RTX 3050 NemoChonk validation | Must be resolved in pin-adoption + N3 validation; **not done** |
| **Provider optional/prerequisite** | MXFP4/Q5_0 `DType`/`QuantFormat`/`gguf::inspect`; MXFP4 external expert dtype; provider ABI update for new pin | Provider ABI/bindings required for pin advance; P1/external MXFP4 optional for canonical first smoke; **not done** |
| **RAMforge policy/admission** | Memory admission, mmap-no-prefetch/tiny-context decision, capability/preflight, N3 harness | RAMforge-owned; **not done/not authorized** |
| **Async/streaming future** | Dynamic expert streaming, async job contract/overlap, `FC-ASYNC-F01..F10`, `B1/B2/B3` | Deferred for first smoke; separate milestone; **NO-GO for implementation** |
| **Model/hardware validation** | No model artifact access/load/inference; no CUDA/hardware run; manual validation | **NOT TESTED**; N3 only after prerequisites |

## 4. Non-claims

N2 does **not** claim: NemoChonk compatibility or execution on the local
artifact; that upstream master has been adopted, built, tested or validated
locally; CUDA/RTX 3050 validation; MXFP4 external-expert or async overlap
readiness; RAMforge pin adoption or N3 authorization; production readiness; or
manual validation (**NOT TESTED**).
