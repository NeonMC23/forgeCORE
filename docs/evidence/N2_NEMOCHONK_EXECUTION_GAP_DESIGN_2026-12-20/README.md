# N2 — NEMOCHONK EXECUTION GAP ANALYSIS & IMPLEMENTATION DESIGN — evidence record (2026-12-20)

**Campaign:** `N2-NEMOCHONK-EXECUTION-GAP-ANALYSIS-DESIGN` (forgeCORE-only
investigation/design; synchronized counterpart to RAMforge N2 tracking issue
#20 and coordination handoff issue #21).
**Date:** 2026-12-20.
**Scope:** forgeCORE-only read-only source/evidence audit and implementation
design for the smallest justified native/provider increment toward a first real
inference of `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL`. Investigation, design,
documentation and coordination only: **no execution path, async pipeline,
provider/native implementation, source/API/ABI/version change, native patch,
pin or model artifact was changed or accessed; no model was loaded; no inference
or hardware validation was performed.** Manual validation: **NOT TESTED**.

## Audited revisions

| Item | Observed value |
|---|---|
| forgeCORE public `main` at campaign start | `0f254cb6f3dcf61e9781e78e48ed8bf220533bee` (N1 audit docs-only; code/contract baseline `635cc40de1f7661694439f9933b3e6122aa7c35c`; `635cc40..0f254cb` docs-only) |
| forgeCORE native pin | upstream llama.cpp/ggml `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` (unchanged) |
| forgeCORE public native manifest | **14 patches / 29 changed files** (0001–0014, including `0014-paged-kv-metadata-stream-ordering.patch`) |
| RAMforge public `main` (read-only) | `8d80a9b6a3af6d238c94def4b0ddb06ed221a345` (N1 complete; N2 design in progress) |
| RAMforge consumed forgeCORE pin | `55166f98327187c45be245c7b734e90555ab2192` (unchanged; 13 patches / 29 files; patch 0014 absent) |
| RAMforge N0/N1/N2 evidence (read-only) | N0 target characterization (`0b9f38f`), N1 metadata/admission hardening (`5d93e4b`, `50fb8b0`, docs `9e2a341`, `8d80a9b`), N2 coordination handoff issue #21 |
| Pinned native source audit tree | `/var/tmp/forge-toolchain/stage0-audit-2026-12-20/src` (clean replay of `v0.5.0` + 14 patches; read-only) |
| Upstream llama.cpp/ggml audit target | `master` observed at `9a618ae3ffc12abc4a205b6413cd7935d1c617c1` (2026-12-20); read-only via GitHub API/raw; no pin change |

## Bottom line

1. **At the current forgeCORE/RAMforge pin, NemoChonk execution is impossible.**
   The pinned native tree has zero `nemochonk` references, rejects
   `general.architecture=nemochonk` as an unknown architecture in
   `llama_model_create`, and does not recognize the artifact's
   `tokenizer.ggml.pre=tekken-num3` (only exact `tekken`). It also lacks the
   NemoChonk-specific tensor enums/hparams/graph/hybrid-memory wiring. ForgeCORE
   and RAMforge metadata-only inspection remains non-executable; N1/RAMforge
   accounting and capability reports are consistent with this.

2. **New N2 finding: upstream llama.cpp `master` already implements both
   `nemochonk` and `tekken-num3`.** `nemochonk` architecture support was added by
   `80ca635e13fe0baadbb82861e5937b0400ce7ba2` (PR #35028, 2026-12-17, "add
   Mistral NemoChonk Nano and Flash support"), with built-in MTP follow-up
   `3ea58b123c87a5a9f414fd9cd7476092655e6b8f` (PR #35052, 2026-12-18) and later
   memory-factory refactor `b8cf501a3b19f7c474770e1af8dc87d58af4f9de` (PR
   #35070). `tekken-num3` was added earlier by
   `78feec062d50ec9e8940244cac918ac4480b60cb` (PR #31376, 2026-10-29) and is
   already present in tags `v0.9.0` through `v1.2.0`. The `v1.2.0` tag
   (`7b923e60af99239b876f33c192b736623ab573cf`, 2026-12-16) predates the
   NemoChonk commit; no release tag containing `nemochonk` was observed at audit
   time. Upstream PRs report real NemoChonk Nano/Flash tests on Metal/CUDA, but
   that is upstream-published evidence, **not** local artifact/RTX 3050
   validation.

3. **The smallest justified native increment is therefore a separately
   authorized native pin advancement and rebase/adoption of the forgeCORE native
   patch series**, not writing a new NemoChonk architecture from scratch. The
   candidate pin is an upstream commit at/after `3ea58b1` (or a later audited
   master such as `9a618ae`), selected only after a patch-rebase feasibility
   review. This is still a substantial change: the pinned `v0.5.0` is ~2,298
   commits behind `80ca635` and ~2,405 behind current `master`; the 14 forgeCORE
   native patches touch files changed upstream and require rebase, manifest/pin
   update, `forge-sys` binding/ABI verification, clean CPU/CUDA builds and full
   regression. **N2 does not authorize or perform it.**

4. **N2 provider conclusion: no forgeCORE source/API/ABI/native-patch/pin change
   is implemented or authorized.** Canonical native execution (native GGUF
   loader + MXFP4 kernels) does **not** require forgeCORE `DType`/`QuantFormat`
   changes for the model weights; those gaps affect `forge_core::gguf::inspect`
   and external MXFP4 expert streaming. Optional provider follow-up P1 (additive
   MXFP4 safe geometry + Q5_0 bridge, no native patch) remains separately
   proposed if provider inspection or external MXFP4 streaming is pursued; it is
   not required for the first canonical native/mmap smoke as scoped by RAMforge
   N2, subject to validation after pin adoption.

5. **Readiness separation:** architectural feasibility is supported by upstream
   source and upstream PR evidence; implementation readiness is **not ready**
   (pin/patch rebase, provider bindings, local build/test, RAMforge adoption
   pending); CUDA validation readiness is **not established locally** (no local
   CUDA build/test/hardware run; upstream Metal/CUDA reports are external);
   actual model-inference readiness is **NO-GO / blocked** (N3 not authorized;
   no model load or inference). Manual validation remains **NOT TESTED**.

## Deliverables

| Document | Content |
|---|---|
| [`EXECUTION_PATH_SOURCE_MAP.md`](EXECUTION_PATH_SOURCE_MAP.md) | Discovery/metadata → native load → context/memory → graph/decode → tokenizer → expert/streaming path at pinned baseline and upstream candidate, with exact file/line anchors and evidence classes |
| [`CAPABILITY_MATRIX.md`](CAPABILITY_MATRIX.md) | Capability matrix with pinned vs upstream-candidate vs forgeCORE vs RAMforge ownership, evidence classes and limitations |
| [`MXFP4_REPRESENTATION_TRANSFER_COMPUTE.md`](MXFP4_REPRESENTATION_TRANSFER_COMPUTE.md) | MXFP4 representation (17/32), transfer/streaming, CPU/CUDA computation and provider coverage; `general.file_type=38` clarification |
| [`EXPERT_TENSOR_BINDING_ASSESSMENT.md`](EXPERT_TENSOR_BINDING_ASSESSMENT.md) | NemoChonk expert layout (56 MXFP4 tensors, 14,336 experts, 3,342,336 B/expert), binding paths, shared/latent tensors and callback boundary |
| [`STREAMING_ASYNC_LIFECYCLE_ASSESSMENT.md`](STREAMING_ASYNC_LIFECYCLE_ASSESSMENT.md) | Host/device streaming, callback-scoped demand, memory feasibility from N0/N1 facts, async readiness and deferred overlap |
| [`BLOCKER_SEPARATION_AND_OWNERSHIP.md`](BLOCKER_SEPARATION_AND_OWNERSHIP.md) | Explicit separation of llama.cpp/ggml-native, forgeCORE-provider and RAMforge-runtime/policy blockers and ownership |
| [`MINIMAL_INCREMENT_PROPOSAL.md`](MINIMAL_INCREMENT_PROPOSAL.md) | N2 no-change conclusion; smallest justified native increment (pin advance + patch rebase/adoption), optional provider P1, prerequisites and validation scenarios |
| [`CROSS_REPO_FINDINGS_AND_QUESTIONS.md`](CROSS_REPO_FINDINGS_AND_QUESTIONS.md) | Factual answers to RAMforge N2 handoff #21 Q1–Q6, provider findings/questions and coordination boundaries |
| [`VALIDATION_AND_GIT_STATE.md`](VALIDATION_AND_GIT_STATE.md) | Evidence classes, campaign-run validation, exact Git state, preservation and publication status |
| [`results/N2_FINAL_REPORT.md`](results/N2_FINAL_REPORT.md) | Final report with exact revisions, tests actually run, limitations, Git state and publication status |

Validation logs are under [`logs/`](logs/).

## Validation summary (campaign-run)

- Focused non-model CPU unit/contract tests: **60 passed, 0 failed** —
  `quant::tests` 36/36, `dtype::tests` 2/2, `gguf::tests` 12/12,
  `quant_contract` 5/5, `gguf_structural_fixtures` 5/5. No model loading or
  hardware execution.
- Native pin/manifest verification: **14 patches / 29 changed files** apply
  cleanly to `v0.5.0` `7fe450e...` and match the manifest.
- Documentation links: baseline **544 relative links in 102 files, 0 missing**;
  final count recorded in [`VALIDATION_AND_GIT_STATE.md`](VALIDATION_AND_GIT_STATE.md)
  and `logs/`.
- Upstream source/PR inspection: read-only GitHub API/raw reads; no upstream
  checkout/build/test was performed; upstream PR results are cited as
  upstream-published evidence, not campaign execution.
- No hardware validation, model loading/inference or manual validation was
  performed; **manual validation: NOT TESTED**.

## Coordination

- forgeCORE tracking issue #9 / Project item `PVTI_lAHOBCifs84BwXpczhTRSYA`
  (fields: In Progress, forgeCORE, MoE, High, Architecture, Owner forgeCORE,
  Roadmap Milestone `N2-NEMOCHONK-EXECUTION-GAP-ANALYSIS-DESIGN`).
- RAMforge N2 tracking issue #20 (item `PVTI_lAHOBCifs84BwXpczhTRQjo`), shared
  campaign parent `PVTI_lAHOBCifs84BwXpczhTRQkQ`, and provider coordination
  handoff issue #21 (open; provider response to be posted; no RAMforge
  implementation/repository/pin change).
- Hub README update and final readback recorded in the issue #9 final report
  and Hub readback; neither N2 conversation authorizes the other.
- Distinct from Stage 0 provider-baseline adoption (complete, adoption not
  complete), N1 audit (complete), and any future native pin-adoption or N3
  model-inference authorization (not granted).
