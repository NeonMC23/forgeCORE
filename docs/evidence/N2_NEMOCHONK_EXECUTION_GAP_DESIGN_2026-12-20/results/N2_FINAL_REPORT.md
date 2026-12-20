# N2 — final report

**Campaign:** `N2-NEMOCHONK-EXECUTION-GAP-ANALYSIS-DESIGN` (forgeCORE-only
investigation/design; synchronized counterpart to RAMforge N2).
**Date:** 2026-12-20.
**Scope:** read-only source/evidence audit, implementation design, documentation
and cross-repo coordination only. No execution path/async pipeline/provider
implementation, source/API/ABI/version change, native patch, pin change or
model artifact access/loading/inference; no hardware validation. Manual
validation: **NOT TESTED**.

## 1. Verdict

| Dimension | Verdict |
|---|---|
| **Architectural feasibility** | Supported by upstream source and upstream-published PR evidence: llama.cpp `master` implements `nemochonk` (`80ca635...` #35028; MTP `3ea58b1...` #35052; refactor `b8cf501...` #35070) and `tekken-num3` (`78feec0...` #31376, present since v0.9.0). Source-level metadata/tensor alignment with RAMforge N0/N1 is strong. Not locally validated. |
| **Implementation readiness (current pin)** | **Not ready.** Pinned native `v0.5.0` `7fe450e...` + 14 patches has zero `nemochonk` refs, rejects `nemochonk` and `tekken-num3`, and lacks NemoChonk tensor/hparams/graph/hybrid-memory wiring. ForgeCORE/RAMforge pin/manifest/patch series not updated. |
| **CUDA validation readiness** | **Not established locally.** No local CUDA build/test/hardware run. Upstream PR #35028 reports real Nano 95B-A7B (Metal) and Flash 422B-A24B (Metal/CUDA) tests; PR #35052 reports Metal slice MTP tests; these are external upstream claims, not local artifact/RTX 3050 validation. |
| **Actual model-inference readiness** | **NO-GO / blocked.** No model artifact accessed or loaded; no inference; N3 not authorized. Requires separate native pin advancement + 14-patch rebase/adoption, provider binding/ABI update and validation, RAMforge pin adoption/admission/preflight, then bounded N3. |
| **N2 provider change** | **No change implemented or authorized.** No forgeCORE source/API/ABI/native-patch/pin change in N2. Canonical native NemoChonk execution does not require provider `DType`/`QuantFormat` MXFP4 changes; those are only needed for provider `gguf::inspect`/external MXFP4 streaming (optional P1). |

## 2. Smallest justified native/provider increment

- **N2 conclusion:** no implementation now; no forgeCORE-only change unlocks
  NemoChonk at the current pin.
- **Smallest justified native increment (separate authorization):** advance the
  native pin to an audited upstream commit at/after NemoChonk + MTP support
  (candidate set `80ca635...`, `3ea58b1...`, `b8cf501...`, current master
  `9a618ae...`; choose exact SHA after feasibility review), rebase/re-author
  the 14 forgeCORE native patches onto it, update manifest/checksums/pin and
  `forge-sys` bindings/ABI probes, clean-build CPU/CUDA, run synthetic
  `nemochonk`/`tekken-num3` and provider regression tests, then separate
  RAMforge pin adoption/admission and N3. This is still substantial: `v0.5.0`
  is ~2,298 commits behind `80ca635` and ~2,405 behind current master; 14
  patches touch files changed upstream.
- **Optional bounded provider increment (separate authorization):** P1 additive
  MXFP4 32/17 safe geometry + Q5_0 `from_dtype` fix (no native patch; CPU
  tests), plus MXFP4 admission in external CUDA expert descriptor only after
  native validation. Not required for canonical native mmap/tiny-context first
  smoke, subject to post-adoption validation.
- **Async/dynamic streaming:** deferred for first smoke; design-only GO WITH
  PREREQUISITES, implementation/overlap NO-GO; `FC-ASYNC-F01..F10`,
  `B1`/`B2`/`B3` remain open/excluded.

## 3. Exact revisions and evidence

| Item | Value |
|---|---|
| forgeCORE public `main` at start | `0f254cb6f3dcf61e9781e78e48ed8bf220533bee` |
| forgeCORE code/contract baseline | `635cc40de1f7661694439f9933b3e6122aa7c35c` (docs-only above it) |
| forgeCORE native pin | `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` |
| forgeCORE native manifest | 14 patches / 29 files (0001–0014) |
| RAMforge public `main` (read-only) | `8d80a9b6a3af6d238c94def4b0ddb06ed221a345` |
| RAMforge consumed pin | `55166f98327187c45be245c7b734e90555ab2192` (13 patches / 29 files; patch 0014 absent) |
| Upstream comparison | `master` `9a618ae3ffc12abc4a205b6413cd7935d1c617c1`; NemoChonk `80ca635e13fe0baadbb82861e5937b0400ce7ba2` (PR #35028), `3ea58b123c87a5a9f414fd9cd7476092655e6b8f` (PR #35052), `b8cf501a3b19f7c474770e1af8dc87d58af4f9de` (PR #35070); `tekken-num3` `78feec062d50ec9e8940244cac918ac4480b60cb` (PR #31376); `v1.2.0` `7b923e60af99239b876f33c192b736623ab573cf` predates NemoChonk |
| Pinned native audit tree | `/var/tmp/forge-toolchain/stage0-audit-2026-12-20/src` (read-only clean replay) |
| Evidence set | `docs/evidence/N2_NEMOCHONK_EXECUTION_GAP_DESIGN_2026-12-20/` (this directory) |

## 4. Tests actually run (campaign-run, non-model CPU only)

- `sh scripts/verify-native-pin.sh`: 14 patches / 29 files apply cleanly to
  `v0.5.0` `7fe450e...`; matches manifest.
- `quant::tests` **36/36**, `dtype::tests` **2/2**, `gguf::tests` **12/12**,
  `quant_contract` **5/5**, `gguf_structural_fixtures` **5/5** = **60 passed,
  0 failed, 0 ignored**. No model loading/hardware.
- `sh scripts/check-docs.sh`: baseline 544 links/102 files/0 missing; final
  **563 links/113 files/0 missing** (`logs/n2_docs_links.log`).
- `git diff --check`: clean; docs-only diff scope.
- No upstream checkout/build/test was performed; upstream PR results are cited
  only as external `[UPSTREAM-PR]` evidence.

## 5. Limitations and non-claims

- No model artifact access/loading/inference; no local NemoChonk compatibility,
  tokenizer, architecture, memory or performance claim.
- No CUDA/RTX 3050 build/test/hardware validation; upstream Metal/CUDA reports
  are external and not reproduced.
- No upstream pin adoption, patch rebase, provider API/ABI change, P1
  implementation, async contract/pipeline or RAMforge implementation.
- Provider `DType`/`QuantFormat`/`gguf::inspect` MXFP4/Q5_0 gaps, CUDA external
  expert MXFP4 exclusion, layer-0 scalar getters, memory-fact caveats, async
  findings and paged-KV blockers remain as documented.
- Manual validation: **NOT TESTED**.

## 6. Git state and publication status

- Worktree `/tmp/opencode/forgeCORE-n2-nemochonk-execution-gap-design`, branch
  `campaign/n2-nemochonk-execution-gap-design`, base `0f254cb...`; docs-only
  changes; fast-forward publication to public `main` via HTTPS credential
  helper; no force push.
- Preserved: original local `main`
  `33765e3244c8e33b4dc66cebc79a583768666c19` + pre-existing dirty roadmap;
  all prior worktrees/branches; native trees; RAMforge pin/repo unchanged.
- Publication status: docs-only evidence committed and fast-forward published;
  exact final public HEAD, issue #9 closeout, Project #6 field readback,
  RAMforge #21 response comment URL and Hub readback are recorded in the issue
  #9 final report comment and Hub readback. No code/API/ABI/native/pin/model
  change.

## 7. Coordination

- forgeCORE issue #9 / Project item `PVTI_lAHOBCifs84BwXpczhTRSYA`; RAMforge
  N2 #20 / item `PVTI_lAHOBCifs84BwXpczhTRQjo`; shared parent
  `PVTI_lAHOBCifs84BwXpczhTRQkQ`; RAMforge provider handoff #21 answered with
  factual Q1–Q6 response (coordination only; no RAMforge change/authorization).
- Neither repository authorizes the other; N2 does not authorize pin
  adoption, provider implementation, async pipeline or N3 model inference.
