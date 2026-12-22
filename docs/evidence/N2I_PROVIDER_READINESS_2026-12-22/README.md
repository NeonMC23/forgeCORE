# N2-I — PROVIDER READINESS & CONSUMER REQUIREMENTS INVESTIGATION — evidence record (2026-12-22)

**Campaign:** `N2-I-PROVIDER-READINESS` (forgeCORE-only investigation/design/
coordination; counterpart to RAMforge N2-R bounded CPU execution foundations,
RAMforge tracking issue #22 and shared Project #6 campaign).
**Date:** 2026-12-22. **Tracking:** forgeCORE issue #10
(`https://github.com/NeonMC23/forgeCORE/issues/10`), Project #6 item
`PVTI_lAHOBCifs84BwXpczhT3NdQ`.
**Scope:** answer RAMforge N2-R bounded CPU execution requirements from
published sources, trace provider contracts through native behavior, and
publish an evidence-based provider-readiness brief. **Investigation/design/
docs/coordination only:** no provider implementation, public API/ABI/version
change, native patch/pin change, native baseline advancement, RAMforge/Studio/
llama.cpp edit, NemoChonk artifact access/load, inference or hardware
validation. **Manual validation: NOT TESTED.**

## Audited revisions

| Item | Observed value |
|---|---|
| forgeCORE public `main` at campaign start / final baseline | `2670523f4c72dafb60a38a6fcddb3e776192b79a` (N2 audit docs-only) |
| forgeCORE code/contract baseline | `635cc40de1f7661694439f9933b3e6122aa7c35c` |
| forgeCORE native pin and patch series | upstream llama.cpp/ggml `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + **14 patches / 29 changed files** (0001–0014) |
| RAMforge consumed forgeCORE pin | `55166f98327187c45be245c7b734e90555ab2192` (13 patches / 29 files; patch 0014 absent) |
| RAMforge public `main` observed (read-only) | `c814d4f4436a1d0484fa3f104d82687a2b33a7eb` (N2 design docs) |
| RAMforge local N2-R context (read-only, non-authoritative) | dirty uncommitted worktree at HEAD `c814d4f` observed 2026-12-22 (bounded CPU policy/service/tests + draft report); preserved untouched |
| Native audit tree | `/var/tmp/forge-toolchain/stage0-audit-2026-12-20/src` (clean replay of `v0.5.0` + 14 patches; read-only) |
| Common N2-I handoff from RAMforge | **Not present** at any check, including `2026-12-22T12:33:07Z` (`logs/n2i_coordination_check.log`); only RAMforge #22 mission text, published N2 report, and observed local WIP context available |

## Bottom line

1. **No forgeCORE provider change is required for the bounded CPU execution
   path scoped by RAMforge N2-R.** CPU-only load, file-backed mmap without
   whole-file prefetch, disabled CPU weight repacking, actual per-tensor
   host/file-backed post-load facts, bounded context options with effective
   readback, explicit token-ID batches/decode/logits, memory/state facts,
   quiescence/release errors and clean CPU lifecycle already exist — including
   at RAMforge's consumed pin `55166f9`. Required provider deliverables: **none**.
2. **The provider does not promise more than it can prove.** `file_backed` is
   real mapping-range ownership and `is_host` is the real backend buffer
   property, not trust in requested flags (`tensor_storage`/`tensor_mappings`);
   no-prefetch avoids bulk prefault (`MAP_POPULATE`/`WILLNEED`) but does not
   guarantee zero resident pages; page release is advisory and Linux-only;
   memory breakdown is a point-in-time buffer-type-grouped snapshot (reserved
   compute included) with no process-wide/cgroup/KV-vs-non-KV split; there is
   no provider admission/policy API. RAMforge owns estimates, OS/cgroup
   observation, headroom/utilization, typed rejections, unknown-state
   preservation and finite-logit checks.
3. **Two concrete consumer cautions.** (a) Requested `n_ctx` is padded by
   upstream: probe requested 64 → effective `n_ctx=256`; RAMforge's observed
   local draft checks only non-zero effective context and budgets the requested
   context, so it should enforce effective `Context::n_ctx()` against policy or
   re-budget admission (provider readback exists; no provider change needed).
   (b) On CPU too, `decode` leaves the shared model execution gate held until
   `Context::synchronize()`/`logits()`/context drop; release calls return
   `ResidencyError::Busy` before that. Bounded cleanup by drop is fine; add
   explicit sync before any page release.
4. **Provider configuration proved on committed tiny fixtures.** With CPU
   layers, `ModelLoadMode::MmapNoPrefetch` and
   `without_cpu_weight_repacking()`, tiny-llama reports 12/12 tensors and
   tiny-qwen2moe 37/37 tensors `is_host=true`, `file_backed=true`,
   `buffer_type="CPU_Mapped"`, `effective_gpu_layers=0`. Post-open host
   `memory_breakdown`: tiny-llama context 8,192 + compute 53,056 bytes;
   tiny-qwen2moe context 32,768 + compute 58,304 bytes; `CPU_Mapped` model bytes
   reported separately (4,704 / 27,456). These are fixture facts, not
   NemoChonk projections.
5. **NemoChonk readiness remains blocked separately.** Pinned native still
   lacks `nemochonk` and `tekken-num3` (N2 finding); upstream master has both.
   The smallest justified path is a separately authorized native pin
   advancement + 14-patch rebase/adoption, re-audit of patches 0002/0003/0004,
   and real-target validation of all-tensor file-backed facts, actual context
   bytes at effective tiny context, per-layer KV/SSM/indexer state bytes and
   cleanup. No provider per-layer state API or bounded-CPU API change is
   justified before that measurement; no pin/model/hardware work is
   authorized here.
6. **Common N2-I handoff absent.** RAMforge #22 remains open with only the
   forgeCORE acknowledgment; no N2-I handoff issue/comment/item appeared on
   Project #6. This brief reconciles published #22/N2 wording plus read-only
   observation of RAMforge's uncommitted N2-R work (clearly marked
   `[CONSUMER-WIP]`, not authoritative) and answers its five provider questions
   in [`CONSUMER_REQUIREMENTS_AND_SOURCE_MAP.md`](CONSUMER_REQUIREMENTS_AND_SOURCE_MAP.md#4-concrete-consumer-questions-and-provider-findings)
   and [`GAPS_OWNERSHIP_AND_DELIVERABLES.md`](GAPS_OWNERSHIP_AND_DELIVERABLES.md#6-cross-repository-decisions-and-questions).
   No RAMforge repository files were modified.

## Deliverables

| Document | Content |
|---|---|
| [`CONSUMER_REQUIREMENTS_AND_SOURCE_MAP.md`](CONSUMER_REQUIREMENTS_AND_SOURCE_MAP.md) | Handoff status, evidence classes/sources, extracted requirements R1–R13, traced contract → provider → native source map, answers to concrete consumer questions, existing provider recipe and limitations |
| [`CAPABILITY_EVIDENCE_MATRIX.md`](CAPABILITY_EVIDENCE_MATRIX.md) | Requirement-by-requirement matrix: contract/implementation, guarantee vs limitation, automated test substantiation, remaining gap/owner, provider-change value and validation scenario |
| [`GAPS_OWNERSHIP_AND_DELIVERABLES.md`](GAPS_OWNERSHIP_AND_DELIVERABLES.md) | Prioritized provider deliverables (P0 required = none; P1 separate native NemoChonk prerequisites; P2 optional non-blocking docs/tests), already-satisfied list, RAMforge-owned responsibilities, native/platform dependencies, cross-repo decisions/questions, minimal prerequisites and validation scenarios VS1–VS12 |
| [`VALIDATION_AND_GIT_STATE.md`](VALIDATION_AND_GIT_STATE.md) | Evidence classes, executed commands/results/logs, out-of-tree probe, exact Git revisions/state, preservation, limitations and publication status |
| [`results/N2I_FINAL_REPORT.md`](results/N2I_FINAL_REPORT.md) | Final report summary with exact revisions, provider answers, tests run, limitations and publication status |
| [`ADDENDUM_PUBLISHED_N2R_2026-12-22.md`](ADDENDUM_PUBLISHED_N2R_2026-12-22.md) | Post-publication addendum reconciling RAMforge's final N2-R publication (`795250e...` code / `332d02b...` docs, #22 closed `12:34:21Z`): same Q1–Q5, still no provider change required |

Raw validation logs are under [`logs/`](logs/).

## Validation summary (campaign-run)

- Focused provider CPU suites on the clean 14-patch native CPU build:
  **183 passed, 0 failed, 16 ignored** across 17 suite results
  (`residency_contract` 4, `mapping_ranges` 4/2 ignored, `mapping_release` 1,
  `cpu_decode` 9, `context_batch` 30/1 ignored, `kv_state` 43/1 ignored,
  `gpu_foundation` 4, `native_streaming_cpu_contract` 2, `streaming_execution`
  12, `cuda_async_cpu_contract` 3, `gpu_paged_kv_cpu_contract` 3,
  `public_api_contract` 6, `tokenizer` 17, `native_streaming` unit 12,
  `gpu::safety` suite 7/1 ignored, `forge-staging` unit 2/11 ignored,
  `cpu_exec_proof` 24). Ignored cases require GPU hardware or external real
  model files; none is a failed CPU assertion.
- Out-of-tree investigation probe (`[PROBE]`, no decode/inference) on committed
  tiny fixtures: table in [`VALIDATION_AND_GIT_STATE.md`](VALIDATION_AND_GIT_STATE.md).
- Native pin: `sh scripts/verify-native-pin.sh` passed with explicit
  `FORGE_LLAMA_DIR`: 14 patches apply cleanly to `v0.5.0` `7fe450e...` and
  reproduce 29 changed files; `native_patches.py verify-series` and
  `hash-check` passed (14 hashes).
- Documentation links: baseline 563 relative links in 113 files, 0 missing;
  final after this evidence set recorded in
  [`VALIDATION_AND_GIT_STATE.md`](VALIDATION_AND_GIT_STATE.md) and
  `logs/n2i_docs_links.log`. `git diff --check` clean; commit docs-only.
- Not performed: NemoChonk artifact access, model load/inference, CUDA/RTX
  execution, native pin/patch change, direct test run at `55166f9`
  (13-patch build), or manual validation. **Manual validation: NOT TESTED.**

## Coordination and publication status

- forgeCORE issue #10 / Project item `PVTI_lAHOBCifs84BwXpczhT3NdQ` is the
  campaign record; fields: In Progress → Done at closeout, Repository Scope
  forgeCORE, Workstream Architecture, Priority High, Work Type Architecture,
  Owner forgeCORE, Roadmap Milestone `N2-I-PROVIDER-READINESS`.
- RAMforge #22 acknowledgment was posted at campaign start
  (`issues/22#issuecomment-7950740761`); final factual summary/answers are
  posted to RAMforge #22 and/or the common handoff if one appears, without
  modifying RAMforge files.
- Evidence set is docs-only and published by fast-forward from public `main`
  `2670523f4c72dafb60a38a6fcddb3e776192b79a` through the HTTPS credential
  helper (no force push); exact final public commit SHA and Hub readback are
  recorded in issue #10 final comment and Project #6 README.
- **Manual validation remains NOT TESTED; no model/inference/hardware claim.**
- **Post-publication reconciliation:** RAMforge published N2-R code
  `795250e48cca8ee9f771104a64c3bc2fc72a935d` + docs
  `332d02b196f94c996e73c2c4c5bd03382a42695e` and closed #22 at
  `2026-12-22T12:34:21Z`; see
  [`ADDENDUM_PUBLISHED_N2R_2026-12-22.md`](ADDENDUM_PUBLISHED_N2R_2026-12-22.md).
  Conclusions/Q1–Q5 answers unchanged.
