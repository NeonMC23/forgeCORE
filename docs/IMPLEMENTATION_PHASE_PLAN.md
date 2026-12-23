# Implementation phase plan — future async provider contract

**Status:** **PLANNING RECORD — historical stage authorization/readiness baseline; see the 2026-12-23 FC-ASYNC-01/02/03 implementation notes below.** FC-ASYNC-01 implemented the initial Stage 1 provider H2D async transfer-job primitive (`gpu::expert_transfer`, contract version 1), FC-ASYNC-02 performed provider assurance and RAMforge consumer integration, and FC-ASYNC-03 established the bounded multi-transfer lifecycle/failure/publication foundation without changing contract version 1. This does **not** authorize or imply scheduler/prefetch/overlap implementation, production readiness, or completion of Stage 5 pipeline enablement. Original readiness verdicts remain **NO-GO** for real SSD→RAM→VRAM overlap, performance and production readiness; manual validation remains **NOT TESTED**.
**Baseline:** forgeCORE public `main` at checkpoint 2 `d5528eb`/resolution update `73d2610` (initial baseline `635cc40`; code/contract `55166f9`; native 14 patches/29 files at `635cc40`); RAMforge independent proposal inspected read-only at `dc84cb1`/`f2d76ec` and preliminary comparison at `497d73a` (pin `55166f9`, native 13/29). **Manual validation:** **NOT TESTED**.

Cross-references: [`FORGECORE_ASYNC_ARCHITECTURE.md`](FORGECORE_ASYNC_ARCHITECTURE.md), [`NATIVE_TRANSFER_LIFECYCLE.md`](NATIVE_TRANSFER_LIFECYCLE.md), [`RESOURCE_OWNERSHIP_AND_COMPLETION.md`](RESOURCE_OWNERSHIP_AND_COMPLETION.md), [`PAGED_KV_SCOPE_AND_LIMITATIONS.md`](PAGED_KV_SCOPE_AND_LIMITATIONS.md), [`PROVIDER_COMPATIBILITY_DECISION.md`](PROVIDER_COMPATIBILITY_DECISION.md), [`RAMFORGE_PROVIDER_CONTRACT.md`](RAMFORGE_PROVIDER_CONTRACT.md).

This plan separates the mandated stages 0–5 and maps them to RAMforge's independently proposed phases (D0 design, C1 convergence, P0 separate adoption, I1 contract+adapter, I2 policy/job manager, I3 pipeline integration, V1 overlap validation, P1 production gate). Neither plan authorizes implementation.

## Stage overview and authorization boundary

| Stage | Objective | Owner split | Current status | Blocking prior decisions |
|---|---|---|---|---|
| **0 — Contract and baseline adoption** | Finalize shared contract semantics; resolve/record ownership; decide provider baseline adoption; define compatibility/migration requirements and acceptance criteria | Shared contract semantics (forgeCORE + RAMforge via Hub); RAMforge owns pin/adoption decision and native rebuild; forgeCORE owns provider contract/version/native manifest compatibility docs | **PROPOSED / NOT AUTHORIZED** (design only; adoption not performed) | Checkpoints 2–4 explicit acceptance; RAMforge adoption milestone; no excluded conflicts left implicit |
| **1 — Minimal native transfer lifecycle** | Provider additive async transfer-job contract and minimal H2D path: resource retention, validation, submission, completion observation, typed completion error, safe release, owned/leased pinned host source | forgeCORE owns provider implementation/tests; RAMforge owns policy-neutral adapter integration and verification | **NO-GO / NOT AUTHORIZED** | Stage 0 acceptance; provider baseline adoption if relying on `635cc40` fixes; contract version/public API approval; checkpoints |
| **2 — Device-to-device operations** | Additive D2D job semantics if scoped: same-device registered device buffers, source/dest retention, cross-stream event/fence dependencies, completion/failure, no atomic multi-block claim | forgeCORE provider; RAMforge consumer/scope decision (initial expert pipeline may exclude D2D) | **NO-GO / NOT AUTHORIZED** | Stage 1 accepted; D2D scope decision explicit; if paged-KV excluded, D2D stage outside first pipeline |
| **3 — Cancellation and drain** | Capability/request vs completion semantics, unsupported pending behavior, drain/shutdown handshake, outstanding retirement/quarantine, device-loss policy representation and fault-injection plan | Shared lifecycle/verification; forgeCORE provider semantics/safety; RAMforge stop-admission/drain/service policy | **NO-GO / NOT AUTHORIZED** | Stage 1/2 contract; explicit drain handshake agreement; hardware fault-injection/device-loss validation plan (`VG-02`) |
| **4 — Integration and validation** | RAMforge consumer integration, hardware validation, failure injection, concurrency/lifetime tests, completion-time accounting, operational diagnostics, real-model evidence where scoped | RAMforge integration/policy/hardware; forgeCORE provider support and API/ABI verification | **NO-GO / NOT AUTHORIZED** | Stage 1–3 accepted/validated; adopted provider baseline; failure-injection plan; completion-time accounting corrected/defined; excluded paths guarded |
| **5 — Pipeline enablement** | Real overlapped scheduler/pipeline integration, prefetch policy, real SSD→RAM→VRAM overlap enablement/measurement, production gate | RAMforge runtime/policy/hardware; forgeCORE only if provider changes required | **OUT OF SCOPE OF THIS DESIGN CAMPAIGN; explicitly NOT AUTHORIZED; separate future campaigns** | Stage 4 accepted; explicit separate authorization; overlap measurement protocol; all production/validation gates |

**Authorization rule:** completing Stage 0 documentation/design or this campaign changes none of the readiness verdicts. Each implementation stage needs explicit separate authorization and Hub coordination; no API/ABI/public contract is defined or implemented by this plan. The plan is intentionally minimal and reuse-first: Stage 1/2 should reuse existing R12.0 resources/streams/events/transfers/fences, existing `NativeStreamingRegistry` leases/retention/release completion, R15 safety/quarantine and existing callback/publication APIs where guarantees suffice. Any new native patch is justified only if an agreed guarantee cannot be implemented safely/non-invasively over the existing primitives; do not assume a patch is needed or permitted.

## Stage 0 — Contract and baseline adoption

**Required prior decisions / synchronization:** Checkpoint 2 boundary reconciliation with RAMforge (Q-01..Q-14, 12 boundary questions); Checkpoint 3 explicit convergence classifications for every shared contract element; RAMforge decision on provider baseline adoption (recommendation `ADOPTION REQUIRED BEFORE IMPLEMENTATION`; keep pin during design); explicit acceptance/exclusion of B1/B2/B3 scope with guards; completion-time accounting semantics; versioning/native-manifest compatibility; drain/device-loss/fault-injection plan; no code/API/ABI/pin/native change in design/Stage 0 docs-only decision unless separately authorized.

**forgeCORE-owned work:**
- Publish/finalize additive contract scope: job identity/epoch/generation, exact resource-generation binding, source/destination retention/lease semantics, validation/conflict rules, submission/completion/timeout/cancel-unsupported/error taxonomy, terminal observation idempotence, release vs destruction, publication separation, bounded history, completion-time accounting, version/native-manifest identification, explicit non-goals.
- Decide implementation architecture reuse: whether Stage 1 job layer sits above existing R12.0 `GpuRuntime`/`GpuTransfer`/event contracts + `NativeStreamingRegistry` leases/release completion, and whether any native patch is required; record exact evidence for chosen path.
- Define provider contract version constant/API compatibility plan as a proposal (no implementation; public types/signatures/ABI layout not frozen unless separately authorized).
- Define fail-closed provider guard for generic `Memory` sequence mutations when GPU paged-KV is active if pipeline will combine them (separate provider prerequisite milestone; not implemented in design campaign); document B1/B3 service/consumer constraints.
- Define validation/evidence matrix (CPU contract/unit, deterministic failure injection, RTX 3050 hardware normal/fault, real-model scope).

**RAMforge-owned work:**
- Explicitly acknowledge/accept forgeCORE provider semantics via Hub and update convergence register; resolve conflicts or accept conditions; own policy/job identity/epoch, admission/backpressure/queue limits, separate host/device budget ledgers, staging pool/read worker policy, publication gating on owner thread, service/supervisor drain/restart policy, and initial scope exclusions/guards.
- Decide and, if approved, execute a **separate** provider-baseline adoption/pin milestone targeting `635cc40` or verified equivalent: API/ABI diff review, manifest/verifier update for 14 patches/29 files, clean CPU/CUDA native rebuild, updated reference artifact expectations, workspace/hardware regressions and documentation. Do not mix old 13-patch native artifact/verifier with new provider code; if adoption declined, explicitly block implementation relying on corrected behavior or record bounded risk acceptance in a separate decision.
- Define scope guard/removal of reliance on populated-fork/generic-Memory workaround for new pipeline; decide Stage 2 D2D initial inclusion/exclusion; confirm demand-only baseline vs bounded speculative hints for future.

**Shared work / public API/native implications:** No public API/ABI/native patch in Stage 0; freeze semantic contract and acceptance criteria only. If later implementation chooses new public types/version constant/optional native patch, those require compatibility/migration notes and Hub coordination; breaking layout/ABI requires new version/contract.

**Validation requirements / exit criteria:**
1. Every shared contract matrix row explicitly classified and acknowledged by both owning conversations (no `AGREED` without explicit acceptance; no unresolved blocking row hidden). Checkpoint 3 convergence record/Hub readback.
2. Provider baseline decision recorded by RAMforge owner; if implementation relies on `635cc40` behavior, adoption/rebuild prerequisites complete or explicitly accepted limitation documented; no pin/native changes during design.
3. B1/B2/B3 and D2D initial-scope decisions explicitly accepted with guards/exclusions and follow-up owners; no reliance on excluded paths in planned first scope; B2 provider guard milestone defined if paged-KV will be combined with async jobs.
4. Versioning/native manifest compatibility, error taxonomy, accounting/completion-time facts, drain/device-loss/fault-injection and validation acceptance criteria agreed; manual validation status explicit (`NOT TESTED` until executed).
5. No implementation code/API/ABI/pin/native/model changes in Stage 0 beyond separately authorized adoption milestone, which itself must not implement async contract/pipeline.

**Blocking risks:** unresolved conflicts/ownership; relying on `55166f9` while designing against `635cc40`; borrowed host source lifetime gap (`FC-ASYNC-F01`); no completion-time accounting (`FC-ASYNC-F04`); ambiguous shutdown/drain semantics (`FC-ASYNC-F06`); unvalidated paged-KV/memory behavior; cross-workstream non-acknowledgment.

**Gate outcome:** At most enables a separately authorized Stage 1 implementation proposal. Does not authorize pipeline/overlap/production.

## Stage 1 — Minimal native transfer lifecycle

> **Implementation status (2026-12-23):** the additive provider primitive described below is locally implemented and tested in FC-ASYNC-01 (`gpu::expert_transfer`, contract version 1, owned pinned-host → owned-device H2D, retention/identity/cancel-unsupported/shutdown/accounting/bounded history) and is under independent assurance plus RAMforge consumer integration in FC-ASYNC-02. This is implementation evidence for the provider primitive only; RAMforge adapter integration, hardware fault-injection/device-loss matrix, Hub acceptance and production/overlap claims remain outstanding. The original stage text is retained as the planning/authorization record.

**Scope (only capabilities justified by agreed contract):** minimal additive provider async transfer-job path for **owned/leased pinned host source → owned device destination** on one runtime/device/owner thread; exact resource identity/generations; pre-submission validation with no side effects; explicit source/destination retention/leases across async interval; submission; targeted completion observation (`query`/`wait`/`wait_timeout`/fence if agreed) with idempotent terminal snapshot; typed error/terminal state (pre-submission rejection vs post-submission failed-retained/quarantine); completion-time submitted/completed/failed/unknown byte accounting; safe release/retention drop; bounded operation history; unsupported cancellation explicit while pending; no automatic publication/binding; no scheduler/queue policy/prefetch/overlap.

**Required prior decisions:** Stage 0 gate; agreed job identity/epoch/generation & retention semantics; stream/event ownership choice (provider-internal transfer stream vs caller-provided runtime-owned stream; completion fence exposure); source ownership rule (provider-owned pinned host buffer; borrowed host excluded); exact accounting field semantics; version manifest requirement; adopted provider baseline (`635cc40` or verified equivalent) if relying on fixes.

**forgeCORE-owned work:**
- Implement additive provider contract/version (public API/ABI proposal accepted for this stage; no raw CUDA/FFI exposures), job record/state machine/retention handle owning explicit source/dest resources/leases/retentions, validation, submission via existing R12.0 async path or justified native additive change, completion observation/error/safety/quarantine integration, completion-time accounting, bounded history/pruning, shutdown guard/drain hook for job handles (per agreed handshake), drop behavior (wait/leak fail-closed), tests/evidence.
- Keep existing synthetic/callback/R13/R14/R15 contracts unchanged; additive APIs only; document unsupported cancellation, no live overlap/performance claim.
- Resolve `FC-ASYNC-F01` (borrowed host lifetime/owned source retention), `F02` job identity/epoch, `F04` completion-time accounting (at least job-scoped submitted/completed/failed bytes; fix/exclude submission-time consumption counters), `F05` bounded operation history, `F06` shutdown semantics per agreement, `F07` event ownership validation if used for ordering; `F09` failure injection plan/limits documented.

**RAMforge-owned work:**
- Policy-neutral adapter integration over safe public APIs; map policy job identity/epoch to provider handle/generation; typed error mapping; owner-thread usage; host/device budget ledger mapping (reservation/commit/pending-retain until provider proof); source staging pool staging/reuse only after proof; no scheduler/prefetch policy yet; tests/regression with simulated policy job identities.
- If adoption approved earlier, pin/native verifier/reference artifact updated and regression suites green; otherwise implementation remains blocked/risk-accepted separately.

**Shared work / API/native implications:** Public additive provider contract/version and consumer adapter semantics; no breaking existing APIs/C layouts; possible additive native patch only if existing R12.0 primitives cannot satisfy agreed completion/accounting/cancellation/validation proof (justify with evidence; update manifest/clean replay/verifier/rebuild). Migration/compatibility notes for new contract version and native manifest.

**Validation requirements:**
- CPU/unit/contract tests: validation rejection no side effect; stale/duplicate/released identity rejection; explicit source/dest retention/lifetime across pending (`source cannot be mutated/released; borrowed host rejected`); submission not completion; completion only on proof; timeout leaves pending; idempotent repeated terminal observation no double release; pre-submission failure clean; post-submission failure retains/quarantines and latches safety (child-process/failpoint); destination never published; completion-time byte accounting not submission counters; bounded history; unsupported cancel leaves pending/retained; shutdown guard behavior per agreed contract.
- RTX 3050 hardware normal path: pinned host→device H2D parity/corruption detection/zero hidden copies or unexpected host staging accounting; event/fence ordering (transfer→compute via explicit fence where scoped, compute→transfer); resource retention/deferred release; repeated lifecycle/drop/wait; no leaks/residue on clean scope; record exact device/driver/toolchain/fixture; no overlap/performance claim.
- Failure-injection/device-loss paths not available -> explicitly documented limitations and NO production/overlap claim.

**Exit criteria:** Agreed Stage 1 contract implemented and validated on CPU tests + RTX 3050 for documented H2D single-owner scope; no unresolved high-severity safety bug in enabled scope; API/ABI/version compatibility verified; RAMforge adapter tests pass; logs/evidence committed; Hub updated; readiness still NO-GO for pipeline/overlap/production.

**Blocking risks:** source lifetime/borrowed host UAF; misuse of submission/timeout/cancel as completion; shutdown auto-drain invalidating handles; unbounded native history; relying on old pin; completion-time accounting misdesign; event ownership validation gap; no hardware fault/device-loss evidence.

## Stage 2 — Device-to-device operations

**Scope (conditional on Stage 0 scope decision):** additive same-device D2D job semantics between registered/owned device buffers (exact ranges/access/different underlying allocation), source/dest retention, cross-stream dependency via explicit event/fence (no hidden global sync), targeted completion/failure/retained semantics, same completion/error/accounting model as Stage 1. Cross-device/peer D2D remains unsupported; no atomic multi-block transaction; paged-KV copy/COW/fork model-level use is excluded from initial expert pipeline unless separately resolved. If RAMforge/forgeCORE agree D2D is not needed for initial pipeline, this stage is marked `OUT OF SCOPE` for first implementation and planned only for future device-residency work.

**Required prior decisions:** Stage 1 finished/accepted; explicit D2D initial inclusion/exclusion; whether D2D job reuses Stage 1 job abstraction and completion contracts; cross-stream dependency API expectations; no paged-KV COW/fork/D08 byte-rollback reliance.

**forgeCORE-owned:** Additive D2D job support over runtime-owned device resources with validation (device/runtime/range/access/views/same-device), source read/dest write retention, stream/event ordering, completion/failure/safety integration, accounting; reject cross-device/peer/conflicting/aligned violations before side effect; tests/evidence; keep existing paged-KV copy/COW behavior compatible.

**RAMforge-owned:** D2D job policy/admission/owner handles/budgets if in scope; scope guard keeping paged-KV COW/fork/populated-fork/generic Memory out of initial pipeline; adapter tests; if out of scope, document exclusion and no D2D claim.

**Shared/API/native:** additive D2D capability under same version or explicit capability/contract version; no public breaking change; reuse R12.0 D2D event/fence and R14 patterns; native patch only if justified.

**Validation/exit criteria:** CPU/contract conflict/validation tests; RTX 3050 D2D parity/corruption, cross-stream event/fence ordering (transfer↔compute/other transfer), retained source/dest until completion, timeout/failure retention/quarantine, repeated observation no double release, no leaks; no atomic batch/cross-device claim; explicit D2D scope/limitations documented; Stage 2 accepted only if in scope, otherwise explicit `OUT OF SCOPE` recorded.

**Blocking risks:** D2D ordering/fence misuse; hidden cross-stream race; paged-KV/pipeline scope creep; unbounded operations history; no hardware fault injection.

## Stage 3 — Cancellation and drain

**Scope:** formalize cancellation capability/request/completion semantics per operation class; current CUDA async class remains in-flight cancellation unsupported and pending/retained on request; implement explicit provider job drain/shutdown handshake agreed in Stage 0 (consumer stops admission, observes terminal proof; provider refuses unsafe shutdown while unresolved jobs/leases/retentions/quarantine, drains supported work or exposes retained/fail-closed status); container for future supported cancellation (only if separately designed/validated); device/context loss terminal fail-closed representation; bounded drain timeout semantics; no in-process reset/recovery; no hidden free on timeout.

**Required prior decisions:** Stage 1/2 implemented/accepted; agreed drain/shutdown handshake (who calls what, state during drain, timeout result, shutdown refusal vs forced fail-closed, retained/restart disposition); cancellation guarantee per class (initial scope no in-flight CUDA cancellation); device-loss policy (process restart terminal); hardware fault-injection/device-loss validation matrix (`VG-02`) and limitations; guard interactions with `Context`/GPU store/runtime shutdown and RAMforge supervisor/journal.

**forgeCORE-owned:**
- Add explicit cancellation request API/state semantics (proposed future implementation; currently pending cancel returns `CancellationUnsupported`; new job contract must clearly report unsupported vs request if API exists). For current CUDA class, ensure request/unsupported leaves pending/retained and never returns Cancelled/frees; completed/failed terminal idempotent; future supported cancellation requires proof/no-access/quarantine disposition and tests.
- Implement agreed drain/shutdown interaction: provider job handles registered with runtime/shutdown guard so explicit runtime shutdown refuses (e.g., `Busy`) while unresolved jobs/leases/retentions/quarantine remain unless an explicit safe provider drain path is agreed; Context/store teardown remains fail-closed/leak on failure; job drop waits/leaks fail-closed; clear retained/quarantine observations and restart requirement; bounded operation history.
- Add deterministic failure tests/child tests/failpoint hooks where possible; document hardware fault-injection/device-loss limits honestly; ensure no in-process recovery claim.

**RAMforge-owned:** stop admission/drain orchestration; request cancellation only per support; hold host/device charges/owners until provider terminal proof or fail-closed retained classification; bounded drain timeout leaves retained/charged and surfaces restart/next action; supervisor/journal no replay of unknown/interrupted jobs; operator diagnostics; do not treat shutdown/failed cleanup as completion proof; journal/restart policy explicit (unknown jobs → failed/unknown, new epoch after restart).

**Shared/API/native:** cancellation/drain handshake semantics and observable fields; additive public contract/version rules; no breaking changes; possible native patch only if required for shutdown/cancellation/validation behavior (justify/rebuild/verify manifest). No new cancellation support claimed without separate design/hardware validation.

**Validation/exit criteria:** CPU/contract tests for cancel request on pending (unsupported reported, state pending/retained, no free/publish), completed/failed cancel idempotence, drop pending wait/leak-fail-closed, drain timeout retained/charged, shutdown refusal with unresolved jobs, cleanup failure fail-closed, device-loss/quarantine observation/restart requirement, no double release/leak; child-process failure latch tests; RTX 3050 normal-path shutdown/drain/job lifecycle tests plus available failure injection (document unavailable hooks); no live in-flight cancellation hardware claim; drain/device-loss policy and limitations agreed/recorded; Hub updated. Readiness remains NO-GO for pipeline/overlap/production.

**Blocking risks:** cancellation request mistaken for completion; shutdown auto-drain invalidating handles; free after timeout/unsupported; drain deadlock/leak; hardware fault/device-loss evidence absent; supervisor/journal restart semantics; quarantine resource retention.

## Stage 4 — Integration and validation

**Scope:** RAMforge consumer integration of Stages 1–3 contract into policy-neutral adapter and then job manager/policy layers (RAMforge-owned); real hardware/failure-injection/concurrency/lifetime validation for enabled scope; completion-time accounting; operational diagnostics; real-model validation where scoped; no overlap enablement claim yet. This stage corresponds to RAMforge I1/I2/I3 integration parts, depending on their separate authorizations.

**Required prior decisions:** Stage 1–3 provider contract accepted/validated; Stage 0 adopted provider baseline/native manifest; RAMforge policy decisions (queues/budgets/backpressure/coalescing/publication gating/restart policy; Q-RF-01..06 as applicable); failure-injection/device-loss test matrix and hooks/limitations; excluded paths guarded/unreachable; real-model test scope/artifacts available (no downloads/copies unless separately authorized).

**forgeCORE-owned:** Provider regression support/API/ABI verification; resolve/verify Stage 1–3 provider findings relevant to enabled scope (`F01`–`F10`); run/record provider CPU+RTX suites at adopted pin/manifest; investigate/fix any provider defect via separate authorized implementation (outside this design campaign); provide native observation/diagnostic facts and documentation; ensure existing synchronous/callback/R13/R14/R15 contracts/regressions preserved.

**RAMforge-owned:** Implement policy-neutral adapter then job manager/cache/budget/supervisor integration (only under separate authorized implementation missions); map provider typed errors/observations to separate host/device ledgers and job/state diagnostics; enforce single-owner context/publication gate; implement drain/shutdown/restart orchestration; failure injection/concurrency/lifetime tests (staging/transfer/commit/publication/drain, stale generations, retention/budget residue, excluded path guards); hardware validation on RTX 3050 fixture/real-model scope; record exact commands/results/limitations and manual validation status; no hidden fallback/overlap/performance claim.

**Shared/API/native:** Compatibility/migration proof for adopted provider contract version and native manifest; joint failure/error mapping and diagnostic field semantics; Hub contract/status/evidence updates; no unsupported version combination accepted; no breaking changes without new contract version/coordination.

**Validation requirements / exit criteria:**
1. Provider contract implementation tests and hardware evidence pass for enabled scope; old contract regressions remain green; adopted provider native manifest verified (14 patches/29 files or chosen verified equivalent), no mixed 13/14 artifact.
2. RAMforge adapter/job manager tests pass: validation/conflict/queue/bounds/backpressure/budget/reservation/commit/pending-release/quarantine, coalescing exact identity/generation, stale/mismatched rejection, no hidden fallback/CPU substitution; completion-time accounting consistent with provider facts and separate ledgers; failure injection/no residue on deterministic cases; hardware failure tests recorded or explicit gaps keep overlap/production gate NO-GO.
3. Single-owner publication/binding after completion proof+validation works with rollback/fail-closed; excluded B1/B2/B3/D08 paths guarded/unreachable in initial pipeline; no concurrent cross-thread group mutation; no paged-KV native cell copy/generic Memory surgery reliance.
4. End-to-end fixture/real-model functional parity on supported CPU/available RTX scope; no overlap/performance claim from functional validation; manual validation `NOT TESTED` unless separately executed/recorded.
5. Operational diagnostics/drain/shutdown/restart behavior validated for enabled scope; unresolved high-severity findings/blockers recorded with owner; Hub/contract register/evidence synchronized.

**Gate outcome:** At most establishes contract implementation + integration functionally validated for non-overlapped scope. Does not authorize Stage 5 overlap/pipeline enablement or production claim.

**Blocking risks:** policy/provider mismatch on completion/accounting/error semantics; incomplete failure injection/device-loss evidence; unguarded excluded paths; provider fixes missing at adopted pin; resource/budget residue under failure; real-model evidence availability; false performance/overlap inference from functional tests.

## Stage 5 — Pipeline enablement (outside this campaign; not automatically authorized)

**Scope:** future overlapped scheduler/pipeline integration, prefetch/overlap policy, real SSD→RAM→VRAM overlap enablement/measurement, throughput/interference evaluation, production-readiness gate/endurance/manual validation. This is explicitly **OUT OF SCOPE of the current design campaign and not authorized** by completion of Stages 0–4 or this design; requires separate explicit missions, Hub coordination and gate reviews (RAMforge I2/I3/V1/P1 and any forgeCORE provider changes as applicable).

**Required prior decisions / gates:** Stage 4 complete with no unresolved high-severity blockers in enabled scope; explicit separate authorization for scheduling/pipeline/overlap; provider/native baseline verified; overlap measurement protocol (`VG-04`) defined and approved; failure-injection/device-loss/cancellation validation (`VG-02`) or documented limitations bounding claims; real-model evidence plan (`VG-03`); production/endurance/soak/manual validation requirements; no unresolved conflicts/exclusions violated by enabled scope.

**forgeCORE-owned (future, only if separately authorized):** any provider API/native changes required for overlap/scheduler support or measurement evidence, with full additive contract/version/manifest/validation process; provider regression/support for overlap evidence; no policy moved into provider.
**RAMforge-owned (future):** scheduler/queue/priority/prefetch/overlap policy, integrated runtime pipeline, backpressure/publication gating, supervisor/diagnostics, overlap measurement protocol and hardware evidence, production/operator docs/manual validation; no unsupported model/dtype/device claims.
**Shared:** versioned contract/evidence/governance, explicit readiness gate decisions, bounded claims, non-authorization until gates pass.

**Validation requirements / exit criteria (future gate; currently NO-GO):** overlap demonstrated by event/fence ordering/timeline not wall-clock speculation alone; no hidden global synchronizations/copies; numerical parity/corruption tests; memory/budget/resource residue zero on clean shutdown; failure/rollback/cancellation/device-loss behavior validated for enabled scope or claims restricted accordingly; bounded history/soak acceptance (`D11`); manual validation executed/recorded separately or remains NOT TESTED and claims bounded; exact validated models/dtypes/architectures/devices/contexts/settings and raw vs statistical performance claims; Hub/cross-repo register/version/manifest synchronized and explicitly acknowledged. Production readiness only if all gates pass and separately approved—currently **NO-GO**.

**Explicit statement:** Stage 5 is not authorized, not started, and no pipeline/scheduler/prefetch/overlap code or speculative API is created by this design plan. Completing the design or adopting the provider baseline does not make the pipeline **GO**.

## Convergence addendum (2026-12-19, mutually acknowledged design conditions)

The three Stage 0/1 resolutions recorded in `docs/RAMFORGE_PROVIDER_CONTRACT.md`
§5A/§6 are mutually accepted with conditions at design/planning level
(RAMforge final acceptance `1305190395c230cf9a2afc51ffff2f4dee28d184`, issue #16
`#issuecomment-7873321450`): (1) source staging uses provider runtime-minted
`HostPinned` buffer handles allocated/pooled under RAMforge host-budget/
read-worker/pool policy, with the job retaining exact source handle/generation/
read lease until completion/failure; borrowed external host slices and legacy
raw staging buffers are excluded from first async job contract; (2) explicit
provider shutdown refuses `Busy` while unresolved new-contract jobs/retentions
exist; RAMforge stops admission, drains and observes terminal proof, timeout
leaves retained/refused, no auto-drain or handle invalidation as completion
proof, process restart on quarantine/device loss; (3) first-contract scope is
H2D expert transfer only, with generic D2D job semantics explicitly OUT OF
SCOPE for initial pipeline/first contract (conditional future stage only).
These conditions remain Stage 0 implementation prerequisites; they do not
authorize implementation and readiness verdicts remain unchanged
(implementation/pipeline/overlap/production NO-GO; manual validation NOT
TESTED).

