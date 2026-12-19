# Design results — forgeCORE provider async architecture

**Campaign:** `ASYNC-PIPELINE-ARCHITECTURE-DESIGN-2026-12-19` (forgeCORE workstream)  
**Date:** 2026-12-19  
**Status:** **CHECKPOINT 2/3 — INDEPENDENT PROPOSAL + BOUNDARY RECONCILIATION; SHARED CONTRACT NOT YET EXPLICITLY ACCEPTED BY BOTH OWNERS.** Final convergence/Hub state to be updated after RAMforge response; this record never claims agreement without explicit acknowledgment.  
**Manual validation:** **NOT TESTED** (design/documentation/coordination only).

## 1. Baseline and repository state

| Item | Observed value |
|---|---|
| forgeCORE starting public `main` | `635cc40de1f7661694439f9933b3e6122aa7c35c` (tree `64494bc057ffc7ce4467f57589619910d2ad0e08`) |
| forgeCORE code/contract baseline | `55166f98327187c45be245c7b734e90555ab2192` (tree `b553a9d2b781b3328baf583a88a68d48a0f099df`) |
| Campaign branch/worktree | `campaign/async-pipeline-architecture-design` in `/tmp/opencode/forgeCORE-async-pipeline-design`, branched from public `main` `635cc40` |
| forgeCORE public commits pushed in campaign | Checkpoint 1 proposal `fe7bb2efc0de59d41c35396fd2b084b581fc2ed4` (`docs(async): publish independent provider architecture and lifecycle proposal`); checkpoint 2 docs/commit recorded below after push |
| RAMforge public `main` inspected read-only | Start `49b25214df0058e1ce81e680a4f1c01e24190ead`; RAMforge independent architecture proposal at `dc84cb1c407ef203de552696f7566408e9e75de2` + docs addendum `f2d76ece7b831c63f99421df3e448752f9d72bd2` |
| RAMforge forgeCORE pin | `55166f98327187c45be245c7b734e90555ab2192` unchanged; no RAMforge source/issue/Project edit by forgeCORE |
| Native upstream pin | `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` unchanged |
| Native series | forgeCORE public `635cc40`: **14 patches / 29 files** (patch 0014); RAMforge pin `55166f9`: **13 patches / 29 files** |
| Preserved local state | Original local forgeCORE `main` `33765e3244c8e33b4dc66cebc79a583768666c19` + dirty roadmap untouched; all prior worktrees/branches preserved; no code/tests/fixtures/patches/pins/build config changed |
| Hub records | Shared parent `PVTI_lAHOBCifs84BwXpczhTEUfs` (In Progress); forgeCORE issue #6/item `PVTI_lAHOBCifs84BwXpczhTEVJw`; RAMforge issue #15/item `PVTI_lAHOBCifs84BwXpczhTEUVs`, handoff issue #16/item `PVTI_lAHOBCifs84BwXpczhTEbhA` |

## 2. Deliverables

Created under `docs/`:
- `FORGECORE_ASYNC_ARCHITECTURE.md` — provider/consumer boundary, existing-primitive evidence map, proposed thin job architecture, H2D/D2D/stream/event/failure/observability/compatibility model, open questions.
- `NATIVE_TRANSFER_LIFECYCLE.md` — implementation facts vs proposed state machine, submission/completion/cancellation/timeout/partial/rollback/retention/retirement semantics, provider findings `FC-ASYNC-F01..F10`.
- `RESOURCE_OWNERSHIP_AND_COMPLETION.md` — allocation identity, borrowing incl. borrowed-host async lifetime gap, generations, leases/in-flight retention, completion abstraction mapping, logical release vs physical destruction, quarantine/completion guarantees and evidence classifications.
- `PAGED_KV_SCOPE_AND_LIMITATIONS.md` — three explicit decisions B1/B2/B3 with state/evidence/implications/dependency/follow-up/owner.
- `PROVIDER_COMPATIBILITY_DECISION.md` — `55166f9` vs `635cc40` capability matrix and **`ADOPTION REQUIRED BEFORE IMPLEMENTATION`** recommendation with rebuild/validation steps; no pin change.
- `RAMFORGE_PROVIDER_CONTRACT.md` — provider/consumer responsibilities, shared matrix with five allowed classifications, Q-01..Q-14 forgeCORE answers, 12 boundary questions, convergence status.
- `IMPLEMENTATION_PHASE_PLAN.md` — stages 0–5 with owner split, dependencies, API/native implications, validation, exit criteria, explicit non-authorization; maps to RAMforge D0/C1/P0/I1–I3/V1/P1.
- `DESIGN_EVIDENCE_INDEX.md` — revisions, source refs, test/hardware inventory/evidence classes, document traceability, gaps.
- `adr/0002-async-provider-contract-design.md` — proposed design ADR (not jointly accepted contract).
- Updated `docs/README.md` index, remaining documentation index/roadmap/readiness cross-reference updates and `docs/evidence/ASYNC_PIPELINE_ARCHITECTURE_DESIGN_2026-12-19/` (README/results/validation logs).

## 3. Key provider findings and decisions

- **Existing provider baseline is synchronous/targeted only:** R12.0 runtime/transfers, R13 async operation handles/fences, R14 deferred-release/copy/COW, R15 safety/quarantine and callback-scoped demand exist, but there is no general async host-staged transfer job contract. Details/evidence in `FORGECORE_ASYNC_ARCHITECTURE.md`, `DESIGN_EVIDENCE_INDEX.md`.
- **Gaps found and recorded (not fixed):** borrowed `GpuExternalHostBuffer` slice has no async transfer lifetime (`FC-ASYNC-F01`); no job/context epoch identity (`F02`); pending cancel returns `CancellationUnsupported` with no request/completion state (`F03`); submission byte counters vs completion-time accounting gap + enqueue-time async consumption counters (`F04`); native `operations` history retained until runtime destroy (`F05`); explicit runtime shutdown auto-drains pending transfers and invalidates handles to `Shutdown` rather than job completion proof (`F06`); context event ownership validation gap (`F07`, `FC-STAB-D05`); paged-KV `D01`/`D02`/`D03`/`D08` scope limits (`F08`); no hardware fault injection/device-loss (`F09`); legacy staging engine single-in-flight/raw external-pointer batch helper boundary (`F10`).
- **Paged-KV:** B1 populated model-level fork **explicitly excluded from first pipeline** (native `paged_kv_set_sequence` requires committed cells == token count; only empty fork validated; RAMforge workaround outside guarantee); B2 generic `Memory` surgery while GPU paged-KV active **explicitly excluded from first pipeline** (provider conflict/unresolved D02; fail-closed guard is a separate provider prerequisite before combining paged-KV with async jobs); B3 native single-call group atomicity **explicitly excluded from first pipeline** (initial single-owner serialization/publication; separate native atomicity milestone if concurrency widened). Exclusions do not resolve the blockers.
- **Baseline compatibility:** `ADOPTION REQUIRED BEFORE IMPLEMENTATION`; `55166f9` lacks stabilization fixes and native patch 0014; designing against `635cc40` and implementing on `55166f9` is blocked; separate RAMforge adoption/native rebuild/verification milestone required before implementation relying on corrected behavior. Adoption alone does not authorize implementation.

## 4. Cross-workstream convergence status (checkpoint 2)

- **Inputs:** forgeCORE independent proposal (this campaign); RAMforge independent proposal `docs/research/ASYNC_PIPELINE_ARCHITECTURE_DESIGN_2026-12-19/` at `dc84cb1`/`f2d76ec` with Q-01..Q-14 and boundary register; prior reconciliation `CROSS_REPOSITORY_ASYNC_READINESS_RECONCILIATION_2026-12-19`.
- **Aligned directions observed:** both preserve high-level ownership split; both distinguish submission/completion/cancel-request/cancel-completion/logical release/physical destruction/failure-retention; both propose initial single-owner scope and exclusions for populated fork/generic Memory/cross-thread mutation/paged-KV COW rollback; both recommend keeping pin `55166f9` during design and a separate adoption phase before implementation; both mark hardware fault/device-loss/cancellation/overlap/production claims NO-GO/untested.
- **Classifications:** high-level existing ownership split is `AGREED` (existing Hub ADR boundary); all new shared contract matrix elements remain `UNRESOLVED` until explicit mutual acceptance; populated model fork and generic `Memory` surgery rows remain `CONFLICT` (existing RAMforge workaround vs provider blocker, despite both proposals excluding them from initial async scope). No `AGREED` is claimed for new contract semantics without explicit acknowledgement. Detailed matrix in `RAMFORGE_PROVIDER_CONTRACT.md`.
- **Checkpoints:** Checkpoint 1 independent provider proposal published (`fe7bb2e`) and RAMforge Checkpoint 1 proposal inspected; Checkpoint 2 boundary reconciliation and phase plan published (`d5528eb`), including direct Q-01..Q-14 answers. RAMforge published preliminary Checkpoint 3 comparison at public `main` `497d73a` (docs commit `497d73aab8df1985f6fe39fd0163b5c239c80471`): existing ownership `AGREED`; completion/cancellation/error-retention/accounting/publication/device-loss/versioning/baseline-adoption broadly preliminary `AGREED WITH CONDITIONS`; B1/B2/B3/COW provisionally `OUT OF SCOPE` for initial pipeline (underlying blockers/workaround conflict remain open); host staging ownership, shutdown/drain handshake and D2D initial scope preliminary `UNRESOLVED`. forgeCORE accepts conditions/provisional exclusions and proposed concrete resolutions in `RAMFORGE_PROVIDER_CONTRACT.md` §5A (provider runtime PinnedHost buffer handles under RAMforge pool/budget/worker policy with job retention; explicit shutdown refusal/Busy until consumer-drained job terminal proof, timeout retained/refused, no auto-drain completion; H2D-only first contract with D2D explicitly out of initial scope). Those three resolutions await RAMforge explicit final acknowledgment; Checkpoint 3/4 final status is not claimed until recorded.
- **Open functional decisions:** D2D initial scope vs conditional later; provider-internal vs runtime-owned transfer stream/event ownership; exact runtime vs registry lease integration in job handle; shutdown/drain handshake (refuse Busy vs explicit drain API) and timeout/restart reporting; completion-time accounting fields/bounded history; provider adoption phase target/authorization; B1/B2 conflict resolution/guards and B3 serialization acceptance; B2 separate provider guard milestone.

## 5. Readiness verdicts (unchanged by design completion)

| Capability | Verdict | Rationale |
|---|---|---|
| Bounded asynchronous architecture design | **GO WITH PREREQUISITES** | Independent provider architecture, lifecycle/completion model, cost/evidence trace, paged-KV decisions, compatibility decision, matrix/phase plan published; prerequisites are explicit and implementation remains unauthorized. |
| Async contract implementation | **NO-GO** | No shared contract explicitly accepted yet; no implementation; provider baseline adoption required; findings F01–F10/completion-time accounting/drain/cancellation semantics unresolved; hardware failure injection and device-loss evidence absent. |
| Pipeline implementation | **NO-GO** | All above plus no scheduler/queue/backpressure policy implementation/validation, no pipeline prototype, no overlap evidence. |
| Real SSD → RAM → VRAM overlap | **NO-GO** | No contract/pipeline implementation, no overlap measurement protocol/evidence; requires separate future authorization/gates. |
| Production readiness | **NO-GO** | Only design documentation; manual validation NOT TESTED; failure/device-loss/endurance/performance evidence absent. |

A completed design document or Hub status update does not authorize implementation; any future implementation/validation requires separate explicit authorization and gated phase reviews.

## 6. Validation performed (design-only)

- Documentation/coordination only: relative Markdown links checked with `sh scripts/check-docs.sh` (final count in validation log `validation_docs_links.log`); design docs links resolved; no code/tests/API/ABI/native/model changes (`git diff --name-only` restricted to `docs/` and documented evidence; final validation log records exact files).
- No `cargo test`/check/build/native verifier/hardware/model runs executed in this design campaign; existing runtime/suite counts cited in `DESIGN_EVIDENCE_INDEX.md` are historical committed evidence at exact revisions, not rerun. Native manifest was inspected read-only; no patch/build change.
- Manual validation **NOT TESTED**.

## 7. Commit/push/Hub record

- Public history: `635cc40..fe7bb2e` checkpoint 1 provider proposal pushed fast-forward to `NeonMC23/forgeCORE` `main`; checkpoint 2 docs/ADR/roadmap/results/evidence commit(s) pushed fast-forward with exact final HEAD recorded in Hub/issue #6 comment and validation log.
- Hub: shared parent `PVTI_lAHOBCifs84BwXpczhTEUfs` In Progress; forgeCORE issue #6/item `PVTI_lAHOBCifs84BwXpczhTEVJw`; RAMforge #15/#16 notified with provider response/handoff; Hub README/current-state/journal/contract-register note updated without registering proposed contract as implemented public contract.
- No RAMforge/Studio/root/llama.cpp source changes, no pin change, no model downloads/copies/conversions.
