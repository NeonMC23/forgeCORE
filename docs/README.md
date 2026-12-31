# forgeCORE documentation index

This index defines which documents are authoritative for the current tree,
which are historical evidence, and how project-state documentation is updated
after each milestone.

## Document classes

- **Current** — describes the repository as it exists today. Update in the same
  change that alters behavior, tooling or validation.
- **Current reference** — stable design/ownership record for a subsystem.
- **Planned** — roadmap/planning; explicitly not a claim of implemented state.
- **Historical snapshot** — dated evidence/report; keep content as written and
  add a dated note rather than rewriting it to look current.

## Current entry points

| Document | Class | Purpose |
|---|---|---|
| [`README.md`](../README.md) | Current | Repository entry point, layout, quickstart and verified status summary |
| [`docs/VERIFICATION.md`](VERIFICATION.md) | Current | Local verification commands, test categories, fixtures, native/CUDA checks, CI |
| [`docs/NATIVE.md`](NATIVE.md) | Current reference | Pinned llama.cpp build/patch runbook, backends, fixture generation |
| [`docs/PROJECT_STATE.md`](PROJECT_STATE.md) | Current reference (with dated historical sections) | Capability inventory, native baseline, validation evidence and limitations |
| [`docs/INTEGRATION.md`](INTEGRATION.md) | Current reference | forgeCORE/RAMforge/Studio responsibilities and consumed interfaces |
| [`docs/GGUF_OWNERSHIP.md`](GGUF_OWNERSHIP.md) | Current reference | Deliberate forgeCORE/RAMforge GGUF reader split and follow-up decision |
| [`docs/MAPPING_LIFECYCLE.md`](MAPPING_LIFECYCLE.md) | Current reference | Native mapping identity, generation and invalidation guarantees |
| [`docs/RESIDENCY_VALIDATION.md`](RESIDENCY_VALIDATION.md) | Current reference | Controlled page-residency experiment method and caveats |
| [`docs/EXPERT_BOUNDARY.md`](EXPERT_BOUNDARY.md) | Current reference | Static routed-expert host-slab binding, pre-layer actual-demand boundary, and R11.8 callback-scoped dynamic external expert streaming |
| [`docs/PAGED_KV.md`](PAGED_KV.md) | Current reference | R11.7 native external paged-KV execution, R11.6 copy/repack bridge, R11.8 unified observations, R12.4 CUDA paged-KV, validation and non-claims |
| [`docs/PAGED_KV_POPULATED_FORK.md`](PAGED_KV_POPULATED_FORK.md) | Current reference (FC-PAGED-FORK-01, 2026-12-27; validated 2026-12-31) | Additive atomic populated model-level GPU paged-KV sequence fork contract, native patch 0015/ABI, Rust mirror coherence, compatibility and limitations |
| [`docs/PAGED_KV_MUTATION_INTEGRITY.md`](PAGED_KV_MUTATION_INTEGRITY.md) | Current reference (FC-PAGED-KV-B2, 2026-12-28; validated 2026-12-31) | Mutation-path inventory, generic Memory/legacy-bridge/state-IO fail-closed guards, native/mirror coherence observations, compatibility and validation evidence |
| [`docs/NATIVE_EXPERT_GROUP_ATOMICITY.md`](NATIVE_EXPERT_GROUP_ATOMICITY.md) | Current reference (FC-PAGED-KV-B3, 2026-12-28; validated 2026-12-31) | Native patch 0016 single-call expert group bind/replace/unbind transaction, staged Rust prepare/commit and fail-closed outcome verification, compatibility, validation evidence |
| [`docs/PAGED_KV_COW_BYTE_TRANSACTIONS.md`](PAGED_KV_COW_BYTE_TRANSACTIONS.md) | Current reference (FC-PAGED-KV-D08, 2026-12-28; validated 2026-12-31; D09 scratch-pool update) | Provider paged-KV copy/COW destination-byte transaction: device-local pre-image staging, dirty-range verified restoration, fail-closed quarantine, `FailedRolledBack` safety, ownership/stats implications and validation evidence |
| [`docs/PAGED_KV_TRANSACTIONAL_SCRATCH.md`](PAGED_KV_TRANSACTIONAL_SCRATCH.md) | Current reference (FC-PAGED-KV-D09, 2026-12-31; CPU/CUDA/RTX 3050 validated; D10 pressure update note) | Bounded per-session transactional scratch pool: exclusive leases, stale-content staging guards, memory/cache accounting, allocation-failure handling, fail-closed non-recycling, additive observation/cache-limit APIs, preserved D08 semantics and validation evidence |
| [`docs/PAGED_KV_PRESSURE_RECLAMATION.md`](PAGED_KV_PRESSURE_RECLAMATION.md) | Current reference (FC-PAGED-KV-D10, 2026-12-31; CPU/CUDA workspace validated) | Pressure-aware reclaim-and-retry of idle scratch buffers on typed OOM only: bounded single retry, device/placement matching, lock-free allocator/drop path, active/forgotten/quarantine exclusions, additive observation counters and validation evidence (no real allocator-OOM/perf claim) |
| [`docs/CUDA_EXPERT_DEMAND_STREAMING.md`](CUDA_EXPERT_DEMAND_STREAMING.md) | Current reference | 2026-12-19 callback-scoped CUDA external-expert demand upload/binding contract, rollback/completion lifecycle, native fallback/coverage counters, validation evidence and limitations |
| [`docs/REAL_MOE_CUDA_COMPATIBILITY.md`](REAL_MOE_CUDA_COMPATIBILITY.md) | Current reference (audit finding) | REAL-MOE-CUDA-VALIDATION audit of the `55166f9` contract against real local MoE requirements, RAMforge inventory blockers, synthetic architecture/dtype hardware probes, non-claims and next steps |
| [`docs/ENGINEERING_STABILIZATION_AUDIT.md`](ENGINEERING_STABILIZATION_AUDIT.md) | Current audit record (2026-12-19) | ENGINEERING-STABILIZATION-HARMONIZATION findings baseline, native traces, evidence classifications, RAMforge contract audit, severity and deferred blockers |
| [`docs/ENGINEERING_STABILIZATION_REMEDIATION.md`](ENGINEERING_STABILIZATION_REMEDIATION.md) | Current audit record (2026-12-19) | Corrections for FC-STAB-001..014, regression evidence, native patch 0014, deferred findings and current validation summary |
| [`docs/ASYNC_PIPELINE_READINESS.md`](ASYNC_PIPELINE_READINESS.md) | Current readiness assessment (2026-12-19) | Readiness verdict for future asynchronous SSD→RAM→VRAM expert pipeline: reliable primitives, corrections, missing guarantees/contracts, RAMforge dependencies and prerequisites |
| [`docs/CROSS_REPOSITORY_CONTRACT_MATRIX.md`](CROSS_REPOSITORY_CONTRACT_MATRIX.md) | Current reference (2026-12-19) | Cross-repository contract matrix: provider/consumer revisions, verified semantics, evidence class, limitations and open questions |
| [`docs/adr/0001-engineering-stabilization-async-readiness.md`](adr/0001-engineering-stabilization-async-readiness.md) | Architecture decision record (2026-12-19) | Accepted decision: stabilization boundaries, no API/pin change, async-pipeline readiness **Go with prerequisites / No-Go for implementation today** |
| [`docs/FORGECORE_ASYNC_ARCHITECTURE.md`](FORGECORE_ASYNC_ARCHITECTURE.md) | Design proposal (2026-12-19; not implemented) | forgeCORE provider-side architecture for future async expert pipeline: boundaries, evidence map, proposed thin job layer, H2D/D2D semantics, failure/shutdown/observability/versioning |
| [`docs/NATIVE_TRANSFER_LIFECYCLE.md`](NATIVE_TRANSFER_LIFECYCLE.md) | Design proposal (2026-12-19; not implemented) | Existing transfer facts vs proposed state machine, submission/completion/cancellation/timeout/partial/retention/retirement semantics, provider findings `FC-ASYNC-F01..F10` |
| [`docs/RESOURCE_OWNERSHIP_AND_COMPLETION.md`](RESOURCE_OWNERSHIP_AND_COMPLETION.md) | Design proposal (2026-12-19) | Identity/generations/borrowing/leases/in-flight retention/completion model mapping/logical release vs destruction/quarantine evidence |
| [`docs/RAMFORGE_PROVIDER_CONTRACT.md`](RAMFORGE_PROVIDER_CONTRACT.md) | Design proposal / convergence matrix (2026-12-19; not agreed contract) | Provider/consumer responsibilities, shared contract matrix with five classifications, Q-01..Q-14 answers, 12 boundary questions, convergence status |
| [`docs/PAGED_KV_SCOPE_AND_LIMITATIONS.md`](PAGED_KV_SCOPE_AND_LIMITATIONS.md) | Design scope decision (2026-12-19; 2026-12-27/28 implementation notes; 2026-12-31 validation update) | Explicit initial-scope decisions/evidence/follow-up for populated model paged-KV fork, generic `Memory` surgery, native single-call group atomicity, destination-byte rollback; B1/B2/B3/D08/D09/D10 implemented and validated to documented scope; raw-FFI limits remain open |
| [`docs/PROVIDER_COMPATIBILITY_DECISION.md`](PROVIDER_COMPATIBILITY_DECISION.md) | Design decision (2026-12-19) | `55166f9` vs `635cc40` capability matrix, `ADOPTION REQUIRED BEFORE IMPLEMENTATION` recommendation, native rebuild/validation requirements; no pin change |
| [`docs/IMPLEMENTATION_PHASE_PLAN.md`](IMPLEMENTATION_PHASE_PLAN.md) | Planned (design proposal; not authorized) | Future stages 0–5 with ownership, dependencies, API/native implications, validation/exit criteria and explicit non-authorization |
| [`docs/DESIGN_EVIDENCE_INDEX.md`](DESIGN_EVIDENCE_INDEX.md) | Design evidence index (2026-12-19) | Source/test/hardware evidence references, classifications, document traceability, RAMforge read-only inputs and evidence gaps |
| [`docs/adr/0002-async-provider-contract-design.md`](adr/0002-async-provider-contract-design.md) | Design ADR (PROPOSED; not jointly accepted contract) | Proposed provider design decisions, exclusions, baseline adoption prerequisite, stage gates and non-authorization |
| [`docs/STREAMING_EXECUTION.md`](STREAMING_EXECUTION.md) | Current reference | R11.8/R11.9 unified CPU streaming execution architecture/API, lifecycle, validation evidence and limitations |
| [`docs/R11_9_CPU_COMPLETION.md`](R11_9_CPU_COMPLETION.md) | Current reference | R11.9 complete CPU architecture, seven-combination matrix, all-three Qwen2MoE fixture, lifecycle/cancellation guarantees, benchmarks and real-model limits |
| [`docs/R12_0_GPU_ARCHITECTURE.md`](R12_0_GPU_ARCHITECTURE.md) | Current reference | R12.0 provider-neutral GPU/device execution foundation, safe API, native driver layer, real CUDA validation, benchmark evidence, blocked toolkit build and non-claims |
| [`docs/R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md`](R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md) | Current reference (COMPLETE via R12.1.1) | R12.1 CUDA native backend build/load pipeline, explicit R12.0↔ggml device mapping/ownership/resource contracts, safe backend session/host bridge and execution proof |
| [`docs/R12_1_1_CUDA_ENABLEMENT.md`](R12_1_1_CUDA_ENABLEMENT.md) | Current reference (COMPLETE, historical) | R12.1.1 toolchain discovery/verification, clean CUDA build, backend load, real native ggml CUDA GPU execution, parity, benchmark and evidence |
| [`docs/R12_2_CUDA_DENSE_STREAMING.md`](R12_2_CUDA_DENSE_STREAMING.md) | Historical snapshot (R12.2 scope; preserved) | Shared native streaming resources, patch 0009, CUDA external dense-device registration/direct consumption, parity/lifecycle/benchmark, capability matrix and R12.3/R12.4 boundary as of R12.2 |
| [`docs/R12_3_CUDA_EXPERT_STREAMING.md`](R12_3_CUDA_EXPERT_STREAMING.md) | Historical snapshot (R12.3 scope; preserved) | Patch 0010, shared resource reuse, external immutable routed CUDA expert registration, atomic group selection/replacement, direct native `MUL_MAT_ID` consumption, model-level tiny-qwen2moe proof, parity/lifecycle/benchmark, capability matrix and R12.4 boundary as of R12.3 |
| [`docs/R12_4_CUDA_PAGED_KV_ATTENTION.md`](R12_4_CUDA_PAGED_KV_ATTENTION.md) | Current reference (COMPLETE for R12.4 scope) | Patch 0011, CUDA custom-op callback, direct external-page store/attention kernels, llama `paged_cuda` mode, standalone/model `GpuPagedKv` APIs, GQA/causal prefill-decode-append, multi-sequence/COW/lifecycle, tiny-qwen2moe and real Qwen2.5-1.5B validation, benchmark, capability matrix and RAMforge handoff |
| [`docs/R13_CUDA_ASYNC_EXECUTION.md`](R13_CUDA_ASYNC_EXECUTION.md) | Current reference (COMPLETE for R13 scope) | Patch 0012 explicit R12.0↔ggml CUDA event/fence interop, targeted waits, async dense/expert/paged-KV handles, host-file staging, model-level Context completion fences, validation/evidence and limitations |
| [`docs/R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md`](R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md) | Current reference (COMPLETE for R14 ownership-extension scope) | Exact deferred-release completion, native paged-KV D2D copy, sequence fork/shared ownership, transactional COW preparation, model-level counterparts, validation/evidence and non-claims; separate from the not-started overlapped-scheduler roadmap |
| [`docs/R15_NATIVE_OPERATION_SAFETY.md`](R15_NATIVE_OPERATION_SAFETY.md) | Current reference (R15 + R15.1 corrections) | R15 safety contract, failure/quarantine/retention rules, public execution/context gating, recovery boundary, R15.1 corrections and validation evidence |
| [`docs/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md`](R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md) | Current corrective record (R15.1) | Per-finding C1–C4/H1/M1–M2/L1–L2 defect/correction/test/evidence table, commits and validation classification |
| [`docs/PROVIDER_OPERATION_OBSERVATION.md`](PROVIDER_OPERATION_OBSERVATION.md) | Current reference (FC-N3.5-01, 2026-12-27; validation deferred) | Additive provider operation observation contract: wrapper-clock decode/synchronize timing, atomic decode safety observation, transfer lifetime vs bounded-history totals, phase observability and retained-failure recovery facts; compatibility, risks and deferred validation commands |
| [`docs/FC_ASYNC_01_EXPERT_TRANSFER.md`](FC_ASYNC_01_EXPERT_TRANSFER.md) | Current reference (FC-ASYNC-01, 2026-12-23; FC-TRANSFER-LIFECYCLE and FC-TRANSFER-CANCELLATION hardening 2026-12-31) | Additive versioned provider async H2D expert-transfer job primitive: API, lifecycle, exclusive endpoint reservation, retention, identity/epoch, pre-submission cancellation, non-interruptible requests, explicit abandonment, timeout, shutdown guard, completion-time accounting, bounded history, failure-safe native boundaries, validation and non-claims |
| [`docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md) | Current reference (R14 ownership extension + R15/R15.1 operation safety) | RAMforge handoff for the native streaming API: exact public types/methods, usable CUDA dense/expert/paged-KV capabilities, R13/R14 ownership/completion rules, R15/R15.1 safety contract and integration sequence/acceptance criteria |
| [`docs/EXPERT_PLACEMENT.md`](EXPERT_PLACEMENT.md) | Current reference | Expert placement modes (model storage, R11.4 static host slab, R11.8/R11.9 dynamic external callback resources) and lifecycle |
| [`docs/NATIVE_BACKEND_MAINTENANCE.md`](NATIVE_BACKEND_MAINTENANCE.md) | Current reference | Native patch series, manifest, verification, upgrade/conflict/porting procedures |
| [`docs/RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md`](RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md) | Current reference | Read-only RAMforge adapter contract for native paged-KV execution and R11.8 unified observations |
| [`docs/RAMFORGE_STREAMING_EXECUTION_CONTRACT.md`](RAMFORGE_STREAMING_EXECUTION_CONTRACT.md) | Current reference | Read-only RAMforge adapter contract for R11.8 dense/expert/KV unified streaming lifecycle |
| [`docs/API_COMPATIBILITY.md`](API_COMPATIBILITY.md) | Current reference | Public/advanced/internal surface classification, semver/MSRV/feature/release policy and contracts |
| [`CHANGELOG.md`](../CHANGELOG.md) | Current | Unreleased changes and release notes |
| [`docs/LICENSING.md`](LICENSING.md) | Current reference | Repository/upstream licensing and committed synthetic fixtures |
| [`docs/TOOLCHAIN.md`](TOOLCHAIN.md) | Current reference | Toolchain/cache location policy |
| [`docs/CONVENTIONS.md`](CONVENTIONS.md) | Current reference | Numerical conventions for the frozen validation oracles |
| [`docs/audits/FORGECORE_ARCHITECTURE_AUDIT.md`](audits/FORGECORE_ARCHITECTURE_AUDIT.md) | Historical snapshot/audit (f78b690) | 2026-12-16 baseline audit of architecture, capabilities and gaps |
| [`docs/roadmap/FORGECORE_DEVELOPMENT_ROADMAP.md`](roadmap/FORGECORE_DEVELOPMENT_ROADMAP.md) | Planned | Reconstructed development roadmap and completion status |

## Historical evidence snapshots (frozen)

Do not rewrite these to describe the current tree; add a dated note or a new
record instead.

| Document | Snapshot |
|---|---|
| [`docs/PIVOT.md`](PIVOT.md) | 2026-10-01 ggml pivot architecture/validation record |
| [`docs/AUDIT.md`](AUDIT.md) | 2026-09-24 initial pre-pivot repository audit |
| [`docs/POST_P6_COMPLETENESS_AUDIT.md`](POST_P6_COMPLETENESS_AUDIT.md) | 2026-10-06 v3.1.2 low-level completeness audit |
| [`docs/PHASE_6_ENGINEERING_REPORT.md`](PHASE_6_ENGINEERING_REPORT.md) | Phase 6 operator/graph/abort-safety report |
| [`docs/evidence/R11_6_PAGED_KV/`](evidence/R11_6_PAGED_KV/) | R11.6 paged-KV copy-bridge benchmark and real Qwen2.5-1.5B validation JSON |
| [`docs/evidence/R11_7_PAGED_KV/`](evidence/R11_7_PAGED_KV/) | R11.7 native paged-KV benchmark and real Qwen2.5-1.5B validation JSON |
| [`docs/evidence/R11_8_STREAMING_EXECUTION/`](evidence/R11_8_STREAMING_EXECUTION/) | R11.8 unified streaming benchmark and real Qwen2.5-1.5B dense+paged / DeepSeek-Coder-V2-Lite dynamic-expert JSON |
| [`docs/evidence/R11_9_CPU_COMPLETION/`](evidence/R11_9_CPU_COMPLETION/) | R11.9 all-three Qwen2MoE benchmark and real DeepSeek-Coder-V2-Lite dense+dynamic-experts JSON |
| [`docs/evidence/R12_0_GPU_FOUNDATION/`](evidence/R12_0_GPU_FOUNDATION/) | R12.0 real CUDA driver foundation benchmark JSON (allocations, registration, transfers, sync/events, observations, multi-stream wall-clock) |
| [`docs/evidence/R12_1_CUDA_NATIVE_BACKEND/`](evidence/R12_1_CUDA_NATIVE_BACKEND/) | Historical R12.1 separated environment inspection, existing artifact verification/load probe and explicit blocked native-proof JSON (completed by R12.1.1) |
| [`docs/evidence/R12_1_1_CUDA_ENABLEMENT/`](evidence/R12_1_1_CUDA_ENABLEMENT/) | R12.1.1 toolchain/environment/smoke, clean CUDA build/artifact/load, real native ggml CUDA proof and benchmark JSON/logs |
| [`docs/evidence/R12_2_CUDA_DENSE_STREAMING/`](evidence/R12_2_CUDA_DENSE_STREAMING/) | R12.2 nine-patch replay, clean CUDA build/artifact/load, real external CUDA dense proof/benchmark, capability matrix, full CPU/CUDA validation logs |
| [`docs/evidence/R12_3_CUDA_EXPERT_STREAMING/`](evidence/R12_3_CUDA_EXPERT_STREAMING/) | R12.3 ten-patch replay, clean CUDA build/artifact/load (patch 0010), real standalone/model-level external CUDA expert proof/benchmark, capability matrix, full CPU/CUDA validation logs |
| [`docs/evidence/R12_4_CUDA_PAGED_KV_ATTENTION/`](evidence/R12_4_CUDA_PAGED_KV_ATTENTION/) | R12.4 eleven-patch replay, clean CUDA build/artifact/load (patch 0011), real standalone/model-level external CUDA paged-KV proof/benchmark, Qwen2.5 validation, capability matrix, full CPU/CUDA validation logs |
| [`docs/evidence/R13_CUDA_ASYNC_EXECUTION/`](evidence/R13_CUDA_ASYNC_EXECUTION/) | R13 twelve-patch replay, CUDA build/artifact/load (patch 0012), real async event/fence/forward/reverse ordering, async dense/expert/paged-KV proof/benchmark, CPU contract and regression logs |
| [`docs/evidence/R14_PAGED_KV_OWNERSHIP/`](evidence/R14_PAGED_KV_OWNERSHIP/) | R14 twelve-patch preserved baseline, real deferred-release completion and paged-KV D2D copy/fork/COW proof logs, CPU contract/unit tests, regression logs and capability matrix |
| [`docs/evidence/R15_NATIVE_OPERATION_SAFETY/`](evidence/R15_NATIVE_OPERATION_SAFETY/) | Historical R15 validation snapshot (pre-R15.1 corrections; preserved; top-level count clarified in README) |
| [`docs/evidence/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS/`](evidence/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS/) | R15.1 correction logs: CPU workspace summaries, strict Clippy, named child regressions, RTX 3050 timestamp and normal-path suites |
| [`docs/evidence/NIGHT_CUDA_DEMAND_STREAMING_2026-12-19/`](evidence/NIGHT_CUDA_DEMAND_STREAMING_2026-12-19/) | NIGHT-CUDA-DEMAND-STREAMING campaign evidence: RTX 3050 callback-scoped CUDA demand upload/bind/consume/parity/corruption/rollback/fallback logs, R12.3/R11.8 regressions and native 13-patch replay logs |
| [`docs/evidence/REAL_MOE_CUDA_VALIDATION_2026-12-19/`](evidence/REAL_MOE_CUDA_VALIDATION_2026-12-19/) | REAL-MOE-CUDA-VALIDATION audit evidence: sanitized local MoE inventory metadata, synthetic DeepSeek2-MLA and Q4_K/Q8_0/Q5_0 hardware probes, baseline regressions and non-fixture blocker handoff (no code/API change) |
| [`docs/evidence/ENGINEERING_STABILIZATION_HARMONIZATION_2026-12-19/`](evidence/ENGINEERING_STABILIZATION_HARMONIZATION_2026-12-19/) | ENGINEERING-STABILIZATION-HARMONIZATION evidence: native 14-patch replay, workspace CPU counts, targeted RTX 3050 teardown/rollback/staging/paged-KV regressions, sanitized logs and deferred blocker record |
| [`docs/evidence/FC_PAGED_FORK_01_2026-12-27/`](evidence/FC_PAGED_FORK_01_2026-12-27/) | FC-PAGED-FORK-01 evidence: populated GPU paged-KV fork selection rationale, patch 0015/API/contract scope, publication-time deferred validation commands and risks; post-publication validated 2026-12-31 (see full validation report) |
| [`docs/evidence/FC_PAGED_KV_B2_2026-12-28/`](evidence/FC_PAGED_KV_B2_2026-12-28/) | FC-PAGED-KV-B2 evidence: mutation-path investigation, mutation-integrity/coherence contract scope, publication-time deferred validation commands and risks; post-publication validated 2026-12-31 (see full validation report) |
| [`docs/evidence/FC_PAGED_KV_B3_2026-12-28/`](evidence/FC_PAGED_KV_B3_2026-12-28/) | FC-PAGED-KV-B3 evidence: expert group atomicity investigation, native patch 0016/staged Rust commit scope, publication-time deferred validation commands and risks; post-publication validated 2026-12-31 (see full validation report) |
| [`docs/evidence/FC_PAGED_KV_D08_2026-12-28/`](evidence/FC_PAGED_KV_D08_2026-12-28/) | FC-PAGED-KV-D08 evidence: copy/COW destination-byte investigation, pre-image/rollback/fail-closed transaction scope, publication-time deferred validation/failure-injection commands and risks; post-publication validated 2026-12-31 (see full validation report) |
| [`docs/evidence/FC_PAGED_KV_D09_2026-12-31/`](evidence/FC_PAGED_KV_D09_2026-12-31/) | FC-PAGED-KV-D09 evidence: scratch allocation/lifetime investigation, bounded pool/lease/stale-content/fail-closed design, additive contract, publication-time CPU validation results; post-publication validated on CPU/CUDA/RTX 3050 (see full validation report) |
| [`docs/evidence/FC_PAGED_KV_D10_2026-12-31/`](evidence/FC_PAGED_KV_D10_2026-12-31/) | FC-PAGED-KV-D10 evidence: source-grounded OOM/idle-cache investigation, bounded reclaim+single-retry design, compatibility/quarantine ownership rules, additive observation counters, publication-time unexecuted coverage; post-publication CPU/CUDA workspace validated (see full validation report) |
| [`docs/evidence/FC_PAGED_KV_COMPILE_FIX_25_2026-12-31/`](evidence/FC_PAGED_KV_COMPILE_FIX_25_2026-12-31/) | FC-PAGED-KV-COMPILE-25 evidence: five reported B2 mirror-integrity compile diagnostics (E0521/E0502), minimal correction, follow-up all-target test compile fixes, preserved D08/B2/B1/B3 contracts; CPU check/Clippy/unit/contract/lib/workspace validation passed and subsequent 2026-12-31 campaign passed CUDA-linked/RTX validation |
| [`docs/evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/) | Full FC-PAGED-KV B1/B2/B3/D08/D09/D10 validation evidence: isolated native provenance, CPU/CUDA workspace **589/0/90** each, 53 targeted RTX 3050 tests **53/0**, `verify.sh --cuda`, lint/doc/fixture status, defect corrections `6fe9a7d`/`dc56d64`/`2b8a296`, machine-readable `validation-results.json`, explicit unrun external-model and limitation record |
| [`docs/evidence/ASYNC_PIPELINE_ARCHITECTURE_DESIGN_2026-12-19/`](evidence/ASYNC_PIPELINE_ARCHITECTURE_DESIGN_2026-12-19/) | Async architecture-design campaign evidence: design result/convergence record, baseline revision and validation logs; no code/API/ABI/pin/native/model change |
| [`docs/evidence/ASYNC_STAGE_0_PROVIDER_BASELINE_ADOPTION_2026-12-20/`](evidence/ASYNC_STAGE_0_PROVIDER_BASELINE_ADOPTION_2026-12-20/) | Stage 0 provider-baseline audit evidence: revision/manifest/clean-replay audit, isolated CPU/CUDA builds, workspace/focused CPU and RTX 3050 CUDA validation, lifecycle/contract audit, risks/blockers and RAMforge adoption handoff; audit/docs-only, no implementation/pin/native/model change |
| [`docs/evidence/N1_NATIVE_CONTRACT_METADATA_CAPABILITY_AUDIT_2026-12-20/`](evidence/N1_NATIVE_CONTRACT_METADATA_CAPABILITY_AUDIT_2026-12-20/) | N1 native contract and metadata capability audit: tensor-format/geometry coverage (MXFP4/Q5_0 gaps), loaded-model metadata/expert layout facts, memory-accounting/admission boundary, RAMforge N1 coordination answers, proposed follow-ups and validation/Git state; audit/docs-only, no implementation/pin/native/model change |
| [`docs/evidence/N2_NEMOCHONK_EXECUTION_GAP_DESIGN_2026-12-20/`](evidence/N2_NEMOCHONK_EXECUTION_GAP_DESIGN_2026-12-20/) | N2 NemoChonk execution gap analysis and implementation design: execution-path source map, capability matrix, MXFP4 representation/transfer/compute, expert tensor/binding, streaming/async lifecycle, blocker/ownership separation, upstream pin-advancement/patch-rebase proposal and RAMforge handoff answers; audit/design/docs-only, no implementation/pin/native/model change |
| [`docs/evidence/N2I_PROVIDER_READINESS_2026-12-22/`](evidence/N2I_PROVIDER_READINESS_2026-12-22/) | N2-I provider readiness and consumer requirements investigation: RAMforge N2-R bounded CPU requirement reconciliation, handoff absence, traced contract→provider→native source map, capability/evidence matrix, prioritized provider deliverables (none required for bounded CPU; optional non-blocking items; separate native NemoChonk prerequisites), cross-repo questions and validation/Git state; audit/docs-only, no implementation/pin/native/model change |
| [`docs/evidence/N21_NATIVE_BASELINE_ADVANCEMENT_2026-12-22/`](evidence/N21_NATIVE_BASELINE_ADVANCEMENT_2026-12-22/) | N2.1 native baseline advancement and patch reconciliation design: proposed target `517de4be6`/`b13531` and upstream feature map, all-14-patch semantic reconciliation matrix, ABI/`forge-sys`/provider compatibility (context params 160→176 + appended `paged_kv`; caps 5→6; 275 bound symbols/195 present/80 patch-added), CPU/CUDA validation and phased migration gates, risks/decisions and RAMforge M1–M6 coordination; read-only investigation/design/docs-only, no migration/pin/patch/API/ABI/build/model/inference change |
| [`docs/evidence/N22_NATIVE_BASELINE_ADVANCEMENT_2026-12-22/`](evidence/N22_NATIVE_BASELINE_ADVANCEMENT_2026-12-22/) | N2.2 native baseline advancement and patch reconciliation implementation: exact target `517de4be6`/`b13531`, semantically re-authored 14-patch/30-file series and manifest hashes, raw `forge-sys` ABI mirror/probe updates (`llama_context_params` 184 bytes, dev caps 6 bytes), internal paged-KV target state-format adaptation, CPU/CUDA build and regression evidence, retired/replacement hunks, limitations and Git/Hub handoff; no public `forge-core` API/contract change, no model/NemoChonk/inference/manual validation |
| [`docs/evidence/N23_PROVIDER_ASSURANCE_2026-12-22/`](evidence/N23_PROVIDER_ASSURANCE_2026-12-22/) | N2.3 post-migration provider assurance and native reliability hardening on published N2.2 `38ee3ed`/`b13531`: source-grounded risk assessment, prioritized findings register (`FC-N23-01..11`; confirmed/coverage/design/unsupported/untested/inconclusive classes), folded patch-0006 paged multi-stream splitter fix plus `deepseek41`/`hy_v4_flash` Rust bound fixes, permanent CPU/RTX 3050 regressions, manifest `14/30` replay/CPU/CUDA validation and Git/Hub handoff; no public API/ABI/contract change, no real-model/NemoChonk/inference/manual validation |
| [`docs/evidence/FC_N14_EXPERT_STREAMING_REGISTRATION_2026-12-23/`](evidence/FC_N14_EXPERT_STREAMING_REGISTRATION_2026-12-23/) | FC-N14 ExpertStreaming registration hardening: preflight-before-native and infallible commit ordering, explicit defensive `specs` cleanup/rollback failure handling, templated native stream FFI guard, deterministic allocation/unit/hardware tests and local evidence; no public API/ABI/contract change; manual validation NOT TESTED |
| [`docs/evidence/FC_N15_EXPERT_LIFECYCLE_2026-12-23/`](evidence/FC_N15_EXPERT_LIFECYCLE_2026-12-23/) | FC-N15 ExpertStreaming lifecycle integrity and async readiness: model-level single-owner guard, preflight-before-native release ordering, fail-closed binding rollback quarantine, demand cleanup preservation, cross-API CPU mutation guard, CUDA expert-buffer FFI allocation guard (patch 0010), completion-time async consumption accounting, deterministic/unit/hardware tests and async-readiness prerequisites; no public API/ABI/contract change; manual validation NOT TESTED |
| [`docs/evidence/FC_N3_5_PROVIDER_OPERATION_OBSERVATION_2026-12-27/`](evidence/FC_N3_5_PROVIDER_OPERATION_OBSERVATION_2026-12-27/) | FC-N3.5-01 provider operation observation campaign: problem/rationale, additive contract implementation, affected contracts, risks and exact deferred validation commands; source-only/no tests executed, manual validation NOT TESTED |
| [`docs/evidence/FC_TRANSFER_CANCELLATION_2026-12-31/`](evidence/FC_TRANSFER_CANCELLATION_2026-12-31/) | FC-TRANSFER-CANCELLATION validation: `GPU_CANCELLATION_CONTRACT_VERSION = 1` outcomes/token/submission, completion-polled cancellation across transfer/expert/async/paged-copy handles, explicit provider-worker abandonment, deferred-release timeout fix, CPU/CUDA workspace **604/0/93**, RTX 3050 **56/0**, documented non-interruptible/owner-thread retention limits and machine-readable results |
| [`docs/evidence/FC_TRANSFER_LIFECYCLE_2026-12-31/`](evidence/FC_TRANSFER_LIFECYCLE_2026-12-31/) | FC-TRANSFER-LIFECYCLE validation: atomic exclusive transfer endpoint reservation, durable job-retained release accounting, blocking of generic transfer/binding/lease/view/host-I/O paths on reserved endpoints, checked wait-timeout overflow fixes, CPU/CUDA workspace **593/0/91**, RTX 3050 **54/0**, limitations and machine-readable results |
| [`docs/evidence/FC_ASYNC_01_EXPERT_TRANSFER_2026-12-23/`](evidence/FC_ASYNC_01_EXPERT_TRANSFER_2026-12-23/) | FC-ASYNC-01 additive asynchronous expert-transfer job primitive: owned pinned H2D job lifecycle/retention/identity/cancel/shutdown/accounting/bounded history, completion-time dense/paged/expert streaming counters, context event ownership validation, deterministic CPU/child tests, RTX 3050 lifecycle/failure-injection tests and non-claims; local/unpublished, manual validation NOT TESTED |
| [`docs/evidence/NIGHT_DYNAMIC_EXPERT_2026-12-19/`](evidence/NIGHT_DYNAMIC_EXPERT_2026-12-19/) | NIGHT-DYNAMIC-EXPERT campaign audit/fix evidence: R11.8 partial-binding fallback and callback-scoped replacement tests, R12.3 model-level release counter-sync regression, focused CPU and RTX 3050 logs |
| [`docs/handoff/`](handoff/README.md) | Imported historical RAMforge V3.0.2 handoff package |
| [`docs/archive/forge-core-legacy/`](archive/forge-core-legacy/README.md) | Archived pre-pivot source/tests (not compiled) |

## Source hygiene decisions (FC-0, 2026-12-16)

- The five uncompiled pre-pivot files formerly under
  `crates/forge-core/src/` (`attention.rs`, `kv.rs`, `checkpoint.rs`,
  `shape.rs`, `ops.rs`) were archived under
  [`docs/archive/forge-core-legacy/`](archive/forge-core-legacy/README.md) and
  removed from the active source tree. The active frozen oracle versions live
  under `crates/forge-core/src/reference/`.
- Public `forge_core::reference::checkpoint` and
  `model::{QWEN25_DIAGNOSTIC_PROMPT, QWEN25_DIAGNOSTIC_PROMPT_IDS}` are
  retained as public compatibility/validation artifacts. They are not used by
  the runtime path and are documented here rather than removed without a
  versioned deprecation decision.
- Public `residency_experiment` remains a research/validation utility;
  `Buffer`/`BufferType` remain facts-and-allocation handles until the
  backend-neutral placement work in roadmap FC-5.

## Update convention after a milestone

1. Run `sh scripts/verify.sh` and record exact commands/results (including
   skipped/ignored/unavailable categories) in the milestone commit/evidence.
2. Update `README.md` Status with the verified date, executed test counts and
   any remaining verification caveats.
3. Update `docs/PROJECT_STATE.md` for capability changes and add a dated
   validation section; do not rewrite frozen historical reports.
4. Update the roadmap status table/acceptance evidence in
   `docs/roadmap/FORGECORE_DEVELOPMENT_ROADMAP.md`.
5. Update native pin/patch docs/scripts together if the upstream revision
   changes; run `sh scripts/verify-native-pin.sh`.
6. If fixtures change, regenerate/verify them and run
   `sh scripts/check-fixtures.sh`; update `docs/VERIFICATION.md` if workflow
   or prerequisites change.
7. Run `sh scripts/check-docs.sh` to verify relative documentation links.
