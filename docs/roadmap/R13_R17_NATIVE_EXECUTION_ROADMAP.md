# forgeCORE R13–R17 native execution roadmap (post-R12.4 audit)

Date: 2026-12-18 (R16/R17 final alignment 2026-12-19; engineering
stabilization/readiness status reconciled 2026-12-19). Baseline: R12.4 complete
at `c7d80731e0aabf830e402f87699c1d6dacb0509f`; upstream pin `v0.5.0`
`7fe450e19305b828c199d602c23a8337aaa1f03b` (14 patches / 29 files after patch
0014).

## Audit findings that drive the sequence

- R12.0 already provides provider-neutral allocations, streams, events/fences,
  async H2D/D2H/D2D transfers, leases and deferred release; R12.2–R12.4 provide
  direct native CUDA dense/expert/paged-KV execution over external R12.0
  device buffers with the single shared `native_streaming` registry.
- Gaps found after R12.4: R12.0 streams/events were independent from ggml CUDA
  streams/events; native compute APIs synchronized globally; paged KV kernels
  lacked completion handles; operation leases were not tied to GPU completion;
  no bounded wait/timeout, safe cancel contract, or file→host staging; no
  bounded native failure-containment/quarantine contract; no overlapped
  transfer/compute scheduling; no unified multi-tier placement transitions or
  per-tier residency accounting; no cross-resource coordination beyond the
  shared registry/leases.
- Dependency chain: R13 async event/operation/staging foundation → R14
  ownership extension (deferred-release completion and paged-KV copy/fork/COW)
  → R15 native operation safety, fault containment, recovery and observability
  (completed locally; unpublished pending separate publication) → R16
  overlapped streaming execution plus unified multi-tier resource foundations
  and transitions → R17 cross-resource coordination plus advanced capability
  readiness.

## Ownership boundaries

- **forgeCORE owns native mechanisms and facts:** native descriptors, resource
  transitions, execution primitives, accounting observations, synchronization,
  error/quarantine/lifetime coordination, registries, generations, leases,
  completion semantics and native capability facts. It does not own RAMforge
  runtime policy or RAMforge Studio workflows.
- **RAMforge owns runtime policy and decisions:** policy, budgets, admission,
  scheduling decisions, eviction decisions, residency/placement policy and
  higher-level inference orchestration/supervision. It consumes forgeCORE only
  through safe public APIs at its pinned revision.
- **RAMforge Studio owns higher-level workflow orchestration:** model-engineering
  workflows, projects, evaluation and tool adapters through RAMforge; it does
  not access forgeCORE or native internals directly.
- R16/R17 may expose native scheduling/overlap primitives, resource transition
  operations, accounting observations and coordination mechanisms; they must
  not move RAMforge policy, admission, eviction or scheduling decisions into
  forgeCORE. No R16/R17 proposal may create a path around the existing public
  contract boundaries or duplicate RAMforge orchestration.

## Milestones

| Milestone | Objective | Depends on | Deliverables | Exit criteria |
|---|---|---|---|---|
| **R13 — Native Asynchronous Execution Foundation** | Explicit R12.0↔ggml event interop, targeted completion fences/waits, async dense/expert/paged-KV operations with leases retained until completion, host file staging | R12.0–R12.4 | Patch 0012, `GpuAsyncOperation`/`GpuAsyncTensor`, async variants, `Context` fences, `wait_timeout`, `stage_host_from_file`, CPU/real tests, proof/benchmark, docs/handoff | Real transfer↔compute ordering, targeted waits without global sync, deferred release/lifecycle, parity, zero copies/leaks, truthful cancel/limits — **delivered (public)** |
| **R14 — Ownership extension** | Per-resource deferred-release completion and paged-KV D2D copy/fork/COW | R13 | Delivered additive R14 ownership APIs; no new native patch | Real RTX 3050 evidence delivered; public at code baseline `52dd15a`; overlapped scheduler remains future work in R16 |
| **R15 — Native Operation Safety, Fault Containment, Recovery and Observability** | Safe native failure retention and quarantine, bounded safety observations, honest process-restart boundary | R12–R14 | Additive `gpu::safety` contract, staging safety FFI, R13/R14 operation retention, registry/store/session/context/model gates, R15.1 corrective fixes; CPU/mock/child and safe RTX 3050 normal-path evidence | **Completed locally, including R15.1 corrections; not publicly published**; no new native patch; preserves public R13/R14 contract versions and C layouts. R15/R15.1 remain **LOCAL-ONLY / UNPUBLISHED** pending separate publication; not part of the public contract and not adopted/integrated by RAMforge |
| **R16 — Overlapped Streaming Execution and Unified Multi-Tier Resources** | Two required workstreams: overlap/scheduling primitives and location-independent multi-tier resource foundations/transitions | R13–R15 (workstream R16-A requires R13 and R15 failure semantics; R16-B requires R13–R15; workstreams may proceed in parallel once their own prerequisites are met) | **R16-A:** async plan/queue primitives, dependency/conflict handling, event timeline measurement. **R16-B:** Storage/Host/Device tier descriptors, explicit transition operations with rollback/in-flight protection, native per-tier accounting observations | **Both** workstream acceptance gates pass independently; integrated R13/R14/R15 compatibility and no-leak/safety evidence; handoff. Neither workstream can substitute for the other, and RAMforge policy/budgets/admission/eviction remain outside forgeCORE |
| **R17 — Unified Resource Coordination and Advanced Capability Readiness** | Two required workstreams: cross-resource coordination using the existing single registry, and consumer-justified advanced capability readiness built on R13–R16 mechanisms | R13–R16 (R17-B builds on R17-A mechanisms where applicable) | **R17-A:** shared-registry cross-resource dependency/lease/generation coordination and coordinated shutdown/release safety across dense, expert, paged-KV, staging and CUDA resources. **R17-B:** scoped advanced capabilities including extra MoE/KV formats, MLA, mixed placement and long-context/memory-pressure recovery, each with per-capability evidence | **Both** workstream acceptance gates pass independently; R17-A has real GPU/CPU replace/lease/shutdown scenarios without corruption/leaks; R17-B has each capability individually justified, tested and documented with explicit limits and no speculative API. Advanced capabilities cannot satisfy the R17-A gate, and R17-A cannot silently replace R17-B |

### R16 workstreams and acceptance gates

Both workstreams are mandatory for R16 completion; each has its own dependencies
and evidence gate.

- **R16-A — Overlapped Streaming Execution and Scheduling Primitives**
  - Scope: async plan/queue primitives combining R12.0 transfers, R13 waits and
    completion fences, and native compute; explicit dependency and conflict
    representation/rejection; event timeline measurement; R15-consistent
    failure/quarantine and resource-retention behavior. These are native
    execution primitives, not RAMforge admission or scheduling policy.
  - Acceptance gates: measured event/timeline overlap proof (not wall-clock
    alone); conflict detection/rejection; no unnecessary waits; numerical parity
    and zero leaks; reproducible benchmark; documented failure-path safety and
    ownership behavior; integration handoff.
- **R16-B — Unified Multi-Tier Resource Foundations and Transitions**
  - Scope: location-independent native resource descriptors for Storage, Host
    and Device tiers; explicit transition operations with rollback and
    in-flight protection; native per-tier accounting observations; staging
    tests/proof/benchmark and handoff. forgeCORE owns the transition mechanisms
    and native observations; RAMforge retains budgets, admission and eviction
    decisions.
  - Acceptance gates: real transitions and rollback; exact native per-tier byte
    accounting; in-flight protection; zero leaks/corruption; compatibility with
    existing R12–R15 contracts; explicit ownership-boundary review; handoff.

**R16 milestone gate:** both R16-A and R16-B are independently accepted against
their own gates before R16 is complete; combined-path integration evidence must
confirm compatibility and resource lifetime safety across both workstreams.

### R17 workstreams and acceptance gates

Both workstreams are mandatory for R17 completion and remain distinct; R17-B
capabilities must build on the coordination and execution mechanisms rather
than creating parallel orchestration.

- **R17-A — Cross-Resource Coordination**
  - Scope: shared-registry cross-resource dependencies, leases and generations;
    coordinated shutdown/release safety across dense, expert, paged-KV,
    staging and CUDA resources without introducing a second registry. Scope is
    limited to forgeCORE lifetime/safety coordination mechanisms; it does not
    implement RAMforge admission, eviction, scheduling policy or runtime
    supervision.
  - Acceptance gates: real GPU/CPU replace, lease and shutdown scenarios without
    corruption or leaks; cross-resource dependency enforcement; R15 safety and
    quarantine lifetime invariants preserved; no duplicate registry; ownership
    boundary check; handoff.
- **R17-B — Advanced Capability Readiness**
  - Scope: consumer-justified advanced capabilities built on R13–R16 mechanisms
    and, where applicable, R17-A cross-resource coordination. Candidate areas
    retained from the former advanced-readiness objective are extra MoE/KV
    formats, MLA, mixed placement, and long-context/memory-pressure recovery;
    each is scoped separately and only if a concrete consumer need justifies
    it. No speculative API or unrestricted feature collection.
  - Acceptance gates: each capability is independently justified, tested and
    documented with per-capability evidence and explicit limitations; existing
    R13/R14 public contracts remain compatible; no speculative API; capabilities
    that depend on cross-resource coordination require R17-A mechanisms;
    ownership boundary prevents RAMforge/Studio orchestration from moving into
    forgeCORE; handoff.

**R17 milestone gate:** both R17-A and R17-B are independently accepted against
their own gates before R17 is complete. R17-A provides foundational coordination
mechanisms; R17-B advanced capabilities may use those mechanisms but cannot
substitute for them. Neither workstream authorizes RAMforge runtime policy or
Studio workflow implementation.

## Current status

R13 async execution foundation is public and validated (see
[`../R13_CUDA_ASYNC_EXECUTION.md`](../R13_CUDA_ASYNC_EXECUTION.md) and
[`../evidence/R13_CUDA_ASYNC_EXECUTION/`](../evidence/R13_CUDA_ASYNC_EXECUTION/README.md)).
R14 ownership extension (deferred-release completion, native paged-KV D2D
copy/fork/COW) is public (see
[`../R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md`](../R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md)
and
[`../evidence/R14_PAGED_KV_OWNERSHIP/`](../evidence/R14_PAGED_KV_OWNERSHIP/README.md)).

R15 native operation safety and R15.1 corrections are public at code contract
`55166f98327187c45be245c7b734e90555ab2192`; the 2026-12-19
NIGHT-CUDA-DEMAND-STREAMING campaign added callback-scoped CUDA expert demand
and fallback counters (patch 0013), and `ENGINEERING-STABILIZATION-HARMONIZATION`
adds corrective commits plus stream-ordered paged-KV metadata patch 0014
(**14 patches / 29 changed files** on unchanged pin) without changing R13–R15
contract versions or C layouts. RAMforge public `main` `1bb3cfe` pins
`55166f9`; its real partial-offload DeepSeek Q4_K_M evidence is recorded in
[`../CROSS_REPOSITORY_CONTRACT_MATRIX.md`](../CROSS_REPOSITORY_CONTRACT_MATRIX.md).

R16 (overlapped streaming execution and unified multi-tier resource
foundations) and R17 (cross-resource coordination and advanced capability
readiness) remain **not started**. The stabilization readiness assessment
[`../ASYNC_PIPELINE_READINESS.md`](../ASYNC_PIPELINE_READINESS.md) concludes
**Go with prerequisites** for designing a future asynchronous SSD→RAM→VRAM
expert pipeline and **No-Go for implementation today**: populated model
paged-KV fork, generic `Memory` surgery while GPU paged-KV is active, native
single-call group atomicity, completion-time async counters and a new
versioned async transfer/cancellation contract remain prerequisites. This
campaign implemented no pipeline, scheduler, prefetch/overlap logic or
speculative API; R16/R17 each retain the two independently gated workstreams
defined above, and publication remains a separate approval decision.

**Async architecture design proposal (2026-12-19, not implementation
authorization):** the follow-up bounded design campaign
`ASYNC-PIPELINE-ARCHITECTURE-DESIGN-2026-12-19` published independent
provider architecture/lifecycle/ownership/paged-KV scope/baseline compatibility
documents under [`../FORGECORE_ASYNC_ARCHITECTURE.md`](../FORGECORE_ASYNC_ARCHITECTURE.md),
[`../NATIVE_TRANSFER_LIFECYCLE.md`](../NATIVE_TRANSFER_LIFECYCLE.md),
[`../RESOURCE_OWNERSHIP_AND_COMPLETION.md`](../RESOURCE_OWNERSHIP_AND_COMPLETION.md),
[`../PAGED_KV_SCOPE_AND_LIMITATIONS.md`](../PAGED_KV_SCOPE_AND_LIMITATIONS.md),
[`../PROVIDER_COMPATIBILITY_DECISION.md`](../PROVIDER_COMPATIBILITY_DECISION.md),
[`../RAMFORGE_PROVIDER_CONTRACT.md`](../RAMFORGE_PROVIDER_CONTRACT.md),
[`../IMPLEMENTATION_PHASE_PLAN.md`](../IMPLEMENTATION_PHASE_PLAN.md) and
[`../DESIGN_EVIDENCE_INDEX.md`](../DESIGN_EVIDENCE_INDEX.md), with proposed
design ADR [`../adr/0002-async-provider-contract-design.md`](../adr/0002-async-provider-contract-design.md).
The proposal keeps R16/R17 unstarted: initial first-pipeline scope explicitly
excludes populated model paged-KV fork, generic `Context::memory()` surgery
while GPU paged-KV is active, and native single-call group atomicity; provider
implementation requires a separate RAMforge baseline-adoption phase and
explicit cross-workstream contract acceptance. Readiness remains bounded
design **Go with prerequisites**; async contract implementation, pipeline
implementation, real overlap and production readiness **No-Go**. No code,
tests, API/ABI, pin or native patch changed in the design campaign.

