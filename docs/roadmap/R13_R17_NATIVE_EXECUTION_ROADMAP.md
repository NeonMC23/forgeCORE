# forgeCORE R13–R17 native execution roadmap (post-R12.4 audit)

Date: 2026-12-18. Baseline: R12.4 complete at
`c7d80731e0aabf830e402f87699c1d6dacb0509f`; upstream pin `v0.5.0`
`7fe450e19305b828c199d602c23a8337aaa1f03b`.

## Audit findings that drive the sequence

- R12.0 already provides provider-neutral allocations, streams, events/fences,
  async H2D/D2H/D2D transfers, leases and deferred release; R12.2–R12.4 provide
  direct native CUDA dense/expert/paged-KV execution over external R12.0
  device buffers with the single shared `native_streaming` registry.
- Gaps found after R12.4: R12.0 streams/events were independent from ggml CUDA
  streams/events; native compute APIs synchronized globally; paged KV kernels
  lacked completion handles; operation leases were not tied to GPU completion;
  no bounded wait/timeout, safe cancel contract, or file→host staging; no
  overlapped transfer/compute scheduling; no unified SSD/RAM/VRAM placement
  transitions or per-tier residency accounting; no cross-resource coordination
  beyond the shared registry/leases.
- Dependency chain: R13 async event/operation/staging foundation → R14
  overlapped scheduling/conflict detection → R15 unified multi-tier resources
  and transitions → R16 cross-resource coordination → R17 advanced
  architecture/format/placement readiness.

## Milestones

| Milestone | Objective | Depends on | Deliverables | Exit criteria |
|---|---|---|---|---|
| **R13 — Native Asynchronous Execution Foundation** | Explicit R12.0↔ggml event interop, targeted completion fences/waits, async dense/expert/paged-KV operations with leases retained until completion, host file staging | R12.0–R12.4 | Patch 0012, `GpuAsyncOperation`/`GpuAsyncTensor`, async variants, `Context` fences, `wait_timeout`, `stage_host_from_file`, CPU/real tests, proof/benchmark, docs/handoff | Real transfer↔compute ordering, targeted waits without global sync, deferred release/lifecycle, parity, zero copies/leaks, truthful cancel/limits — **delivered** |
| **R14 — Overlapped Streaming Execution** | Overlap independent transfers with native compute and measure real overlap; detect/handle stream conflicts | R13 | Async plan/queue API combining transfers, waits/fences and native compute; explicit priorities/dependencies; event timeline measurement | Measured event/timeline overlap (not wall-clock alone), conflict detection/rejection, no unnecessary waits, parity and zero leaks, reproducible benchmark |
| **R15 — Unified Multi-Tier Resource Foundation** | Location-independent resource descriptors and explicit SSD↔RAM↔VRAM transitions with per-tier residency/accounting and admission/rollback | R13 | Extend shared `native_streaming`/runtime with Storage/Host/Device tiers, transition operations, observations/accounting, staging tests/proof/bench | Real transitions/rollback, exact per-tier byte accounting, in-flight protection, limits left to RAMforge |
| **R16 — Unified Resource Coordination** | Coordinate dense, experts, paged KV, staging, CUDA resources and in-flight operations without a second registry | R13, R14, R15 | Shared registry cross-resource dependencies/leases/generations and coordinated shutdown/eviction safety | Cross-resource replace/evict/shutdown scenarios without corruption/leaks on real GPU/CPU, handoff |
| **R17 — Advanced Native Execution Readiness** | Add only consumer-justified advanced capabilities (extra MoE/KV formats, MLA, mixed placement, long context/memory pressure/recovery) | R13–R16 | Scoped capability additions with per-capability evidence | Each capability justified/tested/documented separately; no speculative API |

## Current status

R13 async execution foundation is implemented and validated (see
[`../R13_CUDA_ASYNC_EXECUTION.md`](../R13_CUDA_ASYNC_EXECUTION.md) and
[`../evidence/R13_CUDA_ASYNC_EXECUTION/`](../evidence/R13_CUDA_ASYNC_EXECUTION/README.md)).

A separate RAMforge M3-requested ownership extension was delivered on
2026-12-18 without new native patches: per-resource deferred-release
completion and native paged-KV D2D copy/fork/COW (see
[`../R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md`](../R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md)
and `docs/evidence/R14_PAGED_KV_OWNERSHIP/`). The R14 overlapped scheduler
and R15–R17 remain not started; no claims are made for them.
