# ADR 0001 — Engineering stabilization boundaries and future asynchronous-pipeline readiness

- **Status:** Accepted (2026-12-19)
- **Scope:** forgeCORE only (`ENGINEERING-STABILIZATION-HARMONIZATION`)
- **Baseline:** native pin `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`
  with **14 patches / 29 changed files** after additive patch
  `0014-paged-kv-metadata-stream-ordering.patch`; code contract baseline
  `55166f98327187c45be245c7b734e90555ab2192`.
- **Records:**
  [`ENGINEERING_STABILIZATION_AUDIT.md`](../ENGINEERING_STABILIZATION_AUDIT.md),
  [`ENGINEERING_STABILIZATION_REMEDIATION.md`](../ENGINEERING_STABILIZATION_REMEDIATION.md),
  [`ASYNC_PIPELINE_READINESS.md`](../ASYNC_PIPELINE_READINESS.md),
  [`CROSS_REPOSITORY_CONTRACT_MATRIX.md`](../CROSS_REPOSITORY_CONTRACT_MATRIX.md).

## Context

Audit traces of the native runtime, staging, expert callback, paged-KV and
deferred-release paths found safety defects in teardown ordering, failure
retention, rollback and stream ordering. The project also needs a truthful
readiness decision for a future asynchronous SSD → RAM → VRAM expert pipeline
without implementing that pipeline during stabilization.

## Decisions

1. **Correct native-safety defects before new capability work.** Teardown
   synchronizes native execution and fails closed on unproven cleanup; async
   failures retain referenced memory until quiescence is proven; group and
   callback rollback restore pre-existing bindings; runtime free/destroy errors
   fail closed; paged-KV synchronous work retains leases/tensors; paged-KV
   metadata is stream-ordered on the compute stream via additive patch 0014.
2. **Do not change public API/ABI, contract versions, upstream pin or consumer
   pins during stabilization.** RAMforge remains pinned to
   `55166f98327187c45be245c7b734e90555ab2192`; unresolved consumer/policy work
   is handed off through coordination records, never by editing RAMforge.
3. **Do not implement asynchronous pipeline, scheduler, prefetch/overlap or
   speculative APIs in this campaign.** Current evidence covers synchronous
   callback-scoped execution and targeted event/fence primitives, not
   overlapped execution.
4. **Readiness verdict: Go with prerequisites for designing a future
   asynchronous expert pipeline; No-Go for implementation today.** Required
   prerequisites include resolving or explicitly excluding populated model
   paged-KV fork, generic `Memory` surgery while GPU paged-KV is active and
   single-native-call group atomicity; defining a separate versioned async
   transfer job/cancellation contract; completion-time accounting; and
   hardware failure-injection/device-loss evidence.
5. **Preserve historical evidence as dated records.** Historical milestone
   snapshots keep their stated counts/series; current references point to the
   latest reconciled status rather than rewriting history.

## Consequences

- Consumers get a safer baseline without pin or API churn; they must adopt the
  new commits as a separate decision.
- Additive patch 0014 requires matching native manifest replay and CUDA build;
  `hash-check`, `verify-applied` and `verify-series` reproduce all 29 changed
  files.
- Deferred P1/P2 findings and the future async contract remain explicit
  blockers/handoffs instead of implicit claims.
- Manual validation remains **NOT TESTED**; no hardware fault injection,
  device-loss recovery, live in-flight cancellation or non-validated dtype
  parity is claimed.
