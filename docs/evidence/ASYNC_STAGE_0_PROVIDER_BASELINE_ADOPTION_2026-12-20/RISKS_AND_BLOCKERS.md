# Risks, blockers and non-claims

**Campaign:** `ASYNC-STAGE-0-PROVIDER-BASELINE-ADOPTION` (2026-12-20).
**Scope:** audit record only. No provider remediation or implementation was
authorized or performed. Manual validation: **NOT TESTED**.

## 1. Open provider findings (from async design audit; unchanged)

| ID | Severity / class | Summary | Owner | Required before |
|---|---|---|---|---|
| `FC-ASYNC-F01` | High — lifetime safety | `GpuTransfer` does not own source/destination handles; borrowed `GpuExternalHostBuffer` slice can be dropped/reused while async H2D reads it. | forgeCORE | Async transfer-job contract implementation / first pipeline |
| `FC-ASYNC-F02` | High — attribution/stale | No job identity/generation or runtime/context epoch on async operations. | forgeCORE | Async contract |
| `FC-ASYNC-F03` | Medium — semantics | Pending cancel returns `CancellationUnsupported`; no request/completion cancellation state machine; live CUDA cancellation unsupported. | forgeCORE | Async contract; consumer policy must not treat cancel request as completion |
| `FC-ASYNC-F04` | High — accounting | Transfer byte counters are submission-time; async consumption counters increment at enqueue; no completion-time submitted/completed/failed byte accounting. | forgeCORE | Async contract; admission/backpressure must not use these as completion truth |
| `FC-ASYNC-F05` | Medium — boundedness | Native `Runtime::operations` map retains terminal records until runtime destroy. | forgeCORE | Long-running pipeline |
| `FC-ASYNC-F06` | High — lifecycle | `GpuRuntime::shutdown` drains contexts and destroys runtime with pending transfers; handles become `Shutdown`, not completion proof; no job-aware `Busy` refusal. | forgeCORE | Async contract shutdown/drain handshake |
| `FC-ASYNC-F07` | Medium — validation | `Context::cuda_record_event`/`cuda_wait_for_event` lack event runtime/device/primary-context ownership validation; mismatch can quarantine a healthy context. | forgeCORE | Any context/transfer event interop hardening |
| `FC-ASYNC-F08` | High — blocker | Generic `Context::memory()` mutators bypass GPU paged-KV mirror; populated model fork blocked; group binding per-resource native RPCs. | forgeCORE | Any pipeline combining paged-KV with async jobs; see §2 |
| `FC-ASYNC-F09` | High — evidence gap | No hardware fault injection/device-loss validation; in-flight live cancellation untested; fatal CUDA error paths source-audited only. | forgeCORE (validation) | Production/overlap claims or fault-recovery contract |
| `FC-ASYNC-F10` | Medium — boundary | Legacy staging engine is single-in-flight and exposes raw external device-pointer batch paths; file staging is synchronous. | forgeCORE / RAMforge boundary | Keep initial contract on owned runtime buffers; exclude legacy raw staging |

## 2. Paged-KV and sequence blockers (explicitly excluded from initial pipeline; **not resolved**)

| ID | Blocker | Current state | Owner | Required follow-up |
|---|---|---|---|---|
| `B1` / `FC-STAB-D01` / `XR-02` | Populated model-level GPU paged-KV fork | **UNSUPPORTED/BLOCKED**. Native `paged_kv_set_sequence` requires destination committed-token count to match existing cells; model fork only validated with `committed_tokens=0`. RAMforge placeholder + `Memory::copy_seq` workaround is outside provider guarantee. | forgeCORE (provider contract); RAMforge (consumer no-reliance) | Native cell/table copy or shared-cell contract with exact generations/refcounts/rollback; or keep populated fork unsupported and never rely on workaround. |
| `B2` / `FC-STAB-D02` | Generic `Context::memory()` surgery during active GPU paged-KV | **OPEN/BLOCKED**. `Memory::clear/remove_range/copy_seq/keep_seq/shift/scale` mutate native memory directly without checking open GPU paged-KV or syncing Rust mirror/retentions. | forgeCORE | Fail-closed guard or mirror-aware wrappers before combining paged-KV with async jobs; guard must be a separate authorized provider prerequisite. |
| `B3` / `FC-STAB-D03` | Native single-call group atomicity | **OPEN/PARTIAL**. Group bind/unbind uses per-resource native RPCs; safe Rust single-owner validation/rollback is hardened; no native atomic group operation. | forgeCORE; RAMforge policy | Keep single-owner/owner-thread serialization mandatory; native atomic group milestone only if concurrency widened. |
| `D08` | Paged-KV COW spare-byte rollback / model sequence replacement | **PARTIAL/OPEN**. Original mapping preserved and sequence generation published only after copies awaited; bytes already copied into spare destination blocks are not rolled back; no model sequence replacement contract. | forgeCORE | Do not depend on byte rollback/sequence replacement in initial pipeline; future transactional COW/sequence replacement contract if needed. |
| `FC-STAB-D05` family | Raw-FFI validation gaps (event ownership; generation-zero wildcard in internal lookup) | **OPEN/P2**. Safe Rust passes stored generations; raw FFI generation 0 is treated as wildcard; context event APIs lack runtime/device ownership checks. | forgeCORE | Tighten raw-FFI alignment/generation/ownership validation before exposing higher-level async use. |
| `FC-STAB-D06` | Enqueue-time consumption counters | **OPEN/P2**. Async expert consumption counters increment after enqueue/fence record, not on proven completion. | forgeCORE | Fix or explicitly exclude from admission/backpressure; completion-time accounting in future contract. |

## 3. Adoption-specific risks and prerequisites

| Risk / prerequisite | Detail | Owner | Mitigation / exit criterion |
|---|---|---|---|
| Pin/version skew | RAMforge pin `55166f9` lacks stabilization fixes `f4dc835..eddaba5` and native patch 0014; public HEAD is `ed24ac2` (code baseline `635cc40`, 14 patches / 29 files). | RAMforge (adoption decision); forgeCORE (support) | Separate authorized RAMforge pin-adoption milestone; pin to exact audited commit; no mixed 13/14 tree; rerun full CPU/hardware regressions after rebuild. |
| Additive C ABI symbol `fstage_buffer_drop` | Updated Rust `forge-staging` Drop path requires the rebuilt native library containing `fstage_buffer_drop`; existing struct layouts/signatures unchanged. | RAMforge (rebuild/relink); forgeCORE (support) | Rebuild native CPU/CUDA libraries from the 14-patch series and relink all forgeCORE crates; verify symbol/link and run staging/foundation tests; do not pair new Rust with old native library. |
| Patch 0014 native rebuild | Stream-ordered paged-KV metadata (`cudaMallocAsync`/`cudaMemcpyAsync`/`cudaFreeAsync` on `ctx.stream()`) is absent at pin; paged-KV metadata race fix requires full native rebuild. | RAMforge | Rebuild both CPU and CUDA native libraries from clean 14-patch replay; verify manifest hashes/series; run paged-KV CUDA suites (including ownership/real). |
| Hardware fault / device-loss evidence gap | Campaign tests exercise normal paths and some failure/quarantine child tests; no hardware fault injection, GPU reset/device loss, fatal CUDA error injection, quarantine recovery or same-process recovery. | forgeCORE future validation campaign | Explicit fault-injection/device-loss matrix with exit criteria before production/overlap claims; until then fail-closed/process-restart only, no recovery claim. |
| In-flight cancellation gap | Pending cancel is explicitly unsupported; live CUDA cancellation untested/unimplemented. | forgeCORE; RAMforge policy | Contract must treat cancel request as unsupported/pending; consumer must drain/wait; no cancel-as-free assumption. |
| Paged-KV scope exclusions | B1/B2/B3/COW/sequence limitations remain open; exclusion from initial pipeline is not resolution. | forgeCORE; RAMforge | Guards/no-reliance in RAMforge adapter; separate provider milestone for populated fork/B2 guard/native atomicity/COW rollback if scope expands. |
| Borrowed host slice misuse | `GpuExternalHostBuffer` async lifetime gap (`F01`) means RAMforge must not use borrowed/raw host slices as future async job sources. | RAMforge adapter; forgeCORE contract | Use only provider-owned/leased pinned host handles for future async jobs; keep borrowed/legacy raw staging excluded until contract implemented. |
| Model/NemoChonk compatibility | NemoChonk-95B target characterization and compatibility are RAMforge N0-owned; N0 completed independently during this campaign (issue #17 closed `2026-12-20T12:21:36Z`, public `0b9f38f`) and was not touched by Stage 0; forgeCORE did not access the artifact path and makes no compatibility claim. | RAMforge N0 (issue #17, distinct/untouched by Stage 0) | RAMforge owns target characterization; no forgeCORE compatibility claim from this audit. |
| Manual validation | No manual validation procedure was executed. | Shared | **NOT TESTED**; must remain explicitly unclaimed until separately authorized/executed. |
| Docs-only change risk | Campaign adds evidence/central doc notes only; no code/tests/patches/pins changed. | forgeCORE | Final diff-scope check confirms only `docs/` changes; docs link check passes. |

## 4. Non-claims

This audit does **not** claim:

- async job contract implementation, scheduler, pipeline, prefetch/overlap layer,
  or any new public async API;
- real SSD→RAM→VRAM overlap, throughput improvement, latency benefit or performance
  parity;
- populated model-level GPU paged-KV fork, generic `Memory` safety with active GPU
  paged-KV, native single-call group atomicity, COW spare-byte rollback or model
  sequence replacement;
- hardware fault injection, device loss, fatal CUDA error injection, live in-flight
  cancellation, quarantine recovery or same-process recovery;
- arbitrary-model GPU inference, non-validated dtype/architecture parity,
  quantized/F16/BF16 callback parity, MTP/shared/dense fallback coverage;
- production readiness, manual validation (remains **NOT TESTED**), or NemoChonk
  compatibility/readiness;
- RAMforge adoption completion — adoption remains a separate RAMforge-owned
  milestone, not performed by this forgeCORE audit.

## 5. Verdict relationship

- **Stage 0 provider baseline adoption readiness:** **GO WITH PREREQUISITES**
  (see [`RAMFORGE_ADOPTION_HANDOFF.md`](RAMFORGE_ADOPTION_HANDOFF.md)).
- **Bounded async architecture design:** **GO WITH PREREQUISITES** (unchanged).
- **Async contract implementation, pipeline implementation, real overlap, production
  readiness:** **NO-GO** (unchanged).
- Audit completion or baseline adoption does not authorize implementation.
