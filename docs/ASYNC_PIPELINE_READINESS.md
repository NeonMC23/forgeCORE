# Future asynchronous expert pipeline — readiness assessment

**Campaign:** `ENGINEERING-STABILIZATION-HARMONIZATION`  
**Assessed revision:** public `main` `6bf5e93b27394ea4f60f768d0d7c76c2fbef04fa` plus stabilization commits `f4dc835`..`7e9de2b` and test hygiene `eddaba5` (contract/code revision before stabilization `55166f98327187c45be245c7b734e90555ab2192`; native 14 patches / 29 files).  
**Consumer observation:** RAMforge `main` `1bb3cfe94ad9a4e6fdbdf60f5485ae6823b38d3e`, pin `55166f9`.  
**Scope boundary:** This campaign did **not** implement an asynchronous transfer pipeline, scheduler, prefetch/overlap layer or speculative API.

> **Validation update (2026-12-31, full FC-PAGED-KV campaign):** B1/FC-PAGED-FORK-01, B2, B3 and D08 (plus provider D09/D10) were validated on isolated CPU/CUDA 13.5 builds at exact `b13531` + 16 patches/30 files and RTX 3050: CPU/CUDA workspace **589/0/90** each, targeted GPU **53/0**, `verify.sh --cuda` exit 0. The 2026-12-27/28 notes below preserve publication-time deferred status and are superseded on validation status; RAMforge adoption, pipeline implementation, hardware fault-injection/device-loss, performance and manual validation remain unclaimed/not performed. See [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

> **Update (2026-12-27, FC-PAGED-FORK-01; validated 2026-12-31):** one listed prerequisite is now
> implemented: model-level populated GPU paged-KV
> fork via additive native patch 0015/`llama_context_paged_kv_fork_sequence`
> and `CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION = 1`
> ([`PAGED_KV_POPULATED_FORK.md`](PAGED_KV_POPULATED_FORK.md)). The native
> replay/build/ABI/hardware validation passed 2026-12-31; generic
> `Context::memory()` mutation (B2) is guarded and mirror coherence
> validated by FC-PAGED-KV-B2
> (`PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION = 1`);
> native expert group atomicity (B3) is implemented by
> FC-PAGED-KV-B3 (`NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`,
> additive patch 0016; see
> [`NATIVE_EXPERT_GROUP_ATOMICITY.md`](NATIVE_EXPERT_GROUP_ATOMICITY.md));
> copy/COW destination-byte rollback (D08) is implemented by
> FC-PAGED-KV-D08
> (`CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1`,
> `GpuOperationSafetyState::FailedRolledBack`; see
> [`PAGED_KV_COW_BYTE_TRANSACTIONS.md`](PAGED_KV_COW_BYTE_TRANSACTIONS.md)).
> Remaining prerequisites below stay open. The readiness verdict itself is
> unchanged.

## Verdict

**Go with prerequisites** — forgeCORE is now a reliable baseline for **designing**
a future asynchronous SSD → RAM → VRAM expert pipeline after the
prerequisites below, but it is **No-Go for starting implementation today**.
Passing hardware tests for synchronous/callback-scoped execution and
transfer/event primitives is not proof that an overlapped asynchronous pipeline
is ready.

The prerequisites are concrete and bounded:

1. Resolve or explicitly exclude the deferred P1 findings in
   [`ENGINEERING_STABILIZATION_REMEDIATION.md`](ENGINEERING_STABILIZATION_REMEDIATION.md):
   populated model paged-KV fork, generic `Memory` mutation while GPU paged KV
   is active, and single-native-call group atomicity for future multi-thread
   use.
2. Define and version a new public contract for asynchronous expert-demand
   transfer jobs (see §4) that is separate from the current synchronous
   callback contract; do not bend the current synchronous callback contract
   into an async scheduler by convention alone.
3. Establish RAMforge-owned scheduling/cache/admission policy around that
   contract and a hardware-validated cancellation/device-error/failure-injection
   test matrix.
4. Close the P2 contract-hardening items relevant to the pipeline (completion-
   time counters, transfer/async resource lifetime, error/ownership validation,
   and bounded history cleanup).

## 1. Existing reliable primitives (after this campaign)

| Primitive | Evidence class | Scope / caveat |
|---|---|---|
| R12.0 runtime device discovery, allocations, host registration, device views, streams/events/fences, H2D/D2H/D2D transfers, leases/bindings, deferred Drop, shutdown drain | **Implemented, Tested, Hardware-validated** (RTX 3050 `gpu_foundation` 4/4 CPU, `gpu_foundation_cuda` 7/7) | Single-runtime, single-process, explicit device/context ownership; no peer allocations, unified memory, shared stream/event adoption or hardware fault injection. Failure paths for CUDA free/destroy errors are now fail-closed but hardware fault injection is **Untested**. |
| Shared `native_streaming` identity/generation/lease/deferred-release registry | **Implemented, Tested** (`native_streaming.rs` unit/ABA/completion tests; RTX dense/expert/paged tests) | Safe Rust `!Send`/`!Sync` resource handles; exact `(id, generation)`; quarantined payloads retained. No multi-thread concurrent mutation model. |
| GPU dense external weights/direct `MUL_MAT` | **Implemented, Hardware-validated** on RTX 3050 F32 `tiny-qwen2moe` (`cuda_dense_streaming_real` 2/2, `cuda_async_real` 3/3) | F32 contiguous `blk.N.*.weight`/`output.weight`; no arbitrary architecture/general dense layout. |
| CUDA external routed experts and callback-scoped demand (`ffn_moe_topk` → bind → `MUL_MAT_ID` → `ffn_moe_out`) | **Implemented, Hardware-validated** for F32 fixture, synthetic Q4_K/Q5_0/Q8_0/MLA probes and RAMforge-reported real DeepSeek Q4_K_M partial offload; **Partially validated** across models | Synchronous decode-thread callback with targeted synchronous H2D upload; callback handle cannot escape; sole-context gate; zero native copies; shared experts/dense/MTP fallback counters excluded. |
| CUDA paged-KV/attention (GQA, partial pages, F32/F16/BF16) | **Implemented, Hardware-validated** on RTX 3050 standalone/model tiny fixtures (`cuda_paged_kv_real`, `cuda_paged_kv_ownership_real`) | Metadata is now stream-ordered by patch 0014; synchronous store/attn retain operation leases and tensors until synchronize; copy/fork/COW metadata paths validated for tested empty-fork case. Populated model fork and generic `Memory` surgery are **Blocked/Unsupported** as documented. |
| R13 event/fence async primitives and completion handles | **Implemented, Hardware-validated** for event ordering/fences and successful completion/quarantine paths (`cuda_async_real` 3/3, `cuda_deferred_release_real` 2/2) | No in-flight CUDA cancellation; no overlapped scheduler; completion counters are currently incremented at enqueue (P2); no multi-stream model execution policy. |
| R14 deferred-release completion, D2D copy, fork/COW ownership | **Implemented, Hardware-validated** for tested standalone/model cases (including real/deterministic tests) and the 2026-12-31 full FC-PAGED-KV series; D08 byte transaction, B1 populated fork, B2 mutation guard, B3 group atomicity and D09/D10 scratch hardening passed CPU/CUDA/RTX 3050 | Copy/COW destination-byte transaction implemented and validated by FC-PAGED-KV-D08 (pre-image staging + verified dirty-range restoration + fail-closed quarantine; `CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1`); populated model fork implemented and validated by FC-PAGED-FORK-01; manual/external-model/performance claims remain separate. |
| R15/R15.1 safety observations/gating/quarantine | **Implemented, Tested; partially hardware validated** (normal-path CUDA tests, child-process fault tests; no GPU reset/hardware fault injection) | Process-wide latch is terminal; fatal CUDA aborts remain process-fatal; quarantined resources leak until process exit by design. |

## 2. Primitives requiring correction or explicit boundary

These are **not** safe to treat as pipeline-ready until resolved or explicitly
declared unsupported:

1. **Model-level populated GPU paged-KV fork (P1):** `paged_kv_set_sequence`
   cannot publish a destination sequence with committed tokens unless native
   cells already exist. A future pipeline that prefetches/forks populated KV
   sequences needs a native cell/table copy contract or must use an explicit
   unsupported boundary.
2. **Generic `Context::memory()` surgery while GPU paged KV is open (P1):**
   native paged tables/refcounts can diverge from Rust mirror. Either reject
   those mutators or route them through mirror-aware wrappers before scheduling
   concurrent KV work.
3. **Per-resource group binding calls (P1):** *(Update 2026-12-28,
   FC-PAGED-KV-B3: resolved and validated 2026-12-31 by additive native
   patch 0016 `llama_context_stream_bind_expert_group` /
   `llama_context_stream_unbind_expert_group` and staged Rust prepare/commit
   under `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`; validated
   2026-12-31, see
   [`NATIVE_EXPERT_GROUP_ATOMICITY.md`](NATIVE_EXPERT_GROUP_ATOMICITY.md).)*
   At the historical baseline current public safe API confined group calls to
   a context/thread and rollback was hardened, but a future multi-threaded
   scheduler needed one native atomic group operation.
4. **Completion-time counter accounting (P2):** consumption counters currently
   increment after enqueue for async variants; a pipeline relying on counters
   for admission/quarantine decisions needs promotion on proven completion.
5. **Transfer/async error validation (P2):** context CUDA event APIs do not
   validate event runtime/device ownership before native calls; raw-FFI CUDA
   alignment and generation-zero wildcard assumptions need tightening.
6. **Bounded history/caching cleanup (P2/P3):** legacy staging and async
   operation/lease history need explicit bounded retention policies for a
   long-running pipeline.

## 3. Missing guarantees (not provided by current contract)

- **Asynchronous host-to-device expert transfer jobs with explicit
  completion:** current `upload_host_bytes` is synchronous and waits only its
  own copy; there is no public job/handle representing a queued H2D upload
  that may remain in flight across decode steps.
- **Safe host-buffer lifetime for asynchronous transfers:** `GpuExpertDemandExecution`
  uploads from a borrowed byte slice synchronously; a future async transfer
  needs an owned/leased pinned staging buffer whose lifetime is held by the
  operation until a completion fence/lease proves the DMA is done.
- **Overlapped scheduler/backpressure contract:** no public mechanism for
  decode to continue while an expert transfer is pending, nor backpressure/
  admission decisions based on transfer completion. RAMforge must own the
  scheduler policy, but forgeCORE must provide safe transfer/lease/completion
  primitives and explicit ordering guarantees.
- **In-flight cancellation:** `cancel()` on async handles returns
  `CancellationUnsupported` while pending; native CUDA cancellation/rollback
  for decode/expert uploads is not implemented/validated. The synchronous
  callback `Cancelled` release path exists and was tested via callback error/
  abort paths, but not a live hardware-in-flight cancellation window.
- **Device-loss/transfer-failure recovery with safe continuation:** R15
  quarantine intentionally leaks/quarantines and requires process restart;
  no in-process recovery/reset contract exists. An async pipeline must decide
  fail-stop versus bounded retry and needs hardware fault-injection evidence.
- **Multi-context/multi-stream expert mutation safety:** sole active/inflight
  context rule is required for callback mutations; concurrent independent
  context/tensor ownership and thread-safety model are not designed for an
  async pipeline.
- **MTP/dense/shared-expert fallback coverage:** native fallback counters
  cover routed `MUL_MAT_ID` tensors only; shared/dense/MTP paths are not
  included. A pipeline claiming complete coverage needs explicit scope or
  additional instrumentation.

## 4. Required new contracts / architectural decisions

If the project proceeds, the next contract should be designed as an additive
versioned API after prerequisites are resolved, not as an extension hidden in
the current callback interface:

- **Transfer job primitive:** owned/leased pinned host source + external
  device destination + explicit stream/event ordering + completion handle;
  completion observable without global device/backend synchronization; exact
  lifetime retention until completion or terminal failure.
- **Residency/admission boundary:** a safe API for RAMforge to submit
  prefetch/evict/load decisions and observe completion/backpressure while
  forgeCORE retains ownership/identity/generation/fence guarantees. Do not
  move RAMforge policy (budgets, cache priority, scheduling) into forgeCORE.
- **Cancellation/failure semantics:** explicit cancellation state machine
  (pending/cancelling/completed/failed-retained), behavior on device loss,
  lease/retention rules, and no-free-until-quiescent rule.
- **Async-safe expert window publication:** if decoration of bound experts
  occurs across decode steps, define how callback windows/leases interact
  with in-flight transfers and how stale-generation/replacement behaves.
- **Instrumentation:** per-job byte accounting, targeted wait duration,
  completion/failure counters promoted at completion, bounded history, and
  proof of zero hidden copies/global syncs.

**Architectural decisions required before implementation:** whether expert
transfers may overlap model forward passes at all; which thread owns native
streams/events; how host-pinned memory budgets are accounted across
RAMforge/forgeCORE; whether partial layers can execute while their expert
uploads are pending; and whether device-loss is process-fatal or recoverable.

## 5. RAMforge dependencies and handoff

RAMforge is the consumer/policy owner and must:

- keep its pin unchanged (`55166f9`) until it chooses to adopt stabilization
  commits; the public API/contract version did not change;
- own cache/admission/budget/partial-placement policy, and not rely on
  callback mutation from multiple contexts/threads;
- choose a separate prioritized milestone for any real-model memory strategy
  or async pipeline; provide explicit acceptance criteria and a feasible
  real model/artifact for hardware validation;
- coordinate the new async contract through the Hub before forgeCORE
  implements it.

## 6. What the evidence does not establish

The successful RTX 3050 tests establish synchronous callback execution,
current resource lifecycle and event/fence ordering within documented limits.
They do **not** establish arbitrary-model GPU inference, live in-flight
cancellation, overlapped transfer/decode throughput, failure recovery after
device loss, populated model fork, multi-thread mutation safety, performance
improvement or manual validation (`NOT TESTED`).

## Design follow-up (2026-12-19; `ASYNC-PIPELINE-ARCHITECTURE-DESIGN-2026-12-19`)

An independent provider architecture proposal was published through the Hub
after this assessment. See
[`FORGECORE_ASYNC_ARCHITECTURE.md`](FORGECORE_ASYNC_ARCHITECTURE.md),
[`NATIVE_TRANSFER_LIFECYCLE.md`](NATIVE_TRANSFER_LIFECYCLE.md),
[`RESOURCE_OWNERSHIP_AND_COMPLETION.md`](RESOURCE_OWNERSHIP_AND_COMPLETION.md),
[`PAGED_KV_SCOPE_AND_LIMITATIONS.md`](PAGED_KV_SCOPE_AND_LIMITATIONS.md),
[`PROVIDER_COMPATIBILITY_DECISION.md`](PROVIDER_COMPATIBILITY_DECISION.md),
[`RAMFORGE_PROVIDER_CONTRACT.md`](RAMFORGE_PROVIDER_CONTRACT.md),
[`IMPLEMENTATION_PHASE_PLAN.md`](IMPLEMENTATION_PHASE_PLAN.md) and
[`DESIGN_EVIDENCE_INDEX.md`](DESIGN_EVIDENCE_INDEX.md). The original
assessment verdicts are **not changed**: bounded asynchronous architecture
design **Go with prerequisites**; async contract implementation, pipeline
implementation, real SSD→RAM→VRAM overlap and production readiness remain
**No-Go**. The design is a proposal (not implemented and not yet an explicitly
jointly accepted contract); provider baseline adoption before implementation
is recommended as `ADOPTION REQUIRED BEFORE IMPLEMENTATION`. Manual validation
remains **NOT TESTED**.

## Stage 0 provider-baseline audit follow-up (2026-12-20; `ASYNC-STAGE-0-PROVIDER-BASELINE-ADOPTION`)

The forgeCORE-only Stage 0 audit independently verified the public baseline
(`ed24ac2` docs HEAD / `635cc40` code baseline), the 14-patch/29-file native
manifest and isolated clean replay (including patch 0014), fresh isolated CPU/CUDA
native builds, workspace/focused CPU tests (544 passed / 0 failed / 78 ignored) and
44 RTX 3050 CUDA tests across the documented suites. Audit-only scope: no async
job/pipeline/scheduler implementation, no source/API/ABI/pin/native patch change,
no RAMforge edits and no model access. Findings `FC-ASYNC-F01..F10` and blockers
B1/B2/B3/D08 are implemented and passed the 2026-12-31 CPU/CUDA/RTX 3050 validation campaign (2026-12-27/28 implementation, 2026-12-31 validation); sequence limits remain open; hardware fault injection/device-loss,
live cancellation, quarantine recovery and manual validation remain untested
(**NOT TESTED**). Provider baseline adoption readiness for RAMforge's separate
pin-adoption/native-rebuild milestone is **Go with prerequisites** (see
[`docs/evidence/ASYNC_STAGE_0_PROVIDER_BASELINE_ADOPTION_2026-12-20/RAMFORGE_ADOPTION_HANDOFF.md`](evidence/ASYNC_STAGE_0_PROVIDER_BASELINE_ADOPTION_2026-12-20/RAMFORGE_ADOPTION_HANDOFF.md));
RAMforge adoption is **not complete** and remains RAMforge-owned. The original
capability verdicts are unchanged: bounded asynchronous architecture design
**Go with prerequisites**; async contract implementation, pipeline implementation,
real SSD→RAM→VRAM overlap and production readiness remain **No-Go**. Baseline
adoption does not authorize implementation.

## FC-N15 ExpertStreaming lifecycle hardening follow-up (2026-12-23)

FC-N15 reviewed the complete ExpertStreaming lifecycle and hardened the
foundations listed below without implementing an async transfer job or
scheduler and without changing public Rust APIs, C ABI, layouts or contract
versions:

- model-level GPU expert streaming now has a single owner context per model
  (clean teardown releases it; leak/quarantine retains it);
- model-level release and registration complete all fallible Rust checks before
  native mutation and commit Rust state infallibly after native success;
- binding/unbinding compensates both native and Rust state and latches terminal
  quarantine on incomplete compensation; demand-callback window cleanup
  preserves tracking and reports all cleanup failures;
- registry admission rejects mutations after quarantine, bound-resource release
  advances binding generation, and teardown verifies release counts/fails closed;
- R11.8 CPU weight-streaming mutations reject GPU-offloaded models so they cannot
  bypass GPU expert identity/binding/release state;
- the direct CUDA `ggml_backend_cuda_buffer_from_expert_ptrs` C ABI proc contains
  all C++ allocations in a guard and returns `nullptr` on failure;
- async ExpertStreaming consumption is recorded only after a proven completion
  fence, including deferred release and shutdown-while-pending, and failed
  operations record zero consumption.

**What this establishes:** ExpertStreaming is a coherent, fail-closed lifecycle
milestone for synchronous model-level and callback-scoped execution and for the
standalone async expert operation primitive. It resolves the ExpertStreaming
specific gaps in `FC-ASYNC-F04` (consumption timing) and provides safer
ownership/cleanup foundations for async integration.

**What remains an explicit prerequisite:** a new versioned async expert
transfer-job contract with owned/leased pinned host staging, device destination,
explicit stream/event ordering and completion ownership; completion-time
accounting for dense/paged online operations and transfer bytes
(`FC-ASYNC-F04` still open there); pending transfer ownership (`F01`), job
identity/epoch (`F02`), cancellation (`F03`), bounded history (`F05`),
job-aware runtime shutdown (`F06`), event ownership validation (`F07`),
device-loss/fault injection (`F09`), native single-call group atomicity
(`B3`/`D03`, implemented and validated 2026-12-31 by FC-PAGED-KV-B3),
paged-KV blockers (`B1`/`B2`/`D08` implemented and validated 2026-12-31);
a post-completion
owner-thread publication step; and RAMforge policy/admission/scheduler
integration plus a real-model hardware validation matrix. Raw C ABI
model-scoped mutations remain caller-serialized; the adjacent dense
`ggml_backend_cuda_buffer_from_device_ptr` allocation boundary and device-loss
recovery remain untested/out of scope.

**Concrete next milestone:** define/version the additive **Async Expert Transfer
Job** provider primitive and completion-time accounting/history bounds before
any scheduler or overlap implementation. The original overall verdicts remain
unchanged: bounded async architecture design **Go with prerequisites**; async
contract implementation, pipeline implementation, real SSD→RAM→VRAM overlap and
production readiness remain **No-Go**. Manual validation **NOT TESTED**.
Evidence: [`docs/evidence/FC_N15_EXPERT_LIFECYCLE_2026-12-23/README.md`](evidence/FC_N15_EXPERT_LIFECYCLE_2026-12-23/README.md).

## FC-ASYNC-01 asynchronous expert-transfer job primitive follow-up (2026-12-23)

The FC-ASYNC-01 local implementation adds the requested versioned provider
primitive for the initial H2D scope without changing existing public Rust APIs,
existing contract versions, C layouts or the pinned llama.cpp series/manifest
(14 patches / 30 files at `517de4be6d22b2a9d6612a384d8d4520ba519cd5`):

- **New contract:** `GPU_EXPERT_TRANSFER_CONTRACT_VERSION = 1`,
  `GpuExpertTransferJob`, `GpuExpertTransferJobId`,
  `GpuExpertTransferState`, `GpuExpertTransferSnapshot`,
  `GpuExpertTransferCapabilities`, `GpuExpertTransferStats`,
  `GpuRuntime::{submit_expert_transfer, expert_transfer_capabilities,
  expert_transfer_stats, expert_transfer_history, expert_transfer_record,
  transfer_accounting, runtime_epoch}` and `GpuTransferAccounting`. Initial scope
  is owned runtime-minted `HostPinned` → owned writable `DeviceLocal` H2D on one
  runtime/device/owner thread; borrowed host registrations, views,
  D2H/D2D/H2H, in-flight cancellation and publication policy are excluded.
- **Resolved initial-scope provider findings:** `F01` explicit source/destination
  retention (native handle refcounts + operation read/write refs; borrowed host
  rejected; caller drop deferred); `F02` runtime-epoch + monotonic
  job-id/generation identity with stale/foreign rejection; `F03` pending cancel
  unsupported/non-destructive and terminal cancel idempotent; `F04`
  completion-time job/transfer byte accounting plus dense/expert/paged async
  and synchronous paged completion-time consumption/I/O counters; `F05` bounded
  Rust metadata history (64 entries with eviction counters) and native terminal
  operation pruning/release with a hard cap; `F06` runtime shutdown refuses
  `Busy` while jobs are pending/failed-retained, clean drain succeeds after
  proof, failed drop retains/latches and refuses shutdown; `F07` Context CUDA
  event APIs validate runtime epoch/device ownership before native interop.
- **Validation and failure injection:** deterministic CPU/synthetic and
  child-process tests cover validation-no-side-effect, submit-not-completion,
  timeout, unsupported cancel, retention/deferred drop, idempotence, accounting,
  bounded history, stale/foreign identity and shutdown refusal/drain; RTX 3050
  tests cover real H2D parity, fence ordering, retention/release, validation,
  history bound/native operation pruning, failure injection via the internal
  forced-device-quarantine seam, process latch/shutdown refusal, and updated
  dense/expert/paged completion-time counters. Hardware device-loss/reset,
  recovery and independent RAMforge adapter tests remain **not executed**;
  manual validation **NOT TESTED**.
- **Boundaries that remain open:** RAMforge policy/adapter integration and
  Hub/status updates are not done by this local implementation; B1/B2/B3/COW
  exclusions (`F08`), hardware device-loss/fault-injection limits (`F09`) and
  legacy staging exclusions (`F10`) remain. FC-ASYNC-02 subsequently performs
  independent provider assurance and RAMforge consumer integration; see its
  evidence for the published provider candidate and integration state.
  Readiness verdicts remain: bounded async architecture design **Go with
  prerequisites**; pipeline implementation, real SSD→RAM→VRAM overlap and
  production readiness **No-Go**. The initial provider H2D job contract is
  locally implemented/tested, but that does not make the overall async pipeline
  or production stage GO. Manual validation **NOT TESTED**. Evidence:
  [`docs/evidence/FC_ASYNC_01_EXPERT_TRANSFER_2026-12-23/README.md`](evidence/FC_ASYNC_01_EXPERT_TRANSFER_2026-12-23/README.md),
  [`docs/evidence/FC_ASYNC_02_PROVIDER_ASSURANCE_2026-12-23/README.md`](evidence/FC_ASYNC_02_PROVIDER_ASSURANCE_2026-12-23/README.md).

## FC-ASYNC-03 multi-transfer lifecycle & failure assurance follow-up (2026-12-23)

FC-ASYNC-03 establishes the bounded multi-transfer pipeline foundation without
changing the additive provider contract version (`GPU_EXPERT_TRANSFER_CONTRACT_VERSION = 1`),
native upstream pin or native patch manifest:

- **Provider:** multiple distinct-resource transfer jobs can coexist on one
  runtime/device with independent identities, retention/stream/fence ownership,
  completion, accounting and unresolved-shutdown gating. Post-submit
  fence/submission failure now records a coherent `FailedRetained` job record
  (failed bytes, history, unresolved guard, process latch, retained ownership)
  instead of leaving only an unaccounted leak. Timeout overflow handling is
  explicit (`InvalidArgument`), and multi-job partial-failure/retention behavior
  is regression-tested on CPU and RTX 3050.
- **Consumer (RAMforge):** bounded pending/staging/group capacity, explicit
  three-stage separation of provider completion -> native registration ->
  explicit group publication, generic-binding refusal for unpublished group
  resources, cleanup barrier requiring publish/discard, partial-group failure
  retention, explicit safe-member discard, lifecycle/cancellation-stage reports,
  fail-closed refusal of synchronous registration/binding/overwrite after async
  failure, and coherent release/drain retry metadata. Detailed consumer evidence
  is recorded in RAMforge FC-ASYNC-03 report and Project #6.
- **Readiness verdicts unchanged:** this is the smallest bounded
  multi-transfer/publication foundation, not a scheduler, prefetch, overlap or
  performance implementation. Provider job execution and consumer polling remain
  owner-thread driven; in-flight cancellation, device-loss recovery,
  quantized/F16/BF16 async experts, real-model compatibility, overlap and
  production readiness remain **unsupported/untested/NO-GO**. Manual validation
  **NOT TESTED**. Evidence:
  [`docs/evidence/FC_ASYNC_03_TRANSFER_PIPELINE_FAILURE_ASSURANCE_2026-12-23/README.md`](evidence/FC_ASYNC_03_TRANSFER_PIPELINE_FAILURE_ASSURANCE_2026-12-23/README.md).
