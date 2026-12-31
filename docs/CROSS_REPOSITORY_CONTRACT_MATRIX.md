# Cross-repository public contract matrix (2026-12-19)

**Provider:** forgeCORE (`NeonMC23/forgeCORE`)  
**Consumer observed read-only:** RAMforge (`NeonMC23/RAMforge`) `main`
`1bb3cfe94ad9a4e6fdbdf60f5485ae6823b38d3e` (also RAMforge
`docs/research/REAL_MOE_CUDA_VALIDATION_2026-12-19/` and
`docs/research/NIGHT_CUDA_DEMAND_STREAMING_2026-12-19/`).  
**forgeCORE pre-campaign public `main`:** `6bf5e93b27394ea4f60f768d0d7c76c2fbef04fa`;
**contract/code revision:** `55166f98327187c45be245c7b734e90555ab2192`
(tree `b553a9d2b781b3328baf583a88a68d48a0f099df`).  
**Native pin:** `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`,
14 patches / 29 files after stabilization patch 0014.  
This campaign changed no public API, contract version or RAMforge pin.
Manual validation **NOT TESTED**.

> **Provider validation update (2026-12-31):** the FC-PAGED-FORK-01/B1,
> FC-PAGED-KV-B2, FC-PAGED-KV-B3 and FC-PAGED-KV-D08 rows below preserve
> publication-time history; the full 2026-12-31 campaign validated those
> implementations plus D09/D10 on isolated CPU/CUDA 13.5 native trees at exact
> `b13531` + 16 patches/30 files and RTX 3050 (CPU/CUDA workspace **589/0/90**
> each; targeted GPU **53/0**; `verify.sh --cuda` exit 0). RAMforge adoption
> and manual validation are unchanged/not performed; see
> [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

| Public contract / surface | Exact provider revision | RAMforge consumer / use | Verified semantics | Evidence classification | Known limitations / unresolved questions |
|---|---|---|---|---|---|
| R11.8 CPU streaming expert callback + unified `streaming` API (`STREAMING_CONTRACT_VERSION = 1`; `StreamingExpertHandler`, `StreamingExecution`, `StreamingHostBuffer`, resource observations) | Code `55166f9` (preserved by stabilization docs/patches) | RAMforge `dynamic_expert.rs` CPU path and regression tests | Registered host dense/expert resources, callback-scoped CPU demand, native `MUL_MAT_ID`/`MUL_MAT` direct consume (`copied_bytes=0`), per-resource fallback/consumption observations, lifecycle cleanup | **Implemented, Tested, Hardware-validated** for CPU paths + RAMforge real DeepSeek CPU logs (`dynamic_expert_real` 3/3 per RAMforge report) | Not new async API; CPU placement only; no cancellation hardware claim; no cross-repo API edits |
| R12.3 CUDA external experts (`CUDA_EXPERT_STREAMING_CONTRACT_VERSION = 1`; standalone `GpuExpertStreaming`, model `Context::gpu_expert_*`, `GpuExpertBufferDescriptor`, bind/release/observation; FC-PAGED-KV-B3 adds `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`) | Code `55166f9`; patch 0010; stabilization commits `55166f9`+ (no version bump); FC-PAGED-KV-B3 (2026-12-28) adds patch 0016 single-call expert group transactions and staged Rust prepare/commit, validated 2026-12-31 | RAMforge quiescent F32 manager/tests and previously real partial-offload path; callback bridge uses model-level store; safe model-level group API remains unchanged on adoption | Immutable device views, pointer identity/128-byte aligned public Rust validation, atomic group bind/replace, per-slice consumption, generation/stale rejection, deferred release completion; **FC-PAGED-KV-B3:** one native transaction validates complete tensor group under context gate/model mutex, stages map/table state, commits all-or-nothing, Rust stages plan then commits after native success and quarantines on unprovable outcome | **Implemented, Tested, Hardware-validated** for historical baseline on RTX 3050 F32 tiny fixture (`cuda_expert_streaming_real` 5/5 after fixes; prior R12.3 4/4), synthetic Q4_K/Q5_0/Q8_0 probes, RAMforge real DeepSeek Q4_K_M partial offload (per consumer evidence); FC-PAGED-KV-B3 **validated 2026-12-31** (CPU/CUDA workspace + RTX `native_cuda_model_expert_group_atomicity` passed) | Historical baseline limitations remain for raw-FFI/channel scope; **B3 native group single-call transaction resolved and validated 2026-12-31** (patch 0016), raw FFI/single-resource callers still outside Rust registry accounting; callback synchronous; F16/BF16/general dtypes outside validated scope; native raw-FFI alignment P2; D08 copy/COW byte rollback implemented and validated 2026-12-31 by FC-PAGED-KV-D08 |
| Callback-scoped CUDA expert demand (`CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION = 1`; `GpuExpertDemandHandler`, `GpuExpertDemandExecution`) | Code `55166f9`; stabilization commit `f4dc835` / `7e9de2b` behavior fixes, no ABI/version change | RAMforge `cuda_dynamic_expert.rs` production adapter, `cuda_dynamic_expert_real` direct/service F32 tests, real DeepSeek partial-offload evidence | Handler runs on decode thread after top-k/sync before routed `MUL_MAT_ID`, receives actual ids; callback handle non-escaping; target upload validates bounds/runtime/device; atomic bind/replace; stale generation rejects; demand error/panic/release-error rollback now restores pre-existing bindings; sole active/inflight context gate; release completion exact-generation; context teardown now syncs and clears native resources safely | **Implemented, Tested, Hardware-validated** on RTX 3050 F32 tiny fixture (`cuda_expert_demand_streaming_real` 5/5), prior synthetic MLA/Q4_K/Q5_0/Q8_0 probes, and RAMforge-reported real DeepSeek partial execution; campaign fixes add new RTX regressions for context drop, subset rollback and pre-existing binding rollback | Synchronous upload with targeted wait; no async overlap/in-flight decode cancellation contract; dense/shared/MTP fallback not counted; callback mutations require sole active/in-flight context; real DeepSeek not rerun by forgeCORE this campaign |
| Native fallback/coverage observation (`EXPERT_FALLBACK_CONTRACT_VERSION = 1`; `Context::expert_fallback_observation`, `StreamingExecution::fallback_observation`, `GpuExpertDemandExecution::fallback_observation`) | Code `55166f9`; patch 0013 (no format/version change); same stabilization tree | RAMforge adapter records per-window fallback distinction and budget/cleanup evidence | Per-routed-tensor fallback consumption/bytes, tracked/total tensors, bound/total experts, model-lifetime cumulative; exclusion of externally bound slots; zero-copy external consumption separately counted | **Implemented, Tested, Hardware-validated** for routed `MUL_MAT_ID` CPUs/CUDA paths on RTX 3050 (F32 and synthetic quantized/MLA probes; RAMforge real partial DeepSeek fallback arithmetic) | Routed experts only; does not count dense matrices, shared experts or MTP nodes; completion timing for async native counts is P2 |
| R13 async execution/event foundation (`GPU_ASYNC_EXECUTION_CONTRACT_VERSION = 1`; `GpuAsyncOperation`/`GpuAsyncTensor`, `GpuResourceFence`, `GpuGgmlSession` event interop, patch 0012) | Code `55166f9`; native patch 0012 unchanged (in 14-patch series) | RAMforge uses event/fence ordering for D2D/async integration/tests; not full overlapped scheduler | Targeted event record/wait/fence, operations retain input/output/leases until completion, failed handle enters quarantine/retains resources, successful drop waits; no global sync API guarantee | **Implemented, Tested, Hardware-validated** for event ordering and completion paths (`cuda_async_real` 3/3 RTX 3050); larger matrix **Untested** | No in-flight cancellation, no overlapped scheduler, no multi-thread/multi-context scheduler; async counter promotion P2; hardware fault injection untested |
| R12.4 CUDA paged-KV + ownership extension (`CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION = 1`, `NATIVE_STREAMING_RELEASE_COMPLETION_CONTRACT_VERSION = 1`, `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1`; FC-PAGED-FORK-01 adds `CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION = 1`) | R14 baseline code `55166f9` + stabilization commit `9a0ec47`; patch 0011 + 0014; FC-PAGED-FORK-01 (2026-12-27) adds patch 0015/native `llama_context_paged_kv_fork_sequence`; validated 2026-12-31 | RAMforge paged-KV/ownership adapters and real partial-offload/paged tests; consumer docs reference these contracts; populated fork workaround can be retired on adoption | Exact external block registration, sequence block tables, native store/attention kernels with direct external pages, metadata stream-ordered upload/free (patch 0014), operation leases/retentions for synchronous store/attn, D2D copy completion fences, fork/shared refs, COW planning/commit with native committed-token sync, deferred release completion; **FC-PAGED-FORK-01:** atomic populated model-level fork sharing block tables/cell membership with exact generation validation and allocation-failure rollback | R14 baseline **Implemented, Tested, Hardware-validated** on RTX 3050 (`cuda_paged_kv_real` 5/5 applicable, `cuda_paged_kv_ownership_real` 3/3); FC-PAGED-FORK-01 **validated 2026-12-31** (16-patch replay/build + RTX populated-fork test passed) | B2 generic `Memory` surgery while GPU paged open guarded and mirror coherence validated by FC-PAGED-KV-B2 (`PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION = 1`), validated 2026-12-31; B3 native expert group atomicity implemented and validated by FC-PAGED-KV-B3 (patch 0016, `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`); D08 provider copy/COW destination-byte transaction implemented and validated by FC-PAGED-KV-D08 (`CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1`, `FailedRolledBack`, pre-image staging + verified restoration + fail-closed quarantine) and D09/D10 scratch hardening passed CPU/CUDA workspace; read-only access/committed store range P2; model Qwen2.5 env test skipped without model path; B1 populated model fork validated 2026-12-31 (patch 0015) |
| R12.0 GPU runtime foundation (`GPU_RUNTIME_CONTRACT_VERSION = 1`; `GpuRuntime`, safe handles/leases/transfers/events, `forge-staging::gpu_driver` internal) | Code `55166f9` + stabilization `5bc71f2`/`c1152ba`; no public ABI/version change | RAMforge `gpu_runtime.rs`/manager uses R12.0 allocations/streams/fences; all consumers use safe `forge-core` APIs | Runtime-minted handles/generations; host/device/D2D transfers; lease/binding/generation/refcount accounting; fail-closed free/destroy errors; shutdown fails closed on quarantine/active keepalive; keepalive serialized with shutdown | **Implemented, Tested, Hardware-validated** on RTX 3050 `gpu_foundation_cuda` 7/7 + CPU `gpu_foundation` 4/4; staging CUDA 11/11 | CUDA error injection for free/destroy untested; raw-FFI generation-zero wildcard and view-accounting P2; not multi-thread/multi-process safe; no shared stream import |
| R15/R15.1 safety contract (`GPU_SAFETY_CONTRACT_VERSION = 1`; quiescent gates/quarantine/observations) | Code `55166f9` + `6bf5e93` docs baseline; no contract version change in stabilization | RAMforge safety observations/tests and failure-path expectations | Failures retain/quarantine rather than freeing uncertain resources; process terminal latch; CPU preserved after GPU latch; context deletion leaks unsafe state when quarantined; new teardown checks fail closed | **Implemented, Tested, Partially hardware-validated** (normal-path CUDA and child-process synthetic fault tests; no GPU reset/hardware fault injection) | No in-process recovery/reset; fatal native CUDA abort remains process-fatal; process-global latch affects independent contexts |
| Native patch/pin contract (llama.cpp/ggml `v0.5.0` `7fe450e…`; 14 patches / 29 files) | `55166f9` code + patch 0014 in stabilization tree; manifest hashes updated | RAMforge pins forgeCORE revision and builds its own pinned native tree; no direct upstream pointer | Clean replay from pinned upstream reproduces all 29 changed files; header/ABI probes compile; additive patch 0014 only alters paged-KV metadata ordering | **Implemented, Tested** (`native_patches.py hash-check/verify-applied/verify-series`; CUDA target rebuild) | No new upstream pin; GPU patch changes require matching manifest; hardware validation only RTX 3050/CUDA 13.5.37 cache environment; CPU build unaffected by patch 0014 |

## Open cross-repository questions / next handoff

1. **RAMforge pin/adoption:** keep `55166f9`; stabilization fixes are
   additive and present in forgeCORE docs/public tree but do not require a
   pin change until RAMforge chooses a separate adoption/regression window.
2. **Real-model scope:** RAMforge owns any further real DeepSeek policy work
   (quantized admission, partial placement, retained-weight VRAM budget) and
   any smaller real-model artifact for non-fixture proof; forgeCORE does not
   modify RAMforge.
3. **Paged-KV deferred blockers:** agree whether generic `Memory` surgery is
   rejected while GPU paged KV is open; **update 2026-12-27:** populated model
   fork now has the provider-owned native fork contract (FC-PAGED-FORK-01,
   patch 0015, `CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION = 1`, validated
   2026-12-31); B2 generic `Memory` mutation/mirror coherence guard now exists
   via FC-PAGED-KV-B2 (`PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION = 1`,
   validated 2026-12-31); B3 group atomicity now exists via
   FC-PAGED-KV-B3 (additive patch 0016 and
   `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`);
   D08 copy/COW destination-byte rollback now exists via FC-PAGED-KV-D08
   (`CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1`,
   `GpuOperationSafetyState::FailedRolledBack`). B1/B2/B3/D08 and provider
   D09/D10 passed the 2026-12-31 CPU/CUDA/RTX 3050 validation campaign; see
   [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).
   RAMforge adoption remains separate and unperformed.
4. **Future async pipeline:** requires a new additive contract and RAMforge
   policy milestone after the prerequisites in
   [`ASYNC_PIPELINE_READINESS.md`](ASYNC_PIPELINE_READINESS.md); do not treat
   current synchronous callback contract as an overlapped scheduler.

## Design follow-up (2026-12-19)

This matrix records the stabilization campaign's read-only contract audit. The
subsequent `ASYNC-PIPELINE-ARCHITECTURE-DESIGN-2026-12-19` design proposal and
current convergence classifications (not an accepted public contract) are in
[`RAMFORGE_PROVIDER_CONTRACT.md`](RAMFORGE_PROVIDER_CONTRACT.md); the
`55166f9` vs `635cc40` provider-baseline decision is in
[`PROVIDER_COMPATIBILITY_DECISION.md`](PROVIDER_COMPATIBILITY_DECISION.md).
No public API/ABI/contract version, dependency pin or native patch was changed
by the design campaign; manual validation remains **NOT TESTED**.

