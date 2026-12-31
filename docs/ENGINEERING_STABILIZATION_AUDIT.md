# Engineering stabilization audit — forgeCORE (2026-12-19)

**Campaign:** `ENGINEERING-STABILIZATION-HARMONIZATION`  
**Owner:** forgeCORE engineering conversation (`NeonMC23/forgeCORE` only)  
**Observed starting public `main`:** `6bf5e93b27394ea4f60f768d0d7c76c2fbef04fa` (tree `cbc64317b572714726e1da45c6f1d9d5ac152b25`); contract/code revision `55166f98327187c45be245c7b734e90555ab2192` (tree `b553a9d2b781b3328baf583a88a68d48a0f099df`).  
**RAMforge observed consumer:** `main` `1bb3cfe94ad9a4e6fdbdf60f5485ae6823b38d3e`, pin `forge-core` `55166f98327187c45be245c7b734e90555ab2192` unchanged.  
**Native baseline:** `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`; 13 patches / 29 files before this campaign; **14 patches / 29 files** after patch 0014.  
**Evidence rule:** every guarantee below states its exact classification; source inspection alone is not hardware validation. Manual validation is **NOT TESTED**.

> **Post-publication validation addendum (2026-12-31):** the B1/FORK-D01,
> B2/D02, B3/D03 and D08 rows below preserve the 2026-12-19 audit baseline and
> the 2026-12-27/28 implementation updates; full CPU/CUDA/RTX 3050 validation
> on 2026-12-31 passed for those features plus D09/D10 (CPU/CUDA workspace
> **589/0/90** each, 53 targeted GPU tests **53/0**, `verify.sh --cuda` exit 0).
> See
> [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

This file is the findings baseline established before remediation. It is a dated audit
record; see
[`ENGINEERING_STABILIZATION_REMEDIATION.md`](ENGINEERING_STABILIZATION_REMEDIATION.md)
for corrections and remaining blockers and
[`ASYNC_PIPELINE_READINESS.md`](ASYNC_PIPELINE_READINESS.md) for the readiness
decision.

## 1. Representative native traces

| Subsystem | Public entry → native path | Invariants traced | Evidence classification |
|---|---|---|---|
| R12.0 device/allocation/lease/stream runtime | `GpuRuntime::{allocate,allocate_host_*,create_stream,submit_transfer,shutdown}` → `forge-staging/native/gpu_runtime.cpp` resource/stream/event/operation maps and CUDA driver API | handle generation checked; resource bytes accounted; pending operations/leases block strict release; deferred Drop waits for active users; shutdown drains CUDA contexts, refuses quarantine | **Implemented + Tested + Hardware-validated** for successful/validation/quarantine paths on RTX 3050 (`gpu_foundation_cuda` 7/7); **failure-injection** of CUDA free/destroy errors **Untested** before remediation |
| Legacy staging buffer primitives | `forge_staging::Engine` / `StagingBuffer` → `staging.cpp` `fstage_*` | async copy enqueued only on owned stream; buffer cannot be released while in-flight; errors fail closed; shared primary context retains matching release | **Implemented** but **P0/P1 defects found** in post-submit error and drop paths; hardware tests covered happy path/validation/busy only |
| Shared native streaming registry | `NativeStreamingRegistry::{register,bind_group,unbind_group,begin_operation,acquire_lease,release,release_with_completion}` → `native_streaming.rs` `ResourceCore`/`ReleaseTracker` | exact `(id, generation)` identity; no stale/ABA acceptance; payload lives while leases/retentions exist; completion is exact-generation; quarantined payloads are never freed | **Implemented + Tested** (`native_streaming.rs` ABA/deferred/quarantine tests); **P1 shadowing hole** found for re-registering released id+generation |
| Callback-scoped CUDA expert demand | `Context::set_gpu_expert_demand_handler` → native `ffn_moe_topk`/`ffn_moe_out` observer → `gpu_expert_demand_trampoline` / `gpu_expert_release_trampoline` → `GpuExpertDemandExecution` → model `expert_data` tables / `MUL_MAT_ID` | callback handle non-escaping; registration/pointer identity; atomic bind/replace with generation check; demand error/panic and release error/panic rollback; sole active/inflight context gate; zero native `copied_bytes`; fallback only on model-storage slots | **Implemented + Tested + Hardware-validated** on F32 tiny fixture and synthetic Q4_K/Q8_0/Q5_0/DeepSeek2-MLA probes; RAMforge separately reports real Q4_K_M DeepSeek partial-offload RTX 3050 execution (consumer evidence, not rerun here). **P0 teardown** and **P1 rollback** defects found |
| CUDA context/observer lifecycle | `Context::drop` → `context.rs` → native `llama_free` / `~llama_context` / `set_expert_demand_observer` | native observer user_data valid until clear; external payloads live until native unregister/binding cleared or quarantined; no free while execution lease held | **Implemented but defective** before remediation (**P0**); drop-without-synchronize path not tested; after fix **Hardware-validated** by new RTX regression |
| CUDA dense/expert external buffers | `GpuDenseStreaming` / `GpuExpertStreaming` / `Context::gpu_expert_*` → R12.0 domain pointers → patch 0009/0010 non-owning ggml CUDA buffers | exact external pointer identity; immutable layout/alignment validation; direct `MUL_MAT`/`MUL_MAT_ID`; leases protect payload; shutdown blocked by keepalive | **Implemented + Hardware-validated** for F32/synthetic quantized classes; **P1 keepalive race** found between pointer read and keepalive increment |
| CUDA paged-KV/attention | `GpuPagedKv::{store_layer,attn_layer,*_async,copy_block,cow_prepare_write}` → patch 0011 custom CUDA ops / metadata + external page pointers; model path `Context::gpu_paged_kv_*` | metadata visible before kernel; metadata lifetime until kernel completion; input/output tensors & blocks survive until sync/completion; copy/fork/COW generation and ownership rules; no payload staging | **Implemented + Hardware-validated** for F32/F16/BF16 kernels/parity/COW/async on RTX 3050; **P0 metadata ordering/lifetime**, **P1 sync retention**, **P1 copy error wait**, **P1 stale COW committed count**, and P1/P2 mirror/fork/config gaps found |
| Async execution/fences | `gpu/async_exec.rs` + `GpuDenseStreaming::matmul_bound_async` / `GpuExpertStreaming::mul_mat_id_selected_async` / paged async methods + patch 0012 → `GpuResourceFence` | completion fence retained; leases/tensors retained until completed/failed; failed operation quarantines and never frees; cancellation unsupported while pending | **Implemented + Tested + Hardware-validated** for successful completion/fence ordering; **P2** counters increment at enqueue not completion; live in-flight cancellation unsupported |
| Native patch build/integration | `patches/native-manifest.json`, `scripts/native_patches.py`, `forge-sys/build.rs` | ordered clean replay reproduces exact applied tree; headers/ABI/layout probes compile against pinned headers | **Implemented + Tested** (`hash-check`, `verify-applied`, `verify-series`); before remediation 13 patches / 29 files; after 14 / 29 |

## 2. Cross-repository contract audit (read-only consumer check)

RAMforge `main` `1bb3cfe` pins forgeCORE `55166f9` and consumes only safe
`forge-core` APIs (`Cargo.toml`/`Cargo.lock` pin check in its
`forgecore_dependency_contract.rs`; no raw `forge-sys`/CUDA FFI). Its
`cuda_dynamic_expert.rs` uses `GpuExpertDemandHandler`/
`GpuExpertDemandExecution`, callback allocate/upload/register/bind/release
with completion, `resources()`, `state()`, `fallback_observation()`, and the
public `DType`/row-size metadata. Observed contract boundaries match
forgeCORE ownership:

- forgeCORE owns native callback timing/gating, device allocation/views,
  upload ordering, identity/generations, binding, native consumption and
  fallback counters, completion and rollback.
- RAMforge owns admission `F32/Q4_K/Q5_0/Q8_0`, cache/residency/budgets,
  placement selection (GPU layers 24–26), corruption/fault injections and
  diagnostics.
- **Observed consumer assumptions:** RAMforge's handler creates resources in
  the demand callback and releases them in `on_expert_release`; it expects
  `release_expert_buffer_with_completion` to preserve completion after
  native unregister and expects `Context` teardown not to free native-bound
  payloads. The pre-fix context teardown P0 violated the latter contract; the
  fix restores it. No RAMforge change is required for this campaign.
- **No cross-repository defect requiring a RAMforge edit was established.**
  The remaining real-model target gap is RAMforge policy/footprint (see
  `REAL_MOE_CUDA_COMPATIBILITY.md` and `CROSS_REPOSITORY_CONTRACT_MATRIX.md`).

## 3. Findings baseline (severity ordered)

| ID | Severity | Finding | Invariant / concrete failure | Ownership | Status |
|---|---|---|---|---|---|
| FC-STAB-001 | **P0** | Context teardown cleared observers/cleaned GPU expert store before native completion/execution lease release | `Context::drop` called `llama_free`/cleanup while decode's `execution_lock` remained held; native observer clear and expert unbind/unregister returned BUSY and errors were ignored; Rust observer/store payloads could be freed while native tables/graphs still referenced them | forgeCORE | **Fixed** (f4dc835) + RTX regression |
| FC-STAB-002 | **P0** | Legacy staging async submission/error paths freed host/device memory without proven quiescence | `fstage_transfer_submit*` returned error after enqueuing copies without marking buffer/engine in-flight; `query`/`wait` errors cleared in-flight without proving stream quiescence; buffer release could free DMA source/destination | forgeCORE | **Fixed** (c1152ba) + RTX tests; mid-copy CUDA fault injection not executed |
| FC-STAB-003 | **P0** | Paged-KV CUDA metadata copy/free was not ordered on the non-blocking compute stream | metadata allocated/copied on runtime default stream and freed immediately after launching kernel on `ctx.stream()` (non-blocking); potential stale metadata read and device free race | forgeCORE native patch series | **Fixed** via patch 0014 (6265757) + RTX paged/async/ownership tests |
| FC-STAB-004 | **P1** | Expert subset-unbind rollback corrupted full binding group | after native mid-group unbind failure, rollback called `bind_expert_group_replacing` with only requested subset, dropping previously bound omitted experts from Rust while native still had them bound | forgeCORE | **Fixed** (f4dc835) + RTX regression |
| FC-STAB-005 | **P1** | Callback rollback ignored pre-existing bindings changed in the window | demand error/panic/release cleanup only unregistered resources created in callback; a binding/unbinding of a pre-registered resource remained active after failure/release | forgeCORE | **Fixed** (7e9de2b) with per-window binding snapshots + RTX regression |
| FC-STAB-006 | **P1** | Staging engine destroyed shared primary CUDA context | `fstage_engine_destroy` used `cuCtxDestroy` after `cuDevicePrimaryCtxRetain`; destroying one engine could invalidate another engine/runtime sharing the primary context | forgeCORE | **Fixed** (c1152ba) with checked `cuDevicePrimaryCtxRelease` + RTX multi-engine test |
| FC-STAB-007 | **P1** | Dropping `StagingBuffer` during in-flight transfer leaked handle and wedged Engine | `Drop` called strict release, got BUSY, discarded handle; native buffer remained in engine forever | forgeCORE | **Fixed** (c1152ba) with native `fstage_buffer_drop` deferred release + RTX test |
| FC-STAB-008 | **P1** | GPU runtime destroy/free error paths could leave partially destroyed runtime live / ignore CUDA errors / poll quarantine bypassed | phase-2 early return left freed CUDA objects reachable; `cuMemFree`/unregister errors ignored while erasing accounting; stream release/transfer submit could act after poll raised quarantine | forgeCORE | **Fixed** (5bc71f2) fail-closed cleanup/accounting + print guards; CUDA failure injection **Untested** |
| FC-STAB-009 | **P1** | External streaming keepalive raced with runtime shutdown | `runtime_streaming_keepalive` increment did not take `alive` lock; pointers were read before keeping alive, so shutdown could free allocation first | forgeCORE | **Fixed** (5bc71f2) keepalive checks/increments under `alive` read lock; callers reordered; unit test added; concurrent stress **Untested** |
| FC-STAB-010 | **P1** | Deferred-release tracker shadowed re-registration of same id+generation | registry accepted new live resource with same id+generation while retired tracker remained in `released`; lookup returned old outcome/completion | forgeCORE | **Fixed** (5bc71f2) reject registration with release history + unit test |
| FC-STAB-011 | **P1** | Synchronous `GpuPagedKv::{store_layer,attn_layer}` did not retain inputs/output/blocks until synchronize | non-blocking kernels could outlive dropped K/V/Q/output or released block payload; post-submission `record_io` error dropped tensors/leases | forgeCORE | **Fixed** (9a0ec47) operation lease + input/output retention + RTX test (lease-safe; not exclusive read/write conflict enforcement) |
| FC-STAB-012 | **P1** | Paged D2D copy failure paths ignored wait failures and dropped leases before proof | after K/V/fence submission error, ignored `wait()` result could release source/destination while copy in flight | forgeCORE | **Fixed** (9a0ec47) fail-closed abort helper quarantines/retains on unproven completion + RTX ownership tests; injected mid-transfer fault **Untested** |
| FC-STAB-013 | **P1** | Model-level GPU paged-KV COW used stale Rust `committed_tokens` after decode | Rust mirror only updated on bind; decode advanced native positions; COW native commit rejected or used stale count | forgeCORE | **Fixed** (9a0ec47) queries native `sequence_info` and syncs mirror before COW; existing model paged tests pass; post-decode COW direct regression **Untested** (code-audited) |
| FC-STAB-014 | **P2** | Model paged-KV open order could leave native configured after session construction failure; first block chose runtime | invalid layout/failed open left native configured state; runtime arg not pinned by open | forgeCORE | **Fixed** (9a0ec47): session constructed first, runtime owner stored, model geometry prechecked before native configure |
| FC-STAB-D01 | **P1 (deferred)** | Model-level `gpu_paged_kv_fork_sequence` cannot fork populated sequences | native `paged_kv_set_sequence` requires destination committed count == cells; native copy of paged cells not exposed; only empty-sequence fork validated | forgeCORE native/Rust API design | **Resolved and validated 2026-12-31** (`FC-PAGED-FORK-01`, native patch 0015; `native_cuda_model_paged_kv_populated_fork` passed **6/0** ownership suite) |
| FC-STAB-D02 | **P1 (deferred)** | Generic `Context::memory()` sequence surgery diverges from GPU paged mirror | `clear`/`copy_seq`/`keep_seq`/`remove_range` mutate native paged tables/refcounts without updating Rust `PagedKvStore` mirror | forgeCORE + API policy | **Resolved and validated 2026-12-31** (`FC-PAGED-KV-B2`, 2026-12-28: fail-closed generic Memory/legacy-bridge/state-IO guards + native/mirror coherence validation; CPU/CUDA workspace and RTX `native_cuda_model_paged_kv_mutation_integrity_guards` passed) |
| FC-STAB-D03 | **P1 (deferred)** | Expert group bind/unbind is per-resource native RPCs, not one native atomic call | another thread/raw FFI can interleave native calls between group members; safe Rust ownership currently confines normal use to one thread/context, and rollback is hardened for the single-thread failure paths | forgeCORE native contract | **Resolved and validated 2026-12-31** (`FC-PAGED-KV-B3`, 2026-12-28: additive native patch 0016 single-call expert group bind/replace/unbind transaction + staged Rust prepare/commit/outcome verification, `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`; `native_cuda_model_expert_group_atomicity` passed) |
| FC-STAB-D04 | **P2** | Raw-FFI external expert alignment check accepts 64 while CUDA path consumes 128 | safe Rust validates 128; raw FFI path can install 64-byte-aligned pointer and hit backend reject/assert | forgeCORE native patch | **Open P2** (harden native validation) |
| FC-STAB-D05 | **P2** | `Context::cuda_record_event`/`wait_for_event` lack runtime/device ownership validation | mismatched event can return native error and quarantine context instead of typed `InvalidArgument` | forgeCORE | **Open P2** |
| FC-STAB-D06 | **P2** | Async counters increment at submission; CPU IQP dense path omits consume increment and aggregate fallback math unchecked | consumption observation can report attempt before completion; IQP dense resource reports zero; extreme fallback sums can overflow | forgeCORE native/Rust | **Open P2** (needs completion-promotion accounting and checked native arithmetic) |
| FC-STAB-D07 | **P2** | GPU runtime accepts generation `0` wildcard on handle calls; view bytes booked as host registration; host I/O lacks drop-requested check | raw-FFI stale-generation weakening and misleading accounting; safe Rust always passes exact generations | forgeCORE | **Open P2** (tighten raw-FFI contract) |
| FC-STAB-D08 | **P2** | Multi-copy COW failure after earlier successful copies leaves spare destination bytes modified | original mapping is preserved but copied-to spare blocks are not rolled back; operation is not byte-transactional | forgeCORE | **Resolved and validated 2026-12-31** (`FC-PAGED-KV-D08`, 2026-12-28: pre-image staging of destination K/V bytes before writes, dirty-range verified restoration on proven-quiescent failures, `FailedRolledBack` safety, fail-closed quarantine when quiescence/restoration is unproven for provider `copy_block`/`cow_prepare_write`; `CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1`; `native_cuda_paged_kv_byte_transaction_restores_destinations` passed) |
| FC-STAB-D09 | **P2** | Paged sequence replacement accepts same generation; native register/set sequence mutation not OOM-atomic | same generation hides table replacement; `bad_alloc` mid-update can leave refcount/table divergence | forgeCORE native patch | **Open P2** |
| FC-STAB-D10 | **P2** | Paged block registration accepts read-only views; store positions beyond committed range are invisible | runtime access contract and caller expectation need validation/commit synchronization | forgeCORE | **Open P2** |
| FC-STAB-D11 | **P2** | Legacy staging `g_buffers` tombstones retained after release; transfer/lease history records bounded only by runtime lifetime | memory/handle table growth over long runtime; not a UAF | forgeCORE | **Open P2/P3 maintainability** |

## 4. Tested guarantees and their limits (current tree)

- **Implemented/Tested/Hardware-validated:** R12.0 CPU/CUDA allocation,
  streams/events/fences, H2D/D2H/D2D, leases, deferred Drop, shutdown
  quarantine (`gpu_foundation` 4/4 CPU; `gpu_foundation_cuda` 7/7 RTX 3050;
  `cuda_async_real` 3/3; `cuda_dense_streaming_real` 2/2;
  `cuda_deferred_release_real` 2/2).
- **Implemented/Tested/Hardware-validated after remediation:** context
  teardown without synchronize (`native_cuda_context_drop_without_sync_cleans_model_bindings`);
  callback rollback of pre-existing bindings
  (`native_cuda_demand_rollback_restores_preexisting_bindings`);
  subset-unbind rollback (`native_cuda_callback_rollback_preserves_preexisting_full_group`);
  staging deferred Drop/shared primary context
  (`drop_while_in_flight_defers_release_until_wait`,
  `multiple_engines_share_primary_context_retain_safely`);
  synchronous paged store/attn lease retention
  (`native_cuda_standalone_sync_store_and_attn_hold_leases_until_sync`).
- **Partially validated:** quantized CUDA callback dtypes (`Q4_K`/`Q5_0`/`Q8_0`)
  and MLA graph were exercised on synthetic fixtures in prior campaign and real
  partial-offload DeepSeek Q4_K_M execution was reported by RAMforge
  (`1bb3cfe` evidence). forgeCORE this campaign did not execute the real
  DeepSeek model itself; no real-model F32 artifact exists locally.
- **Unsupported/Untested/Deferred:** live in-flight CUDA cancellation,
  async SSD→RAM→VRAM overlap, full-model arbitrary GPU execution, populated
  model paged fork, generic Memory surgery during active GPU paged KV,
  hardware fault/device-loss injection, MTP graph demand release, dense/shared
  expert fallback accounting, performance claims and all non-validated dtypes
  (F16/BF16 and other quantization formats not in the validated set).
- **Manual validation:** **NOT TESTED**.

## 5. Preservation and scope

Original local forgeCORE `main` `33765e3244c8e33b4dc66cebc79a583768666c19`
with dirty `docs/roadmap/R13_R17_NATIVE_EXECUTION_ROADMAP.md`, prior campaign
worktrees/branches and RAMforge/Studio/root repositories were preserved.
Sharing of model artifacts was avoided; no downloads/copies/conversions or
model relocation occurred. All conclusions above are at exact source
revisions recorded in this document and in the remediation log; historical
evidence remains dated and separate.
