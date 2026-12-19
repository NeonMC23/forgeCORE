# Real-model MoE compatibility audit — callback-scoped CUDA expert demand

Status: **current reference** (`REAL-MOE-CUDA-VALIDATION-2026-12-19`, 2026-12-19).
Public contract revision audited:
`55166f98327187c45be245c7b734e90555ab2192` (`CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION = 1`,
`EXPERT_FALLBACK_CONTRACT_VERSION = 1`, native patch 0013, 13-patch / 29-file
series on upstream pin `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`).
This campaign made **no native patch or public API change**; findings/evidence
are recorded here and under
[`docs/evidence/REAL_MOE_CUDA_VALIDATION_2026-12-19/`](evidence/REAL_MOE_CUDA_VALIDATION_2026-12-19/).

## 1. Question and answer

**Is the current public callback-scoped CUDA contract sufficient for
non-fixture F32 MoE execution?**

- **At the native API/graph level, yes for the supported routed-expert tensor
  layout, with explicit limitations below.** The contract invokes the handler
  at `ffn_moe_topk-<layer>` after actual top-k completion/backend sync and
  before routed CUDA `MUL_MAT_ID`, binds external device slices through the
  model slot table, and reports per-resource consumption plus routed-expert
  fallback counters. A synthetic DeepSeek2-MLA architecture probe (1 dense lead
  layer, 1 MoE layer, MLA with `kv_lora_rank=8`, shared-expert branch, 3 routed
  tensors) passed normal CPU/GPU parity and callback `MUL_MAT_ID` parity on the
  RTX 3050 (`0` GPU diff, `3.17e-6` CPU diff, callback corruption diff
  `0.058843`, 6 native external consumptions, fallback 0, zero residue).
- **No non-fixture F32 local MoE artifact exists in the RAMforge inventory**,
  so no real-model F32 callback hardware validation was performed. The only
  local MoE family with real data is DeepSeek-Coder-V2-Lite Q4_K_M, which has
  **zero F32 routed tensors** and is quantized (`Q4_K`/`Q8_0`/`Q5_0`).
- **The current native contract already accepts/exercises the DeepSeek dtype
  classes on a synthetic fixture:** a mixed `Q4_K` gate/up + `Q8_0`/`Q5_0`
  down synthetic Qwen2MoE fixture passed RTX 3050 callback upload/bind/consume/
  parity/corruption/rollback/fallback tests (`0` GPU parity, `2.41e-4` CPU
  parity, corruption `0.6014`, 27 native consumptions, `copied_bytes=0`,
  fallback 0 full / 13→25 partial with external consumption unchanged at 2).
  This is synthetic-fixture hardware evidence, **not** real DeepSeek execution.
- **Actual non-fixture CUDA execution is blocked by consumer policy and model
  footprint, not by a missing native callback API:** RAMforge's current
  `CudaDynamicExpertBridge` rejects non-F32 metadata before calling forgeCORE;
  DeepSeek-Coder-V2-Lite Q4_K_M is 9.653 GiB (9.527 GB routed) on a ~4 GiB
  RTX 3050 / 15 GiB host, so full GPU offload is impossible and a mixed
  CPU/CUDA placement policy is required.

**No native code or public API change is required or justified by this
campaign.** A future joint milestone that wants real DeepSeek execution should
be a RAMforge policy/integration task (dtype admission within validated
classes, partial GPU placement, VRAM accounting for retained model weights) or
should provide a smaller memory-feasible real F32/quantized MoE artifact for a
non-fixture hardware run.

## 2. Local candidate inventory evaluated (supplied by RAMforge via Hub/public artifacts)

| Candidate | Architecture / metadata | Routed experts & dtypes | Feasibility against current contract / RTX 3050 | Disposition |
|---|---|---|---|---|
| `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M` | `deepseek2`, 9.653 GiB, 27 layers (1 dense lead), MLA `kv_lora_rank=512`, shared experts 2 | 78 routed tensors: `ffn_down_exps` 26 (12 `Q8_0`, 14 `Q5_0`), `ffn_gate_exps`/`ffn_up_exps` 52 `Q4_K`; 9,527,361,536 routed bytes; 0 F32 | Native descriptor accepts Q4_K/Q5_0/Q8_0; synthetic MLA and mixed-dtype probes pass. RAMforge F32 policy rejects before session; 9.65 GiB cannot fully fit 4 GiB VRAM, needs mixed CPU/CUDA layer policy and retained model-weight accounting; real DeepSeek not executed | **Metadata + synthetic architecture/dtype proof only; real CUDA execution blocked** |
| `Qwen3.8-177B-Flash-Next-Uncensored-IQ2_M` | `qwen4exp`, 74.586 GiB in 2 shards, 48 layers, 512 experts/10 used, QSA indexer, PLE 160, 24 heads / 2 KV | 144 routed tensors: 96 `IQ2_S`, 48 `IQ4_NL`; 48,444,211,200 routed bytes; ~30.3 GiB estimated active | Outside mapped/validated dtype set (`IQ*` not in forgeCORE matrix set), RAMforge execution registry unsupported, 4 GiB VRAM / 15 GiB host cannot hold artifact/active bytes | **Metadata-only / do-not-attempt; no forgeCORE fix can make it feasible** |
| Other local models | Dense, audio/vision/TTS or non-MoE | No routed experts | Not callback/expert target | Excluded |
| Synthetic `tiny-qwen2moe` | 2 layers / 6 routed tensors / 24 experts F32 fixture | F32 | Already hardware-validated by prior campaign and this campaign's synthetic dtype/MLA probes | **Synthetic regression baseline only; never counted as non-fixture success** |

## 3. Phase A contract audit facts

Verified against public source (`crates/forge-core/src/gpu/expert_demand.rs`,
`context/gpu_expert.rs`, `gpu/expert.rs`, `streaming.rs`) and native patches
0004/0007/0010/0013:

- **Demand timing/identity/lifetime:** `on_expert_demand` runs synchronously on
  the decode thread at `ffn_moe_topk-<layer>` after top-k completion and
  backend synchronization and before routed CUDA `MUL_MAT_ID`. The request
  carries execution generation, layer, raw selected ids, sorted/deduplicated
  unique experts, `n_expert_used`, `n_tokens`; release runs after
  `ffn_moe_out-<layer>` or on native cancellation. `GpuExpertDemandExecution<'_>`
  is callback-lifetime-only and cannot escape by safe Rust lifetime.
- **Allocation/upload/ordering:** callback-scoped `allocate_device_buffer`
  allocates R12.0 device-local memory; `upload_host_bytes` validates
  nonempty/runtime/device/placement/RW/offset/bounds, stages into temporary
  pinned host memory, submits one targeted default-stream H2D transfer and
  waits only that transfer, returning explicit byte/staging/wait accounting.
  No hidden global device/backend synchronization; native consumption remains
  `copied_bytes = 0`.
- **Binding/identity/generations:** `register_expert_buffer` validates
  same-runtime/device, 128-byte alignment, `blk.<layer>.*_exps.weight` layout,
  shape/dtype/slice bytes, tensor metadata and native pointer identity;
  `bind_expert_group`/`unbind_expert_group` atomically update tensor-scoped
  slot maps; stale binding or resource generations reject without changing
  existing state.
- **Sole-context/reentrancy/leases:** native mutation gate permits callback
  mutations only for the sole active and sole in-flight context; second active
  context or non-callback in-flight mutation returns `Busy`. Rust handler/store
  borrow checks reject reentrancy. Model-level callback operations do not expose
  a lease token; the scheduler sync/decode gate and sole-context rule protect
  the window.
- **Failure/rollback/completion:** demand errors/panics and invalid window ids
  automatically unbind/release resources created in that window; release
  errors/panics still retire window resources; explicit unbind and
  `release_expert_buffer_with_completion` are supported; exact-generation
  completion destruction is verified. A live hardware `Cancelled` window test
  is still absent (native cancellation path exists and reuses cleanup).
- **Consumption/fallback:** bound external resources increment per-resource
  `consume_count` (zero copy); patch 0013 increments native model-storage
  fallback counters only on actual CPU/CUDA `MUL_MAT_ID` fallback branches for
  routed-expert slots. Counters are per-tensor/routed-expert only, cumulative
  across model lifetime/contexts; dense matrices and shared-expert branches are
  not fallback-counted.
- **Architecture naming/MTP caveat:** DeepSeek2 MoE layers use
  `build_moe_ffn`, which emits `ffn_moe_topk`/`ffn_moe_out`; shared experts are
  separate dense `build_ffn` (remain model-owned). Fused `ffn_gate_up_exps` is
  classified as routed and accepted by name/layout. MTP/NextN graphs use
  `mtp_ffn_moe_out` for release; `load_mtp` is false by default and not exposed
  by forgeCORE `ModelOptions`, so MTP graph callback release is not validated.

## 4. Synthetic hardware probes (explicitly not non-fixture claims)

Temporary deterministic fixtures generated locally (no downloads/copies of
real models); scripts and logs are retained under
[`docs/evidence/REAL_MOE_CUDA_VALIDATION_2026-12-19/repro/`](evidence/REAL_MOE_CUDA_VALIDATION_2026-12-19/repro/):

1. **DeepSeek2 MLA architecture probe (F32, 1 dense lead + 1 MoE layer, 2
   experts / 1 used, shared expert, 3 routed tensors):**
   - normal CPU/GPU decode diff `1.49e-8`;
   - callback path: 2 demand windows, GPU parity `0`, CPU parity `3.17e-6`,
     callback corruption diff `0.058843`, 6 native external consumptions,
     full fallback `0`, replacement probe unconsumed, zero residue.
2. **DeepSeek dtype-mix probe (Qwen2MoE, 2 layers, 4 experts / 2 used; gate/up
   `Q4_K`, down layer0 `Q8_0`, layer1 `Q5_0`; E=256):**
   - normal CPU/GPU decode parity `1.29e-4`;
   - callback suite 3/3: GPU parity `0`, CPU parity `2.41e-4`/`1.58e-4`,
     corruption diff `0.6014`, 27 external consumptions, `copied_bytes=0`,
     full-binding fallback `0`; partial binding fallback `13` / `74240` bytes,
     then cumulative `25` with external consumptions unchanged at `2`;
     failure/panic/release/sole-context rollback clean, explicit completion
     destroyed, zero runtime/native residue.

These probes establish synthetic architecture/dtype compatibility only. They
do **not** establish real DeepSeek execution, real-model quantized parity,
performance, or non-fixture success.

## 5. Remaining forgeCORE / RAMforge ownership

- **forgeCORE-owned:** native callback dispatch/timing, safe handle/lifetime,
  device allocation/views/upload/stream wait, identity/generations/atomic
  bind/unbind, native `MUL_MAT_ID` direct consumption, fallback counters,
  release completion/retention and safety gates.
- **RAMforge-owned:** model selection/admission, dtype policy (currently F32
  bridge guard), cache/host/device budgets, partial GPU placement policy,
  binding selection, lifecycle/diagnostics and deciding a future milestone.
- **Next joint milestone if prioritized:** either (a) a RAMforge mixed
  CPU/CUDA DeepSeek policy over a memory-feasible partial offload with
  validated quantized dtype admission and retained-weight VRAM accounting, or
  (b) a smaller real F32/quantized MoE artifact suitable for full RTX 3050
  offload. No new forgeCORE API is required for either; real-model hardware
  proof and any broader dtype/architecture claim must still be produced.

## Post-audit update (2026-12-19, subsequent RAMforge campaign)

This audit's conclusion was acted on by the subsequent RAMforge
`REAL-MOE-CUDA-VALIDATION-2026-12-19` campaign at public RAMforge `main`
`1bb3cfe94ad9a4e6fdbdf60f5485ae6823b38d3e` (pin unchanged `55166f9`): RAMforge
added validated routed dtype admission (`F32/Q4_K/Q5_0/Q8_0`) and
placement-aware partial offload, then validated **real DeepSeek-Coder-V2-Lite
Q4_K_M partial-offload callback execution** on the RTX 3050 (`gpu_layers=4`,
52 windows, 141 external consumptions, `copied_bytes=0`, parity 0.0). This
does not contradict the audit's F32/non-fixture blocker; it is consumer-side
policy/placement evidence recorded in
[`CROSS_REPOSITORY_CONTRACT_MATRIX.md`](CROSS_REPOSITORY_CONTRACT_MATRIX.md)
and remains outside this forgeCORE audit's executed evidence. The subsequent
`ENGINEERING-STABILIZATION-HARMONIZATION` campaign adds native patch 0014
(14 patches / 29 files) with no contract change.
