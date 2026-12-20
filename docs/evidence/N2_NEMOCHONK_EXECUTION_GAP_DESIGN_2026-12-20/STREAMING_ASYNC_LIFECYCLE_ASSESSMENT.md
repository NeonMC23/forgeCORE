# N2 — host/device streaming and async lifecycle assessment

**Campaign:** `N2-NEMOCHONK-EXECUTION-GAP-ANALYSIS-DESIGN` (2026-12-20).
**Baseline:** forgeCORE public `main` `0f254cb6f3dcf61e9781e78e48ed8bf220533bee`
(code baseline `635cc40...`); native pin `v0.5.0` `7fe450e...` + 14 patches;
RAMforge pin `55166f9...` (13/29).
**Upstream comparison (read-only):** llama.cpp `master` `9a618ae...`,
NemoChonk commits `80ca635...`, `3ea58b1...`, `b8cf501...`.
**Scope:** source/evidence audit only; no model artifact access/load, no
inference, no CUDA/hardware validation, no implementation change. Manual
validation **NOT TESTED**.

## 1. Current host/device streaming primitives (`[SOURCE-PIN]` / `[HISTORICAL]`)

| Primitive | Current capability | Limits / evidence |
|---|---|---|
| CPU external host buffers + callback demand | `StreamingHostBuffer`, `StreamingExecution`, `StreamingExpertHandler` (`streaming.rs` 156–540); `Context::bind_expert_slices` (`context/expert.rs` 120–228); direct native `MUL_MAT_ID` pointer consumption (`copied_bytes=0`); rollback/cleanup | CPU placement only; requires loaded CPU model, bindable routed tensors and native `ffn_moe_topk`/`ffn_moe_out`; synchronous decode-thread callback; no GPU/VRAM/async claim (`docs/EXPERT_BOUNDARY.md` 125–193) |
| CUDA external expert storage | `GpuExpertStreaming`, `Context::gpu_expert_*` (`gpu/expert.rs`, `context/gpu_expert.rs` 96–333); patch 0010 external pointer table/slot binding; 128-byte alignment; generation/release lifecycle | Requires GPU-offloaded model and mapped CUDA backend; provider dtype set excludes MXFP4; external/table path forces synchronized `MUL_MAT_ID` fallback and disables CUDA graph fusion; historical validation F32 fixture + synthetic Q4_K/Q5_0/Q8_0/MLA probes + RAMforge-reported DeepSeek Q4_K_M partial offload |
| CUDA callback-scoped demand upload | `GpuExpertDemandHandler`/`GpuExpertDemandExecution` (`gpu/expert_demand.rs` 1–260); `on_expert_demand` after `ffn_moe_topk` and before `MUL_MAT_ID`; `on_expert_release` after `ffn_moe_out`; `upload_host_bytes` (`gpu/expert.rs` 1583–1661) allocates temporary pinned staging, submits one default-stream H2D, waits only that transfer; `GpuExpertUploadReport` (44–58) | Synchronous callback-scoped H2D; no owned async staging buffer/job; sole active/in-flight context; reentrancy/escape rejected; no hidden global device/backend sync claim; native `copied_bytes=0` |
| Host file staging / runtime transfers | `GpuRuntime::stage_host_from_file` (`gpu.rs` 1968–2050): synchronous 1 MiB chunk positional reads into pageable/pinned host buffer; `submit_transfer` returns `GpuTransfer` with query/wait/wait_timeout/cancel (1880–1956, 3106–3257); `GpuTransferReport`/`GpuHostStageReport` (1022–1055); `synchronize`/`record_event` (2578, 2610) | `stage_host_from_file` is host-side only; `submit_transfer` is an async H2D primitive but not an expert pipeline job; pending `cancel()` returns `CancellationUnsupported`; completion accounting/ownership gaps open (see §3); legacy staging is single-in-flight/synchronous (`FC-ASYNC-F10`) |
| Native streaming registry | `native_streaming.rs` placements `ModelStorage`/`ExternalHost`/`ExternalHostPinned`/`ExternalDevice` (35–46), ownership (48–61), descriptor/observation/state (63–127), deferred release states (141–171) | Safe Rust `!Send`/`!Sync`; single-owner; no multi-thread concurrent mutation model; release is request with leases/retention; no async scheduler |
| Async event/fence interop | Patch 0012 `llama_context_cuda_record_event`/`stream_wait_event`; R13 async primitives and R14 deferred release | Event ownership validation gap `FC-ASYNC-F07`; no in-flight cancellation; no overlapped model execution policy |
| Async expert pipeline | **Not implemented**; design proposal only | Verdicts unchanged: bounded async architecture design **GO WITH PREREQUISITES**; async contract implementation, pipeline implementation, real SSD→RAM→VRAM overlap, production readiness **NO-GO** (`docs/ASYNC_PIPELINE_READINESS.md`; Stage 0 `README.md`) |

## 2. NemoChonk memory feasibility (RAMforge N0/N1 facts; no artifact access)

All numbers below are `[RAMFORGE-N0/N1]` published metadata/analytical facts or
RAMforge N2 issue #21 context; N2 did **not** open or measure the artifact.

- Artifact: two GGUF v3 shards, **53,382,844,864 B (49.72 GiB)**; corrected
  tensor payload 53,363,567,164 B (49.70 GiB); routed MXFP4 experts
  **47,915,728,896 B (44.625 GiB)**; shared experts 748,683,264 B (0.697 GiB).
- Active-weight arithmetic (metadata-derived, not residency): corrected
  **6,383,692,348 B (5.945 GiB)** = non-routed/shared/fixed 5.074 GiB + active
  routed 0.872 GiB; excludes KV/SSM/indexer state, compute, runtime, repack and
  does not prove routing locality.
- Target host: 15.39 GiB total RAM; N0 observed 6.84 GiB available; RAMforge N2
  issue #21 reports ~4.7–4.8 GiB available at N2; swap/zram already heavily
  used. GPU: RTX 3050 Laptop, 4 GiB VRAM. Full artifact is 3.23× total RAM and
  12.43× VRAM; full GPU or full RAM residency is impossible.
- RAMforge N2 proposed candidate first-smoke path (issue #21): native
  **mmap-no-prefetch** (`use_extra_bufts=false`, `LLAMA_LOAD_MODE_MMAP_NO_PREFETCH`)
  with a tiny context, **if native can load/execute**; dynamic expert streaming
  and async overlap are deferred and not required for that smoke. ForgeCORE
  `ModelLoadMode::MmapNoPrefetch` exists (`model.rs` 173–204); whether the
  local artifact can be admitted/loaded/executed under this path is **untested**
  and belongs to RAMforge admission + N3, not N2.
- KV/SSM/indexer state: RAMforge N1 explicitly refuses KV accounting for
  zero-entry per-layer `head_count_kv` and excludes SSM/indexer state as
  unknown. Upstream NemoChonk source confirms zero `head_count_kv` means a
  recurrent/SSM layer (not zero state), with attention/indexer on non-recurrent
  layers and separate recurrent/conv/indexer caches (`nemochonk.cpp` 59–65,
  188–209, 344–427; `llama-hparams.cpp` 240–243, 280–282). Exact per-layer
  state bytes were not measured; RAMforge admission must treat them as unknown
  until native/provider facts are available after pin adoption.

## 3. Async lifecycle findings (Stage 0 revalidated as historical/current)

Stage 0 (`docs/evidence/ASYNC_STAGE_0_PROVIDER_BASELINE_ADOPTION_2026-12-20/`)
revalidated the public baseline `ed24ac2`/`635cc40` (14 patches / 29 files) and
kept the async verdicts unchanged. Its open findings remain relevant to any
future NemoChonk dynamic streaming/overlap work:

| ID | Summary | Status |
|---|---|---|
| `FC-ASYNC-F01` | `GpuTransfer` does not own source/destination Rust handles; borrowed host slice can be dropped/reused while async H2D reads it | OPEN |
| `FC-ASYNC-F02` | No job identity/generation or runtime/context epoch on async operations | OPEN |
| `FC-ASYNC-F03` | Pending `cancel()` returns `CancellationUnsupported`; no request/completion cancellation state machine; live CUDA cancel unsupported | OPEN / UNSUPPORTED |
| `FC-ASYNC-F04` | Transfer byte counters are submission-time; async consumption counters increment at enqueue; no completion-time accounting | OPEN |
| `FC-ASYNC-F05` | Native operation map retains terminal records until runtime destroy | OPEN |
| `FC-ASYNC-F06` | `GpuRuntime::shutdown` drains/destroys with pending transfers; no job-aware `Busy` refusal/completion proof | OPEN |
| `FC-ASYNC-F07` | Context CUDA event APIs lack runtime/device/primary-context ownership validation | OPEN |
| `FC-ASYNC-F08` | Generic `Memory` mutators bypass GPU paged-KV mirror; populated fork blocked; per-resource group binding not native-atomic | OPEN / excluded |
| `FC-ASYNC-F09` | No hardware fault injection/device-loss validation; in-flight live cancellation untested | OPEN / UNTESTED |
| `FC-ASYNC-F10` | Legacy staging single-in-flight and exposes raw external device-pointer batch paths; file staging synchronous | OPEN / boundary |

Paged-KV blockers `B1` (populated model GPU paged-KV fork), `B2` (generic
`Context::memory()` surgery while GPU paged-KV active), `B3` (native single-call
group atomicity), COW spare-byte rollback/sequence replacement (`D08`) remain
open/excluded; exclusion is not resolution. Also note native `create_memory`
paged-KV mode is restricted to `llama`/`qwen2`/`qwen2moe` at pin
(`llama-model.cpp` 2767–2770), so the R12.4 paged-KV path is not applicable to
NemoChonk hybrid memory without separate native work.

## 4. NemoChonk-specific streaming/async assessment

1. **First bounded inference does not require dynamic expert streaming/async.**
   The RAMforge N2 candidate path is canonical native mmap-no-prefetch + tiny
   context; this depends on native pin advancement/rebase and RAMforge memory
   admission, not on forgeCORE async jobs. No overlap/throughput claim is made.
2. **Dynamic expert streaming (if later pursued) requires all of:**
   native pin advancement + rebase of patches 0010/0013 (and any paged-KV/event
   patches) onto the candidate upstream; provider `DType::MXFP4`/descriptor
   admission (or a different raw-byte contract) after native validation;
   upstream NemoChonk graph `build_moe_ffn` node compatibility with the
   `ffn_moe_topk`/`ffn_moe_out` observer; RAMforge cache/placement/budget policy;
   and fresh hardware validation (including MXFP4 external slices and fallback
   counters). None is implemented or authorized in N2.
3. **Async overlap remains a separate milestone.** Even if NemoChonk streaming
   is later added, async expert transfer jobs require a new versioned contract
   and resolution/exclusion of `FC-ASYNC-F01..F10`; Stage 0 adoption and
   `B1`/`B2`/`B3` prerequisites remain. N2 does not authorize async contract or
   pipeline implementation.
4. **No local model/hardware evidence.** No NemoChonk load, inference, CUDA
   run, external expert streaming or async overlap was executed; manual
   validation **NOT TESTED**. Upstream PR #35028/#35052 real Nano/Flash tests
   are external upstream evidence, not local validation and not an async
   overlap claim.
