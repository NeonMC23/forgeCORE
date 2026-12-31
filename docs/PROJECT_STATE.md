# forgeCORE project state

> **Audit note (2026-12-16):** This document mixes current capability sections
> with older historical validation snapshots. The verified current state, gaps
> and roadmap are in the [architecture audit](audits/FORGECORE_ARCHITECTURE_AUDIT.md),
> [development roadmap](roadmap/FORGECORE_DEVELOPMENT_ROADMAP.md) and
> [integration assessment](INTEGRATION.md), and the current verification
> workflow in [VERIFICATION.md](VERIFICATION.md) (current test counts are in
> `README.md`). Statements below such as "No GPU
> hardware was available" or "GPU execution is not validated" describe earlier
> validation periods; later sections and recorded CUDA/Vulkan evidence
> supersede them.

**As of:** 2027-01-01 (FC-PAGED-KV-ARCHITECTURE-EXPANSION: NemoChonk hybrid architecture findings and fail-closed admission; GPT-NeoX capability gate + flash accumulation parity + deterministic fixture coverage; CPU/CUDA-linked workspace **623/0/105** top-level each; native **19 patches / 30 files**, manifest `5db2fecc...`; real GPT-NeoX-20B CPU paged-KV exact `0.000000000` and Qwen2.5 revalidated; NemoChonk/DeepSeek rejected fail-closed; full-model GPU residency and end-to-end generation/quality/performance/manual validation not claimed; see [`evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md`](evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md); earlier FC-REAL-MODEL-VALIDATION actual GGUF/NemoChonk/DeepSeek/Qwen2.5 and GPU paged-KV validation on public baseline `2be18b38a3416c02d064f03235defc17a16af0b1`: CPU/CUDA-linked workspace **622/0/104** each top-level; real MXFP4/Q5_0 artifact inspection fixed (`b8a0774`); additive native patch 0017 CPU paged-attention baseline parity fixed (`35498cc`, manifest 17/30 `3fb01a72...`); NemoChonk CPU load/decode + RTX 3050 one-layer CUDA offload + MXFP4 CPU external streaming validated; NemoChonk/DeepSeek paged-KV gates rejected; real Qwen2.5 CPU paged-KV exact parity and RTX 3050 CUDA paged-KV (`cuda_paged_kv_real` 6/0) validated; `verify.sh --cuda` exit 0; full-model NemoChonk/DeepSeek GPU/paged execution, generation quality/performance/manual validation not claimed; see [`evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md`](evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md); earlier FC-CONTEXT-RETIREMENT Context paged-copy ownership and teardown validation on public baseline `88aae6e522df97c7f6965bcecc0b8deb6b33282d`: CPU/CUDA workspace **619/0/100** each, RTX 3050 **62/0**, ignored transfer lib tests **3/0**, `verify.sh --cuda` exit 0; commit `c07baad`; no new Context API/tracker; native 16/30 `b13531` unchanged; see [`evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md`](evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md); earlier FC-SESSION-RETIREMENT session retirement coordination and shutdown gating on public baseline `5b480d283ab50784d5bd2b56c8e387a300079f2c`: CPU/CUDA workspace **618/0/97** each, RTX 3050 **59/0**, ignored transfer lib tests **3/0**, `verify.sh --cuda` exit 0; commits `4a7d38a`, `4f2b941`; native 16/30 `b13531` unchanged; see [`evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md`](evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md); earlier FC-TRANSFER-RETIREMENT owner-thread retirement for non-`Send` ggml handles on public baseline `31ea65f198b2476041fabcd3e48471fb6efd01b2`: CPU/CUDA workspace **614/0/96** each, RTX 3050 **58/0**, ignored transfer lib tests **3/0**, `verify.sh --cuda` exit 0; commits `c86c646`, `2bcb976`, `e733d19`; native 16/30 `b13531` unchanged; see [`evidence/FC_TRANSFER_RETIREMENT_2026-12-31/README.md`](evidence/FC_TRANSFER_RETIREMENT_2026-12-31/README.md); earlier FC-TRANSFER-CANCELLATION explicit cancellation/abandonment contract on public baseline `7ae55d96bbab2a9cdc4412e5fbee9fd196eebeb9`: CPU/CUDA workspace **604/0/93** each, RTX 3050 **56/0**, ignored transfer lib tests **3/0**, `verify.sh --cuda` exit 0; corrections `224316a`, `2167c86`, `9ff7c7f`, `fbc704e`; native 16/30 `b13531` unchanged; see [`evidence/FC_TRANSFER_CANCELLATION_2026-12-31/README.md`](evidence/FC_TRANSFER_CANCELLATION_2026-12-31/README.md); earlier FC-TRANSFER-LIFECYCLE reservation/timeout hardening on public baseline `f329a44123b09651dbb846dbfca306c0b6161233`: CPU/CUDA workspace **593/0/91** each, RTX 3050 **54/0**, ignored transfer lib tests **3/0**, `verify.sh --cuda` exit 0; corrections `92576c4`, `3b26f1d`; native 16/30 `b13531` unchanged; see [`evidence/FC_TRANSFER_LIFECYCLE_2026-12-31/README.md`](evidence/FC_TRANSFER_LIFECYCLE_2026-12-31/README.md); earlier full FC-PAGED-KV validation campaign on public baseline `73d3bb1ed08b9d5b3987234b745d613476a53bd3`: upstream `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5`, 16-patch / 30-file series unchanged, manifest `68576294...`; CPU/CUDA workspace **589/0/90** each, RTX 3050 suites **53/0**, `verify.sh --cuda` exit 0; corrections `6fe9a7d`, `dc56d64`, `2b8a296`; see [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md); earlier campaign sections preserved below as history)<br>
**Repository:** `forgeCORE` (`NeonMC23/forgeCORE`)<br>
**Role:** safe Rust abstraction and integration layer between RAMforge and the
pinned llama.cpp/ggml native implementation.

This is the current state document for forgeCORE. The files under
[`docs/handoff/`](handoff/) are a historical RAMforge V3.0.2 handoff imported
verbatim during repository initialization; they are not a description of the
current forgeCORE tree. See [`handoff/README.md`](handoff/README.md).

## Boundary

`RAMforge → forgeCORE → llama.cpp/ggml`

forgeCORE owns safe wrappers, FFI/ABI correctness, native handle ownership,
model/context/batch/graph/backend/device/buffer primitives, and low-level
inspection facts. It does **not** own RAMforge's memory budget, residency,
eviction, cache, placement, scheduling, or prefetch policy. GGUF ownership is
recorded in [`GGUF_OWNERSHIP.md`](GGUF_OWNERSHIP.md).

## FC-PAGED-KV-ARCHITECTURE-EXPANSION NemoChonk findings and GPT-NeoX paged-KV validation (2027-01-01)

- **NemoChonk architecture finding:** actual 40-layer NemoChonk metadata/tensors and native source show 32 recurrent SSM/Gated-DeltaNet layers (`attention.head_count_kv=0`), 8 attention layers at 3/7/12/17/22/27/32/36 (16 heads/1 KV head/K,V length 256, no RoPE), and a separate K-only sparse indexer cache (4 heads, key length 128, top-k 2048) composed by `llama_memory_hybrid_idx`. Model-level paged-KV is one homogeneous `llama_kv_cache`; `model.n_head_kv()` is 0 and the paged graph/kernel has no recurrent state, indexer cache or QSA top-k mask contract. NemoChonk rejects fail-closed at `llama_arch_supports_paged_kv` (`paged KV execution is not supported for architecture nemochonk`); a gate-bypass diagnostic also rejects separate indexer/sparse-attention caches. The next viable path is existing non-paged hybrid contiguous memory with CPU/CUDA placement and MoE cache; a hybrid paged-memory/indexer contract is separate.
- **GPT-NeoX eligibility and parity:** native patch `0018` (`86048a1`) centralizes `llama_arch_supports_paged_kv` (`llama`/`qwen2`/`qwen2moe`/`gptneox`) and adds explicit nextn/MTP and indexer/sparse-cache rejections. Native patch `0019` (`86048a1`) matches baseline flash numerical accumulation (AVX-512/AVX2 F16/F32 vector FMA V accumulation and FMA-contracted softmax sum update) after real GPT-NeoX-20B exposed ~0.63 flash logits divergence; real GPT-NeoX-20B CPU paged-KV now matches `0.000000000` across flash/no-flash F16/F32 and Qwen2.5 remains exact.
- **Fixtures/tests (`594f620`):** new committed `tiny-gptneox.gguf` (2 layers, fused QKV, partial RoPE 4/8, parallel residual, F32; SHA-256 `95587a47...`) drives `paged_kv_execution` F32/F16/BF16 flash/no-flash parity and `cuda_paged_kv_real` RTX 3050 model-level CUDA paged-KV (`7/0` including tiny GPT-NeoX/Qwen2MoE and real Qwen2.5). NemoChonk and DeepSeek real-artifact paged-context gate tests reject fail-closed.
- **Validation/checks:** CPU and CUDA-linked workspace **623/0/105** top-level each across 62 summaries (59 test binaries + 3 doc-test blocks; all numbered blocks 640/0/105); `paged_kv_execution` **12/0**; `cuda_paged_kv_ownership_real` **10/0**; `verify.sh --cuda` exit 0; fmt/docs/fixtures/native-pin/hash/diff pass; standard Clippy same pre-existing warnings and strict `-D warnings` same 7 pre-existing library diagnostics. Native provenance upstream `b13531` unchanged, **19 patches / 30 files**, manifest `5db2fecc52d1099b815a346d77540f1bc68e28c0502b6a76d41f55cbabb390d0`. No new public Rust API/C ABI/contract version/model-name branch or RAMforge/Studio edit; full NemoChonk/DeepSeek/GPT-NeoX-20B GPU residency and end-to-end generation/quality/performance/manual validation **NOT TESTED/not claimed**. See [`evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md`](evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md).

## FC-REAL-MODEL-VALIDATION actual GGUF and GPU paged-KV validation (2026-12-31)

- **Actual artifacts:** NemoChonk Nano 95B-A7B two-shard GGUF (1,048 tensors; 56 MXFP4 expert tensors), DeepSeek-Coder-V2-Lite control (377 tensors; 14 Q5_0 expert tensors) and Qwen2.5-1.5B positive control were inspected/loaded through public forgeCORE APIs; artifact files remained unchanged.
- **GGUF inspection fix (`b8a0774`):** `QuantFormat::from_dtype` now accepts existing `Q5_0`; additive `TensorDescriptor::storage_geometry()` exposes checked MXFP4 32/17 geometry without extending the exhaustive `QuantFormat` enum. NemoChonk shard counts 952 + 96 tensors (598 F32/394 Q8_0/56 MXFP4 total), DeepSeek 377, Qwen2.5 339 inspect with exact payload ranges.
- **Real CPU paged-KV parity fix (`35498cc`):** native patch `0017` aligns `src/llama-kv-cache.cpp` paged CPU attention with current `b13531` baseline arithmetic (F32 Q/softmax for F16 KV, mixed F16×F32/BF16×BF16 dots, graph-equivalent F32→F16 flash cast, F32 flash V accumulation). Manifest advances to **17 patches / 30 files** (`3fb01a72...`), upstream pin unchanged. Real Qwen2.5 `paged_kv_native_real` matches `0.000000000` across flash/no-flash F16/F32; `paged_kv_execution` 11/0; `streaming_native_real` dense+paged 1/0.
- **Real model execution:** bounded CPU one-token decode finite for NemoChonk (argmax 1035, state size 56,831,117 B), DeepSeek (185, 277,177 B) and Qwen2.5 (330, 29,389 B). NemoChonk MXFP4 external dynamic expert streaming 2/0 (`prompt_diff=next_diff=0`, corrupt diff 0.6248; dense+expert zeroing diffs 1.8542/0.6248) and DeepSeek control explicit streaming 2/0. NemoChonk RTX 3050 one-layer partial offload succeeds (`effective_gpu_layers=1`, `CUDA0` 855,650,432 B, finite argmax 1035); full 50 GB model offload and NemoChonk/DeepSeek model-level paged-KV are blocked by VRAM/architecture scope and rejected fail-closed.
- **RTX 3050 GPU paged-KV:** `cuda_paged_kv_real` 6/0 including real Qwen2.5 model-level paged-KV prefill/decode/append/remap/corruption; `cuda_paged_kv_ownership_real` 10/0; `verify.sh --cuda` exit 0.
- **Validation/checks:** CPU and CUDA-linked workspace **622/0/104** each across 62 top-level summaries (59 test binaries + 3 doc-test blocks); fmt/docs/fixtures/native-pin/hash/diff pass; standard Clippy same pre-existing warnings, strict `-D warnings` same 7 pre-existing library errors. No RAMforge/Studio edits, C ABI/contract version/exhaustive enum change; end-to-end generation/quality/performance/manual validation and full NemoChonk/DeepSeek GPU inference **NOT TESTED/not claimed**. See [`evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md`](evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md).

## FC-CONTEXT-RETIREMENT Context paged-copy ownership and teardown validation (2026-12-31)

- **Ownership finding:** Context-created `GpuPagedKvCopyOperation` is intentionally caller-owned/unassociated (`retirement: None`) and owns its R12 transfers/fence, operation/read/write leases over `PagedKvBlockPayload` registered views + runtime keepalive, and pre-image scratch leases. `Context::drop` has no success result and drops only Context-local llama/store state, so it cannot destroy operation-retained resources; either Context teardown or queue drain may happen first on the owner thread. No Context tracker/registry/shutdown API was added; existing session retirement trackers remain for standalone sessions.
- **Tests/docs:** `Context::gpu_paged_kv_copy_block` docs state caller ownership/base-buffer lifetime; deterministic unassociated wrong-thread queue Drop test and paged failed-retained child assertion (`retirement: None`); three RTX teardown-order tests (Context drop while retired copy pending, owner drain before Context drop, queue drop before Context) verify native view counts stay retained until the correct release point and runtime accounting returns to zero.
- **Validation:** CPU/CUDA workspace **619/0/100** each across 61 top-level summaries (58 test binaries + 3 doc-test blocks); CPU retirement unit tests **12/0**, paged tests **7/0**; RTX 3050 targeted **62/0** across 11 suites (`cuda_paged_kv_ownership_real` **10/0**) plus ignored expert-transfer lib **3/0**; `verify.sh --cuda` exit 0; rustfmt/docs/fixtures/native-pin/hash/diff pass; standard Clippy same 7 pre-existing library warning lines + 1 ownership-test warning, strict `-D warnings` same 7 pre-existing diagnostics. External-model Qwen2.5 test filtered (`FORGE_PAGED_KV_MODEL` unset); hardware fault injection for failed-retained Context-created operation, manual/real-model/performance validation **NOT TESTED/not claimed**. No public signature/C layout/contract version/native patch/pin change. See [`evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md`](evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md).

## FC-SESSION-RETIREMENT session retirement coordination and shutdown gating (2026-12-31)

- **Ownership finding:** `GpuDenseStreaming`, `GpuExpertStreaming` and `GpuPagedKv` own non-`Send` backend/context/registries/tensors and create handles carrying fences/leases/tensors/pre-images. A standalone `GpuOwnerRetirementQueue` owned retired handles safely but sessions could not observe them and could return `Ok` from `shutdown` while associated resources remained pending retirement — a genuine lifecycle/shutdown-safety gap, not a native limitation.
- **Added contract:** `GPU_SESSION_RETIREMENT_CONTRACT_VERSION = 1`, `GpuSessionRetirementObservation` and `retirement_observation()` + retryable `try_shutdown(&mut self)` on dense/expert/paged sessions. Session-created handles carry an internal owner-thread tracker association; any `GpuOwnerRetirementQueue` retire/drain/drop updates tracker pending/completed/rolled-back/failed-retained counts. Pending blocks `try_shutdown`/`shutdown` with `Busy`; failed-retained blocks with `DeviceUnavailable`; rolled-back/completed terminal retirement is clear. `try_shutdown` leaves the session intact on refusal for repeated attempts; consuming `shutdown(self)` delegates through the same gate but consumes on refusal. `safety_observation().can_shutdown` reflects the gate. No session-owned queue, background worker, unsafe `Send`/`Sync`, C layout or native change; queue/session lifetimes remain independent and wrong-thread access/Drop fails closed; sessions not using retirement are unchanged.
- **Validation:** CPU/CUDA workspace **618/0/97** each across 61 top-level summaries (58 test binaries + 3 doc-test blocks); CPU retirement unit tests **11/0** and paged tests **7/0**; RTX 3050 targeted **59/0** across 11 suites (new dense pending/repeated try_shutdown/consuming-refusal/queue-outlives-session coverage, updated paged copy gate, expert session association) plus ignored expert-transfer lib **3/0**; `verify.sh --cuda` exit 0; rustfmt/docs/fixtures/native-pin/hash/diff pass; standard Clippy same 7 pre-existing library warning lines + 1 ownership-test warning, strict `-D warnings` same 7 pre-existing diagnostics. External-model Qwen2.5 test filtered (`FORGE_PAGED_KV_MODEL` unset); hardware session fault injection, automatic background drain, Context-level copy association and manual/real-model/performance validation **NOT TESTED/not claimed**. No existing public signature/C layout/contract version/native patch/pin change. See [`evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md`](evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md).

## FC-TRANSFER-RETIREMENT owner-thread retirement for non-Send ggml handles (2026-12-31)

- **Ownership decision:** `GpuAsyncOperation`, `GpuAsyncTensor` and `GpuPagedKvCopyOperation` own `Rc`-backed ggml tensors/leases and raw backend/buffer/context owners; they remain `!Send + !Sync` and are never moved to a background thread or marked `Send` unsafely. `GpuTransfer` and `GpuExpertTransferJob` retain their existing background abandonment path.
- **Added contract:** `GPU_OWNER_RETIREMENT_CONTRACT_VERSION = 1`, `!Send + !Sync` `GpuOwnerRetirementQueue`, `GpuOwnerRetirementOutcome` and `GpuOwnerRetirementObservation`. `retire_async_operation`/`retire_async_tensor`/`retire_paged_kv_copy` poll once nonblockingly and retain pending handles with fences/leases/tensors/pre-images/memory; owner-thread `drain()` releases completed/rolled-back work or disposes failed-retained work fail-closed; `try_shutdown()` refuses `Busy` while pending and `DeviceUnavailable` after retained failure. Wrong-thread access/Drop fail closed without touching handles; queue Drop on the owner thread preserves existing safe handle `Drop`. Owner-thread drain is mandatory; destroying the queue before completion is not nonblocking.
- **Validation:** CPU/CUDA workspace **614/0/96** each (61 top-level summaries: 58 test binaries + 3 doc-test blocks; nested child blocks 631/0/96); RTX 3050 targeted **58/0** across 11 suites (new pending dense retirement/session-shutdown and paged-copy pre-image/lease retention tests) plus ignored expert-transfer lib **3/0**; `verify.sh --cuda` exit 0; rustfmt/docs/fixtures/native-pin/hash/diff pass; standard Clippy same 7 pre-existing library warning lines + 1 ownership-test warning, strict `-D warnings` same 7 pre-existing diagnostics. External-model Qwen2.5 test filtered (`FORGE_PAGED_KV_MODEL` unset); background retirement of non-`Send` handles, manual/real-model/performance validation **NOT TESTED**. No existing public signature/C layout/contract version/native patch/pin change. See [`evidence/FC_TRANSFER_RETIREMENT_2026-12-31/README.md`](evidence/FC_TRANSFER_RETIREMENT_2026-12-31/README.md).

## FC-TRANSFER-CANCELLATION explicit cancellation and caller abandonment (2026-12-31)

- **Added contract:** `GPU_CANCELLATION_CONTRACT_VERSION = 1`, `GpuCancellationOutcome` (pre-submission cancel, safe pre-submission resource release, non-interruptible pending request, completed-before-request, abandoned pending completion, rolled-back failure, fail-closed retained failure), atomic `GpuCancellationRequest` token and `GpuCancellableSubmission<T>`.
- **Submission/cancellation behavior:** `submit_transfer_cancellable` and `submit_expert_transfer_cancellable` accept cancellation before native commit with no job residue; `GpuTransfer` native cancel polls completion before classifying; `request_cancel` added across transfer, expert-job, async and paged-copy handles with new paged-copy `cancel`; existing `cancel()` results preserved.
- **Abandonment:** `GpuTransfer::abandon` and `GpuExpertTransferJob::abandon` immediately detach pending callers to provider background observers retaining reservations/handles/memory until completion or fail-closed failure; already completed/failed work returns terminal outcome. Non-`Send` lease/tensor-owning ggml handles remain owner-thread/drain-only; in-flight CUDA interruption remains unsupported.
- **Deferred release:** `NativeStreamingReleaseCompletion::wait_timeout` now returns `InvalidArgument` on deadline overflow instead of panicking.
- **Validation:** CPU/CUDA workspace **604/0/93** each; RTX 3050 **56/0** across 11 suites plus ignored expert-transfer lib **3/0**; `verify.sh --cuda` exit 0; rustfmt/docs/fixtures/native-pin/hash/diff pass; standard Clippy same pre-existing warning lines, strict `-D warnings` same 7 pre-existing diagnostics. External-model Qwen2.5 test filtered; manual/real-model/performance NOT TESTED. See [`evidence/FC_TRANSFER_CANCELLATION_2026-12-31/README.md`](evidence/FC_TRANSFER_CANCELLATION_2026-12-31/README.md).

## FC-TRANSFER-LIFECYCLE exclusive endpoint reservation and timeout hardening (2026-12-31)

- **Gap:** expert-transfer preflight and native retention were separate; native `fgpu_buffer_retain` did not atomically reject an already-retained/reserved/viewed/active endpoint, and `handle_refs > 1` was not durable if the caller dropped its handle while a job was pending. Concurrent submissions could share a source and generic transfer/binding/lease/host-I/O paths did not consistently reject reserved endpoints. `GpuEvent`/`GpuTransfer`/paged-copy/async-operation `wait_timeout` also computed unchecked deadlines and could panic on large durations.
- **Fix:** `Resource::job_reservations` now makes retention atomically exclusive; additive internal `forge-staging` symbols `fgpu_buffer_release_retained` and `fgpu_transfer_submit_reserved` distinguish job-retained release and the job's own submission from ordinary paths; generic transfer, binding, lease, view and host I/O paths reject reserved endpoints with `Busy`. All four wait helpers return `InvalidArgument` on deadline overflow. No public Rust API/C layout/contract-version or llama patch/pin change.
- **Validation:** CPU and CUDA-linked workspace **593/0/91** each; targeted RTX 3050 suites **54/0** including a two-thread barrier reservation race; ignored expert-transfer lib tests **3/0**; `verify.sh --cuda` exit 0; standard Clippy pre-existing warning lines only, strict `-D warnings` remains blocked by the same 7 pre-existing diagnostics; external-model Qwen2.5 test filtered (`FORGE_PAGED_KV_MODEL` unset), manual/real-model/performance validation **NOT TESTED**. See [`FC_ASYNC_01_EXPERT_TRANSFER.md`](FC_ASYNC_01_EXPERT_TRANSFER.md), [`evidence/FC_TRANSFER_LIFECYCLE_2026-12-31/README.md`](evidence/FC_TRANSFER_LIFECYCLE_2026-12-31/README.md).

## Full FC-PAGED-KV validation (2026-12-31; CPU/CUDA/RTX 3050 validated)

The complete B1/FC-PAGED-FORK-01, B2, B3, D08, D09 and D10 implementation
series was validated in isolated CPU and CUDA 13.5 native builds at exact
upstream `b13531` + 16 patches / 30 files. CPU and CUDA-linked workspace tests
each passed **589/0/90** across 61 top-level binaries; 11 targeted RTX 3050
suites passed **53/0** (one external-model Qwen2.5 test filtered because
`FORGE_PAGED_KV_MODEL` was unset); `sh scripts/verify.sh --cuda` exited 0.
Two genuine defects were fixed: CPU-context CUDA event-interop
misclassification (`6fe9a7d`) and native buffer `release_eligible` ignoring
retained job handle refs (`dc56d64`); a racy expert-transfer accounting
assertion was corrected without weakening safety checks (`2b8a296`). Standard
Clippy passes with pre-existing warning lines while strict `-D warnings`
remains blocked by 7 pre-existing library diagnostics; manual/real-model
validation is **NOT TESTED** and no performance/VRAM claim is made. See
[`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md)
and [`validation-results.json`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/validation-results.json).

## FC-PAGED-KV-D10 Pressure-aware transaction scratch reclamation (2026-12-31; CPU/CUDA validated)

- **Added:** bounded OOM reclamation in `GpuScratchPool::acquire`. On typed
  `GpuError::OutOfMemory` only, and only while runtime/process remain healthy,
  matching idle cached buffers for the requested device and placement are
  removed under the pool lock, dropped outside the lock, and one allocation
  retry is attempted. No idle match means no retry; non-OOM/device-state
  failures never retry; a second OOM ends the attempt. Active, forgotten,
  quarantined and transaction-retained buffers are never in the idle cache and
  are never touched. D08 staging/fail-closed semantics and D09 lease/cache
  behavior are unchanged.
- **Additive contract/API:** `CUDA_PAGED_KV_PRESSURE_RECLAMATION_CONTRACT_VERSION
  = 1`; additive non-exhaustive observation counters
  `allocation_retries`, `allocation_retry_failures`,
  `pressure_reclaim_events`, `pressure_reclaimed_buffers`,
  `pressure_reclaimed_bytes` on `GpuPagedKvScratchObservation`. Existing
  signatures/layouts, B1/B2/B3/D08/D09 contracts and native 16-patch/30-file
  provenance are unchanged.
- **Validation status:** OOM-reclaim/single-retry unit and failure-injection
  tests passed in both CPU and CUDA-linked workspace runs (2026-12-31); RTX
  3050 paged-KV suites passed; no benchmark or measured VRAM/performance
  improvement is claimed. See
  [`PAGED_KV_PRESSURE_RECLAMATION.md`](PAGED_KV_PRESSURE_RECLAMATION.md),
  [`evidence/FC_PAGED_KV_D10_2026-12-31/README.md`](evidence/FC_PAGED_KV_D10_2026-12-31/README.md)
  and [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

## FC-PAGED-KV-D09 Transactional scratch resource management (2026-12-31; CPU/CUDA/RTX 3050 validated)

- **Added:** crate-private generic bounded `GpuScratchPool` / exclusive
  `GpuScratchLease` layer (`gpu/scratch.rs`) used by D08 copy/COW pre-image
  staging. Per-session default idle cache is 64 MiB / 32 buffers; compatible
  device-local buffers are reused best-fit, accounted by active/cached/peak
  bytes, and never exposed to callers. Release caches only after proven
  completion/restoration, only when bounds fit and runtime/process safety is
  healthy; fail-closed forgotten leases are never recycled. Pre-image staging
  fully overwrites the requested range, marks an entry staged only after both
  D2D copies complete, and restore rejects any unstaged/undersized entry before
  writing destination bytes. Allocation failure/exhaustion returns before any
  destination modification.
- **Additive contract/API:** `CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION = 1`,
  non-exhaustive `GpuPagedKvScratchObservation`,
  `GpuPagedKv::scratch_pool_observation`,
  `Context::gpu_paged_kv_scratch_pool_observation`,
  `GpuPagedKv::set_scratch_cache_limit` and
  `Context::set_gpu_paged_kv_scratch_cache_limit`. Existing public
  signatures/layouts, contract versions, B1/B2/B3/D08 semantics,
  `FailedRolledBack` versus `FailedRetained`/`ProcessRestart` distinction and
  native 16-patch / 30-file provenance are unchanged.
- **Validation:** CPU validation with a separated temporary 16-patch CPU native
  tree passed: workspace/all-target check exit 0; Clippy exit 0 (pre-existing
  warning patterns only); scratch unit 6/0, paged-KV unit 3/0, context mirror
  unit 4/0, paged-KV CPU contract 3/0, API contract 6/0; `forge-core --lib`
  222/0/5; workspace 583/0/90 across 61 top-level test binaries. Subsequent
  2026-12-31 full validation passed CPU/CUDA-linked workspace **589/0/90**
  each and RTX 3050 paged-KV suites; benchmarks and manual validation remain
  **NOT TESTED**. See
  [`PAGED_KV_TRANSACTIONAL_SCRATCH.md`](PAGED_KV_TRANSACTIONAL_SCRATCH.md),
  [`evidence/FC_PAGED_KV_D09_2026-12-31/README.md`](evidence/FC_PAGED_KV_D09_2026-12-31/README.md)
  and [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

## FC-PAGED-KV-COMPILE-25 B2 mirror-integrity compile correction (2026-12-31; CPU/CUDA/RTX 3050 validated)

- **Corrected:** forgeCORE issue #25 reported five compile diagnostics in
  `context/gpu_paged_kv.rs`: one `E0521` where B2's borrowed `operation: &str`
  reached the over-constrained `&'static str` parameter of `map_paged_status`,
  and four `E0502` diagnostics (two sites, two field reads each) where
  `record_mirror_issue(&mut observation, format!(... observation.fields ...))`
  overlapped mutable and immutable borrows of `observation`. The helper now
  accepts `&str`; initial count-mismatch checks moved to a private helper that
  copies field values before the mutable call, preserving exact detail strings,
  first-detail priority and `Inconsistent` verdict.
- **Preserved:** no public API/type layout, contract version, B1/B2/B3/D08
  semantics, operation lease, generation/retention/quarantine rule, byte
  pre-image/rollback or fail-closed recovery distinction changed. Native
  16-patch / 30-file series and manifest remain unchanged. D08 continues to
  distinguish proven rollback (`FailedRolledBack`) from unproven recovery
  (`FailedRetained`/`ProcessRestart`); no new validation claim is made.
- **Validation status (executed CPU follow-up):** with a separated temporary
  16-patch CPU native tree, `cargo check --workspace --all-targets` exit 0;
  Clippy exit 0/0 errors (11 pre-existing warning lines); paged-KV unit tests
  4/0, expert-group 14/0, paged-KV CPU contract 3/0, API contract 6/0;
  `forge-core --lib` 215/0/5; workspace 576/0/90 across 61 test binaries;
  native pin verification/rustfmt/diff/docs/fixtures exit 0. Follow-up
  `954bbb6` additionally fixed all-target test compile errors (staged
  expert-group `Debug` derives, corrected unbound/stale-generation test and
  two unit-returning `synchronize` calls); no public API or native change.
  The subsequent 2026-12-31 full campaign passed CUDA-linked workspace tests
  and RTX 3050 suites; RAMforge pin adoption/integration validation remains a
  separate consumer step. See
  [`evidence/FC_PAGED_KV_COMPILE_FIX_25_2026-12-31/README.md`](evidence/FC_PAGED_KV_COMPILE_FIX_25_2026-12-31/README.md)
  and [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

## FC-PAGED-KV-D08 Transactional paged-KV copy and COW destination bytes (2026-12-28; provider capability, validated 2026-12-31)

- **Added:** additive `CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1` and
  additive non-exhaustive `GpuOperationSafetyState::FailedRolledBack`.
  Existing public signatures, `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1`,
  B1/B2/B3 contracts, C ABI/layouts and native 16-patch / 30-file series
  (manifest `68576294...`) are unchanged.
- **Byte transaction:** `GpuPagedKv::copy_block`/`Context::gpu_paged_kv_copy_block`
  and `cow_prepare_write`/`Context::gpu_paged_kv_cow_prepare_write` validate
  and lease all affected resources, stage device-local pre-images of every
  destination K/V range before any destination write, prove staging
  completion, track dirty ranges through commit, commit COW metadata only
  after all payload copies, and restore only dirty ranges from pre-images on
  proven-quiescent failures. Proven restoration returns the original error
  with exact pre-operation destination bytes, unchanged mappings/refcounts/
  mirror, `FailedRolledBack` safety and zero retained leases/transfers;
  unproven quiescence or restoration fails closed with process quarantine/latch
  and retained pre-images/leases. `host_staging_bytes` remains zero; temporary
  device-local pre-image memory and D2D traffic are added
  (`2 * payload` D2D delta on successful direct copy/single-copy COW).
- **Validation status:** full 2026-12-31 CPU/CUDA/RTX 3050 validation passed
  (CPU/CUDA workspace **589/0/90** each;
  `native_cuda_paged_kv_byte_transaction_restores_destinations` passed);
  manual validation **NOT TESTED** and RAMforge adoption not claimed. See
  [`PAGED_KV_COW_BYTE_TRANSACTIONS.md`](PAGED_KV_COW_BYTE_TRANSACTIONS.md),
  [`evidence/FC_PAGED_KV_D08_2026-12-28/README.md`](evidence/FC_PAGED_KV_D08_2026-12-28/README.md)
  and [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

## FC-PAGED-KV-B3 Native expert group atomicity (2026-12-28; native/provider capability, validated 2026-12-31)

- **Added:** additive native patch `0016-expert-group-atomicity.patch`
  (`llama_context_stream_bind_expert_group`,
  `llama_context_stream_unbind_expert_group`) and additive
  `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`. Model-level expert
  group bind/replace/unbind now validates the complete tensor group under one
  context gate and model binding mutex, stages binding map/slot table state,
  commits all-or-nothing with one binding-generation increment, and leaves
  native state unchanged on validation/allocation/status failure.
- **Rust provider:** side-effect-free `prepare_bind_expert_group_replacing` /
  `prepare_unbind_group` plans plus generation-checked infallible
  `commit_bind_expert_group` / `commit_unbind_group`; `Context::gpu_expert_*`
  issues one native group transaction then commits the prevalidated Rust plan,
  quarantining fail-closed on unprovable post-native commit or outcome count
  mismatch. Existing public signatures, error prefixes, B1/B2 contracts and C
  layouts remain unchanged; legacy per-resource rollback remains only for
  non-atomic test backends; callback demand paths inherit atomic group
  transactions.
- **Series/validation:** native series **16 patches / 30 changed files** on
  unchanged pin `b13531`; patch 0016 SHA-256 `3afbc3b6...`, manifest SHA-256
  `68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`.
  The 2026-12-31 full campaign passed native 16-patch replay/build, CPU/CUDA
  workspace tests and RTX 3050 `native_cuda_model_expert_group_atomicity`;
  benchmarks and manual validation remain **NOT TESTED**. See
  [`NATIVE_EXPERT_GROUP_ATOMICITY.md`](NATIVE_EXPERT_GROUP_ATOMICITY.md),
  [`evidence/FC_PAGED_KV_B3_2026-12-28/README.md`](evidence/FC_PAGED_KV_B3_2026-12-28/README.md)
  and [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).
  D08 was open at that publication; subsequently implemented and validated
  2026-12-31 by FC-PAGED-KV-D08.

## FC-PAGED-KV-B2 Context memory mutation integrity (2026-12-28; provider capability, validated 2026-12-31)

- **Added:** additive `PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION = 1`,
  `MemoryMutationPolicy` (`Native`, `ProviderOwnedPagedKv`),
  `MemoryMutationIntegrityObservation`,
  `Context::memory_mutation_integrity()`,
  `Memory::{mutation_policy, mutation_integrity, try_clear}`,
  `GpuPagedKvMirrorCoherence`, `GpuPagedKvMirrorIntegrityObservation`,
  `Context::gpu_paged_kv_mirror_integrity()` and
  `Context::gpu_paged_kv_sync_mirror()`.
- **Enforcement:** while a model-level GPU paged-KV session is active, generic
  `Context::memory()` mutations return typed `memory error` refusals with no
  native side effects (`clear` retains its `()` signature, performs no native
  mutation and increments the rejected-attempt counter); read-only queries stay
  available. Legacy host paged-KV bridge mutations/state copy and generic
  context state serialization/import fail closed before native calls.
  `gpu_paged_kv_open` requires a clean native paged state. Provider mutations
  validate native/mirror coherence before native work; COW validates native
  sequence facts before syncing committed tokens; observations fail closed on
  structural drift; decode-owned committed-token lag is bounded
  (`mirror <= native`), reported, and reconciled by provider ops or
  `gpu_paged_kv_sync_mirror()`.
- **Preserved:** existing public signatures/error prefixes, C ABI/layouts,
  native `b13531` pin and **15-patch / 30-file** manifest
  `5c5c61b4...` unchanged at that campaign (subsequently advanced to 16/30 by
  FC-PAGED-KV-B3, validated 2026-12-31). B3 and D08 were open at that
  publication (both subsequently implemented and validated 2026-12-31).
- **Validation status:** full 2026-12-31 CPU/CUDA/RTX 3050 validation passed
  (`native_cuda_model_paged_kv_mutation_integrity_guards` passed); manual
  validation **NOT TESTED**. See
  [`PAGED_KV_MUTATION_INTEGRITY.md`](PAGED_KV_MUTATION_INTEGRITY.md),
  [`evidence/FC_PAGED_KV_B2_2026-12-28/README.md`](evidence/FC_PAGED_KV_B2_2026-12-28/README.md)
  and [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

## FC-PAGED-FORK-01 populated GPU paged-KV sequence fork (2026-12-27; native capability, validated 2026-12-31)

- **Added:** additive native patch `0015-paged-kv-populated-sequence-fork.patch`
  (`llama_context_paged_kv_fork_sequence`, native `paged_kv_fork_sequence`)
  and additive contract `CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION = 1`.
  Existing `Context::gpu_paged_kv_fork_sequence` now performs a provider-owned
  atomic fork of populated model-level GPU paged-KV sequences: exact
  source/destination generation validation, source block-table sharing and
  refcounts, source cell/position membership copy, staged allocation-failure
  rollback, native source committed-token synchronization and atomic Rust
  mirror/retentions commit. Empty/populated sources and destination replacement
  are supported; the legacy placeholder + `Memory::copy_seq` workaround is
  superseded for model-level CUDA paged KV.
- **Preserved:** existing public signatures, `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1`,
  `CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION = 1`, error prefixes, struct
  layouts and upstream pin `b13531`. B2 generic `Memory` mutation guard/mirror
  sync, B3 native group atomicity and COW byte rollback (D08) were open at that
  publication (subsequently implemented and validated 2026-12-31 by
  FC-PAGED-KV-B2, FC-PAGED-KV-B3 and FC-PAGED-KV-D08 respectively); no
  RAMforge/Studio edits or pin adoption claim.
- **Series/validation:** native series **15 patches / 30 changed files**,
  manifest SHA-256
  `5c5c61b40f704689a19ca9deb3d26fb5c4d27011005d1883f3174cafda7ec0cf`;
  the 2026-12-31 full campaign passed 16-patch native replay/build, CPU/CUDA
  workspace tests and RTX 3050 `native_cuda_model_paged_kv_populated_fork`;
  benchmarks and manual validation remain **NOT TESTED**. See
  [`PAGED_KV_POPULATED_FORK.md`](PAGED_KV_POPULATED_FORK.md),
  [`evidence/FC_PAGED_FORK_01_2026-12-27/README.md`](evidence/FC_PAGED_FORK_01_2026-12-27/README.md)
  and [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

## FC-N3.5-01 provider operation observation (2026-12-27; additive contract, validation deferred)

- **Added:** additive `CONTEXT_OPERATION_OBSERVATION_CONTRACT_VERSION = 1` and
  `GPU_EXPERT_TRANSFER_OBSERVATION_CONTRACT_VERSION = 1` APIs for observed
  `Context::decode_observed` / `synchronize_observed` (wrapper timing,
  explicit unavailable phases, atomic post-operation safety observation and
  `DecodeFailure`) and expert-transfer lifetime/phase/retained-failure
  observation (`GpuExpertTransferLifetimeObservation`,
  `GpuExpertTransferPhaseObservation`).
- **Preserved:** all existing public signatures/error prefixes, transfer
  contract version 1 stats/snapshots, native `b13531` pin and 14-patch/30-file
  manifest, C ABI, and RAMforge/Studio boundaries.
- **Validation status:** NOT EXECUTED in this campaign (tests, compilation,
  hardware/benchmark checks and scripts all deferred); manual validation **NOT
  TESTED**. See
  [`evidence/FC_N3_5_PROVIDER_OPERATION_OBSERVATION_2026-12-27/README.md`](evidence/FC_N3_5_PROVIDER_OPERATION_OBSERVATION_2026-12-27/README.md)
  and [`PROVIDER_OPERATION_OBSERVATION.md`](PROVIDER_OPERATION_OBSERVATION.md).

## N2.3 post-migration provider assurance (2026-12-22; candidate on published N2.2 baseline)

- **Baseline preserved:** published N2.2 public `main`
  `38ee3ed907a5759ebffd2df887df0c39eaf4b315` (implementation
  `8e2667b0ac850a5c2d674b44b8b4dd91690ffe19`); upstream pin remains
  `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (tag `b13531`).
- **Audit and fixes:** deep source audit classified confirmed defect / coverage
  gap / design / unsupported / untested / inconclusive findings (register
  `FC-N23-01..11`). Fixed FC-N23-01 (native paged multi-stream batch used
  `split_simple`, reaching a native assertion/SIGABRT; folded one-line fix into
  patch 0006 so multi-stream paged contexts use target `split_equal`), FC-N23-02
  (Rust DSV4 detection now covers target `deepseek41`), FC-N23-03 (Rust caches
  target `hy_v4_flash` effective unified mode) and FC-N23-04 (mixed-sequence
  paged batch CPU/CUDA regressions). Unsupported configurations continue to
  reject explicitly; `seq_rm` table lifecycle remains explicit design;
  cleanup/multi-GPU/inconclusive items are recorded for follow-up.
- **Manifest and validation:** manifest **14 patches / 30 changed files**,
  SHA-256 `65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c`;
  patch 0006 SHA-256
  `fc2ac23299f223ad20b2daa8056584b054c07d17c3f2d2b144876bd670e09df`;
  `src/llama-kv-cache.cpp` SHA-256
  `19d87fce74713b1915a603d56e1d340109b404027af18fa0360ebc156325b5bc`.
  Clean apply/replay/`verify-native-pin.sh`, clean CPU build, workspace CPU
  **547 passed / 0 failed / 78 ignored** (69 test-result summaries; new helper
  unit tests and `paged_kv_execution` 10/10), clean CUDA 13.5 build and RTX
  3050 hardware suites **44/44** (including mixed multi-sequence paged-KV
  assertion; Qwen2.5 model-env test skipped), strict fmt/Clippy/rustdoc pass.
  Evidence:
  [`docs/evidence/N23_PROVIDER_ASSURANCE_2026-12-22/`](evidence/N23_PROVIDER_ASSURANCE_2026-12-22/README.md).
- **Boundaries:** no public `forge-core` Rust API/C ABI/contract-version/
  crate-version change; no RAMforge/Studio edits or pin change; no
  NemoChonk/real-model artifact access/load/inference or manual validation; no
  tokenizer integration, async pipeline/overlap or N3. Manual validation
  **NOT TESTED**.

## N2.2 native baseline advancement (2026-12-22; published baseline, preserved)

- **Pinned baseline:** upstream llama.cpp/ggml target
  `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (exact tag `b13531`), migrated
  from `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`. Pin/tag/SHA are
  recorded in `patches/native-manifest.json`, `scripts/setup-native.sh`,
  `scripts/setup-native-cuda.sh` and CI cache keys. No target advancement past
  `b13531` occurred.
- **Patch series:** all 14 patches semantically re-authored and verified in
  manifest order against exact target (`hash-check`, clean apply, clean-byte
  `verify-series`, applied-file hashes, `verify-native-pin.sh`): **14 patches
  / 30 changed files**. Target split CUDA files (`common-context.cuh`,
  `fusion.cu`, `mm.cu`, `mm.cuh`) replace removed `iqp.cpp` and old
  `ops.cpp`/`common.cuh` hunks. Target model-class `create_memory` overrides
  cannot bypass paged-KV architecture rejection (guarded at context
  construction in adapted patch 0006). See
  [`docs/evidence/N22_NATIVE_BASELINE_ADVANCEMENT_2026-12-22/`](evidence/N22_NATIVE_BASELINE_ADVANCEMENT_2026-12-22/README.md).
- **Raw ABI / public API:** `forge-sys` mirrors/probes/layout tests updated
  for target drift (`llama_context_params` 168→184 bytes, `moe_cache_size` 112,
  `moe_cache_cpu_share` 120, appended `paged_kv` 176; `ggml_backend_dev_caps`
  5→6 bytes, `fast_async_host_input` 5). No public `forge-core` Rust API,
  contract-version constant, additive C wrapper or crate version changed.
  Internal paged-KV state parsing/building adapted to target's added
  `n_rot_k`/`n_rot_v` serialized fields.
- **Validation (this campaign):** clean exact-target CPU build and clean
  adapted CPU build pass; workspace CPU tests **544 passed / 0 failed / 78
  ignored** across 69 test binaries; `forge-sys` layout tests **13/13**
  (including build-script symbol/ABI probe assertions). Clean CUDA 13.5 configure/build succeeds; RTX 3050 hardware validation **44/44 passed** (staging 11/11, gpu_foundation_cuda 7/7, gpu_backend_cuda_real 1/1, dense 2/2, expert streaming 5/5, expert demand 5/5, async 3/3, deferred release 2/2, paged-KV ownership 3/3, paged-KV 5/5 applicable with Qwen2.5 model-env test skipped). Workspace CPU tests using CUDA build **544/0/78**; strict Clippy/fmt/rustdoc pass (system Rust 1.100.1); MSRV 1.88 CPU suite pass.
- **Boundaries:** no RAMforge/Studio edits, RAMforge pin
  `55166f98327187c45be245c7b734e90555ab2192` unchanged, no NemoChonk artifact
  access/load, no inference, no async pipeline/API, no manual validation.
  Manual validation **NOT TESTED**.

## Documentation and capability status (updated 2026-12-19 after engineering stabilization)

This status record distinguishes the public baseline, the stabilization corrections, documented references and validated contracts. Cross-repository operational history and coordination status live in the [Forge Engineering Hub](https://github.com/users/NeonMC23/projects/6), not in this repository-specific document.

- **Public baseline:** public `main` before this campaign was
  `6bf5e93b27394ea4f60f768d0d7c76c2fbef04fa` (docs/evidence above code/contract
  revision `55166f98327187c45be245c7b734e90555ab2192`). The earlier R15/R15.1
  publication added 11 additive implementation commits on base
  `c35f08b23c0b8c5105e31c4d62f1b943f4cfe298` (`75b7562`…`134c729`), preserving
  the R13/R14 code baseline `52dd15a949915c27042aa3f603487ee4bf8dffba`.
  R13–R15.1 records remain dated evidence for those milestones.
- **Engineering stabilization (2026-12-19):** six corrective commits
  (`f4dc835`, `c1152ba`, `5bc71f2`, `6265757`, `9a0ec47`, `7e9de2b`) plus test
  hygiene (`eddaba5`) fix P0/P1 lifecycle, rollback, staging, runtime,
  deferred-release, paged-KV retention/copy/COW errors and add native patch
  `0014-paged-kv-metadata-stream-ordering.patch`. Public API/ABI, contract
  versions and upstream pin are unchanged; native series is **14 patches / 29
  changed files**. See
  [`ENGINEERING_STABILIZATION_AUDIT.md`](ENGINEERING_STABILIZATION_AUDIT.md),
  [`ENGINEERING_STABILIZATION_REMEDIATION.md`](ENGINEERING_STABILIZATION_REMEDIATION.md),
  [`ASYNC_PIPELINE_READINESS.md`](ASYNC_PIPELINE_READINESS.md) and
  [`CROSS_REPOSITORY_CONTRACT_MATRIX.md`](CROSS_REPOSITORY_CONTRACT_MATRIX.md).
  Readiness verdict: **Go with prerequisites** for designing a future async
  SSD→RAM→VRAM expert pipeline; **No-Go for implementation today**. Deferred
  blockers (populated model paged-KV fork, generic `Memory` surgery while GPU
  paged KV is open, native single-call group atomicity) are recorded in the
  remediation report.
- **Latest validated contracts:** additive `GPU_SAFETY_CONTRACT_VERSION = 1`
  (R15/R15.1), `GPU_ASYNC_EXECUTION_CONTRACT_VERSION = 1` (R13),
  `NATIVE_STREAMING_RELEASE_COMPLETION_CONTRACT_VERSION = 1` /
  `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1` (R14),
  `CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION = 1` and
  `EXPERT_FALLBACK_CONTRACT_VERSION = 1` (2026-12-19 callback campaign). The
  stabilization campaign changes no contract version. Validation on the
  current tree: native 14-patch replay; strict fmt/Clippy; workspace CPU
  **544 passed, 0 failed, 78 ignored**; RTX 3050 staging 11/11, GPU foundation
  7/7, callback demand 5/5, expert streaming 5/5, paged-KV ownership 3/3,
  async 3/3, deferred release 2/2, dense 2/2 and paged-KV 5 applicable tests
  (local model-env test skipped). Evidence:
  `docs/evidence/ENGINEERING_STABILIZATION_HARMONIZATION_2026-12-19/`.
- **Scope boundary:** R15 is native operation safety/fault containment and
  recovery observability; R16 multi-tier/overlap workstreams and R17
  coordination/advanced-readiness remain unstarted. No async pipeline,
  scheduler, prefetch/overlap logic or speculative API was implemented.
  Hardware fault injection/device-loss, live in-flight cancellation and
  non-validated dtypes remain unvalidated. Manual validation `NOT TESTED`.

## Callback-scoped CUDA expert demand and fallback counters (2026-12-19)

- **Contract/API:** additive `GpuExpertDemandHandler`,
  `GpuExpertDemandExecution`, `GpuExpertUploadReport`,
  `CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION = 1`,
  `Context::{set_gpu_expert_demand_handler, clear_gpu_expert_demand_handler,
  expert_fallback_observation}`; `EXPERT_FALLBACK_CONTRACT_VERSION = 1`,
  `ExpertFallbackObservation`, `ExpertFallbackTensorObservation`,
  `StreamingExecution::fallback_observation` and
  `GpuExpertDemandExecution::fallback_observation`. Existing R11.8/R12.3/R13/
  R14/R15 contract versions and C layouts are unchanged.
- **Native series:** additive patch
  `0013-expert-fallback-coverage-counters.patch`; ordered series was **13
  patches / 29 changed files** at that milestone (now 14 after stabilization
  patch 0014) on unchanged upstream pin `v0.5.0`
  `7fe450e19305b828c199d602c23a8337aaa1f03b`. `hash-check`, `verify-applied`
  and `verify-series` pass.
- **Validated scope:** RTX 3050 F32 `tiny-qwen2moe` callback upload/bind/
  consume/parity (`diff GPU 0`, CPU `0.000015847385`), corruption sensitivity
  (`0.04974506`), stale binding/resource generation and upload-bound rejection,
  replacement probe zero external consumption, explicit release-with-completion,
  demand/release error and panic rollback, sole-context `Busy` rejection, zero
  native/runtime residue, and exact partial/no-bind fallback counters (13 ->
  25; external consumption unchanged at 2). CPU `streaming_execution` 12/12
  with full-binding fallback 0 and partial-binding fallback >0. Full workspace
  validation is recorded under
  `docs/evidence/NIGHT_CUDA_DEMAND_STREAMING_2026-12-19/` and in
  `docs/VERIFICATION.md`; See
  [`CUDA_EXPERT_DEMAND_STREAMING.md`](CUDA_EXPERT_DEMAND_STREAMING.md).
- **Non-claims:** F16/BF16/quantized callback CUDA parity, async overlap/
  in-flight decode cancellation, multi-context callback mutation and
  arbitrary-model coverage are not validated/claimed. RAMforge pin
  `52dd15a949915c27042aa3f603487ee4bf8dffba` is unchanged; no RAMforge edit or
  adoption is claimed; manual validation `NOT TESTED`.

## Engineering stabilization and async-pipeline readiness (2026-12-19)

- **Findings baseline:** [`ENGINEERING_STABILIZATION_AUDIT.md`](ENGINEERING_STABILIZATION_AUDIT.md)
  records traced native paths, historical guarantee checks, RAMforge
  read-only consumer reconciliation, and every finding with severity,
  invariant and evidence classification.
- **Corrections:** [`ENGINEERING_STABILIZATION_REMEDIATION.md`](ENGINEERING_STABILIZATION_REMEDIATION.md)
  records P0 fixes (context teardown ordering/fail-closed cleanup; staging
  async failure retention; stream-ordered paged-KV metadata via patch 0014)
  and P1 fixes (expert subset/callback rollback, staging primary-context
  retain and deferred Drop, GPU runtime free/destroy fail-closed and
  keepalive race, deferred-release shadowing, synchronous paged-KV retention,
  copy/COW wait failures, native committed-token sync, open/config
  hardening). Regression tests were run on the RTX 3050; hardware fault
  injection and real-model non-fixture F32 execution were not available.
- **Native series:** 13 patches / 29 files before; additive
  `0014-paged-kv-metadata-stream-ordering.patch` makes **14 patches / 29
  changed files** on unchanged upstream pin `v0.5.0`
  `7fe450e19305b828c199d602c23a8337aaa1f03b`.
- **Readiness:** [`ASYNC_PIPELINE_READINESS.md`](ASYNC_PIPELINE_READINESS.md)
  verdict is **Go with prerequisites** for designing a future asynchronous
  SSD→RAM→VRAM expert pipeline and **No-Go for starting implementation
  today**. [`CROSS_REPOSITORY_CONTRACT_MATRIX.md`](CROSS_REPOSITORY_CONTRACT_MATRIX.md)
  records exact provider/consumer revisions and open questions; RAMforge
  pin `55166f9` is unchanged.
- **Historical note:** older sections below state counts/series as of their
  milestone dates (R13/R14/R15); they remain preserved evidence.

## R15 native operation safety and R15.1 corrections (2026-12-18)

- **Contract/API:** additive `forge_core::gpu::safety` (re-exported at crate
  root), `GPU_SAFETY_CONTRACT_VERSION = 1`,
  `GPU_FAILURE_MESSAGE_MAX_BYTES = 256`, failure/cause/source/recovery types,
  scope/process safety observations and read-only `safety`/
  `safety_observation` methods on runtime, buffer, transfer, async/copy
  handles, ggml session, streaming stores, Context and Model; additive
  `forge-staging` safety FFI v1 with raw `CUresult` capture and per-device
  failure/quarantine epoch counters. Existing R13/R14 contract versions, public
  exhaustive enums, error prefixes and C/`fgpu_*` struct layouts are unchanged;
  the native patch series remains **12 patches / 29 files**.
- **Failure/quarantine/retention:** uncertain native completion records a
  bounded `GpuFailure`, retains leases/tensors/native operation state,
  quarantines the narrowest justified scope and latches a terminal process-wide
  GPU safety state when completion cannot be proven. Failed native operations
  retain ownership; quarantined Drop intentionally leaks until process exit
  rather than freeing unsafe memory. The shared `NativeStreamingRegistry`
  remains the single resource registry; quarantine is tracked in its existing
  shared metrics/resource records.
- **Gating/recovery/native boundary:** after quarantine, GPU contexts/sessions/
  stores/models refuse execution and mutation; CPU-only model/context execution
  remains available after a GPU-only latch. `Context::synchronize` becomes a
  no-op and non-CPU `Backend::synchronize` is refused/no-op after latch;
  `Backend::open_device`, `Graph::compute`, `Plan::compute`, eager Tensor
  operations and `GpuGgmlSession` host transfers are gated. No in-process
  recovery/reset API exists; process restart is the only recovery after a
  process-wide quarantine. Hardware fatal `CUDA_CHECK`/`GGML_ABORT` paths remain
  process-fatal and cannot be converted to Rust observations.
- **R15.1 corrections:** fixed audit findings C1–C4, H1, M1/M2 and L1/L2:
  event-destroy synchronization propagation and wrapper/poll native-latch
  propagation; completion-fence failure retention and paged-copy pending-Drop
  failure; public Backend/Graph/Plan/Tensor/session execution gating with CPU
  preservation; Context paged-KV/dispatch mutator gating; idempotent
  copy/operation/lease quarantine and streaming resource-safety observations;
  wall-clock operation failure timestamps and stale last-CUDA-result reset; and
  quarantined Context `paged_kv_state` retention.
- **Validation/non-claims:** R15 historical evidence and R15.1 corrective
  evidence are under `docs/evidence/R15_NATIVE_OPERATION_SAFETY/` and
  `docs/evidence/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS/`; details and
  limitations are in
  [`R15_NATIVE_OPERATION_SAFETY.md`](R15_NATIVE_OPERATION_SAFETY.md),
  [`R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md`](R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md)
  and [`VERIFICATION.md`](VERIFICATION.md). CPU/failpoint/child tests and
  normal-path RTX 3050 tests are not hardware fault-injection or
  fault-containment evidence; no Scheduler/RAMforge policy changes are made.

## R14 ownership extension — deferred-release completion and paged-KV copy/fork/COW (2026-12-18)

R14 extension (requested for RAMforge M3; separate from the later scheduler
roadmap) builds additively on R12.4/R13 with no new native llama.cpp patch:
series remains **12 patches / 29 changed files**, upstream pin unchanged.

- **Deferred-release completion:** `NativeStreamingReleaseCompletion` /
  `NativeStreamingReleaseObservation` / `NativeStreamingReleaseState` with
  `NATIVE_STREAMING_RELEASE_COMPLETION_CONTRACT_VERSION = 1`; exact
  `(resource_id, generation)` tracker observing `Active -> ReleaseRequested ->
  Destroyed` (with outstanding operations/read-write leases/retained
  references and `NotReady` timeout), ABA/stale-generation protection,
  deterministic repeated `*_with_completion` release; additive methods on
  dense/expert/paged-KV standalone and model-level `Context` APIs. Completion
  handle owns only the tracker and never defers payload drop.
- **Native Paged-KV ownership:** `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1`;
  `GpuPagedKvCopyOperation` runs real CUDA D2D K/V copies through R12.0 async
  `cuMemcpyDtoDAsync` transfers with R13 completion fences, leases and zero
  host staging (`host_staging_bytes=0`, `d2d` stats only); atomic
  `fork_sequence` sharing exact block retentions; transactional
  `cow_prepare_write` validates spare blocks, copies shared/immutable blocks,
  waits targeted fences, validates generations and atomically republishes the
  sequence block table (native table updated for model contexts), rolling back
  on failures; shared-block observations.
- **Real RTX 3050 validation:** `cuda_deferred_release_real` 2/2,
  `cuda_paged_kv_ownership_real` 3/3 (standalone + model-level), D2D stats
  `bytes=128 d2d_delta=128 h2d_delta=0 d2h_delta=0`, COW `copied_blocks=1
  bytes=128 d2d_delta=128 h2d_delta=0 host_staging_bytes=0`, zero leaks;
  workspace CPU/CUDA suites **518 passed, 0 failed, 67 ignored**; regressions
  R12.4 5/5, R13 async 3/3, R12.3 expert 3/3, R12.2 dense 2/2, R12.1 proof
  1/1, R12.0 driver 7/7, staging 9/9. Docs:
  [`R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md`](R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md),
  handoff section 2.6, evidence `docs/evidence/R14_PAGED_KV_OWNERSHIP/`.

## R13 CUDA native asynchronous execution foundation (2026-12-18)

R13 builds on the shared `forge_core::native_streaming` registry and adds
additive native patch `0012-cuda-async-event-interop.patch` (full series
**12 patches / 29 changed files**; upstream pin unchanged
`7fe450e19305b828c199d602c23a8337aaa1f03b`; patch 0012 SHA-256
`a540f7eb9880f8d1b97b6d442f4dba65a844ea4f32ef5467d8065fbc00750fb3`). Existing
R11.4–R12.4 APIs, C ABI layouts, contract versions and evidence are preserved;
new `GPU_ASYNC_EXECUTION_CONTRACT_VERSION = 1`.

- **Native patch 0012:** `ggml_backend_cuda_record_event` /
  `ggml_backend_cuda_stream_wait_event` record/wait an R12.0 `CUevent` on the
  CUDA backend compute stream via registry procs without global
  synchronization; `llama_context_cuda_record_event` /
  `llama_context_cuda_stream_wait_event` expose the same for
  single-CUDA-backend model contexts with explicit status codes (invalid,
  no-CUDA, multi-CUDA, backend error). Streams/events remain independent
  (`shared_stream=false`, `shared_event_or_fence=false`).
- **Runtime/API additions:** `GpuHostStageReport` +
  `GpuRuntime::stage_host_from_file` (chunked positional file→pageable/pinned
  host staging with truthful `host_write_bytes` accounting and partial-chunk
  I/O errors); `wait_timeout` on `GpuEvent`/`GpuResourceFence`/`GpuTransfer`;
  `GpuGgmlResourceContract::explicit_cuda_event_interop` (per-session mapping);
  `GpuGgmlSession::{record_cuda_event, wait_for_cuda_event,
  record_completion_fence, wait_for_fence}`; `Context::{cuda_record_event,
  cuda_wait_for_event, cuda_record_completion_fence, cuda_wait_for_fence}`.
- **Async execution handles:** `gpu::async_exec::{GpuAsyncOperation,
  GpuAsyncTensor, GpuAsyncState}` retain completion fence, operation/read/write
  leases and input/output tensors until completion is observed; `query`,
  `wait`, `wait_timeout` are targeted (no global backend synchronization),
  `Drop` waits on the operation's own fence, `cancel` returns
  `CancellationUnsupported` while pending. Async variants:
  `GpuDenseStreaming::matmul_bound_async`,
  `GpuExpertStreaming::mul_mat_id_selected_async`,
  `GpuPagedKv::{store_layer_async, attn_layer_async}`; zero payload copies.
- **Real RTX 3050 proof/validation:** proof `status=ok` with explicit event
  interop, dense async-vs-sync diff `0.0` (CPU diff `4.276e-3`, change from
  previous weights `8.404663086`), transfer→compute and compute→transfer
  ordering verified, deferred release/lifecycle, model fence parity `0.0`,
  expert parity `4.768e-7`, paged-KV parity `8.941e-8`, `copied_bytes=0`,
  zero leaks. `cuda_async_real` **3/3**, CPU contract **3/3**, CUDA workspace
  and CPU `scripts/verify.sh` **514 passed, 0 failed, 62 ignored**;
  regressions R12.4 5/5, R12.3 3/3, R12.2 2/2, R12.1 1/1, R12.0 driver 7/7,
  staging 9/9; MSRV 1.88 and rustdoc pass. Artifact SHA-256
  `64c614ddb7d64d018861fc3d6efe36383e2643d6ba6d51a57217736c430cb192` with
  15 required symbols present.
- **Benchmark (one measured run, no speedup claim):** dense 512³ sync p50
  `1,236,232 ns`, async targeted wait p50 `3,984,781 ns` (includes event
  creation/record/polling overhead); 16 MiB host staging ~469 MiB/s; manual
  concurrent compute+32 MiB H2D submission measured overlap ratio `1.0507`
  this run only. Evidence under `docs/evidence/R13_CUDA_ASYNC_EXECUTION/`.
- **Non-claims:** no shared stream/event adoption, no in-flight cancellation,
  no overlapped scheduler or general speedup claim (future roadmap work), no
  unified SSD/RAM/VRAM tier transitions or per-tier residency manager (future
  roadmap work), no cross-resource coordination beyond the shared
  registry/leases (future roadmap work), no multi-CUDA-backend model event API,
  no quantized async expert/paged-KV parity claim, no arbitrary-model GPU async
  inference and no RAMforge changes. See
  [`R13_CUDA_ASYNC_EXECUTION.md`](R13_CUDA_ASYNC_EXECUTION.md),
  [`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md)
  and [`roadmap/R13_R17_NATIVE_EXECUTION_ROADMAP.md`](roadmap/R13_R17_NATIVE_EXECUTION_ROADMAP.md).

## R12.4 CUDA paged KV and native attention (2026-12-17)

R12.4 builds on the shared `forge_core::native_streaming` substrate and adds
additive native patch `0011-cuda-native-paged-kv-attention.patch` (full series
**11 patches / 29 changed files**; upstream pin unchanged
`7fe450e19305b828c199d602c23a8337aaa1f03b`; patch 0011 SHA-256
`3775f9d4aaca848b1db51afdba6d2721a821d1c2b61d4c9e2eee3248ad1ca8d3`). Existing
R11.4–R12.3 APIs, C ABI layouts, contract versions and evidence are preserved;
new `CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION = 1`.

- **Native patch 0011:** optional CUDA custom-op callback
  (`ggml_custom_cuda_op_t`, `ggml_custom_4d_cuda`, CPU rejection, CUDA
  dispatch and graph-capture bypass); paged-KV descriptor and exported procs
  (`ggml_cuda_paged_kv_store/attn`,
  `ggml_backend_cuda_paged_kv_store/attn`) plus registry proc addresses;
  metadata-only CUDA store/attention kernels reading/writing caller-owned
  external device K/V pages directly through the bound logical-to-physical
  block table (GQA `h/gqa`, causal mask, partial pages, F32/F16/BF16, no
  payload copy); `LLAMA_PAGED_KV_BLOCK_FLAG_EXTERNAL_DEVICE` and llama
  `paged_cuda` KV cache mode with homogeneous geometry validation, metadata
  builder, host counters, metadata-byte accounting and `EXTERNAL_DEVICE`
  placement; CUDA custom paged store/attn callbacks in the llama graph while
  CPU paged execution is unchanged.
- **Standalone API:** `GpuPagedKv` + `GpuPagedKvLayout`/derived sizes,
  `GpuPagedKvBlockDescriptor`, observations, `GpuPagedKvState`,
  `PagedKvStore`: external R12.0 CUDA device-block registration with pointer
  identity verification, atomic sequence block-table binding/replacement,
  direct `store_layer`/`attn_layer`, shared-read/write/operation leases,
  deferred release, observations synced from native counters and zero-leak
  shutdown.
- **Model-level API:** `Context::{gpu_paged_kv_open,
  gpu_paged_kv_register_block, gpu_paged_kv_bind_sequence,
  gpu_paged_kv_unbind_sequence, gpu_paged_kv_release_block,
  gpu_paged_kv_resource_observation, gpu_paged_kv_resources,
  gpu_paged_kv_sequence, gpu_paged_kv_sequences, gpu_paged_kv_state,
  gpu_paged_kv_acquire_read_lease, gpu_paged_kv_acquire_write_lease,
  gpu_paged_kv_acquire_operation_lease}` on CUDA-offloaded standard-attention
  llama/qwen2/qwen2moe models opened with `paged_kv = true`; `Drop` cleanup.
  Shared-block/immutable writes are rejected by native `paged_validate_ubatch`
  (COW required); mapped release returns `Busy`.
- **Real RTX 3050 proof:**
  - Standalone GQA 12/2 head_dim 128 F32/F16/BF16 parity `2.38e-7` /
    `2.589e-4` / `2.394e-3`; append across page boundaries, shared-block COW
    rejection, unshare write, mapped-release `Busy`, deferred release and
    zero-leak cleanup.
  - Standalone proof JSON: non-contiguous blocks `[30,10,20]`, reversed
    mapping `[20,10,30]` output diff `0.0`, CPU parity `2.4e-7`, in-place
    external page corruption diff `1.19050074`, `payload_copy_bytes=0`,
    `metadata_transfer_bytes=1020`, zero leaks.
  - Tiny `qwen2moe.gguf` model (F32/F16/BF16): prefill/decode/page-boundary
    append/corruption parity `<=1.55e-5`, corruption change `~1.45e-2`;
    multi-sequence isolation parity `7e-9`/`7e-9`, single-sequence `0`;
    stale/missing/duplicate/overflow bind errors, shared/immutable write
    rejection, deferred release and zero leaks.
  - Real Qwen2.5-1.5B Q4_0 (28 layers, 12/2 heads, head_dim 128, F16 KV,
    block_tokens 3): prompt/next-1..3 argmax equal, top-10 overlap 9/9/9/8,
    logit diffs `1.0376/1.2532/1.2245/1.2744` bounded by `1.5x` the model's
    own flash-vs-nonflash spread (`0.8563/1.5203/1.2439/1.2547`), reversed
    logical-to-physical mapping diff `0.0` for all steps, corruption diff
    `13.0047`, `reads=12096 writes=224 metadata_bytes=517504`, zero leaks.
- **Benchmark/evidence:** clean eleven-patch artifact SHA-256
  `73436fe3d063f07f2764ca8e7a2c1dd4cb7056cad6405b13414d3d9beb90d2fd`;
  benchmark store 48 tokens x two layers p50 `134,557 ns`, attention 4 queries
  over 48 keys p50 `2,589,339 ns`, parity `3.6e-7`, `payload_copy_bytes=0`,
  `metadata_transfer_bytes=12544`, zero leaks (no speedup claim). Evidence
  under `docs/evidence/R12_4_CUDA_PAGED_KV_ATTENTION/`.
- **Validation:** CUDA-enabled and CPU full suites **511 passed, 0 failed,
  59 ignored**; real R12.4 paged-KV tests 5/5, R12.4 CPU contract tests 2/2,
  R12.3 expert 3/3, R12.2 dense 2/2, R12.1 proof 1/1, R12.0 driver 7/7,
  staging ignored 9/9; fmt, strict Clippy, docs/fixtures, rustdoc, MSRV 1.88,
  native eleven-patch replay and clean CUDA build/load passed.
- **Non-claims:** strict Qwen2.5 Q4_0 logit parity is not claimed (Q4_0
  matmuls amplify ~1e-5 attention accumulation differences to ~1 logit; the
  model's own flash-vs-nonflash spread is `0.86`–`1.52`); strict parity is
  claimed on F32-weight tiny-qwen2moe and standalone CPU references. No
  quantized KV, no MLA/SWA/PLE/multi-position or mixed CPU/CUDA paged
  placement, no CPU fallback/hidden KV copy, no async completion/cancellation,
  no shared stream/event adoption, no speedup claim, no full arbitrary-model
  GPU inference and no RAMforge changes. See
  [`R12_4_CUDA_PAGED_KV_ATTENTION.md`](R12_4_CUDA_PAGED_KV_ATTENTION.md) and
  [`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md).

## R12.3 CUDA dynamic expert streaming (2026-12-17)

R12.3 builds on the shared `forge_core::native_streaming` substrate and adds
additive native patch `0010-cuda-external-expert-streaming.patch` (full series
**10 patches / 26 changed files**; upstream pin unchanged
`7fe450e19305b828c199d602c23a8337aaa1f03b`). Existing CPU/CUDA contracts and
C ABI layouts are preserved; new `CUDA_EXPERT_STREAMING_CONTRACT_VERSION = 1`
and `StreamingPlacement::ExternalDevice`.

- **Native patch 0010:** `ggml_backend_cuda_buffer_from_expert_ptrs` /
  `ggml_backend_cuda_buffer_get_expert_ptr` non-owning per-expert pointer-table
  buffer (128-byte alignment, up to 1,048,576 experts, null unbound slots, no
  quant padding writes, standard CUDA buffer type/interface, registry procs);
  ggml CUDA `MUL_MAT_ID` detects external pointer tables/`expert_data`, forces
  the synced fallback, consumes exact external slice pointers, atomic-counts
  consumption, rejects null/out-of-range/misaligned selected slots, and
  bypasses CUDA graph/fusion fast paths; llama model validates/reports
  `LLAMA_STREAM_PLACEMENT_EXTERNAL_DEVICE` for GPU-offloaded routed CUDA expert
  resources.
- **Standalone API:** `GpuExpertStreaming::{open, register_expert_buffer,
  bind_expert_group, unbind_expert_group, bound_expert_ids, acquire_read_lease,
  acquire_operation_lease, mul_mat_id_selected, release_expert_resource,
  resource_observation, resources, state, synchronize, session, mapping,
  resource_contract, backend_name, cuda_ordinal, shutdown}` with
  `GpuExpertBufferDescriptor` and shared `mul_mat_id`; immutable
  `blk.<layer>.*_exps.weight` slices on device-local CUDA buffers/views, common
  F32/F16/BF16/quantized descriptor dtypes accepted, F32 hardware-validated.
  Atomic full-group replacement validates all members/generations and rolls
  back on failure; leases/operation tokens and deferred release reuse the R12.2
  registry.
- **Model-level API:** `Context::{gpu_expert_streaming_open,
  gpu_expert_register_buffer, gpu_expert_bind_group, gpu_expert_unbind_group,
  gpu_expert_release_buffer, gpu_expert_resource_observation,
  gpu_expert_resources, gpu_expert_state, gpu_expert_bound_ids}` attaches
  external pointers to model routed `tensor->expert_data`; bounded replacement
  clears omitted native slots; `Context::Drop` unbinds/unregisters/shuts down.
- **Real RTX 3050 proof:**
  - Standalone: uploads after registration, pointer/table identity verified,
    parity `4.8e-7`, update/replacement parity `4.8e-7`, output change
    `4.10771751`, stale generation rejected, deferred destruction, zero-leak
    cleanup.
  - Real model (`tiny-qwen2moe.gguf`, fully CUDA-offloaded): 6 routed tensors /
    24 external experts; 15 consumed resources / 15 native consumptions; GPU
    parity `0`, CPU parity `0.000015847385`; overwriting all external expert
    allocations in place changes logits by `0.04974506` and raises native
    consumptions to 30 with `copied_bytes=0`; bounded replacement, unbind,
    release, zero-leak cleanup.
  - Shared sessions: two sessions share owner allocations via independent
    read-only views; releasing one session does not invalidate the other;
    validation/bad-selection errors leave counters unchanged.
- **Benchmark/evidence:** clean ten-patch artifact SHA-256
  `6fa91d5b6bacda5ea2d5de5e7cc65f3daa2679715cfff72aa3c9c23d943c221c`;
  benchmark direct external `MUL_MAT_ID` p50 4,596,836 ns vs contiguous
  1,398,639 ns, parity cross-check within `0.01` (external vs contiguous `0.0`),
  zero copy/leak counters (no speedup claim). Evidence under
  `docs/evidence/R12_3_CUDA_EXPERT_STREAMING/`.
- **Validation:** CUDA-enabled and CPU full suites **509 passed, 0 failed,
  54 ignored**; real R12.3 expert tests 3/3, R12.2 dense 2/2, R12.1 proof 1/1,
  R12.0 driver 7/7, staging ignored 9/9; fmt, strict Clippy, docs/fixtures,
  rustdoc, MSRV 1.88, native ten-patch replay and clean CUDA build/load passed.
- **Non-claims (as of R12.3; R12.4 added above):** CUDA paged KV/attention
  (R12.4) remained **unsupported/not started** at that milestone; quantized external expert CUDA execution parity, mutable expert
  resources, async expert completion/cancellation, full arbitrary model GPU
  inference, raw foreign pointer/stream adoption and RAMforge changes are not
  claimed. See [`R12_3_CUDA_EXPERT_STREAMING.md`](R12_3_CUDA_EXPERT_STREAMING.md)
  and [`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md).

## R12.2 CUDA dense streaming and shared native resource architecture (2026-12-17)

R12.2 adds the shared `forge_core::native_streaming` resource lifecycle and the
first real CUDA streaming path, `forge_core::GpuDenseStreaming`, with additive
native patch 0009 (`ggml_backend_cuda_buffer_from_device_ptr`; full series now
**9 patches / 26 changed files**, upstream pin unchanged
`7fe450e19305b828c199d602c23a8337aaa1f03b`). It preserves R11.4–R12.1.1 CPU
contracts, `GPU_RUNTIME_CONTRACT_VERSION = 1`, `STREAMING_CONTRACT_VERSION = 1`,
`PAGED_KV_CONTRACT_VERSION = 1` and existing C ABI layouts; new
`NATIVE_STREAMING_RESOURCE_CONTRACT_VERSION = 1`.

- **Shared architecture:** one registry/lifecycle for `Dense`/`Expert`/`PagedKv`
  resources with model-scoped identity/generation, placement (`ModelStorage`,
  `ExternalHost`, `ExternalHostPinned`, `ExternalDevice`), ownership
  (`RuntimeOwned`, `Registered`, `Borrowed`, `BackendOwned`), immutable/mutable
  metadata, generation-validated bindings/replacement, shared-read vs
  exclusive-write leases, in-flight operation tokens, native observation/
  consumption counters, release requests with deferred payload destruction, and
  shutdown draining. Runtime keepalive guards make explicit R12.0 runtime
  shutdown return `Busy` while external streaming resources live. Unit tests
  cover all three descriptor kinds, multiple readers/mutation exclusion,
  in-flight deferred destruction, ID reuse/generations and shutdown.
- **Native patch 0009:** CUDA buffer context gains an ownership flag; exported
  `ggml_backend_cuda_buffer_from_device_ptr` wraps a caller-owned device pointer
  in the standard CUDA buffer type/interface without copy or `cudaFree`, and is
  exposed through the CUDA backend registry proc table. No kernel changes and no
  parallel CUDA engine.
- **Public CUDA dense API:** `GpuDenseStreaming::{open, register_dense_buffer,
  bind_dense_resource, unbind_dense_resource, matmul_bound,
  acquire_read_lease, acquire_operation_lease, release_dense_resource,
  resource_observation, resources, state, synchronize, shutdown}` plus
  `GpuDenseBufferDescriptor`, `NativeStreamingObservation`, `NativeStreamingLease`,
  `NativeStreamingOperationLease`, `NativeStreamingReleaseOutcome`,
  `NativeStreamingState`. Supported dense scope is narrow and explicit:
  contiguous rank-2 F32 `blk.<layer>.*.weight`/`output.weight` on a mapped
  R12.0 CUDA device buffer/view, 128-byte aligned, immutable/read-only; no CPU
  fallback. Quantized/repacked/non-F32/mutable/other ranks/names and (at R12.2
  time) CUDA experts and CUDA paged KV return typed unsupported errors; R12.3
  later adds immutable F32 routed CUDA experts (see the R12.3 section above).
- **Direct RTX 3050 proof:** weights are uploaded to the R12.0 external device
  allocation *after* registration; native ggml CUDA `MUL_MAT` on `CUDA0`
  matches CPU reference (`max_abs_diff=7.2e-7`); in-place update of the same
  allocation matches new reference `6e-7` and changes output by `5.35384035`;
  `device_pointer_matches_ggml_buffer_base=true`, `execution_staging_copy_bytes=0`,
  `consume_count=2`, `copied_bytes=0`; multiple readers, operation lease,
  deferred release/destruction, replacement/stale generations, unbind/release
  in flight, ID reuse, validation errors and zero-leak cleanup validated.
- **Clean build/evidence:** clean nine-patch CUDA build artifact
  `libggml-cuda.so.0.25.1` SHA-256
  `bf38e9f0d7446229bd17dabda22918f7675bde43db00c974827dca983687b34e`, load
  probe `CUDA0`+`CPU`; benchmark
  `docs/evidence/R12_2_CUDA_DENSE_STREAMING/cuda_dense_streaming_benchmark.json`
  (direct external p50 40,039 ns, contiguous baseline 35,636 ns, parity
  `3.34e-6`, zero direct copy bytes, zero-leak cleanup); capability matrix in
  `docs/evidence/R12_2_CUDA_DENSE_STREAMING/capability_matrix.json`; full
  validation logs in `docs/evidence/R12_2_CUDA_DENSE_STREAMING/`.
- **Validation:** CUDA-enabled workspace suite **506 passed, 0 failed, 51
  ignored**; full CPU `scripts/verify.sh` on isolated nine-patch tree **506/
  0/51**; real R12.2 dense tests 2/2, R12.1 proof 1/1, R12.0 driver 7/7,
  staging ignored 9/9; docs/fixtures/fmt/strict Clippy/rustdoc/MSRV 1.88/native
  replay passed.
- **Non-claims (as of R12.2):** CUDA dynamic experts (R12.3, later added
  above) and CUDA paged KV/attention (R12.4) remained unsupported at that time;
  no full GPU model streaming/inference, asynchronous dense completion/
  cancellation, shared streams/events, or raw foreign pointer registration was
  claimed. Handoff details:
  [`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md)
  and [`R12_2_CUDA_DENSE_STREAMING.md`](R12_2_CUDA_DENSE_STREAMING.md).

## R12.1.1 CUDA toolchain enablement and native GPU execution (2026-12-17)

R12.1.1 completed R12.1 by discovering a pre-existing extracted user-cache
toolchain (`/home/neon/.cache/ramforge-toolchain/root`: CUDA 13.5.37/nvcc,
`libcudart.so.13`, `libcublas`/`libcublasLt`, headers, CMake 4.5.1) compatible
with the installed driver 620.85.02 / CUDA UMD 13.5 and GCC 16.2.1. **No
packages were installed and no system files changed.** Environment activation
uses `CUDA_HOME`/`CUDAToolkit_ROOT`/PATH/LD_LIBRARY_PATH as documented in
[`R12_1_1_CUDA_ENABLEMENT.md`](R12_1_1_CUDA_ENABLEMENT.md).

- CUDA Runtime smoke: compiled/run 1 MiB `cudaMalloc`+H2D+D2H+sync verified on
  RTX 3050, runtime/driver version 13050.
- Clean isolated native checkout `/var/tmp/forge-toolchain/native-r1211/src`
  at pin `7fe450e19305b828c199d602c23a8337aaa1f03b` + eight verified patches;
  clean CUDA build with `GGML_CUDA=ON`, CPU retained, CUDA FA/graphs on, NCCL
  off, arch `86-real`.
- Artifact `libggml-cuda.so.0.25.1` SHA-256
  `1a1f6d7bbaf111edccecd11e0481ee0f7dbca9fbd530b9b926a1638c20ee4207`; config
  verified, 1116 exported symbols, all required CUDA exports present, not
  stale, no missing runtime libs. Dynamic load probe passed: devices `CUDA0`
  (GPU) and `CPU`.
- Integration: R12.0 CUDA device PCI `0000:01:00.0` maps to ggml `CUDA0`
  (`identity_match=PciBusId`); opened backend `CUDA0`, device type `Gpu`,
  default buffer type `CUDA0`; explicit ownership/non-import contract remains
  truthful (no external device pointer/stream/event adoption in pinned CUDA).
- Native ggml CUDA proof: F32 matmul `K=16,M=4,N=8` through ggml CUDA using
  R12.0 pinned host buffers via safe bridge; CPU reference
  `max_abs_diff=2.4e-7` (tolerance `1e-4`); R12.0 64 KiB H2D/D2H verified;
  repeated operations, second session reopen, runtime shutdown and zero-leak
  cleanup verified. Benchmark `cuda_backend_bench` run: parity
  `max_abs_diff=3.34e-6`, p50 timings for backend open/sync, R12 alloc/
  release, 16 MiB H2D/D2H, ggml upload/matmul/download/sync; cleanup zero.
- Validation: clean CUDA build default suite **501 passed, 0 failed, 49
  ignored**; CPU-only default suite same **501/0/49**; R12.0 real driver tests
  7/7; staging ignored 9/9; proof test 1/1 and proof example complete; native
  pin/eight patches replay verified; fmt/Clippy/rustdoc/docs/fixtures/MSRV 1.88
  and `scripts/verify.sh` pass.
- Evidence: `docs/evidence/R12_1_1_CUDA_ENABLEMENT/`; historical R12.1 blocked
  evidence remains under `docs/evidence/R12_1_CUDA_NATIVE_BACKEND/`. No new
  public API/C ABI/native patch; upstream pin unchanged. No dense/expert/
  paged-KV CUDA streaming or full GPU model inference claimed; R12.2–R12.4
  remain future work.

## R12.1 CUDA native backend integration (2026-12-17; completed by R12.1.1)

R12.1 adds the real boundary between the R12.0 GPU runtime and the pinned ggml
backend registry. `forge_core::gpu::backend` provides explicit R12.0↔ggml
device identity mapping by canonical PCI bus id (new `fgpu_device_pci_bus_id`
Driver API query; ordinal/name fallback only when ggml reports no PCI id),
overall `GpuGgmlIntegrationStatus` (`NativeCudaAvailable`/`DriverRuntimeOnly`/
`NoCudaDeviceAvailable`/`DeviceMappingMismatch`), and an explicit
`GpuGgmlResourceContract`: R12.0 and ggml own separate buffers; pinned CUDA has
no external device-pointer import and `buffer_from_host_ptr=false`; streams and
events/fences are not shared; cross-runtime data movement requires owner-API
copy. `GpuRuntime::open_ggml_backend` opens an owned ggml backend session for a
mapped device (CPU mapping works on CPU-only builds; unmapped CUDA returns typed
`Unsupported`), `synchronize` checks runtime-open state and measures wait, Drop
synchronizes before free, and safe F32 host-buffer↔tensor bridge methods move
bytes only through R12.0 and ggml owner APIs without exposing raw pointers.
No new upstream patch was needed; pin/eight patches/24 files are unchanged.

A reproducible build/load pipeline is delivered in `scripts/cuda_backend_check.py`
and extended `scripts/setup-native-cuda.sh`: `--inspect`, `--check`,
configure/build, `--verify-artifact` (hash/config/symbols/staleness/ldd),
`--verify-load` (isolated dynamic load + runtime device probe), `--clean-build`
and `--expected-sha256`, with separated exit codes for missing prerequisites,
artifact failure, load failure and runtime init failure.

Validation: CPU-safe `gpu_backend_integration` (3 tests) passes; default suite
is **501 passed, 0 failed, 49 ignored**; existing R12.0 CPU and real CUDA
driver tests (7/7) plus staging ignored tests (9/9) remain green; MSRV 1.88
passes with the isolated toolchain. At the original R12.1 audit, native backend execution was
**BLOCKED** on this host: CMake, `nvcc`, CUDA toolkit headers and
`libcudart.so.13`/`libcublas.so.13`/`libcublasLt.so.13` are absent. The
prebuilt `native/build-cuda` artifact verifies structurally (SHA-256
`2145d762fb7be3b0cbc8b021ce48cefebfdab332be1d8da5bb1444024b227a8a`, symbols
present, `GGML_CUDA=ON`, CUDA 13.2.51) but is stale vs current patched source
and fails load on `libcudart.so.13`. Evidence (environment inspection,
artifact verification, load probe, blocked proof JSON) is under
`docs/evidence/R12_1_CUDA_NATIVE_BACKEND/`; details and minimal unlock steps
are in
[`R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md`](R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md).
The blocker above was resolved by R12.1.1 (section preceding). No
dense/expert/paged-KV CUDA kernels or GPU model inference are claimed;
R12.2–R12.4 remain future work.

## R12.0 provider-neutral GPU/device foundation (2026-12-17)

`forge_core::gpu` (contract version 1) adds a safe, provider-neutral device
execution foundation over the existing `forge-staging` dynamic CUDA driver
layer (`native/gpu_runtime.{h,cpp}`). Handles are runtime-minted opaque IDs
with generation checks; no raw CUDA pointer/context/stream/event crosses the
safe API and runtime ownership is protected by an alive read/write gate.
Implemented: CPU virtual host device + CUDA discovery/initialization,
pageable/pinned/device allocation with alignment and typed errors, external
host registration borrowed as `GpuExternalHostBuffer<'a>` (no hidden copy),
runtime-minted device views with non-broadening access and owner/view
accounting, non-blocking default plus user streams, events/fences with
transitive stream-wait ordering, asynchronous pinned H2D/D2H/D2D, synchronous
pageable H2D/D2H and H2H, explicit operation-access/lease tables,
`GpuStreamingBinding` over `StreamingResourceKind::{Dense,Expert,PagedKv}`
plus `Staging`, strict `Busy` release and deferred drop, cumulative stats,
`observe()` snapshots, cancellation refusal and safe shutdown draining.

Validation: default CPU-safe `gpu_foundation` (4 tests) and `forge-staging`
`gpu_driver` layout/contract tests (2) pass; real CUDA driver validation on
the local NVIDIA GeForce RTX 3050 Laptop GPU (compute 8.6, 4 GiB, driver
620.85.02, CUDA UMD 13.5, `/usr/lib/libcuda.so.1`) passes all 7 opt-in/ignored
`gpu_foundation_cuda` tests (discovery/init, pinned async + pageable sync +
H2H transfers, external registration, device views, leases/bindings/busy/
deferred drop, events/fences/cross-stream handoff, same-stream reuse/unordered
conflict, cancellation refusal/OOM/churn/shutdown pending work). Benchmark
evidence with allocations, registration, transfers, sync/events, observation
overhead and measured single-vs-dual stream wall time is under
`docs/evidence/R12_0_GPU_FOUNDATION/gpu_foundation_benchmark.json`; full
details in [`R12_0_GPU_ARCHITECTURE.md`](R12_0_GPU_ARCHITECTURE.md).

Limitations at R12.0 submission: the pinned ggml CUDA backend build/load was
**BLOCKED** on this host because `nvcc`, CUDA toolkit headers and
`libcudart.so.13`/`libcublas*.so.13` were not on PATH (resolved in R12.1.1
using the pre-existing cached CUDA 13.5.37/CMake toolchain). R12.0 itself
validates the real CUDA **driver API** only and makes no dense/expert/paged-KV
CUDA kernel, GPU model execution, peer-allocation or unified-memory claim. The
upstream pin and eight-patch series are unchanged (no new native patch). At
R12.0
the local baseline was **498 passed, 0 failed, 48 ignored**; R12.1 re-ran with
the isolated Rust 1.88 toolchain and passed MSRV 1.88. R11.4/R11.6/R11.7/R11.8/
R11.9 CPU APIs/evidence are preserved.

## Real GPU validation (2026-12-01)

Out-of-tree Vulkan and CUDA builds were produced from the unchanged pinned
source. `examples/devices` reports both Vulkan devices (Intel UHD and RTX 3050)
and the CUDA device; `examples/multi_device` loads a GGUF across explicit device
indices, runs greedy decode, and prints native per-layer placement. A 1.5B model
split 15 layers to Intel UHD and 14 to the RTX 3050 produced correct greedy
tokens. No native source or protected patch was modified.

## Foundation consolidation (2026-12-16, FC-2/FC-3/FC-4)

- **FC-2 API/compatibility:** workspace metadata is inherited uniformly
  (`version 0.1.0`, edition 2021, MIT, MSRV 1.88, repository URL);
  [`API_COMPATIBILITY.md`](API_COMPATIBILITY.md) classifies stable, advanced and
  internal surfaces and defines semver/error/feature/MSRV/release/dependency
  policies; `CHANGELOG.md` records unreleased changes; the deterministic
  `public_api_contract` test checks manifest consistency, error-domain
  prefixes, contract versions, root exports, model/context/batch/buffer basics
  and expert-boundary types. No tag/release was published.
- **FC-3 context modularization:** `context.rs` now owns lifecycle/ownership,
  options, open/decode/logits/state and memory borrows; internal modules own
  `context/trace.rs` (trace/routing observation), `context/dispatch.rs` (node
  dispatch/mincore sampling), `context/staging.rs` (CUDA staging extension),
  and `context/expert.rs` (expert boundary). Public `forge_core::context` paths
  are preserved via re-exports; the detached `ContextOptions` rustdoc comment
  was repaired. No generic backend architecture was added.
- **FC-4 native ABI hardening:** `forge-sys/build.rs` unconditionally requires
  pinned headers, verifies all bound `llama_*`/`ggml_*` declarations, compiles
  a C probe against those headers and emits compile-time assertions for every
  mirrored `#[repr(C)]` layout and bound enum constant. Native host-expert FFI
  entry points/callbacks catch C++ exceptions; bind batches pre-allocate slot
  tables; tensor descriptor bounds are checked; callback selection/stride
  limits and busy/single-context rules are enforced and covered by regression
  tests. CI includes an MSRV 1.88 job; local docs/MD links, fixtures and
  native pin/patch checks pass. CUDA hardware validation remains unavailable
  in this environment and is not claimed.

## Device capability snapshots (2026-12-01)

`DeviceInfo` now carries the backend device id and the native capability block
copied from `ggml_backend_dev_props`: asynchronous compute, events,
host-visible buffers, caller-owned pointer wrapping, and mmap support.
`DeviceCaps` exposes these as explicit accessors and defaults to all-false.
`enumerate_devices` and `DeviceInfo::props()` share one translation path; a test
compares every live device against `props()`. These are backend reports: the
async/event flags do **not** prove that a graph or transfer can be overlapped
safely, and RAMforge keeps `overlap_proven = false` until a native interval hook
exists.

## Native resource-lifetime contract (2026-10-30)

The native pin is unchanged. The tracked native patch series now adds:

- a model-scoped shared/exclusive execution gate: contexts hold a shared lease
  from asynchronous graph submission through `llama_synchronize`/destruction;
- non-blocking page release (`EBUSY` while any context is in flight);
- model instance ids, active/in-flight context counts, point-in-time
  quiescence, context ids, execution generations, and contract version 1.

This establishes a safe **between-operation physical page reclamation**
boundary. It does not prove that a model weight will not be reused by the next
token/graph and therefore does not authorize intra-decode eviction. KV cache,
graph scratch, backend buffers, and other context-owned allocations have no
independent native page-release API. `ResidencyError::{Busy, Unsupported,
Invalid, Native}` is exposed by forge-core. See `docs/NATIVE.md` and
`README.md`.

## Crates

- `crates/forge-sys` — hand-written FFI to the pinned ggml/libllama C API.
  The native tree is external; this crate does not compile or download it.
- `crates/forge-core` — safe Rust API. Active modules: backend, batch, buffer,
  context, device, dtype, error, gguf, gpu, graph, memory, model, quant,
  reference, runtime, sampler, tensor, tokenizer.

## Native baseline

- Upstream: llama.cpp/ggml `v0.5.0`
- Commit: `7fe450e19305b828c199d602c23a8337aaa1f03b`
- ggml version reported by CMake: `0.25.1`
- Shared libraries are resolved through `FORGE_LLAMA_DIR` (default
  `/var/tmp/forge-native`); the build scripts only link against
  `$FORGE_LLAMA_DIR/build/bin` and never build native code.

The current workspace tree is at `native/src` with the matching revision and
prebuilt shared libraries at `native/build/bin`. Point `FORGE_LLAMA_DIR` at the
workspace `native` directory when the default path is absent:

```sh
export FORGE_LLAMA_DIR="/home/neon/Documents/CODE LOCAL/forge/native"
```

## Implemented capabilities

- Model loading with explicit CPU/mmap/mlock modes, tensor checking, static
  GPU-offload configuration (`GpuLayers`, split mode, device list), CPU
  weight-repacking control (`ModelOptions::use_extra_bufts`,
  `without_cpu_weight_repacking()`), and an opt-in
  `ModelLoadMode::MmapNoPrefetch` mode that skips whole-file `MAP_POPULATE`,
  plus model-scoped and tensor-scoped Linux page release:
  `Model::release_mapping_pages()`, `Model::tensor_mappings()`, and
  `Model::release_tensor_pages()`. These are supplied by the documented
  ordered native patch series in `patches/` (`patches/native-manifest.json`);
  the default `Auto`/`Mmap` behavior is unchanged. Tensor metadata identifies only exact model-owned mapping
  fragments; range release skips pages shared with unselected file-backed
  tensors and never unmaps or invalidates pointers. Unsupported platforms
  return `ENOTSUP`. A bounded Linux `MADV_WILLNEED` prefetch hint and a
  scheduler eval trace (node name/op/dependencies, explicit synchronized
  completion) are exposed through the same patched native tree. The trace is
  diagnostic and does not establish intra-decode eviction safety. A separate
  opt-in CPU node-dispatch observer (`Context::set_dispatch_observer`) emits
  one event from worker 0 before each non-empty compute-enabled node; it is
  dispatch-start evidence only, not a tensor read, page-fault, I/O, completion,
  or release proof. Tensor mappings additionally expose a model-instance
  generation, mapping id, file path/size, and validated page range. A bounded
  Linux `mincore()` sample can be taken per named file-backed tensor; sampling
  is opt-in and occurs before dispatch publication/barrier. Ranges are merged
  per mapping/generation for dispatch-level page deduplication. Systematic,
  targeted, and adaptive strategies share strict execution budgets; targeted
  skips fresh cached ranges and adaptive reuses them, with cache skips and
  reuses reported explicitly. Cache entries are bounded and freshness-windowed.
  Native per-page states let one deduplicated observation drive per-source
  resident/nonresident/unknown, exclusive/shared, fresh/reused, skipped, and
  budget-excluded accounting without redundant `mincore()` calls. It is still
  residency observation only. GPU execution has recorded hardware validation
  (see "Real GPU validation" above and `docs/NATIVE.md`); it requires a
  matching native build and runtime libraries and is not universally
  reproducible in every environment.
- `Model → Context → Batch → decode → Logits` CPU inference path, with
  real-model validation on `llama` (SmolLM2), `qwen2` (Qwen2.5-1.5B), and
  `gptneox` (Pythia-70M).
- Context sizing/threading controls, multi-sequence and embedding batches,
  pooling/attention selection, embedding outputs.
- Native KV/state primitives: sequence surgery, position shifts, byte-oriented
  state snapshots, exact serialization sizes, KV cache dtype selection.
- Tokenizer, sampler chain, tensor/dtype/quantization geometry, graph
  execution, backend/device discovery, and owned buffers.
- Payload-lazy GGUF inspection (header, metadata, tensor descriptors, checked
  file ranges and quantization geometry) through `forge_core::gguf`.
- Quantization storage geometry through `forge_core::quant`
  (`block_spec`, `row_bytes`, `tensor_bytes`, `QuantFormat`).
- Expert boundary and static MoE placement (R11.3, 2026-12-16):
  `Model::expert_info` / `expert_tensors` classify routed vs shared expert
  tensors; `Context::bind_expert_slices` / `unbind_expert_slices` /
  `unbind_all_experts` / `expert_bindings` validate and copy selected routed
  slices into native-owned aligned host slabs for CPU `MUL_MAT_ID` with
  generation invalidation and observed consume counts;
  `Context::set_expert_demand_handler` delivers actual post-top-k selected
  expert ids before MoE weights are consumed, with bounded events, lifecycle
  counters, clean failure/cancel cleanup and retry support. GPU/repacked
  host-slab binding is rejected explicitly; shared tensors are classified but
  not bindable; native slab bytes are separate from RAMforge budgets. See
  [`EXPERT_BOUNDARY.md`](EXPERT_BOUNDARY.md). Deterministic tests:
  `expert_boundary` (8), `expert_boundary_cancel` (1),
  `expert_boundary_ffi_safety` (1), and `public_api_contract` (5); full CPU
  verification result at this consolidation milestone: **455 passed, 0 failed,
  37 ignored** (including 8 deterministic `paged_kv` integration tests and the
  opt-in `paged_kv_real` test; R11.6 unit tests are in the library unit total).

## R11.7 native external paged-KV execution (2026-12-17)

- **Verdict:** complete for the validated CPU `llama`/`qwen2` scope; native CPU
  attention consumes external host paged KV blocks directly through a per-
  sequence block table. R11.6 copy bridge and R11.4 expert boundary preserved;
  GPU/device KV, quantized KV and general model families remain explicit
  non-claims.
- **Native changes:** tracked patch series (`patches/0001..0006` +
  `patches/native-manifest.json`, `scripts/native_patches.py`,
  `docs/NATIVE_BACKEND_MAINTENANCE.md`) replaces the monolith. R11.7 adds
  opt-in `llama_context_params.paged_kv`, metadata-only KV cache with no
  contiguous K/V allocation, block registry/sequence tables, direct external-
  block K/V store and paged attention custom CPU ops, busy/stale/COW/generation
  validation. Arithmetic reuses GGML CPU vector/softmax and flash/tinyBLAS-
  equivalent accumulation, giving bitwise parity on validated cases.
- **forgeCORE API:** `ContextOptions::paged_kv`; new `PagedKvHostBytes`,
  `PagedKvExecutionBlock`, `PagedKvExecutionState`, `PagedKvSequenceInfo`;
  `Context::{paged_kv_enabled, paged_kv_configure, paged_kv_register_blocks,
  paged_kv_unregister_block, paged_kv_set_sequence, paged_kv_remove_sequence,
  paged_kv_sequence_info, paged_kv_copy_block, paged_kv_execution_state}` and
  `PagedKvError::NativeStatus`; `PagedKvCapabilities` now truthfully reports
  native external paged attention; R11.6 `export_paged_kv`/`import_paged_kv`/
  `observe_paged_kv` remain.
- **Gating/lifecycle:** configure/register/set/remove/unregister reject while
  native execution is in flight (`Inflight`/`BUSY`); unregister rejects while
  blocks are referenced; double release/missing blocks reject; shared/immutable
  block writes fail before mutation (explicit COW); missing table/capacity
  failures leave the context recoverable after rebinding.
- **Validation:** `paged_kv_execution` (9 deterministic tests) covers F32/F16/
  BF16 with flash enabled/disabled, block boundaries/partial blocks, multi-
  sequence tables, copy_seq shared prefix + COW + immutable prefix/rejection,
  truncation/table updates/stale generations, failure recovery, block lifecycle,
  counter/external-byte writes, table-order consumption and unsupported configs;
  R11.6 `paged_kv` (8 tests) and R11.4 expert tests remain green. Local
  Qwen2.5-1.5B-Instruct Q4_0 CPU validation (`paged_kv_native_real`) matched
  contiguous prompt/next logits with max abs diff `0.000000000` for flash-f16,
  flash-f32, noflash-f16 and noflash-f32. Evidence:
  `docs/evidence/R11_7_PAGED_KV/{real_qwen25_1_5b_native_paged.json,
  paged_kv_native_benchmark.json}`. Fresh native build and manifest series
  verification are documented in `docs/NATIVE_BACKEND_MAINTENANCE.md` and
  `docs/VERIFICATION.md`.

## R11.9 complete CPU unified streaming execution (2026-12-17)

- **Verdict:** CPU execution foundation complete for the validated scope.
  Deterministic `tiny-qwen2moe.gguf` exercises dense external `MUL_MAT`,
  dynamic external routed-expert `MUL_MAT_ID` and external paged-KV native
  attention simultaneously in one model/context/session; all seven resource
  combinations pass parity, native-consumption, zero-copy and cleanup checks.
  Real dense+dynamic-experts is validated on DeepSeek-Coder-V2-Lite; real
  dense+paged remains validated on Qwen2.5-1.5B. Real all-three remains
  blocked by the local model set (only local MoE is MLA `deepseek2`, rejected
  by validated paged-KV scope; no download allowed). No GPU/CUDA work started.
- **Native changes:** patch 0008 (`patches/0008-paged-kv-qwen2moe.patch`) adds
  `LLM_ARCH_QWEN2MOE` to the paged-KV architecture gate in
  `llama_model::create_memory` and `llama_kv_cache` while retaining all
  standard-attention/homogeneity/CPU/format rejections; manifest now tracks 8
  ordered patches / 24 changed files with clean-replay verification. R11.8
  patch 0007 remains unchanged.
- **Fixture/API:** new deterministic `tiny-qwen2moe.gguf` (Qwen2MoE, 2 layers,
  4 routed experts / 2 used, shared expert) generated by
  `scripts/make-tiny-gguf.py --qwen2moe`; no public API break (streaming
  contract version 1 and R11.4/R11.6/R11.7/R11.8 APIs preserved).
- **Validation:** `r11_9_cpu_completion` (14 tests) covers all seven
  combinations (prompt + two autoregressive steps), all-three F32/no-flash,
  F16/flash and BF16/no-flash parity, independent dense/expert/KV zeroing
  (diffs `0.011239100` / `0.000008058` / `0.020414352`), atomic replacement,
  ID reuse/stale generations, shared model resources across contexts,
  in-flight busy rejection/concurrent reads, context shutdown with bound/paged
  state, release/error callback cleanup/retry, repeated all-three sessions and
  deadlock/leak cleanup. `r11_9_native_cancel` covers raw native cancellation
  after demand binding with `Cancelled` release and retry. Real DeepSeek test
  (`streaming_expert_native_real::real_moe_model_dense_and_expert_streaming_matches_baseline`)
  matched baseline logits `0.000000000`, dense consume 2, expert consume 1290,
  52 windows, copied bytes 0; dense/expert zero diffs `1.831229687` /
  `15.349809647`.
- **Benchmark:** `streaming_native_bench` now includes all-three Qwen2MoE
  decode-next vs contiguous baseline, observation-query loop, replacement
  bind and lifecycle metrics; JSON under
  `docs/evidence/R11_9_CPU_COMPLETION/streaming_native_benchmark.json`.
- **Evidence/docs:** `docs/R11_9_CPU_COMPLETION.md`,
  `docs/EXPERT_PLACEMENT.md`, updated streaming/paged/expert/API/integration/
  verification/native-maintenance/roadmap docs, and
  `docs/evidence/R11_9_CPU_COMPLETION/{streaming_native_benchmark.json,
  real_deepseek_coder_v2_lite_dense_experts.json}`.

## R11.8 unified native streaming execution (2026-12-17)

- **Verdict:** complete for the validated CPU scope. One unified external
  resource lifecycle, generation/busy gate and observation surface now covers
  dynamic routed-expert buffers, dense host weight buffers and R11.7 paged KV
  blocks. GPU/VRAM/device streaming, asynchronous completion tokens, device KV
  tiers and hidden copies remain explicit non-claims. R11.4 expert boundary,
  R11.6 copy bridge and R11.7 native paged execution are preserved.
- **Native changes (patch 0007):** model-scoped external resource registry
  (`stream_resources`, dense tensor and `(tensor, expert)` binding maps,
  binding generations, retired consume totals); native C ABI
  `llama_streaming_contract_version() == 1` with resource desc/ref/bind/
  observation/state structs and context register/unregister/bind/unbind/query
  functions; CPU `MUL_MAT` reads the external dense pointer from the model
  tensor's `expert_data[0]` override (generic/llamafile/IQP paths) and counts
  actual consumption; expert `MUL_MAT_ID` uses bound external slots; paged-KV
  cache adds per-block atomic read/write counters. Dense layout validation is
  limited to CPU, host-backed, contiguous, unrepacked, rank-2
  `blk.N.*.weight`/`output.weight` matrices (token embeddings and 1-D tensors
  reject explicitly). Mutations enforce quiescence/exclusive gate, except
  callback-scoped expert mutations for the sole active and in-flight context;
  stale/duplicate/size/alignment/busy/not-bound/conflict errors reject
  atomically and bind map updates are allocation-exception safe.
- **forgeCORE API (contract version 1):** new `forge_core::streaming` module
  and root exports: `StreamingError`, 64-byte-aligned `StreamingHostBuffer`
  (model-owned store, context-drop safe), `StreamingResourceKind`,
  `StreamingPlacement`, `StreamingResourceObservation`, `StreamingBindOutcome`,
  `StreamingExecutionState`, `StreamingExpertHandler`, callback-scoped
  `StreamingExecution`, and `Context::{streaming_register_resource,
  streaming_register_dense_buffer, streaming_register_expert_buffer,
  streaming_bind_resource, streaming_bind_dense_buffer,
  streaming_bind_expert_resource, streaming_unbind_resource,
  streaming_unregister_resource, streaming_resources, streaming_state,
  streaming_resource_bytes, set_streaming_expert_demand_handler,
  clear_streaming_expert_demand_handler}`. The Rust callback trampoline rolls
  back resources registered during failed/panicked demand and guarantees
  cleanup of window resources after release (completed/cancelled/error/panic);
  classic `ExpertDemandHandler` remains mutually exclusive and compatible.
- **Validation:** `streaming_execution` (10 deterministic tests) covers dense
  layer-matrix external parity/consumption/zeroed-corruption/replacement and
  context-drop lifetime; dynamic expert callback consumption/parity/corruption/
  replacement/auto-cleanup; partial demand failure and panic rollback; combined
  expert+dense and dense+paged execution; generation/stale/busy/duplicate/
  validation errors; host-buffer alignment/clone. `public_api_contract`
  exercises streaming exports/version/buffer validation. All R11.4 expert,
  R11.6 copy-bridge and R11.7 paged tests remain green.
- **Real-model evidence:** local Qwen2.5-1.5B-Instruct Q4_0 dense external
  layer matrix (`blk.0.attn_q.weight`, Q4_0) matched contiguous baseline
  prompt/next logits `0.0`; zeroing external bytes changed logits by
  `2.740715981`; combined dense external + external paged KV across
  flash/no-flash × F16/F32 matched baseline with diff `0.000000000` in all
  four cases and positive dense/KV counters. Local DeepSeek-Coder-V2-Lite
  Q4_K_M dynamic expert streaming matched baseline prompt/next logits `0.0`
  across 26 MoE layers/52 windows with 1290 native expert consumptions and zero
  copied bytes; zeroing first MoE layer external slices changed logits by
  `15.349809647`. Deterministic JSON benchmark covers dense/expert/paged/
  combined/lifecycle.
- **Evidence:**
  `docs/evidence/R11_8_STREAMING_EXECUTION/{streaming_native_benchmark.json,
  real_qwen25_1_5b_dense_paged.json,
  real_deepseek_coder_v2_lite_dynamic_experts.json}`; R11.7 paged evidence
  remains under `docs/evidence/R11_7_PAGED_KV/`.
- **Honest limit:** no single available validated model supports all three
  categories at once (native paged-KV execution is limited to dense
  `llama`/`qwen2` models while native expert demand is MoE); expert+dense and
  dense+paged combinations are validated separately and deterministically
  combined where applicable. See [`STREAMING_EXECUTION.md`](STREAMING_EXECUTION.md)
  and [`RAMFORGE_STREAMING_EXECUTION_CONTRACT.md`](RAMFORGE_STREAMING_EXECUTION_CONTRACT.md).

## R11.6 native paged-KV boundary (2026-12-16)

- **Verdict:** partially complete / native PagedAttention blocked on pinned
  backend. The pinned llama.cpp cache owns contiguous internal K/V tensors and
  exposes no external block-storage or block-table attention C API; no native
  source or protected patch change was made.
- **Delivered:** `forge_core::paged_kv` provider-neutral descriptors
  (`PagedKvFormat`, `PagedKvLayout`, `PagedKvBlockId`, `PagedKvBlockTable`,
  `PagedKvBlockMut/Ref`, `PagedKvError`, capabilities/observation/report types)
  and `Context::{paged_kv_capabilities, export_paged_kv, import_paged_kv,
  observe_paged_kv}`: an explicit synchronous host copy/repack bridge between
  native sequence KV state and caller-owned host paged blocks using public
  `llama_state_seq_*` APIs. Supported subset: standard single-attention cache,
  F32/F16/BF16 equal K/V, explicit flash-attention Enabled/Disabled, contiguous
  positions from zero, empty destination for import; hybrid/recurrent/iswa/
  DSV4/MLA/PLE/MROPE and quantized/device KV reject explicitly.
- **Safety:** blocks are borrowed only for one synchronous call and never
  retained by native code; stale generations, context/sequence mismatch,
  duplicate/missing/wrong-size blocks, immutable/shared COW rejects, and
  destination-not-empty rejects happen before writes or native mutation;
  context remains usable after native capacity failure. `observe_paged_kv`
  reports zero retained external blocks and no native paged attention.
- **Validation:** 8 deterministic `paged_kv` integration tests + unit tests
  cover F16 flash-enabled and F32 flash-disabled transposed-V roundtrips,
  truncate/re-append, COW, shared immutable prefix restore, validation/
  no-partial-write, import rejection, empty roundtrip and capacity-failure
  recovery. Opt-in real Qwen2.5-1.5B Q4_0
  validation matched contiguous next-token logits with max abs diff `0.0` for
  both flash-enabled F16 and flash-disabled F32. Benchmark JSON and real
  evidence are under `docs/evidence/R11_6_PAGED_KV/`; see
  [`PAGED_KV.md`](PAGED_KV.md) for the complete contract, native blocker audit
  and required future native extension.

## Historical validation snapshot (2026-10-24)

> **Historical snapshot note (2026-12-16):** At the time below, fixtures were
> generated into `/tmp` and were not committed. The repository now contains
> committed deterministic fixtures (see `docs/VERIFICATION.md` and
> `docs/LICENSING.md`) and the current test baseline is recorded in
> `README.md`; the counts/commands below remain as the dated evidence record.

Native tree: workspace `native/` at the pinned v0.5.0 commit. Fixtures were
generated with `scripts/make-tiny-gguf.py` into `/tmp` (default, `--tok`,
`--bpe`, `--dsv4`); no fixture was stored in the repository at that time.

```sh
export FORGE_LLAMA_DIR="$PWD/../native"
export FORGE_TEST_MODEL=/tmp/forge-native-models/tiny-llama.gguf
export FORGE_TEST_MODEL_TOK=/tmp/forge-native-models/tiny-tok.gguf
export FORGE_TEST_MODEL_BPE=/tmp/forge-native-models/tiny-bpe.gguf
export FORGE_TEST_MODEL_DSV4=/tmp/forge-native-models/tiny-dsv4.gguf
cargo fmt --all -- --check
cargo check --workspace --locked
cargo test --workspace --locked            # 370 tests with all four fixtures
cargo clippy --workspace --all-targets --locked -- -D warnings
```

The fixtures were not committed at the time of this snapshot. They were
generated with:

```sh
PYTHONPATH=/tmp/forge-audit-py python3 scripts/make-tiny-gguf.py /tmp/forge-native-models/tiny-llama.gguf
PYTHONPATH=/tmp/forge-audit-py python3 scripts/make-tiny-gguf.py --tok /tmp/forge-native-models/tiny-tok.gguf
PYTHONPATH=/tmp/forge-audit-py python3 scripts/make-tiny-gguf.py --bpe /tmp/forge-native-models/tiny-bpe.gguf
PYTHONPATH=/tmp/forge-audit-py python3 scripts/make-tiny-gguf.py --dsv4 /tmp/forge-native-models/tiny-dsv4.gguf
```

`/tmp/forge-audit-py` is a throwaway `pip --target` directory containing
`gguf` and `numpy`; it is not a system installation and is not required to
build or test forgeCORE without fixtures.

Results:

- `cargo fmt --all -- --check`: passed.
- `cargo check --workspace --locked`: passed.
- `cargo test --workspace --locked` with all four fixtures: **370 passed, 0
  failed, 0 ignored, and no `SKIP` lines** (run before the GPT-NeoX test was
  added). Without any fixture environment in the current tree, 370 tests still
  pass, fixture-gated tests report `SKIP`, and the new GPT-NeoX test is the one
  ignored test unless `FORGE_GPTNEOX_MODEL` is set. They must not be counted as
  executed coverage when skipped.
- `cargo clippy --workspace --all-targets --locked -- -D warnings`: passed.

### Mapping residency evidence (2026-10-25)

The native tree is the pinned v0.5.0 checkout plus the documented ordered
patch series in `patches/` (`patches/native-manifest.json`);
`setup-native.sh` applies the series idempotently and verifies the upstream
SHA and manifest hashes first. The series adds
`MmapNoPrefetch` and `llama_model_release_pages`; `llama_model_params` layout
and default `Auto`/`Mmap` behavior are unchanged.

Current standard run: **383 passed, 0 failed, 3 ignored** (GPT-NeoX execution
and the opt-in prefetch/anonymous mapping tests). With `FORGE_TEST_MODEL`
pointing at the tiny fixture, `all_load_modes_load_cpu_fixture` covers
`MmapNoPrefetch`, and `mapping_release` verifies two loaded models:

```text
A 8192->0, B 8192->8192
```

Model A's mapping pages were released; model B's remained resident; a decode
against A after release succeeded. `mapping_ranges` verifies exact tensor
metadata and conservative shared-page handling. With the real Pythia fixture,
the largest file-backed tensor reported:

```text
released_bytes=27,365,376 skipped_shared_bytes=4,096 selected_tensors=1
```

A decode after repeated tensor release succeeded. The opt-in Qwen2.5-1.5B
Q4_0 repack check reported `file_backed=143 anonymous=196`, confirming that
repacked tensors are not misclassified as file-backed. The opt-in disk-backed
prefetch check:

```sh
FORGE_PREFETCH_MODEL=/home/neon/Documents/CODE LOCAL/forge/target/fixtures/pythia-70m.Q8_0.gguf \
  cargo test -p forge-core --test mapping_prefetch --locked -- --ignored --nocapture
```

reported: file `76,722,400 B`; default `Mmap` mapping RSS `74,952,704 B`;
`MmapNoPrefetch` mapping RSS `0 B`. This confirms the option skips
whole-file prefaulting; neither operation implements per-layer residency.

Graph trace and prefetch evidence (2026-10-25):

- Tiny fixture with `ContextTraceOptions { max_events: 4096 }`: 37 requested
  and 37 synchronized-completion events retained; node/op/dependency names
  populated; trace disabled returns no summary/events.
- `max_events=2`: 37 requested/37 completed, 72 events dropped, 2 retained.
- Real Pythia tensor prefetch: `27,369,472 B` requested; repeated prefetch
  succeeded; subsequent tensor release reported `released_bytes=27,365,376`,
  `skipped_shared_bytes=4,096`; decode succeeded.

The eval callback runs synchronously after scheduler backend synchronization
for observed node groups, but it is not proof that a weight can be released for
the next graph/token. Intra-decode eviction remains unsupported.

### GPT-NeoX/Pythia execution (2026-10-25)

The pinned llama.cpp revision already implements `gptneox`
(`native/src/src/models/gptneox.cpp`); no native upgrade or patch was needed.
The missing piece was RAMforge's legacy architecture allowlist, not ForgeCore.
RAMforge's explicit `--backend forgecore` path now exercises this architecture
through the ordinary safe API (`Model → Context → Batch → decode → Logits`).

New opt-in test:
`crates/forge-core/tests/gptneox_execution.rs`, gated by
`FORGE_GPTNEOX_MODEL`. It checks the model description contains `gptneox`,
layer/embedding counts are non-zero, the native tokenizer encodes the prompt,
logits are finite and non-constant, two independent greedy runs produce
identical ids, and the generated ids decode to text.

Fixture: `mradermacher/pythia-70m-deduped-GGUF`,
`pythia-70m-deduped.Q8_0.gguf`, 76,722,400 B, SHA-256
`94788a58bb81431b7058837ec2371c303edb20384b615f0afabfa81539294e0d`,
GGUF v3, 6 layers, 512 embedding, 8 heads, 2048 FFN, 16 rotary dimensions,
parallel residual enabled.

```sh
export FORGE_LLAMA_DIR="$PWD/../native"
export LD_LIBRARY_PATH="$FORGE_LLAMA_DIR/build/bin"
export FORGE_GPTNEOX_MODEL=/path/to/pythia-70m.Q8_0.gguf
cargo test -p forge-core --test gptneox_execution --locked -- --ignored --nocapture
```

Observed: prompt `The capital of France is` encoded as five ids
`[510, 5347, 273, 6181, 310]` (`adds_bos=false`), first four greedy ids
`[253, 5347, 273, 253]`, decoding to ` the capital of`. A native llama.cpp probe
with the same ids produces the same greedy prefix, and RAMforge
`--backend forgecore` outputs ` the capital of the French Empire.` for 8
tokens.

Independent graph check: a NumPy GPT-NeoX forward pass over the same GGUF
(dequantized Q8_0 weights, partial NeoX RoPE, parallel residual, GELU MLP)
reproduces the native final-token logits with top-1 id 253, 9/10 top-10
overlap, cosine similarity 1.000000046, and maximum absolute difference 0.929
on logits of magnitude ~1,579. The residual difference is consistent with
ggml's f16 GELU lookup and reduction order. This is not bit-exact parity.

ForgeCore itself does not enforce RAM budgets, and it exposes no per-layer
weight streaming. At this pin the default `Mmap` mode maps the model and
prefaults the whole mapping with `MAP_POPULATE`; the opt-in
`ModelLoadMode::MmapNoPrefetch` skips that prefault. RAMforge's separate
`--enforce-ram` cgroup v2 supervisor executed the 13,133,230,080 B
GPT-NeoX-20B fixture under an 8 GiB hard cap with `--no-prefetch`: 7.64 GiB of
the 12.23 GiB mapping resident, 7,979 limit events, no OOM kill, one greedy
token ` Paris` in 7.72 s (16.94 s with prefetch). That is OS demand paging
under a kernel cap, not forgeCORE-managed out-of-core streaming. The model
remains impractical as a throughput target; see the RAMforge README for the
enforced matrix and caveats.

## Downstream real-model smoke evidence (2026-10-25)

RAMforge exercised this `forge-core` pin through its explicit
`--backend forgecore` path on real GGUFs. Each run was a separate CPU process;
the large models were never loaded together. Evidence:
`/tmp/ramforge-real-model-smoke/20261025-002055`.

| Model | Backend | Budget | Exit | Wall | Max RSS | Managed peak |
|---|---|---:|---:|---:|---:|---:|
| SmolLM2-135M Q4_K_M | forgecore | 4G | 0 | 0.20 s | 370,388 KiB | not exposed |
| Qwen2.5-1.5B Q4_0 | forgecore | 4G | 0 | 1.31 s | 2,839,744 KiB | not exposed |
| Pythia-70M-deduped Q8_0 | forgecore | 8G | 0 | 0.14 s | 167,616 KiB | not exposed |
| Pythia-70M-deduped Q8_0 | forgecore | 4G | 0 | 0.13 s | 167,576 KiB | not exposed |
| Pythia-70M-deduped Q8_0 | forgecore | 1G | 0 | 0.13 s | 167,584 KiB | not exposed |
| Pythia-70M-deduped Q8_0 | forgecore | 100M | 0 | 0.13 s | 167,512 KiB | not exposed |
| Pythia-70M-deduped Q8_0 | legacy | 1G | 1 | 0.01 s | 23,664 KiB | not exposed |

The earlier GPT-NeoX runs generated byte-identical stdout at 8G, 4G, 1G, and
100M **without** RAMforge's `--enforce-ram` flag. That is expected because
ForgeCore's requested budget is diagnostic only and is **not enforced**; it is
budget-invariance, not out-of-core execution. The legacy row is RAMforge's
intended architecture rejection before weight loading, not a ForgeCore failure.
All cases reported `Swaps: 0`. RSS includes the loader, page-cache effects,
Rust heap, and native allocations; it is not model residency. The native build
is CPU-only, so none of these runs is GPU validation.

RAMforge's enforced matrix uses a cgroup v2 `memory.max` around the same
ForgeCore call. Qwen2.5-1.5B completed at 1G with 857.93 MiB of its 1,011.16 MiB
mapping resident, and at 512M/256M with 334.74/84.36 MiB resident. At 100M the
kernel OOM-killed the process group because the minimum anonymous working set
exceeded the cap. GPT-NeoX-20B completed at 8G with 7.65 GiB of its 12.23 GiB
mapping resident. This is OS reclaim of the file-backed mapping plus
`--no-repack`, not a forgeCORE allocation policy; the pinned loader still
prefaults the whole file.

RAMforge also validated Qwen2.5-7B Q4_K_M as a two-shard set at 4G through its
legacy backend (4 tokens, peak managed 4,285,007,616 B under 4 GiB, 24 cached
layers, 88 evictions). That evidence exercises RAMforge's split discovery and
virtual cross-shard reads, not a new ForgeCore capability; ForgeCore still
receives the primary shard path and the pinned native loader owns the rest.

Qwen2.5 and SmolLM2 above used a raw `Hello` prompt, so their text is not
quality evidence. The GPT-NeoX prompt/continuation evidence is recorded in the
dedicated section above. RAMforge's legacy backend separately produced a
correct chat-templated answer (`4`) for Qwen2.5-1.5B using the model's own
`tokenizer.chat_template`; that formatting and tokenizer work is RAMforge-side
and was not exercised through the ForgeCore backend. Model inputs were hashed
read-only in the RAMforge run inventory.

## Explicit limitations

- Historical pre-2026-11 snapshot: no GPU hardware was available and real
  device execution was unverified. Recorded CUDA/Vulkan validation is in the
  later sections above; those paths still require matching native builds and
  runtime libraries to reproduce.
- Async/multi-device scheduling graphs, events, explicit buffer-type selection,
  and `tensor_buft_overrides` are not implemented.
- KV allocated/resident bytes and per-layer K/V read-back are unavailable in
  the pinned native C API.
- forgeCORE has no per-layer execution scheduler or automatic eviction.
  libllama maps the model and, in the default `Mmap` mode, prefaults the whole
  mapping with `MAP_POPULATE`. The opt-in `MmapNoPrefetch` mode skips that
  prefault; model-scoped and tensor-scoped release exist on Linux, and tensor
  ranges are exact, but layer grouping and release timing are caller policy.
  Release skips pages shared with unselected tensors and cannot guarantee a
  lower load-time peak. A bounded cgroup and `use_extra_bufts=false` can make a
  large model fit under a hard cap (demonstrated downstream on GPT-NeoX-20B at
  8 GiB), but residency is still controlled by the OS, not by forgeCORE
  per-layer scheduling.
- The live BPE fixture covers a small ASCII vocabulary with the `default`
  GPT-2 pre-tokenizer. Byte-level BPE edge cases and other pre-tokenizer
  variants (for example llama3) remain unverified.
- The three pre-ggml pure-Rust integration tests are archived under
  `docs/archive/forge-core-legacy/tests/`; they are intentionally outside
  Cargo's test graph.
