# ForgeCore

Thin, high-performance Rust abstraction over upstream llama.cpp/ggml —
the middle of `RAMforge → forgeCORE → llama.cpp/ggml → hardware`.

## Ecosystem role

forgeCORE is the independent foundational native abstraction of the RAMforge ecosystem. Dependency direction is `RAMforge Studio → RAMforge → forgeCORE → llama.cpp/ggml → hardware`.

- **forgeCORE** (this repository) owns safe Rust abstractions over native FFI, model/context/batch/graph/device/buffer primitives, staging/transfer primitives and native capability facts. It does not depend on RAMforge or Studio.
- **RAMforge** (<https://github.com/NeonMC23/RAMforge>) is the main runtime product and consumes `forge-core` through its pinned Cargo dependency.
- **RAMforge Studio** (<https://github.com/NeonMC23/RAMforge-Studio>, renamed from `NeonMC23/forge`) is the future model-engineering environment; Studio orchestrates RAMforge and tools and does not access forgeCORE directly.

Ecosystem architecture and boundaries: <https://github.com/NeonMC23/RAMforge-Studio/blob/main/docs/ECOSYSTEM.md>.

ForgeCORE owns **no compute of its own**: it opens ggml backends,
manages tensors and graphs, loads `.gguf` models through libllama,
runs the minimal CPU inference path (`Model` → `Context` → `Batch` →
`decode` → `Logits` → `sample`), exposes the model's tokenizer,
binds model GPU-offload options (CPU by default, explicit errors,
never silent fallback), exposes context/batch controls (sizing,
threading, multi-sequence and embedding batches, pooling/attention
selection, embedding outputs), exposes native KV/state primitives
(sequence surgery, position shifts, byte-oriented state snapshots,
exact state sizes, KV cache dtypes), and keeps frozen scalar oracles
for cross-validation. All execution, quantization, and model loading
are upstream's job.

## Current state (updated 2027-01-01; FC-PAGED-KV-ARCHITECTURE-EXPANSION architecture findings and GPT-NeoX paged-KV validation, plus FC-REAL-MODEL-VALIDATION, FC-CONTEXT-RETIREMENT, FC-SESSION-RETIREMENT, FC-TRANSFER-RETIREMENT, FC-TRANSFER-CANCELLATION, FC-TRANSFER-LIFECYCLE and full FC-PAGED-KV validation on CPU/CUDA/RTX 3050; N2.2/N2.3 baseline preserved with additive native patches 0017-0019)

### Paged-KV architecture expansion, NemoChonk findings and GPT-NeoX validation (2027-01-01; FC-PAGED-KV-ARCHITECTURE-EXPANSION validated)

`FC-PAGED-KV-ARCHITECTURE-EXPANSION` (forgeCORE issue #36; public baseline `d977471`) added GPT-NeoX as a verified standard-attention paged-KV architecture and documented why NemoChonk cannot use model-level paged-KV. NemoChonk's actual 40-layer artifact is heterogeneous: 32 recurrent SSM/Gated-DeltaNet layers (`attention.head_count_kv=0`) and 8 attention layers (3/7/12/17/22/27/32/36; 16 heads/1 KV head/head dim 256), no RoPE, plus a separate K-only sparse indexer cache (4 heads, key length 128, top-k 2048) composed by `llama_memory_hybrid_idx` (recurrent state + attention KV + indexer KV). Native model-level paged-KV is a single homogeneous `llama_kv_cache` and `model.n_head_kv()` returns 0 for NemoChonk, so it rejects fail-closed (`paged KV execution is not supported for architecture nemochonk`); a diagnostic gate bypass also rejects `separate indexer/sparse-attention caches`. The next viable path is the existing non-paged hybrid contiguous memory with CPU/CUDA placement and MoE cache; model-level external paged-KV for NemoChonk would require a separate hybrid paged-memory/indexer contract and kernels. Additive native patch `0018` centralizes `llama_arch_supports_paged_kv` (`llama`/`qwen2`/`qwen2moe`/`gptneox`) and explicit nextn/MTP/indexer rejections. Additive patch `0019` matches baseline flash numerical accumulation (F16/F32 vector FMA V accumulation and FMA-contracted softmax sum update) after real GPT-NeoX-20B exposed ~0.63 flash logits divergence; real GPT-NeoX-20B CPU paged-KV now matches `0.000000000` across flash/no-flash F16/F32, and Qwen2.5 remains exact. New deterministic `tiny-gptneox.gguf` (2 layers, fused QKV, partial RoPE 4/8, parallel residual) validates CPU F32/F16/BF16 flash/no-flash parity (`paged_kv_execution` **12/0**) and RTX 3050 model-level CUDA paged-KV (`cuda_paged_kv_real` **7/0** including tiny GPT-NeoX, tiny Qwen2MoE and real Qwen2.5). CPU/CUDA-linked workspace **623/0/105** top-level each across 62 summaries (all numbered blocks 640/0/105); `cuda_paged_kv_ownership_real` **10/0**; `scripts/verify.sh --cuda` exit 0; native provenance upstream `b13531` unchanged with **19 ordered patches / 30 changed files** (manifest `5db2fecc...`); rustfmt/docs/fixtures/native-pin/hash/diff pass; standard Clippy has the same pre-existing warnings and strict `-D warnings` remains blocked on the same 7 pre-existing library diagnostics. No new public Rust API/C ABI/contract-version/exhaustive-enum change, no model-name branch, no RAMforge/Studio edit; full NemoChonk/DeepSeek/GPT-NeoX-20B GPU residency is blocked by 4 GiB VRAM and end-to-end generation/quality/performance/manual validation is **NOT TESTED**. See [`docs/evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md`](docs/evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md).

### Actual GGUF, NemoChonk, control and GPU paged-KV validation (2026-12-31; FC-REAL-MODEL-VALIDATION validated)

`FC-REAL-MODEL-VALIDATION` (forgeCORE issue #35; public baseline `2be18b3`) exercised actual artifacts through public forgeCORE surfaces: NemoChonk Nano 95B-A7B two-shard GGUF (1,048 tensors; MXFP4 expert tensors), DeepSeek-Coder-V2-Lite control (377 tensors; Q5_0 expert tensors) and Qwen2.5-1.5B standard-attention positive control. Two generic defects were fixed: `gguf::inspect` initially rejected the real NemoChonk/DeepSeek artifacts on MXFP4/Q5_0; `b8a0774` maps existing `Q5_0` in `QuantFormat::from_dtype` and adds additive `TensorDescriptor::storage_geometry()` with checked MXFP4 32/17 geometry without extending the exhaustive `QuantFormat` enum. Real Qwen2.5 CPU paged-KV parity failed on current `b13531` (flash/F16 logits diverged ≈0.52); additive native patch `0017` (`35498cc`) aligns paged CPU attention arithmetic with current baseline kernels (F32 Q/softmax, mixed F16×F32/BF16×BF16 dots, graph-equivalent F32→F16 flash cast, F32 flash V accumulation), giving exact `0.000000000` parity and passing RTX 3050 real-model CUDA paged-KV (`cuda_paged_kv_real` 6/0). NemoChonk loads/decodes on CPU (bounded finite argmax 1035), runs external MXFP4 dense/expert streaming `2/0`, supports a bounded one-layer RTX 3050 `CUDA0` offload (`855,650,432` B) with finite decode, and rejects model-level paged-KV fail-closed (as does DeepSeek); full NemoChonk/DeepSeek GPU/paged execution is blocked by 4 GiB VRAM/architecture scope. CPU/CUDA-linked workspace **622/0/104** each top-level; `cuda_paged_kv_ownership_real` 10/0; `verify.sh --cuda` exit 0; native provenance upstream `b13531` unchanged with **17 ordered patches / 30 changed files** (manifest `3fb01a72...`); rustfmt/docs/fixtures/native-pin/hash/check/fixtures pass; standard Clippy has same pre-existing warnings and strict `-D warnings` remains blocked on the same 7 pre-existing library diagnostics. No model-name/target branch, C ABI/layout/contract-version change or RAMforge/Studio edit; end-to-end generation/quality/performance/manual validation **NOT TESTED**. See [`docs/evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md`](docs/evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md).

### Context paged-copy ownership and teardown safety (2026-12-31; FC-CONTEXT-RETIREMENT validated)

`FC-CONTEXT-RETIREMENT` (forgeCORE issue #33; public baseline `88aae6e`) investigated Context-created model-level paged-KV copies and established that the existing caller-owned contract is safe; no Context tracker, retirement registry or shutdown API was added. `Context::gpu_paged_kv_copy_block` remains intentionally caller-owned (`retirement: None`) and retains its own R12 transfers/fence, operation/read/write leases over registered-view payloads and runtime keepalive, and pre-image scratch leases. `Context::drop` returns no success status and only tears down Context-local llama/store references; it cannot destroy resources retained by an unresolved operation. Owner-thread tests verify Context teardown while a retired copy is pending, drain before/after Context teardown and queue-before-Context destruction ordering, with registered view counts retained until the correct release point. **CPU and CUDA-linked workspace 619/0/100 each; RTX 3050 targeted suites 62/0; ignored transfer lib tests 3/0; `scripts/verify.sh --cuda` exit 0**; standard Clippy passes with the same 7 pre-existing library warning lines, strict `-D warnings` remains blocked by those pre-existing diagnostics; external-model Qwen2.5 test filtered (`FORGE_PAGED_KV_MODEL` unset); caller-owned base `GpuBuffer` owners must outlive operation/queue terminal disposition, no automatic drain is added and manual/performance validation **NOT TESTED**. See [`docs/evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md`](docs/evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md).

### Session retirement coordination and shutdown gating (2026-12-31; FC-SESSION-RETIREMENT validated)

`FC-SESSION-RETIREMENT` (forgeCORE issue #32; public baseline `5b480d2`) closes the gap where sessions could report `Ok` shutdown while handles retired through an external owner-thread queue still retained session resources. `GPU_SESSION_RETIREMENT_CONTRACT_VERSION = 1` adds `GpuSessionRetirementObservation` and `retirement_observation()` / retryable `try_shutdown(&mut self)` on `GpuDenseStreaming`, `GpuExpertStreaming` and `GpuPagedKv`. Handles created by those sessions carry an internal owner-thread tracker association; retiring them through any `GpuOwnerRetirementQueue` updates the session tracker (`pending`, `completed_and_released`, `failed_rolled_back_and_released`, `failed_retained`). Pending associated retirement makes `try_shutdown`/`shutdown` return `Busy`; failed-retained retirement returns `DeviceUnavailable`; rolled-back/completed terminal retirement is clear. `try_shutdown` leaves the session intact on refusal for repeated attempts; consuming `shutdown(self)` delegates through the same gate but consumes on refusal. `safety_observation().can_shutdown` is false while associated retirement is blocked. Queue and session lifetimes remain independent; wrong-thread access/Drop fails closed; no session-owned queue, background worker or unsafe `Send`/`Sync` is added; sessions with no retired handles are unchanged. **CPU and CUDA-linked workspace 618/0/97 each; RTX 3050 targeted suites 59/0; ignored transfer lib tests 3/0; `scripts/verify.sh --cuda` exit 0**; standard Clippy passes with the same 7 pre-existing library warning lines, strict `-D warnings` remains blocked by those pre-existing diagnostics; external-model Qwen2.5 test filtered (`FORGE_PAGED_KV_MODEL` unset); owner-thread queue drain remains mandatory, consuming shutdown cannot retry, and manual/performance validation **NOT TESTED**. See [`docs/evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md`](docs/evidence/FC_SESSION_RETIREMENT_2026-12-31/README.md).

### Owner-thread retirement for non-Send ggml handles (2026-12-31; FC-TRANSFER-RETIREMENT validated)

`FC-TRANSFER-RETIREMENT` (forgeCORE issue #31; public baseline `31ea65f`) keeps `GpuAsyncOperation`, `GpuAsyncTensor` and `GpuPagedKvCopyOperation` non-`Send`/owner-thread bound and adds additive `GPU_OWNER_RETIREMENT_CONTRACT_VERSION = 1` with `!Send + !Sync` `GpuOwnerRetirementQueue`, `GpuOwnerRetirementOutcome` and `GpuOwnerRetirementObservation`. `retire_async_operation`, `retire_async_tensor` and `retire_paged_kv_copy` poll completion once without blocking and retain the handle (completion fence, leases, tensors/pre-images and backing memory) while pending. A later owner-thread `drain()` polls again, releases completed/rolled-back work, or disposes failed-retained work through existing fail-closed `Drop`; `try_shutdown()` refuses `Busy` while pending and `DeviceUnavailable` after retained failure. Wrong-thread access and Drop fail closed without touching non-`Send` handles; queue Drop on the owner thread preserves existing blocking/fail-closed handle `Drop`. No unsafe `Send`/`Sync`, background ownership of ggml handles, in-flight CUDA interruption, public signature/C layout/contract-version or native patch/pin change was introduced. **CPU and CUDA-linked workspace 614/0/96 each; RTX 3050 targeted suites 58/0; ignored transfer lib tests 3/0; `scripts/verify.sh --cuda` exit 0**; standard Clippy passes with the same 7 pre-existing library warning lines, strict `-D warnings` remains blocked by those pre-existing diagnostics; external-model Qwen2.5 test filtered (`FORGE_PAGED_KV_MODEL` unset); owner-thread drain is mandatory and destroying the queue before completion is not nonblocking (session shutdown coordination was subsequently added by FC-SESSION-RETIREMENT above); manual/performance validation **NOT TESTED**. See [`docs/evidence/FC_TRANSFER_RETIREMENT_2026-12-31/README.md`](docs/evidence/FC_TRANSFER_RETIREMENT_2026-12-31/README.md).

### Cancellation and abandonment contract (2026-12-31; FC-TRANSFER-CANCELLATION validated)

`FC-TRANSFER-CANCELLATION` (forgeCORE issue #30; public baseline `7ae55d96`) adds additive `GPU_CANCELLATION_CONTRACT_VERSION = 1` with `GpuCancellationOutcome`, shareable `GpuCancellationRequest` pre-submission token and `GpuCancellableSubmission<T>`. `GpuRuntime::{submit_transfer_cancellable, submit_expert_transfer_cancellable}` accept pre-submission cancellation atomically: generic cancellation creates no native operation, while expert-transfer cancellation releases temporary endpoint reservations and stream with zero job/accounting residue. `request_cancel()` across `GpuTransfer`, `GpuExpertTransferJob`, `GpuAsyncOperation`/`GpuAsyncTensor` and `GpuPagedKvCopyOperation` (new paged-copy cancellation) polls completion/failure before classification, reports `CompletedBeforeCancellation` for already-finished work and never claims interruption of pending CUDA work; legacy `cancel()` shapes remain. `GpuTransfer::abandon` and `GpuExpertTransferJob::abandon` detach pending callers to provider-owned background observers that retain endpoint reservations/handles/memory until completion or fail-closed failure. Deferred-release `wait_timeout` now rejects overflowing durations. **CPU and CUDA-linked workspace 604/0/93 each; RTX 3050 targeted suites 56/0; ignored transfer lib tests 3/0; `scripts/verify.sh --cuda` exit 0**; standard Clippy passes with the same 7 pre-existing library warning lines, strict `-D warnings` remains blocked by the same 7 pre-existing diagnostics; external-model Qwen2.5 test filtered (`FORGE_PAGED_KV_MODEL` unset), manual/performance validation **NOT TESTED**; in-flight CUDA interruption remains unsupported, and background nonblocking abandonment of non-Send ggml lease/tensor handles remains unsupported (owner-thread retirement added by FC-TRANSFER-RETIREMENT above). No existing public signature, C layout, contract version 1 or native patch/pin changed. See [`docs/evidence/FC_TRANSFER_CANCELLATION_2026-12-31/README.md`](docs/evidence/FC_TRANSFER_CANCELLATION_2026-12-31/README.md).

### Transfer lifecycle endpoint reservation and timeout hardening (2026-12-31; FC-TRANSFER-LIFECYCLE validated)

`FC-TRANSFER-LIFECYCLE` (forgeCORE issue #29; public baseline `f329a441`) closes a concrete concurrent-submission gap found after the validated FC-PAGED-KV campaign: expert-transfer preflight and native retention were separate, native `fgpu_buffer_retain` did not atomically reject an already-retained/reserved endpoint, and job retention was not durable against caller-handle drop. Native endpoint reservation is now atomic and exclusive, survives caller drop via separate retained-handle release accounting, and blocks generic transfer submission, bindings, leases, views and host read/write with `Busy`. Event, generic-transfer, paged-copy and async-operation `wait_timeout` helpers now reject overflowing deadlines with `InvalidArgument` instead of panicking. No public Rust API/contract version/C struct layout or upstream native patch/pin changed; additive internal `forge-staging` C symbols are limited to `fgpu_buffer_release_retained` and `fgpu_transfer_submit_reserved`. **CPU and CUDA-linked workspace tests 593/0/91 each; targeted RTX 3050 suites 54/0; transfer lib ignored tests 3/0; `scripts/verify.sh --cuda` exit 0**; standard Clippy passes with pre-existing warning lines, strict `-D warnings` remains blocked by the same 7 pre-existing library diagnostics; external-model Qwen2.5 test filtered (`FORGE_PAGED_KV_MODEL` unset) and manual/performance validation **NOT TESTED**. See [`docs/evidence/FC_TRANSFER_LIFECYCLE_2026-12-31/README.md`](docs/evidence/FC_TRANSFER_LIFECYCLE_2026-12-31/README.md). The dated FC-PAGED-KV validation record below remains historical evidence for its baseline.

### Full FC-PAGED-KV validation (2026-12-31; CPU/CUDA/RTX 3050 validated)

The complete FC-PAGED-KV implementation series on public baseline `73d3bb1ed08b9d5b3987234b745d613476a53bd3` was validated in isolated worktree/native trees against unchanged upstream `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5` with all **16 patches / 30 changed files** (manifest `68576294...`). The fresh CPU and CUDA 13.5 native builds both passed `cargo check --workspace --all-targets` and workspace tests (**589 passed / 0 failed / 90 ignored** across 61 top-level test binaries each); `scripts/verify.sh --cuda` exited 0; and **53 targeted RTX 3050 hardware tests passed with 0 failed** across paged-KV ownership/real, expert streaming/demand/transfer, async, deferred-release, GPU foundation/backend, dense streaming and staging suites. The campaign corrected two genuine defects — CPU contexts on CUDA-enabled native builds misclassified as CUDA event-interop contexts (`6fe9a7d`) and native buffer `release_eligible` ignoring retained job handle references (`dc56d64`) — plus a racy expert-transfer accounting assertion (`2b8a296`). Standard Clippy is clean with pre-existing warning lines, but strict `-D warnings` remains blocked on 7 pre-existing library diagnostics; external-model `native_cuda_model_paged_kv_qwen25_real_prefill_decode_append` was not run because `FORGE_PAGED_KV_MODEL` was unset and no model was accessed. No API/ABI/contract-version/pin change and no RAMforge/Studio edit; manual validation **NOT TESTED**. See [`docs/evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](docs/evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md) (machine-readable results in [`validation-results.json`](docs/evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/validation-results.json)). The dated per-campaign sections below preserve publication-time wording; this validation supersedes their validation-deferred/source-only status for FC-PAGED-FORK-01/B1, B2, B3, D08, D09 and D10.


`N2.3-POST-MIGRATION-PROVIDER-ASSURANCE` (2026-12-22) audits the published N2.2 provider baseline `38ee3ed907a5759ebffd2df887df0c39eaf4b315` and folds three consequential internal fixes into the existing 14-patch / 30-file series **without changing any public Rust API, C ABI symbol, contract version or externally visible semantics**: (1) native patch 0006 paged multi-stream batch grouping uses target `split_equal` instead of `split_simple` (fixes a native assertion/SIGABRT on mixed multi-sequence paged batches; permanent CPU and RTX 3050 hardware regressions added); (2) target `deepseek41` now shares DSV4 strict per-sequence bound detection with `deepseek4`; (3) target `hy_v4_flash` caches the native effective unified mode when target forces unified KV for `n_seq_max > 1`. The manifest remains **14 patches / 30 changed files**, SHA-256 `65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c`. Validation: manifest `hash-check`/clean apply/byte-replay/`verify-native-pin.sh`; clean CPU build; workspace CPU **547 passed / 0 failed / 78 ignored** (69 test-result summaries; `paged_kv_execution` **10/10**); clean CUDA 13.5 build passes; RTX 3050 hardware suites **44/44 passed** (staging 11/11, gpu_foundation_cuda 7/7, CUDA native 26/26 including paged-KV mixed multi-sequence batch assertion with Qwen2.5 model-env test skipped); strict fmt/Clippy/rustdoc pass. RAMforge pin remains `55166f98327187c45be245c7b734e90555ab2192`; no RAMforge/Studio edits, no NemoChonk/real-model access/load or inference, no async pipeline; manual validation **NOT TESTED**. Evidence: [`docs/evidence/N23_PROVIDER_ASSURANCE_2026-12-22/`](docs/evidence/N23_PROVIDER_ASSURANCE_2026-12-22/README.md).

### Additive provider operation observation contract (2026-12-27; FC-N3.5-01, validation deferred)

`FC-N3.5-01` (forgeCORE issue #19) adds additive, non-exhaustive observation APIs without changing any existing signature, contract version 1 semantics, native patch or C ABI: `Context::decode_observed` / `synchronize_observed` return wrapper-clock timing, explicit `None` for unavailable phases, and an immediately captured `GpuContextSafetyObservation` (decode failures carry it atomically in `DecodeFailure`); `GpuRuntime::expert_transfer_lifetime_observation` and `GpuExpertTransferJob::phase_observation` add lifetime-vs-bounded-history wait/duration totals, explicit unavailable phase splits and explicit retained-failure recovery/cleanup status. Timing source is forgeCORE wrapper clock, not CUDA-event/kernel timing; existing `decode`/`synchronize`/transfer-stats paths are unchanged. **Compilation, tests, benchmarks, hardware checks and verification scripts were NOT EXECUTED for this campaign**; validation commands and risks are recorded in [`docs/evidence/FC_N3_5_PROVIDER_OPERATION_OBSERVATION_2026-12-27/README.md`](docs/evidence/FC_N3_5_PROVIDER_OPERATION_OBSERVATION_2026-12-27/README.md). Consumer integration is not claimed; manual validation **NOT TESTED**.

### Transactional paged-KV copy and COW destination bytes (2026-12-28; FC-PAGED-KV-D08, validated 2026-12-31)

> **Validation update (2026-12-31):** D08 destination-byte restore/fail-closed behavior was validated on RTX 3050 (`native_cuda_paged_kv_byte_transaction_restores_destinations` in `cuda_paged_kv_ownership_real` 6/0) with the full CPU/CUDA/GPU campaign; see [`FC_PAGED_KV_FULL_VALIDATION_2026-12-31`](docs/evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md). The publication-time text below is retained as history.

`FC-PAGED-KV-D08` (forgeCORE issue #24; public baseline `5dc46bf`) resolves the D08 destination-byte gap for provider paged-KV `copy_block` and `cow_prepare_write` (standalone and model-level). Additive `CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION = 1` and `GpuOperationSafetyState::FailedRolledBack` document a byte transaction over existing R12.0 device-to-device transfers (no native patch/ABI/pin change; series remains 16 patches / 30 files): all resources/leases are validated and acquired before writes; device-local pre-images of every destination K/V range are staged and proven before any destination write; commit copies run with dirty-range tracking; COW metadata commits only after all payload copies; failures proven quiescent restore only possibly-modified dirty ranges from pre-images and return the original error with unchanged bytes/metadata/refcounts/mirror; unproven quiescence or restoration fails closed with process quarantine/latch and retained resources. `host_staging_bytes` remains zero; runtime D2D accounting includes internal pre-image copies (2× payload on successful direct copy/single COW). **Compilation, native replay/build, ABI probes, tests, benchmarks, hardware checks, GPU workloads and verification scripts were NOT EXECUTED** per task constraint; new unit/contract/ignored RTX tests are unrun. See [`docs/PAGED_KV_COW_BYTE_TRANSACTIONS.md`](docs/PAGED_KV_COW_BYTE_TRANSACTIONS.md) and [`docs/evidence/FC_PAGED_KV_D08_2026-12-28/README.md`](docs/evidence/FC_PAGED_KV_D08_2026-12-28/README.md). Manual validation **NOT TESTED**; RAMforge adoption not claimed.

### B2 mirror-integrity compile correction (2026-12-31; FC-PAGED-KV-COMPILE-25, CPU validated)

`FC-PAGED-KV-COMPILE-25` (forgeCORE issue #25; baseline `5e80585`) corrects the five Rust compile diagnostics reported while RAMforge integrated the pinned provider: B2's borrowed operation label now passes through `map_paged_status(&str, i32)` instead of requiring `&'static str`, and the initial mirror count-mismatch checks snapshot observation fields before the mutable `record_mirror_issue` call. A follow-up commit fixes additional all-target test compile errors (crate-private staged expert-group `Debug` derives, corrected unbound/stale-generation test expectation and input, and two unit-returning `Context::synchronize` calls in an ignored ownership test). Exact detail strings, first-detail priority, `Inconsistent` verdicts, public APIs/contract versions, B1/B2/B3/D08 semantics, lease/generation/retention/quarantine rules, proven-rollback versus unproven-recovery distinctions, and native 16-patch/30-file provenance are preserved. **CPU validation executed:** workspace/all-target check exit 0; Clippy 0 errors/11 pre-existing warning lines; paged-KV unit tests 4/0, expert-group 14/0, paged-KV CPU contract 3/0, API contract 6/0, `forge-core --lib` 215/0/5, workspace 576/0/90 across 61 test binaries; native pin verification/rustfmt/diff/docs/fixtures exit 0. **GPU/CUDA hardware validation remains deferred / NOT TESTED.** See [`docs/evidence/FC_PAGED_KV_COMPILE_FIX_25_2026-12-31/README.md`](docs/evidence/FC_PAGED_KV_COMPILE_FIX_25_2026-12-31/README.md). RAMforge must separately adopt and validate the published revision before integrated main is claimed unblocked.

### Transactional paged-KV scratch resource management (2026-12-31; FC-PAGED-KV-D09, CPU/CUDA/RTX 3050 validated)

> **Validation update (2026-12-31):** D09 scratch pool/reuse/accounting and rollback cleanup passed CPU workspace and RTX 3050 paged-KV ownership/real suites (scratch assertions exercised in `cuda_paged_kv_ownership_real` 6/0); the GPU-deferred sentence below is superseded by [`FC_PAGED_KV_FULL_VALIDATION_2026-12-31`](docs/evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

`FC-PAGED-KV-D09` (forgeCORE issue #26; baseline `10ed781`) replaces D08's fresh per-transaction pre-image allocations with a bounded per-session generic scratch pool (`gpu/scratch.rs`, default 64 MiB / 32 idle buffers). Compatible device-local K/V buffers are reused through exclusive RAII leases, accounted as active/cached/peak bytes, overwritten fully during staging before a `staged` proof permits restoration, and returned to the cache only after proven completion or recovery; allocation failure/exhaustion returns before destination mutation and fail-closed forgotten preimages never recycle leases. Additive `CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION = 1`, non-exhaustive `GpuPagedKvScratchObservation`, read-only observation methods and cache-limit controls preserve existing public signatures/layouts, B1/B2/B3/D08 semantics, `FailedRolledBack` versus `FailedRetained`/`ProcessRestart` distinctions and native 16-patch/30-file provenance. **CPU check, Clippy, focused unit/contract tests, `forge-core --lib` 222/0/5 and workspace 583/0/90 passed** on a separated 16-patch CPU native tree; **CUDA/GPU hardware tests, failure injection, benchmarks and manual validation NOT EXECUTED / NOT TESTED**. See [`docs/PAGED_KV_TRANSACTIONAL_SCRATCH.md`](docs/PAGED_KV_TRANSACTIONAL_SCRATCH.md) and [`docs/evidence/FC_PAGED_KV_D09_2026-12-31/README.md`](docs/evidence/FC_PAGED_KV_D09_2026-12-31/README.md).

### Pressure-aware transaction scratch reclamation (2026-12-31; FC-PAGED-KV-D10, CPU/CUDA/RTX 3050 validated)

> **Validation update (2026-12-31):** D10 OOM-reclaim/single-retry unit/failure-injection tests passed in both CPU and CUDA-linked workspace runs, and paged-KV GPU suites passed; no real CUDA allocator-OOM pressure or performance claim is made. The source-only/unvalidated publication-time sentence below is superseded by [`FC_PAGED_KV_FULL_VALIDATION_2026-12-31`](docs/evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

`FC-PAGED-KV-D10` (forgeCORE issue #27; baseline `5a77040`) adds bounded OOM reclamation to D09's scratch pool: on typed `GpuError::OutOfMemory` only, idle cached buffers matching the requested device/placement are removed under the pool lock, dropped outside the lock and one allocation retry is attempted; non-OOM/device-state failures never retry, active/forgotten/quarantined/transaction-retained buffers are never reclaimed, and D08/D09 staging, lease and fail-closed guarantees remain unchanged. Additive `CUDA_PAGED_KV_PRESSURE_RECLAMATION_CONTRACT_VERSION = 1` and `GpuPagedKvScratchObservation` counters expose retry/reclamation/allocation-failure activity (`allocation_retries`, `allocation_retry_failures`, `pressure_reclaim_events`, `pressure_reclaimed_buffers`, `pressure_reclaimed_bytes`). **Compilation, tests, Clippy, benchmarks, ABI probes, native patch replay/build, verification scripts and GPU workloads were NOT EXECUTED** under explicit constraint; new unit/failure-injection tests are unexecuted and no measured VRAM/performance claim is made. See [`docs/PAGED_KV_PRESSURE_RECLAMATION.md`](docs/PAGED_KV_PRESSURE_RECLAMATION.md) and [`docs/evidence/FC_PAGED_KV_D10_2026-12-31/README.md`](docs/evidence/FC_PAGED_KV_D10_2026-12-31/README.md).

### Native expert group atomicity (2026-12-28; FC-PAGED-KV-B3, validated 2026-12-31)

> **Validation update (2026-12-31):** B3 native group atomicity passed unit/public/workspace tests and RTX 3050 `native_cuda_model_expert_group_atomicity` (`cuda_expert_streaming_real` 8/0), with all 16 patches replayed/built on exact `b13531`; see [`FC_PAGED_KV_FULL_VALIDATION_2026-12-31`](docs/evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

`FC-PAGED-KV-B3` (forgeCORE issue #23; public baseline `bf02e85`) addresses the B3 / `FC-STAB-D03` native group atomicity gap for model-level CUDA external-expert groups. Additive native patch `0016-expert-group-atomicity.patch` adds `llama_context_stream_bind_expert_group` and `llama_context_stream_unbind_expert_group`: one context execution gate and model binding mutex validate the complete tensor group (identity, generation, kind, tensor/expert ownership, duplicates, legacy conflicts, exact bound set for unbind), stage binding-map/slot-table state, and commit all-or-nothing with allocation/status failures leaving all native state unchanged and one binding-generation increment per group. Rust stages a side-effect-free `ExpertStore` group plan (`prepare_bind_expert_group_replacing`/`prepare_unbind_group`), invokes the single native transaction, then commits the prevalidated plan; native failure leaves both sides untouched with no per-resource rollback RPCs, while an unprovable post-native commit or native/Rust outcome mismatch quarantines fail-closed. Additive `NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION = 1`; existing public signatures, error prefixes, B1/B2 contracts and C layouts are preserved. Native series advances to **16 patches / 30 changed files** on unchanged upstream `b13531` (patch 0016 SHA-256 `3afbc3b6...`; manifest SHA-256 `68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`). **Compilation, native replay/build, ABI probes, tests, benchmarks, hardware checks, GPU workloads and verification scripts were NOT EXECUTED** per task constraint; new unit/contract/ignored RTX tests are unrun. See [`docs/NATIVE_EXPERT_GROUP_ATOMICITY.md`](docs/NATIVE_EXPERT_GROUP_ATOMICITY.md) and [`docs/evidence/FC_PAGED_KV_B3_2026-12-28/README.md`](docs/evidence/FC_PAGED_KV_B3_2026-12-28/README.md). Manual validation **NOT TESTED**; RAMforge adoption not claimed; D08 was open at that publication (subsequently implemented in source by FC-PAGED-KV-D08, validation deferred).

### Context memory mutation integrity for model-level GPU paged KV (2026-12-28; FC-PAGED-KV-B2, validated 2026-12-31)

> **Validation update (2026-12-31):** B2 mutation guards/coherence checks passed CPU/CUDA workspace tests and RTX 3050 `native_cuda_model_paged_kv_mutation_integrity_guards` (`cuda_paged_kv_ownership_real` 6/0); see [`FC_PAGED_KV_FULL_VALIDATION_2026-12-31`](docs/evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

`FC-PAGED-KV-B2` (forgeCORE issue #22; public baseline `5cf1304`) closes the B2 mutation-integrity gap. Additive `PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION = 1` adds `MemoryMutationPolicy`, `MemoryMutationIntegrityObservation`, `Context::memory_mutation_integrity()`, `Memory::{mutation_policy, mutation_integrity, try_clear}`, `GpuPagedKvMirrorCoherence`, `GpuPagedKvMirrorIntegrityObservation`, `Context::gpu_paged_kv_mirror_integrity()` and `Context::gpu_paged_kv_sync_mirror()`. While a model-level GPU paged-KV session is active, generic `Context::memory()` mutations fail closed with typed errors and zero native side effects (`clear` preserves its signature, performs no native mutation and records the rejected attempt), legacy host paged-KV bridge mutations/state copy and generic context state I/O fail closed before native calls, and provider observations/mutations validate native/mirror counts, sequence generations/block counts/capacities/committed bounds and block resource refs/flags/byte sizes. Decode-owned committed-token lag is bounded (`mirror <= native`) and reconciled by provider operations or `gpu_paged_kv_sync_mirror()`. Native pin/patch provenance is unchanged (15 patches / 30 files, `b13531`, no new C ABI symbol). **Compilation, tests, hardware checks, GPU workloads and verification scripts were NOT EXECUTED** per task constraint; new ignored RTX test and public contract test are unrun. See [`docs/PAGED_KV_MUTATION_INTEGRITY.md`](docs/PAGED_KV_MUTATION_INTEGRITY.md) and [`docs/evidence/FC_PAGED_KV_B2_2026-12-28/README.md`](docs/evidence/FC_PAGED_KV_B2_2026-12-28/README.md). Manual validation **NOT TESTED**; RAMforge adoption not claimed; at that publication B3 and D08 remained open (B3 subsequently implemented in source by FC-PAGED-KV-B3, validation deferred).

### Additive populated model-level GPU paged-KV fork (2026-12-27; FC-PAGED-FORK-01, validated 2026-12-31)

> **Validation update (2026-12-31):** B1 populated model-level fork passed CPU/CUDA workspace tests and RTX 3050 `native_cuda_model_paged_kv_populated_fork` (`cuda_paged_kv_ownership_real` 6/0) on the rebuilt 16-patch series; see [`FC_PAGED_KV_FULL_VALIDATION_2026-12-31`](docs/evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md).

`FC-PAGED-FORK-01` (forgeCORE issue #21; public baseline `2c854f8`) adds the substantive native provider capability that resolves the established model-level populated GPU paged-KV fork blocker (`FC-STAB-D01`/B1). Native patch `0015-paged-kv-populated-sequence-fork.patch` adds `llama_context_paged_kv_fork_sequence`, an atomic native transaction that validates exact source/destination generations and shares the source block table/refs and cell membership with staged allocation-failure rollback. Existing `Context::gpu_paged_kv_fork_sequence` now reads native source committed-token facts, prevalidates the Rust mirror and calls the native transaction before committing mirror retentions; empty/populated sources and destination replacement are supported. Additive `CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION = 1`; existing contracts/layouts/error prefixes remain unchanged. Native series advances to **15 patches / 30 changed files** (manifest SHA-256 `5c5c61b40f704689a19ca9deb3d26fb5c4d27011005d1883f3174cafda7ec0cf`; upstream pin unchanged `b13531`); at that publication B2 generic `Memory` mutation was still open (subsequently guarded in source by FC-PAGED-KV-B2, validation deferred), while B3 group atomicity and COW byte rollback remain open; the legacy `Memory::copy_seq` workaround is superseded for model-level CUDA paged KV. **Native replay/build/ABI probes, compilation, tests, benchmarks, hardware checks and verification scripts were NOT EXECUTED** under task constraints; exact deferred commands/risks are in [`docs/evidence/FC_PAGED_FORK_01_2026-12-27/README.md`](docs/evidence/FC_PAGED_FORK_01_2026-12-27/README.md) and contract details in [`docs/PAGED_KV_POPULATED_FORK.md`](docs/PAGED_KV_POPULATED_FORK.md). Manual validation **NOT TESTED**; RAMforge adoption not claimed.

### Published N2.2 baseline (2026-12-22): native baseline advancement

`N2.2-NATIVE-BASELINE-ADVANCEMENT-IMPLEMENTATION` (2026-12-22; public `main` `38ee3ed907a5759ebffd2df887df0c39eaf4b315`) advances the pinned native llama.cpp/ggml baseline from `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` to exact target commit `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (tag `b13531`) and semantically re-authors all 14 patches for target split model classes/memory transactions/split CUDA sources; obsolete `iqp.cpp` hunks are retired with stock/tiled/repack replacement hooks. The verified N2.2 manifest is **14 ordered patches / 30 changed files**. Raw `forge-sys` mirrors/probes/layout tests were updated for target drift (`llama_context_params` 168→184 bytes with `moe_cache_size`/`moe_cache_cpu_share` and appended `paged_kv@176`; `ggml_backend_dev_caps` 5→6 bytes with `fast_async_host_input`); internal paged-KV state bridge handles target's added `n_rot_k`/`n_rot_v` fields. **No public `forge-core` Rust API, contract version or unrelated ABI changed.** N2.2 validation: exact target/tag checks, `hash-check`, clean apply and byte-replay, `verify-native-pin.sh`; clean CPU build; workspace CPU **544 passed / 0 failed / 78 ignored** across 69 test-result summaries; `forge-sys` layout tests **13/13**. Clean CUDA 13.5 build passed; RTX 3050 hardware suites **44/44 passed**; strict Clippy/fmt/rustdoc passed. N2.3 supersedes only the internal defects listed above. Evidence: [`docs/evidence/N22_NATIVE_BASELINE_ADVANCEMENT_2026-12-22/`](docs/evidence/N22_NATIVE_BASELINE_ADVANCEMENT_2026-12-22/README.md). Manual validation **NOT TESTED**.

### Prior state (2026-12-19; engineering stabilization complete)

The public implementation/contract baseline is R15/R15.1 native operation safety plus the 2026-12-19 callback-scoped CUDA expert demand and fallback contracts at code baseline `55166f98327187c45be245c7b734e90555ab2192` (docs/evidence baseline `6bf5e93b27394ea4f60f768d0d7c76c2fbef04fa`). R13 adds explicit R12.0↔ggml CUDA event/fence interop, async dense/expert/paged-KV handles, targeted completion waits and host-file staging; R14 adds exact deferred-release completion, paged-KV D2D copy, sequence fork and transactional COW preparation; R15/R15.1 add the `GPU_SAFETY_CONTRACT_VERSION = 1` failure-containment, quarantine, retention and observability contract; the callback campaign adds `CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION = 1` (`GpuExpertDemandHandler`, `GpuExpertDemandExecution`) and `EXPERT_FALLBACK_CONTRACT_VERSION = 1` with native patch 0013.

`ENGINEERING-STABILIZATION-HARMONIZATION` (2026-12-19) audited the native paths and applied six corrective commits (`f4dc835`, `c1152ba`, `5bc71f2`, `6265757`, `9a0ec47`, `7e9de2b`) plus test-hygiene commit `eddaba5` on that baseline without changing public API/ABI, contract versions or the upstream pin (`v0.5.0`, `7fe450e19305b828c199d602c23a8337aaa1f03b`). Corrected invariants: context teardown synchronizes native execution and fails closed; expert group and callback rollback restore pre-existing bindings; staging retains buffers on unproven async failure, releases the shared primary context retain and defers Drop cleanup; GPU runtime free/destroy errors fail closed and streaming keepalive is serialized with shutdown; deferred-release history rejects same-generation shadowing; synchronous paged-KV work retains leases/tensors until synchronization and copy/COW failures preserve ownership; model COW synchronizes native committed state; and stream-ordered paged-KV metadata uses additive patch `0014-paged-kv-metadata-stream-ordering.patch` (**14 patches / 29 changed files**). RAMforge pin remains `55166f98327187c45be245c7b734e90555ab2192`; no RAMforge/Studio/root files were edited. Reports: [`ENGINEERING_STABILIZATION_AUDIT.md`](docs/ENGINEERING_STABILIZATION_AUDIT.md), [`ENGINEERING_STABILIZATION_REMEDIATION.md`](docs/ENGINEERING_STABILIZATION_REMEDIATION.md), [`ASYNC_PIPELINE_READINESS.md`](docs/ASYNC_PIPELINE_READINESS.md) and [`CROSS_REPOSITORY_CONTRACT_MATRIX.md`](docs/CROSS_REPOSITORY_CONTRACT_MATRIX.md). Readiness verdict: **Go with prerequisites** for designing a future asynchronous SSD→RAM→VRAM expert pipeline, **No-Go for implementation today**; no pipeline/scheduler/prefetch API was added. Validation on RTX 3050: strict fmt/Clippy, native 14-patch replay, workspace CPU **544 passed / 0 failed / 78 ignored**, staging 11/11, GPU foundation 7/7 + CPU 4/4, callback demand 5/5, expert streaming 5/5, paged-KV ownership 3/3, async 3/3, deferred release 2/2, dense 2/2, paged-KV 5 applicable tests (local model-env test skipped). Historical R13–R15.1 records remain accurate for their milestone dates; manual validation **NOT TESTED**. See [`docs/README.md`](docs/README.md), [`docs/R13_CUDA_ASYNC_EXECUTION.md`](docs/R13_CUDA_ASYNC_EXECUTION.md), [`docs/R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md`](docs/R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md), [`docs/R15_NATIVE_OPERATION_SAFETY.md`](docs/R15_NATIVE_OPERATION_SAFETY.md), [`docs/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md`](docs/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md), [`docs/CUDA_EXPERT_DEMAND_STREAMING.md`](docs/CUDA_EXPERT_DEMAND_STREAMING.md) and [`docs/API_COMPATIBILITY.md`](docs/API_COMPATIBILITY.md). Evidence is under `docs/evidence/` (including `ENGINEERING_STABILIZATION_HARMONIZATION_2026-12-19/`).

## Quickstart

```sh
. /home/user/forgeCORE/scripts/env.sh
sh /home/user/forgeCORE/scripts/setup-native.sh   # pinned llama.cpp build (outside the repo)
cd /home/user/forgeCORE
cargo test --workspace
```

See `docs/NATIVE.md` for the native runbook (prerequisites, backend
selection, test fixtures) and `docs/TOOLCHAIN.md` for the rule that no
toolchain or build state may live under `/home/user/`.

## Layout

```text
crates/forge-sys     hand-written FFI to the pinned ggml/libllama C API
crates/forge-core    safe API: devices, backends, tensors, runtime, models, contexts, batches, tokenizer, sampler
  src/reference/     frozen scalar validation oracles (never executed)
  tests/ggml_smoke.rs  Rust → ggml → backend → op → Rust integration test
  tests/cpu_decode.rs  Model → Context → Batch → decode → logits integration test
  tests/tokenizer.rs   Tokenizer encode/decode/vocab integration test
  tests/sampler.rs     SamplerChain over synthetic + real logits integration test
  tests/offload.rs     model offload options + capability facts integration test
  tests/context_batch.rs  context/batch extension integration test
  tests/kv_state.rs       KV/state/memory-facts integration test
crates/forge-core/tests/fixtures/gguf/  committed deterministic model + structural fixtures
scripts/             env.sh, setup-native.sh, setup-native-cuda.sh,
                     verify.sh, verify-native-pin.sh, check-docs.sh,
                     check-fixtures.sh, generate-gguf-fixtures.sh, fixture generators
docs/                README.md index, VERIFICATION.md, NATIVE.md, API_COMPATIBILITY.md, EXPERT_BOUNDARY.md, audits/, roadmap/, …
CHANGELOG.md         release notes and compatibility-relevant changes
```

Public API at a glance:

```rust
use forge_core::{Backend, Context, ContextOptions, GpuLayers, Model, ModelLoadMode, ModelOptions, SampleConfig, Tensor, TokenId, add, enumerate_devices, matmul, supports_gpu_offload};

let devices = enumerate_devices();          // CPU, CUDA, … — whatever is registered
let gpu_ok = supports_gpu_offload();        // capability fact; no placement policy here
let backend = Backend::open_cpu()?;         // or Backend::open_device(&devices[i])
let a = Tensor::from_f32(&backend, &[2, 3], &data)?;
let sum = add(&a, &a)?;                     // one-node ggml graph, run on the backend
let prod = matmul(&a, &b)?;                 // C = A·Bᵀ, ggml ne order
let host: Vec<f32> = sum.to_vec_f32()?;
let model = Model::load("model.gguf".as_ref())?; // CPU unless offload is requested
let mut opts = ModelOptions::default();
opts.gpu_layers = GpuLayers::Count(20);     // explicit unsupported error without a GPU
opts.use_extra_bufts = Some(false);         // disable CPU repack buffers; keep weights file-backed
opts.load_mode = ModelLoadMode::MmapNoPrefetch; // optional: skip whole-file MAP_POPULATE
let gpu_model = Model::load_with_options("model.gguf".as_ref(), &opts)?;
let mut ctx_opts = ContextOptions::default();
ctx_opts.n_batch = 512;                     // + n_ubatch/n_seq_max/threads/embeddings/...
let mut context = Context::open(&model, &ctx_opts)?;
context.decode(&batch)?;                    // token/embedding batch, any sequence layout
context.set_n_threads(4, 4)?;               // post-open threading; synchronize() for GPU
context.memory().unwrap().clear(false);     // sequence surgery on borrowed Memory
let snap = context.export_state()?;         // owned snapshot; import_state() restores
let logits: &[f32] = context.logits(last_index)?.values(); // owned n_vocab copy
let mut sampler = SampleConfig::default().build_chain()?;  // greedy
let token: TokenId = sampler.sample(logits)?;              // back into Batch/Tokenizer
```

`Model::release_mapping_pages(&mut self)` asks the OS to reclaim resident pages
from exactly that model's file-backed mappings. On Linux it uses
`madvise(MADV_DONTNEED)`; it never unmaps or invalidates tensor pointers. Other
platforms return `ResidencyError::Unsupported`.

The native layer now has an execution gate. A context holds a shared lease from
asynchronous graph submission until `Context::synchronize()` (or context drop)
observes completion. Page release takes the exclusive side with a non-blocking
attempt and returns `ResidencyError::Busy` while any context still has
asynchronous work in flight. A synchronized context still logically owns model
weights for future tokens, so this is a safe **between-operation physical page**
boundary, not permission for intra-decode eviction.

`Model::lifetime_state()` exposes a process-local instance id, active/in-flight
context counts, and a point-in-time quiescence observation.
`Context::lifetime_state()` exposes context id, execution generation, and
synchronization state. `Model::residency_contract_version()` reports the native
contract version (currently 1).

`Model::tensor_mappings()` returns owned tensor metadata (name, file-backed
flag, mapping index, offset, size, page bounds). `Model::release_tensor_pages()`
releases only selected tensor ranges, conservatively skipping pages shared with
unselected file-backed tensors. `Model::prefetch_tensor_pages()` is a bounded
Linux `MADV_WILLNEED` hint, not a synchronous read. These are tensor-level
primitives; layer grouping remains caller policy.

`ContextOptions::trace` enables a bounded scheduler eval trace using the
pinned public `llama_context_params.cb_eval`. With tracing enabled, the
scheduler computes observed nodes in groups and synchronizes before the
`ask == false` callback. The trace reports node names, op names, dependencies,
and an explicit `BackendSynchronized` completion phase. It is diagnostic only:
it does not prove that a weight is safe to release for the next graph. Tracing
disabled preserves the original execution path.

`Context::set_dispatch_observer(Some(NodeDispatchOptions { ... }))` installs an
opt-in CPU-only node-dispatch observer in the patched ggml CPU execution loop.
It emits exactly one `NodeDispatchStarted`-semantics event per non-empty,
compute-enabled graph node, from worker 0 and before workers enter the node
kernel. The event carries model/context IDs, execution and event sequences,
node index/count, thread count, op name, node name, and declared source names.
It is diagnostic only: it does not prove a source read, page fault, I/O,
kernel completion, final use, or release safety. The observer is disabled by
default; `set_dispatch_observer(None)` synchronizes before removal. Event storage
is bounded, drops the oldest events, and reports `dropped_events`.

`Model::tensor_mappings()` now includes the mapping id, generation, file path,
file size, and validated page range in addition to the tensor offset/size. The
generation is the live model instance id; a new model/mapping set gets a new
generation. `Model::sample_tensor_pages(name, max_pages)` performs a bounded
Linux `mincore()` sample over only the validated file-backed range. It returns
requested/sampled/resident/nonresident/unknown page counts, mapping identity,
page size, truncation, and an explicit status. It is a point-in-time residency
observation, not evidence of a tensor read, page fault, I/O, or final use.
`NodeDispatchOptions.sample_pages` enables pre-dispatch sampling per declared
source; zero disables it. The sample runs before the dispatch event is stored
and before the worker barrier/kernel entry.

Sampling options are deterministic and bounded:

- `sample_pages`: maximum pages per merged dispatch range;
- `sample_budget`: maximum fresh unique pages per execution, reset at each
  `decode`; reused cached pages do not consume it;
- `NodeSamplingStrategy::Systematic`: sample merged ranges in mapping/page
  order without cache reuse;
- `NodeSamplingStrategy::Targeted`: sample uncached ranges and skip ranges with
  a fresh complete cached observation; skipped ranges are reported through
  `cache_skips`, not as fresh samples;
- `NodeSamplingStrategy::Adaptive`: reuse fresh complete cached range
  observations and sample missing/stale ranges;
- `cache_capacity`: bounded number of range observations;
- `cache_ttl_events`: freshness window in event sequences. Zero disables
  targeted/adaptive cache lookup.

Overlapping source ranges are merged per mapping/generation before sampling;
unique page totals are not duplicated. The native sampler can return one state
per sampled page (resident, nonresident, or unknown) with its mapping offset, so
per-source resident/nonresident/unknown counts are derived from the same
single observation instead of repeated sampling. Each source also reports
`exclusive_pages` and `shared_pages`; shared pages appear in multiple source
attributions but only once in global totals. Cached observations are marked
`reused_pages` and are not reported as fresh `mincore()` results. Targeted
skips are reported as `skipped_pages`, and budget-excluded pages are separate
from unsampled and unknown pages. Dropped/truncated/unknown pages are
explicit; a budget-excluded sample is partial, not a mapping census.

## Staged layer pipeline

The pinned native context now supports bounded reusable CUDA staging buffers, a
pending double-buffered layer slot, and explicit graph/scheduler invalidation.
Pending layers can be filled while the active selection executes and are
committed only after invalidation and quiescence. `forge-staging` adds a
coarse-grained asynchronous H2D batch API with CUDA start/completion events on a
private low-priority stream. Allocation reuse, double buffering and overlap were
physically validated; overlap did not improve end-to-end throughput on the RTX
3050. See `docs/NATIVE.md`.

## Host staging

`forge-staging` supports direct positional reads from a caller-owned descriptor
into pinned staging buffers, avoiding the pageable intermediate copy. Bounded
pinned pools, async batch H2D and CUDA start/completion events remain available.
RAMforge measured Qwen four-layer host preparation falling from 276 ms to
178 ms with direct coalesced reads, and about 7% lower end-to-end latency with
asynchronous host reads. See `docs/NATIVE.md`.

## Paged KV execution and copy bridge (R11.7)

`forge_core::paged_kv` provides validated paged KV descriptors/block tables and
two paths over the pinned llama.cpp/ggml backend:

1. **R11.7 native external paged execution (opt-in `ContextOptions::paged_kv`)**
   — the native CPU attention graph writes K/V directly into externally
   supplied host blocks and reads them through a per-sequence logical-to-
   physical block table. `llama_kv_cache` is metadata-only in this mode (no
   internal contiguous KV allocation), and there is no contiguous-cache copy or
   repack during decode. Safe APIs cover configuration (`paged_kv_configure`),
   block registration/release (`paged_kv_register_blocks`,
   `paged_kv_unregister_block`), sequence tables (`paged_kv_set_sequence`,
   `paged_kv_remove_sequence`, `paged_kv_sequence_info`), COW inspection
   (`paged_kv_copy_block`), and execution counters/state
   (`paged_kv_execution_state`). Deterministic tests cover F32/F16/BF16 with
   flash enabled/disabled, multiple block boundaries, multiple sequences,
   shared prefix/COW, immutable blocks, truncation, generation validation,
   failure recovery and in-flight/refcount release gating. Local Qwen2.5-1.5B
   Q4_0 CPU validation matched contiguous prompt/next logits with max abs diff
   `0.000000000` across flash/no-flash F32/F16.
2. **R11.6 explicit copy/repack bridge (preserved)** — provider-neutral
   descriptors and `Context::{export_paged_kv, import_paged_kv,
   observe_paged_kv, paged_kv_capabilities}` perform synchronous native
   sequence-state copy/repack between the contiguous cache and caller-owned
   host paged blocks via `llama_state_seq_*`; it is not used by R11.7 native
   paged attention during decode.

Supported validated native scope is CPU-only `llama`/`qwen2`/`qwen2moe`
standard-attention models with homogeneous geometry, F32/F16/BF16 host blocks, and no
quantized KV, SWA/MLA/recurrent/hybrid/DSV4/PLE/MROPE/Alibi/soft-cap, device KV
tier or GPU/CUDA paged claim for this R11.7 CPU scope; unsupported
configurations fail explicitly. (R12.4 later adds a separate CUDA
external-device paged-KV/native-attention path; see below.)
Native changes are isolated in the tracked ordered patch series
(`patches/0001..0008` + `patches/native-manifest.json`) with maintenance
procedures in [`docs/NATIVE_BACKEND_MAINTENANCE.md`](docs/NATIVE_BACKEND_MAINTENANCE.md).
See [`docs/PAGED_KV.md`](docs/PAGED_KV.md),
[`docs/RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md`](docs/RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md),
[`docs/PROJECT_STATE.md`](docs/PROJECT_STATE.md), evidence under
[`docs/evidence/R11_7_PAGED_KV/`](docs/evidence/R11_7_PAGED_KV/), and the
preserved R11.6 evidence under
[`docs/evidence/R11_6_PAGED_KV/`](docs/evidence/R11_6_PAGED_KV/).

## Unified streaming execution (R11.8)

`forge_core::streaming` provides one CPU-native lifecycle/generation and
observation contract for externally supplied host resources consumed by native
execution, with `STREAMING_CONTRACT_VERSION = 1` and `copied_bytes = 0` on
direct paths:

1. **Dynamic routed experts** — `StreamingExpertHandler` receives a
   callback-scoped `StreamingExecution` handle in the actual pre-layer demand
   callback; it can register actual selected `*_exps` slices as model-owned
   64-byte-aligned `StreamingHostBuffer`s and bind them for CPU `MUL_MAT_ID`
   without borrowing `Context`. Failed/panicked demand callbacks roll back
   created resources; release completion/cancel/failure/panic retires remaining
   window resources automatically. Callback mutation is authorized only for the
   sole active and in-flight context. The R11.4 `ExpertDemandHandler` and
   static host-slab APIs remain available.
2. **Dense host weight buffers** — `Context::streaming_register_dense_buffer`/
   `streaming_bind_dense_buffer` accept exact, unrepacked, rank-2 matrix bytes
   for CPU layer weights (`blk.N.*.weight`) or `output.weight` (embeddings and
   1-D tensors are rejected explicitly). Native CPU `MUL_MAT` reads the
   model-owned aligned allocation directly; binding replacement and release are
   quiescence/generation checked.
3. **Paged KV blocks** — R11.7 external paged blocks keep their existing APIs,
   and per-block native `read_count`/`write_count` are exposed through the same
   `streaming_resources`/`streaming_state` observation surface with zero copy
   bytes.

`StreamingResourceObservation`, `StreamingBindOutcome`, `StreamingExecutionState`
and typed `StreamingError` report resource/binding generations, native consume
or read/write counts, identity, placement and explicit unsupported/busy/stale/
rollback facts. Native validation is enforced in the C++ boundary (patch 0007),
not only by Rust borrows; `forge-sys` probes all new layouts/constants. CPU
only: GPU/VRAM/device streaming, async completion tokens, global budget policy
and hidden weight copies are explicit non-claims. No single available validated
model supports all three categories at once (paged-KV scope is dense
`llama`/`qwen2`, expert demand is MoE): local real Qwen2.5-1.5B-Instruct Q4_0
validated dense-only parity `0.0` plus combined dense external + external paged
KV parity `0.0` across flash/no-flash × F16/F32; local real
DeepSeek-Coder-V2-Lite-Instruct Q4_K_M validated dynamic expert streaming parity
`0.0` with 1290 native consumptions and zero copied bytes. See
[`docs/STREAMING_EXECUTION.md`](docs/STREAMING_EXECUTION.md),
[`docs/RAMFORGE_STREAMING_EXECUTION_CONTRACT.md`](docs/RAMFORGE_STREAMING_EXECUTION_CONTRACT.md)
and evidence under
[`docs/evidence/R11_8_STREAMING_EXECUTION/`](docs/evidence/R11_8_STREAMING_EXECUTION/).

## Complete CPU streaming execution (R11.9)

R11.9 finishes the CPU streaming foundation without changing the upstream pin
or adding GPU code. Patch `0008` extends validated external CPU paged-KV
eligibility to standard-attention `qwen2moe` (standard GQA attention + MoE
FFNs; MLA/SWA/PLE/multi-position/format/homogeneity checks remain). A new
deterministic fixture `tiny-qwen2moe.gguf` exercises **all three resource
categories simultaneously** through genuine native operations in one
model/context/session: external dense layer matrix via `MUL_MAT`, dynamically
bound external routed-expert slices via `MUL_MAT_ID`, and external paged KV
blocks via native paged attention. All seven combinations (dense, experts,
paged KV, dense+experts, dense+paged, experts+paged, all three) pass parity,
native-consumption, zero-copied-bytes and cleanup checks.

Lifecycle tests cover atomic replacement with failed-replacement preservation,
resource identifier reuse/stale generations, shared model-owned buffers across
multiple contexts, in-flight busy rejection with concurrent reads, context
shutdown with bound/paged state, callback/release failure cleanup and retry,
raw native cancellation after demand binding (`Cancelled` release/retry), and
repeated all-three sessions with zero leaks. Real-model evidence: preserved
Qwen2.5-1.5B dense+paged (`0.000000000` four cases) and new
DeepSeek-Coder-V2-Lite dense+dynamic-experts (`0.000000000`, dense consume 2,
expert consume 1290, 52 windows, zero copied bytes, independent corruption
diffs `1.831229687` / `15.349809647`). Real all-three remains blocked because
the only local real MoE model (`deepseek2`) uses MLA, which current validated
paged-KV scope rejects explicitly; no model was downloaded and the
deterministic Qwen2MoE fixture is not represented as a real-model result.

See [`docs/R11_9_CPU_COMPLETION.md`](docs/R11_9_CPU_COMPLETION.md),
[`docs/EXPERT_PLACEMENT.md`](docs/EXPERT_PLACEMENT.md) and
[`docs/evidence/R11_9_CPU_COMPLETION/`](docs/evidence/R11_9_CPU_COMPLETION/).

## Provider-neutral GPU/device execution foundation (R12.0)

R12.0 adds a shared device execution foundation without changing the upstream
pin or adding another native patch. `forge_core::gpu` exposes a safe,
provider-neutral API (`GPU_RUNTIME_CONTRACT_VERSION = 1`) for device discovery
and initialization, CPU virtual host device, pageable/pinned host and
device-local allocations, external host registration without copying,
runtime-minted opaque device views, ordered streams, events/fences,
transfers, explicit leases, streaming bindings, deferred lifetimes,
observations and typed errors. Handles are runtime-minted identifiers and
never expose raw CUDA pointers.

The native implementation lives in the existing `forge-staging` driver layer
(`native/gpu_runtime.{h,cpp}`) and dynamically loads `libcuda.so.1`; no CUDA
headers, `nvcc` or `libcudart` are needed to compile it. Real CUDA driver
validation passed on an NVIDIA GeForce RTX 3050 Laptop GPU (driver 620.85.02,
CUDA UMD 13.5, 4 GiB): discovery/init, pinned async H2D/D2D/D2H, pageable
synchronous transfers, H2H, external registration, device views, leases/busy
and deferred drop, events/fences with cross-stream handoff, same-stream reuse,
ordered conflict rejection, cancellation refusal, typed OOM, allocation churn
and shutdown with pending work. Existing CPU streaming contracts and all eight
native patches are unchanged; no dense/expert/paged-KV CUDA kernels or
real-model CUDA execution are claimed.

At R12.0 submission the pinned ggml CUDA backend build/load was **BLOCKED**
because `nvcc`, CUDA toolkit headers and `libcudart.so.13`/`libcublas*.so.13`
were not on PATH; that gap was resolved in R12.1.1 (see the CUDA native backend
integration section below), while the CUDA driver API used by R12.0 works
without the toolkit. Reproducible benchmark evidence
is in
[`docs/evidence/R12_0_GPU_FOUNDATION/gpu_foundation_benchmark.json`](docs/evidence/R12_0_GPU_FOUNDATION/gpu_foundation_benchmark.json),
with architecture, API, validation results, benchmark table and non-claims in
[`docs/R12_0_GPU_ARCHITECTURE.md`](docs/R12_0_GPU_ARCHITECTURE.md).

## CUDA native backend integration (R12.1, complete via R12.1.1)

R12.1 connects the R12.0 provider-neutral GPU runtime to the pinned ggml
backend registry and adds a reproducible CUDA backend build/load verification
pipeline. It adds `forge_core::gpu::backend`: explicit R12.0↔ggml device
identity mapping (new driver `cuDeviceGetPCIBusId` fact), `GpuGgmlIntegration`
status (`NativeCudaAvailable` / `DriverRuntimeOnly` /
`NoCudaDeviceAvailable` / `DeviceMappingMismatch`), explicit resource/ownership
contract (`external_device_pointer_import=false`, `shared_stream=false`,
`shared_event_or_fence=false`, `cross_runtime_buffer_sharing=false`, separate
owner buffers, explicit copy requirement), owned `GpuGgmlSession` with
synchronize-on-drop, and safe owner-API host-buffer↔ggml-tensor bridges (no raw
pointers). It also adds `gpu_backend_integration` (3 CPU-safe tests), ignored
`gpu_backend_cuda_real` execution proof and the `cuda_backend_proof` JSON
example.

The pinned ggml CUDA backend has no external device-pointer buffer import or
shared-stream/event adoption API (`buffer_from_host_ptr = false`), so those
limitations are reported explicitly rather than pretending R12.0 buffers are
consumed by ggml kernels. No new native patch was required; the pinned upstream
revision and eight-patch series were unchanged at R12.1 time (R12.2 later adds
patch 0009).

R12.1 is **COMPLETE via R12.1.1**: a pre-existing extracted CUDA 13.5.37
toolkit (`nvcc`, headers, `libcudart`/`libcublas`/`libcublasLt`) and CMake
4.5.1 were found in `/home/neon/.cache/ramforge-toolchain/root` (no packages
installed), verified with a CUDA Runtime smoke program, and activated through
environment variables. The pinned tree + eight patches were built cleanly in an
isolated checkout (`/var/tmp/forge-toolchain/native-r1211`), producing
`libggml-cuda.so.0.25.1` SHA-256
`1a1f6d7bbaf111edccecd11e0481ee0f7dbca9fbd530b9b926a1638c20ee4207`, loaded as
`CUDA0` (alongside CPU), and validated for native execution: F32 matmul on the
RTX 3050 via ggml CUDA using R12.0 pinned host buffers and the safe bridge
matched the scalar CPU reference (`max_abs_diff=2.4e-7`, tolerance `1e-4`);
R12.0 H2D/D2H roundtrip, repeated operations, session reopen, shutdown and
zero-leak cleanup passed. Benchmark and environment evidence are under
`docs/evidence/R12_1_1_CUDA_ENABLEMENT/`; details are in
[`docs/R12_1_1_CUDA_ENABLEMENT.md`](docs/R12_1_1_CUDA_ENABLEMENT.md) and
[`docs/R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md`](docs/R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md).
Historical R12.1 blocked evidence remains under
`docs/evidence/R12_1_CUDA_NATIVE_BACKEND/`.

## CUDA dense streaming and shared native resources (R12.2, COMPLETE for scope)

R12.2 adds the shared `forge_core::native_streaming` resource substrate
(identity/generation, placement/ownership, bindings/replacement, shared-read and
exclusive-write leases, in-flight operation leases, release with deferred
destruction, observations and shutdown) and the first real CUDA streaming path,
`forge_core::GpuDenseStreaming`, backed by additive native patch 0009
(`ggml_backend_cuda_buffer_from_device_ptr`, non-owning standard CUDA buffer
wrapper; series now **9 patches / 26 changed files**).

R12.0 CUDA device allocations/read-only device views can be registered as
immutable contiguous rank-2 F32 dense weights (`blk.<layer>.*.weight` or
`output.weight`, 128-byte aligned). An external R12.0 allocation is uploaded
*after* registration and native ggml CUDA `MUL_MAT` on `CUDA0` consumes that
exact device pointer: proof `device_pointer_matches_ggml_buffer_base=true`,
`execution_staging_copy_bytes=0`, CPU parity `7.2e-7`; an in-place update of the
same allocation gives parity `6e-7` and changes output by `5.35384035`. Binding
replacement/stale generations, multiple readers, unbind/release while in flight,
deferred destruction, ID reuse, validation errors, runtime-shutdown `Busy`
guards and zero-leak cleanup pass on the RTX 3050. Benchmark: direct external
p50 40,039 ns vs contiguous baseline 35,636 ns, parity `3.34e-6`, zero copy
bytes (no speedup claim). Evidence is under
`docs/evidence/R12_2_CUDA_DENSE_STREAMING/`; details are in
[`docs/R12_2_CUDA_DENSE_STREAMING.md`](docs/R12_2_CUDA_DENSE_STREAMING.md) and
RAMforge integration guidance is in
[`docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md).
The R12.2 machine-readable three-domain matrix marked CUDA dense rows
evidence-backed, CPU rows preserved, and CUDA experts (R12.3) / CUDA paged KV
(R12.4) unsupported at that milestone (R12.3 later moves CUDA experts to
validated; see below). No CUDA paged attention, device KV block, full GPU
model streaming/inference, raw foreign pointer registration or asynchronous
dense cancellation is claimed.

## CUDA dynamic expert streaming (R12.3, COMPLETE for scope)

R12.3 extends the shared `forge_core::native_streaming` registry to
externally managed CUDA routed experts and adds additive native patch
`0010-cuda-external-expert-streaming.patch` (**10 ordered patches / 26 changed
files**, upstream pin unchanged). The patch exports non-owning expert pointer
tables (`ggml_backend_cuda_buffer_from_expert_ptrs` /
`ggml_backend_cuda_buffer_get_expert_ptr`), teaches ggml CUDA `MUL_MAT_ID` to
consume external table/`expert_data` pointers through its synced fallback with
atomic consumption counters (no hidden copy, no CUDA graph/fusion fast path),
and adds `LLAMA_STREAM_PLACEMENT_EXTERNAL_DEVICE` /
`LLAMA_STREAM_RESOURCE_FLAG_EXTERNAL_DEVICE` model-level validation/reporting.

Public APIs: standalone `GpuExpertStreaming` +
`GpuExpertBufferDescriptor` and model-level `Context::gpu_expert_*`
(`gpu_expert_streaming_open`, `gpu_expert_register_buffer`,
`gpu_expert_bind_group`, `gpu_expert_unbind_group`,
`gpu_expert_release_buffer`, observations/resources/state/bound ids);
`CUDA_EXPERT_STREAMING_CONTRACT_VERSION = 1`; shared `mul_mat_id` runtime op;
`StreamingPlacement::ExternalDevice`. Supported scope is immutable routed
`blk.<layer>.*_exps.weight` slices on 128-byte-aligned device-local CUDA
buffers/views (common F32/F16/BF16/quantized descriptor dtypes accepted, F32
hardware-validated); mutable/foreign/unsupported layouts and CPU fallback are
typed errors.

Real RTX 3050 validation (`docs/evidence/R12_3_CUDA_EXPERT_STREAMING/`):
standalone direct/external `MUL_MAT_ID` proof (pointer/table identity verified,
uploads after registration, parity `4.8e-7`, in-place update/replacement,
stale-generation rejection, deferred release, zero leaks), a real
CUDA-offloaded `tiny-qwen2moe` model proof (6 routed tensors / 24 external
experts; 15 consumed resources / 15 native consumptions; GPU parity `0`, CPU
parity `1.5847385e-5`; overwriting external experts in place changes logits by
`0.04974506` and raises consumptions to 30), and shared-session/validation/
bounded-replacement coverage (3/3 real tests). Benchmark: directed external
`MUL_MAT_ID` p50 4,596,836 ns vs contiguous baseline 1,398,639 ns, parity
cross-check `3.18861e-3` within `0.01` and external-vs-contiguous `0.0`,
zero staging copy bytes, zero-leak cleanup (no speedup claim). Clean ten-patch
CUDA artifact `libggml-cuda.so.0.25.1` SHA-256
`6fa91d5b6bacda5ea2d5de5e7cc65f3daa2679715cfff72aa3c9c23d943c221c`.

Post-R12.3 clarification (NIGHT-DYNAMIC-EXPERT 2026-12-18, no contract/API
version change): model-level `gpu_expert_release_buffer*` synchronizes native
consumption counters into shared observations before native unregister
(validated by the added `cuda_expert_streaming_real` regression, now 4/4 on
RTX 3050); unbound selected expert slots fall back per expert/tensor to
model-owned storage on R11.8 CPU and model-level R12.3 CUDA (standalone R12.3
rejects unbound selected experts before native execution). R12.3 does not
provide callback-scoped CUDA demand-time upload/binding at R12.3; the
separate additive 2026-12-19 contract now provides it (and native fallback
counters) for F32 `tiny-qwen2moe`; see
[`docs/CUDA_EXPERT_DEMAND_STREAMING.md`](docs/CUDA_EXPERT_DEMAND_STREAMING.md),
[`docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md)
sections 8–9 and evidence under
`docs/evidence/NIGHT_DYNAMIC_EXPERT_2026-12-19/` and
`docs/evidence/NIGHT_CUDA_DEMAND_STREAMING_2026-12-19/`.

At R12.3 time CUDA paged KV/attention (R12.4) remained unsupported/not started
(R12.4 later adds it; see below); quantized external expert hardware execution,
mutable experts, async expert completion/cancellation, full arbitrary-model
GPU inference and raw foreign pointer/stream adoption are not claimed. See
[`docs/R12_3_CUDA_EXPERT_STREAMING.md`](docs/R12_3_CUDA_EXPERT_STREAMING.md),
[`docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md),
and the capability matrix under
`docs/evidence/R12_3_CUDA_EXPERT_STREAMING/`.

## CUDA paged KV and native attention (R12.4, COMPLETE for scope)

R12.4 extends the shared `forge_core::native_streaming` registry to externally
managed CUDA paged KV blocks and adds additive native patch
`0011-cuda-native-paged-kv-attention.patch` (**11 ordered patches / 29 changed
files**, upstream pin unchanged). The patch adds an optional CUDA custom-op
callback (`ggml_custom_4d_cuda`), exports paged-KV store/attention procs
(`ggml_cuda_paged_kv_store/attn`,
`ggml_backend_cuda_paged_kv_store/attn`), adds metadata-only CUDA store and
attention kernels that read/write caller-owned external device K/V pages
directly through the bound block table (GQA, causal mask, partial pages,
F32/F16/BF16, no payload copy), adds `LLAMA_PAGED_KV_BLOCK_FLAG_EXTERNAL_DEVICE`
and llama `paged_cuda` KV cache mode/graph emission, and reports
`EXTERNAL_DEVICE` placement.

Public APIs: standalone `GpuPagedKv` + `GpuPagedKvLayout` /
`GpuPagedKvBlockDescriptor` and model-level `Context::gpu_paged_kv_*`
(`gpu_paged_kv_open`, `gpu_paged_kv_register_block`,
`gpu_paged_kv_bind_sequence`, `gpu_paged_kv_unbind_sequence`,
`gpu_paged_kv_release_block`, observations/resources/state/sequence and
lease methods); `CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION = 1`. Supported scope
is standard-attention llama/qwen2/qwen2moe/gptneox with homogeneous GQA geometry,
head_dim <= 256, F32/F16/BF16 K/V, equal model-level K/V dtype, all model
layers/output CUDA-offloaded for model-level paged_cuda, 128-byte aligned
external R12.0 device allocations/views, multi-sequence block tables,
generation checks, COW/immutable write rejection, mapped-release `Busy` and
deferred release. CPU fallback, quantized KV, MLA/SWA/PLE/multi-position and
mixed CPU/CUDA paged placement are explicit errors.

Real RTX 3050 validation (`docs/evidence/R12_4_CUDA_PAGED_KV_ATTENTION/`):
standalone proof (GQA 12/2, head_dim 128, non-contiguous blocks, CPU parity
`2.4e-7`, reversed logical-to-physical remap diff `0.0`, external page
corruption change `1.19050074`, `payload_copy_bytes=0`,
`metadata_transfer_bytes=1020`, zero leaks); real `cuda_paged_kv_real` tests
5/5 (F32/F16/BF16 GQA standalone parity, append/lifecycle, tiny-qwen2moe
F32/F16/BF16 model prefill/decode/page-boundary append/corruption, multi-
sequence/COW/error coverage, real Qwen2.5-1.5B Q4_0 behavioral/remapping/
corruption with exact `0.0` remapped logits and argmax/top-k parity within the
model's attention-path spread); CPU contract tests 2/2; benchmark (store p50
134,557 ns for 48 tokens x two layers, attention p50 2,589,339 ns for 4
queries over 48 keys, parity `3.6e-7`, zero payload copy, zero-leak cleanup,
no speedup claim). Clean eleven-patch CUDA artifact
`libggml-cuda.so.0.25.1` SHA-256
`73436fe3d063f07f2764ca8e7a2c1dd4cb7056cad6405b13414d3d9beb90d2fd`.

Strict logit parity is claimed on the F32-weight tiny-qwen2moe fixture and
standalone CPU references; Q4_0 Qwen2.5 quantized matmuls amplify ~1e-5
attention accumulation differences to ~1 logit (the contiguous baseline's own
flash-vs-nonflash spread is `0.86`–`1.52`), so the real-model test reports
measured spread, argmax/top-k, exact remapping and corruption proof. Async
completion/cancellation, shared stream/event adoption, quantized KV and full
arbitrary-model GPU inference are not claimed. See
[`docs/R12_4_CUDA_PAGED_KV_ATTENTION.md`](docs/R12_4_CUDA_PAGED_KV_ATTENTION.md),
[`docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md),
and the capability matrix under
`docs/evidence/R12_4_CUDA_PAGED_KV_ATTENTION/`.

## CUDA native asynchronous execution foundation (R13, COMPLETE for scope)

R13 adds additive native patch `0012-cuda-async-event-interop.patch` (series
**12 ordered patches / 29 changed files**, upstream pin unchanged
`7fe450e19305b828c199d602c23a8337aaa1f03b`). It adds explicit
single-CUDA-backend event record/wait procs for ggml CUDA and llama contexts
(streams and events remain independent, not shared/adopted) and public
`GPU_ASYNC_EXECUTION_CONTRACT_VERSION = 1`: `GpuHostStageReport` and
`GpuRuntime::stage_host_from_file`; `wait_timeout` on events/fences/transfers;
`GpuGgmlSession::{record_cuda_event, wait_for_cuda_event,
record_completion_fence, wait_for_fence}`; `Context::{cuda_record_event,
cuda_wait_for_event, cuda_record_completion_fence, cuda_wait_for_fence}`;
`GpuAsyncOperation` / `GpuAsyncTensor` retaining fences, operation/read/write
leases and tensors until completion; and async dense/expert/paged-KV variants
(`matmul_bound_async`, `mul_mat_id_selected_async`, `store_layer_async`,
`attn_layer_async`). Waits are targeted rather than global device
synchronization; in-flight CUDA cancellation remains
`CancellationUnsupported`.

Committed RTX 3050 evidence (`docs/evidence/R13_CUDA_ASYNC_EXECUTION/`):
`cuda_async_real` 3/3, `cuda_async_cpu_contract` 3/3, workspace CPU/CUDA
**514 passed, 0 failed, 62 ignored**, zero payload copies and zero leaks in the
logged proof. The benchmark is one measured run and makes no speedup claim.
Non-claims include shared stream/event adoption, in-flight cancellation,
multi-CUDA-backend contexts, quantized async expert/paged-KV parity,
overlapped scheduling, tier transitions and arbitrary-model GPU async
inference. See
[`docs/R13_CUDA_ASYNC_EXECUTION.md`](docs/R13_CUDA_ASYNC_EXECUTION.md).

## Deferred-release completion and paged-KV copy/fork/COW (R14 extension, COMPLETE for scope)

R14 ownership extension builds additively on R12.4/R13 with no new native
llama.cpp patch (series remains **12 patches / 29 changed files**; upstream pin
unchanged). It adds `NATIVE_STREAMING_RELEASE_COMPLETION_CONTRACT_VERSION = 1`
(`NativeStreamingReleaseCompletion` / observations / state tracking exact
`(resource_id, generation)` transitions `Active -> ReleaseRequested ->
Destroyed`, with ABA/stale-generation protection and repeatable
`*_with_completion` release methods across dense/expert/paged-KV standalone and
model-level APIs) and `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1`
(`GpuPagedKvCopyOperation` over R12.0 async D2D transfers and R13 completion
fences, atomic `fork_sequence`, transactional `cow_prepare_write`, shared-block
observations and model-level Context counterparts). Host staging bytes remain
zero for these D2D copies.

Committed RTX 3050 evidence (`docs/evidence/R14_PAGED_KV_OWNERSHIP/`):
`cuda_deferred_release_real` 2/2, `cuda_paged_kv_ownership_real` 3/3,
workspace CPU/CUDA **518 passed, 0 failed, 67 ignored**, with preserved
R12.4/R13/R12.3/R12.2/R12.1/R12.0 regressions and zero-leak lifecycle checks.
No overlapped scheduler, CUDA fault injection, in-flight cancellation,
quantized KV/MLA placement or speedup claim is made; D2D copy/fork/COW operate
on registered paged-KV blocks under the documented generation and rollback
rules. See
[`docs/R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md`](docs/R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md)
and section 2.6 of
[`docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md).

## Native operation safety (R15 + R15.1 corrections, COMPLETE for scope)

R15 adds additive `GPU_SAFETY_CONTRACT_VERSION = 1` failure classification,
bounded failure records, per-scope and process-wide safety observations, a
terminal process-wide GPU safety latch, failed-operation retention, and
quarantine gating for runtime/session/streaming/Context/Model and public
execution paths. R15.1 corrects audit findings C1–C4, H1, M1/M2 and L1/L2
(propagation/latch consistency, completion-failure retention, public execution
gating, Context mutator gating, idempotent counters/observations, wall-clock
failure timestamps, and quarantined Context `paged_kv_state` retention) without
changing contract versions or adding a native patch (series remains **12
patches / 29 changed files**). Historical R15 validation recorded 524 top-level
workspace CPU passed, 0 failed, 67 ignored (the earlier 527 aggregate included
three child-process result lines) plus RTX 3050 normal-path regressions; R15.1
recorded workspace CPU **531 passed, 0 failed, 68 ignored**, strict
Clippy/rustfmt, and safe RTX 3050 normal-path and timestamp regressions. No
hardware fault injection, GPU reset/device-loss, or same-process recovery is
claimed; quarantined ownership can remain retained until process exit and fatal
CUDA abort paths remain process-fatal. RAMforge remains pinned to `52dd15a` and
R15/R15.1 adoption/integration is not claimed. See
[`docs/R15_NATIVE_OPERATION_SAFETY.md`](docs/R15_NATIVE_OPERATION_SAFETY.md),
[`docs/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md`](docs/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md),
and section 7 of
[`docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md).

## Controlled residency validation

`forge_core::residency_experiment` provides an isolated Linux validation
harness for page-residency transitions. It maps a unique temporary file,
touches known pages, observes `mincore()`, unmaps, requests a file-scoped
`POSIX_FADV_DONTNEED`, remaps, and observes again. It never drops global page
cache or applies memory pressure. A transition is claimed only when the
observations actually show all pages becoming nonresident.

See [`docs/RESIDENCY_VALIDATION.md`](docs/RESIDENCY_VALIDATION.md) for the
method, storage caveats, and verified behavior, and
[`docs/MAPPING_LIFECYCLE.md`](docs/MAPPING_LIFECYCLE.md) for mapping identity
and invalidation assumptions.

## Docs

- [`docs/README.md`](docs/README.md) — documentation index, authority classes
  (current vs historical/planned) and post-milestone update convention.
- [`docs/VERIFICATION.md`](docs/VERIFICATION.md) — local verification entry
  point, test categories, deterministic fixtures, native/CUDA checks and CI.
- [`docs/audits/FORGECORE_ARCHITECTURE_AUDIT.md`](docs/audits/FORGECORE_ARCHITECTURE_AUDIT.md)
  — verified architecture, capability and gap audit (2026-12-16).
- [`docs/roadmap/FORGECORE_DEVELOPMENT_ROADMAP.md`](docs/roadmap/FORGECORE_DEVELOPMENT_ROADMAP.md)
  — prioritized development milestones with dependencies, acceptance criteria
  and current completion status.
- [`docs/INTEGRATION.md`](docs/INTEGRATION.md) — forgeCORE responsibilities and
  interfaces with RAMforge and the wider forge ecosystem.
- [`docs/NATIVE.md`](docs/NATIVE.md) — native dependency runbook, pin
  management and committed/ad-hoc fixture generation.
- `docs/LICENSING.md` — upstream license terms, attribution and committed
  synthetic fixtures.
- `docs/GGUF_OWNERSHIP.md` — deliberate forgeCORE/RAMforge GGUF split.
- [`docs/PAGED_KV.md`](docs/PAGED_KV.md) — R11.7 native external paged-KV
  execution, R11.6 copy/repack bridge, R11.8 unified observations,
  validation/evidence and non-claims.
- [`docs/CUDA_EXPERT_DEMAND_STREAMING.md`](docs/CUDA_EXPERT_DEMAND_STREAMING.md)
  — 2026-12-19 callback-scoped CUDA expert demand upload/binding, rollback/
  completion contract, and native model-storage fallback/coverage counters.
- [`docs/STREAMING_EXECUTION.md`](docs/STREAMING_EXECUTION.md) — R11.8 unified
  native streaming execution architecture/API, lifecycle/rollback behavior,
  validation evidence and limitations.
- [`docs/RAMFORGE_STREAMING_EXECUTION_CONTRACT.md`](docs/RAMFORGE_STREAMING_EXECUTION_CONTRACT.md)
  — read-only RAMforge adapter contract for dense, expert and paged-KV unified
  streaming.
- [`docs/R11_9_CPU_COMPLETION.md`](docs/R11_9_CPU_COMPLETION.md) — R11.9 complete
  CPU architecture, seven-combination matrix, all-three fixture, lifecycle
  guarantees, real-model limits, benchmarks and CUDA-remaining boundary.
- [`docs/R12_0_GPU_ARCHITECTURE.md`](docs/R12_0_GPU_ARCHITECTURE.md) — R12.0
  provider-neutral GPU/device execution foundation, safe API, native driver
  layer, real CUDA validation, benchmark evidence, blocked toolkit build and
  non-claims.
- [`docs/R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md`](docs/R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md)
  — R12.1 CUDA native backend integration (complete via R12.1.1): build/load
  pipeline, explicit R12.0↔ggml mapping/ownership contract, safe session/host
  bridge and execution proof.
- [`docs/R12_1_1_CUDA_ENABLEMENT.md`](docs/R12_1_1_CUDA_ENABLEMENT.md) — R12.1.1
  toolchain discovery/verification, clean pinned CUDA build, backend load,
  real native ggml CUDA GPU execution proof, parity, benchmark and evidence.
- [`docs/R12_2_CUDA_DENSE_STREAMING.md`](docs/R12_2_CUDA_DENSE_STREAMING.md) —
  R12.2 shared native streaming resource architecture, patch 0009, CUDA dense
  external device-buffer API, direct-consumption/parity/lifecycle proof,
  benchmark, capability matrix and remaining R12.3/R12.4 requirements.
- [`docs/R12_3_CUDA_EXPERT_STREAMING.md`](docs/R12_3_CUDA_EXPERT_STREAMING.md) —
  R12.3 CUDA dynamic expert streaming: patch 0010, external routed-expert
  registration, atomic group binding/replacement, direct native `MUL_MAT_ID`
  consumption, standalone/model-level proof, lifecycle/parity/benchmark,
  capability matrix and R12.4 boundary as of R12.3.
- [`docs/R12_4_CUDA_PAGED_KV_ATTENTION.md`](docs/R12_4_CUDA_PAGED_KV_ATTENTION.md) —
  R12.4 CUDA paged KV and native attention: patch 0011, direct external-page
  store/attention kernels, llama `paged_cuda` mode, standalone/model
  `GpuPagedKv` APIs, GQA/causal prefill-decode-append, multi-sequence/COW/
  lifecycle, tiny-qwen2moe and real Qwen2.5-1.5B validation, benchmark,
  capability matrix and RAMforge handoff.
- [`docs/R13_CUDA_ASYNC_EXECUTION.md`](docs/R13_CUDA_ASYNC_EXECUTION.md) — R13
  native patch 0012 event interop, async operation/tensor handles, targeted
  fences/waits, host-file staging, validation/evidence and explicit limits.
- [`docs/R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md`](docs/R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md)
  — R14 ownership extension: deferred-release completion, paged-KV D2D
  copy/fork/COW, validation/evidence and non-claims.
- [`docs/R15_NATIVE_OPERATION_SAFETY.md`](docs/R15_NATIVE_OPERATION_SAFETY.md)
  — R15 native operation safety: additive safety contract, failure
  classification, quarantine/retention, gating, recovery boundary,
  validation/evidence and limitations.
- [`docs/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md`](docs/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md)
  — R15.1 corrective record: per-finding corrections, tests, evidence and
  validation classification.
- [`docs/PROVIDER_OPERATION_OBSERVATION.md`](docs/PROVIDER_OPERATION_OBSERVATION.md)
  — FC-N3.5-01 additive provider observation contract: decode/synchronize
  wrapper timing and atomic safety observation, expert-transfer lifetime/phase/
  retained-failure facts, compatibility, limits and deferred validation.
- [`docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md)
  — RAMforge handoff: R13/R14 native streaming capabilities and R15/R15.1
  operation safety, exact public types/methods, ownership/lifetime rules,
  integration sequence and acceptance criteria.
- [`docs/EXPERT_PLACEMENT.md`](docs/EXPERT_PLACEMENT.md) — expert placement
  modes (model storage, R11.4 static host slab, R11.8/R11.9 dynamic external
  callback resources) and lifecycle.
- [`docs/NATIVE_BACKEND_MAINTENANCE.md`](docs/NATIVE_BACKEND_MAINTENANCE.md) —
  tracked native patch series, manifest, verification and upgrade/porting rules.
- [`docs/RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md`](docs/RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md)
  — read-only RAMforge adapter contract for native paged KV.
- `docs/PIVOT.md`, `docs/POST_P6_COMPLETENESS_AUDIT.md`,
  `docs/PHASE_6_ENGINEERING_REPORT.md`, `docs/handoff/` — historical evidence
  snapshots (frozen; see the documentation index).
- `docs/archive/forge-core-legacy/` — archived pre-pivot source/tests.

## Status

**Documented baseline (observed 2026-12-19 after engineering stabilization):** public `main` before the stabilization fast-forward was `6bf5e93b27394ea4f60f768d0d7c76c2fbef04fa` (docs/evidence above contract/code revision `55166f98327187c45be245c7b734e90555ab2192`); the campaign adds seven corrective/test/documentation commits and native patch `0014-paged-kv-metadata-stream-ordering.patch` (**14 patches / 29 changed files**, upstream pin unchanged). Earlier R15/R15.1 grew from base `c35f08b23c0b8c5105e31c4d62f1b943f4cfe298` (preserving R13/R14 code baseline `52dd15a949915c27042aa3f603487ee4bf8dffba`) through `134c729`; validation counts in historical sections are committed evidence for their stated milestones, not rerun by documentation reconciliation. The progression covers FC-0/FC-1 foundation + FC-2/FC-3/FC-4 consolidation + R11.6 bridge + R11.7 native paged-KV execution + R11.8 unified streaming execution + R11.9 complete CPU streaming execution + R12.0 provider-neutral GPU/device foundation + R12.1 CUDA native backend integration + R12.1.1 CUDA enablement and native GPU proof + R12.2 CUDA dense streaming and shared native resources + R12.3 CUDA dynamic expert streaming + R12.4 CUDA paged KV and native attention + R13 CUDA native asynchronous execution foundation + R14 ownership extension (deferred-release completion and paged-KV copy/fork/COW) + R15 native operation safety and R15.1 corrections (additive safety contract) + 2026-12-19 callback-scoped CUDA demand/fallback (patch 0013) + engineering stabilization corrections and stream-ordered paged-KV metadata (patch 0014).
- Implemented and CPU-tested: model loading/options/metadata, context /
  batch / decode / logits / embeddings, tokenizer, sampler chains,
  KV/state primitives, device/backend discovery and capability facts,
  tensor/views/eager F32 ops/graphs/CPU plans, payload-lazy GGUF structural
  inspection, checked quantization geometry, Linux residency contract
  primitives, the CPU host-slab expert boundary/static MoE placement contract
  (contract version 1), the R11.6 paged-KV descriptor/layout contract with its
  explicit synchronous native sequence-state copy/repack bridge, the R11.7
  native CPU external paged-KV execution path (direct external-block attention
  through per-sequence block tables; no internal contiguous KV allocation/copy
  in paged mode; CPU llama/qwen2/qwen2moe/gptneox F32/F16/BF16 scope), the R11.8
  unified CPU streaming execution contract (model-owned external host buffers
  for dynamic routed experts and dense matrices with direct native consumption,
  `copied_bytes = 0`, unified observations over expert/dense/paged-KV
  resources, callback rollback/cleanup and generation/busy enforcement), and
  R11.9 complete CPU streaming execution (all seven combinations and
  simultaneous dense+expert+paged-KV deterministic Qwen2MoE validation, real
  DeepSeek dense+dynamic-experts validation, lifecycle/cancellation hardening;
  real all-three blocked only by absence of a local standard-attention MoE
  model / MLA paged limitation).
- Implemented and native-GPU-validated (R13):
  explicit R12.0↔ggml CUDA event record/wait procs and llama single-CUDA-backend
  event interop (patch 0012, no shared streams/events), host-file staging,
  targeted event/fence/transfer `wait_timeout`, `GpuAsyncOperation` /
  `GpuAsyncTensor` with retained leases/tensors, async dense/expert/paged-KV
  variants, and model-level Context completion fences. Committed RTX 3050
  evidence: `cuda_async_real` 3/3, `cuda_async_cpu_contract` 3/3, workspace
  CPU/CUDA **514 passed, 0 failed, 62 ignored**, zero payload copies/leaks in
  the logged proof; benchmark is one measured run with no speedup claim.
  Evidence: `docs/evidence/R13_CUDA_ASYNC_EXECUTION/` and
  `docs/R13_CUDA_ASYNC_EXECUTION.md`.
- Implemented and native-GPU-validated (R14 ownership extension):
  exact `(resource_id, generation)` deferred-release completion
  (`NativeStreamingReleaseCompletion`), native paged-KV D2D copy through R12.0
  async transfers and R13 fences (`GpuPagedKvCopyOperation`), atomic
  `fork_sequence`, transactional `cow_prepare_write`, shared-block observations
  and model-level Context counterparts, with no new native patch. Committed
  RTX 3050 evidence: `cuda_deferred_release_real` 2/2,
  `cuda_paged_kv_ownership_real` 3/3, workspace CPU/CUDA **518 passed, 0 failed,
  67 ignored**, preserved R12.x/R13 regressions and zero-leak lifecycle checks.
  Evidence: `docs/evidence/R14_PAGED_KV_OWNERSHIP/` and
  `docs/R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md`.
- Implemented and validated (R15 + R15.1 corrections):
  additive `GPU_SAFETY_CONTRACT_VERSION = 1` failure classification, bounded
  failure records, scope/process safety observations and terminal process
  latch, failed-operation retention and quarantine-aware Drop, runtime/session/
  store/Context/Model gates (including public Backend/Graph/Plan/Tensor paths
  in R15.1), idempotent counters and wall-clock failure timestamps, plus the
  documented process-restart-only recovery boundary. Historical R15 top-level
  workspace CPU: **524 passed, 0 failed, 67 ignored** (527 aggregate included
  three child-process lines) and RTX 3050 normal-path regressions; R15.1:
  workspace CPU **531 passed, 0 failed, 68 ignored**, strict Clippy/rustfmt,
  RTX 3050 normal-path regressions and failed-operation timestamp test 1/1.
  No hardware fault injection, device-loss/reset, same-process recovery or
  RAMforge adoption is claimed. Evidence: `docs/evidence/R15_NATIVE_OPERATION_SAFETY/`,
  `docs/evidence/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS/`,
  `docs/R15_NATIVE_OPERATION_SAFETY.md` and
  `docs/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md`.
- Implemented and real-CUDA-validated (2026-12-19):
  callback-scoped CUDA expert demand streaming with synchronous targeted H2D
  upload and callback-window bind/replace/rollback/cleanup, plus native
  CPU/CUDA routed-expert model-storage fallback counters (patch 0013).
  RTX 3050 F32 `tiny-qwen2moe`: `cuda_expert_demand_streaming_real` **3/3**
  (4 windows, GPU parity `0`, CPU parity `0.000015847385`, corruption diff
  `0.04974506`, 27 external consumptions, partial fallback 13 -> 25 with
  external consumption unchanged at 2), R12.3 `cuda_expert_streaming_real`
  **4/4**, CPU `streaming_execution` **12/12**. See
  `docs/CUDA_EXPERT_DEMAND_STREAMING.md` and
  `docs/evidence/NIGHT_CUDA_DEMAND_STREAMING_2026-12-19/`.
- Implemented and native-GPU-validated (R12.1 + R12.1.1):
  `forge_core::gpu::backend` explicit R12.0↔ggml device identity mapping via
  PCI bus id, resource ownership/interoperability contract (no external device
  pointer import, no shared streams/events, explicit copy bridge), owned
  `GpuGgmlSession` with synchronization/drop semantics, safe host-buffer↔tensor
  bridges, and `scripts/cuda_backend_check.py`/extended
  `scripts/setup-native-cuda.sh` (inspect/check/build/verify-artifact/
  verify-load/runtime-smoke/clean-build + expected-hash check). R12.1.1 found
  a pre-existing extracted CUDA 13.5.37 + CMake 4.5.1 toolchain in user cache
  (no installation), verified CUDA Runtime 1 MiB allocation/transfer/sync,
  built the pinned tree + eight patches cleanly in an isolated checkout,
  verified the artifact (`libggml-cuda.so.0.25.1` SHA-256 `1a1f6d7b...`),
  loaded `CUDA0`/CPU, and executed real ggml CUDA F32 matmul on the RTX 3050
  with CPU reference parity (`max_abs_diff=2.4e-7` proof, `3.34e-6`
  benchmark), repeated operations, synchronization and zero-leak cleanup.
  Evidence: `docs/evidence/R12_1_1_CUDA_ENABLEMENT/` (plus historical R12.1
  blocker evidence).
- Implemented and real-CUDA-validated (R12.4):
  `forge_core::gpu::paged_kv` `GpuPagedKv` and model-level
  `Context::gpu_paged_kv_*` using the shared `native_streaming` registry and
  patch 0011 external-device paged KV procs/custom ops. Direct native CUDA
  store and attention kernels read/write caller-owned external device K/V
  pages through the bound block table with zero payload staging copies.
  Validated on the RTX 3050: standalone F32/F16/BF16 GQA parity (`2.4e-7`/
  `2.6e-4`/`2.4e-3`), append/lifecycle and remap/corruption proof; real
  `tiny-qwen2moe` F32/F16/BF16 model prefill/decode/page-boundary append
  (parity <= `1.55e-5`), multi-sequence/COW/error coverage; real Qwen2.5-1.5B
  Q4_0 behavioral/remapping/corruption validation (exact `0.0` remapped logits,
  argmax/top-k parity within baseline attention-path spread, corruption change
  `13.0`); benchmark store/attention medians with parity `3.6e-7`, zero
  payload copy and zero-leak cleanup. Evidence:
  `docs/evidence/R12_4_CUDA_PAGED_KV_ATTENTION/` and
  `docs/R12_4_CUDA_PAGED_KV_ATTENTION.md`.
- Implemented and real-CUDA-validated (R12.3):
  `forge_core::gpu::expert` `GpuExpertStreaming` and model-level
  `Context::gpu_expert_*` using the shared `native_streaming` registry and
  patch 0010 external expert pointer tables. Direct native CUDA `MUL_MAT_ID`
  consumption is validated on the RTX 3050 for immutable F32 routed experts,
  including real `tiny-qwen2moe` model decode (GPU parity `0`, CPU parity
  `1.5847385e-5`), in-place external overwrite proof, atomic group replacement
  including bounded model-level replacement, shared immutable owner views
  across sessions, lease/deferred-release/zero-leak cleanup. Evidence:
  `docs/evidence/R12_3_CUDA_EXPERT_STREAMING/` and
  `docs/R12_3_CUDA_EXPERT_STREAMING.md`. At R12.3 time CUDA paged KV (R12.4)
  remained unsupported (later added above).
- Implemented and real-CUDA-validated (R12.2):
  `forge_core::native_streaming` shared resource registry/lifecycle and
  `forge_core::GpuDenseStreaming` external CUDA dense-weight registration,
  binding/replacement/generation checks, shared-read/operation leases,
  direct native `MUL_MAT` consumption with zero staging copy, observations,
  deferred release and shutdown. Native patch 0009 adds non-owning
  `ggml_backend_cuda_buffer_from_device_ptr`; clean artifact SHA-256
  `bf38e9f0d7446229bd17dabda22918f7675bde43db00c974827dca983687b34e` on the
  clean nine-patch build. RTX 3050 proof/benchmark, 2 real dense tests,
  capability matrix and logs are under
  `docs/evidence/R12_2_CUDA_DENSE_STREAMING/`; supported scope is contiguous
  rank-2 F32 `blk.N.*.weight`/`output.weight` only. At R12.2 time CUDA experts
  (R12.3, later added above) and CUDA paged KV (R12.4) remained unsupported. See
  `docs/R12_2_CUDA_DENSE_STREAMING.md` and
  `docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md`.
- Implemented and real CUDA driver-validated (R12.0): provider-neutral
  `forge_core::gpu` foundation plus `forge-staging` dynamic CUDA driver layer
  (`GPU_RUNTIME_CONTRACT_VERSION = 1`): device discovery/init, CPU host device,
  pageable/pinned/device allocations, external host registration, opaque
  runtime-minted device views, default/user streams, events/fences with
  transitive stream-wait ordering, async pinned H2D/D2H/D2D, sync pageable H2D/
  D2H and H2H, lease/binding tables, deferred drop/strict Busy release,
  observations and shutdown draining. Real RTX 3050 GPU validation: 7 opt-in
  CUDA driver tests pass; benchmark evidence under
  `docs/evidence/R12_0_GPU_FOUNDATION/`. No dense/expert/paged-KV CUDA
  execution or full GPU model inference is claimed; the pinned ggml CUDA
  backend build/load/real F32 compute was subsequently validated in R12.1.1.
- Implemented, hardware/opt-in dependent: static GPU offload configuration,
  CUDA layer staging/transfer lifecycle, bounded node-dispatch/mincore
  observation, scheduler trace and expert-routing observation; R12.0 real
  CUDA driver runtime validation (allocations, external registration, views,
  streams/events/fences, transfers, leases/bindings, deferred/shutdown
  behavior and benchmark evidence) is recorded in
  `docs/R12_0_GPU_ARCHITECTURE.md` and requires `libcuda.so` plus a CUDA GPU.
  Recorded CUDA/Vulkan/multi-device model validation is documented in
  `docs/PROJECT_STATE.md` and `docs/NATIVE.md`; it requires matching native
  builds and runtime libraries and is not claimed by ordinary CPU CI.
- Foundation consolidation: `docs/API_COMPATIBILITY.md` defines the public /
  advanced / internal surface, semver, error, feature, release and MSRV
  (`1.88`) policies plus `CHANGELOG.md`; `Context` is split into focused
  internal modules (`context/{trace,dispatch,staging,expert}.rs`) with stable
  public paths; `forge-sys` now requires the patched headers unconditionally,
  verifies every bound symbol declaration, compiles a C ABI probe against the
  pinned headers and enforces generated compile-time layout/constant
  assertions. Host expert FFI/callback exception and allocation paths are
  hardened.
- Committed historical verification baselines (not rerun by this documentation
  reconciliation): R12.4 workspace CPU/CUDA **511 passed, 0 failed, 59 ignored**
  (real `cuda_paged_kv_real` 5/5, CPU contract 2/2); R13 workspace CPU/CUDA
  **514 passed, 0 failed, 62 ignored** (`cuda_async_real` 3/3,
  `cuda_async_cpu_contract` 3/3); R14 workspace CPU/CUDA **518 passed, 0 failed,
  67 ignored** (`cuda_deferred_release_real` 2/2,
  `cuda_paged_kv_ownership_real` 3/3, CPU contract tests 6/6 across the two
  contract binaries). Each milestone also recorded strict
  Clippy/fmt/rustdoc/docs/fixtures, MSRV 1.88, native pin/patch replay, clean
  CUDA artifact/load and preserved earlier regressions as detailed under
  `docs/evidence/R12_4_CUDA_PAGED_KV_ATTENTION/`,
  `docs/evidence/R13_CUDA_ASYNC_EXECUTION/`,
  `docs/evidence/R14_PAGED_KV_OWNERSHIP/` and `docs/VERIFICATION.md`.
- Deterministic fixtures execute real validation by default: six committed
  synthetic model fixtures (`crates/forge-core/tests/fixtures/gguf/`, including
  R11.9 `tiny-qwen2moe.gguf` and `tiny-gptneox.gguf`) and 28
  structural/malformed GGUF fixtures
  (`crates/forge-core/tests/fixtures/gguf/structural/`); missing prerequisites
  are reported explicitly and never pass silently.
- `scripts/verify.sh` is the single verification entry point; native pin/patch
  integrity is checked by `scripts/verify-native-pin.sh`; CPU CI workflows are
  in `.github/workflows/ci.yml` (optional CUDA workflow in `cuda.yml`) and now
  include an MSRV job. Hosted CPU CI (docs/fixtures, CPU native build/lint/tests,
  MSRV) passed on forgeCORE `113d30f`; the CUDA workflow remains manual.
- Remaining deferred work is recorded honestly in the roadmap: R13 adds the
  explicit CUDA event/fence interop, async operation handles and targeted waits,
  R14 adds deferred-release completion plus paged-KV D2D copy/fork/COW, and R15
  adds native operation-safety containment/retention/observability (with R15.1
  corrections), but there is still no overlapped scheduler, in-flight CUDA
  cancellation, shared stream/event adoption, full arbitrary-model GPU
  streaming/inference, quantized async expert/paged-KV parity, backend-neutral
  model-level tier manager, and no release tag/published crates. CUDA hardware
  fault injection, device-loss/reset and hardware-validated recovery claims
  remain outside the recorded evidence. Deterministic `tiny-qwen2moe.gguf`
  covers all three streaming classes and real dense+paged Qwen2.5-1.5B plus real
  dense+experts DeepSeek-Coder-V2-Lite are validated separately; real-model
  all-three remains limited by the MLA/scope constraints in the milestone
  documents. R16/R17 roadmap workstreams remain not started.
