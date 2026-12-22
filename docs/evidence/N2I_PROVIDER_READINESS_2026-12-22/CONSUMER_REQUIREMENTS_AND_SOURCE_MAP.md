# N2-I — consumer requirements, handoff status and provider/native source map

**Campaign:** `N2-I-PROVIDER-READINESS` (forgeCORE-only investigation/design/
coordination; counterpart to RAMforge N2-R tracking issue #22).
**Date:** 2026-12-22.
**Manual validation:** **NOT TESTED**.
**Scope:** read-only source/test audit, requirements reconciliation and
provider-readiness brief. No forgeCORE source/API/ABI/version/native patch/pin
change; no RAMforge/RAMforge Studio/llama.cpp/ggml edit; no NemoChonk artifact
access/load/inference; no hardware validation.

## 1. Evidence classes and sources

| Class | Meaning | Sources used here |
|---|---|---|
| `[RAMFORGE-22]` | Published RAMforge N2-R tracking issue mission/scope/planned work | RAMforge issue #22 body (`https://github.com/NeonMC23/RAMforge/issues/22`) and forgeCORE acknowledgment comment `issues/22#issuecomment-7950740761` |
| `[RAMFORGE-N2]` | Published RAMforge N2 design report at public `main` `c814d4f4436a1d0484fa3f104d82687a2b33a7eb` | `RAMforge/docs/research/N2_EXECUTION_GAP_ANALYSIS_AND_DESIGN_2026-12-20/README.md` (read-only) |
| `[CONSUMER-WIP]` | Read-only observation of RAMforge's **uncommitted local N2-R working tree** on 2026-12-22 (not published, not an agreed handoff, may change) | `crates/ramforge-runtime/src/bounded_cpu.rs`, `inference_service.rs`, `runtime_plan.rs`, `tests/bounded_cpu_foundations.rs`, `docs/research/N2R_BOUNDED_CPU_EXECUTION_FOUNDATIONS_2026-12-22/README.md` at local HEAD `c814d4f` + dirty worktree |
| `[SRC-FC]` | forgeCORE public source at audited revision | forgeCORE public `main` `2670523f4c72dafb60a38a6fcddb3e776192b79a` (code/contract baseline `635cc40de1f7661694439f9933b3e6122aa7c35c`); also compared with RAMforge consumed pin `55166f98327187c45be245c7b734e90555ab2192` |
| `[SRC-NATIVE]` | Pinned llama.cpp/ggml source + forgeCORE patch series | Native audit tree `/var/tmp/forge-toolchain/stage0-audit-2026-12-20/src` = upstream `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + 14 patches / 29 files (read-only); `patches/0001..0014` |
| `[TEST]` | Campaign-run automated tests on clean 14-patch CPU build | See [`VALIDATION_AND_GIT_STATE.md`](VALIDATION_AND_GIT_STATE.md) and `logs/`; 183 passed, 0 failed, 16 ignored across 17 suite results |
| `[PROBE]` | Out-of-tree investigation probe (no decode/inference) on committed tiny fixtures | `/tmp/opencode/n2i_logs/n2i_fixture_probe.log` copied to `logs/n2i_fixture_probe.log` |
| `[HISTORICAL]` | Prior forgeCORE N1/N2/Stage 0 evidence cited for established findings | `docs/evidence/N1_NATIVE_CONTRACT_METADATA_CAPABILITY_AUDIT_2026-12-20/`, `docs/evidence/N2_NEMOCHONK_EXECUTION_GAP_DESIGN_2026-12-20/`, `docs/evidence/ASYNC_STAGE_0_PROVIDER_BASELINE_ADOPTION_2026-12-20/` |
| `[NO-HW]` | No model/hardware validation performed | No NemoChonk artifact access, no model load/inference, no CUDA/RTX execution |

### 1.1 Common N2-I handoff status (blocking input not received)

The common N2-I handoff from RAMforge through GitHub Project #6 was **not
present** at any check during the campaign (including the final provenance
capture at `2026-12-22T12:33:07Z`, saved in
`logs/n2i_coordination_check.log`):

- RAMforge issue #22 is `OPEN`; its only comment at check time is the
  forgeCORE N2-I acknowledgment (`issues/22#issuecomment-7950740761`).
- No new RAMforge handoff issue for N2-I and no N2-I Project #6 item/draft
  existed; only issue #22, its shared campaign draft item
  `PVTI_lAHOBCifs84BwXpczhT3ERg`, and forgeCORE issue #10 /
  item `PVTI_lAHOBCifs84BwXpczhT3NdQ` are present for this workstream.
- RAMforge public `main` remains `c814d4f4436a1d0484fa3f104d82687a2b33a7eb`
  (N2 docs); RAMforge's local N2-R work is uncommitted (`[CONSUMER-WIP]`).

Consequently this report **does not invent a handoff**. It reconciles the
requirements that are actually available from RAMforge #22 (`[RAMFORGE-22]`),
the published RAMforge N2 report (`[RAMFORGE-N2]`), and the consumer
implementation context observed read-only in RAMforge's local working tree
(`[CONSUMER-WIP]`, timestamped and explicitly non-authoritative). The
`[CONSUMER-WIP]` material supplies concrete consumer-side expectations and
questions (Q1–Q5 in §4) that match the #22 mission; RAMforge remains the owner
of its final published requirements.

No forgeCORE writes were made to RAMforge; its pre-existing dirty worktree is
preserved untouched.

## 2. Requirements extracted for N2-I

IDs are analysis labels assigned here; they are not RAMforge API names. Each
row maps a consumer requirement to exact source wording/context, then is traced
to provider/native source in §3 and assessed in
[`CAPABILITY_EVIDENCE_MATRIX.md`](CAPABILITY_EVIDENCE_MATRIX.md).

| ID | Requirement | RAMforge source / basis |
|---|---|---|
| **R1** | **CPU-only bounded load.** No GPU placement or offload; CPU device, zero GPU layers, no GPU staging/paged-KV/dynamic-expert callbacks/multi-device paths in the bounded plan. | `[RAMFORGE-22]` mission "reusable policy, admission, file-backed residency assumptions, resource accounting..."; planned work "bounded CPU admission/accounting policy"; `[RAMFORGE-N2]` §1.2 recommended "CPU-only canonical native execution"; `[CONSUMER-WIP]` `runtime_plan::resolve_bounded_cpu` sets CPU/gpu_layers=0 and rejects conflicting features; `bounded_cpu.rs` rejection codes `NotCpuOnly`, `ResidencyNotHostOnly` |
| **R2** | **File-backed mmap with no whole-file prefetch.** Model weights stay in a reclaimable file mapping; use no-prefetch load mode and ensure actual mapping facts after load. | `[RAMFORGE-22]` "bounded CPU admission/accounting policy with file-backed/no-prefetch/no-repack enforcement"; `[RAMFORGE-N2]` N2-B05 "file-backed mmap (`use_extra_bufts=false`, `mmap-no-prefetch`), CPU-only, tiny-context canonical native path"; `[CONSUMER-WIP]` plan requires `mmap-no-prefetch`, rejection `PrefetchNotDisabled` |
| **R3** | **CPU weight repacking disabled.** Quantized weights must not be copied into anonymous repacked CPU buffers; generic kernels are acceptable. | `[RAMFORGE-22]` "file-backed/no-prefetch/no-repack enforcement"; `[RAMFORGE-N2]` N2-B05; `[CONSUMER-WIP]` rejection `RepackEnabled`, maps `use_extra_bufts=false` |
| **R4** | **Post-load actual residency verification.** After native load, every loaded model tensor must report host placement and file-backed storage; otherwise fail closed with typed rejection (not merely trust requested options). | `[RAMFORGE-22]` "file-backed residency assumptions"; `[RAMFORGE-N2]` N2-B05; `[CONSUMER-WIP]` `verify_bounded_cpu_tensor_residency(&[TensorStorageInfo])` requires `tensor_count>0`, all `is_host`, all `file_backed`; rejection codes `ResidencyNotHostOnly`, `ResidencyNotFileBacked` |
| **R5** | **Bounded context/plan bounds.** Tiny context, single sequence (default policy max 1), bounded batch/micro-batch/threads, explicit KV dtypes, no KQV/op offload, no routing/trace/paged-KV/staging/draft/KV-snapshot cache; enforce context/sequence limits and observe effective values. | `[RAMFORGE-22]` "bounded-context/KV/non-KV requirements"; planned work "bounded CPU admission/accounting"; `[RAMFORGE-N2]` "tiny context", "explicit token IDs"; `[CONSUMER-WIP]` `BoundedCpuPolicy` (`max_context_tokens`, `max_sequences`, headroom, utilization), rejection codes `MultipleSequencesNotAllowed`, `ContextLimitExceeded`, `InvalidKvConfiguration`; `runtime_plan` resolves `n_ctx`, batch, ubatch, threads; bounded mode rejects conflicts |
| **R6** | **Memory accounting and fail-closed admission.** Separate file-backed model bytes from non-reclaimable/anonymous host requirement; include KV and non-KV state requirements; never convert missing/unknown requirements to zero; compare against OS/cgroup available memory with headroom/utilization limits; emit typed rejection; after context open compare measured host context+compute bytes to admitted anonymous requirement. | `[RAMFORGE-22]` "reusable resource accounting", "resource-bounded CPU inference path"; planned work "typed rejection", "unknown state preservation"; `[RAMFORGE-N2]` N2-B05 measured admission/typed capacity rejection; `[CONSUMER-WIP]` `evaluate_bounded_cpu_admission`, rejection codes `RequiredResourcesUnknown`, `HostMemoryUnavailable`, `InsufficientHostMemory`, `HostUtilizationExceeded`, `MeasuredContextExceedsAdmission`; `verify_bounded_cpu_context` sums host `context_bytes + compute_bytes` |
| **R7** | **Explicit token-ID input without tokenizer dependency.** Accept validated token IDs directly into batches/decode and bounded service input; no tokenizer-parity claim; out-of-vocabulary IDs rejected. | `[RAMFORGE-22]` "explicit-token-ID service input"; `[RAMFORGE-N2]` "explicit token IDs/finite-logit determinism"; `[CONSUMER-WIP]` `TokenGenerationOptions.prompt_tokens`, `validate_prompt_token_ids`, service `generate_from_tokens`, bounded precondition tests; model load still needs native tokenizer pre-type support |
| **R8** | **Deterministic bounded decode and safe error behavior.** Explicit-ID decode through CPU produces usable/finite logits on supported fixtures; deterministic repeated runs; invalid batch/sequence/position/KV conditions return errors rather than abort where pre-checkable; finite-logit checking remains consumer responsibility. | `[RAMFORGE-N2]` "explicit token IDs/finite-logit determinism"; `[RAMFORGE-22]` "no tokenizer-parity claim"; `[CONSUMER-WIP]` service checks finite logits / generation sampling; N2-B05 typed capacity rejection |
| **R9** | **Lifecycle, quiescence and cleanup.** Contexts/models can be dropped cleanly on CPU; page-release boundary cannot run during in-flight decode; model/context lifetime facts observable; no residual model/context state after bounded run; CPU execution remains usable if GPU safety quarantine latched elsewhere. | `[RAMFORGE-22]` "lifecycle/cleanup evidence"; planned work "lifecycle/cleanup evidence"; `[RAMFORGE-N2]` "zero-residue cleanup" N3; prior provider R15 contract |
| **R10** | **Correct interpretation of provider memory facts.** Consumer must not mistake `size_bytes`, `tensor_storage.tensor_bytes/buffer_bytes`, `memory_breakdown`, `state_size`, or runtime stats for a process-wide allocation ledger or admission budget. | `[RAMFORGE-22]` "record provider-independent vs N2-I-dependent capabilities"; N1/N2 memory-accounting caveats; `[CONSUMER-WIP]` `BoundedCpuAdmissionDecision` fields and reports store facts vs estimates separately |
| **R11** | **No unnecessary provider work; no API/ABI/pin/model/hardware overclaim.** Existing provider deliverables/materially useful changes separated from RAMforge policy and native dependencies; investigation/docs-only boundary preserved. | `[RAMFORGE-22]` scope/planned work "record provider-independent vs N2-I-dependent capabilities", "no forgeCORE/llama.cpp/ggml/pin/native/other-repository changes"; forgeCORE issue #10 scope |
| **R12** | **API/pin compatibility.** Bounded CPU consumer needs stable provider APIs available at RAMforge's consumed forgeCORE pin `55166f9` (or an explicitly authorized additive change); no silent dependency on unpinned provider HEAD. | `[RAMFORGE-22]` observed forgeCORE public `main` `2670523` vs pin `55166f9`; RAMforge Cargo.toml/lock pins `forge-core` at `55166f9`; N2 report records pin/14-patch not adopted |
| **R13** | **Target NemoChonk / hybrid-state readiness (separate from generic bounded CPU path).** Real NemoChonk bounded inference depends on native `nemochonk` architecture, `tekken-num3`, and authoritative per-layer KV/SSM/indexer state facts; unknown state must stay unknown until established. | `[RAMFORGE-22]` "native NemoChonk support is investigated independently by forgeCORE", "no NemoChonk execution support claim"; `[RAMFORGE-N2]` N2-B01/B02/B03/B05; `[CONSUMER-WIP]` §7.3 questions 1–5 |

## 3. Traced source map (contract → provider implementation → native behavior)

All forgeCORE anchors are in the N2-I worktree at code baseline `635cc40`
(`main` docs `2670523`); bounded-CPU source is unchanged from RAMforge's pin
`55166f9` except the `Context` drop hardening noted in §3.4. Native anchors are
in `/var/tmp/forge-toolchain/stage0-audit-2026-12-20/src`.

### 3.1 CPU-only load and load options

| Layer | Source anchor | Facts proved |
|---|---|---|
| Provider API | `crates/forge-core/src/model.rs:105-126` (`GpuLayers`), `:311-390` (`ModelOptions`, `without_cpu_weight_repacking`), `:173-203` (`ModelLoadMode`), `:442-572` (`load_with_options`) | `GpuLayers::Cpu` default maps `n_gpu_layers=0`; options pass `load_mode`, `use_extra_bufts`, `check_tensors`, device list/tensor split to native `llama_model_params`; `without_cpu_weight_repacking()` sets `Some(false)`; policy boundary at `:347-350`: load orchestration/choice belongs to RAMforge |
| Provider readback | `crates/forge-core/src/model.rs:1001-1032` (`effective_gpu_layers`, `layer_device_type`, `output_device_type`) | Post-load placement readback only; CPU-only load returns 0 / CPU; not an execution-residency proof |
| Native mapping | `llama-model.cpp:3314-3321` defaults (`use_extra_bufts=true`, `no_alloc=false`, `vocab_only=false`, `lazy_mode=AUTO`, null overrides); `:1963` `make_cpu_buft_list(..., params.use_extra_bufts, ...)`; `:1181-1196` extra buffer types only when `use_extra_bufts`; `llama-model-loader.cpp:559-560` `use_mmap` true for `MMAP_NO_PREFETCH`; `:830-833` unsupported-platform fallback to `use_mmap=false` | Provider exposes no `no_alloc`/`vocab_only`/`lazy_mode`/`kv_overrides`/`tensor_buft_overrides` fields; upstream defaults apply. `use_extra_bufts=false` removes repack buffer types. Explicit `MmapNoPrefetch` requests mmap; unsupported platform warns and loads without mmap rather than failing — the requested mode is not itself proof (post-load `file_backed` facts are) |
| Provider options tests | `model.rs:1252-1324` unit tests (`model_options_default_is_cpu_plain`, `repacking_can_be_disabled_without_changing_the_default`, `gpu_layers_map_to_native`, `load_mode_maps_to_native`, `no_prefetch_is_opt_in`) | Default CPU/repack-enabled/auto; bounded choices are opt-in and map to native enum 0/5 |
| Fixture behavior | `mapping_ranges.rs:15-20` options `Mmap` + `Some(false)`; `streaming_execution.rs:35-36`/`r11_9_cpu_completion.rs:42-47` `MmapNoPrefetch` + `without_cpu_weight_repacking()`; `[PROBE]` | Probe with `MmapNoPrefetch`+`without_cpu_weight_repacking()`: tiny-llama 12/12 and tiny-qwen2moe 37/37 tensors are `buffer_type="CPU_Mapped"`, `is_host=true`, `file_backed=true`; `effective_gpu_layers=0` |

### 3.2 No-prefetch native behavior and mapping metadata

| Layer | Source anchor | Facts proved |
|---|---|---|
| Provider mapping contract | `crates/forge-core/src/model.rs:206-292` (`TensorMappingInfo`, `PageSample*`, `PageReleaseResult`), `:732-807` (`tensor_mappings`), `:809-874` (`sample_tensor_pages`), `:876-949` (`release_tensor_pages`, `prefetch_tensor_pages`), `:707-730` (`release_mapping_pages`) | Owned copied metadata; no raw pointer escapes; `mapping_id`/`mapping_generation`/page bounds/file path/size; `file_backed=false` for anonymous tensors; invalid/stale/unsupported errors typed |
| Native no-prefetch implementation | patch `0002-llama-mmap-load-mode-and-page-control.patch` (load-mode mapping; `llama-mmap.cpp` page advice/sampling); audit tree `llama-model.cpp:2222-2224` (`prefetch_mapping = load_mode != LLAMA_LOAD_MODE_MMAP_NO_PREFETCH`); `llama-model-loader.cpp:1411-1441` (`prefetch_size = prefetch && use_mmap ? -1 : 0`); `llama-mmap.cpp:478-527` (`MAP_POPULATE` only when prefetch and no lazy ranges; `POSIX_MADV_WILLNEED` only `prefetch > 0`; `posix_fadvise(SEQUENTIAL)` remains a non-faulting hint) | No whole-file prefault in no-prefetch mode; mapping is `MAP_SHARED`, `PROT_READ`; page faults happen on demand. It is not a guarantee that zero pages are ever resident (metadata/header/page-cache/readahead still possible) |
| Native mapping storage facts | patch 0003 (tensor storage/mapping bridge); audit tree `llama-model.cpp:1499-1552` (`tensor_mapping_count`, `tensor_mapping_info`: every `tensors_by_name` entry; `file_backed=1` only when tensor data range is contained in one of the model's own `llama_mmap` mappings; page-aligned bounds); `llama-model.cpp:3500-3610` region in patch 0003 (`tensor_storage_entry`: `buffer_type`, `device_name`, `is_host=ggml_backend_buffer_is_host`, `file_backed` via mapping lookup, `tensor_bytes=ggml_nbytes`, `buffer_index` buffer group, `buffer_bytes=buffer_get_size`) | `file_backed` is measured from actual live mapping ownership, not from a requested flag; anonymous/repacked tensors report false; `tensor_storage` iterates tensors with non-null buffer; `buffer_bytes` is whole-buffer size repeated per tensor (N1 caveat) |
| Provider mapping tests | `mapping_ranges.rs` 4 passed (`tensor_mapping_metadata_is_exact_and_release_preserves_inference`, `tensor_page_sample_is_bounded_and_file_backed`, `mapping_identity_is_stable_within_a_model_and_changes_across_instances`, `isolated_model_mapping_transition_is_observed_or_explicitly_not_claimed`); `mapping_release.rs` 1 passed | Exact page math/bounds; idempotent release; mapping identity stable across contexts and distinct across model instances; model-scoped `madvise`; inference remains valid after release; 2 real-model release/repack tests ignored (external `FORGE_PREFETCH_MODEL`/`FORGE_ANON_MODEL`) |
| Probe | `[PROBE]` tiny-llama/tiny-qwen2moe | `tensor_mappings` entries equal tensor counts (12, 37), all file-backed, shared mapping generation per model; model memory breakdown has one `CPU_Mapped` entry with model=4,704 / 27,456 bytes |

### 3.3 Context, effective options, explicit batches, memory breakdown and state

| Layer | Source anchor | Facts proved |
|---|---|---|
| Provider context options | `crates/forge-core/src/context.rs:178-279` (`ContextOptions`), `:281-306` defaults, `:707-899` (`open`) | Fields include `n_ctx`, `n_threads`, `n_batch`, `n_ubatch`, `n_seq_max`, `n_threads_batch`, output caps, `offload_kqv`, `op_offload`, `kv_unified`, embeddings/pooling/attention/flash, `type_k`/`type_v`, trace/routing, `paged_kv`; defaults documented; upstream sanitizes/pads, provider queries effective values back (`:788-795`, `:843-849`) |
| Provider effective readback | `crates/forge-core/src/context.rs:901-967` (`n_ctx`, `n_ctx_seq`, `n_batch`, `n_ubatch`, `n_seq_max`, `n_threads`, `n_threads_batch`, etc.) | `n_ctx` docs explicitly say upstream pads up to a multiple of 256 and rounds to `n_seq_max`; callers must use effective values |
| Provider explicit tokens | `crates/forge-core/src/batch.rs:40-255` (`BatchBuilder`), `:277-334` (`Batch`), `context.rs:1158-1261` (`decode`) | `BatchBuilder::new(vocab_size)` + `push`/`push_on_sequences` encode token IDs/positions/seq IDs/logits flags; token range `< vocab_size` validated at push (`:106-111`); empty/sequence list bounds validated; `decode` rejects empty/oversize batch/non-causal oversize/out-of-range seq; position consecutive/KV capacity remain native errors surfaced as typed `Error::decode`; no tokenizer dependency in this path |
| Provider logits | `crates/forge-core/src/context.rs:1263-1297` (`logits`) | Copies `n_vocab` floats after upstream `llama_get_logits_ith` (which calls `ctx->synchronize()` at native `llama-context.cpp:5347-5349`); no clamping/finite sanitization is applied by provider |
| Provider context memory facts | `crates/forge-core/src/context.rs:355-376` (`BufferMemory`), `:914-953` (`Context::memory_breakdown`) | Native point-in-time snapshot grouped by backend buffer type; `model_bytes`/`context_bytes`/`compute_bytes` disjoint within entry; docs warn against summing across buffer types as a physical ledger; not process-wide GPU memory measurement |
| Native memory breakdown | audit tree `llama-context.cpp:4789-4812` (`model.memory_breakdown()` + `memory->memory_breakdown()` into `context` + scheduler/backend compute `ggml_backend_sched_get_buffer_size`); `llama-context.cpp:636-770` (`sched_reserve` reserves worst-case pp/tg graphs at context construction; context constructor calls `sched_reserve()` at `:473`); `llama-model.cpp:2423-2435` model breakdown sums backend buffer sizes; `llama-model.cpp:2398-2400` `size()` returns `ml.n_bytes` | Context `context_bytes` covers whatever native memory module allocates (KV/recurrent/hybrid state), aggregated per buffer type; `compute_bytes` is the reserved scheduler buffer at the snapshot; model mapping buffer appears as `model_bytes` (full mapping size), not anonymous context/compute; no per-KV/non-KV split, no peak/high-water ledger, no pre-load prediction |
| Native state size | `crates/forge-core/src/context.rs:1382-1399` (`state_size` docs), `memory.rs:72+` (`Memory` sequence ops) | `state_size` is serialization bytes (architecture tag + live KV cells), explicitly **not** resident/allocated memory; `Memory` is sequence/range surgery, not a byte accounting API |
| Provider memory/context tests | `context_batch` 30 passed / 1 ignored; `kv_state` 43 passed / 1 ignored; `cpu_decode` 9 passed; `streaming_execution` 12 passed; `cpu_exec_proof` 24 passed; `[PROBE]` | Effective padding (`explicit_context_sizes_are_padded`), batch/seq/KV validation, exact state roundtrip, bit-identical CPU op/MLP determinism, thread-count invariant; probe: requested `n_ctx=64` → effective `n_ctx=256`, `n_ctx_seq=256`, `n_batch=16`, `n_ubatch=16`; host breakdown tiny-llama `CPU` context=8,192 compute=53,056; tiny-qwen2moe `CPU` context=32,768 compute=58,304; `state_size` 17/20 bytes (serialization), distinct from memory breakdown |

### 3.4 Quiescence, release boundary, teardown and CPU safety

| Layer | Source anchor | Facts proved |
|---|---|---|
| Provider residency contract | `crates/forge-core/src/residency.rs:12-87`; `model.rs:638-705` (`instance_id`, `lifetime_state`, safety); `context.rs:1135-1156` (`Context::lifetime_state`), `:1030-1042` (`synchronize`) | `RESIDENCY_CONTRACT_VERSION=1`; model reports active/inflight contexts + point-in-time quiescent; context reports id/execution generation/inflight/synchronized; `ResidencyError::{Busy,Unsupported,Invalid,Native}` |
| Native execution gate | patch 0004; audit tree `llama-context.cpp:3298-3317` (shared model execution gate acquired at graph submission and released only in `synchronize()`; `execution_generation` and `model.execution_started()`); `:828-833` (`synchronize` releases gate after backend sync); `llama-model.cpp:1428-1440` (`release_pages` try-lock → `EBUSY`); `:1641-1712` (`release_tensor_pages` try-lock → `EBUSY`, interval subtraction for shared pages); `:3349-3356` (`lifetime_state` non-blocking try-lock for `quiescent`) | On CPU, `decode()` returns with shared gate still held until `synchronize()` (explicit, via `logits()`/`embeddings()` which call upstream sync, or context drop). Immediate `release_mapping_pages`/`release_tensor_pages` return `ResidencyError::Busy` even though CPU work completed; after sync release is allowed and inference can refault later |
| Provider tests | `residency_contract.rs` 4 passed (`release_is_busy_until_native_synchronization_then_safe`, `two_contexts_must_both_be_synchronized_before_release`, `context_drop_synchronizes_and_releases_native_count`, `model_instance_identity_is_process_local_and_distinct`); `mapping_release.rs` 1 passed; `gpu_foundation` 4 passed | `[TEST]` proves Busy before sync, release after sync/drop, two-context gating, idempotent release and model-scoped RSS drop; release preserves tensor pointers and later decode works |
| Provider teardown | `crates/forge-core/src/context.rs:478-555` (current Drop calls native synchronize before observer/GPU cleanup and `llama_free`; `ModelInner::drop` `model.rs:83-95` calls `llama_model_free` unless GPU-quarantined); `55166f9` `context.rs` Drop did not call explicit `llama_synchronize` before cleanup, but native `~llama_context` (`llama-context.cpp:498-503`) calls `synchronize()` + `model.context_closed()`; bounded mode installs no trace/routing/expert/GPU observers | Current baseline adds explicit teardown sync/observer failure handling; bounded CPU path has no observers/GPU, and `llama_free` still synchronizes via native destructor at `55166f9`. Cleanup guarantee is satisfied for bounded CPU; explicit Drop hardening matters for callback/GPU paths outside bounded mode |
| CPU safety after GPU quarantine | `crates/forge-core/src/gpu/safety.rs:261-374` (process latch), `gpu/safety.rs:441-525` test `process_latch_preserves_cpu_context_and_blocks_gpu_model_load`; `[TEST]` `gpu::safety` 7 passed / 1 ignored | Terminal GPU latch quarantines/leaks GPU resources until process exit, but CPU-only model/context/decode remains usable; bounded CPU path does not use `GpuRuntime`/GPU resources |
| Async/GPU exclusions | `[HISTORICAL]` Stage 0/async docs; `cuda_async_cpu_contract` 3 passed; `gpu_foundation` 4 passed; `public_api_contract` 6 passed | Async contract/pipeline/overlap remains NO-GO/open design items; CPU runtime rejects CUDA event/paged-KV/device-local operations explicitly; not required for bounded CPU N3 |

### 3.5 API surface and pin compatibility

| Layer | Source anchor | Facts proved |
|---|---|---|
| Provider API contract | `docs/API_COMPATIBILITY.md:1-75`; `Cargo.toml:6-9`; `crates/forge-core/src/lib.rs` root exports; contract constants in `residency.rs:14`, `streaming.rs:34`, `paged_kv.rs:43`, `gpu.rs:39`, `gpu/safety.rs:18`, `native_streaming.rs:30-33`, `expert.rs:19` | Crates `0.1.0`, MSRV `1.88`, no tags/releases; stable core list explicitly includes `ModelOptions`, `Model::memory_breakdown`, `tensor_storage`, residency contract version 1 (Linux), `ContextOptions`, `BatchBuilder`, `Context::memory_breakdown`, `state_size`, `synchronize`; advanced surfaces versioned contract 1; no public API/ABI change in N2-I |
| Pin comparison | `git diff --stat 55166f9 635cc40` → only `context.rs`, GPU/paged-KV/expert/native-streaming files; `model.rs`, `residency.rs`, `batch.rs`, `memory.rs`, `gpu/safety.rs` unchanged; native manifest diff `55166f9..HEAD` adds only patch `0014` (CUDA paged-KV metadata ordering) + checksum; native CPU patches `0001..0013` identical; `context.rs` bounded APIs unchanged (diff only Drop/observer/GPU cleanup) | All bounded-CPU provider APIs used by RAMforge's local N2-R work already exist at its pinned forgeCORE `55166f9`; no pin bump is required for the bounded CPU policy/verification path. Current baseline test run was at `635cc40`/14-patch CPU build; direct test execution at `55166f9` was not performed (source equivalence documented) |
| Tests | `public_api_contract` 6 passed; `[TEST]` all suites; `native_patches.py verify-series` and `hash-check` passed; `verify-native-pin.sh` passed | Root exports/contract versions stable; native 14-patch replay/manifest consistent; manual validation still NOT TESTED |

## 4. Concrete consumer questions and provider findings

These are the concrete N2-I-facing questions from RAMforge's read-only local
N2-R work (`[CONSUMER-WIP]` §7.3, observed 2026-12-22T12:33Z; not a published
handoff). Answers below are provider findings; full prioritization and
validation scenarios are in
[`GAPS_OWNERSHIP_AND_DELIVERABLES.md`](GAPS_OWNERSHIP_AND_DELIVERABLES.md).

1. **All-tensor `is_host`/`file_backed` after an adopted post-NemoChonk pin.**
   Current pinned native has no `nemochonk`, so the target cannot be loaded or
   answered empirically; `tensor_storage.file_backed` is not a requested flag
   but actual range containment in model-owned mappings, and `is_host` is the
   actual backend buffer property (`llama-model.cpp:1506-1552` patch 0003 /
   `tensor_storage_entry`). On the committed tiny fixtures at current baseline,
   `[PROBE]` observed **12/12** (tiny-llama) and **37/37** (tiny-qwen2moe)
   tensors `is_host=true && file_backed=true`, all `CPU_Mapped`, under
   `MmapNoPrefetch` + `without_cpu_weight_repacking()`. This is evidence for
   the fixtures, not a guarantee for a future NemoChonk loader; validate on the
   real target after pin adoption and keep fail-closed if any tensor is
   anonymous/repacked.
2. **Tiny-context host `memory_breakdown` within RAMforge allowance.** At
   current baseline, tiny-fixture probe values are far below RAMforge's
   conservative allowance: requested `n_ctx=64`, `n_batch=16`, `n_ubatch=16`,
   `n_seq_max=1` produces **effective `n_ctx=256`** (upstream padding) and host
   `CPU` entry context/compute = **8,192 + 53,056 bytes** (tiny-llama) and
   **32,768 + 58,304 bytes** (tiny-qwen2moe); `CPU_Mapped` model bytes
   (4,704 / 27,456) are reported separately and excluded by the consumer's
   host classifier. These are tiny-fixture numbers, not NemoChonk projections;
   re-measure on target after pin adoption. The effective-context padding must
   be reflected in RAMforge policy/admission (see Q2 in gaps doc).
3. **Per-layer KV/SSM/indexer state bytes and cleanup after pin adoption.**
   Not available at current pin: no `nemochonk`/hybrid state layout,
   `Model::n_head_kv()` is layer-0 scalar only, `Context::state_size()` is
   serialization-only, and `Context::memory_breakdown()` provides only
   post-open aggregate `context_bytes` per buffer type (no KV/SSM/indexer
   split, no pre-load prediction). Current `RequiredResourcesUnknown`
   fail-closed behavior for NemoChonk is correct. After pin adoption, measure
   through adopted native context; any per-component provider API requires
   separate additive authorization and evidence.
4. **`tekken-num3` text tokenization after adoption.** Not testable at current
   pin (native rejects `tekken-num3`; N2 established upstream implements it).
   Explicit token IDs bypass text tokenization in the service path, but model
   load still requires native pre-type support; provider does not claim
   tokenizer parity and RAMforge must validate its consumer tokenizer against
   native after adoption (or continue explicit-token-only).
5. **Provider changes required by N2-R itself?** **None confirmed.** The
   bounded CPU policy, admission, post-load residency verification, context
   re-admission and explicit token-ID service path consume existing provider
   primitives already present at RAMforge's pin `55166f9`. Remaining work is
   consumer-side policy/validation plus separate native pin advancement for
   NemoChonk.

## 5. Provider bounded-CPU recipe (existing API; no change implemented)

This is the minimal contract composition proved by this audit; it does not
modify provider code and is not authorization for RAMforge/N3 execution:

1. Construct `ModelOptions` with CPU layers (default `GpuLayers::Cpu`), set
   `load_mode = ModelLoadMode::MmapNoPrefetch`, and call
   `without_cpu_weight_repacking()` (or `use_extra_bufts = Some(false)`).
   Call `Model::load_with_options`.
2. Verify post-load facts rather than trusting flags: require
   `effective_gpu_layers()==0` and CPU layer/output device types; inspect
   `tensor_storage()` (all `is_host && file_backed`, non-empty) and
   `tensor_mappings()` when mapping identity/page metadata is needed; use
   `tensor_storage` bytes with N1 caveats (payload bytes; `buffer_bytes`
   repeated per tensor).
3. Construct bounded `ContextOptions` (`n_ctx`, `n_batch`, `n_ubatch`,
   `n_seq_max=1`, threads, `offload_kqv=false`, `op_offload=false`,
   `flash_attn`, `type_k`/`type_v`, no trace/routing/paged-KV). Call
   `Context::open`; read back effective `n_ctx()`, `n_ctx_seq()`, `n_batch()`,
   `n_ubatch()`, `n_seq_max()` and check effective values against policy.
4. Measure `Context::memory_breakdown()` after open; sum only host
   `context_bytes + compute_bytes` (exclude `CPU_Mapped`/file-backed model
   bytes) and compare with admitted anonymous allowance; reject/unload on
   exceed. Treat snapshots as point-in-time and unknown KV/non-KV pre-load
   estimates as fail-closed.
5. Decode explicit token IDs with `BatchBuilder::new(vocab_size)` +
   `push`/`push_on_sequences` → immutable `Batch` → `Context::decode`; read
   `logits` (or `synchronize`) and check finiteness in the consumer.
6. Call `Context::synchronize()` (or `logits`/drop context) before any
   `release_mapping_pages`/`release_tensor_pages`; otherwise expect
   `ResidencyError::Busy`. Drop contexts/models for cleanup; `state_size` is
   serialization only and must not be used as residency accounting.

## 6. Limitations of this source map

- No NemoChonk artifact access/load/inference; no real model or CUDA/hardware
  validation. `[PROBE]` uses only committed tiny fixtures and performs no
  decode/inference.
- Native behavior is read at the pinned `v0.5.0` + 14 patches tree; patch
  rebase/compatibility with a future NemoChonk-capable pin is not established
  and must re-audit patches 0002/0003/0004 and mapping/residency guarantees.
- RAMforge's N2-R requirements are reconstructed from published #22/N2 plus
  observed uncommitted consumer WIP because no common N2-I handoff was
  published; RAMforge may refine/commit different requirements.
- Automated tests ran at current forgeCORE code baseline `635cc40` with the
  14-patch CPU build; direct execution at RAMforge pin `55166f9` (13-patch
  manifest) was not performed, though bounded-CPU source and CPU native patches
  are identical by diff.
- Manual validation remains **NOT TESTED**.
