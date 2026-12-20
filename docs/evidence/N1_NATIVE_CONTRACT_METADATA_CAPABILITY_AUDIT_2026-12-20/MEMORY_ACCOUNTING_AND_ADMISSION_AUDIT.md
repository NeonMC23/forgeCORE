# N1 audit — memory accounting facts and admission boundary

**Evidence basis:** `[SOURCE]` inspection of forgeCORE and pinned native source;
`[TEST]` focused CPU tests in this audit (no model load/hardware); `[NO-HW]` no
hardware validation in this audit. No model allocations or inference were
performed.

## 1. Native model/context memory facts exposed by forgeCORE

| Fact / API | Exact source semantics (`[SOURCE]`) | What it is | What it is not / caveats |
|---|---|---|---|
| `Model::n_params()` | `llama_model_n_params` -> `model->n_elements()`; loader accumulates `ggml_nelements(cur)` over every tensor descriptor in main + split GGUF (`llama-model-loader.cpp` 586–594, 652–660, 703–711; `llama-model.cpp` 5251–5253) | Sum of native tensor element counts for the loaded GGUF | Not a model-level parameter taxonomy; not memory bytes; includes all loaded tensors (e.g. non-weight tensors if present); unavailable metadata-only for unsupported architectures |
| `Model::size_bytes()` | `llama_model_size` -> `ml.n_bytes`; loader accumulates `ggml_nbytes(cur)` over every tensor descriptor across shards (`llama-model-loader.cpp` 586–594, 652–660, 703–711; `llama-model.cpp` 5228–5230) | Native tensor payload byte sum using ggml block geometry (for MXFP4 if loaded: native 17-byte block) | **Not file size**, not alignment/padding, not allocated/resident/device memory, not RAMforge estimate; requires native model load; not available for unsupported architecture/NemoChonk; no N1 model-load claim |
| `Model::tensor_storage()` | Native bridge iterates loaded tensors with a buffer; fields: `name`, `buffer_type`, `device_name`, `type_name` (`ggml_type_name` string), `layer` parsed from `blk.N.` prefix, `buffer_index` stable first-seen buffer group, `is_host`, `file_backed`, `tensor_bytes = ggml_nbytes(tensor)`, `tensor_offset` relative to buffer base (or `None`), `buffer_bytes = ggml_backend_buffer_get_size(buffer)` (`llama-model.cpp` 3506–3606; `llama.h` 816–838; `model.rs` 400–417, 1073–1116) | Per-tensor native storage/ownership facts for a loaded model | `tensor_bytes` is payload bytes, not padded/buffer allocation; `buffer_bytes` is the whole buffer size repeated on every tensor in that buffer—do not sum it across tensors; `buffer_index` groups shared buffers; `type_name` is a string, not safe `DType` or block geometry; requires loaded model |
| `Model::layer_staging_plan(layer)` | Filters `tensor_storage()` by `layer == Some(layer)`; sums `tensor_bytes` (`model.rs` 1183–1204) | Payload-byte inventory for `blk.<layer>` tensors | Sum of `tensor_bytes`, not native allocation/padding/repack/compute bytes; only `blk.N.` names are assigned a layer; requires loaded model |
| `Model::memory_breakdown()` | Native `model->memory_breakdown()`: iterates model `ctxs_bufs`; normal path sums `ggml_backend_buffer_get_size`; `no_alloc` path sums `ggml_backend_alloc_ctx_tensors_from_buft_size`; bridge fills `buffer_type`, `device_name`, `model_bytes`, zero `context_bytes`/`compute_bytes` (`llama-model.cpp` 2423–2440, 3474–3504; `model.rs` 1034–1071) | Native model-only allocation breakdown grouped by backend buffer type | Model-only (`context`/`compute` zero); grouped by buffer type, not a process-wide measurement; normal `Model::load` uses allocated buffers (`llama_model_default_params.no_alloc=false`, `llama-model.cpp` 3319); if a future option exposes `no_alloc`, breakdown would use estimated sizes; requires loaded model |
| `Context::memory_breakdown()` | Native `llama_context::memory_breakdown()` adds model breakdown + `memory->memory_breakdown()` (KV/recurrent/hybrid state buffers) + scheduler/backend compute buffer sizes (`no_alloc` path uses `backend_buf_exp_size`); bridge fills `model_bytes`, `context_bytes`, `compute_bytes`, buffer/device names (`llama-context.cpp` 4789–4812, 5926–5960; `context.rs` 355–376, 914–953) | Point-in-time native snapshot of model, context (KV/state), and temporary compute allocation totals grouped by backend buffer type | Fields are disjoint **within one entry**, but entries may share a device; docs explicitly say do not sum across buffer types without understanding native grouping, and it is not a unique physical allocation ledger or process-wide GPU memory measurement (`BufferMemory` docs; `NATIVE.md` 551–554); requires a live context; no per-layer/SSM/indexer geometry |
| `Model::tensor_mappings()` / `sample_tensor_pages()` / `release_tensor_pages()` / `prefetch_tensor_pages()` | Native file-mapping metadata (`file_backed`, `mapping_index`, `mapping_size`, `offset`, `size`, page bounds, mapping id/generation, file path/size) and Linux `mincore`/`madvise` page observations (`model.rs` 206–232, 732–950; `residency.rs`) | File-backed tensor mapping and page-residency/release facts for a loaded model | Not allocated/resident memory totals; `PageSampleStatus` can be Unknown/Unsupported/Stale; `release_tensor_pages` reports `madvise` bytes, not proof RSS dropped; Linux-specific; only file-backed tensors; no host page-cache or SSD capacity/throughput accounting |
| `Context::state_size()` / `seq_state_size()` | Serialized state size (architecture tag + live KV cells) (`context.rs` 1382–1399, 1446–1462) | Exact serialized state byte length | Explicitly **not** allocated/resident/device memory; pinned C API does not report residency here; RAMforge must not mistake it for memory footprint |
| `ContextOptions` KV dtype/context choices | Caller selects `n_ctx`, `n_batch`, `n_ubatch`, `n_seq_max`, `type_k`, `type_v`, `offload_kqv`, `kv_unified`, `paged_kv`, etc. (`context.rs` 192–279) | Native knobs passed to upstream | No native getter for effective KV types (`context.rs` 254–262); no per-layer KV/SSM geometry derivation; policy belongs to RAMforge |
| `GpuDeviceInfo` / `GpuRuntime::device_memory()` | CPU virtual device total/free from `sysconf(_SC_PHYS_PAGES/_SC_AVPHYS_PAGES)` at runtime creation (`gpu_runtime.cpp` 317–333, 1469–1482); CUDA total from `cuDeviceTotalMem` at discovery, free/total refreshed by `cuMemGetInfo` in `refresh_device_memory_locked`/`device_memory` (`gpu_runtime.cpp` 1351–1368, 1492–1530, 1776–1792, 1921–1941; `gpu.rs` 594–656, 1407–1495) | Instantaneous host/device memory totals/free observed by the runtime | CPU virtual device refresh returns early for non-CUDA, so its free/total are a snapshot from runtime creation, not live host availability; CUDA free/total require initialized device/context and reflect `cuMemGetInfo` at query time; not cgroup/available RAM, not SSD/page-cache, not cross-process device usage accounting, not a reservation |
| `GpuRuntimeStats` / `GpuBufferInfo` / `GpuObservation` | Provider-owned/registered byte counters: `current_owned_bytes`, high-water, `current_registered_bytes`, `current_device_bytes`, `current_pinned_bytes`, `current_pageable_bytes`; per-buffer `byte_length`, placement, ownership, `registered_host`, views, release/deferred flags; runtime stats/counters (`gpu.rs` 878–902, 1087–1183; `gpu_runtime.cpp` allocation/release paths) | Provider allocation/registration bookkeeping and resource facts | Only allocations/registrations made through this runtime; not total device usage, not RAMforge budgets/reservations, not native model/context allocations made by libllama, not process-wide |
| `NativeStreamingObservation` / `NativeStreamingState` | Per-resource `byte_size`, placement/ownership, active readers/writers/inflight, consumption/copy counts; aggregate live/bound/copied/deferred/immediate counters (`native_streaming.rs` 63–127) | Registry facts for provider streaming resources | Only resources registered with forgeCORE; not a budget ledger; bytes of external resources are caller-reported/validated against descriptors |
| `GpuExpertUploadReport`, `GpuExpertBufferDescriptor`, `GpuDenseBufferDescriptor`, `GpuPagedKvLayout`/`State` | Expert upload `byte_length` + `host_staging_bytes` (`gpu/expert.rs` 44–58); expert descriptor computes slice bytes from safe `DType` + shape and requires device-local buffer; dense descriptor requires contiguous rank-2 F32; paged layout derives row/block bytes from caller-supplied homogeneous geometry and F32/F16/BF16 K/V (`gpu/paged_kv.rs` 115–217); paged state tracks registered/mapped blocks, metadata transfer bytes, read/write counters, registry state (`gpu/paged_kv.rs` 651–687) | Provider allocation/geometry/counter facts for external streaming resources | `GpuPagedKvLayout` is caller-supplied, not derived from per-layer model metadata; paged layout supports only F32/F16/BF16, homogeneous GQA, head_dim <= 256; expert CUDA validated dtype set excludes MXFP4; no hybrid/SSM/indexer state model; no model-level admission policy |

## 2. What remains outside forgeCORE responsibility

Per the provider/consumer boundary (and explicitly `ModelOptions` docs at
`model.rs` 347–350: "What is *not* decided here: which devices to prefer, how many
layers fit a memory budget, when to evict or re-split, or any multi-GPU
orchestration. That policy belongs to RAMforge; this API only binds the native
knobs"), forgeCORE does **not** own:

1. **Model-level metadata interpretation**: architecture/topology/expert-layout
   semantics, per-layer `head_count_kv` arrays, explicit `key_length`/
   `value_length`, tokenizer/model metadata, hybrid SSM/indexer/hyper-connection
   state, and capability classification for arbitrary GGUF models. RAMforge's
   parser/planner owns this; `docs/GGUF_OWNERSHIP.md` records the split.
2. **Memory estimates and admission**: weight/active-weight/KV/SSM/indexer/
   compute/repack estimates, context-size planning, layer offload fit, host RAM/
   VRAM budgets, reservations, eviction/prefetch policy, multi-device
   orchestration, SSD capacity/page-cache policy, and admission decisions.
3. **Process-wide resource accounting**: total host RAM/cgroup availability,
   other-process GPU usage, page cache, SSD throughput/capacity, cross-repository
   budgets. Provider facts are per-runtime/per-model/per-context native snapshots.
4. **Capability taxonomy / execution preflight**: recognizing metadata, planning
   support, execution preflight, implemented execution and validated execution
   are consumer-level distinctions; forgeCORE provides native facts and explicit
   typed errors for supported APIs, not a RAMforge-style five-level capability
   registry.
5. **Architecture-specific N2 support**: `nemochonk` architecture/hybrid graph,
   MXFP4 routed compute, tokenizer, KV/SSM/indexer state, and native execution
   parity are not implemented at the pin and are not N1 scope.

## 3. Facts vs estimates: practical separation for N1

| Category | forgeCORE role | RAMforge N1 role |
|---|---|---|
| Native tensor payload geometry | `DType`/`QuantFormat`/`block_spec` for supported subset; native `ggml_nbytes` in `Model::size_bytes`/`tensor_storage` for loaded models | Own generic GGUF geometry table including MXFP4 32/17 and all needed formats; compute payload/estimates for arbitrary/unloaded models; validate against on-disk ranges/capacity |
| Loaded-model allocation facts | `Model::memory_breakdown`, `Context::memory_breakdown`, `tensor_storage`, `tensor_mappings`, GPU runtime stats/device memory | Use only when a supported model/context/runtime exists; interpret carefully (buffer-type grouping, snapshot timing, model-only vs context); do not substitute for RAMforge budget/admission |
| Planning/admission | None (policy boundary explicit) | Estimates, budgets, reservations, admission, capability status, fail-closed unsupported/unknown handling |
| External streaming resources | Provider allocation/retention/observation facts for buffers registered with forgeCORE | Own policy/cache/budget; register/observe; do not treat provider stats as global memory ledger |
| Hybrid/per-layer metadata | Not exposed for heterogeneous arrays/SSM/indexer; paged layout caller-supplied homogeneous only | Parse arrays/state metadata, represent unknown/unsupported explicitly, fail-closed preflight |

## 4. Specific accounting caveats to carry into N1 documentation

1. **MXFP4 corrected accounting matches native 17-byte block geometry**
   (`block_mxfp4 = 1 + 16 = 17`, 32 values/block). `forge_core::DType`/
   `QuantFormat`/`gguf::inspect` currently lack MXFP4, so RAMforge must maintain
   its own table; if a future provider adds MXFP4, tests should assert 32/17 and
   consistency with native `ggml_blck_size`/`ggml_type_size` for id 39.
2. **`Model::size_bytes` is a native tensor byte sum**, not file size, padding,
   allocation, residency, or a RAMforge estimate; it is available only after
   native model load. Do not present it as model memory footprint.
3. **`Model::tensor_storage` `tensor_bytes` is payload bytes**; `buffer_bytes` is
   per-buffer allocation repeated across tensors sharing `buffer_index`; do not
   sum `buffer_bytes` across tensors. `layer_staging_plan.total_bytes` sums
   payload bytes, not allocated/padded/repacked/compute bytes.
4. **`BufferMemory` breakdown is grouped by backend buffer type**, fields are
   disjoint within an entry, entries may share a device; do not sum across buffer
   types without native grouping semantics; it is a point-in-time snapshot, not
   a process-wide GPU memory measurement or allocation/deallocation counter.
5. **`Context::state_size` is serialization size**, explicitly not residency.
6. **CPU virtual device memory is a creation-time `sysconf` snapshot** (native
   refresh is CUDA-only); use live host metrics/RAMforge policy for admission.
   CUDA `device_memory` refreshes via `cuMemGetInfo` for an initialized device.
7. **`GpuRuntimeStats` counts only provider runtime allocations/registrations**,
   not libllama model/context allocations or other processes. `Context::
   memory_breakdown` is the native model/context/compute breakdown.
8. **Paged-KV layout bytes are caller-supplied homogeneous geometry**, not
   inferred per-layer metadata; quantized KV/hybrid/SSM/indexer state is not
   modeled by `GpuPagedKvLayout` (F32/F16/BF16 only).
9. **No provider admission API exists**: `GpuRuntime::allocate*`/`register_host`
   attempt allocations and return typed errors; they do not check RAMforge
   budgets or predict fit. RAMforge owns admission.

## 5. Conclusion

forgeCORE exposes useful **native facts** for loaded supported models, contexts,
GPU runtimes and external streaming resources, with clear documented caveats,
and deliberately leaves model metadata interpretation, planning, budgets and
admission to RAMforge. For N1's generalized metadata/admission hardening:

- **No forgeCORE change is required** for RAMforge to implement its own generic
  GGUF metadata/geometry/accounting/admission logic and to represent unknown/
  unsupported state explicitly.
- **Do not use** `forge_core::gguf::inspect` as a universal metadata source for
  MXFP4/Q5_0/unsupported types at this revision; do not use `Model::n_head_kv`/
  `expert_info().n_expert_used` as per-layer facts; do not treat `size_bytes`/
  `tensor_storage`/`memory_breakdown`/runtime stats as admission budgets.
- **Optional future provider work** (MXFP4 geometry in safe DType/QuantFormat/
  GGUF inspector, Q5_0 from_dtype fix, metadata documentation clarity, optional
  per-layer facts) is specified in [`PROPOSED_FOLLOWUPS.md`](PROPOSED_FOLLOWUPS.md)
  and is not authorized or implemented by N1.
