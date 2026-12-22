# N2.1 — patch-by-patch reconciliation matrix (14 forgeCORE patches vs target `b13531`)

**Campaign:** `N2.1-NATIVE-BASELINE-ADVANCEMENT-DESIGN` (read-only
investigation/design; issue #11). **Date:** 2026-12-22. **Manual validation:**
**NOT TESTED**. **No patch, pin, manifest or source was modified.**

**Current patch series:** 14 patches / 29 changed files on `v0.5.0`
`7fe450e...` (manifest `patches/native-manifest.json`). **Proposed upstream
target:** `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (upstream tag `b13531`).

## 1. Direct-apply check and conclusion

- `git apply --check` was run for each patch individually against a clean
  checkout of the target in the scratch `/tmp/opencode/llama-cpp-audit` clone:
  **all 14 fail direct application** (log:
  `logs/n21_patch_apply_check.log`). Failures include deleted files
  (`ggml/src/ggml-cpu/iqp.cpp`), moved/changed text anchors
  (`llama-model.cpp`, `llama-context.cpp`, `llama-graph.cpp`,
  `llama-kv-cache.cpp`, `ggml-cuda.cu`, headers), and changed surrounding
  implementations. **All 14 require semantic re-authoring against target
  structure; none should be applied with mechanical merge or dropped.**
- **No patch's forgeCORE-owned behavior has an upstream replacement at the
  target** for the provider API/contract surface: target has no
  `llama_model_*_residency`/`lifetime_state`/`tensor_mapping`/page-release/
  expert-binding/streaming/paged-KV contracts and no CUDA external device/
  expert/paged-KV/event interop procs. Target has *new* internal features
  (model-class `create_memory`, `llama_moe_cache`, internal custom ops, CUDA
  graph/fusion) that require redesigns and semantic-compatibility review.
- **Preserve patch intent and ownership:** patch numbers/summaries should be
  retained in the manifest with updated contents; no forgeCORE behavior may be
  silently removed. Where a target-equivalent internal mechanism exists
  (e.g., `llama_custom_4d` internal ops), adapt the patch to use it while
  preserving the public/provider contract and tests.
- **Suggested implementation order (after separate authorization):**
  core native CPU/provider contracts first (0001, 0002, 0003, 0005 → 0004 CPU
  gate/observer/expert callback → 0006 CPU paged KV → 0007 CPU streaming →
  0008), then CUDA contract group (0009, 0010, 0011, 0012, 0014, 0013 CUDA).
  This permits a meaningful clean CPU build/regression milestone before the
  larger CUDA reconciliation; final manifest/pin adoption still requires all
  adapted patches plus both CPU and declared CUDA validation (or explicit
  deferral decision for CUDA contracts).

## 2. Matrix

Legend: **Disposition** — `Retain/adapt` = same behavior/API, re-authored
into target structure; `Redesign` = behavior intent retained, implementation
must be rebuilt on target mechanisms; `Partial retire` = specific obsolete
hunks removed (no intent lost). **Apply** = direct `git apply --check` result
at target.

| # | Patch / intent / target files | Apply at target | Conflicts and target changes | Disposition / required adaptation | Validation gate |
|---:|---|---|---|---|---|
| **0001** | `0001-ggml-backend-observability-and-expert-hooks.patch` — CPU node-dispatch observer, scheduler abort propagation, `ggml_tensor::expert_data` host expert overrides/consume counters, `ggml_cplan` observer fields, meta backend tensor-size fix. Files: `ggml/include/ggml-cpu.h`, `ggml/include/ggml.h`, `ggml-backend-meta.cpp`, `ggml-backend.cpp`, `ggml-cpu.c`, `ggml-cpu.cpp`, `ggml-cpu/iqp.cpp`, `ggml-cpu/repack.cpp`, `ggml.c` | **Fail** (`iqp.cpp` missing; anchors changed in headers/cpu/backend files) | Target removed `ggml/src/ggml-cpu/iqp.cpp` (`d834d44e6`, tiled refactor); `ggml-cpu.c` MUL_MAT_ID refactored (stock at `:1733`, tiled dispatch `:1871`, `src0_cur` `:1875`); new `tiled/tiled.cpp` reads `src0->data` directly (`:863`, `:963`); graph thread at `:3304` includes fused ops; CPU backend context/proc table changed (`ggml-cpu.cpp:107,260-278,760`); target scheduler callback branch still uses `break` at `ggml-backend.cpp:2452`; `ggml-backend-meta.cpp:438` still references `sizeof(ggml_tensor::padding)`; `ggml_tensor` still has `padding[8]` and `ggml.c:1898` `.padding={0}`; target `ggml-custom` internal op APIs exist | **Retain/adapt + partial retire** (retire `iqp.cpp` hunk only). Keep `expert_data` pointer in the existing 8-byte padding slot (ABI size unchanged) and `ggml_expert_data`; update `ggml.c` initializer; update meta backend to `GGML_TENSOR_SIZE`; add node observer fields/API to target `ggml_cplan`/CPU context/proc table and thread loop; adapt abort propagation in target scheduler (audit new copy/realloc paths); add `expert_data`/counter hooks in stock `ggml_compute_forward_mul_mat_id` and target `tiled/tiled.cpp` `MUL_MAT_ID` path (or bypass tiled when `expert_data` active) plus `repack.cpp:4782/4873`; ensure no double count and fused ops cannot bypass external override/counters | `ggml-cpu` unit/external expert tests; compile + test target-tiled/repack paths; check `GGML_TENSOR_SIZE`/forge-sys unaffected; callback/abort tests |
| **0002** | `0002-llama-mmap-load-mode-and-page-control.patch` — `mmap-no-prefetch` load mode, file path, per-mapping `madvise(DONTNEED)` page release/prefetch/mincore sampling helpers, mapping range queries. Files: `llama-mmap.cpp/h`, `llama-model-loader.cpp`, `llama.cpp` (plus enum in 0005) | **Fail** (`llama.cpp:72`, loader/mmap hunks shifted) | Target `llama_file::path()` **already exists** (`llama-mmap.cpp:655`) — drop duplicate; target `llama_mmap::impl` changed (`:706-913`), new `llama_prefetch`/`llama_memory_ranges` (`llama-mmap.cpp:1065-1132`, `llama-mmap.h:91`); loader constructor `use_mmap` at `llama-model-loader.cpp:570`, unsupported fallback `:924`, `init_mappings` `:1598-1625`; target `llama.cpp:55-79` load-mode names; target adds lazy-mode mappings/ranges and `get_mappings`/`lazy_size`; patch enum value is added in 0005 | **Retain/adapt**. Remove duplicate `llama_file::path` hunk; add `advise_pages(_range)`, `prefetch_pages_range`, `sample_pages_range`, `contains_range`, mapping path/metadata to target Linux/macOS/Win32/fallback `impl` (respect target `lazy_ranges`, `mapped_fragments`); add `LLAMA_LOAD_MODE_MMAP_NO_PREFETCH` to target enum/load-mode names; adapt loader `use_mmap` and target model-load prefetch predicate (no bulk prefetch); preserve forgeCORE page-release/sampling semantics and avoid double prefetch with target `llama_prefetch`; document Linux/POSIX constraint | mmap load-mode/pin tests; mapping metadata/release/page sample/identity tests; platform compile/fallback check |
| **0003** | `0003-llama-model-residency-and-expert-contracts.patch` — model instance/execution lifetime gate, memory breakdown bridge, tensor mapping/storage/page release/prefetch/sampling, expert info/binding/slot table and FFI bridge. Files: `llama-model.cpp/h` | **Fail** (`llama-model.cpp:26`, `llama-model.h:738`; major refactor) | Target `llama_model` is now base class (`llama-model.h:820`), per-arch classes inherit `llama_model_base` (`:1138`), model `impl` fields (`llama-model.cpp:1472-1513`), `memory_breakdown` exists (`:2684-2701`), `get_mappings`/`lazy_size`, `create_memory`/`get_memory_layers` moved to model classes (`:3095-3249`), `llama_layer` expanded, `tensors_by_name` remains, context constructor/destructor/execution paths changed (`llama-context.cpp`), target adds `llama_moe_cache` and `get_memory_layers_trunk`; no upstream residency/expert binding contracts | **Retain/adapt**. Re-author provider residency fields in target `llama_model::impl` (or a dedicated provider state attached in `llama-model.cpp`), initialized in `llama_model` ctor/dtor; hook `context_opened/closed`, execution generation/inflight counts in target context ctor/drop/process path; keep `memory_breakdown`/mapping/storage/page APIs and expert tables using target `layers`/`tensors_by_name`/`ggml_tensor` layout; note `tensor_storage`/expert descriptors must account for target new tensor families and `llama_moe_cache`/adapter tensors; ensure model-level memory breakdown remains compatible with target context breakdown's MoE-cache contribution; add mapping metadata bridge over target `pimpl->mappings`/`llama_mmap` helpers from 0002 | Residency/lifetime/mapping/page/expert unit tests; forge-sys ABI; compile against target model classes; no regression to N2-I tiny-fixture residency probes |
| **0004** | `0004-llama-context-runtime-staging-and-expert.patch` — context execution lifetime gate, node-dispatch observer, expert demand/release callback boundary, active expert windows, CUDA layer staging/pooling lifecycle, `llama_context_lifetime_state`, C wrappers, sync/destructor cleanup. Files: `llama-context.cpp/h` | **Fail** (`llama-context.cpp:13`, `llama-context.h:190`; major refactor) | Target `llama_context` rewritten: `process_ubatch` (`llama-context.cpp:2121`), new `llama_process`/`llama_batch_ext`, `decode` (`:2462`), `synchronize` (`:1198`), scheduler reserve/realloc/copy callbacks (`:3451`, `:3509`), `graph_compute` (`:3470`), `llama_moe_cache`, `sched_child`/`ctx_parent`/`ctx_children`, `llama_context` class/fields (`llama-context.h`) and graph-result/callback flow; upstream has no execution gate or provider staging/expert-demand contract; upstream adds `moe_cache` and scheduler `sched_copy_experts` | **Redesign (high)**. Preserve provider API/behavior: add provider execution gate and lifetime fields/methods to target `llama_context`; acquire shared gate around target `process_ubatch`/`graph_compute` path and release only on `synchronize`/drop; ensure parent/child scheduler and `moe_cache` paths do not bypass gate or deadlock; add observer/expert demand callbacks through target `process_ubatch` eval-callback installation and graph reuse (compose with `sched_copy_experts`, `cb_eval`, `sched_graph_realloc`; no callback on cached graph paths unless intended); re-author context destructor sync/quarantine cleanup against target destructor/children order; re-author staging/pooling against target CUDA graph/stream architecture or explicitly stage as a later CUDA-contract phase while keeping API/declaration work intact (do not drop intent); validate callbacks/rollback with target scheduler | Context lifecycle/observers/expert demand tests; target `llama_process`/decode path; `residency_contract`/quiescence; CUDA staging only on CUDA build if claimed |
| **0005** | `0005-llama-public-api-contracts.patch` — public C ABI declarations/structs for residency, mapping, page sample/release, lifetime, node observation, staging, expert boundary; `LLAMA_LOAD_MODE_MMAP_NO_PREFETCH=5`. File: `include/llama.h` | **Fail** (`include/llama.h:594`; shifted ±345 lines) | Target header adds `llama_decay/process/batch_ext`, `moe_cache_size/cpu_share` in context params, removes deprecated aliases (used forge-sys symbols still exist; see ABI doc), adds new enum values `LLAMA_VOCAB_TYPE_PLAMO3=8`, ftype `42/143`, new DFlash/NextN APIs; existing patch names/structs absent upstream; enum load mode has `AUTO..DIRECT_IO`, no `5` | **Retain/adapt**. Re-insert all patch declarations/structs with exact names/fields/order into target `llama.h` sections; add `LLAMA_LOAD_MODE_MMAP_NO_PREFETCH = 5` after target `DIRECT_IO`; ensure target additions do not collide with patch names; keep C ABI contract layout for all provider structs and regenerate forge-sys; add declarations for any adapted patch-native hooks; no public Rust API version change required if wrappers remain compatible | Header compile + forge-sys C ABI probe; public_api_contract tests; verify every added symbol in built library |
| **0006** | `0006-paged-kv-native-execution.patch` — R11.7 external CPU paged-KV: context param `paged_kv`, `llama_paged_kv_*` structs/C API, paged KV block registry/sequence tables/state, paged KV store/attention graph ops, metadata-only KV cache. Files: `include/llama.h`, `llama-context.cpp`, `llama-cparams.h`, `llama-graph.cpp/h`, `llama-kv-cache.cpp/h`, `llama-memory.h`, `llama-model.cpp` (19 KV-cache hunks alone) | **Fail** (`llama-context.cpp:22`, `cparams.h:53`, `graph.cpp:468`, `graph.h:349`, `kv-cache.cpp`, `model.cpp`) | Target memory interface gained `llama_memory_context_i`/`llama_memory_i` transaction methods (`llama-memory.h`), `llama_kv_cache` rewritten (constructor args/name_tag/is_indexer, `llama_kv_cells`, `slot_info`, `llama_kv_cache_context`, rotation/state/read/write), memory creation moved into model classes (`b8cf501`; `create_memory_attn` target `llama-model.cpp:3187`), target graph uses `build_attn_mha`/`build_attn` overloads (`llama-graph.h:1380-1593`), context `process_ubatch`/`llama_process` and `llama_moe_cache`; target adds SWA/DSA/hybrid/K-pool/indexer path; no upstream paged-KV equivalent | **Redesign (high)**. Preserve API/contract/status codes and supported validated scope (llama/qwen2/qwen2moe standard homogeneous attention; reject MLA/SWA/recurrent/indexer/DSA/hybrid/GPU-unsupported combinations explicitly). Add `paged_kv` consistently to target `llama_context_params` (appended after `ctx_other` to preserve upstream prefix ABI) and `llama_cparams`; integrate paged mode into target `llama_kv_cache`/`llama_memory_i` transaction lifecycle (init/prepare/update/apply; avoid target contiguous allocation/rotate paths in paged mode; enforce synchronized state); re-author paged store/attention ops in target graph `build_attn_mha`/`build_attn` rather than old hooks; select paged memory in target `create_memory_attn`/model-class base only for eligible non-SWA/non-hybrid models (coordinate with 0008); re-author context C wrappers around target `llama_context::get_memory`/lifetime gate; preserve paged KV safety/lifecycle tests and typed errors | Full paged-KV unit/integration tests on fixture + target CPU build; cross-check target SWA/MLA rejection; extern C API ABI; no interference with N2-I bounded CPU path |
| **0007** | `0007-streaming-execution-resources.patch` — R11.8 unified native CPU streaming: model-scoped external expert/dense host resource registry/bind/unbind, direct CPU `MUL_MAT`/`MUL_MAT_ID` pointer consumption, KV block observation, context streaming C API/status/lifecycle. Files: `ggml-cpu.c`, `ggml-cpu/iqp.cpp`, `include/llama.h`, `llama-context.cpp/h`, `llama-kv-cache.cpp/h`, `llama-memory.h`, `llama-model.cpp/h` | **Fail** (`ggml-cpu.c:1270`, `iqp.cpp` missing, `include/llama.h`, context/model/kv anchors) | Target CPU `MUL_MAT` at `ggml-cpu.c:1361` and MUL_MAT_ID/tiled/repack changed; `iqp.cpp` deleted; target `ggml-cpu.cpp` custom-op support and tiled/ops paths; `llama_model` model-class refactor; `llama_context`/`llama_kv_cache` rewritten; target MoE cache (`sched_copy_experts`/`llama_moe_cache`) may conflict with external expert pointers; no upstream streaming registry | **Redesign/adapt (high)**. Preserve public streaming contract/API names and semantics. CPU hooks: adapt dense override to target `ggml_compute_forward_mul_mat` and target tiled path (`tiled/tiled.cpp`), expert overrides to target stock/`tiled`/`repack` paths; retire `iqp.cpp` hunks. Model registry: re-author on target `llama_model`/`llama_model_base` and target layer/tensor structure; context binding/gate: integrate with target context execution gate/scheduler and callback-scoped expert rules; KV resource observation: target `llama_kv_cache`/memory interface; ensure external resource pointers not overwritten by target MoE-cache copy callback and no hidden copies; define/validate interaction if `moe_cache_size>0` (may reject bounded/external mode or require exclusion) | CPU streaming unit/expert/dense lifecycle tests; target `streaming_execution` 12 tests equivalent; callback rollback/cleanup; ensure no conflict with target scheduler |
| **0008** | `0008-paged-kv-qwen2moe.patch` — extend paged-KV eligibility to `qwen2moe` standard attention; 2 hunks (`llama-kv-cache.cpp`, `llama-model.cpp`) | **Fail** (`llama-kv-cache.cpp:257`, `llama-model.cpp:2739`) | Target `qwen2moe` model class exists (`src/models/models.h:594`, `src/models/qwen2moe.cpp`), inherits base `create_memory`; target `llama_kv_cache` constructor/eligibility has new fields (SWA/DSA/hybrid/indexer/MoE); old constructor line/arch check gone | **Retain/adapt**; can remain separate or be folded into 0006 with explicit manifest ownership note. Implement eligibility in target `create_memory_attn`/paged-memory selector for `LLM_ARCH_QWEN2MOE` only when target hparams are homogeneous standard attention and no SWA/MLA/recurrent/indexer/hybrid/MoE-cache restrictions; re-verify fixture/native architecture metadata and target rejection semantics | Paged-KV qwen2moe fixture tests; explicit unsupported-arch rejections; no change to N2-R bounded CPU |

## 3. Detailed notes for high-risk patches

### 3.1 Patch 0001/0007/0013 overlap on CPU kernels

The three patches intentionally form one external-consumption mechanism:

- `ggml_tensor::expert_data` (patch 0001) supplies per-expert external host
  slice pointers and `consume_counter` pointers; target still reserves
  `padding[8]` at the end of `ggml_tensor` (`ggml/include/ggml.h:521-553`), so
  replacing it with one pointer keeps `GGML_TENSOR_SIZE` unchanged.
- Patch 0007 adds dense `src0->expert_data[0]` override for `MUL_MAT` and
  external streaming API/lifecycle; patch 0013 adds model-storage fallback
  counters for unbound expert slots.
- Target added a **tiled K-quant MUL_MAT_ID path** (`ggml/src/ggml-cpu/tiled/tiled.cpp:842-1249`) and keeps a **repack MUL_MAT_ID path** (`repack.cpp:4591,4782,4873`). Old `iqp.cpp` is gone. Every path that reads `src0->data` for `MUL_MAT`/`MUL_MAT_ID` must either honor the external override and counter exactly once (`ith == 0`) or explicitly bypass external/tiled optimizations when an override is active. Otherwise an external buffer can be silently ignored or counters missed.
- Target `ggml_compute_forward_mul_mat_id` also applies `dst->src[3]` scale
  (`ggml-cpu.c:1678-1730`); patch hooks must not disturb scale handling or
  increment counters on skipped/zero slots.
- Target CPU fusion (`ggml_cpu_try_fuse_ops` in graph thread
  `ggml-cpu.c:3344-3350`) can change which kernels execute; external
  override/counter correctness must be validated with fusion on/off.
- Target `ggml-backend.cpp` scheduler uses `sched_copy_experts`/MoE cache and
  multiple scheduler paths; patch 0001's abort-propagation change at
  `ggml-backend.cpp:2452` must be propagated through target return paths and
  verified with callback abort tests.

### 3.2 Patch 0004 and target `llama_moe_cache`

Target `llama_context` now optionally constructs `llama_moe_cache`
(`llama-context.cpp:647-650`) when `moe_cache_size > 0`, and always registers
`sched_copy_experts` (`:868-869`; implementation `:3509+`). Patch 0004's expert
demand/release eval callbacks and patch 0010/0013's external CUDA expert
pointers both touch `MUL_MAT_ID` weight consumption. Design requirement:

1. With target default `moe_cache_size=0` and no MoE cache-required tensors,
   provider callback/external expert behavior must remain unchanged; verify
   target's `llama_moe_cache::required(model)` guard (`:649-650`).
2. If a user combines `moe_cache_size>0` with forgeCORE external expert
   pointer/binding APIs, that combination is **not** implied by old contracts
   and must either be explicitly rejected with a typed error or have defined
   copy-callback precedence validated separately. Do not silently let the
   target MoE cache upload/copy over or bypass external expert pointers.
3. Node-dispatch observer and expert callbacks must compose with
   `sched_copy_experts`, `sched_graph_realloc`, `sched` parent/child reuse and
   target `llama_process`/`llama_batch_ext`; callback-scoped mutation must only
   be allowed when the context is sole and in-flight, preserving prior safety.

### 3.3 Patch 0006/0008 target memory transaction model

Target changed memory from direct `llama_kv_cache` calls to
`llama_memory_i` + per-ubatch `llama_memory_context_i` (`llama-memory.h:70-150`,
`llama-kv-cache.cpp:738-...`), with `llama_context::decode` iterating ubatches
and `process_ubatch`. Paged-KV state assumes a single synchronous CPU context
and external fixed block tables; it must not bypass target's new update/apply
flow or leave target's rotation/indexer allocations active. The clean design
is a paged mode branch inside target `llama_kv_cache` (or a dedicated
`llama_memory_i` implementation created by `create_memory_attn` only for
eligible models), using target context's paged metadata hooks and preserving
typed status codes. Validation must include unsupported-combination rejection,
not only happy-path fixture decode; paged mode was validated for `llama`,
`qwen2`, `qwen2moe` homogeneous standard attention only.

### 3.4 CUDA group (0009–0014)

- Target split the monolithic CUDA file: `ggml-cuda.cu` retains buffer
  creation/registration/graph dispatch but `MUL_MAT_ID` lives in
  `ggml-cuda/mm.cu` (`:525` needs-sync, `:560` implementation), fused ops in
  `fusion.cu`, internal ops in `internal-ops.cu/.cuh`, and many kernel files
  under `ggml-cuda/`. All CUDA patch anchors are stale.
- Buffer vtable changed (e.g. `ggml_backend_cuda_buffer_interface` at
  `ggml-cuda.cu:1372` now includes `clear`, `set_tensor_n`, `get_tensor_n`,
  `cpy_tensor_n`; external non-owning buffers must implement these safely or
  reject unsupported operations).
- Target custom op support already has `ggml_custom_4d`,
  `ggml_internal_op_id`, `ggml_cpu_internal_op_supported`, CPU/GPU
  `supports_op` branches (`ggml-cpu.cpp:443-449`,
  `ggml-cuda.cu:2310/4097`). Patch 0011's addition of `ggml_custom_4d_cuda`
  and `cuda_fun` in `ggml_custom_op_params` must preserve target's
  internal-op sentinel (`fun == NULL` + `userdata` ID string!) and size
  `GGML_INTERNAL_OP_PARAMS`/`static_assert`; prefer integrating through
  target custom-op/internal-op dispatch or explicitly re-authoring the
  additive callback field without breaking internal ops. `ggml_custom_4d`
  asserts `fun != NULL || userdata != NULL`; target's `ggml_compute_forward_custom`
  handles null `fun` as internal op. Do not conflate CUDA-only provider custom
  ops with internal-op strings.
- Target CUDA programs may use CUDA graphs, new stream/event management,
  fusion, `ggml_cuda_mul_mat_id_needs_sync`, and `moe_cache`; patch 0010/0013
  must disable incompatible fused/CUDA-graph paths when external expert
  tables or fallback counters are active (preserve previous safety).
- Patch 0014 (`cudaMallocAsync`/`cudaMemcpyAsync`/`cudaFreeAsync` on
  `ctx.stream()`) is meaningful only after patch 0011's paged-KV metadata
  helpers are re-authored; target has its own async allocator/pool
  abstractions and CUDA graph invalidation (`ggml-cuda.cu:...`), so stream
  ordering must be re-verified, not copied.
- Target added `llama_moe_cache` and `sched_copy_experts` (also affects
  patch 0010/0013 interaction); target CUDA `mm.cu` includes new scale/load
  paths (`ggml_cuda_mul_mat_id` signature/format changes).
- CUDA patches are **not required for the first bounded CPU N3 path**, but
  they are part of the forgeCORE public native/provider contract and cannot
  be silently retired. Either complete their re-authoring before pin
  publication or explicitly record a separately authorized deferral with
  public-contract impact review; the recommended plan completes CPU core
  first, then CUDA group before final adoption.

## 4. Patch-level acceptance checklist (for the future authorized migration)

For each patch 0001–0014, before manifest/pin adoption:

- [ ] Re-authored patch applies cleanly to exact target `517de4be6` (`b13531`)
  in manifest order and reproduces the expected changed-file set.
- [ ] Intent/API/ABI behavior and documentation summary match the old patch
  (or documented, authorized redesign); no silent behavior drop.
- [ ] Target-specific interactions audited: `tiled`/`repack`/fusion, model
  classes/`create_memory`, `llama_moe_cache`/`sched_copy_experts`, target
  custom/internal ops, CUDA file split/graph/fusion/stream.
- [ ] Regression evidence recorded (CPU/CUDA build, Rust/contract tests,
  native/patch tests, ABI probe, target fixture tests, lifecycle/cleanup).
- [ ] Any intentionally retired hunk (only `iqp.cpp` obsolete path) is
  documented and its replacement path tested.
