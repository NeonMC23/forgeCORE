# N2.1 — native ABI, `forge-sys` and provider semantic compatibility assessment

**Campaign:** `N2.1-NATIVE-BASELINE-ADVANCEMENT-DESIGN` (forgeCORE-only
read-only investigation/design; tracking issue
[`#11`](https://github.com/NeonMC23/forgeCORE/issues/11), Project #6 item
`PVTI_lAHOBCifs84BwXpczhT4ISo`). **Date:** 2026-12-22. **Manual validation:**
**NOT TESTED**. **No source, API, ABI, pin, manifest, patch, build or version
change was made.**

**Compared revisions:** current pin `v0.5.0`
`7fe450e19305b828c199d602c23a8337aaa1f03b` + existing 14 patches / 29 files
vs proposed target
`517de4be6d22b2a9d6612a384d8d4520ba519cd5` (upstream tag `b13531`), headers
and source read from the read-only scratch clone
`/tmp/opencode/llama-cpp-audit`. C layout values below were produced by
compiling and running probes against the actual headers
(`logs/n21_c_abi_probe_old.log`,
`logs/n21_c_abi_probe_target.log`). This is a source/header audit, not a
claim that the target builds or runs on any machine.

## 1. Separate compatibility verdicts

| Dimension | Verdict at target | What is required in an authorized migration |
|---|---|---|
| **Native C ABI / linkage ("drop-in")** | **NOT drop-in.** Source-compatible only after header/patch work; two C parameter layouts used by forgeCORE drift (`llama_context_params` 160→176 upstream bytes; `ggml_backend_dev_caps` 5→6 bytes) and one enum load mode must be re-added. No upstream-used symbol bound by `forge-sys` was removed (195/195 present). | Re-author patches (incl. public header additions 0005/0006) and update `forge-sys` Rust mirrors, `build.rs` probe specs and layout tests; rebuild `forge-sys` against target headers. |
| **Rust API (`forge-core`)** | **Compatible by design; no public Rust API or contract-version change required for the target migration itself.** Existing wrappers keep their signatures and safe semantics; `ContextOptions`/`ModelOptions` fields and defaults stay unchanged. Raw `forge-sys` is an implementation detail (not a stable direct-consumer surface). | Keep existing safe API; update only raw mirrors/probe internals; do not add public fields (e.g. `DeviceCaps`/new `ContextOptions`) without separate API review. Recompile/revalidate all wrappers against adapted native declarations. |
| **Provider semantic compatibility** | **NOT automatic; semantic re-authoring required for most patches.** Target rewrote model classes/memory creation, context decode/scheduler, KV/memory transactions, CUDA file layout, custom/internal ops and added an optional MoE cache. All 14 old patches fail direct apply. | Preserve each patch's ownership/contract intent (residency, mapping, expert boundary, paged-KV, streaming, CUDA interop, safety gates) inside target structures; validate each interaction listed in [`PATCH_RECONCILIATION_MATRIX.md`](PATCH_RECONCILIATION_MATRIX.md). |

**Bottom line:** target `517de4be6` is usable as the future native baseline
only through an authorized migration that adapts all 14 patches and the
`forge-sys` ABI mirrors. It is not an "apply and rebuild unchanged" upgrade.
The safe `forge-core` contract surface can remain unchanged, but every native
patch implementation must be re-authored and re-validated. This document
identifies the exact drift; it makes no claim that the adapted series has been
built or tested.

---

## 2. Symbol compatibility (`forge-sys` bound functions)

Extraction from `crates/forge-sys/src/lib.rs` `extern "C"` blocks: **275**
declared `llama_*`/`ggml_*` functions. Cross-check against all target public
headers (`include/llama.h` and `ggml/include/*.h` at `517de4be6`):

| Check | Count | Result |
|---|---:|---|
| Declared functions present in target public headers | **195** | No upstream-used `forge-sys` function was removed/renamed |
| Declared functions absent from target public headers | **80** | Every one is mentioned in the current forgeCORE patch series; all 80 are forgeCORE patch-added C APIs to be re-declared by adapted patches |
| Absent functions not found in patches | **0** | none |
| Patch-added API name collisions in target public headers | **0** | checked key terms: `paged_kv`, `llama_stream_`, `stream_resource`, `lifetime_state`, `expert_fallback`, `expert_binding`, `tensor_mapping`, `page_release`, `residency`, `record_event`, `stream_wait_event`, `custom_4d_cuda` |

Raw log: `logs/n21_forge_sys_symbol_check.log` (includes the 80 names).
Representative patch-added APIs that must be preserved include model
residency/mapping/page functions, model/context lifetime state,
expert info/binding/demand/fallback functions, paged-KV configure/register/
sequence/copy/state functions, unified streaming registration/binding/state
functions, node-dispatch observer hooks and CUDA external-device/paged-KV/
event/staging functions.

Upstream declarations used by `forge-sys` remain available at target even
where deprecated, e.g. `llama_decode`/`llama_encode`, `llama_batch`
(`llama_batch_ext` is added alongside), `llama_get_logits_ith`, state APIs
and sampler/tokenizer functions. Target **removed deprecated aliases** such as
`llama_load_model_from_file`/`llama_free_model`/`llama_new_context_with_model`
and old `llama_n_*` model-side aliases; `forge-sys` does not bind those names,
so this is not a symbol break for the current provider.

**Caveat:** `forge-sys/build.rs` verifies every `pub fn` wrapper against the
actual patched headers at build time (`verify_bound_symbols`). After the
target pin + adapted patches are installed, any omitted patch-added
declaration fails the build immediately. This is desired fail-closed ABI
protection.

---

## 3. Struct and enum ABI drift (x86_64 C probe)

### 3.1 `llama_context_params` (`include/llama.h`)

Upstream target removes `float defrag_thold` and inserts
`size_t moe_cache_size` + `float moe_cache_cpu_share` after `type_v`
(`include/llama.h` target; also context constructor passes them to
`cparams`). Probe results (offsets in bytes):

| Field | v0.5.0 upstream | Target upstream (`517de4be6`) | Notes for forgeCORE |
|---|---:|---:|---|
| `n_ctx` .. `type_v` (all fields through `type_v=108`) | same | same | unchanged offsets |
| `defrag_thold` | **84** | **removed** | remove from `forge-sys::llama_context_params` and build probe spec |
| `cb_eval` / `cb_eval_user_data` | 88 / 96 | 88 / 96 | unchanged (compiler keeps pointer alignment) |
| `type_k` / `type_v` | 104 / 108 | 104 / 108 | unchanged |
| `moe_cache_size` | absent | **112** | new `size_t`; not exposed as a forge-core option in this design |
| `moe_cache_cpu_share` | absent | **120** | new `float`; default from `llama_context_default_params()` is 0 |
| `abort_callback` / `abort_callback_data` | 112 / 120 | **128 / 136** | shifted +16 |
| `embeddings` / `offload_kqv` / `no_perf` / `op_offload` / `swa_full` / `kv_unified` | 128..133 | **144..149** | shifted +16 |
| `samplers` | 136 | **152** | shifted +16 |
| `n_samplers` | 144 | **160** | shifted +16 |
| `ctx_other` | 152 | **168** | shifted +16 |
| **upstream struct size** | **160** | **176** | +16 bytes (`SIZE_LLAMA_CONTEXT_PARAMS` changes) |
| forge patch 0006 `paged_kv` (bool, appended) | 160 (old forge size **168**) | **176** (expected after adaptation; padded size **184**) | must remain appended **after `ctx_other`**, after target's `ctx_other`, to keep one additive forge extension and avoid shifting upstream fields |

Required raw-mirror update in an authorized migration:

1. `crates/forge-sys/src/lib.rs` `llama_context_params`: delete
   `defrag_thold`; insert `moe_cache_size: usize` and
   `moe_cache_cpu_share: f32` between `type_v` and `abort_callback`; keep
   `paged_kv` last. Update the manual `llama_context_params_layout` test
   (currently size 168, offsets at `src/lib.rs:2076-2116`) to size 184 and the
   offsets above.
2. `crates/forge-sys/build.rs` `StructSpec` for `llama_context_params`
   (`build.rs:463-524`): same field set change. The build script compiles a C
   probe against actual headers, collects `SIZE_LLAMA_CONTEXT_PARAMS` /
   `OFF_LLAMA_CONTEXT_PARAMS_<FIELD>` and writes generated `native_abi.rs`
   compile-time assertions; it is the authoritative ABI oracle.
3. `forge-core/src/context.rs` uses `llama_context_default_params()` and
   assigns only existing fields (`params.paged_kv = options.paged_kv` at
   `context.rs:761-783`); no assignment change is required, and the new
   `moe_cache_*` fields stay at the target default (0). Confirm the default is
   zero in the target implementation and that existing `ContextOptions`
   behavior is unchanged.
4. Patch 0005/0006's C header hunk must be re-authored against target
   `llama_context_params` (remove old `defrag_thold` context assumptions; add
   `bool paged_kv;` after target `ctx_other`).
5. `forge-core` public `ContextOptions` is unchanged; no public field is
   added for MoE cache in this migration. Whether to expose an opt-in option
   requires separate API/behavior review (see risks).

### 3.2 `ggml_backend_dev_caps` (`ggml/include/ggml-backend.h`)

Target appends `bool fast_async_host_input` after `mmap_support`:

| Property | v0.5.0 | Target | Update needed |
|---|---:|---:|---|
| size | **5 bytes** | **6 bytes** | `forge-sys::ggml_backend_dev_caps` must add `pub fast_async_host_input: bool` at offset 5 |
| offsets | `async 0`, `host_buffer 1`, `buffer_from_host_ptr 2`, `events 3`, `mmap_support 4` | same + `fast_async_host_input 5` | update `build.rs` StructSpec (`build.rs:43-51`) and manual layout test (`src/lib.rs:2173-2180`) |
| `ggml_backend_dev_props` | size 56, `caps` at 48 | **unchanged** (56, caps at 48) | raw mirror unchanged; update probe/assert only if fields change |

`forge-core::gpu::backend::DeviceCaps` / `forge_core::DeviceCaps` are public
Rust structs. They should **not** gain a public field in the migration unless
an additive API decision is made; the raw field can be ignored by wrappers.
`forge-core/src/device.rs` currently reads the five existing booleans from
`raw.caps`; that remains source-compatible after raw-mirror update.

### 3.3 Other public structs/enums bound by `forge-sys`

| Type | v0.5.0 vs target | Migration action |
|---|---|---|
| `ggml_init_params` | 24 bytes / fields unchanged | none |
| `llama_model_params` | 80 bytes / header diff empty | none; target layout and defaults preserved |
| `llama_batch` | 56 bytes / layout unchanged; deprecated comment added, `llama_batch_ext` added alongside | keep existing `llama_batch` path; no immediate switch to `llama_batch_ext` |
| `llama_token_data` / `llama_token_data_array` | 12 bytes / layout unchanged | none |
| `llama_sampler_chain_params` | 1 byte / layout unchanged | none |
| `llama_sampler_seq_config` | unchanged | none |
| `ggml_backend_dev_props` | 56 bytes / caps offset 48 unchanged | none |
| `ggml_tensor` | 336 bytes at target; target still has `char padding[8]`; `GGML_TENSOR_SIZE` unchanged | patch 0001 replaces the 8-byte padding with `expert_data` pointer (same size/offset); preserve static assertions; target still uses `sizeof(ggml_tensor::padding)` in `ggml-backend-meta.cpp:438` → adapt that hunk to `GGML_TENSOR_SIZE` |
| `ggml_type` | existing bound IDs 0..30 unchanged; target adds `Q1_0=41`, `Q2_0=42`, `F8_E4M3=43`, `PTQ1_0=143`, `GGML_TYPE_COUNT=144` (plus `NVFP4=40`) | `forge-sys::ggml_type` subset unchanged; no new variant mapped in this migration; verify consumers reject/unhandled new types as before |
| `llama_load_mode` | target values -1..4 (`AUTO=-1`, `NONE=0`, `MMAP=1`, `MLOCK=2`, `MMAP_MLOCK=3`, `DIRECT_IO=4`) plus patch 0005 `LLAMA_LOAD_MODE_MMAP_NO_PREFETCH=5` | keep patch-added value 5; update `native_abi.rs` constant checks; `forge-sys::load_mode::MMAP_NO_PREFETCH` stays 5 |
| `llama_vocab_type` | base enum values 0..7 unchanged; target adds new upstream values (e.g. `PLAMO3=8`) | `forge-sys::vocab_type` bound subset unchanged; target `tekken-num3` is a pre-tokenizer type (`LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3=66`), not a `llama_vocab_type` value; no raw binding addition needed unless a public API is used |
| `ggml_op` | target adds internal/custom op values; `forge-sys` does not bind `GGML_OP_*` constants (checked by source search) | no raw compile break; patch 0011's custom-op work must use target internal-op mechanism (see matrix §3.4) |
| Patch-added structs (`llama_tensor_mapping`, `llama_page_sample_result`, `llama_model_lifetime_state`, `llama_context_lifetime_state`, `llama_model_expert_info`, `llama_paged_kv_*`, `llama_stream_*`, `llama_expert_fallback_*`, etc.) | absent at target; no name collision | keep exact C layout/order/field names when re-inserting declarations in adapted headers (0005/0006/0007), and keep `forge-sys` mirrors + probe specs aligned |

### 3.4 Build-script/API-oracle mechanics (must be respected)

- `crates/forge-sys/build.rs` requires `libggml.so` and `libllama.so` under
  `$FORGE_LLAMA_DIR/$FORGE_LLAMA_BUILD_DIR/bin`, includes
  `$FORGE_LLAMA_DIR/src/include` and `$FORGE_LLAMA_DIR/src/ggml/include`,
  scans `lib.rs` for `pub fn` bound functions against headers, compiles and
  runs a generated C ABI probe, and writes `OUT_DIR/native_abi.rs` with
  compile-time `size_of`/`offset_of` and enum-constant assertions. A clean
  rebuild of both native target and `forge-sys` is mandatory; stale build
  artifacts must not be reused.
- Manual layout tests in `crates/forge-sys/src/lib.rs` (e.g.
  `llama_context_params_layout`, `ggml_backend_dev_caps_layout`,
  `llama_model_params_layout`) are independent of generated assertions and
  must be updated to the same probe values.
- `docs/API_COMPATIBILITY.md` classifies `forge-sys` as implementation
  detail not a stable direct-consumer API and keeps `forge-core`/`forge-staging`
  contract versions at 1. The adaptation must therefore preserve `forge-core`
  public API/contract versions; raw-struct rebuild breakage is contained to
  `forge-sys`.

---

## 4. Provider semantic compatibility by contract surface

Source anchors verified at target `517de4be6`; details per patch are in
[`PATCH_RECONCILIATION_MATRIX.md`](PATCH_RECONCILIATION_MATRIX.md).

| Provider contract | Target change that affects it | Compatibility requirement / planned treatment |
|---|---|---|
| **R11.2 residency/lifetime/mapping/page control** (`Model::lifetime_state`, `tensor_storage`, `tensor_mappings`, release/prefetch/sample, no-prefetch load mode) | Target `llama_model` split into `llama_model` + per-arch `llama_model_base`; `create_memory`/`get_memory_layers` moved to model classes (`llama-model.cpp:3095-3249`); target already has `llama_file::path()` (`llama-mmap.cpp:655`) and new `llama_prefetch`/`llama_memory_ranges` (`llama-mmap.cpp:1065`, `llama-mmap.h:91`); target model loader has new lazy/mmap mapping structure | Preserve public C ABI/status semantics and Linux page-release behavior; re-author residency/mapping state in target `llama_model::impl` (or dedicated model state) and mapping helpers over target `llama_mmap` impl; drop duplicate `llama_file::path` hunk; keep no-prefetch mode and `MmapNoPrefetch` wrapper behavior; validate mapping generation/identity/cleanup on target. Semantic drift risk is **medium**: internal layout only. |
| **R11.3/R11.4 static/dynamic expert boundary** (`expert_info`, `expert_tensors`, bind/unbind, demand handlers, fallback counters) | Target model tensor/layer structure and graph/context rewrite; target `llama_moe_cache`/`sched_copy_experts` introduced; `ggml-cpu` tiled/repack MUL_MAT_ID paths changed; CUDA `MUL_MAT_ID` moved to `ggml-cuda/mm.cu:560`; `iqp.cpp` deleted | Preserve table semantics, atomic binding, generation/error mapping, counts, and external-pointer consumption; adapt hooks into target model/context/CPU/CUDA paths; add explicit conflict policy for `moe_cache_size > 0` with external experts/streaming (see §5). Semantic compatibility **requires redesign + validation**, not just file moves. |
| **R11.7 paged-KV execution** (`ContextOptions::paged_kv`, metadata-only cache, block registry/tables, explicit status codes, supported `llama`/`qwen2`/`qwen2moe` standard attention) | Target introduced `llama_memory_i`/`llama_memory_context_i` transaction model, rewritten `llama_kv_cache`, model-class `create_memory`/`create_memory_attn`, graph `build_attn_mha`/`build_attn`, SWA/MLA/DSA/hybrid/indexer branches, `llama_moe_cache` | Preserve metadata-only/no-internal-copy behavior, pointer-lifetime contract, typed errors and explicit unsupported-combination rejection for SWA/MLA/recurrent/indexer/hybrid/GPU-unsupported; re-author inside target `llama_kv_cache`/memory factory/graph; do not let target rotation/contiguous allocation paths run in paged mode. Semantic drift risk **high**. |
| **R11.8/R11.9 unified streaming** (model external dense/expert resource registry/binding; direct CPU `MUL_MAT`/`MUL_MAT_ID` consumption; KV observation; contract version 1; zero hidden copies) | Target `llama_model` classes, context scheduler/`llama_process`, KV memory interface, tiled/repack/fusion CPU paths; target MoE cache and scheduler copy callback; old `iqp.cpp` removed | Preserve all public API/status/contract version and zero-copy/counters semantics; re-author hooks across target CPU paths (stock/`tiled`/`repack`, fusion-safe) and target context/model structures; validate no hidden copy/overwrite; reject or explicitly define `moe_cache_size>0` combination. Semantic risk **high**. |
| **R12.0–R13 CUDA interop** (non-owning CUDA buffer 0009, external expert streaming 0010, CUDA paged-KV/custom-op 0011, async event interop 0012, fallback counters 0013, metadata stream ordering 0014) | Target split CUDA into many `.cu/.cuh` files; buffer vtable expanded (`set_tensor_n`/`get_tensor_n`/`cpy_tensor_n`/`clear`); proc table rewritten (`ggml-cuda.cu:4275`); `MUL_MAT_ID` in `mm.cu`; custom/internal ops (`ggml_custom_4d`, `ggml_cuda_op_internal`, `GGML_INTERNAL_OP_PARAMS`) added; CUDA graphs/fusion/pool changes | Preserve public C ABI/proc names and ownership/proc contracts; integrate external buffer methods safely (reject unsupported safely); re-author external expert/paged-KV hooks into target files, custom/internal-op mechanism and CUDA graph/fusion guards; 0011+0014 must be re-authored together on target stream/pool APIs; validate clean CUDA build and hardware only if claimed. Semantic risk **high**; CPU build must not regress. |
| **Safety/operation lifecycle (R15/R15.1)** (`Context::lifetime_state`, execution gate, Busy/typed errors, callback restrictions, quarantine/cleanup) | Target context `decode`/`process_ubatch`/`synchronize` layout (`llama-context.cpp:1198/2121/2462/5523`), scheduler parent/child (`sched_child`/`ctx_other`), `sched_copy_experts`/`sched_graph_realloc`, graph reuse | Preserve execution gate hold until `synchronize()`/drop on CPU, Busy-before-sync/release semantics, no callback re-entry mutation except prior allowed cases, model lifetime/context count/quiescence and cleanup ordering; adapt to target scheduler/callback flow without bypass or deadlock. Semantic risk **high**. |
| **R8/R9/R5 existing bounded CPU API semantics** (`ContextOptions`, effective readback, `Context::decode`/`synchronize`, explicit batch IDs, `state_size`, `memory_breakdown`) | Target context params add MoE fields (defaults 0); target `decode(const llama_batch&)` remains as deprecated wrapper (`llama-context.cpp:5523`); target still pads `n_ctx` to 256 (`llama-context.cpp:446`); target adds MoE cache contribution to context memory breakdown; target adds `llama_process`/`llama_batch_ext` | Provider wrappers remain API-compatible; keep using `llama_batch`/`llama_decode`; `ContextOptions` unchanged; `memory_breakdown` remains facts only, but target may add MoE-cache/model entries when configured (default 0); effective context padding remains upstream behavior, so RAMforge X1 policy fix remains mandatory; no provider change required by N2-R. |

### 4.1 Native API behavior changes that must not be misrepresented

- **Target `llama_moe_cache` is always guarded but inert by default:**
  `llama_context` constructs `llama_moe_cache` only when
  `cparams.moe_cache_size > 0`; otherwise it throws if
  `llama_moe_cache::required(model)` is true (`llama-context.cpp:647-650`).
  `required(model)` checks routed expert tensors in CPU weight buffers that
  are **not host buffers** (`llama-moe-cache.cpp:2900-2908`,
  `llama_moe_cache_needs_cache` at `:410-412`). The scheduler copy/realloc
  callbacks (`sched_copy_experts`/`sched_graph_realloc`) are installed
  unconditionally (`llama-context.cpp:868-869`). Under the bounded CPU
  configuration (all tensors `is_host=true`/`file_backed=true`,
  `moe_cache_size=0`), validation must confirm `required(model)` is false
  and no copy callback interferes with external pointers. A model with
  non-host CPU expert buffers and `moe_cache_size=0` **will fail context
  creation** at target; this is upstream behavior that provider/RAMforge
  must surface as a typed context error, not mask.
- **Target `ggml_custom_4d`/internal ops already exist upstream**;
  patch 0011 adds a CUDA callback field (`ggml_custom_4d_cuda`, `cuda_fun`)
  in `ggml_custom_op_params`. Target's internal-op representation uses
  `fun == NULL` plus `userdata` as an interned ID string
  (`GGML_INTERNAL_OP_PARAMS`); the/provider adaptation must not break that
  convention or its `static_assert` sizing.
- **Target removed the `iqp.cpp` CPU path** (`ggml/src/ggml-cpu/iqp.cpp`
  gone; `iqp.cpp` was already removed in upstream commit `d834d44e6` before
  target). Patch 0001's and 0007's and 0013's `iqp.cpp` hunks are obsolete
  hunks, not lost behavior; the same override/counter guarantees must be
  provided on target `ggml-cpu.c` stock/tiled paths, `tiled/tiled.cpp` and
  `repack.cpp`.
- **Target `llama_process`/`llama_batch_ext` and MTP APIs** are additive
  downstream APIs; provider keeps existing `llama_decode`/`llama_batch`
  for this migration. MTP not required for first bounded CPU N3; no public
  Rust API change proposed.

---

## 5. Recommended binding/adaptation decisions for the future authorized migration

(Design recommendations only; none implemented here.)

1. **Update raw ABI mirrors as a single gated change** with the adapted
   headers: `llama_context_params` (remove `defrag_thold`, add
   `moe_cache_size`/`moe_cache_cpu_share`), `ggml_backend_dev_caps` (add
   `fast_async_host_input`), plus target enum constants verified by the C
   probe. Update `build.rs` StructSpec, generated assertions and manual layout
   tests together; run `cargo check/test` from a clean native rebuild.
2. **Keep `paged_kv` as the sole appended `llama_context_params` forge
   extension** after target `ctx_other` (offset 176, struct size 184);
   preserve all other patch-added public structs/layouts byte-for-byte.
3. **Keep `forge-core` public API unchanged** for the pin migration:
   `ContextOptions` has no `moe_cache_*` fields (defaults 0), existing
   methods signatures unchanged, contract version constants unchanged. Do not
   add a `DeviceCaps` public field just because the raw struct grew.
4. **Adopt an explicit policy for `moe_cache_size > 0` × external
   experts/streaming:** for this migration, provider wrappers should not set
   `moe_cache_size`/`moe_cache_cpu_share`; any future combination with
   external expert binding/streaming must be either rejected with a typed
   unsupported/conflict error or designed and validated separately. Silent
   precedence between target MoE cache copy and external pointers is not
   acceptable.
5. **Do not switch to `llama_process`/`llama_batch_ext`/MTP APIs in this
   migration**; preserve `llama_batch`/`llama_decode` behavior and retest it.
   Keep target deprecation warnings from becoming errors under the project
   build flags.
6. **Preserve ABI-compatibility evidence:** exact header probe output,
   `forge-sys` generated assertions, symbol check, and test results must be
   recorded in the authorized migration campaign; this N2.1 document is the
   pre-migration baseline analysis, not proof of the migrated build.
