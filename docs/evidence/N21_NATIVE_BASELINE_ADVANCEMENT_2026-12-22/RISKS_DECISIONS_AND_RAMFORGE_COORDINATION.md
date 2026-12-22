# N2.1 — risks, decisions and RAMforge/Project #6 coordination

**Campaign:** `N2.1-NATIVE-BASELINE-ADVANCEMENT-DESIGN` (forgeCORE-only
read-only investigation/design/docs/coordination; issue
[`#11`](https://github.com/NeonMC23/forgeCORE/issues/11), Project #6 item
`PVTI_lAHOBCifs84BwXpczhT4ISo`). **Date:** 2026-12-22. **Manual validation:**
**NOT TESTED**. **No migration, pin/patch/manifest/API/ABI/build change,
RAMforge edit, NemoChonk artifact access/load, inference or hardware
validation occurred or is authorized by N2.1.**

**Proposed target:** `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (upstream tag
`b13531`). **Current pin:** `v0.5.0`
`7fe450e19305b828c199d602c23a8337aaa1f03b` + 14 patches / 29 files.

---

## 1. Decisions recorded by N2.1 (proposals for separate authorization)

| ID | Decision | Basis / consequence |
|---|---|---|
| **D1** | **Recommend target `517de4be6...` (tag `b13531`)** as the earliest coherent upstream revision supporting NemoChonk, its MTP completion, model-class memory creation, dedicated pre-tokenizer/regex engine with initialization and Unicode fixes, recurrent rollback and `tekken-num3`. Exclude current `master` (`de66854...`, +83 commits) and `9a618ae...` (+20 commits) for first N3 CPU because they add unrelated/optional features (`--kv-offload-dir`, MoE cache warmup, Quark, CUDA/OpenCL changes) with no NemoChonk CPU fix after target. | [`TARGET_SELECTION_AND_UPSTREAM_ANALYSIS.md`](TARGET_SELECTION_AND_UPSTREAM_ANALYSIS.md); verified ancestry/tags/source. Target is **not** a release tag (`b13531` is upstream build tag; `v1.2.0` predates NemoChonk). |
| **D2** | **Re-author all 14 patches semantically; do not drop behavior or rely on mechanical merge.** All 14 fail direct apply. Only obsolete `iqp.cpp` hunks (deleted upstream file) are retired, with replacement hooks required in target stock/tiled/repack paths. Public C API, provider contracts, status codes and patch ownership intent preserved; target internal mechanisms may be used where equivalent. | [`PATCH_RECONCILIATION_MATRIX.md`](PATCH_RECONCILIATION_MATRIX.md); `logs/n21_patch_apply_check.log`. No patch has an upstream replacement for its provider contract. |
| **D3** | **Staged implementation/validation order: CPU core group first (0001–0008), then CUDA contract group (0009–0014), with 0011+0014 re-authored together.** Final pin/manifest publication requires all retained patches adapted and validated (CPU; CUDA only as claimed/available) or an explicit scope-deferral decision recorded; no silent omission. | [`VALIDATION_AND_MIGRATION_GATES.md`](VALIDATION_AND_MIGRATION_GATES.md) G0–G5. CPU-first enables useful early evidence; CUDA group depends on target file split/custom-op/stream design. |
| **D4** | **Separate native ABI, Rust API and provider semantic compatibility.** The migration may update raw `forge-sys` mirrors/probe/layout tests and re-author native/provider implementations, while keeping `forge-core` public API, defaults and contract versions 1 unchanged (no `DeviceCaps`/`ContextOptions` public field additions in this migration). | [`ABI_FORGE_SYS_AND_PROVIDER_COMPATIBILITY.md`](ABI_FORGE_SYS_AND_PROVIDER_COMPATIBILITY.md); `docs/API_COMPATIBILITY.md` crate roles. Raw `forge-sys` layout change requires clean downstream rebuild. |
| **D5** | **ABI drift must be fixed explicitly:** remove `defrag_thold`, add target `moe_cache_size`/`moe_cache_cpu_share` (defaults 0, not exposed as provider options), keep `paged_kv` appended after target `ctx_other` (expected size 184), add `ggml_backend_dev_caps::fast_async_host_input` (size 6), keep `LLAMA_LOAD_MODE_MMAP_NO_PREFETCH=5` and all 80 patch-added C symbols. | C probe old vs target; 195 target-present symbols, 80 patch-added; target no name collisions. |
| **D6** | **`moe_cache_size > 0` × forgeCORE external expert/streaming APIs is not implicitly supported.** Default migration wrappers leave MoE cache disabled (`moe_cache_size=0`); any future combination must be explicitly rejected with a typed error or separately designed/validated. Target's `required(model)` throw condition must surface as a typed context error, never be bypassed silently. | Target `llama-context.cpp:647-650`, `llama-moe-cache.cpp:2900-2908/410-412`; `sched_copy_experts` installed unconditionally at `:868-869`. |
| **D7** | **Keep existing public API paths for this migration:** `llama_batch`/`llama_decode` wrapper behavior, state/tokenizer/sampler APIs, effective context readback, `state_size` serialization-only fact, memory breakdown facts. Do not switch to `llama_process`/`llama_batch_ext`/MTP APIs or add per-layer state/paged-KV surface without separate review. | Target keeps `llama_decode(const llama_batch&)` as deprecated wrapper (`llama-context.cpp:5523`) and adds extended APIs alongside. RAMforge N2-R bounded path needs no provider change today. |
| **D8** | **RAMforge pin stays `55166f98...` (13 patches / 29 files) and N2-I convergence conclusions remain unchanged.** N2.1 is a design/target proposal only; pin adoption, RAMforge runtime changes and N3 remain separate authorizations. | RAMforge issue #23 closed `2026-12-22T13:11:09Z` with NO-GO for N3 now and M1–M6 gates; N2.1 provides the detailed M1 native plan and does not authorize it. |
| **D9** | **Manual validation remains `NOT TESTED`.** N2.1 reports source/header/ancestry checks only; no target build, tests, NemoChonk artifact access/load, tokenizer execution, decode/inference, CUDA or hardware validation. | Evidence classes/limits in this doc and [`VALIDATION_AND_GIT_STATE.md`](VALIDATION_AND_GIT_STATE.md). |

---

## 2. Risk register (for the future authorized migration)

| ID | Risk | Evidence / trigger | Impact | Mitigation / gate |
|---|---|---|---|---|
| **R1** | **Large upstream delta makes conflict risk high** | 2,385 commits; 4,590 files changed (+934,025/-293,854); 43 new `src` `.cpp` files (187→230), +65 CUDA files (282→347); all 14 patches fail direct apply | High effort; omissions/regressions easy | Semantic per-patch re-authoring; staged gates G1–G4; no mechanical merge; exact target pinned; logs/hashes verified at G5 |
| **R2** | **Removed `iqp.cpp` / changed CPU MUL_MAT and MUL_MAT_ID paths** | Target deletes `iqp.cpp`; refactors stock `ggml-cpu.c` (`mul_mat` 1361, `mul_mat_id` 1733/1875), adds `tiled/tiled.cpp` (`src0->data` reads at 863/963) and `repack.cpp` (4782/4873), CPU fusion in graph thread (`3304-3350`) | External expert/dense overrides silently ignored, missed/double counters, wrong results with fusion/tiled | Patch 0001/0007/0013 hooks must cover all target CPU paths or disable tiled/fusion when override/counter active; test parity with fusion/tiled/repack on/off; retire `iqp` hunks explicitly; G3 |
| **R3** | **Target MoE cache/scheduler copy callback conflicts with external experts** | `llama_moe_cache` constructed when `moe_cache_size>0` else throw if `required(model)` (`llama-context.cpp:647-650`); `sched_copy_experts`/`sched_graph_realloc` always installed (`:868-869`); target `mm.cu` and CPU paths changed | External pointers overwritten/copied, hidden copies, extra memory, context creation rejection on non-host CPU expert buffers | Default `moe_cache_size=0` bounded CPU path validated; provider leaves fields at 0; typed error mapping for required-cache; explicit reject/design for `>0` × external streaming; G3/G4 |
| **R4** | **Model class/memory factory refactor breaks residency/expert-map anchoring** | `llama_model` split (`llama-model.h:820/1138`), `llama_model::impl` (`llama-model.cpp:1472`), `create_memory`/`get_memory_layers` moved to model classes (`:3095-3249`), `llama-memory.h` transaction model, per-model `create_memory_attn` | Provider residency/mapping/storage/expert tables compiled against old monolithic model break or lose target layers/tensors; memory breakdown mismatch | Re-author model residency state on target `llama_model`/`impl`/base; adapt `create_memory` selection per model; preserve tensor mapping and breakdown API; tests on tiny fixtures + structural checks; G3 |
| **R5** | **Context scheduler/decode rewrite breaks execution gate, observer and expert callbacks** | Target `process_ubatch` (`llama-context.cpp:2121`), `decode` (`:2462/5523`), `synchronize` (`:1198`), `sched_graph_realloc` (`:3451`), `sched_copy_experts` (`:3509`), parent/child `sched_child`/`ctx_other`, graph reuse, `llama_process` | Gate bypass/release early, deadlock, callbacks firing on cached/reused graph paths, lifetime/quarantine bugs, CPU release errors | Redesign patch 0004 gate/callback hooks around target flow; keep gate held to sync/drop; callback-scope restrictions; test lifecycle, cancellation, rollback, parent/child, `Busy` semantics; G3 |
| **R6** | **Paged-KV re-authoring against target memory transaction model is high risk** | Target `llama_memory_i`/`llama_memory_context_i`, rewritten `llama_kv_cache`, `build_attn_mha`/`build_attn`, SWA/MLA/DSA/hybrid/indexer paths; patch 0006/0008 old anchors gone | Silent fallback/contiguous allocation/copy in paged mode; unsupported attention paths corrupt; pointer lifetime/busy bugs | Re-author as target `llama_kv_cache`/memory implementation for eligible `llama`/`qwen2`/`qwen2moe` standard attention only; explicit reject others; no silent fallback; full paged fixture/COW/append/state/unregister tests; G3 |
| **R7** | **Streaming resource hooks need zero-copy contract across refactored model/context** | Target rewrites `ggml_model` classes, `llama_context` scheduler/KV interface; old patch 0007 10-file anchors fail; `iqp.cpp` removed | Hidden copies/overwrites, resource binding leaks, lost observations, conflict with MoE cache | Re-author model registry/context binding/observer against target classes; cover dense/expert/KV registry/status contract v1; assert no copies/pointer retention bugs; G3 |
| **R8** | **CUDA patch group must be rebuilt against a split CUDA backend and new internal/custom-op system** | Target split CUDA (347 files), expanded buffer vtable at `ggml-cuda.cu:1372`, proc table `:4275`, `mul_mat_id` in `mm.cu:560`, `ggml_custom_4d`/internal ops already upstream (`ggml.c:6364`, `ggml-cuda.cu:2310/4098`), CUDA graphs/fusion/pools; old 0011 custom callback and 0014 metadata ordering depend on removed code | ABI/proc mismatch, crashing custom op callback, broken stream ordering/metadata lifetime, double ownership/free, stale CUDA graph captures, build failures | Adapt 0011+0014 together on target custom/internal-op protocol (`GGML_INTERNAL_OP_PARAMS` sentinel preserved); re-author 0009–0013 into split files/proc tables; explicit guards for CUDA graph/fusion/MoE cache; clean CUDA build + GPU tests if claimed; G4 |
| **R9** | **ABI drift can silently corrupt parameter structs if probe/tests not updated** | `llama_context_params` 160→176 upstream (+16 shift after `type_v`; forge size 168→184 with `paged_kv`), `defrag_thold` removed; caps 5→6; target new `ggml_type` IDs/vocab type/load mode | Memory corruption/OOB/config misinterpretation; `forge-sys` compile must fail if layout untouched (good), but partial edits could hide meaning | Update `forge-sys` mirrors + build probe + manual layout tests atomically; regenerate `native_abi.rs` from actual headers; verify `moe_cache_*` stay default 0; verify 80 symbols; G2 |
| **R10** | **Target tokenizer/vocab changes and MTP/deprecations may confuse scope** | Target adds `tekken-num3` pre-type 66, regex engine, Unicode fix; `llama_batch` deprecated in favor of `llama_batch_ext`, `llama_process`; MTP APIs; `n_embd_nextn` | Provider may accidentally depend on removed/deprecated API behavior; tokenizer parity falsely claimed; MTP scope creep | Keep `llama_batch`/`llama_decode` wrapper path validated; no tokenizer-parity claim; real `tekken-num3` validation deferred M4; MTP optional; G3/M4 |
| **R11** | **Target build/toolchain environment may differ or be unavailable** | 2,385-commit jump adds new source/target features (`src/models`, `tiled`, CUDA files); current container may lack current CUDA toolkit/GPU | Migration blocked or unverifiable CUDA claims | Clean configure/build with recorded tool versions; CPU build first; CUDA gate explicitly blocked if environment absent; no fabricated verification; G1/G4 |
| **R12** | **Ownership/scope ambiguity between pin migration, RAMforge adoption and N3** | RAMforge M1–M6 require separate authorizations; N2-I convergence closed with NO-GO for N3; N2.1 docs-only | Premature pin/model work or N3 execution; unauthorized cross-repo edits | Explicit D7/D8/D9; comment/handoff separate from authorization; no RAMforge/llama.cpp edits; no model load/hardware run in N2.1 |

---

## 3. RAMforge and Project #6 coordination reconciliation

### 3.1 Observed RAMforge state (read-only, at campaign closeout)

| Item | Observed value | Evidence source |
|---|---|---|
| RAMforge public `main` at campaign start | `332d02b196f94c996e73c2c4c5bd03382a42695e` (N2-R docs; code `795250e48cca8ee9f771104a64c3bc2fc72a935d`; N2-R #22 closed) | coordination snapshot `logs/n21_coordination_start.log` |
| RAMforge public `main` observed during/after N2-I convergence | `3bc5cf361385c7cd9f10805fc19d38c722d24cb5` (N2-I convergence docs) → `20c2adba0a5e8fb7d3fce46c05fa776a781fd03c` (closeout docs) | read-only `git log`/`Cargo.toml` inspection; N2-I convergence report |
| RAMforge forgeCORE dependency pin | **`55166f98327187c45be245c7b734e90555ab2192`** in `Cargo.toml` / `Cargo.lock` (13 patches / 29 files, patch 0014 absent) — unchanged | RAMforge `Cargo.toml:12`; `Cargo.lock:189-191` |
| RAMforge N2-I convergence issue #23 | **CLOSED/Done `2026-12-22T13:11:09Z`**; comment `https://github.com/NeonMC23/RAMforge/issues/23#issuecomment-7952167911`; decision: provider-contract readiness **GO** for N2-R bounded CPU (no provider change required); **NO-GO** for NemoChonk bounded CPU N3 now; mandatory gates M1–M6 | `gh issue view 23`; `docs/research/N2I_PROVIDER_READINESS_CONVERGENCE_2026-12-22/README.md` |
| RAMforge #22 / #21 | both closed/Done (`12:34:21Z` / `13:09:04Z`); N2 handoff #21 answered by convergence | `gh issue view` |
| RAMforge N2-I unresolved post-adoption questions | Q1 all-tensor host/file-backed facts; Q2 actual `memory_breakdown` context+compute vs admitted allowance; Q3 authoritative per-layer/hybrid KV/SSM/indexer state bytes/need for contract; Q4 `tekken-num3` load/encode/decode and tokenizer decision; Q5 finite logits/determinism/cleanup after drop | RAMforge convergence §6 |

### 3.2 Alignment with RAMforge mandatory gates (no ownership transfer)

| RAMforge gate | N2.1 design contribution (proposal only) | Boundary / authorization |
|---|---|---|
| **M1** native NemoChonk-capable pin advancement + 14-patch rebase/manifest/ABI/build/regression | Provides target selection `517de4be6`/`b13531`; full 14-patch reconciliation matrix; ABI drift and `forge-sys` update list; staged CPU/CUDA validation gates G0–G5. | forgeCORE/native governance must separately authorize and execute the migration; N2.1 is design/docs only. |
| **M2** real NemoChonk residency/memory/cleanup measurement on adopted pin | Defines expected target test checks (host/file-backed, effective context, memory breakdown, cleanup) and notes target `moe_cache_size=0` guard/requirements; no NemoChonk numbers claimed. | Requires M1 adoption + separate artifact access/N3-scope authorization; RAMforge validation owns measurements/decisions. |
| **M3** authoritative KV/SSM/indexer state bytes/measurement | Points to target `llm_graph_input_mem_hybrid`/NemoChonk hybrid memory classes and model-class `get_memory_layers` as source of future measurement; does **not** propose adding a per-layer C/Rust contract before measurement. | Follows RAMforge Q5/§5.1 M3; no state contract or artifact access in N2.1. |
| **M4** `tekken-num3` validation and tokenizer decision | Confirms target contains `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3=66`, dedicated pre-tokenizer regex engine and Unicode fix; notes native load pre-type support is required and tokenizer parity is not claimed; explicit-token-only scope remains possible if load succeeds. | RAMforge tokenizer decision + separately authorized native/artifact validation; no tokenizer execution in N2.1. |
| **M5** RAMforge consumer hardening (X1 effective padded context, X2 finite-logit guard) | Re-confirms target still pads `n_ctx` (`llama-context.cpp:446` `GGML_PAD(cparams.n_ctx, 256)`), so RAMforge X1 remains mandatory; existing provider effective readback (`llama_n_ctx`/`n_ctx_seq`/`n_seq_max`) remains available; finite-logit checking remains consumer-owned (provider returns raw native logits). No provider change needed. | **RAMforge-owned**; not implemented or authorized by N2.1. |
| **M6** explicit N3 authorization/bounded validation plan | N2.1 phases keep M6 out of scope; no N3 authorization; manual validation `NOT TESTED`. | RAMforge/shared governance; separate authorization. |

### 3.3 Cross-repository questions / decisions needed (future)

1. **Authorization for native migration implementation:** confirm separate
   authorization to execute G0–G5 (pin/manifest/patches/ABI/CPU build/tests)
   and whether CUDA validation/adaptation is in the same authorized campaign
   or a second phase. N2.1 recommends completing adapted CPU group first, then
   CUDA group, before final pin publication.
2. **CUDA validation standard for pin publication:** must an authorized
   migration have clean CUDA build + hardware tests before publishing the new
   pin, or is a documented CUDA blocked/not-tested scope acceptable with the
   unchanged public contract? If the latter, explicitly record the limitation
   and do not claim CUDA support at target.
3. **MoE-cache/external-expert policy:** confirm D6 (default `moe_cache_size=0`;
   `>0` + external experts/streaming rejected or separately designed). This is
   a provider contract decision and must not be silently decided during
   patch adaptation.
4. **Scope of `llama_process`/`llama_batch_ext`/MTP adoption:** confirm D7
   keeps existing `llama_batch`/`llama_decode` provider paths for target
   migration; any plan to adopt target extended APIs requires separate
   API/ABI/contract review.
5. **RAMforge artifacts/questions after M1:** RAMforge's Q1–Q5 are accepted as
   post-adoption M2–M4 evidence needs; no provider API addition is requested
   before measurement. If M3 measurement shows aggregate facts cannot bound
   admission, a per-layer contract proposal requires separate authorization.

### 3.4 Coordination performed by N2.1

- forgeCORE tracking issue
  [`#11`](https://github.com/NeonMC23/forgeCORE/issues/11) / Project #6 item
  `PVTI_lAHOBCifs84BwXpczhT4ISo` records the design campaign. Publication
  comment, commit SHA, Project Done transition and Hub readback are recorded in
  the final issue comment and Project #6 README (this document does not claim
  them before they occur).
- RAMforge issues #21/#22/#23 remain **read-only inputs**; RAMforge files were
  not edited. After publication a factual coordination comment is posted to
  RAMforge #23 (N2-I convergence record) linking the forgeCORE N2.1 evidence
  and recording that target `517de4be6`/`b13531` is a **proposal requiring
  separate authorization**, with no RAMforge pin change and no N3
  authorization. Exact comment URL and Hub readback are recorded in Project #6
  / issue #11 closeout.
- No new RAMforge issue, no duplicate provider brief, no pin bump, no N3
  authorization, and no cross-repository source change are made by N2.1.
