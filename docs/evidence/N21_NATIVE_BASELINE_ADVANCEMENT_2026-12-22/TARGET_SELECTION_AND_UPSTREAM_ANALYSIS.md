# N2.1 — upstream target selection and upstream feature/dependency analysis

**Campaign:** `N2.1-NATIVE-BASELINE-ADVANCEMENT-DESIGN` (forgeCORE-only
read-only investigation/design; tracking issue
[`#11`](https://github.com/NeonMC23/forgeCORE/issues/11), Project #6 item
`PVTI_lAHOBCifs84BwXpczhT4ISo`).
**Date:** 2026-12-22. **Manual validation:** **NOT TESTED**.
**Scope:** source-level selection/design only; no migration, implementation,
pin/patch/manifest/API/ABI/build change, model access/load/inference or
hardware validation.

## 1. Verified current baselines and upstream observation

| Item | Exact value | Evidence |
|---|---|---|
| forgeCORE public `main` at campaign start | `3b9632a1cf17a68b6797ec4b9c84061d70d1ebce` (N2-I docs-only) | `git ls-remote`, clone HEAD (`logs/n21_git_baseline.log`) |
| forgeCORE code/contract baseline | `635cc40de1f7661694439f9933b3e6122aa7c35c` | repository history |
| Current native pin | llama.cpp/ggml `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` (2026-09-23) | `patches/native-manifest.json`, setup pin |
| Current patch series | **14 patches / 29 changed files** (0001–0014); verified in prior N2/N2-I, hashes unchanged | manifest + logs from N2-I |
| RAMforge public `main` observed | `3bc5cf361385c7cd9f10805fc19d38c722d24cb5` (N2-I convergence docs; code baseline `795250e...`/`332d02b...`; pin `55166f98...` unchanged) | read-only git/issue check; see [`RISKS_DECISIONS_AND_RAMFORGE_COORDINATION.md`](RISKS_DECISIONS_AND_RAMFORGE_COORDINATION.md) |
| Upstream llama.cpp audit clone | `/tmp/opencode/llama-cpp-audit` (`--filter=blob:none`, read-only reference; our own scratch clone under `/tmp/opencode`; not a forgeCORE/RAMforge change) | `logs/n21_target_evidence.log` |
| Upstream current `master` observed | `de66854b32405bd7a174e32a4b7f6782cc960ed9` (2026-12-22 03:00 -0800) | `logs/n21_target_evidence.log` |
| **Recommended target** | **`517de4be6d22b2a9d6612a384d8d4520ba519cd5`** (2026-12-19 20:28 +0100), exact upstream tag **`b13531`** | below; exact tag verified by `git describe --tags --exact-match` |

Target selection is based on a fresh upstream history/source audit, not the
historical N2 report alone. The upstream clone is a reference copy only; no
upstream repository/branch was modified, no upstream build/test was run, and
no forgeCORE pin/change was made.

## 2. Candidate commits and ordering

All commits below are ancestors of the selected target except `9a618ae`/master,
which are later points used for comparison. `git rev-list`/ancestry outputs are
recorded in `logs/n21_target_evidence.log`.

| Commit | Date (UTC-ish per author date) | Subject | Relation to target | Required for first N3 CPU inference? |
|---|---|---|---|---|
| `7fe450e19305b828c199d602c23a8337aaa1f03b` (`v0.5.0`) | 2026-09-23 | bump version to 0.5.0 | current pin | Current baseline; lacks `nemochonk` and `tekken-num3` |
| `78feec062d50ec9e8940244cac918ac4480b60cb` | 2026-10-29 | model: mistral le chonk (#31376) | ancestor | Adds `tekken-num3` attempt support/`LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3` and shared model misc; **required** for native vocabulary load of the target tokenizer pre-type (NemoChonk itself is later `80ca635`) |
| `80ca635e13fe0baadbb82861e5937b0400ce7ba2` | 2026-12-17 23:02 +0100 | model: add Mistral NemoChonk Nano and Flash support (#35028) | ancestor | **Required**: `LLM_ARCH_NEMOCHONK`, hparams/tensor loader, `src/models/nemochonk.cpp`, graph, hybrid/SSM/indexer/hyper-connection/MoE, conversion, synthetic `test-llama-archs` case |
| `3ea58b123c87a5a9f414fd9cd7476092655e6b8f` | 2026-12-18 01:21 +0100 | model: support built-in MTP for NemoChonk (#35052) | ancestor (4 commits after `80ca635`) | Not strictly required for a no-MTP single-trunk smoke, but a small coherent completion of NemoChonk loading/MTP and avoids loader ambiguity if the artifact carries MTP weights; include in target |
| `77ea610b2b9e84cc5b97ba6196b7066d0861f192` | 2026-12-18 09:35 +0100 | llama: separate the NextN hidden state width from n_embd_out (#34462) | ancestor via target | Not required for ordinary logits decode; part of coherent target, prevents NextN/embedding width misuse |
| `b8cf501a3b19f7c474770e1af8dc87d58af4f9de` | 2026-12-19 02:46 +0800 | llama: move create_memory into the model classes (#35070) | ancestor (`45` commits before target) | **Required/coherent**: gives `llama_model_nemochonk::get_memory_layers` and class-based `create_memory`; target baseline architecture for hybrid attention/recurrent/indexer state |
| `af0cdb0a1e502a5610e4d44cb2047d27208f8c60` | 2026-12-18 23:27 +0100 | vocab: replace std::regex with dedicated pre-tokenizer regex engine (#35021) | ancestor | **Required for target tokenizer correctness**: adds `src/llama-vocab-regex.cpp/.h` and TEKKEN regex path |
| `76559a2ae2a098a09386e04b0a36d6bce6d0f2d7` | 2026-12-19 09:29 +0200 | vocab: initialize regex match outputs (#35193) | ancestor | **Required bug fix** (uninitialized match outputs in regex split) for tokenizer correctness |
| `67c5ad3dd50d1d26d3bf642fe6389d1bf594704a` | 2026-12-19 17:16 +0200 | models: enable NemoChonk recurrent rollback (#35206) | ancestor | Correctness for NemoChonk recurrent/SSM rollback (`rs_replay` path); first no-rollback smoke with `n_rs_seq=0` may not exercise rollback, but include because it is upstream's NemoChonk-specific hybrid-state fix and target should be coherent |
| **`517de4be6d22b2a9d6612a384d8d4520ba519cd5`** (tag **`b13531`**) | **2026-12-19 20:28 +0100** | **vocab: fix Unicode case splitting for GPT4O and TEKKEN (#35163)** | **selected target** | **Required for TEKKEN Unicode tokenization correctness**; earliest commit containing all of the above (`80ca635`, `3ea58b1`, `b8cf501`, `67c5ad3`, `tekken` regex fixes + Unicode splitting fix). Contains no optional `--kv-offload-dir` feature |
| `9a618ae3ffc12abc4a205b6413cd7935d1c617c1` | 2026-12-20 19:26 +0100 | CUDA: MMQ re-quant iq2_s to q8_0 on load (#35307) | **20 commits after target** (not ancestor of target) | N2's prior snapshot, but 20 later commits are unrelated to NemoChonk/`tekken-num3`: CUDA IQ2_S/IQ2_XS/Q2_K/Q3_K re-quant, MMVQ simplification, GPT-NeoX activation, Metal/OpenCL/DFlash/video tweaks. Not needed for NemoChonk weights (F32/Q8_0/MXFP4; no IQ2_S) |
| `de66854b32405bd7a174e32a4b7f6782cc960ed9` (master) | 2026-12-22 03:00 -0800 | opencl: look for Adreno kernel library next to backend first (#35471) | **83 commits after target** | Moving target; no NemoChonk CPU correctness fix after target; only `20dfac565` touches `nemochonk.cpp` and adds optional `--kv-offload-dir` file-backed sparse-KV feature (`20dfac565`, Dec 21) rather than fixing default execution. Other later commits include Quark, MoE cache warmup, tokenizer fixes for other archs, CUDA SSM fusion/old-driver crash fix, ACCEL fused-op probe; none required for N3 CPU. Do not auto-select master |

### 2.1 Why `517de4be6` / tag `b13531`

- **Earliest coherent revision satisfying all required functionality:**
  `517de4be6` contains `78feec0` (`tekken-num3` base), `80ca635` (NemoChonk),
  `3ea58b1` (NemoChonk MTP completion), `b8cf501` (memory creation moved to
  model classes + NemoChonk `get_memory_layers`), the dedicated pre-tokenizer
  regex engine and its initialization fix, `67c5ad3` (NemoChonk recurrent
  rollback), and `517de4be6` itself (TEKKEN/GPT4O Unicode case-splitting fix).
- **Exact upstream identity:** `git describe --tags --exact-match 517de4be6` =
  `b13531` (an upstream daily/build tag, not a release tag). It is an exact
  commit SHA/tag tuple suitable for the forgeCORE manifest; no release tag
  (`v1.2.0` is 2026-12-16) contains NemoChonk.
- **Distance is inherent:** 2,385 commits from `v0.5.0` to target (2,298 to
  `80ca635`, then 87 to target; 45 commits between `b8cf501` and target, 83
  between `3ea58b1` and target). Selecting an isolated cherry-pick stack would
  create a non-upstream patch baseline and violate the exact-upstream-pin
  discipline; selecting the earliest coherent upstream commit is the
  reproducible route.
- **Why not `9a618ae`:** 20 commits after target have no NemoChonk/`tekken`
  relevance for first CPU N3 and only expand the delta/conflict surface. N2's
  `9a618ae` was a snapshot/audit reference, not an optimal pin.
- **Why not master:** 83 additional commits include optional features
  (`--kv-offload-dir`, MoE cache warmup), new architectures (Quark), and
  unrelated CUDA/OpenCL changes; `20dfac565` changes NemoChonk's graph helpers
  for optional shared-map sparse KV rather than fixing default execution.
  Master also moves; pinning an exact later commit would require re-auditing
  those changes for no first-N3 benefit. `20dfac565`'s `--kv-offload-dir`
  feature, if ever desired, is a separate later upgrade decision.
- **Risk note:** target is 2,385 commits after `v0.5.0`; this is a large native
  baseline jump (4,590 changed files / +934,025/-293,854 lines in the whole
  repository by `git diff --shortstat`), including 43 new `src` C++ files
  (187→230) and 65 more CUDA source/header files (282→347). This is why N2.1
  proposes staged patch reconciliation and strict gates rather than a
  mechanical rebase.

## 3. Upstream functionality required for the first NemoChonk execution path

### 3.1 Required for canonical native model load/context/decode (CPU first)

| Function | Target source (at `517de4be6`) | Role in first bounded CPU N3 | Patch/provider implication |
|---|---|---|---|
| `nemochonk` architecture registration/factory | `src/llama-arch.cpp` / `src/llama-arch.h` (`LLM_ARCH_NEMOCHONK`), `src/llama-model.cpp` factory switch (`case LLM_ARCH_NEMOCHONK: return new llama_model_nemochonk(...)`) | Allows loader to select model class instead of `unknown model architecture` | Provider patch 0003/0004/etc must adapt to per-arch model classes (`llama_model_base`, `src/models/models.h`) |
| NemoChonk hparams/tensor loader | `src/models/nemochonk.cpp:5-186`; `src/models/models.h` `llama_model_nemochonk` | Validates artifact metadata and creates tensors (`hc_*`, `ffn_pre_exp_norm`, `ffn_latent_*`, `ffn_up/down_exps`, indexer, SSM, MTP) | Provider tensor-storage/mapping/expert hooks live in base model classes; do not regress `ne[2]` expert layout |
| Graph construction/execution | `src/models/nemochonk.cpp:188-428` (`get_memory_layers`, `build_arch_graph`, `graph::build_mtp`, `build_trunk`, `build_mqa`, `build_moe`, `build_indexer_mask`, `build_gdp`); `src/models/delta-net-base.cpp`; `src/llama-graph.cpp` shared graph context | Native graph for hybrid attention/SSM/indexer/hyper-connection/MoE; CPU execution of dense/MoE/indexer ops | Provider graph/context patch hooks (0004/0006/0007/0011) must use target `llm_graph_context`/`build_attn_mha`/`build_attn` and retain external/expert/paged hooks |
| Hybrid memory/state | `src/models/nemochonk.cpp:188-209` (`get_memory_layers`), `src/llama-model.cpp:3095-3249` (`create_memory`, `create_memory_attn`, `get_memory_layers_trunk`), `src/llama-memory-hybrid*.cpp/h`, `src/llama-memory-recurrent.cpp`, `src/llama-kv-cache*.cpp/h` | Context creation and recurrent/KV/indexer state for NemoChonk; `create_memory` virtual per model class after `b8cf501` | Provider memory/KV contracts (0003/0004/0006/0007) must re-author against new `llama_memory_i`/`llama_memory_context_i` and model-class `create_memory` |
| `tekken-num3` vocabulary pre-type | `src/llama-vocab.h` (`LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3=66`), `src/llama-vocab.cpp:643,2952-2953`, regex engine in `src/llama-vocab-regex.cpp/.h`, Unicode fix `src/unicode.cpp`/`src/unicode-data.cpp` | Model load must recognize `tokenizer.ggml.pre=tekken-num3`; enables text tokenization path (explicit-token path still needs load gate to pass) | Provider tokenizer wrapper uses native vocab API; no provider patch owns pre-type enum; `forge-sys` bindings need target symbol checks (all existing used symbols present; see ABI doc) |
| CPU MXFP4/quant + SSM/indexer/MoE kernels | `ggml/src/ggml-cpu/` target quant/type traits (`quants.c`, `ggml-cpu.c`, `ops.cpp`, `tiled/tiled.cpp`, `repack.cpp`) and new `ggml-cpu/tiled` (MUL_MAT_ID tiled path); target CPU ops for `SSM_CONV`, `SSM_SCAN`, `LIGHTNING_INDEXER`, `TOP_K_MASK`, `MUL_MAT_ID`, etc. | Canonical CPU decode of NemoChonk weights/Routed experts/SSM/indexer; no provider MXFP4 `DType`/callback bridge required for native path | Patch 0001/0007/0013 expert hooks must cover target tiled/repack paths; iqp.cpp removed |

### 3.2 Optional/later capabilities (not required for first N3 CPU)

- **MTP speculative decoding/draft context:** target includes built-in MTP (`3ea58b1`, `llama_process` config/MTP context type, `LLAMA_CONTEXT_TYPE_MTP`, `LLAMA_GRAPH_TYPE_DECODER_MTP`), but N3 first smoke scope is single-sequence bounded CPU decode; MTP need not be exercised. Native load must still accept the target model layout; keep MTP validation as a later gate.
- **`--kv-offload-dir` file-backed sparse KV:** introduced after target in `20dfac565`; not in target and not required for tiny-context N3. Optional later upgrade.
- **GPU/CUDA expert streaming/async/paged-KV/event interop:** target has evolved CUDA backend/MoE cache, but N3 is CPU-only; preserving forgeCORE CUDA patch contracts (0009–0014) is provider/patch-series compatibility work, not an N3 CPU prerequisite. Dynamic GPU streaming/async overlap remains N4/NO-GO.
- **MoE cache (`moe_cache_size` > 0), model MoE cache/warmup, Quark/Glimmer etc.:** target default `moe_cache_size=0`; not needed for N3; later patches must nevertheless compile/compatibly coexist. If `moe_cache_size>0` is used, target `llama_moe_cache`/`sched_copy_experts` changes expert-copy semantics and requires separate interaction audit (risk R4).
- **Multimodal/vision (`mtmd`), other architectures/tokenizer fixes, OpenCL/Vulkan/Metal/SYCL:** outside N3; included transitively in target but not validation scope.
- **`tekken-num3` text prompt parity / RAMforge tokenizer:** N3 may use explicit token IDs; native load pre-type support is required even for explicit IDs. Native tokenizer encode/decode parity with RAMforge's tokenizer is optional/later validation (see RAMforge M4).
- **New API surface not needed:** upstream `llama_batch_ext`/`llama_process`, DFlash, layer input embeddings, etc. Provider can keep existing `llama_batch`/`llama_decode`/`llama_get_logits_ith` compatibility (symbols remain, deprecated wrappers exist) without adopting extended features; must verify deprecation/macro/link behavior at build.

## 4. Upstream changes affecting forgeCORE native/provider (dependency map)

| Upstream refactor/feature | Files/anchors | Affected forgeCORE patches | Migration consequence |
|---|---|---|---|
| Per-architecture model classes; `llama_model_base`; `create_memory`/`get_memory_layers` moved into model classes (`b8cf501`) | `src/llama-model.h:820-1137` (`llama_model`), `:1138+` (`llama_model_base`), `src/llama-model.cpp:1472-1513` (`impl`), `:3095-3249`, `src/models/models.h`, all `src/models/*.cpp` | 0003, 0004, 0006, 0007, 0008, 0010, 0013 | Add provider state/hook fields to target `llama_model` pimpl; adapt `create_memory`/paged-KV selection at model-base/model-class layer; preserve per-arch memory layer filters (NemoChonk `get_memory_layers`, hybrid_idx) |
| Context graph/scheduler rewrite: `llama_process`/`llama_batch_ext`, `sched_reserve`, `sched_graph_realloc`, `sched_copy_experts`, `sched_child`/`ctx_other`, `llama_moe_cache` | `src/llama-context.h`, `src/llama-context.cpp:2121-2900` (`process_ubatch`/decode), `:3451-3570` (`sched_graph_realloc`/`graph_compute`/`sched_copy_experts`), `src/llama-moe-cache.*`, `include/llama.h:378-440` | 0004, 0006, 0007, 0010, 0011, 0012 | Re-author execution gate, eval/expert callbacks, node observer, staging around new scheduler/process paths; audit MoE cache copy callback vs external expert pointer/override behavior; preserve Busy/lifetime semantics |
| Memory interface/slot/cell rewrite; hybrid/iswa/dsa/msa/recurrent classes | `src/llama-memory.h`, `src/llama-memory-*.cpp/h`, `src/llama-kv-cache.cpp/h`, `src/llama-context.cpp:4566-4600` | 0006, 0007, 0008, 0011, 0013 | Paged-KV and external streaming KV observation must target `llama_memory_i` and new `llama_kv_cache` context/slot/prepare/update API; cannot mechanically port old cell arrays |
| CUDA backend split into many `.cu/.cuh` files; graph fusion/CUDA graph changes; new buffer vtable (`set_tensor_n`/`get_tensor_n`/`clear`), new scheduler copy hooks | `ggml/src/ggml-cuda/ggml-cuda.cu` (reduced; buffers ~1080-1460, graph compute 2915+, proc table 4275+), `ggml/src/ggml-cuda/mm.cu` (`mul_mat_id` ~560), `mm.cuh`, `internal-ops.cu/.cuh`, `fusion.cu`, `ggml/include/ggml-cuda.h` | 0009–0014 (and 0001/0010/0013 CPU/CUDA boundaries) | Re-author CUDA patches into target files/vtable; external expert/paged hooks must coexist with target CUDA graphs/fusion/MoE cache; patch 0014 metadata helps depend on patch 0011 re-author |
| GGML custom op/internal op mechanisms + changed CPU op/tiled layout | `ggml/include/ggml.h:2679-2720`, `ggml/src/ggml.c:6364-6445`, `ggml/src/ggml-impl.h:205-250`, `ggml/src/ggml-cpu/ggml-cpu.cpp:443-450`, `ggml/src/ggml-cpu/ops.cpp:12433-12500`, `ggml/src/ggml-cpu/tiled/tiled.cpp`, `repack.cpp:4591/4782/4873` | 0001, 0007, 0013, 0011 | `iqp.cpp` deleted; hooks move to tiled/repack/ops/custom paths; `ggml_custom_4d` already exists and custom params/internal op ID logic must not be broken by adding CUDA field |
| mmap page/prefetch API and lazy modes | `src/llama-mmap.cpp:655/706/907/1065`, `src/llama-mmap.h:53/91`, `src/llama-model-loader.cpp:570/924/1598-1625`, `src/llama.cpp:55-79` | 0002, 0003 | `llama_file::path()` already upstream (drop duplicate); new `llama_prefetch`/`llama_memory_ranges`; preserve no-prefetch mode and per-mapping page helpers; adapt mapping state/loader |
| Vocab pre-tokenizer regex engine + `tekken-num3` | `src/llama-vocab.cpp:643,2952-2953`, `src/llama-vocab.h:79`, new `src/llama-vocab-regex.cpp/.h`, `src/unicode.cpp`, `src/unicode-data.cpp` | None of 0001–0014 directly own vocab; provider `Tokenizer` wrapper and tests depend on behavior | No native patch needed for `tekken-num3`; validate target tokenizer and provider tokenizer tests/behavior; `llama_vocab` API symbols still present |
| Public C header/ABI changes | `include/llama.h` (context params/moe cache/process/batch ext/deprecations), `ggml/include/ggml-backend.h` (`fast_async_host_input`), `ggml/include/ggml.h` (new type/op ids, custom ops, tensor padding unchanged) | 0005 + all patch header fragments; forge-sys | Update forge-sys mirrors/probe constants; preserve forgeCORE C API additions; see [`ABI_FORGE_SYS_AND_PROVIDER_COMPATIBILITY.md`](ABI_FORGE_SYS_AND_PROVIDER_COMPATIBILITY.md) |
| Build/config and dependency graph | `src/CMakeLists.txt`, `ggml/src/ggml-cuda/CMakeLists.txt`, `CMakeLists.txt`, new files under `src/models/`, `ggml-cpu/tiled/`, CUDA split | native build | Clean rebuild required; old native patch anchors invalid; `scripts/setup-native.sh`/manifest pin/tag/checksums update only in authorized implementation campaign |

## 5. Revision/selection conclusion

**Recommended upstream target:** exact commit
`517de4be6d22b2a9d6612a384d8d4520ba519cd5`, upstream tag `b13531`
(2026-12-19). It is the earliest exact upstream commit containing the
NemoChonk architecture/graph/hybrid-state implementation, built-in MTP
completion, model-class memory refactor, `tekken-num3` pre-tokenizer with the
dedicated regex engine and initialization/Unicode fixes, and NemoChonk
recurrent rollback. It avoids the 20 unrelated commits to `9a618ae` and the 83
later commits to current master, including the optional `--kv-offload-dir`
feature.

**Unresolved / to verify in an authorized migration:** buildability of the
2,385-commit jump with the current toolchain, C++/CUDA/compiler requirements,
the exact target `CMake` backend defaults/options, and actual CPU/CUDA
regression status. Those are plan gates, not claims made here.
