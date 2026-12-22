# N2.2 — Native patch reconciliation matrix and dispositions

**Campaign:** `N2.2-NATIVE-BASELINE-ADVANCEMENT-IMPLEMENTATION` (forgeCORE-only;
issue [#12](https://github.com/NeonMC23/forgeCORE/issues/12), Project #6 item
`PVTI_lAHOBCifs84BwXpczhT57vg`). **Date:** 2026-12-22. **Manual validation:
NOT TESTED.**

**Upstream target (exact):** `517de4be6d22b2a9d6612a384d8d4520ba519cd5`
(tag `b13531`, 2026-12-19). **Previous baseline:** `v0.5.0`
`7fe450e19305b828c199d602c23a8337aaa1f03b`. **Ordered series:** 14 patches /
30 changed files, applied in manifest order to the exact target; replay,
patch-hash and applied-file-hash checks pass (`logs/hash_check.log`,
`logs/native_apply.log`, `logs/verify_series.log`, `logs/verify_native_pin.log`).
Manifest SHA-256: `1abc783c7dfba7862d8dc356a641db5178ff5a67dda4e53b03bad0d85fca7e15`.

All 14 prior patches failed direct `git apply --check` on the target (N2.1
record). Each was semantically re-authored against target source structure;
no patch intent or provider contract was silently dropped. Obsolete hunks are
retired only where the target removed/changed the anchored implementation and
an adapted replacement is present.

## 1. Ordered patch dispositions

| Order | Patch file | Files | SHA-256 | Disposition and target adaptation |
|---|---|---|---|---|
| 1 | `0001-ggml-backend-observability-and-expert-hooks.patch` | 8 | `9a75bd381404f4d2e0dc856b1c0ebd2596fbed367e9e304551bfb4641fd3caec` | **Adapted; obsolete hunk retired.** `ggml_tensor::expert_data` replaces the target padding slot in place (ABI size unchanged); CPU node-dispatch observer/abort hooks and CPU override/counter hooks applied to target backend, `ggml-cpu.c`, `ggml-cpu.cpp`, `repack.cpp` and `ggml.c`. The obsolete `ggml-cpu/iqp.cpp` hunk is retired because target removed `iqp.cpp`; replacement stock/tiled/repack paths are covered. |
| 2 | `0002-llama-mmap-load-mode-and-page-control.patch` | 5 | `f1ee8b5205757f21b3a61abe691ad4b71dbdfce18a9eea238ea029b561f66750` | **Adapted; duplicate hunk retired.** Mmap-no-prefetch load mode 5, page release/prefetch/mincore sampling helpers and mapping-range sampling adapted to target `llama-mmap`/lazy-mapping implementation and target model loader (`src/llama-model.cpp` added to the patch). The redundant `llama_file::path` hunk is retired (target already exposes it). |
| 3 | `0003-llama-model-residency-and-expert-contracts.patch` | 2 | `e88f2ea00c938d502393c81b54d2745a64a89ef2e225673456ff59c64211af6e` | **Adapted.** Model lifetimes/residency, tensor-mapping metadata, memory breakdown and MoE expert-slice binding re-authored onto target model classes/split implementation (`llama-model.cpp`/`.h`). |
| 4 | `0004-llama-context-runtime-staging-and-expert.patch` | 2 | `d1390d0c0f52087d3d6d0c34a5b22ace545f339a3e0064aba8243f778614c510` | **Adapted.** Context lifetime gate/observer, expert demand/release boundary, CUDA staging/pooling contracts and public C wrappers integrated with target context scheduler/process flow and MoE-cache/scheduler hooks. |
| 5 | `0005-llama-public-api-contracts.patch` | 1 | `3c5512a4466bbc4ea07074ba6c92c5409faea64fe31eedda7f30d96d65138222` | **Adapted.** Public C ABI declarations/structs for residency, mapping, observation, staging and expert-boundary contracts reinserted into target `include/llama.h` without changing target `llama_context_params` field order. |
| 6 | `0006-paged-kv-native-execution.patch` | 9 | `7be712c93504e850d3dcfccef7f41efdf46177ab689f285675362091ae3b24fd` | **Adapted.** Opt-in CPU external paged-KV execution (metadata-only KV cache, block registry, per-sequence block tables, direct K/V store and attention custom ops) re-authored on target memory/KV transaction/graph model. Added a target-specific paged architecture guard in the context constructor before model-class `create_memory` overrides (e.g. DSV4) can bypass the base guard; unsupported architectures are rejected. |
| 7 | `0007-streaming-execution-resources.patch` | 9 | `19bd5d3f2739271b6512b08b5f516b4b44216bad966bab02627b6528d068ee39` | **Adapted; obsolete hunk retired.** Unified streaming resource registry and direct dense/expert consumption re-authored onto target model/context/KV structures; CPU dense/expert override hooks added to target stock/tiled/repack paths. Obsolete `iqp.cpp` hunk retired. |
| 8 | `0008-paged-kv-qwen2moe.patch` | 2 | `674e86ab6d19ee7034cc596d7e8a329db9f5204d0b286ee44d12ed879427d1c6` | **Adapted.** Qwen2moe external paged-KV eligibility added in target configuration checks (standard-attention/homogeneous/CPU/format constraints preserved; unsupported combinations reject explicitly). |
| 9 | `0009-cuda-non-owning-external-device-buffer.patch` | 2 | `e6b1ee9abd61256d965415a5c632a7f821699586e5ca68b499cb5b62a059dab2` | **Adapted.** Non-owning CUDA device-buffer wrapper (`ggml_backend_cuda_buffer_from_device_ptr`, `owns_device_ptr`) adapted to target split CUDA buffer context/vtable and registry proc exposure. |
| 10 | `0010-cuda-external-expert-streaming.patch` | 7 | `17e599774b1460d80161f612ad6a431667676060d5318f108a04dd29e28887d0` | **Adapted; split-tree hunks.** External expert pointer-table CUDA buffer wrapper/helpers and `MUL_MAT_ID` consumption/counters applied to target `mm.cu`/`mm.cuh`, `fusion.cu` sync/fusion bypass and target placement/flag handling. |
| 11 | `0011-cuda-native-paged-kv-attention.patch` | 11 | `c2c26ec0ad94173da37e33172b52c819f75d8f97dc8f6a4e268a622870af3c52` | **Adapted; obsolete hunks replaced.** CUDA custom-op callback, CUDA paged-KV descriptor/kernels/procs, CUDA graph emission and KV-CUDA validation/meta helpers re-authored on target split CUDA tree (`ggml-cuda.cu`, `common-context.cuh`, headers). Old `ggml-cpu/ops.cpp` and `ggml-cuda/common.cuh` hunks were retired/replaced by target custom/internal-op and split-context mechanisms. |
| 12 | `0012-cuda-async-event-interop.patch` | 4 | `cb685afbea5b08cb5198ae100117fd51d1b3e51baa001a841a692e039ea93254` | **Adapted.** CUDA event record/wait backend procs and single-CUDA-backend context C wrappers added to target registry proc table/header with no global synchronization. |
| 13 | `0013-expert-fallback-coverage-counters.patch` | 9 | `d4691b6cb77e6d5f47629c415549a5fa3bad2884145d1fd8c4e377f676c3d46b` | **Adapted; obsolete hunk retired.** Routed-expert fallback/coverage counters and additive C API applied across target CPU stock/repack and split CUDA `mm.cu`/`mm.cuh`/`fusion.cu` paths; eager tables/synchronization preserved; obsolete `iqp.cpp` hunk retired. |
| 14 | `0014-paged-kv-metadata-stream-ordering.patch` | 1 | `7e4f4480c9465281f1cf645373ca163df771eb4d7dc0af2c5a935dd24f8ef86f` | **Adapted.** Paged-KV CUDA metadata uses stream-ordered `cudaMallocAsync`/`cudaMemcpyAsync(..., ctx.stream())`/`cudaFreeAsync` on the target compute stream so metadata is visible and retained through completion. |

## 2. Changed-file hash inventory (applied to target)

The manifest records the ordered series plus `applied_state.files_sha256`.
Replay in a fresh target checkout produced 30 changed files; `verify-series`
and `verify-native-pin.sh` confirm the replay is byte-for-byte identical to
the applied native source tree.

| Changed file | SHA-256 after series |
|---|---|
| `ggml/include/ggml-cpu.h` | `0c51b7a78469d84c93b2a685d1a101ae77f142cabc997a8bb5e6acd9d9c559a5` |
| `ggml/include/ggml-cuda.h` | `1b6ba110a89def673e2f7053d5828e012ee544e49048116b079debb725392301` |
| `ggml/include/ggml.h` | `77ff97920bf19aecdc747e9c476d6d89d4d4f1badcf4149bfe2ef23c486f31dd` |
| `ggml/src/ggml-backend-meta.cpp` | `a582a896b4c6a6cdc5e2678e3db74821144f95cdd7c17abd7d8661b4509b5f17` |
| `ggml/src/ggml-backend.cpp` | `d7aa4b60571e78d56a4fe61ab3221754ddcdee0521e88435917d4f94f82011db` |
| `ggml/src/ggml-cpu/ggml-cpu.c` | `86fa43a5acc5686fb050880eb6dfd0aef8642b59172170006df1f39c71e4dc62` |
| `ggml/src/ggml-cpu/ggml-cpu.cpp` | `6044d28d04dbfd610189848689eac94112dcad49b799799c756337e733ddf6fa` |
| `ggml/src/ggml-cpu/repack.cpp` | `42d27253a4f04e116435b7c7556907389e0cf77ad73e99020ea93ddb568b16b6` |
| `ggml/src/ggml-cuda/common-context.cuh` | `c03e7b6a793a6edf2033fa7c843e76b6dbcc23774cc6cad26c1ef9e0b898b343` |
| `ggml/src/ggml-cuda/fusion.cu` | `a844ec9fd895ca9a692b8001bf86fe006c1eccd5c6d819ce67b593b12169085d` |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `88fe865678fecc3aa5e7707b4d4e862c33c62cd8917a289cb8c02b6f49c40af2` |
| `ggml/src/ggml-cuda/mm.cu` | `bf9238878c8d4b96cd0e1b08a67686112c86ef19cef8c5171f7fd09d482e2895` |
| `ggml/src/ggml-cuda/mm.cuh` | `29fa82126c9cbb232604b20a4e24d697d94fbd5489b3253cdad4d9fab304d87a` |
| `ggml/src/ggml-impl.h` | `da5cea03c979df3268d46baa57462f2f5f1f93518125021eddb50f4ac02cc6dd` |
| `ggml/src/ggml.c` | `c73d5b4632be456a22a7d6a1fc8431b073c837dcf1995674f510ec75f8fb2fd4` |
| `include/llama.h` | `5b72a91c382b93ebc655abe642415517add79385fdd74e9dd8f8c30617fcc714` |
| `src/llama-context.cpp` | `5ee7f9c77edeed3d2d7c76e7b8be5ecb61f7917cc599a93134747b6d3c98589e` |
| `src/llama-context.h` | `fe80522b5b7b70d4811cdcc7d3809b13413500f74ec599f2159f328132ec8c24` |
| `src/llama-cparams.h` | `b3181f0f210948e65577e7b9d63880b2d34b5b354eadeeb246469795ac757fd8` |
| `src/llama-graph.cpp` | `ef22d534bb752aad240f4f540a86ebd5464bd14def51e1fa75e3d8802f53f9ab` |
| `src/llama-graph.h` | `9b4477b1a8f29ea506c4cb11162cd7660f839938be5e153bc878a28ac198784f` |
| `src/llama-kv-cache.cpp` | `388fb53cdee88bf1a3d4823e61aa8a129a03698d7caee648e47c5709b7cb6d13` |
| `src/llama-kv-cache.h` | `57afa109271ab143ea82d79d94f7807f3cbc2690c1a176333efd489dfbe92bd7` |
| `src/llama-memory.h` | `88012facae5520ec54311ca18d2671f90a7dd6774c0a99b4459d78bc626e55fd` |
| `src/llama-mmap.cpp` | `cd2a9b5b46260eb5da096a8892d9e73c098c3a60e36b5bd29a2a54141169f942` |
| `src/llama-mmap.h` | `b9fbd8c6f598cc0b22df35bc6d5ab6c527a6d90e4dfc7fda6ebee3f52d8d686d` |
| `src/llama-model-loader.cpp` | `b5c850a43f52ea7d85b3f84140bf9a2cad191797081ed346ffaadc8f31929393` |
| `src/llama-model.cpp` | `6e32775ae675d5fc5003475b6b90f462641e945defbaa65bc1468e17c611750f` |
| `src/llama-model.h` | `c11aa2aa5e4e506fd855a8cbbb91aa941281f406e0b43e29b6cad5c60e6b9231` |
| `src/llama.cpp` | `ecbab1ff30e118951fe0528a3812c22382f4fd9b5067e33e46e7e167caf84521` |

## 3. Retired / replaced hunks and target-only notes

- `ggml/src/ggml-cpu/iqp.cpp`: removed upstream; hunks in old 0001/0007/0013
  are retired. Replacement behavior is exercised on target stock, tiled and
  repack CPU paths (and CUDA paths for 0013).
- `ggml/src/ggml-cpu/ops.cpp` and old `ggml/src/ggml-cuda/common.cuh` hunks:
  replaced by target custom/internal-op and split CUDA context mechanisms in
  adapted 0011/0013.
- Duplicate `llama_file::path` hunk: retired in adapted 0002.
- `llama_context::create_memory` dispatch: target model classes override
  `create_memory` (for example `src/models/deepseek4.cpp`), so the adapted
  0006 guard is enforced at context construction in `src/llama-context.cpp`
  before the virtual call, preserving explicit unsupported-architecture
  rejection verified by `paged_kv_execution::unsupported_configurations_are_rejected_explicitly`.
- Target `llama_kv_cache::state_write_data` adds two serialized `u32`
  attention-rotation widths (`n_rot_k`, `n_rot_v`). The Rust paged-KV bridge is
  updated internally (capacity/parser/writer) to the target state format;
  non-zero rotation widths are rejected explicitly for the unquantized
  F32/F16/BF16 paged bridge. This is not a public Rust API or C ABI addition.

