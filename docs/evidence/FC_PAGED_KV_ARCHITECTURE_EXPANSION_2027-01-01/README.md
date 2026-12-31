# FC-PAGED-KV-ARCHITECTURE-EXPANSION NemoChonk architecture findings and GPT-NeoX paged-KV validation (2027-01-01)

**Repository:** forgeCORE (`NeonMC23/forgeCORE`)
**Tracking issue:** [#36](https://github.com/NeonMC23/forgeCORE/issues/36)
**Baseline public `main`:** `d977471be1e89318a1e34c1ff559029c41808c33`
(FC-REAL-MODEL-VALIDATION evidence)
**Branch/worktree:** `campaign/paged-kv-architecture-expansion` /
`/var/tmp/forgecore-paged-kv-architecture-expansion`
**Validated code HEAD:** `594f620885efc54a0de65c944e0e469cc55ed2cc`
**Implementation commits:**

- `86048a1a368b575b032418fb55d6aad511f40d7d` — `feat(native): gate paged-KV architectures and add GPT-NeoX parity`
- `594f620885efc54a0de65c944e0e469cc55ed2cc` — `test(paged-kv): add deterministic GPT-NeoX fixture and coverage`

**Native provenance:** upstream tag `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5` unchanged; **19 ordered patches / 30
changed files**; manifest SHA-256
`5db2fecc52d1099b815a346d77540f1bc68e28c0502b6a76d41f55cbabb390d0`
(additive patch 0018 SHA-256
`45ac393e6f026ee9f22f97b888ca2a4e5663802fb2716a37cb7f156799e847ca`;
additive patch 0019 SHA-256
`1b3d0b5ed7aac0b687bed336fe667272068e8315730b2d877b34275701199781`).
**Status:** NemoChonk actual architecture/topology and fail-closed paged-KV
rejection documented; GPT-NeoX added as a verified standard-attention
architecture and validated on real GPT-NeoX-20B CPU paged-KV and the
deterministic `tiny-gptneox.gguf` fixture on CPU and RTX 3050 CUDA; existing
Qwen2.5 CPU/CUDA paged-KV and RTX 3050 ownership suites revalidated. NemoChonk
model-level paged-KV is **blocked by architecture**, not by eligibility
omission; full-model NemoChonk/DeepSeek/GPT-NeoX-20B GPU residency is blocked
by 4 GiB VRAM and not claimed. End-to-end generation/quality/performance/manual
validation is **NOT TESTED/not claimed**. Strict Clippy remains blocked by the
same seven pre-existing library diagnostics.

## 1. Result and decisions

| Area | Result |
|---|---|
| NemoChonk actual artifact | `general.architecture=nemochonk`; 40 layers; 32 recurrent SSM/Gated-DeltaNet layers (`attention.head_count_kv=0`) and 8 standard-attention layers (3, 7, 12, 17, 22, 27, 32, 36) with 16 heads / 1 KV head / head dim 256; no RoPE; separate Q-index/key indexer cache (4 heads, key length 128, top-k 2048); `llama_memory_hybrid_idx` = recurrent state + attention KV + indexer KV |
| NemoChonk paged-KV admission | Rejected fail-closed at `llama_arch_supports_paged_kv`; verbose native error `paged KV execution is not supported for architecture nemochonk`; a diagnostic capability-gate bypass also failed closed at `paged KV execution does not support separate indexer/sparse-attention caches` |
| NemoChonk next viable path | Existing non-paged hybrid contiguous memory (`llama_memory_hybrid_idx`) with current CPU/CUDA placement and MoE cache; model-level external paged-KV needs a separate hybrid paged-memory contract and kernels for recurrent state, attention KV pages, indexer K pages and QSA top-k masking |
| Other available real architectures | Surveyed `deepseek2` MLA, `qwen4exp`/`lfm3` hybrid, `idol` diffusion/decoder, `whisper` encoder-decoder, existing `llama`/`qwen2`; only `gptneox` is an additional standard-attention homogeneous model suitable for the current contract |
| GPT-NeoX capability gate | Patch 0018 centralizes admission in `llama_arch_supports_paged_kv` (`llama`, `qwen2`, `qwen2moe`, `gptneox`), replaces the three scattered allowlists, and explicitly rejects nextn/MTP layers and separate indexer/sparse-attention caches |
| GPT-NeoX paged CPU parity | Patch 0019 matches the baseline flash numerical path (F16/F32 vector FMA accumulation, F32-to-F16 graph cast for F32 V and FMA-contracted softmax sum update); real GPT-NeoX-20B matches contiguous baseline exactly (`0.000000000`) for flash/no-flash F16/F32, and Qwen2.5 remains exact |
| Deterministic coverage | New `tiny-gptneox.gguf` fixture (2 layers, fused QKV, partial RoPE 4/8, parallel residual, F32) passes CPU paged parity across flash/no-flash F32/F16/BF16; RTX 3050 model-level CUDA paged-KV passes F32/F16/BF16 |
| Real model validation | GPT-NeoX-20B CPU paged-KV exact on both prompt and next token; Qwen2.5 CPU paged-KV/streaming and RTX 3050 model-level CUDA paged-KV revalidated; NemoChonk and DeepSeek public paged-context tests reject fail-closed |
| Repository validation | CPU/CUDA-linked workspace **623 passed / 0 failed / 105 ignored** top-level each across 62 summaries (all numbered blocks 640/0/105); `paged_kv_execution` 12/0; `cuda_paged_kv_real` 7/0; `cuda_paged_kv_ownership_real` 10/0; `scripts/verify.sh --cuda` exit 0; fmt/docs/fixtures/native-pin/hash/diff pass; no new Clippy warning |

## 2. Architecture findings from actual artifacts and native source

### 2.1 NemoChonk is a heterogeneous hybrid model

Observed from the unmodified two-shard NemoChonk Nano 95B-A7B artifact
(`...-00001-of-00002.gguf` 49,524,185,280 B and `...-00002-of-00002.gguf`
3,858,659,584 B; GGUF v3; 1,048 tensors; 56 MXFP4 expert tensors) and the
pinned native source:

- Metadata: `nemochonk.block_count=40`, `embedding_length=3072`,
  `attention.head_count=16`, `attention.key_length=256`,
  `attention.value_length=256`, `attention.layer_norm_epsilon=1e-6`,
  `attention.layer_norm_rms_epsilon=1e-5`,
  `attention.indexer.head_count=4`, `attention.indexer.key_length=128`,
  `attention.indexer.top_k=2048`, `ssm.conv_kernel=4`,
  `ssm.inner_size=1536`, `ssm.state_size=128`, `ssm.group_count=24`,
  `ssm.time_step_rank=24`, `hyper_connection.count=3`,
  `expert_count=512`, `expert_used_count=10`, `expert_shared_count=1`,
  `rope.freq_base=10000`.
- `attention.head_count_kv` is a 40-entry array with 32 zeros and eight ones
  at layers **3, 7, 12, 17, 22, 27, 32, 36**. `models/nemochonk.cpp` sets
  `is_recr_impl[i] = n_head_kv(i) == 0`: 32 recurrent SSM/Gated-DeltaNet
  layers and 8 attention layers. Attention layers have `head_count=16`,
  `head_count_kv=1`, key/value length 256. `llama_model_rope_type` returns
  `LLAMA_ROPE_TYPE_NONE` for `LLM_ARCH_NEMOCHONK`.
- The artifact's indexer tensors are loaded only for non-recurrent layers;
  `models/nemochonk.cpp::get_memory_layers` sets `res.idx` for dense attention
  layers and sets `use_idx = true`. `llama_memory_hybrid_idx` constructs:
  attention KV cache (`llama_memory_hybrid` base), recurrent SSM state cache
  (base hybrid memory), and a **separate K-only indexer cache** (`mem_idx`,
  built by fooling `llama_kv_cache` into MLA-style no-V caching with
  `indexer_head_size` and a separate layer filter).
- The graph uses `build_inp_mem_hybrid()`. Recurrent layers execute
  `build_gdp` over recurrent state; attention layers execute `build_mqa`,
  which calls `build_indexer_mask` on a separate `llama_memory_hybrid_idx`
  indexer cache and, once indexer cache length exceeds `top_k=2048`, computes
  `ggml_lightning_indexer` scores, `ggml_top_k` indices and a sparse top-k
  attention mask passed to `build_attn`.
- Model-level `llama_model_n_head_kv()` returns `hparams.n_head_kv(0)` = **0**
  because layer 0 is recurrent. Rust `Model::n_head_kv()` and any
  `PagedKvLayout` built from model getters therefore also see zero KV heads
  and cannot describe a homogeneous cache.

### 2.2 Why the current model-level paged-KV path cannot host NemoChonk

The native paged path is a single homogeneous cache contract, not a hybrid
memory contract:

1. `llama_model::create_memory(params)` with `params.paged_kv=true` checks the
   architecture gate and then directly returns one `new llama_kv_cache(...)`,
   bypassing the normal `get_memory_layers`/`llama_memory_hybrid_idx` path.
   That single cache assumes every model layer owns homogeneous K/V entries;
   NemoChonk has 32 layers with no KV head and 8 layers with MQA attention.
2. `llama_kv_cache` paged admission requires
   `hparams.n_layer() == layers.size()`, nonzero homogeneous head geometry
   across layers, no SWA/MLA/PLE/multi-position extensions, and no
   indexer/sparse-attention cache or nextn/MTP layer. NemoChonk fails the
   layer/geometry assumptions and carries a separate indexer cache.
3. The paged CPU attention kernel accepts only query, positions, sequence ids
   and causal position filtering; it has no parameter or storage contract for
   the QSA top-k mask, the indexer K cache or recurrent state, and the paged
   graph/store path has no representation for a 32-layer recurrent state.
4. `PagedKvLayout`/FFI layout is a single `[layer][slot][kv_head][head_dim]`
   block shape with homogeneous `n_layer`/`n_head_kv`/`head_dim`. It cannot
   express mixed recurrent/attention layers, layer-filtered caches or the
   indexer's separate 4-head/128-dim K-only cache.

Consequently NemoChonk is rejected fail-closed at the architecture gate; a
temporary diagnostic build that allowed `nemochonk` through the gate alone
then reached the explicit `paged KV execution does not support separate
indexer/sparse-attention caches` rejection. Adding eligibility would not make
paged execution correct and was deliberately not done.

### 2.3 Next viable generic execution path for NemoChonk

The sound path today is the native non-paged hybrid memory already implemented
by `llama_memory_hybrid_idx` (contiguous recurrent state + attention KV cache
+ indexer K cache) together with existing placement/offload and model-owned
MoE cache. Supporting model-level external paged-KV for NemoChonk would
require a separate, explicitly designed hybrid paged-memory contract covering:
recurrent-state storage/rollback, attention-layer K/V pages, indexer K pages,
sparse QSA top-k mask production/consumption, per-sequence page tables for
both caches, and CPU/CUDA kernels. That is a new architecture-tier contract,
not a generic eligibility-list extension; it is **not implemented or claimed**
here.

### 2.4 Other real artifacts and why GPT-NeoX was selected

Available real GGUFs were inspected by header metadata: `nemochonk`, `deepseek2`
(MLA), `qwen4exp` and `lfm3` (hybrid), `idol` (diffusion/decoder), `whisper`
(encoder-decoder), `llama`, `qwen2` (already supported) and `gptneox`.
Only `gptneox` is an additional standard-attention, single homogeneous causal
KV cache architecture that can honestly share the current paged-KV contract.

Real GPT-NeoX-20B artifact facts (unmodified
`gpt-neox-20b.i1-Q4_K_M.gguf`, 13,135,032,320 B, GGUF v3):
`general.architecture=gptneox`, 44 blocks, `embedding_length=6144`,
`feed_forward_length=24576`, `attention.head_count=64`,
`attention.head_count_kv` absent (native default equals `head_count`, observed
64 KV heads, head dim 96), `rope.dimension_count=24` (partial RoPE on 24 of 96
dimensions), `use_parallel_residual=true`, fused `attn_qkv` weights, and
standard `build_qkv`/`build_rope`/`build_attn` graph with one KV cache. Native
`llama_model_rope_type` uses normal RoPE; no MLA/SWA/indexer/recurrent/MTP
features are present. This is a genuine architecture, not a shape-only guess.

## 3. Changes and defects fixed

### 3.1 Patch 0018: centralized capability gate and fail-closed structural checks

`patches/0018-paged-kv-architecture-capability-gate.patch` changes four
existing files (`src/llama-context.cpp`, `src/llama-kv-cache.cpp`,
`src/llama-model.cpp`, `src/llama-model.h`):

- Adds `llama_arch_supports_paged_kv(llm_arch)` in `llama-model.cpp` and
  declares it in `llama-model.h`, returning true only for `LLAMA_ARCH_LLAMA`,
  `LLAMA_ARCH_QWEN2`, `LLAMA_ARCH_QWEN2MOE` and `LLAMA_ARCH_GPTNEOX`.
- Replaces the three duplicated allowlist conditions in `llama-context.cpp`
  (context init), `llama-kv-cache.cpp` (cache constructor) and
  `llama-model.cpp` (`create_memory`) with the shared gate and a uniform
  architecture-specific error message. This also prevents model-specific
  `create_memory` overrides from bypassing context admission.
- Adds explicit fail-closed rejection in `llama_kv_cache` paged admission for
  `hparams.n_layer_nextn != 0` (nextn/MTP layers) and for non-zero
  `indexer_n_head`/`indexer_head_size`/`indexer_kpool` (separate indexer or
  sparse-attention caches), while keeping all existing SWA/MLA/PLE/
  multi-position, placement, dtype, ALiBi/soft-cap and homogeneous-geometry
  checks.
- No model-name string check, Rust API, C ABI, contract version or upstream pin
  change.

### 3.2 Patch 0019: baseline flash accumulation parity (real GPT-NeoX defect)

After adding GPT-NeoX eligibility, real GPT-NeoX-20B CPU paged-KV exposed a
numerical divergence in flash-attention mode while no-flash parity was exact:

- Observed failure on the first GPT-NeoX run:
  `paged_kv_native_real flash-f16: prompt logits differ: max abs diff 0.625267 > 0.0002`.
  A temporary probe showed prompt `[1,2,3]` and prompt `[1,2]` + next `[3]`
  both diverged by the same `0.626941681` once three KV positions existed,
  while one/two-token states and all no-flash cases matched exactly. Baseline
  flash vs baseline no-flash also differed by ~0.65 on this 44-layer Q4_K
  model because of amplified arithmetic ordering, demonstrating that
  bit-accurate matching of the selected baseline path (not just mathematical
  equivalence) is required.
- Cause: `ggml-cpu` flash attention is compiled with `-march=native` (AVX-512/
  FMA) and uses `ggml_vec_mad_f16_f32`/`ggml_vec_mad_f32` plus an FMA-contracted
  `S = S*ms + vs` softmax-sum update; `src/llama-kv-cache.cpp` is built without
  FMA flags. The paged scalar loop matched at <=2 KV positions (where the
  scaling/sum operands are trivial) but differed by 1 ULP at 3+ positions,
  which the deep quantized model amplified to ~0.6 logit units. BF16 V also
  needed the baseline F32-vector FMA path (`v_to_float` + `ggml_vec_mad_f32`)
  rather than a plain scalar multiply-add.
- Fix (`patches/0019-paged-kv-flash-f16-accumulation-parity.patch`, only
  `src/llama-kv-cache.cpp`): adds runtime-dispatched AVX-512/AVX2 F16-vector
  and F32-vector FMA mad helpers with scalar fallback, uses the graph-equivalent
  F32-to-F16 V cast in flash mode, and applies an FMA-contracted softmax sum
  update (`fmaf`/target-FMA helper when CPU supports FMA, plain update
  otherwise) to match the baseline kernel. No C ABI/Rust API change.
- Verified: real GPT-NeoX-20B `paged_kv_native_real` now reports
  `prompt_diff=0.000000000 next_diff=0.000000000` for flash-f16, flash-f32,
  noflash-f16 and noflash-f32; real Qwen2.5 remains `0.000000000` in all four
  cases. Tiny GPT-NeoX passes F32/F16/BF16 flash/no-flash CPU parity.

### 3.3 Deterministic fixture and permanent tests

- `scripts/make-tiny-gguf.py --gptneox` writes a deterministic (seed 12)
  GPT-NeoX fixture: vocab 11 GPT-2 BPE, embedding 32, 4 heads, 2 layers,
  FFN 64, context 64, `use_parallel_residual=true`, `rope.dimension_count=4`
  (partial RoPE on 4 of 8 head dims), fused QKV and biases, F32 weights,
  padded to 4096 bytes. Committed as
  `crates/forge-core/tests/fixtures/gguf/tiny-gptneox.gguf` (SHA-256
  `95587a479f83d0b7fd8e4c9cad5b51e1afa47660d185004791faaddfe467e2e1`);
  `scripts/generate-gguf-fixtures.sh` and `SHA256SUMS` include it;
  `FORGE_TEST_MODEL_GPTNEOX` overrides it.
- `paged_kv_execution::gptneox_paged_matches_contiguous_f32_f16_bf16` compares
  paged vs contiguous logits and incremental next-token logits for flash/
  no-flash and F32/F16/BF16, exercising fused QKV, partial RoPE and parallel
  residual.
- `cuda_paged_kv_real::native_cuda_model_paged_kv_gptneox_prefill_decode_append`
  runs the same tiny GPT-NeoX model-level paged-KV path fully offloaded on the
  RTX 3050 for F32/F16/BF16 including prefill, incremental decode, append and
  corruption sensitivity.
- `real_model_artifacts::paged_kv_context_rejects_out_of_scope_artifact` now
  treats `gptneox` as inside the documented scope; the opt-in
  `paged_kv_native_real` generic test is used for real GPT-NeoX-20B and remains
  the real-model parity harness.

## 4. Executed validation matrix

Environment: Linux x86_64, GCC 16.2.1, Rust 1.88.0 for MSRV/build/test
(`/usr/bin/cargo` 1.100.1 for fmt/clippy/rustdoc), CMake 4.5, CUDA 13.5.37,
NVIDIA GeForce RTX 3050 Laptop GPU (driver 620.85.02, 4096 MiB total / 3790 MiB
visible). Native trees: `/var/tmp/forgecore-paged-kv-architecture-expansion-native`
with CPU `build` and CUDA `build-cuda`.

### 4.1 Native provenance and builds

- `python3 scripts/native_patches.py hash-check`: 19 patch hashes verified.
- `verify-applied`: all 30 patched files match manifest hashes.
- `verify-series`: all 19 patches apply cleanly to upstream `b13531`
  `517de4be...` and reproduce the applied tree (30 changed files).
- Clean CPU and CUDA native configure/build logs exist for the isolated trees;
  final incremental CPU/CUDA `llama` rebuilds succeeded after patch 0019.
- `scripts/verify-native-pin.sh`: exit 0 (see machine-readable results).

### 4.2 Architecture/admission evidence

| Check | Result |
|---|---|
| NemoChonk metadata/topology | 40 layers; 32 recurrent (`n_head_kv=0`) + 8 attention at 3/7/12/17/22/27/32/36; heads 16/1, K/V length 256; no RoPE; indexer 4 heads x 128, top_k 2048; `llama_memory_hybrid_idx` three-cache memory |
| NemoChonk public paged gate test (`real_model_artifacts` with shard 1) | **1 passed / 0 failed**; `architecture=nemochonk error=context error: context creation failed` |
| NemoChonk verbose native rejection | `llama_init_from_model: failed to initialize the context: paged KV execution is not supported for architecture nemochonk` |
| DeepSeek control paged gate test | **1 passed / 0 failed**; `architecture=deepseek2 error=context error: context creation failed` |
| DeepSeek verbose native rejection | `llama_init_from_model: failed to initialize the context: paged KV execution is not supported for architecture deepseek2` |
| Diagnostic gate bypass (scratch tree, not final) | reached fail-closed `paged KV execution does not support separate indexer/sparse-attention caches` |

### 4.3 Real GPT-NeoX-20B and Qwen2.5 CPU paged-KV

| Test / model | Result |
|---|---|
| `paged_kv_native_real --ignored` (`FORGE_PAGED_KV_MODEL=gpt-neox-20b`) | **1 passed / 0 failed**; all four cases (flash/no-flash x F16/F32) `prompt_diff=0.000000000`, `next_diff=0.000000000`, next token 7785 (`"."`), reads 59136, writes 264; final run elapsed 29162/23524/19667/21269 ms |
| `paged_kv_native_real --ignored` (`FORGE_PAGED_KV_MODEL=Qwen2.5-1.5B`) | **1 passed / 0 failed**; all four cases `0.000000000`; next token 12095 (`","`), reads 7056, writes 168 |
| `paged_kv_real --ignored` (`Qwen2.5`) | **1 passed / 0 failed**; flash-f16 and noflash-f32 max diff `0.000000000` |
| `streaming_native_real --ignored` (`Qwen2.5`) | **1 passed / 0 failed**; combined dense+paged all four cases `0.000000000`, dense consume 2, kv reads 7056/writes 168 |
| `paged_kv_execution` (default fixtures) | **12 passed / 0 failed** including `gptneox_paged_matches_contiguous_f32_f16_bf16` (all flash/no-flash x F32/F16/BF16) and existing tiny-llama/lifecycle/multi-sequence/COW/truncation/failure coverage |

### 4.4 RTX 3050 CUDA paged-KV and regressions

| Test | Result |
|---|---|
| `cuda_paged_kv_real --ignored` with `FORGE_PAGED_KV_MODEL=Qwen2.5` | **7 passed / 0 failed**; includes new tiny GPT-NeoX F32/F16/BF16 model-level test, existing tiny Qwen2MoE test, standalone GQA/head_dim128, multi-sequence/COW, lease-hold, and real Qwen2.5 model-level test (prompt diff 0.304083824 within 0.318765879 spread, remap 0.0, corruption 11.664314270) |
| GPT-NeoX tiny CUDA details | F32: prompt 1.5e-8, fourth/fifth 2.2e-8, corruption 0.014079899, reads 168, writes 12, metadata 36880; F16: prompt 6.337e-6, fourth 6.717e-6, fifth 5.949e-6, corruption 0.014077753; BF16: prompt 1.19e-7, fourth/fifth 1.04e-7, corruption 0.014104843 |
| `cuda_paged_kv_ownership_real --ignored` | **10 passed / 0 failed** (populated fork/COW, byte transaction rollback, D2D copy/stream ordering, owner-thread retirement, Context/queue teardown, mutation-integrity guards) |
| `scripts/verify.sh --cuda` | exit 0; native pin verify + ldd pass, `accelerator_probe_smoke` 1/0, `gpu_offload_smoke` 1/0, `forge-staging` ignored 11/0 (2 filtered) |

### 4.5 Workspace, lint, docs, fixtures and provenance checks

- `cargo check --workspace --all-targets --offline --locked`: exit 0 on both
  CPU and CUDA-linked builds; only the two pre-existing `forge-core` library
  warnings.
- `cargo test --workspace --offline --locked`: CPU and CUDA-linked each
  **623 passed / 0 failed / 105 ignored** across 62 top-level summaries (59
  test binaries + 3 doc-test blocks); including 17 nested child-process blocks
  logs contain 79 result blocks summing to **640 passed / 0 failed / 105
  ignored**.
- `cargo fmt --all -- --check` (1.100.1): exit 0.
- `cargo clippy --workspace --all-targets --offline --locked` (1.100.1):
  exit 0 with the same seven pre-existing library warning lines plus the
  pre-existing one ownership-test warning; the touched test code produces no
  new warning. Strict `-D warnings`: exit 101 on the same seven pre-existing
  library diagnostics.
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --offline --locked`:
  exit 0.
- `scripts/check-docs.sh`: 971 relative links in 169 files, 0 missing.
- `scripts/check-fixtures.sh`: 28 structural files and 6 model fixture
  SHA-256 hashes verified.
- `scripts/verify-native-pin.sh`: exit 0; `git diff --check`: exit 0; both
  recorded in `validation-results.json`.

## 5. Evidence classes and boundaries

- **Actual artifact metadata/topology (HARDWARE/REAL-MODEL metadata):**
  NemoChonk two-shard metadata/tensor layout and native source inspection;
  GPT-NeoX-20B metadata/description and actual CPU paged execution.
- **Admission acceptance/rejection:** NemoChonk and DeepSeek are rejected
  fail-closed with architecture-specific native errors; GPT-NeoX is accepted
  only through the shared capability gate and homogeneous-cache checks.
- **Native paged-KV operations:** CPU external host blocks validated on real
  GPT-NeoX-20B and Qwen2.5-1.5B plus tiny fixtures; CUDA external device
  blocks validated on RTX 3050 for tiny GPT-NeoX, tiny Qwen2MoE, standalone GQA
  and real Qwen2.5.
- **Real-model prefill/decode:** real GPT-NeoX-20B prompt prefill and one-token
  decode compared against contiguous baseline; real Qwen2.5 CPU/CUDA paths
  revalidated. No real-model CUDA paged-KV test for GPT-NeoX was run because
  the 13 GB artifact cannot be fully offloaded to 4 GiB VRAM; its CUDA kernels
  are covered by the tiny GPT-NeoX fixture instead.
- **Blocked/not tested:** NemoChonk model-level paged-KV (architecture; see
  section 2), full NemoChonk/DeepSeek/GPT-NeoX-20B GPU residency (VRAM),
  NemoChonk full hybrid paged-memory design/kernels, end-to-end generation,
  sampling/chat-template behavior, long-context/large-batch inference,
  throughput/VRAM benchmarks, hardware fault injection, arbitrary allocator
  OOM, manual validation, quantized KV, and any RAMforge/Studio change.

## 6. Consumer/contract notes

- No new public Rust API, C ABI symbol, contract version, exhaustive public
  enum or existing signature changed. Native error messages are more specific
  and `gptneox` is now accepted where the previous allowlist rejected it.
- Native manifest/pin must be updated by consumers that rebuild native:
  upstream pin remains `b13531` `517de4be...`; series **19/30**, manifest
  `5db2fecc52d1099b815a346d77540f1bc68e28c0502b6a76d41f55cbabb390d0`.
- Existing B1/B2/B3/D08-D10 transactional byte rollback, scratch safety,
  owner-thread `!Send + !Sync`, completion-before-release, retirement/session/
  context semantics and native provenance are preserved. No model-name branch
  or target-specific workaround was added; no RAMforge or Studio file was
  edited.
- **Next step for NemoChonk:** use the existing non-paged hybrid execution path
  now; only a separately authorized hybrid paged-memory/indexer design can add
  NemoChonk model-level paged-KV safely.
