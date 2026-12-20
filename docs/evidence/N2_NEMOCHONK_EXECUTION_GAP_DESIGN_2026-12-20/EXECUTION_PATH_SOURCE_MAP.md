# N2 — execution-path source map

**Campaign:** `N2-NEMOCHONK-EXECUTION-GAP-ANALYSIS-DESIGN` (forgeCORE-only
investigation/design, 2026-12-20).
**Audited baseline:** forgeCORE public `main`
`0f254cb6f3dcf61e9781e78e48ed8bf220533bee` (code/contract baseline
`635cc40de1f7661694439f9933b3e6122aa7c35c`); native pin `v0.5.0`
`7fe450e19305b828c199d602c23a8337aaa1f03b` + 14 patches / 29 files; RAMforge pin
`55166f98327187c45be245c7b734e90555ab2192` (13/29).
**Read-only upstream comparison:** llama.cpp `master`
`9a618ae3ffc12abc4a205b6413cd7935d1c617c1` (2026-12-20), plus commits
`80ca635e13fe0baadbb82861e5937b0400ce7ba2`, `3ea58b123c87a5a9f414fd9cd7476092655e6b8f`,
`b8cf501a3b19f7c474770e1af8dc87d58af4f9de`, `78feec062d50ec9e8940244cac918ac4480b60cb`.
**Scope:** source inspection only; no model artifact accessed, no model loaded,
no inference, no hardware validation, no implementation/pin/patch change.
Manual validation: **NOT TESTED**.

## 1. Evidence labels

| Label | Meaning |
|---|---|
| `[SOURCE-PIN]` | Read-only source inspection of forgeCORE public source or pinned native tree `/var/tmp/forge-toolchain/stage0-audit-2026-12-20/src` (`v0.5.0` + 14 patches). Not runtime-validated here. |
| `[SOURCE-UPSTREAM]` | Read-only inspection of upstream llama.cpp `master` / candidate commits via GitHub API/raw. Not adopted, not built, not tested here. |
| `[UPSTREAM-PR]` | Test result reported in upstream PR #35028/#35052 body. External/historical evidence, not campaign execution and not local artifact/RTX 3050 validation. |
| `[RAMFORGE-N0/N1]` | Metadata/accounting facts published in RAMforge N0/N1 reports at public `main` `8d80a9b` (read-only; not re-measured by N2; no artifact access). |
| `[TEST]` | Campaign-run non-model CPU tests/docs checks recorded in [`VALIDATION_AND_GIT_STATE.md`](VALIDATION_AND_GIT_STATE.md). |
| `[NO-HW]` | No hardware/model validation performed by this campaign. |

## 2. End-to-end execution path

### 2.1 Discovery/metadata (RAMforge-owned; read-only inputs)

- RAMforge N0/N1 parse both GGUF shards and all 1,048 tensor descriptors without
  loading payloads. N0/N1 metadata facts used in this design: architecture
  `nemochonk`; 40 layers; 28 MoE layers; 512 routed experts/top-10/shared 1;
  56 MXFP4 routed-expert tensors (`ffn_up_exps`/`ffn_down_exps`) with
  `ne[2]=512`, `ne[3]=1`; 14,336 experts; 3,342,336 bytes/expert;
  47,915,728,896 routed bytes; 394 Q8_0 tensors; 598 F32 tensors; per-layer
  `attention.head_count_kv` array with eight `1` entries at layers
  3,7,12,17,22,27,32,36 and 32 zeros; `tokenizer.ggml.model=gpt2`,
  `tokenizer.ggml.pre=tekken-num3`; `general.file_type=38`;
  `nemochonk.*` metadata keys; SSM/indexer/hyper-connection metadata. Source:
  RAMforge `docs/research/NEMOCHONK_95B_TARGET_ASSESSMENT/README.md` and
  `docs/research/N1_METADATA_ADMISSION_HARDENING_2026-12-20/README.md`
  (`[RAMFORGE-N0/N1]`).
- ForgeCORE also has a separate payload-lazy GGUF structural inspector
  (`crates/forge-core/src/gguf.rs`), but it is not the RAMforge metadata parser
  and rejects MXFP4 (`DType::from_ggml(39)` fails; see
  [`MXFP4_REPRESENTATION_TRANSFER_COMPUTE.md`](MXFP4_REPRESENTATION_TRANSFER_COMPUTE.md)).

### 2.2 forgeCORE provider entry points (`[SOURCE-PIN]`)

| Stage | forgeCORE path / anchors | Behavior / limitation |
|---|---|---|
| Model load | `crates/forge-core/src/model.rs`: `ModelOptions` 311–381, `ModelLoadMode` 173–204, `Model::load` 433–435, `load_with_options` 442–560, native call 537–551, generic error 552–554 | Passes path and options to `llama_model_load_from_file`; `ModelLoadMode::MmapNoPrefetch` exists (`LLAMA_LOAD_MODE_MMAP_NO_PREFETCH`, 181–186). No `no_alloc`/`vocab_only`/`lazy_mode` exposure in `ModelOptions`. A native load failure returns generic `failed to load model from <path>`; native logs `unknown model architecture: 'nemochonk'`. |
| Context open | `crates/forge-core/src/context.rs`: `ContextOptions` 192–279, `Context::open` 707–899, native params 760–784, architecture read 816–827, `dsv4_memory` 827, returned state 851–897 | Calls `llama_init_from_model`; only special architecture branch is `deepseek4` memory handling. Generic options include KV dtypes, flash-attn, `paged_kv`, `kv_unified`, trace/routing. No hybrid/SSM/indexer state configuration or per-layer state API. |
| Tokenizer | `crates/forge-core/src/tokenizer.rs`: `VocabType` 49–77, `Tokenizer::open` 200–247, `encode` 335–390, `decode` 403+ | Wraps native vocab; requires a loaded model and non-`NONE` vocab. Native tokenizer pre-type failure occurs during model vocab load, before `Tokenizer::open`. |
| Decode/logits | `crates/forge-core/src/context.rs`: `decode` ~1160–1261 (native `llama_decode` 1224; error mapping 1234–1260), `logits` 1271–1290 | Synchronous `llama_decode` call; callback-abort status 2 mapped to typed decode error; no overlapped transfer/decode scheduler. |
| Model metadata/facts | `model.rs`: `tensor_storage` 1073–1116, `memory_breakdown` 1034–1071, `size_bytes` 624–628, `n_head`/`n_head_kv` 1206–1218; `expert.rs` 41–74; `model.rs` `expert_info`/`expert_tensors` 1143–1181 | Loaded-model facts only; `n_head_kv`/`n_expert_used` are layer-0 scalar getters; no per-layer KV/SSM/indexer/hybrid metadata API. `tensor_storage.type_name` is a native string, not `DType`. |
| Memory/state | `context.rs` `memory_breakdown` 914–953, `state_size` 1382–1399; N1 `MEMORY_ACCOUNTING_AND_ADMISSION_AUDIT.md` | `memory_breakdown` is buffer-type grouped snapshot; `state_size` is serialization size only; no admission/policy API. |
| Expert/streaming | `context/expert.rs` 19–228; `streaming.rs` 156–540; `native_streaming.rs` 35–171; `gpu/expert.rs` 44–124, 194–346, 367–446, 517–590, 854–1010, 1583–1661; `context/gpu_expert.rs` 96–333; `gpu/expert_demand.rs` 1–260 | CPU host-slab/static and callback-scoped external host streaming; CUDA external device expert streaming with synchronous callback H2D; no async job/scheduler/overlap. See [`STREAMING_ASYNC_LIFECYCLE_ASSESSMENT.md`](STREAMING_ASYNC_LIFECYCLE_ASSESSMENT.md). |

### 2.3 Pinned native baseline (`v0.5.0` + 14 patches) (`[SOURCE-PIN]`)

1. **Model load fails at architecture lookup.**
   - `src/llama-arch.cpp`: `LLM_ARCH_NAMES` 8–162 has no `nemochonk`;
     `llm_arch_from_string` 1047–1054 returns `LLM_ARCH_UNKNOWN`.
   - `src/llama-model.cpp`: `llama_model_create(ml, params)` 455–462 throws
     `unknown model architecture: '<name>'` at 457–458;
     `llama_model_mapping` switch 132–440 has no NemoChonk case.
   - `src/llama.cpp`: `llama_model_load` 319–381 calls `llama_model_create` at
     328 before `load_hparams` (351), `load_vocab` (359) and `load_tensors`
     (372); catch logs error and returns `{-1, nullptr}` (377–380);
     `llama_model_load_from_file` 468–473 returns `nullptr`.
   - No NemoChonk tensor enums/hparams/keys for `router_bias_space` or
     `ssm.decay_min` exist at pin (`grep` found none in `llama-arch.*`); upstream
     commit `80ca635` adds them.
2. **Tokenizer is a second gate even if architecture were added.**
   - `src/llama-vocab.cpp`: `load` reads `tokenizer.ggml.model`/`pre` at
     1944–1945; `gpt2` enters BPE branch at 1993–2010; BPE pre switch starts at
     2155; only exact `tokenizer_pre == "tekken"` is accepted at 2298–2302;
     otherwise throws `unknown pre-tokenizer type: '<name>'` at 2422–2423.
   - Artifact metadata `tokenizer.ggml.pre=tekken-num3` (`[RAMFORGE-N0/N1]`) is
     therefore not accepted at pin.
3. **Context/memory/graph would also lack NemoChonk wiring.**
   - `src/llama-model.cpp` `create_memory` 2764–3175: `paged_kv` restricted to
     `llama`/`qwen2`/`qwen2moe` (2767–2770); hybrid/recurrent filters keyed by
     existing architectures (3051–3167); `llm_arch_is_hybrid`/`is_recurrent`
     (`src/llama-arch.cpp` 1061–1098) have no `nemochonk`.
   - `src/llama-model.cpp` `build_graph` 3277–3295 calls virtual
     `build_arch_graph` (`src/llama-model.h` 833, 889); no NemoChonk model class
     exists in `src/models/` (no `nemochonk.cpp`; zero `nemochonk` refs in tree).
   - `src/llama-context.cpp`: context constructor creates memory at 396–408;
     `llama_init_from_model` 5093–5145; decode/graph path at 2117/2155/2210;
     `graph_compute` 3279–3323. None has NemoChonk-specific behavior.
4. **MXFP4 compute/type support exists in ggml source at pin, but is not wired
   to a NemoChonk graph.**
   - `ggml/include/ggml.h` 429–430: `GGML_TYPE_MXFP4=39`, `NVFP4=40`;
     `ggml/src/ggml-common.h` 214–219: `QK_MXFP4=32`, `block_mxfp4` 17 bytes.
   - CPU type traits `ggml/src/ggml-cpu/ggml-cpu.c` 287–292; `mul_mat_id`
     generic path 1488–1760 with `expert_data` pointer override 1696–1707.
   - CUDA MXFP4 dequant/getrows/mmq/mmvq/MMQ configs and `supports_op` include
     MXFP4 (see [`MXFP4_REPRESENTATION_TRANSFER_COMPUTE.md`](MXFP4_REPRESENTATION_TRANSFER_COMPUTE.md)).
   - External CUDA expert pointer table (patch 0010) and fallback counters
     (patch 0013) exist at pin, but require a loaded routed-MoE model and
     provider descriptor dtype admission that excludes MXFP4.
5. **`general.file_type=38` is known at pin.** `include/llama.h` 117–162 has
   `LLAMA_FTYPE_MOSTLY_MXFP4_MOE = 38`; `llama-model-loader.cpp` 793–797 reads
   `general.file_type`; `llama_ftype_name` 33–75 recognizes MXFP4 MoE (47). It
   is metadata/informational at load; actual tensor type id 39 drives kernels.
   This corrects/clarifies N0's "outside `ggml_ftype` 0–28" note: 38 is outside
   the older `ggml_ftype` enum but is a valid `llama_ftype`.

### 2.4 Upstream candidate path (`[SOURCE-UPSTREAM]`)

- **Architecture mapping:** `src/llama-arch.h` 167 `LLM_ARCH_NEMOCHONK`;
  `src/llama-arch.cpp` 169 `"nemochonk"`; `src/llama-model.cpp` 232–233 maps to
  `llama_model_nemochonk`; `src/models/models.h` 1773–1789 declares the model
  and graph.
- **Hparams/validation:** `src/models/nemochonk.cpp` 5–82 reads
  `attention.layer_norm_rms_epsilon`, `attention.layer_norm_epsilon`,
  `attention.indexer.head_count/key_length/top_k`, `ssm.conv_kernel/inner_size/
  state_size/time_step_rank/group_count/decay_min`, `hyper_connection.count`,
  `moe_latent_size`, `expert_shared_count/weights_scale/weights_norm/gating_func`,
  `expert_feed_forward_length` array and `router_bias_space`; validates SSM
  config (state 128, dt_rank=group_count, inner=64*group_count, conv 4),
  hyper-connection count 3, sigmoid gating, one shared expert, indexer/attention
  dimensions and per-layer `n_head_kv==0` recurrent / `==1` attention.
- **Tensor loading:** `nemochonk.cpp` 84–186 creates token embedding/output,
  hyper-connection tensors (`hc_attn_*`, `hc_ffn_*`, `hc_moe_read`,
  `hc_head_read`), SSM tensors (`wq/wk/wv/wo/wg`, `ssm_conv1d/alpha/beta/a/dt/
  norm`), attention/indexer tensors (`wq/wk/wv/wo`, `indexer_*`), dense FFN
  (`ffn_up/down`), MoE tensors (`ffn_gate_inp`, `ffn_exp_probs_b`,
  `ffn_latent_down/up`, `ffn_routed_norm`, `ffn_up_exps`, `ffn_down_exps`,
  `ffn_up_shexp`, `ffn_down_shexp`, `ffn_pre_exp_norm`) and optional MTP tensors.
  The names/shapes align with RAMforge N0/N1 tensor families (source-level
  cross-check, not a load).
- **Hybrid memory/state:** `nemochonk.cpp` 59–65 sets
  `is_recr_impl[i] = (n_head_kv(i) == 0)`; 188–209 overrides
  `get_memory_layers`: attention on non-recurrent layers, recurrent/SSM on
  recurrent layers, indexer key cache on dense-attention layers
  (`res.idx`, `res.use_idx=true`); MTP context filter when present. Base hparams
  reads per-layer arrays (`src/llama-model.cpp` 1723, 1732 in master);
  `llama-hparams.cpp` 240–243/280–282 define NemoChonk SSM conv/recurrent state
  sizes. `llama_model::get_memory_layers_trunk` at `llama-model.cpp` 3244–3251.
- **Graph/MoE/indexer/SSM:** `nemochonk.cpp` 211–235 graph; 237–281 trunk
  (hyper-connection stream read/write, GDP/SSM or MQA attention, dense FFN or
  MoE); 283–308 MTP; 310–317 MQA with indexer mask; 319–342 MoE (`build_moe_ffn`
  with `ffn_up_exps`/`ffn_down_exps`, latent down/up, routed norm, shared
  experts); 344–375 indexer mask (`ggml_lightning_indexer`, `top_k`); 377–427
  GDP/SSM (`ggml_ssm_conv`, gated delta-net/recurrent state). `build_moe_ffn`
  emits `ffn_moe_topk`/`ffn_moe_out` nodes (`src/llama-graph.cpp` 2552, 2853).
- **Tokenizer:** `src/llama-vocab.cpp` master 643–657 defines
  `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3` regex (same Tekken words, right-aligned
  groups of three digits); 2945–2956 maps `"tekken-num3"` with `clean_spaces=
  false`, `ignore_merges=true`, `add_bos=true`; `src/llama-vocab.h` 79 enum
  value 66; `conversion/base.py` 3129–3136 writes `tekken-num3` for the new
  pattern. `tekken-num3` was added by commit `78feec0...` (2026-10-29), present
  in v0.9.0–v1.2.0.
- **Chat template:** `models/templates/mistralai-NemoChonk.jinja` exists;
  upstream PR #35028 includes chat-template fixes. N3 can defer chat-template
  use and start with explicit token IDs/plain text.

## 3. Exact path summary table

| Path | Pinned baseline (`v0.5.0` + 14) | Upstream candidate (`master`/`80ca635`+) |
|---|---|---|
| `general.architecture=nemochonk` | Rejected `unknown model architecture` (`llama-model.cpp` 455–462) | `LLM_ARCH_NEMOCHONK` mapped to `llama_model_nemochonk` (`llama-arch.h` 167; `llama-arch.cpp` 169; `llama-model.cpp` 232–233) |
| `tokenizer.ggml.pre=tekken-num3` | Rejected `unknown pre-tokenizer type` (`llama-vocab.cpp` 2422–2423; only `tekken` at 2298) | Recognized (`llama-vocab.cpp` 2945–2956; regex 643–657) |
| Hparams/tensor loading | No NemoChonk keys/tensors; no model class | `nemochonk.cpp` 5–186; model class in `models.h` 1773–1789 |
| Hybrid memory/KV/SSM/indexer | No NemoChonk memory filter; `paged_kv` only llama/qwen2/qwen2moe; generic hybrid/recurrent primitives exist for other archs | `nemochonk.cpp` 188–209 `get_memory_layers`; base per-layer arrays; `llama-hparams.cpp` state size formulas |
| Graph/decode | `build_arch_graph` virtual; no NemoChonk graph | `nemochonk.cpp` 211–427; `build_moe_ffn` emits `ffn_moe_topk`/`ffn_moe_out` |
| MXFP4 weights | ggml type/kernels exist; provider `DType`/expert dtype exclude MXFP4; no NemoChonk graph | Upstream loader/conversion/graph uses MXFP4 tensors; upstream PR reports real Nano/Flash tests on Metal/CUDA (not local) |
| `general.file_type=38` | Valid `LLAMA_FTYPE_MOSTLY_MXFP4_MOE` (`include/llama.h` 156); loader reads it (`llama-model-loader.cpp` 793–797) | Same `llama_ftype` semantics |

## 4. Source-audit conclusion

At the pinned baseline the execution path stops at native architecture lookup,
with tokenizer pre-type and hybrid/NemoChonk graph/memory as additional missing
pieces. Upstream llama.cpp master has source-level implementations of the
architecture, tokenizer pre-type and NemoChonk graph/hybrid memory; the
forgeCORE/RAMforge gap is now primarily **pin advancement, native-patch rebase,
provider binding/ABI compatibility, and local validation**, not the absence of
an upstream architecture design. No upstream source was adopted or executed in
N2; manual validation remains **NOT TESTED**.
