# N2 — cross-repository findings, answers and questions

**Campaign:** `N2-NEMOCHONK-EXECUTION-GAP-ANALYSIS-DESIGN` (forgeCORE-only
investigation/design, 2026-12-20).
**Counterpart:** RAMforge N2 tracking issue #20; RAMforge provider handoff
issue #21 (`[Coordination → forgeCORE] N2 NemoChonk execution gap analysis &
implementation design — provider/native requirements and questions`, open).
**Baseline:** forgeCORE public `main` `0f254cb6f3dcf61e9781e78e48ed8bf220533bee`
(code baseline `635cc40...`); native pin `v0.5.0` `7fe450e...` + 14 patches;
RAMforge pin `55166f9...` (13/29); RAMforge public `main` `8d80a9b...`.
**Scope:** factual response and coordination only; no forgeCORE/RAMforge
implementation, pin, patch or model change; neither repository authorizes the
other. Manual validation **NOT TESTED**.

## 1. Answers to RAMforge N2 handoff issue #21

### Q1 — Upstream check: does newer upstream llama.cpp/ggml implement `nemochonk` and `tekken-num3`?

**Yes — both are implemented in upstream llama.cpp `master` (read-only
inspection at audit time, 2026-12-20).**

| Feature | Upstream commit(s) | Evidence / notes |
|---|---|---|
| `nemochonk` architecture | `80ca635e13fe0baadbb82861e5937b0400ce7ba2` (PR #35028, merged 2026-12-17, "model : add Mistral NemoChonk Nano and Flash support") | Adds `src/models/nemochonk.cpp`, `LLM_ARCH_NEMOCHONK`, hparams/tensor loader, graph, hybrid memory filter, indexer/SSM/hyper-connection/MoE, conversion, chat template, synthetic `tests/test-llama-archs.cpp` coverage |
| NemoChonk MTP | `3ea58b123c87a5a9f414fd9cd7476092655e6b8f` (PR #35052, merged 2026-12-18) | Built-in MTP support; optional for first smoke; first commit containing architecture + MTP |
| Later NemoChonk memory refactor | `b8cf501a3b19f7c474770e1af8dc87d58af4f9de` (PR #35070, 2026-12-18) | Moves `create_memory` to model classes/`get_memory_layers`; current master uses this shape |
| `tekken-num3` pre-tokenizer | `78feec062d50ec9e8940244cac918ac4480b60cb` (PR #31376, 2026-10-29) | Adds `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3` + regex and `conversion/base.py` mapping; present in tags `v0.9.0` through `v1.2.0`; absent at `v0.5.0` pin |
| Current master snapshot | `9a618ae3ffc12abc4a205b6413cd7935d1c617c1` (2026-12-20) | Contains all above plus later fixes (e.g., `517de4be6d22...` TEKKEN Unicode case splitting, 2026-12-19); `src/models/nemochonk.cpp` HTTP 200; `tekken-num3` in `src/llama-vocab.cpp` |

**Candidate pin/manifest implications:**

- `v0.5.0` (`7fe450e...`, 2026-09-23) predates both. Compare: `v0.5.0` is
  **2,298 commits behind** `80ca635` and **2,405 behind** current master;
  `80ca635` is 107 commits behind current master. `v1.2.0`
  (`7b923e60af99...`, 2026-12-16) predates `80ca635`; no release tag containing
  `nemochonk` was observed at audit time. Candidate pin must be an exact commit
  SHA (e.g., `3ea58b1` or later audited master) chosen in a separate
  pin-adoption milestone.
- No forgeCORE patch/manifest for a newer upstream pin exists yet. Current
  public manifest is 14 patches / 29 files on `v0.5.0`; RAMforge pin is 13/29
  (no patch 0014). A future manifest must rebase/re-author the 14 patches onto
  the selected candidate, update checksums/pin and verify clean replay/build.
- **Validation evidence:** upstream PR #35028 body reports real NemoChonk Nano
  95B-A7B (Metal) and Flash 422B-A24B (Metal/CUDA) tests (chat/tool calls,
  OCR, retrieval, decode tok/s); PR #35052 reports Metal slice tests (16 greedy
  tokens matched across combined/separate GGUFs, MTP on/off; full weights not
  tested for that change). Upstream `tests/test-llama-archs.cpp` adds a
  synthetic NEMOCHONK architecture case. These are **upstream-published
  evidence**, not local artifact/RTX 3050 validation and not reproduced in N2.

**Answer:** provider-owned architecture implementation **is required if staying
at the pinned `v0.5.0`**, but the smallest justified native increment is to
advance the pin to an upstream commit containing the existing implementation
and rebase the forgeCORE patch series — not to reimplement NemoChonk at
`v0.5.0`. Either way, no pin/patch change is performed or authorized in N2.

### Q2 — Architecture semantics: authoritative reference, metadata/tensor alignment, file_type=38

- **Authoritative source-level reference found:** upstream `src/models/nemochonk.cpp`
  (master/80ca635+) and `conversion/nemochonk.py`, plus upstream PR #35028/#35052.
  The pinned tree has zero `nemochonk` references and no authoritative
  NemoChonk hparams/graph/tensor semantics; N0/N1 metadata alone is not an
  execution specification.
- **Source-level metadata alignment with RAMforge N0/N1:**
  - `nemochonk.cpp` 5–82 reads `attention.layer_norm_rms_epsilon`,
    `attention.layer_norm_epsilon`, `attention.indexer.head_count/key_length/
    top_k`, `ssm.conv_kernel/inner_size/state_size/time_step_rank/group_count/
    decay_min`, `hyper_connection.count`, `moe_latent_size`,
    `expert_shared_count/weights_scale/weights_norm/gating_func`,
    `expert_feed_forward_length` array and `router_bias_space`.
  - Artifact N0/N1 values (`ssm` conv 4, group 24, inner 1536, state 128,
    dt_rank 24; hyper_connection 3; moe_latent 768; expert 512/used 10/shared 1;
    gating 2 = sigmoid; router_bias_space `score`; indexer 4/128/2048; dense FFN
    array 12288 at layers 0,1,38,39; expert FFN array 4096 at 28 layers;
    per-layer `head_count_kv` 0/1 array with 8 ones) match the source-level
    expectations/validation conditions (source-level cross-check only, no load).
- **Tensor families:** `nemochonk.cpp` 84–186 expects the same tensor families
  observed in N0/N1: `hc_attn_read/write/mix`, `hc_ffn_read/write/mix`,
  `hc_moe_read`, `hc_head_read`, `ffn_pre_exp_norm`, `ffn_routed_norm`,
  `ffn_latent_down/up`, `ffn_gate_inp`, `ffn_exp_probs_b`, `ffn_up_exps`/
  `ffn_down_exps`, `ffn_up_shexp`/`ffn_down_shexp`, SSM tensors, attention/
  indexer tensors, dense FFN. Upstream commit `80ca635` adds missing enum/key
  mappings (`HC_HEAD_READ`, `HC_MOE_READ`, `ROUTER_BIAS_SPACE`, `SSM_DECAY_MIN`,
  etc.).
- **Reusable vs new primitives:** upstream reuses existing ggml/native
  building blocks (hybrid memory `llama_memory_hybrid_idx`, delta-net/GDP,
  `build_moe_ffn`, `ggml_lightning_indexer`, hyper-connection streams, MTP) and
  adds NemoChonk-specific model class/tensor mapping/graph glue plus
  `relu_clamp`/`router_bias_on_logits`/SSM householder hparams. At the pinned
  tree, the generic building blocks for other architectures exist, but the
  NemoChonk-specific keys/enums/graph/model class do not.
- **`general.file_type=38`:** it is **known** at the pin as
  `LLAMA_FTYPE_MOSTLY_MXFP4_MOE` (`include/llama.h` 117–162, line 156), not an
  unknown file type. `llama-model-loader.cpp` 793–797 reads it and
  `llama_ftype_name` 33–75 recognizes "MXFP4 MoE" (47); it is metadata at load,
  while actual tensor dtype id 39 drives kernels. No special NemoChonk
  file_type handling is required beyond knowing it is MXFP4 MoE.
- **N3 note:** chat template can be deferred for the first bounded smoke
  (explicit token IDs/plain text first); upstream includes
  `models/templates/mistralai-NemoChonk.jinja` and PR #35028 chat-template fixes,
  but artifact chat-template behavior is untested.

### Q3 — Hybrid state/KV semantics and provider metadata

- **Per-layer zero/one semantics (upstream source-level):**
  `nemochonk.cpp` 59–65 sets `hparams.is_recr_impl[i] = (hparams.n_head_kv(i) == 0)`;
  recurrent/SSM layers have `head_count_kv=0`; attention layers must have
  `head_count_kv==1` and `n_head` equal to global `n_head`. This matches the
  artifact's 8 attention/indexer layers (3,7,12,17,22,27,32,36) and 32
  recurrent/SSM layers. Zero means recurrent/SSM layer, **not** "no state".
- **Memory wiring (upstream):** `nemochonk.cpp` 188–209 `get_memory_layers`:
  attention on non-recurrent layers, recurrent/SSM on recurrent layers, indexer
  key cache on dense-attention layers (`res.idx`, `res.use_idx=true`); MTP
  context filter when present. `llama-hparams.cpp` 240–243/280–282 define
  NemoChonk conv/recurrent state sizes (`n_embd_r` householder formula,
  `n_embd_s = ssm_d_state^2 * ssm_n_group`); `build_gdp` 377–427 and
  `build_indexer_mask` 344–375 show state/indexer usage.
- **Pinned baseline:** no NemoChonk memory filter; `llama_model::create_memory`
  `paged_kv` is restricted to llama/qwen2/qwen2moe (`llama-model.cpp`
  2767–2770); generic `llama_memory_hybrid_idx`/`llama_memory_recurrent`
  primitives exist for other architectures (e.g., `qwen4exp`). The R12.4
  CUDA paged-KV path is therefore not applicable to NemoChonk hybrid memory
  without separate native work.
- **Provider facts:** forgeCORE exposes `Model::n_head`/`n_head_kv` and
  `expert_info().n_expert_used` as layer-0 scalars only; no per-layer KV/SSM/
  indexer/hybrid state layout/byte API. `Context::memory_breakdown` is
  buffer-type grouped snapshot; `state_size` is serialization only. No
  provider admission/state-byte API exists.
- **Answer:** authoritative per-layer state semantics now exist in upstream
  NemoChonk source (after pin advancement); the pinned provider cannot expose
  them and no per-layer state-byte facts are available until a model is loaded
  under an adopted pin. RAMforge N1's refusal of zero-entry KV accounting and
  explicit SSM/indexer unknown is correct; admission should remain unknown/
  conservative until native/provider facts are measured after pin adoption.
  A minimal factual provider per-layer metadata API is not justified now; if
  needed later, it is a separate additive proposal after pin adoption (do not
  move model policy/admission into forgeCORE).

### Q4 — MXFP4 safe API: required for N3 canonical execution or only inspection/external callbacks?

- **Canonical native N3 execution (no RAMforge dynamic CUDA callback):**
  forgeCORE `DType`/`QuantFormat` changes are **not required** for model
  weights. `Model::load` passes the GGUF path to native libllama; native
  ggml/libllama parses MXFP4 tensors and executes MXFP4 kernels; `tensor_storage`
  uses native type-name strings; `ExpertTensorInfo` reports raw `tensor_type:
  i32` (could report id 39 without `DType`). `ContextOptions::type_k/type_v`
  are KV cache dtypes, not expert weight dtypes; no MXFP4 KV cache is proposed.
- **Provider `gguf::inspect` / structural validation:** requires provider
  `DType::MXFP4` + `QuantFormat::MXFP4` (32/17) + `forge-sys` constant (and
  `QuantFormat::from_dtype` Q5_0 fix); optional P1, no native patch needed.
- **External CUDA expert callbacks/streaming:** requires `DType::MXFP4`,
  `GpuExpertBufferDescriptor` admission and `supported_expert_dtype` update
  **after** native validation; current provider accepted/validated matrix is
  F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K (historical
  validated CUDA set F32/Q4_K/Q5_0/Q8_0) and excludes MXFP4. Patch 0010/0013
  external path exists at pin but forces sync fallback and needs rebase on
  candidate pin; do not treat kernel presence as execution validation.
- **Answer:** for N3 canonical native mmap/no-callback execution, provider
  MXFP4 safe-API changes are **not required**; pin advancement/rebase and
  native validation are. If provider inspection or external MXFP4 streaming is
  desired, define/authorize P1 and MXFP4 external-expert admission separately,
  with synthetic + hardware validation; no change in N2.

### Q5 — Tokenizer `tekken-num3` semantics and chat template

- **Pinned baseline:** `gpt2` BPE path is recognized (`llama-vocab.cpp`
  1993–2010); `tekken-num3` is not recognized (only exact `tekken` at
  2298–2302; unknown pre-type throw 2422–2423).
- **Upstream candidate:** `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3 = 66`
  (`src/llama-vocab.h` 79); regex at `src/llama-vocab.cpp` 643–657: same Tekken
  word splitting plus right-aligned groups of 3 digits
  (`\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`) and `\p{N}{1,2}` fallback, then
  punctuation/newline/space rules; pre-type mapping at 2945–2956 sets
  `clean_spaces=false`, `ignore_merges=true`, `add_bos=true`.
  `conversion/base.py` 3129–3136 writes `tekken-num3` when the tokenizer
  pattern contains that number-grouping regex. Added by `78feec0...`; later
  `517de4be...` fixes TEKKEN Unicode case splitting (present in current master,
  not necessarily in `3ea58b1`; candidate selection should include/evaluate it).
- **Chat template:** upstream adds `models/templates/mistralai-NemoChonk.jinja`
  and PR #35028 chat-template fixes; artifact has a 10,060-character
  `tokenizer.chat_template`. For N3 first bounded smoke, explicit token IDs or
  plain text round-trip can defer chat-template behavior; native tokenizer
  load/encode/decode with `tekken-num3` must be validated after pin adoption.
  RAMforge's heuristic BPE is not validated against Tekken; prefer native
  tokenizer via adopted pin.
- **Answer:** no new tokenizer semantics need to be invented; upstream has
  `tekken-num3` support and regex/conversion reference. It is absent at the
  current pin; pin advancement is the native increment. Chat-template work can
  be deferred for first smoke, but tokenizer pre-type support is required.

### Q6 — Pin/manifest and validation/non-claims for separate RAMforge adoption

- Current state: forgeCORE public manifest **14 patches / 29 files** on
  `v0.5.0` `7fe450e...` (includes patch 0014); RAMforge pin `55166f9` is
  **13 patches / 29 files** (patch 0014 absent). No newer pin/manifest exists.
- Future pin-adoption package (separate authorization) must supply: exact
  upstream candidate commit SHA (e.g., `3ea58b1...` or later audited master),
  rebased forgeCORE patch series and `patches/native-manifest.json` with
  checksums/changed files, updated `scripts/setup-native.sh` pin,
  `forge-sys` binding/ABI changes, clean replay verification, clean CPU/CUDA
  native builds, CPU/CUDA test results, contract/ABI compatibility report,
  explicit non-claims and verification instructions. RAMforge must decide
  adoption/rebuild/relink; no mixed old/new native tree or library pairing.
- **Non-claims for any future package:** upstream PR #35028/#35052 results are
  external; no local NemoChonk artifact/RTX 3050 validation, no async overlap,
  no production claim, no manual validation claim unless actually executed and
  recorded. Manual validation in N2 remains **NOT TESTED**.

## 2. forgeCORE questions/requests for RAMforge (non-authorizing)

1. **Candidate pin preference:** Does RAMforge prefer a minimal post-MTP
   candidate (`3ea58b1...`) or a later audited master (e.g., `9a618ae...`,
   including TEKKEN Unicode case-split fix `517de4be...` and other changes)?
   ForgeCORE can assess patch-rebase cost for a chosen SHA only under a
   separate pin-adoption authorization.
2. **First-smoke scope confirmation:** Confirm RAMforge N2 intends the first
   bounded smoke to use canonical native mmap-no-prefetch + tiny context with
   no dynamic expert streaming/async overlap, as stated in RAMforge #21; if so,
   provider P1 MXFP4/Q5_0 geometry and MXFP4 external-expert admission are not
   prerequisites for that smoke.
3. **Admission/state measurement:** RAMforge owns admission policy and
   measurement; confirm how it wants to treat per-layer KV/SSM/indexer state
   bytes before native measurement (explicit unknown/conservative bound) and
   what provider facts (if any) would be useful after pin adoption.
4. **Optional P1 scheduling:** Should provider P1 (MXFP4 safe geometry + Q5_0
   bridge) be scheduled as a separate small provider milestone, or deferred
   until external MXFP4 streaming/`gguf::inspect` needs are prioritized?
5. **Validation ownership:** Confirm RAMforge N3 harness vs forgeCORE
   provider validation split for synthetic `nemochonk` tests, tokenizer
   round-trip, real artifact load/inference and CUDA tests; no model artifact
   access is requested or performed in N2.

## 3. Coordination record

- forgeCORE N2 issue #9 / Project item `PVTI_lAHOBCifs84BwXpczhTRSYA`;
  RAMforge N2 tracking #20 / item `PVTI_lAHOBCifs84BwXpczhTRQjo`; shared N2
  parent `PVTI_lAHOBCifs84BwXpczhTRQkQ`; RAMforge provider handoff #21.
- This document's factual answers are posted to RAMforge #21 as a coordination
  comment (no RAMforge repository/implementation/pin/Project-field change);
  Hub README updated with N2 result and upstream finding; neither repository
  authorizes the other. Manual validation: **NOT TESTED**.
