# N2 — capability matrix, ownership and limitations

**Campaign:** `N2-NEMOCHONK-EXECUTION-GAP-ANALYSIS-DESIGN` (2026-12-20).
**Baseline:** forgeCORE public `main` `0f254cb6f3dcf61e9781e78e48ed8bf220533bee`
(code baseline `635cc40de1f7661694439f9933b3e6122aa7c35c`); native pin `v0.5.0`
`7fe450e19305b828c199d602c23a8337aaa1f03b` + 14 patches / 29 files; RAMforge pin
`55166f98327187c45be245c7b734e90555ab2192` (13/29).
**Upstream comparison (read-only):** llama.cpp `master`
`9a618ae3ffc12abc4a205b6413cd7935d1c617c1`; NemoChonk commits `80ca635...`,
`3ea58b1...`, `b8cf501...`; `tekken-num3` commit `78feec0...`.
**Scope:** audit/design only; no implementation/pin/patch/model/hardware change;
manual validation **NOT TESTED**.

## 1. Evidence classes

- `[SOURCE-PIN]` — pinned native/forgeCORE source inspection.
- `[SOURCE-UPSTREAM]` — read-only upstream source inspection; not adopted/built/tested here.
- `[UPSTREAM-PR]` — test claims in upstream PR #35028/#35052 body; external, not local artifact/RTX 3050 validation.
- `[RAMFORGE-N0/N1]` — RAMforge-published metadata/accounting facts; read-only, not re-measured here.
- `[HISTORICAL]` — prior forgeCORE/RAMforge evidence cited for context only.
- `[TEST]` — campaign-run non-model CPU tests/docs checks; see [`VALIDATION_AND_GIT_STATE.md`](VALIDATION_AND_GIT_STATE.md).
- `[NO-HW]` — no hardware/model validation performed by N2.

## 2. Capability matrix

| Capability | Pinned native `v0.5.0` + 14 | Upstream candidate (`master`/`80ca635`+) | forgeCORE provider (public HEAD) | RAMforge / ownership | Evidence / limitations |
|---|---|---|---|---|---|
| Generic GGUF metadata/tensor discovery | Native loader can parse GGUF headers but stops at unknown arch; ggml types include MXFP4 | Upstream loader parses `nemochonk` metadata/tensors; upstream `test-llama-archs` includes NEMOCHONK synthetic fixture | `gguf::inspect` payload-lazy v2/v3 but rejects MXFP4 (and Q5_0 via `from_dtype`); RAMforge has separate richer parser | RAMforge owns model metadata interpretation/planning/admission; forgeCORE owns structural GGUF subset | `[SOURCE-PIN]`, `[SOURCE-UPSTREAM]`, `[RAMFORGE-N0/N1]`; no model payload accessed |
| `nemochonk` architecture load | **Absent** — zero `nemochonk` refs; `llama_model_create` throws `unknown model architecture`; no model class | **Present source-level** — `LLM_ARCH_NEMOCHONK` mapping, `llama_model_nemochonk`, hparams/tensor loader; upstream PR #35028 reports real Nano/Flash tests (Metal/CUDA) | `Model::load` passes path to native; returns generic error on failure; no architecture-specific provider policy | Native/llama.cpp-ggml owns architecture; forgeCORE wraps via pin; RAMforge cannot execute until pin adopted | `[SOURCE-PIN]`, `[SOURCE-UPSTREAM]`, `[UPSTREAM-PR]`; upstream not built/tested locally; no local artifact load |
| Tokenizer `gpt2` + `tekken-num3` | `gpt2` recognized; `tekken-num3` rejected (`unknown pre-tokenizer type`); only exact `tekken` | `tekken-num3` recognized with right-aligned 3-digit regex; `tekken`/`pixtral` aliases; conversion writes `tekken-num3` | `Tokenizer::open/encode/decode` wraps native vocab; requires loaded model; `VocabType` maps native kinds; no provider pre-type enum | Native owns tokenizer; RAMforge owns consumer tokenizer alignment/harness (its heuristic BPE is not validated against Tekken) | `[SOURCE-PIN]`, `[SOURCE-UPSTREAM]`, `[RAMFORGE-N0/N1]`; tokenizer not executed on artifact |
| Context/memory + hybrid KV/SSM/indexer state | `create_memory` has no NemoChonk filter; `paged_kv` only llama/qwen2/qwen2moe; generic recurrent/hybrid/idx primitives exist for other architectures | NemoChonk `get_memory_layers`: attention on `n_head_kv!=0` layers (8), recurrent/SSM on `n_head_kv==0` layers (32), indexer cache on dense-attention layers; `llama_memory_hybrid_idx`; MTP filter | `Context::open` architecture-agnostic except `deepseek4`; `ContextOptions` KV dtypes/flash/paged_kv; `Context::memory_breakdown` buffer-type totals; `state_size` serialization only; no per-layer state API | Native owns memory/state layout; RAMforge owns admission/accounting/unknowns; forgeCORE reports facts only | `[SOURCE-PIN]`, `[SOURCE-UPSTREAM]`, `[RAMFORGE-N0/N1]`; no measured native KV/SSM/indexer bytes; per-layer zero semantics confirmed by upstream source (`is_recr_impl = n_head_kv==0`) |
| Decode/graph execution | No NemoChonk graph; `llama_decode`/`graph_compute` generic | `llama_model_nemochonk` graph: hyper-connection streams, GDP/SSM, MQA+indexer mask, dense/MoE FFN, shared/routed/latent MoE, optional MTP; `build_moe_ffn` emits `ffn_moe_topk`/`ffn_moe_out` | `Context::decode` synchronous `llama_decode`; logits copy; trace/routing CPU diagnostics | Native owns graph/kernels; RAMforge owns N3 harness/policy | `[SOURCE-PIN]`, `[SOURCE-UPSTREAM]`; no local decode/inference |
| Routed expert descriptors / boundary | Native expert layout convention `ne[2]==n_expert`, `ne[3]==1`, `slice_bytes=nb[2]`; CPU/CUDA external expert pointer/callback paths exist | NemoChonk tensor loader creates `ffn_up_exps`/`ffn_down_exps` with `ne[2]=n_expert`; `build_moe_ffn` uses them and emits callback node names | `Model::expert_info/expert_tensors` (loaded model; raw `tensor_type: i32`; CPU host-slab bindability); CPU static/callback streaming; CUDA external expert callback streaming; no metadata-only helper | RAMforge owns expert cache/storage/placement policy; forgeCORE owns safe binding/streaming/lifecycle | `[SOURCE-PIN]`, `[SOURCE-UPSTREAM]`, `[RAMFORGE-N0/N1]`; provider CUDA descriptor dtype excludes MXFP4; no NemoChonk model loaded |
| MXFP4 representation / GGUF | Native `GGML_TYPE_MXFP4=39`, `QK_MXFP4=32`, `block_mxfp4` 17 bytes; `NVFP4=40` separate 64/36; `general.file_type=38` is known `LLAMA_FTYPE_MOSTLY_MXFP4_MOE` | Upstream `nemochonk` conversion/load handles MXFP4 routed experts; `general.file_type=38` same `llama_ftype`; no layout change observed in audited files | `DType`/`forge-sys`/`QuantFormat`/`gguf::inspect` do **not** represent MXFP4; `QuantFormat::from_dtype` omits Q5_0; provider `tensor_storage` exposes type name string only | RAMforge N1 uses its own 17-byte exact geometry; provider P1 (future, unauthorized) could add safe geometry | `[SOURCE-PIN]`, `[SOURCE-UPSTREAM]`, `[RAMFORGE-N0/N1]`; no model payload read; MXFP4 layout source-confirmed |
| MXFP4 CPU computation | CPU type traits `[GGML_TYPE_MXFP4]` with `vec_dot_mxfp4_q8_0`; generic CPU `MUL_MAT_ID` path supports `expert_data` pointer; source only | Upstream NemoChonk graph uses `build_moe_ffn`/`MUL_MAT_ID`; upstream PR #35028 tested real Nano/Flash on Metal/CUDA (not local CPU/RTX 3050) | No provider MXFP4 execution API needed for canonical native path; provider expert streaming dtype excludes MXFP4 | Native owns kernels; RAMforge owns first-smoke policy/harness | `[SOURCE-PIN]`, `[SOURCE-UPSTREAM]`, `[UPSTREAM-PR]`; no local CPU/GPU NemoChonk execution or parity test |
| MXFP4 CUDA computation | CUDA dequant/getrows/mmq/mmvq support MXFP4; `supports_op` includes MXFP4; MMQ configs for Ampere/etc.; external expert fallback loop calls per-expert `ggml_cuda_mul_mat` with sync | Upstream candidate includes evolved CUDA/MoE code; upstream PR #35028 reports Nano Metal / Flash Metal+CUDA real tests (external evidence) | Provider `supported_expert_dtype` excludes MXFP4; `GpuExpertBufferDescriptor.dtype: DType` cannot represent MXFP4; no local CUDA validation | Native owns CUDA kernels/patch rebase; RAMforge owns admission/hardware test; forgeCORE owns safe streaming contract | `[SOURCE-PIN]`, `[SOURCE-UPSTREAM]`, `[UPSTREAM-PR]`; **no local CUDA/hardware validation**; external path disables CUDA graphs and syncs per layer |
| CUDA external expert streaming | Patch 0010/0013 external pointer table, slot table, fallback counters; external path forces synchronized fallback loop; pointer 128-byte aligned; no MXFP4 provider admission | Upstream master has evolved APIs; forgeCORE patch 0010/0013 must be rebased; NemoChonk graph emits routed `MUL_MAT_ID` nodes | `GpuExpertStreaming`, `Context::gpu_expert_*`, `GpuExpertDemandHandler`; synchronous callback-scoped H2D with temporary pinned staging + targeted wait; validation excludes MXFP4 | Native owns external pointer execution; forgeCORE owns contract/safety; RAMforge owns placement/policy | `[SOURCE-PIN]`, `[HISTORICAL]`; no NemoChonk external expert test; no async overlap |
| Host/device staging + transfers | Native load modes include `MMAP_NO_PREFETCH`; external host/device expert support in patches | Upstream master adds/changes load/moe-cache behavior; not audited for N2 beyond commit summaries | `GpuRuntime::stage_host_from_file` (sync chunks), `submit_transfer` async H2D handle with query/wait/wait_timeout/cancel (cancel unsupported while pending per Stage 0); `GpuExpertDemandExecution::upload_host_bytes` sync; `GpuTransferReport`/`GpuHostStageReport` | RAMforge owns SSD→RAM→VRAM policy; forgeCORE owns safe transfer primitives; native owns kernels | `[SOURCE-PIN]`, `[HISTORICAL]` Stage 0/async design; no overlapped pipeline/async expert job |
| Async pipeline / overlap | No async scheduler; synchronous decode; callback demand at top-k boundary | Upstream has `moe-cache`/other changes in commit range, not audited as an async contract; no forgeCORE async contract | Async contract/pipeline implementation **NO-GO**; bounded architecture design **GO WITH PREREQUISITES**; `FC-ASYNC-F01..F10` open | RAMforge owns policy/scheduling requirements; forgeCORE would own future contract; separate authorization needed | `[HISTORICAL]` Stage 0/async docs; not required for recommended first smoke |
| Memory facts / admission | Native model/context memory snapshots; no policy | Upstream memory layout differs; needs re-audit after pin adoption | `size_bytes` payload sum, `tensor_storage`, `layer_staging_plan`, `memory_breakdown` buffer-type grouped, `state_size` serialization, `device_memory` refreshed, runtime stats provider-only; no admission/budget API | RAMforge owns metadata interpretation, estimates, budgets, admission, capability taxonomy/preflight | `[SOURCE-PIN]`, `[RAMFORGE-N0/N1]`; no provider admission API; N0/N1 memory arithmetic is RAMforge-owned |
| Capability taxonomy/preflight | Native architecture list has no `nemochonk` at pin; upstream adds it | Upstream adds architecture to `llama_arch_all`/`llama-archs` synthetic test | forgeCORE exposes evidence classes/capability bits/typed unsupported errors, not five-level consumer taxonomy | RAMforge owns staged capability assessment/preflight; N1 reports metadata recognized, architecture unregistered, non-executable | `[SOURCE-PIN]`, `[SOURCE-UPSTREAM]`, `[RAMFORGE-N0/N1]` |

## 3. Ownership summary

| Owner | Owns | N2 boundary |
|---|---|---|
| **llama.cpp/ggml + forgeCORE native patch series** | Architecture enums/names, model class, hparams/tensor loading, graph/MoE/SSM/indexer/hyper-connection execution, tokenizer pre-types, hybrid memory/state, ggml CPU/CUDA kernels, external expert/paged-KV/async patches | Pinned baseline lacks `nemochonk`/`tekken-num3`; upstream candidate implements them; pin advancement + 14-patch rebase/ABI build/validation is separate authorization; no change in N2 |
| **forgeCORE provider (safe Rust/FFI contracts)** | Safe FFI/ABI, model/context/batch/graph/device/buffer/tokenizer wrappers, expert/streaming/paged-KV lifecycle, memory facts, native pin/manifest verification, typed errors | No source/API/ABI/native patch/pin change in N2; optional P1 MXFP4/Q5_0 safe geometry remains future/unauthorized; no provider admission/policy; async contract not implemented |
| **RAMforge runtime** | Metadata parsing/accounting, capability registry/preflight, budgets/admission, residency/cache/placement/scheduling policy, N3 harness, consumer tokenizer alignment, pin adoption decision | N1 complete (metadata-only); N2 design; N3 blocked; no RAMforge implementation/repository change by forgeCORE; no pin adoption authorized |
| **Shared Hub / Project #6** | Cross-repo status, handoffs, dependency tracking | forgeCORE reports provider/native facts and proposals; RAMforge reports runtime requirements/policy; neither authorizes the other |

## 4. Key limitations

1. No local model load, inference, CUDA build or hardware test was performed in
   N2; all execution/kernel findings are source-level unless labelled
   `[UPSTREAM-PR]`/`[HISTORICAL]`.
2. Upstream master is a moving target; the audited SHAs are snapshots and not an
   adopted pin. Upstream PR test claims were not reproduced and are not a claim
   about the local `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` artifact or
   RTX 3050.
3. Pinned `v0.5.0` is ~2,298 commits behind `80ca635`; rebasing the 14 native
   patches and updating `forge-sys`/ABI has not been attempted. Compatibility
   with upstream master APIs and patch conflicts is unproven.
4. Provider `DType`/`QuantFormat`/`gguf::inspect` lack MXFP4 and Q5_0 mapping;
   CUDA external expert dtype admission excludes MXFP4; no per-layer hybrid
   state metadata API; no async expert job/overlap.
5. Manual validation: **NOT TESTED**.
