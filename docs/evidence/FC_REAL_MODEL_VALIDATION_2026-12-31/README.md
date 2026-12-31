# FC-REAL-MODEL-VALIDATION actual GGUF, NemoChonk, control and GPU paged-KV validation (2026-12-31)

**Repository:** forgeCORE (`NeonMC23/forgeCORE`)
**Tracking issue:** [#35](https://github.com/NeonMC23/forgeCORE/issues/35)
**Baseline public `main`:** `2be18b38a3416c02d064f03235defc17a16af0b1`
(FC-CONTEXT-RETIREMENT evidence)
**Branch/worktree:** `campaign/real-model-validation` /
`/var/tmp/forgecore-real-model-validation`
**Validated code HEAD:** `b8a0774`
**Implementation commits:**

- `35498cc` — `fix(native): match CPU paged-KV attention baseline arithmetic`
- `b8a0774` — `fix(gguf): inspect MXFP4 and Q5_0 artifacts with checked geometry`

**Native provenance:** upstream tag `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5` unchanged; **17 ordered patches / 30
changed files**; manifest SHA-256
`3fb01a724d1d60d63180556d6c6865e1090c952fe9b40e48cdb3240181fb24ea`
(additive patch 0017 SHA-256
`49622a060c4e6ffdd3ebf01edc44cb76929e262a5a8268c9408df2d95c607014`).
**Status:** artifact inspection, native CPU load/context/bounded decode,
CPU external streaming, CUDA native compilation, real Qwen2.5 CPU paged-KV
parity, real Qwen2.5 RTX 3050 model-level CUDA paged-KV, NemoChonk RTX 3050
one-layer partial CUDA offload and RTX 3050 paged-KV ownership suites
**passed**. Full NemoChonk/DeepSeek GPU execution and model-level GPU paged-KV
for those artifacts are **blocked/not tested** (artifact size/VRAM and native
architecture scope). End-to-end generation/quality/performance/manual
validation is **NOT TESTED/not claimed**. Strict Clippy remains blocked by the
same pre-existing library diagnostics as prior campaigns.

## 1. Result and decisions

Two genuine generic gaps were found by exercising the actual artifacts and
fixed; no model-name branch, target-specific workaround, RAMforge/Studio edit,
C ABI/layout change, contract-version change or existing public signature
change was introduced.

| Area | Result |
|---|---|
| Artifact inspection | NemoChonk shard 1/shard 2 and DeepSeek initially failed `gguf::inspect` on MXFP4/Q5_0; after fix all 1,048 NemoChonk tensors (both shards), 377 DeepSeek tensors and 339 Qwen2.5 tensors inspect with checked geometry |
| Native CPU model load | NemoChonk, DeepSeek and Qwen2.5 load through public `Model::load_with_options` with mmap-no-prefetch and no CPU weight repacking |
| Bounded CPU decode | One-token decode on all three artifacts produces finite full-vocab logits; NemoChonk argmax `1035`, DeepSeek `185`, Qwen2.5 `330` |
| Real Qwen2.5 CPU paged-KV parity | Initially failed on current `b13531` (flash/F16 diverged from contiguous baseline); after additive native patch 0017 all flash/no-flash F16/F32 cases match baseline exactly (`0.000000000`) |
| Real Qwen2.5 RTX 3050 CUDA paged-KV | `cuda_paged_kv_real` **6/0** including real model-level prefill/decode/append/remap/corruption test |
| NemoChonk/DeepSeek paged-KV gate | Model-level paged-KV context creation is rejected fail-closed for both (`context error: context creation failed`); native source supports only standard-attention llama/qwen2/qwen2moe |
| NemoChonk RTX 3050 CUDA model execution | Bounded partial offload succeeds: 1 layer on `CUDA0` (`855,650,432` model bytes), finite decode argmax `1035`; full 50 GB model offload/paged-KV is impossible on 4 GiB VRAM |
| NemoChonk/DeepSeek CPU external streaming | Existing real tests pass exactly: NemoChonk MXFP4 dynamic expert streaming **2/0**, DeepSeek control **2/0**; dense+paged Qwen2.5 streaming **1/0** |
| Repository validation | CPU/CUDA-linked workspace top-level **622 passed / 0 failed / 104 ignored** each; RTX 3050 paged-KV suites **16/0**; `scripts/verify.sh --cuda` exit 0; rustfmt/docs/fixtures/native pin/hash/diff checks pass; standard Clippy same pre-existing warning baseline, strict `-D warnings` still fails on the same 7 pre-existing library diagnostics |

## 2. Artifacts observed

Paths are local and unmodified; sizes/mtimes remained unchanged before/after
the campaign.

| Artifact | File(s) and size | GGUF header/metadata facts |
|---|---|---|
| Primary: NemoChonk Nano 95B-A7B Preview UD Q4_K_XL | `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` 49,524,185,280 B; `...-00002-of-00002.gguf` 3,858,659,584 B | GGUF v3; `general.architecture=nemochonk`; 40 blocks; 1,048 total tensors (952 in shard 1, 96 in shard 2); `general.file_type=38`; per-layer KV-head/expert metadata; expert tensors are MXFP4; shard 1 also has F32/Q8_0 dense/SSM/attention tensors |
| Control: DeepSeek-Coder-V2-Lite-Instruct Q4_K_M | `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf` 10,364,416,768 B | GGUF v3; `general.architecture=deepseek2`; 27 layers; 377 tensors; MLA (`kv_lora_rank=512`, key/value lengths 192/128); 64 routed experts / 6 used / 2 shared; dtypes include 14 Q5_0 expert tensors |
| Positive paged-KV control: Qwen2.5-1.5B-Instruct Q4_0 | `qwen2.5-1.5b-instruct-q4_0.gguf` 1,066,227,232 B | GGUF v3; `general.architecture=qwen2`; 28 layers; 12 heads / 2 KV heads / head dim 128; 339 tensors; standard attention |

NemoChonk dtype totals across both shards after fixed inspection: **598 F32,
394 Q8_0, 56 MXFP4** (1,048 tensors). Shard 1 alone: 541 F32, 359 Q8_0, 52
MXFP4; shard 2 alone: 57 F32, 35 Q8_0, 4 MXFP4. DeepSeek: 229 Q4_K, 108 F32,
14 Q5_0, 13 Q6_K, 13 Q8_0. Qwen2.5: 197 Q4_0, 141 F32, 1 Q6_K.

## 3. Defects and corrections

### 3.1 GGUF inspection rejected real MXFP4 and Q5_0 tensors

- **Observed before fix:** `inspect_gguf_path` failed on NemoChonk shard 1 with
  `gguf error: tensor 'blk.3.ffn_down_exps.weight' dtype MXFP4 is unsupported
  by the inspection contract`, on shard 2 with
  `tensor 'blk.36.ffn_down_exps.weight' dtype MXFP4 ...`, and on DeepSeek with
  `tensor 'blk.3.ffn_down_exps.weight' dtype Q5_0 ...`.
- **Cause:** `gguf` parsing required a `QuantFormat` mapping for every tensor.
  `QuantFormat::Q5_0` already existed with correct 32-value / 22-byte geometry
  but `QuantFormat::from_dtype` omitted `DType::Q5_0`; MXFP4 (`block_mxfp4`,
  GGML `GGML_TYPE_MXFP4=39`, 1-byte E8M0 exponent + 16 packed E2M1 bytes =
  32 values / 17 bytes) had no checked inspection geometry. Adding a
  `QuantFormat::MXFP4` variant would extend an exhaustive public enum contrary
  to the repository compatibility policy.
- **Fix (`b8a0774`):**
  - `QuantFormat::from_dtype` now maps the existing `DType::Q5_0` to
    `QuantFormat::Q5_0` (no enum/layout change).
  - Added additive `TensorDescriptor::storage_geometry()` returning checked
    `BlockSpec` for all `QuantFormat` formats plus MXFP4 32/17. The GGUF parser
    validates block alignment, payload bytes and padded ranges with this
    geometry; `TensorDescriptor::quant_format()` remains the `QuantFormat`
    mapping (`Err` for MXFP4, documented and tested).
  - Added unit coverage for 32/17 MXFP4 geometry, Q5_0 mapping, mixed
    MXFP4/Q5_0 tensor inspection and misaligned MXFP4 rejection; added an
    opt-in generic real-artifact test `real_model_artifacts.rs` using the
    public inspection/load/context/decode/paged-gate surfaces.
- **Verified:** NemoChonk shard 1 = 952 tensors (541 F32/359 Q8_0/52 MXFP4),
  shard 2 = 96 tensors (57 F32/35 Q8_0/4 MXFP4); DeepSeek = 377 tensors
  (108 F32/229 Q4_K/14 Q5_0/13 Q6_K/13 Q8_0); Qwen2.5 = 339 tensors
  (141 F32/197 Q4_0/1 Q6_K). Every descriptor range is inside `file_size` and
  exact payload byte length matches the checked geometry.

### 3.2 CPU paged-KV attention diverged on the current native baseline

- **Observed:** `paged_kv_native_real` on Qwen2.5 failed
  `flash-f16: prompt logits differ: max abs diff 0.5220971 > 0.0002`. A
  scratch probe over all combinations and block sizes 2/4/8 showed:
  `flash-f16` and `flash-f32` prompt diff `0.522097111`, next diff
  `0.552157879`; `noflash-f16` prompt diff `0.514564991`, next diff
  `0.667016983`; only `noflash-f32` was `0.000000000`. Argmax stayed `12095`
  in all cases, which is why top-1-only checks would miss the defect.
- **Cause:** the paged CPU kernel in native patch 0006 was written for an
  older baseline. On current `b13531`, baseline attention keeps F32 query
  vectors/softmax weights for F16 KV, uses mixed F16-storage × F32-query
  vector dots, casts F32 KV to F16 in the flash graph path and accumulates
  flash V in F32. The paged kernel rounded Q/weights to the storage type and
  accumulated flash V in F16. The synthetic tiny fixture/tolerance did not
  expose the error; R11.7's historical real-model JSON predated the current
  baseline.
- **Fix (`35498cc`):** additive native patch
  `0017-paged-kv-cpu-attention-baseline-parity.patch` changes only
  `src/llama-kv-cache.cpp` paged CPU attention math to match the current
  baseline: F32 Q/softmax weights for F16 KV, BF16 query conversion for BF16
  K, baseline F16×F32/BF16×BF16 dot helpers, graph-equivalent F32-to-F16 K/V
  casting in flash mode, and F32 flash V accumulation. No public C ABI, Rust
  signature, contract version or upstream pin changed; manifest series is now
  17 patches / 30 files.
- **Verified after fix:** `paged_kv_native_real` passes all four cases with
  `prompt_max_abs_diff=0.000000000` and `next_max_abs_diff=0.000000000`;
  block sizes 2/4/8 and both tokens (`12095`) match; `paged_kv_execution`
  **11/0**; combined dense+paged real Qwen streaming matches with all diffs
  `0.000000000`; RTX 3050 `cuda_paged_kv_real` **6/0** including the real
  Qwen2.5 CUDA model-level test.

## 4. Executed validation matrix

### 4.1 Real artifact inspection, CPU load/decode and paged gates

Commands used (CPU native build `build`, Rust 1.88):

```sh
FORGE_REAL_GGUF_MODEL=<artifact.gguf> \
  cargo test -p forge-core --test real_model_artifacts --offline --locked \
    -- --ignored --nocapture --test-threads=1
```

Results:

| Artifact/test | Evidence |
|---|---|
| NemoChonk shard 1 (`inspect_real_gguf_artifact`) | Passed: version 3, bytes `49,524,185,280`, 952 tensors, 67 metadata entries, architecture `nemochonk`, data start `19,264,416` |
| NemoChonk shard 2 (`inspect_real_gguf_artifact`) | Passed: version 3, bytes `3,858,659,584`, 96 tensors, 3 metadata entries, data start `7,808` |
| NemoChonk shard 1 CPU load/decode (`bounded_cpu_real_model_load_and_decode`) | Passed: 40 layers, vocab `262,144`, n_ctx `256`, state size `56,831,117` B, finite logits, argmax `1035`, max `11.735593` (CPU-native build) |
| NemoChonk shard 1 paged gate (`paged_kv_context_rejects_out_of_scope_artifact`) | Passed: architecture `nemochonk`, `Context::open` with `paged_kv=true` rejected (`context error: context creation failed`) |
| DeepSeek control CPU load/decode + inspect + paged gate | Passed: 27 layers, vocab `102,400`, state size `277,177` B, finite argmax `185`, max `8.658740`; paged gate rejected (`deepseek2`) |
| Qwen2.5 inspect + bounded CPU decode | Passed: 339 tensors, architecture `qwen2`; 28 layers, vocab `151,936`, state size `29,389` B, finite argmax `330`, max `10.322392` |

NemoChonk CUDA-target artifact run (same tests with CUDA native build) also
passed `bounded_cuda_offload_real_model_decode`: `effective_gpu_layers=1`,
n_ctx `256`, finite logits argmax `1035`, max `11.699488`, model memory
breakdown `CUDA0 model_bytes=855,650,432` + `CPU_Mapped
model_bytes=52,507,916,848`; CPU-target decode max in that build was
`11.699487` (same argmax). This one-layer offload is a bounded real-model CUDA
execution check, not a full-model GPU claim.

### 4.2 Real Qwen2.5 CPU paged-KV and streaming controls

| Test | Result |
|---|---|
| `paged_kv_native_real --ignored` (`FORGE_PAGED_KV_MODEL=Qwen2.5`) | **1/0**; flash-f16, flash-f32, noflash-f16, noflash-f32 each prompt/next diff `0.000000000`; reads `7056`, writes `168`; next token `12095` (`","`) |
| `paged_kv_real --ignored` (`FORGE_PAGED_KV_MODEL=Qwen2.5`) | **1/0**; flash-f16 and noflash-f32 copy/restore max diff `0.000000000` |
| `paged_kv_execution` | **11/0** (fixture F32/F16/BF16 flash/no-flash parity and lifecycle) |
| `streaming_native_real --ignored` (`FORGE_STREAMING_NATIVE_MODEL=Qwen2.5`) | **1/0**; dense-only and combined dense+paged flash/no-flash F16/F32 all `0.000000000`; native dense consume and paged reads observed |
| `streaming_expert_native_real --ignored` (`FORGE_STREAMING_EXPERT_MODEL=NemoChonk`) | **2/0**; dynamic MXFP4 experts: layers 28, windows 56, native consumptions 1594, prompt/next diff `0.000000000`, corrupted-layer diff `0.624766111`; dense+experts: dense `blk.1.attn_q.weight` Q8_0 consume 2, expert consume 1594, windows 56, both independent zeroing diffs `1.854245901` / `0.624766111` |
| `streaming_expert_native_real --ignored` (`FORGE_STREAMING_EXPERT_MODEL=DeepSeek`) | **2/0**; dynamic experts: layers 26, windows 52, consumptions 1290, prompt/next diff `0.000000000`, corrupt diff `15.699129105`; dense+experts: dense `blk.1.attn_q.weight` Q4_K consume 2, expert consume 1290, dense/expert zeroing diffs `3.065717936` / `15.699129105` |

### 4.3 RTX 3050 CUDA paged-KV and real-model tests

Environment: NVIDIA GeForce RTX 3050 Laptop GPU, driver `620.85.02`, 4096 MiB
total / 3790 MiB visible to CUDA, CUDA toolkit `13.5.37`.

| Suite/test | Result | Notes |
|---|---|---|
| `cuda_paged_kv_real --ignored` (`FORGE_PAGED_KV_MODEL=Qwen2.5`) | **6/0** | Includes `native_cuda_model_paged_kv_qwen25_real_prefill_decode_append`: layers 28, heads 12/2, head dim 128, prompt 5 tokens, block tokens 3; argmax/top-10 overlap checks, append/remap self-consistency and corruption checks passed; prompt diff `0.304083824` (flash baseline vs paged allowed spread `0.318765879`), next diffs `0.8445/0.4891/0.5452`, remap diffs `0.000000000`, corruption diff `11.664314270`, reads `12096`, writes `224`, metadata bytes `517504`; not a bitwise parity claim |
| `cuda_paged_kv_ownership_real --ignored` | **10/0** | Existing populated fork/COW/byte-transaction/scratch/lifecycle coverage |
| `scripts/verify.sh --cuda` | exit **0** | accelerator probe **1/1**, offload smoke **1/1**, staging ignored **11/0/2 filtered** |
| NemoChonk bounded CUDA offload (test above) | passed | 1 layer, `CUDA0` model bytes `855,650,432`, finite decode argmax `1035`; no unrelated GPU workload was interrupted |

### 4.4 Workspace, lint, docs and provenance checks

- CPU and CUDA-linked `cargo check --workspace --all-targets --offline --locked`:
  exit 0 each, same two pre-existing `gpu/paged_kv.rs` warnings.
- CPU and CUDA-linked `cargo test --workspace --offline --locked`: top-level
  **622 passed / 0 failed / 104 ignored** across 62 top-level summaries
  (59 test binaries + 3 doc-test blocks) each; including nested child-process
  result blocks, logs contain 78 (CPU) / 77 (CUDA) result blocks summing to
  **638 / 637 passed, 0 failed, 104 ignored**.
- `cargo fmt --all -- --check`: exit 0 after formatting touched Rust files.
- `cargo clippy --workspace --all-targets --offline --locked`: standard exit 0
  with the same pre-existing warning baseline; strict `-D warnings` exit 101 on
  the same 7 pre-existing library diagnostics (not claimed as pass).
- Docs link check, fixtures, `verify-native-pin.sh`, `native_patches.py
  hash-check`/`verify-applied`/`verify-series` and `git diff --check`: recorded
  in `validation-results.json` and raw logs; exact final doc-link counts are in
  the validation result.

## 5. Evidence classes and boundaries

- **Validated on actual artifacts (HARDWARE/REAL-MODEL):** artifact header/
  descriptor inspection; native CPU model loading; CPU context creation and one
  token decode; CPU callback-scoped dense/expert streaming parity and
  corruption sensitivity; RTX 3050 one-layer NemoChonk offload/decode; RTX 3050
  Qwen2.5 model-level CUDA paged-KV prefill/decode/append/remap/corruption
  test; RTX 3050 paged-KV ownership suite.
- **Validated by build + CPU/CUDA workspace tests:** native patch 0017 replay
  and build on both native trees; deterministic F16/F32/BF16 paged parity and
  lifecycle; public API/unit geometry tests.
- **Blocked/not tested:** full NemoChonk (50 GB, 95B parameters, ~53.4 GB
  tensors) or DeepSeek (9.7 GB) GPU execution and model-level GPU paged-KV on
  the 4 GiB RTX 3050; both also fail-closed at the native architecture gate
  for paged-KV (NemoChonk hybrid/SSM, DeepSeek MLA/deepseek2, while native
  model-level paged-KV scope is standard-attention llama/qwen2/qwen2moe and
  requires all layers/output on CPU or all on CUDA). Full NemoChonk GPU
  inference is not claimed; only a 1-layer partial offload was exercised.
- **Not tested/not claimed:** end-to-end generation quality, sampling/
  chat-template behavior, long-context/large-batch inference, performance/
  throughput/VRAM benchmarks, manual validation, hardware device-loss/reset/
  fault injection, arbitrary CUDA allocator OOM, MXFP4 scalar decoders or a
  new `QuantFormat` variant. Bounded one-token CPU decode is native model
  execution/logits evidence, not a production inference claim.

## 6. Consumer/contract notes

- `QuantFormat` remains an unchanged exhaustive enum; `QuantFormat::from_dtype`
  now correctly accepts the existing `Q5_0` variant (32 values / 22 bytes).
- Additive public method `TensorDescriptor::storage_geometry()` returns checked
  `BlockSpec` for all `QuantFormat` formats plus MXFP4 (32 values / 17 bytes).
  `TensorDescriptor::quant_format()` still returns `Err` for MXFP4 and remains
  documented as the `QuantFormat` mapping; callers needing MXFP4 geometry use
  `storage_geometry()`.
- Optional new generic test: `crates/forge-core/tests/real_model_artifacts.rs`
  (four `#[ignore]` tests; requires `FORGE_REAL_GGUF_MODEL`; CUDA offload test
  also requires CUDA native build/GPU and optionally
  `FORGE_REAL_GGUF_GPU_LAYERS`).
- Existing owner-thread `!Send + !Sync`, completion-before-release, fail-closed
  retention/quarantine, cancellation/reservation/retirement/session/context
  semantics and C ABI are preserved. No RAMforge or RAMforge Studio files were
  edited.
- Native manifest/pin must be updated by consumers that rebuild native:
  upstream pin unchanged `b13531` `517de4be...`, series **17/30**, manifest
  `3fb01a724d1d60d63180556d6c6865e1090c952fe9b40e48cdb3240181fb24ea`;
  patch 0017 is CPU paged-attention math only (CUDA backend files unchanged).
