# REAL-MOE-CUDA-VALIDATION-2026-12-19 — compatibility audit evidence

Campaign: **REAL-MOE-CUDA-VALIDATION-2026-12-19 — RAMforge × forgeCORE**.  
Repository: `NeonMC23/forgeCORE` (forgeCORE only; no RAMforge/Studio/root-Forge
source or pin edits).  
RAMforge tracking issue: https://github.com/NeonMC23/RAMforge/issues/12
(Project item `PVTI_lAHOBCifs84BwXpczhS_9T0`); parent campaign Project item
`PVTI_lAHOBCifs84BwXpczhS_9Fs`.  
forgeCORE coordination issue: https://github.com/NeonMC23/forgeCORE/issues/4
(Project item `PVTI_lAHOBCifs84BwXpczhS_9wM`).  
Audited public contract revision:
`55166f98327187c45be245c7b734e90555ab2192` (`CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION = 1`,
`EXPERT_FALLBACK_CONTRACT_VERSION = 1`, native patch 0013, 13 patches / 29
changed files on upstream `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`).  
**Result: no native code, public API, contract version or native patch change
was made.** This evidence commit adds compatibility findings/reproducers/logs
only; the executable contract stays exactly as published at `55166f9`.

## Classification and non-claims

- **Real-model inventory:** RAMforge-supplied metadata/audit (issue #12). It is
  **metadata-only**, not forgeCORE execution: no local non-fixture F32 routed
  MoE artifact exists; DeepSeek-Coder-V2-Lite Q4_K_M is rejected by RAMforge's
  F32 policy before session/device work; Qwen3.8-177B IQ2_M is unsupported and
  infeasible on this RTX 3050 / host.
- **Synthetic hardware probes:** deterministic synthetic fixtures generated
  locally (no downloads, copies or conversions of local models). They are
  clearly labeled synthetic architecture/dtype probes, **not** non-fixture
  real-model success, real DeepSeek parity or performance evidence.
- **Native CPU/default tests** and **RTX 3050 synthetic-fixture hardware tests**
  are listed separately below. No hardware fault injection/reset was
  performed; manual validation **NOT TESTED**.
- F16/BF16/other quant types, async overlap, live hardware `Cancelled` window,
  dense/shared-expert fallback accounting, MTP graph consumption and real-model
  parity remain unvalidated non-claims.

## Local candidate assessment

| Candidate | Evidence | CUDA feasibility / disposition |
|---|---|---|
| `DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M` (`deepseek2`, 9.653 GiB, 27 layers, 64 experts / 6 used, MLA `kv_lora_rank=512`, 2 shared experts) | RAMforge parser + bridge constructor metadata audit (`real_moe_compatibility_audit`); 78 routed tensors: 52 `Q4_K` gate/up + 12 `Q8_0` / 14 `Q5_0` down, 9,527,361,536 routed bytes, **0 F32** | forgeCORE descriptor accepts `Q4_K`/`Q8_0`/`Q5_0` and synthetic probes execute them on RTX 3050; RAMforge bridge rejects non-F32 before session/device work. 9.65 GiB / 9.53 GB routed exceeds ~4 GiB VRAM, so full offload cannot fit and a mixed CPU/CUDA placement policy with retained model-weight VRAM accounting would be required. Real DeepSeek CUDA execution **not performed/blocked** |
| `Qwen3.8-177B-Flash-Next-Uncensored-IQ2_M` (`qwen4exp`, 74.586 GiB, 48 layers, 512 experts / 10 used, QSA/PLE) | RAMforge metadata audit; 144 routed tensors: 96 `IQ2_S` + 48 `IQ4_NL`, 0 F32, ~30.3 GiB active | `IQ*` types are outside forgeCORE mapped/validated dtype set; RAMforge capability unsupported; hardware cannot hold it. Metadata-only / **do-not-attempt; no forgeCORE fix makes it feasible** |
| Other local models | RAMforge inventory (14 unique directories) | Dense/audio/vision/TTS or non-MoE; not expert callback targets |

## Contract audit summary

Source audited: `crates/forge-core/src/gpu/expert_demand.rs`,
`context/gpu_expert.rs`, `gpu/expert.rs`, `streaming.rs` and native patches
0004/0007/0010/0013. Confirmed:

- callback timing/identity at `ffn_moe_topk-<layer>` after top-k completion /
  backend synchronization and before routed CUDA `MUL_MAT_ID`, with release at
  `ffn_moe_out-<layer>` or native cancellation;
- callback-lifetime Rust handle, synchronous targeted pinned-staging H2D upload
  and wait, atomic bind/replace/unbind, stale generation rejection, rollback on
  demand error/panic/release error, explicit release-with-completion and sole
  active/in-flight context mutation gate;
- native `MUL_MAT_ID` consumes bound external device slices (`consume_count`,
  `copied_bytes = 0`) and routed-expert model-storage fallback counters
  increment only on actual CPU/CUDA fallback slots. Dense matrices, shared
  experts and MTP (`load_mtp=false` default; not exposed by forgeCORE
  `ModelOptions`) are outside current fallback-count coverage.

DeepSeek routed layouts are accepted by descriptor validation (`Q4_K` block 256
divides `ne0=2048`; `Q8_0`/`Q5_0` block 32 divides `ne0=1408`), and synthetic
hardware probes below confirm the MLA graph and quantized class path do not
have a native API gap.

## Synthetic hardware probes on RTX 3050

Temporary fixtures were generated from committed deterministic scripts under
[`repro/`](repro/). `repro/cuda_demand_ds2_probe.rs` and
`repro/cuda_demand_quant_probe.rs` are variants of the public
`cuda_expert_demand_streaming_real.rs` test (dtype assertions relaxed for the
quantized fixture; layer/tensor counts adjusted for the one-MoE-layer DeepSeek2
fixture). They were copied temporarily to `crates/forge-core/tests/tmp_*.rs`,
run with `--ignored --nocapture`, and removed; generated `.gguf` payloads are
not committed. The quantized generator calls the pinned native
`libggml-base.so::ggml_quantize_chunk` for `Q4_K`/`Q8_0`/`Q5_0`; a two-line
import-only `yaml.py` stub is present because PyYAML is unavailable in the
existing Python environment and `gguf` imports it for unrelated metadata
helpers.

1. **DeepSeek2 MLA architecture probe (F32):** 1 dense lead layer + 1 MoE layer
   (`deepseek2`), 2 routed experts / 1 used, 3 shared-expert tensors, 3 routed
   tensors, MLA `kv_lora_rank=8` / `q_lora_rank=4` / `qk_rope=4` / `qk_nope=4`.
   - `make_tiny_deepseek2_probe.py` generated the fixture.
   - Normal decode (`synthetic_deepseek2_normal_decode.log`): 1/1 passed;
     CPU/GPU logits diff `1.4901161e-8`.
   - Callback path (`synthetic_deepseek2_callback.log`): 1/1 passed; 2 demand
     windows, GPU diff `0`, CPU diff `3.1739473e-6`, next-token GPU `0`/CPU
     `2.5555491e-6`, callback corruption diff `0.058843456`, 6 native external
     consumptions, 7 registered resources, fallback `0`, replacement probe
     unconsumed and zero residue (test assertions). `2 filtered out` because
     only the upload/bind/consume parity case was selected for this 1-layer-MoE
     fixture.
   - The initial ad hoc fixture (`synthetic_deepseek2_initial_shape_error.log`)
     had mismatched `attention.key_length`/`value_length` metadata and aborted
     in fixture setup; the generator was corrected before the passing probe.
     This was a fixture-construction error, not a forgeCORE/native failure.
2. **DeepSeek dtype-mix probe (synthetic Qwen2MoE):** 2 MoE layers, 4 experts /
   2 used, `E=256`, gate/up `Q4_K`, down layer 0 `Q8_0` / layer 1 `Q5_0`
   (matching DeepSeek routed dtype classes), plus shared experts.
   - `make_tiny_qwen2moe_quant_probe.py` generated the fixture using the pinned
     native quantizer.
   - Normal decode (`synthetic_qwen2moe_quant_normal_decode.log`): 1/1 passed;
     CPU/GPU diff `0.00012907386`.
   - Callback suite (`synthetic_qwen2moe_quant_callback.log`): **3/3 passed**:
     - upload/bind/consume/parity: 4 windows, GPU diff `0`, CPU diff
       `0.00024099648`, next GPU `0`/CPU `0.00015826523`, corruption diff
       `0.60137683`, 27 native consumptions, 28 registered resources;
     - failure/panic/release/sole-context rollback clean;
     - partial fallback: `first_fallback=13`, `first_bytes=74240`,
       cumulative `second_fallback=25`, external consumptions unchanged at `2`.
   - This is synthetic-fixture hardware evidence for `Q4_K`/`Q8_0`/`Q5_0`
     callback execution, not a real-model or DeepSeek parity claim.

## Baseline validation at `55166f9` (this campaign)

| Command | Result | Log |
|---|---|---|
| `python3 scripts/native_patches.py hash-check` / `verify-applied` / `verify-series` | 13 patches verified; clean replay to `v0.5.0` reproduces 29 changed files | `native_manifest.log` |
| `cargo test --workspace --locked` | **533 passed, 0 failed, 72 ignored** across 60 top-level summaries | `workspace_cpu.log` / `workspace_cpu_summary.log` |
| `cargo test -p forge-core --test streaming_execution --locked` | 12/12 passed | `streaming_execution.log` |
| `cargo test -p forge-core --test public_api_contract --locked` | 6/6 passed | `public_api_contract.log` |
| `cargo test -p forge-core --test cuda_expert_demand_streaming_real --test cuda_expert_streaming_real --locked -- --ignored --nocapture --test-threads=1` | RTX 3050: demand **3/3**, R12.3 regression **4/4** | `cuda_regressions.log` |
| `sh scripts/check-docs.sh` | 373 relative links in 67 files, 0 missing | `docs_links.log` |

No executable files changed relative to `55166f9`; `cargo fmt`, Clippy and
native rebuilds were therefore not rerun in this docs-only campaign. Prior
campaign's strict fmt/Clippy/rustdoc/build evidence at the same executable tree
remains applicable (`docs/evidence/NIGHT_CUDA_DEMAND_STREAMING_2026-12-19/`).
Execution environment summary is in `environment.txt`.

## Outcome and next steps

- **No forgeCORE change is justified.** Native API/graph compatibility is
  already sufficient for the validated F32 layout and synthetically exercises
  DeepSeek's accepted quantized dtype classes; non-fixture CUDA execution is
  blocked by RAMforge admission policy and RTX 3050/model footprint, not by a
  forgeCORE demand-contract defect.
- RAMforge owns any future policy milestone: validated quantized dtype admission
  within `supported_expert_dtype`, placement-aware partial offload/binding,
  original model-weight VRAM accounting and host/device budgets; or obtain a
  smaller memory-feasible real F32/quantized MoE artifact for non-fixture
  hardware proof.
- Qwen3.8-177B IQ2_M remains metadata-only / do-not-attempt; no dtype broadening
  should claim it and no forgeCORE fix makes it feasible on this host.
- Compatibility report: [`docs/REAL_MOE_CUDA_COMPATIBILITY.md`](../../REAL_MOE_CUDA_COMPATIBILITY.md).
