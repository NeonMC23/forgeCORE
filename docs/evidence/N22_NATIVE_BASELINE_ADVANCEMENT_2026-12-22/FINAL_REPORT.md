# N2.2 final report — native baseline advancement and patch reconciliation implementation

**Campaign:** `N2.2-NATIVE-BASELINE-ADVANCEMENT-IMPLEMENTATION` (forgeCORE-only;
issue [#12](https://github.com/NeonMC23/forgeCORE/issues/12), Project #6 item
`PVTI_lAHOBCifs84BwXpczhT57vg`). **Date:** 2026-12-22. **Manual validation:
NOT TESTED.**

## 1. Revisions and final artifacts

| Item | Exact value |
|---|---|
| forgeCORE base at campaign start | `1e6b48cae17ba39f250aabd33cd73c0039da6dd7` (public `main`, N2.1 design evidence) |
| **Upstream target (exact)** | **`517de4be6d22b2a9d6612a384d8d4520ba519cd5`**, exact tag **`b13531`** (2026-12-19) |
| Previous upstream baseline | `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` (14 patches / 29 files) |
| **Candidate implementation commit** | `8e2667b0ac850a5c2d674b44b8b4dd91690ffe19` (`feat(native): advance pinned llama.cpp baseline to b13531`) |
| **Candidate evidence/docs commit** | `see final Hub/final report comment (evidence/docs commit on `campaign/n22-native-baseline-migration`)` (`docs(audit): record N2.2 native baseline advancement evidence`) |
| Candidate branch / publication | `campaign/n22-native-baseline-migration`; candidate branch commits prepared for fast-forward publication to public `main` (no force-push/history rewrite); final public HEAD/readback in Hub/comment (see Hub/final report comment for exact public HEAD and readback); no force-push/history rewrite |
| Native manifest | `patches/native-manifest.json`, schema 1, SHA-256 `1abc783c7dfba7862d8dc356a641db5178ff5a67dda4e53b03bad0d85fca7e15` |
| Ordered patch series | **14 patches / 30 changed files**; exact 14 patch SHA-256s and 30 resulting file SHA-256s in `PATCH_RECONCILIATION_MATRIX.md` / `results/native_manifest_summary.json` |
| Scratch native port branch | `n22-ordered` @ `77a6670a695e06a1ff822453904a134fb63a07a2` (scratch only; identical tree to manifest replay) |
| Hub/RAMforge state | Hub/issue #12/Project #6 item and RAMforge N2.2 coordination completed after publication (final URLs/readback in campaign final response and Hub README); RAMforge pin remains `55166f98327187c45be245c7b734e90555ab2192`; no RAMforge/Studio edits. |

## 2. Gate results (G0–G5)

- **G0 — baseline preserved:** isolated workspace `/var/tmp/forge-n22`; prior
  `/var/tmp/forge-native`, `/tmp/opencode/forgeCORE-*` and RAMforge local tree
  preserved untouched; no NemoChonk artifact access/load. **PASS.**
- **G1 — exact target + clean build:** target checkout verified at exact
  commit/tag; clean unpatched target CPU build passes. **PASS.**
- **G2 — ABI/header/raw bindings:** adapted target headers compile; `forge-sys`
  build-script symbol scan + C ABI probe + compile-time assertions pass; raw
  mirrors updated (`llama_context_params` 168→184 incl. appended `paged_kv@176`
  and target `moe_cache_size@112`/`moe_cache_cpu_share@120`; dev caps 5→6 with
  `fast_async_host_input@5`); layout tests 13/13; public `forge-core`
  API/contracts unchanged. **PASS.**
- **G3 — CPU patches/build/regression:** hash-check, clean apply, byte-identical
  clean replay and applied file hashes verified (14/30); clean adapted CPU
  build passes; workspace CPU tests **544 passed / 0 failed / 78 ignored**
  across 69 test binaries. **PASS.**
- **G4 — CUDA group/build/hardware:** **PASS.** Clean CUDA 13.5 configure/build (`86-real`, CUDA FA/graphs) succeeded; RTX 3050 hardware validation passed **44/44** tests (staging 11/11, gpu_foundation_cuda 7/7, gpu_backend_cuda_real 1/1, dense 2/2, expert streaming 5/5, expert demand 5/5, async 3/3, deferred release 2/2, paged-KV ownership 3/3, paged-KV 5/5 applicable with Qwen2.5 model-env test skipped).
- **G5 — final manifest/docs/coordination/publication:** **PASS for manifest/docs/checks; candidate published by fast-forward to public `main` after final commit; exact public HEAD/Hub readback recorded in final Hub/final report comment.**

## 3. Patch dispositions (summary; full matrix in `PATCH_RECONCILIATION_MATRIX.md`)

All 14 patches preserved intent and were semantically re-authored against
target source structure; no patch dropped. 0001/0007/0013 retired obsolete
`ggml-cpu/iqp.cpp` hunks (target removed the file) with stock/tiled/repack
replacement hooks; 0011's obsolete `ggml-cpu/ops.cpp` and
`ggml-cuda/common.cuh` hunks were replaced by target custom/internal-op and
split context (`common-context.cuh`) paths; 0002 retired its duplicate
`llama_file::path` hunk and adapted loader path to `src/llama-model.cpp`.
Adapted 0006 adds a context-construction paged-KV architecture guard because
target model classes override `create_memory` (for example
`src/models/deepseek4.cpp`) and bypass the base guard. 0009/0010/0011/0012/
0013/0014 were re-authored on target split CUDA files (`ggml-cuda.cu`,
`common-context.cuh`, `mm.cu`/`mm.cuh`, `fusion.cu`, headers); 0014 uses
stream-ordered `cudaMallocAsync`/`cudaMemcpyAsync(..., ctx.stream())`/
`cudaFreeAsync` on the target compute stream. Target's added serialized
`n_rot_k`/`n_rot_v` fields required internal-only Rust paged-KV bridge updates
(zero written; non-zero rejected for unquantized paged formats).

## 4. ABI / `forge-sys` changes

Only raw internal mirrors/probe/layout tests changed (see
`ABI_FORGE_SYS_AND_PROVIDER_COMPATIBILITY.md`):

- `llama_context_params`: removed `defrag_thold`; inserted `moe_cache_size`
  (`usize`, offset 112) and `moe_cache_cpu_share` (`f32`, offset 120); kept
  additive `paged_kv` appended at 176; size 184. Public `ContextOptions` did
  not expose `moe_cache_*` (defaults remain 0).
- `ggml_backend_dev_caps`: 5→6 bytes; added `fast_async_host_input` at offset
  5; public `DeviceCaps` unchanged.
- `ggml_backend_dev_props`, `ggml_model_params`, `llama_batch`, token/sampler
  layouts unchanged; 275 bound symbols covered (195 target + 80 patch-added;
  0 upstream-used removals/collisions).
- No public `forge-core` Rust API, additive C wrapper, contract-version
  constant, or crate version changed.

## 5. Validation results (CPU vs CUDA/hardware separated)

**CPU/build-only:** exact target/tag checks; clean unpatched target CPU build;
clean adapted CPU build; `hash-check`/apply/`verify-series`/`verify-native-pin`
all pass (14 patches/30 files); `forge-sys` layout tests 13/13; workspace CPU
**544 passed / 0 failed / 78 ignored** across 69 binaries; docs link check
638 links in 133 files, 0 missing; diff whitespace check clean (patch payload excluded).

**CUDA build/hardware (RTX 3050, CUDA 13.5.37, separate from CPU/build-only):**
Clean CUDA 13.5 build passed; hardware tests **44/44 passed** on RTX 3050: `forge-staging` 11/11, `gpu_foundation_cuda` 7/7, `gpu_backend_cuda_real` 1/1, `cuda_dense_streaming_real` 2/2, `cuda_expert_streaming_real` 5/5, `cuda_expert_demand_streaming_real` 5/5, `cuda_async_real` 3/3, `cuda_deferred_release_real` 2/2, `cuda_paged_kv_ownership_real` 3/3, `cuda_paged_kv_real` 5/5 applicable (Qwen2.5 model-env test skipped). Workspace CPU tests under CUDA build **544/0/78**; strict Clippy (`-D warnings`), fmt check and rustdoc (`-D warnings`) passed under system Rust 1.100.1 (MSRV 1.88 workspace tests passed).

**Manual validation: NOT TESTED.** No real model (including NemoChonk) was
accessed, loaded, or run; no inference/manual execution was performed.

## 6. Guarantees and limitations

- **Preserved:** public `forge-core` API/contracts; all patch intents and
  ownership/lifecycle guarantees; explicit unsupported-combination rejections;
  sync-before-release and fail-closed cleanup boundaries; RAMforge pin
  unchanged.
- **Changed:** pinned native baseline commit/tag; patch contents/hashes and
  changed-file count (29→30); raw `forge-sys` mirrors/probe; internal paged-KV
  state format handling (`n_rot_k`/`n_rot_v`); obsolete hunks retired/replaced.
- **Uncertain/untested:** real-model/target behavior beyond deterministic
  fixtures; manual validation; hardware fault injection/live cancellation/async
  overlap; target features not exercised by committed tests. The CUDA model-env Qwen2.5 test was skipped (no model path supplied).
- **Blockers:** none for CPU gate or recorded CUDA contract suites beyond
  explicitly untested/manual-only areas  (none on tested fixtures; model-env Qwen2.5 and manual validation remain unexecuted). Adoption by RAMforge
  still requires separate RAMforge-owned action and pin bump; N3 remains
  blocked/not authorized.

## 7. Adoption readiness and prerequisites

The candidate baseline is ready for explicit consumer review/publication
within the scope above: exact target pin and 14/30 manifest are verified,
clean CPU build/tests and CUDA target build/RTX 3050 contract tests are
recorded. Consumers (RAMforge) must not adopt by pin change alone: they need
their own full native rebuild/relink against target + updated `forge-sys`,
manifest/pin update, evidence record and coordination; RAMforge's consumed
`forge-core` pin `55166f98327187c45be245c7b734e90555ab2192` is unchanged by
this campaign. N3/NemoChonk execution remains separate and not authorized.

## 8. Handoff / coordination

ForgeCORE issue #12 and Project #6 item `PVTI_lAHOBCifs84BwXpczhT57vg` finalized after publication; RAMforge N2.2 tracking #26 (and prior coordination #23) receives factual N2.2 provider evidence/handoff comment; Hub README synchronized via `updateProjectV2` and read back. Exact comment URLs, final public forgeCORE HEAD and Hub readback are recorded in the campaign final response and Hub. RAMforge remains consumer owner for adoption/pin action; M1–M4 shared items remain open/blocked as owned by RAMforge; N3 remains NO-GO/not authorized.

**Manual validation: NOT TESTED.**
