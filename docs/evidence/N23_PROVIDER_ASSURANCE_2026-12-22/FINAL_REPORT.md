# N2.3 final report — post-migration provider assurance and native reliability hardening

**Campaign:** `N2.3-POST-MIGRATION-PROVIDER-ASSURANCE` (forgeCORE-only;
tracking issue [#13](https://github.com/NeonMC23/forgeCORE/issues/13), Project
#6 item `PVTI_lAHOBCifs84BwXpczhT9O2Y`). **Date:** 2026-12-22.
**Manual validation: NOT TESTED.**

## 1. Revisions and final artifacts

| Item | Exact value |
|---|---|
| Published N2.2 baseline (preserved) | public `main` `38ee3ed907a5759ebffd2df887df0c39eaf4b315`; implementation `8e2667b0ac850a5c2d674b44b8b4dd91690ffe19`; N2.2 manifest `1abc783c7dfba7862d8dc356a641db5178ff5a67dda4e53b03bad0d85fca7e15` |
| Upstream pin (unchanged) | `517de4be6d22b2a9d6612a384d8d4520ba519cd5`, exact tag `b13531` |
| **N2.3 implementation commit** | **`9d11a9ecf10b9112e28b50b476067fc2f183da63`** (`fix(native): harden paged KV batching and architecture bounds`) |
| N2.3 evidence/docs commit | committed on `campaign/n23-provider-assurance`; exact docs-commit SHA and final public `main` HEAD recorded in issue #13 final comment and Hub readback |
| Publication | fast-forward candidate branch to public `main` (no force-push/history rewrite); N2.2 commits preserved |
| Native manifest | schema 1, SHA-256 `65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c`; **14 ordered patches / 30 changed files** |
| Folded native patch | patch 0006 SHA-256 `fc2ac23299f223ad20b2daa8056584b054c07d17c3f2d2b144876bd670e09df`; patched `src/llama-kv-cache.cpp` SHA-256 `19d87fce74713b1915a603d56e1d340109b404027af18fa0360ebc156325b5bc` |
| Scratch native ordered branch | `n23-ordered` @ `67c3818131f0731f436b744544add1313fc472c2` (scratch only; amended patch-0006 commit `62e2dae60`; N2.2 `n22-ordered` @ `77a6670a6...` preserved) |
| RAMforge / Studio | pin remains `55166f98327187c45be245c7b734e90555ab2192`; no RAMforge/Studio edits; handoff comment posted after publication |

## 2. Gate results (A–E)

- **A — Baseline/risk reconstruction: PASS.** Verified published N2.2
  baseline, exact pin/manifest and N2.2 evidence; assessed target-migration risk
  surfaces and evidence classes in `RISK_ASSESSMENT.md`.
- **B — Deep implementation audit: PASS.** Audited native paged-KV
  batch/state/block lifecycle, target DSV4/V4.1 memory class detection
  (`deepseek4`/`deepseek41`), target `hy_v4_flash` effective unified mode,
  Rust/Native paged boundaries, CUDA model-level paged rollback/placement
  paths, unsupported rejection paths and manifest folding; classified
  `FC-N23-01..11` as confirmed defect / coverage gap / design / unsupported /
  untested / inconclusive in `FINDINGS_REGISTER.md`.
- **C — Targeted validation and fixes: PASS for in-scope fixes.** Confirmed
  and fixed FC-N23-01 (P0 native paged multi-stream split abort), FC-N23-02
  (P1 `deepseek41` DSV4 detection), FC-N23-03 (P1 `hy_v4_flash` effective
  unified mode), FC-N23-04 (P1 mixed multi-sequence paged CPU/CUDA regression
  coverage) and FC-N23-11 (P3 folded manifest/patch reproducibility). Deferred
  items are explicitly recorded rather than claimed fixed.
- **D — Full CPU/CUDA regression and diff review: PASS.** Manifest clean
  apply/replay/verify pin; CPU and CUDA 13.5 builds pass; workspace CPU **547
  passed / 0 failed / 78 ignored** both under MSRV Rust 1.88.0 and with the
  CUDA build; `forge-sys` layout **13/13**; `paged_kv_execution` **10/10**;
  RTX 3050 hardware suites **44/44**; strict fmt/Clippy/rustdoc pass; docs
  links/fixtures pass; non-patch diff whitespace clean; public API/ABI/
  contract unchanged.
- **E — Publication and Hub coordination: PASS at publication/readback time.**
  Candidate docs commit fast-forwarded to public `main`; issue #13 closed/Done
  with final comment; Project #6 item `PVTI_lAHOBCifs84BwXpczhT9O2Y` Done;
  RAMforge factual handoff comment posted; Hub README updated via GraphQL and
  read back. Exact final HEAD, comment URLs and readback are recorded in issue
  #13 final comment and Hub.

## 3. Findings and corrections

| Finding | Class | Disposition |
|---|---|---|
| FC-N23-01 | Confirmed defect (P0, fixed) | Native paged multi-stream batches used `split_simple`; mixed 2/3-sequence probes aborted at `src/llama-kv-cache.cpp:1216` (`GGML_ASSERT(ubatch.seq_id[s*n_tokens][0] == seq_id)`), SIGABRT. Folded one-line fix into patch 0006: `split_simple` only for `n_stream == 1`, else target `split_equal`. Permanent CPU test covers split/unified, 3 unequal sequences, interleaved prefill and mixed continuation; CUDA hardware multi-sequence test now mixes both sequences in one continuation batch. |
| FC-N23-02 | Confirmed target-specific defect (P1, fixed by source + unit; runtime untested) | Target `deepseek41` inherits `llama_model_deepseek4`/`create_memory`/`llama_kv_cache_dsv4` strict per-sequence `n_seq_max` asserts. Rust now recognizes `"deepseek4"` and `"deepseek41"` in `uses_dsv4_memory_class`, restoring strict decode/memory/state/paged-bridge bounds. |
| FC-N23-03 | Confirmed target-specific defect (P1, fixed by source + unit; runtime untested) | Target `hy_v4_flash` forces unified KV when requested split with `n_seq_max > 1`. Rust now caches effective mode via `resolved_kv_unified` instead of raw request. |
| FC-N23-04 | Coverage gap (P1, fixed) | Added CPU mixed multi-sequence test (`paged_kv_execution` 10/10) and CUDA mixed batch assertions (RTX 3050 `mixed0_diff=0.000000007`, `mixed1_diff=0.000000007`). |
| FC-N23-05 | Untested/coverage gap (deferred) | No `deepseek41`/`hy_v4_flash` fixture or runtime execution; source inspection + helper unit tests only. |
| FC-N23-06 | Design/contract note (no change) | Paged `seq_rm` leaves table/refs until explicit `paged_kv_set_sequence`/`paged_kv_remove_sequence`; attention reads cells only; documented explicit lifecycle retained. |
| FC-N23-07 | Inconclusive/design note (deferred) | Model-level CUDA paged block registration cleanup ignores native unregister status after a Rust-side post-native failure; no failure reproduced, synchronized native wrappers expected to succeed. |
| FC-N23-08 | Untested/inconclusive (deferred) | Multi-device CUDA model-level paged placement not validated on single-GPU RTX 3050. |
| FC-N23-09 | Untested boundary (unchanged) | Real-model/manual/NemoChonk, quantized paged KV, fault injection/live cancellation/device loss/async overlap not executed. |
| FC-N23-10 | Unsupported (verified) | Unsupported paged architectures/formats/bridge cases reject explicitly; no silent fallback. |
| FC-N23-11 | Maintenance/reproducibility (P3, fixed) | Folded patch 0006 changes; 0007/0008/0011 only blob index line; manifest hashes updated and clean replay verified. |

Patch-series dispositions: fixes are folded into existing patch 0006 (no
15th patch); all 14 patches preserved; manifest remains 14 patches / 30
changed files. See `FIXES_AND_REGRESSIONS.md` and
`results/native_manifest_summary.json`.

## 4. Public API / ABI / contract verdict

**No public Rust API, C ABI symbol, contract-version constant, structure
layout or crate version changed.** Rust diff is limited to private helper
functions, comment updates and tests; `forge-sys` diff is comments only;
native `include/llama.h` is untouched by N2.3 (only patch 0006 C++ logic
changed). No `pub` signature diff; `forge-sys` raw ABI/layout tests pass 13/13;
public `forge-core` consumption surface and RAMforge's pinned API expectations
are unaffected. N2.3 does change native patch 0006 behavior and the manifest
hash, which consumers must treat as a new candidate successor for review.

## 5. Validation results (class-separated)

- **Static/source inspection:** N2.2/N2.3 target source vs Rust bounds and
  paged paths; DSV4/DSV41 inheritance; `hy_v4_flash` forced unified;
  paged-table lifecycle; CUDA cleanup/multi-device residual risks; diff review.
- **Native/compilation:** exact target pin verified; clean apply/replay 14/30;
  CPU build exit 0; CUDA 13.5 build exit 0.
- **CPU tests:** MSRV Rust 1.88 workspace **547/0/78**; CUDA-build workspace
  **547/0/78**; targeted `paged_kv_execution` **10/10**; context unit tests
  **9/9**; `forge-sys` **13/13**; strict fmt/Clippy/rustdoc pass (Rust 1.100.1).
- **CUDA hardware tests (RTX 3050):** **44/44 passed** — staging 11,
  gpu_foundation_cuda 7, gpu_backend_cuda_real 1, dense 2, expert streaming 5,
  expert demand/fallback 5, async 3, deferred release 2, paged-KV ownership 3,
  paged-KV attention/model 5 applicable (Qwen2.5 model-env skipped). The
  mixed-sequence CUDA paged-KV parity assertions passed.
- **Fault injection / cancellation / async overlap / device loss:** not
  executed (out of scope).
- **Real-model / manual validation:** **NOT TESTED.** No real model or
  NemoChonk artifact was accessed, loaded, run, tokenized or inferred.

## 6. Verified, changed and uncertain guarantees

**Verified:** published N2.2 baseline preserved; exact upstream pin; 14-patch
/30-file manifest clean apply/replay and resulting file hashes; CPU build;
CUDA 13.5 build; workspace CPU suite and targeted regressions; paged
multi-sequence mixed prefill/continuation parity in split and unified CPU
modes and on RTX 3050 CUDA model-level paged KV; existing `deepseek4` strict
bounds; unsupported rejection; public API/ABI/contracts unchanged; no
RAMforge/Studio/pin edits; manual validation NOT TESTED.

**Changed:** native patch 0006 splitter condition and manifest/patch hashes
(0006 content; 0007/0008/0011 blob-index line only); internal Rust DSV4
detection and effective unified helper; tests; documentation/evidence.

**Uncertain/untested:** runtime behavior of target `deepseek41` and
`hy_v4_flash` (no authorized fixtures); real-model/manual validation;
NemoChonk access/load/inference; multi-GPU placement; rare CUDA paged cleanup
failure; quantized paged KV; hardware fault injection/live cancellation/device
loss/async overlap; Qwen2.5 model-env CUDA test skipped. No performance or
production-readiness claim is made.

## 7. Separate authorizations required

1. **Runtime fixtures/validation for `deepseek41` and `hy_v4_flash`** —
   generate or access authorized synthetic/real GGUF fixtures and execute
   targeted CPU/CUDA tests. Not covered by current fixtures.
2. **Real-model/manual validation and inference** — requires separate explicit
   authorization and model artifacts; currently **NOT TESTED**.
3. **NemoChonk artifact access/load/context/tokenizer/inference and N3** —
   separate authorization; N3 remains **NO-GO/not authorized**.
4. **RAMforge pin adoption / native rebuild / relink / verifier / workspace
   verification** — RAMforge-owned; RAMforge pin remains
   `55166f98327187c45be245c7b734e90555ab2192`. RAMforge must review the N2.3
   successor changes before adoption.
5. **Multi-GPU CUDA placement, fault injection, live cancellation, async
   pipeline/overlap** — separate scope/hardware/authorization; not claimed.
6. **Any public API/ABI/contract change or upstream pin advancement beyond
   `b13531`** — not authorized or performed by N2.3.

## 8. Explicit N2.3 successor / consumer review statement

N2.3 is the forgeCORE provider successor to published N2.2: public `main`
advances by fast-forward from `38ee3ed907a5759ebffd2df887df0c39eaf4b315` to the
N2.3 docs commit whose parent is implementation commit
`9d11a9ecf10b9112e28b50b476067fc2f183da63`. N2.2 history and evidence remain
intact. **RAMforge must review this successor** (native patch 0006 paged
multi-stream splitter fix, manifest SHA-256
`65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c`, and internal
`deepseek41`/`hy_v4_flash` bound detection) as part of its M1/N2.2 consumer
review before pin adoption; no public Rust API/C ABI/contract change is
present, but native patch content/hash changed. RAMforge pin, native rebuild/
relink/verifier/workspace verification, and any N3 work remain separate
authorizations/actions. Manual validation remains **NOT TESTED**.

## 9. Publication and Hub state

- Published/closed coordination: forgeCORE issue #13
  (`https://github.com/NeonMC23/forgeCORE/issues/13`) final comment and
  Project #6 item `PVTI_lAHOBCifs84BwXpczhT9O2Y` Done; exact final public
  `main` HEAD and docs-commit SHA recorded there after fast-forward
  publication and readback.
- RAMforge factual handoff comment posted after publication (no RAMforge code
  or pin change); Hub README synchronized via GraphQL and read back; exact
  URLs/readback recorded in issue #13 final comment and campaign final
  response. No force-push or public history rewrite was performed.

**Manual validation: NOT TESTED.**

## 10. Post-publication FC-N23-07 investigation addendum

A focused post-publication investigation on top of published N2.3 (`8fe14e3`,
implementation `9d11a9e`) is recorded in
[`FC_N23_07_INVESTIGATION.md`](FC_N23_07_INVESTIGATION.md). It **resolves
FC-N23-07 as originally scoped** as a latent status-suppression/defensive gap
rather than an active reachable cleanup defect under aligned safe-API
invariants, and records two adjacent source-inspected native exception-safety
defects (`FC-N23-07-A1` in `paged_kv_set_sequence`, `FC-N23-07-A2` in
multi-block `paged_kv_register_blocks`) that remain **unfixed pending separate
implementation authorization**. No source, native patch, manifest, contract,
public API or validation claim in the published N2.3 implementation/evidence is
changed; no runtime/hardware/fault-injection test was run for this follow-up;
**manual validation remains NOT TESTED**.

## 11. Post-publication FC-N23-07 hardening addendum (2026-12-23, local/unpublished)

The §10 investigation record is preserved as historical. A separately
authorized follow-up on branch `campaign/fc-n23-07-hardening` fixed the three
bounded items identified there without changing the N2.3 pin, 14-patch / 30-file
structure or public API/ABI/layout/contract versions:

- native patch 0006 now makes `paged_kv_set_sequence` strongly exception-safe by
  staging replacement refcounts off to the side before non-throwing commit,
  makes multi-block `paged_kv_register_blocks` roll back inserted IDs on every
  failure path, and uses a templated FFI guard so allocation failure returns a
  status instead of escaping before the try block;
- `ContextGpuPagedKv::register_block` preflights all fallible Rust store/registry
  checks before native registration and uses an infallible fail-closed Rust
  commit afterward; the ignored native-unregister cleanup call is removed;
- deterministic native allocation-failure harness test points, CPU workspace
  **548 passed / 0 failed / 78 ignored**, `paged_kv_execution` **11/11**,
  `forge-sys` **13/13**, strict fmt/Clippy/rustdoc and targeted RTX 3050
  hardware suites **13/13** (CUDA 13.5.37; workspace CPU tests under the CUDA
  build also **548/0/78**).

Regenerated manifest SHA-256 is
`5841c2bf3a63a229c48b2f37c2a60bf799a8364c5417dcc688a84df6e5e86bae` (14 patches /
30 changed files; patch 0006 SHA-256
`6d383e1502c07d0a131bf6fb3a702c748b8cd1fb5b228edfa6019f028a4a2563`). Exact
corrections, injected points, untested paths, local commits and publication
state are in [`FC_N23_07_INVESTIGATION.md`](FC_N23_07_INVESTIGATION.md) §7 and
the completion report. Changes remain local/unpublished pending review; public
`main` remains `8fe14e3df04bad9f980c8dba09a14942056d211e`. **Manual validation:
NOT TESTED.**
