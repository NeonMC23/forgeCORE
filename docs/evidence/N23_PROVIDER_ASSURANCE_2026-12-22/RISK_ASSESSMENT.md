# N2.3 — Post-migration provider risk assessment

**Campaign:** `N2.3-POST-MIGRATION-PROVIDER-ASSURANCE` (forgeCORE-only).
**Date:** 2026-12-22. **Manual validation: NOT TESTED.**

## 1. Baseline reconstruction

- **Published N2.2 baseline:** forgeCORE public `main`
  `38ee3ed907a5759ebffd2df887df0c39eaf4b315`; implementation commit
  `8e2667b0ac850a5c2d674b44b8b4dd91690ffe19`; docs commit
  `docs(audit): record N2.2 native baseline advancement evidence`.
- **Upstream pin:** llama.cpp/ggml `517de4be6d22b2a9d6612a384d8d4520ba519cd5`
  (exact tag `b13531`), migrated from `v0.5.0`
  `7fe450e19305b828c199d602c23a8337aaa1f03b`.
- **N2.2 manifest before N2.3:** 14 ordered patches / 30 changed files,
  SHA-256 `1abc783c7dfba7862d8dc356a641db5178ff5a67dda4e53b03bad0d85fca7e15`.
- **N2.2 verified scope:** clean apply/replay/hash verification; clean CPU and
  CUDA builds; workspace CPU 544 passed / 0 failed / 78 ignored; RTX 3050
  hardware suites 44/44; raw `forge-sys` layout tests 13/13; public
  `forge-core` API/contracts unchanged.
- **N2.3 scope boundary:** find and fix consequential provider defects in
  forgeCORE and its tracked native patch series while preserving the public
  Rust API, C ABI symbols, contract versions and externally visible semantics;
  publish evidence and coordinate Hub status. No RAMforge/Studio edits, no
  RAMforge pin change, no real-model/NemoChonk artifact access/load, no
  inference/manual validation, no async-pipeline implementation and no N3
  authorization.

## 2. What changed in N2.2 that creates residual provider risk

N2.2 was a large source migration (target `b13531` is thousands of commits
ahead of `v0.5.0`). The highest-risk surfaces are therefore not the long-lived
public Rust wrappers but the target-adapted internal glue:

1. **Model-specific memory classes and architecture dispatch.** Target model
   classes override `create_memory` (`src/models/deepseek4.cpp`,
   `src/models/hy-v4-flash.cpp`, and others). Target also adds
   `LLM_ARCH_DEEPSEEK41`, which inherits `llama_model_deepseek4`, and forces
   unified KV for `LLM_ARCH_HY_V4_FLASH` when requested split with
   `n_seq_max > 1` (`src/llama-context.cpp:408-411`).
2. **Native KV-cache batching and paged execution.** Target changed batch
   splitting/transaction logic around `llama_kv_cache::init_batch`, while
   N2.2 adapted the opt-in paged-KV path onto that code
   (`src/llama-kv-cache.cpp:932`).
3. **Split CUDA tree and target KV state serialization.** Non-owning external
   buffers, external experts, paged-KV CUDA attention, async event interop and
   metadata stream ordering live on target split files (`ggml-cuda.cu`,
   `common-context.cuh`, `fusion.cu`, `mm.cu`, `mm.cuh`); target's
   `state_write_data` adds `n_rot_k`/`n_rot_v` widths handled by the internal
   Rust bridge.
4. **Target-only architectures/features.** `deepseek41`, `hy_v4_flash` and
   other target additions have no committed deterministic fixture. The
   verified fixture set remains `tiny-llama`, `tiny-qwen2moe`, `tiny-dsv4`,
   tokenizer fixtures and structural fixtures.

## 3. Source-grounded risk register (pre-fix assessment)

| Risk | Subsystem | Why it is consequential | N2.2 evidence | N2.3 audit result |
|---|---|---|---|---|
| R1 (High) | Paged-KV CPU/CUDA multi-sequence batching | Wrong splitter selection can reach native assertions or mix sequence state; affects both CPU and CUDA model-level paged-KV because both use `llama_kv_cache::init_batch` | Only single-sequence and per-sequence-separate-batch tests were committed | **Confirmed defect FC-N23-01; fixed; CPU and CUDA hardware regressions added** |
| R2 (High) | Rust architecture detection vs native DSV4 memory | `deepseek41` has `llama_kv_cache_dsv4`'s strict per-sequence `n_seq_max` asserts even when unified; missing detection can let out-of-range sequence ids reach native aborts or skip copy-bridge rejection | `deepseek4` detection existed; no `deepseek41` branch or fixture | **Confirmed target-specific defect FC-N23-02; fixed by helper; runtime fixture remains untested** |
| R3 (Medium) | Rust cached `kv_unified` vs native effective mode | `hy_v4_flash` silently resolves split request to unified when `n_seq_max > 1`; using requested mode yields wrong sequence-id limits and false rejections | Cached requested `options.kv_unified` only | **Confirmed target-specific defect FC-N23-03; fixed by helper; runtime fixture remains untested** |
| R4 (Medium) | Paged sequence-table lifecycle on truncation | `Memory::remove_range` updates cells but paged table/block refs persist until explicit table update/removal; a stale table could block unregister or misreport active sequences if callers assume auto-cleanup | Truncation test rebinds generation explicitly; `paged_cleanup_sequence_if_empty` exists but is unused | **Design/contract clarification FC-N23-06; no code change; explicit API lifecycle documented** |
| R5 (Medium) | CUDA model-level paged block rollback | If Rust registry rejects after native registration, ignored native unregister failure could leave native/Rust state divergent | Code ignores cleanup status; no failing path observed | **Inconclusive/low-risk design note FC-N23-07; deferred** |
| R6 (Medium) | Multi-device CUDA paged-KV placement | Model-level GPU paged-KV open checks CUDA-offloaded model/layout, not that runtime device matches model placement; multi-GPU not available | Only single RTX 3050 validated | **Untested/design risk FC-N23-08; deferred** |
| R7 (High uncertainty) | Target-only architecture/feature behavior | No local real models or NemoChonk artifacts; target `deepseek41`/`hy_v4_flash` and other new classes are not fixture-executed | N2.2 explicitly recorded target-only/real-model gaps | **Coverage/test limitation FC-N23-05; helper tests only; runtime NOT TESTED** |
| R8 (Medium) | Unsupported paged/copy-bridge configurations | Silent fallback or missing rejection would be a safety defect | Explicit rejection tests and context-construction guard already present | **Unsupported-by-design checks FC-N23-10; no regression found** |
| R9 (Low) | Manifest/patch reproducibility after folding a fix into patch 0006 | Folding a native fix changes patch/application hashes and context blob ids in later patches; stale hashes would break clean replay | N2.2 verified manifest `1abc783c...`; N2.3 regenerates series | **Confirmed maintenance action FC-N23-11; manifest/replay re-verified** |
| R10 (Medium) | Real-model, manual, fault-injection and async overlap guarantees | Fixtures and single-GPU contract tests do not prove real-model/manual behavior, cancellation, device loss or overlapping pipelines | N2.2 boundaries and 44/44 hardware suites | **Untested boundary FC-N23-09; unchanged, manual validation NOT TESTED** |

## 4. Subsystem risk judgments

- **CPU paged-KV execution (R1, R4, R8):** deterministic fixture coverage is
  strong for formats, block boundaries, COW, lifecycle and failure recovery,
  but the multi-sequence-in-one-batch path was a real coverage hole and
  exposed a native abort. After FC-N23-01, the same family of contexts is
  covered with split and unified caches, unequal sequence lengths, interleaved
  batch order and incremental continuation. Unsupported formats/architectures
  continue to reject explicitly; real-model parity remains untested.
- **Architecture/sequence policy (R2, R3, R7):** the N2.2 migration added
  target architectures whose Rust-side `general.architecture` special cases
  were incomplete. FC-N23-02 and FC-N23-03 align the Rust bounds with target
  source. Because no `deepseek41` or `hy_v4_flash` fixture is committed or
  authorized, runtime behavior of those two architecture names remains
  **untested** beyond pure helper tests and source inspection.
- **CUDA contract surfaces (R1, R5, R6, R10):** N2.2 already exercised staging,
  GPU foundation, native backend, dense/expert streaming, async/deferred
  release and model-level paged-KV on RTX 3050. N2.3 adds a mixed-sequence
  batch case to the existing model-level CUDA paged-KV hardware test, validating
  the shared native splitter fix on hardware. Multi-device placement and
  uncommon rollback paths remain unvalidated; no GPU fault injection/live
  cancellation is claimed.
- **ABI/API compatibility (R9):** N2.3 does not add or change any public Rust
  item, C declaration, contract constant or structure layout. Native patch
  0006 changes by one line; patches 0007/0008/0011 only update the git blob
  index line for the changed `llama-kv-cache.cpp`, and the manifest hashes are
  recomputed and replay-verified. Public consumer risk is confined to native
  behavior improvements.

## 5. Evidence classes used in the findings register

- **Confirmed defect** — source/behavior evidence establishes a wrong or
  unsafe provider behavior; reproduced where tests/fixtures permit.
- **Coverage gap** — required or consequential behavior had no committed
  regression proof; fixed by adding tests or left recorded as missing.
- **Design** — behavior is intentional and documented, or a code-shape/cleanup
  concern without a reproduced failure; no behavioral change unless justified.
- **Unsupported** — explicitly rejected configuration; verified rejection, not
  a defect.
- **Untested** — behavior cannot be established with available authorized
  fixtures/hardware; must not be described as verified.
- **Inconclusive** — source inspection identifies a possible edge risk but no
  reproduction or decisive test is available; deferred rather than guessed.
