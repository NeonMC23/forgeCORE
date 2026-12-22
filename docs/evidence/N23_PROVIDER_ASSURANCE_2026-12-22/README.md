# N2.3 — Post-migration provider assurance and native reliability hardening

**Campaign:** `N2.3-POST-MIGRATION-PROVIDER-ASSURANCE` (forgeCORE-only;
tracking issue [#13](https://github.com/NeonMC23/forgeCORE/issues/13),
Project #6 item `PVTI_lAHOBCifs84BwXpczhT9O2Y`). **Date:** 2026-12-22.
**Baseline:** published N2.2 public `main`
`38ee3ed907a5759ebffd2df887df0c39eaf4b315`. **Manual validation: NOT TESTED.**

> **Post-publication FC-N23-07 hardening addendum (2026-12-23):** the N2.3
> publication, implementation and validation claims below remain historical
> and unchanged. A separately authorized follow-up fixed `FC-N23-07` and its
> adjacent native allocation-failure defects `FC-N23-07-A1/A2` in patch 0006
> and the Rust model registration boundary; see
> [`FC_N23_07_INVESTIGATION.md`](FC_N23_07_INVESTIGATION.md) §7 and the updated
> rows in [`FINDINGS_REGISTER.md`](FINDINGS_REGISTER.md). The changes are local
> and unpublished pending review; public `main` remains `8fe14e3`.

**Successor statement:** the N2.3 implementation commit is
`9d11a9ecf10b9112e28b50b476067fc2f183da63`
(`fix(native): harden paged KV batching and architecture bounds`), followed by
the N2.3 evidence/docs commit on `campaign/n23-provider-assurance`. It is a
fast-forward successor of published N2.2; N2.2 history is preserved untouched.
RAMforge must review this N2.3 successor (native patch 0006 content/manifest
hash and internal Rust bound detection) as part of its N2.2/M1 consumer
adoption review; RAMforge pin `55166f98327187c45be245c7b734e90555ab2192` is
unchanged by this campaign.

## Result summary

- **Risk reconstruction (A):** source-grounded assessment of the N2.2 target
  migration is in [`RISK_ASSESSMENT.md`](RISK_ASSESSMENT.md).
- **Deep audit (B):** prioritized findings `FC-N23-01..11` with
  confirmed-defect / coverage-gap / design / unsupported / untested /
  inconclusive classifications are in
  [`FINDINGS_REGISTER.md`](FINDINGS_REGISTER.md).
- **Targeted fixes and regressions (C):**
  - **FC-N23-01 (P0 confirmed defect, fixed):** native paged multi-stream
    batch grouping selected `split_simple` and could abort at
    `llama_kv_cache::find_slot`'s per-stream assertion. Folded a one-line fix
    into existing patch 0006 (`split_simple` only for `n_stream == 1`;
    multi-stream paged uses target `split_equal`). Added permanent CPU
    regression `multi_sequence_mixed_batch_matches_contiguous` and RTX 3050
    mixed-batch continuation assertions in
    `native_cuda_model_paged_kv_multisequence_cow_and_errors`.
  - **FC-N23-02 (P1 target-specific confirmed defect, fixed):** target
    `deepseek41` inherits DSV4 memory/strict `n_seq_max` asserts; Rust
    detection now matches `"deepseek4"` and `"deepseek41"` through
    `uses_dsv4_memory_class`; unit regression added. No `deepseek41` runtime
    fixture was available/authorized (runtime untested).
  - **FC-N23-03 (P1 target-specific confirmed defect, fixed):** target
    `hy_v4_flash` forces effective unified KV for split requests with
    `n_seq_max > 1`; Rust now caches the effective mode through
    `resolved_kv_unified`; unit regression added. No `hy_v4_flash` runtime
    fixture was available/authorized (runtime untested).
  - **FC-N23-04 (P1 coverage gap, fixed)** and **FC-N23-11 (P3 maintenance):**
    mixed-sequence tests added; manifest folded to **14 patches / 30 files**,
    SHA-256
    `65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c`;
    patch 0006 SHA-256
    `fc2ac23299f223ad20b2daa8056584b054c07d17c3f2d2b144876bd670e09df`.
  - Deferred/recorded items: FC-N23-05 (missing runtime fixtures), FC-N23-06
    (explicit paged table lifecycle design), FC-N23-07 (inconclusive cleanup
    status), FC-N23-08 (untested multi-GPU placement), FC-N23-09 (untested
    manual/real-model/fault/async boundaries), FC-N23-10 (unsupported
    rejections verified).
- **Full validation and diff review (D):** manifest `hash-check`, clean apply,
  `verify-applied`, byte-identical `verify-series` and
  `verify-native-pin.sh` pass; clean CPU build and CUDA 13.5 build pass;
  workspace CPU **547 passed / 0 failed / 78 ignored** under MSRV Rust 1.88.0
  and under the CUDA build; `forge-sys` layout tests **13/13**;
  `paged_kv_execution` **10/10**; RTX 3050 hardware suites **44/44** (staging
  11/11, gpu_foundation_cuda 7/7, CUDA native 26/26 with the new mixed batch
  parity `mixed0_diff=0.000000007`, `mixed1_diff=0.000000007`; Qwen2.5
  model-env test skipped); strict fmt/Clippy/rustdoc pass; docs links and
  fixture checks pass; no public Rust API, C ABI, contract-version or
  externally visible public semantics changed.
- **Publication and Hub coordination (E):** public fast-forward of
  `campaign/n23-provider-assurance` docs commit over N2.2 to `main`; issue #13
  and Project item finalized; RAMforge handoff comment posted; Hub README
  updated and read back. Exact final public HEAD/comment URLs/Hub readback are
  recorded in the issue #13 final comment and campaign final response.

## Evidence map

- [`RISK_ASSESSMENT.md`](RISK_ASSESSMENT.md) — baseline reconstruction,
  target-migration risk surfaces, subsystem judgments and evidence classes.
- [`FINDINGS_REGISTER.md`](FINDINGS_REGISTER.md) — prioritized findings
  register with source evidence, dispositions and residual uncertainty.
- [`FIXES_AND_REGRESSIONS.md`](FIXES_AND_REGRESSIONS.md) — exact native/Rust
  changes, patch fold and regression coverage.
- [`VALIDATION_AND_GIT_STATE.md`](VALIDATION_AND_GIT_STATE.md) — commands,
  results, toolchains, logs, exact Git/publication/coordination state,
  verified-vs-uncertain guarantees and separate authorizations.
- [`FINAL_REPORT.md`](FINAL_REPORT.md) — consolidated final report.
- `logs/` — raw build, test, replay, probe, hardware and check logs.
- `results/native_manifest_summary.json` — machine-readable manifest/change
  inventory.
- [`FC_N23_07_INVESTIGATION.md`](FC_N23_07_INVESTIGATION.md) — post-publication
  focused investigation of FC-N23-07: §§1–6 preserve the original historical
  investigation (latent cleanup-status gap and source-inspected adjacent native
  exception-safety defects `FC-N23-07-A1/A2`); §7 records the separately
  authorized 2026-12-23 hardening, deterministic allocation-failure harness,
  CPU/CUDA regression and final fixed disposition. Published N2.3
  implementation/validation claims are preserved.

**Manual validation: NOT TESTED.** No real-model or NemoChonk artifact was
accessed, loaded or run; no inference or manual execution was performed by
this campaign.
