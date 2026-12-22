# N2.2 — Native baseline advancement and patch reconciliation implementation

**Campaign:** `N2.2-NATIVE-BASELINE-ADVANCEMENT-IMPLEMENTATION` (forgeCORE-only;
tracking issue [#12](https://github.com/NeonMC23/forgeCORE/issues/12), Project
#6 item `PVTI_lAHOBCifs84BwXpczhT57vg`). **Date:** 2026-12-22. **Manual
validation: NOT TESTED.**

**Implemented target:** upstream llama.cpp/ggml **`517de4be6d22b2a9d6612a384d8d4520ba519cd5`**
(tag **`b13531`**), migrated from the previous pinned `v0.5.0`
`7fe450e19305b828c199d602c23a8337aaa1f03b`. All 14 patches were semantically
re-authored and apply cleanly in manifest order to the exact target (**14
patches / 30 changed files**). No pin/target advancement beyond `b13531`
occurred. No RAMforge/Studio edits, RAMforge pin change (`55166f98...`
unchanged), NemoChonk artifact access/load, inference, async-pipeline
implementation or unrelated public API/ABI change occurred.

**Scope boundary:** this campaign advances the native baseline, raw
`forge-sys` mirrors/probe, patch series, tests and migration documentation. It
does not authorize RAMforge pin adoption, N3 execution, model-artifact access,
or manual validation; those remain separate.

## 1. Result summary by gate

| Gate | Result | Evidence |
|---|---|---|
| **G0 — authorization/baseline preservation** | Isolated workspace `/var/tmp/forge-n22`; original `/var/tmp/forge-native`, prior `/tmp/opencode/forgeCORE-*` worktrees and RAMforge local tree preserved untouched; no NemoChonk artifact access. | `logs/baseline_preservation.log`, `logs/target_revision.log` |
| **G1 — exact target + clean build** | Target HEAD `517de4be6d22b2a9d6612a384d8d4520ba519cd5`, exact tag `b13531`; clean unpatched target CPU configure/build passes (CMake 4.5.1, GCC 16.2.1). | `logs/target_revision.log`, `logs/cpu_build_unpatched_g0.log` |
| **G2 — headers/raw ABI/`forge-sys`** | Target headers + adapted patches compile; `forge-sys` build-script symbol scan/C ABI probe/assertions pass; raw mirrors updated for `llama_context_params` (184 bytes incl. appended `paged_kv@176`) and `ggml_backend_dev_caps` (6 bytes, `fast_async_host_input@5`); layout tests **13/13**. Public `forge-core` API/contracts unchanged. | `ABI_FORGE_SYS_AND_PROVIDER_COMPATIBILITY.md`, `logs/forge_sys_lib_test.log`, `logs/cpu_build_patched.log` |
| **G3 — CPU patch series + regression** | Manifest patch hashes, clean apply, clean-byte replay and applied-file hashes verified (14/30); clean patched CPU build passes; full workspace CPU tests **544 passed / 0 failed / 78 ignored** across 69 test binaries. | `PATCH_RECONCILIATION_MATRIX.md`, `logs/hash_check.log`, `logs/native_apply.log`, `logs/verify_series.log`, `logs/verify_native_pin.log`, `logs/cpu_build_patched.log`, `logs/workspace_cpu_tests.log` |
| **G4 — CUDA patch group + build/hardware** | Clean CUDA 13.5 configure/build succeeds (`86-real`, CUDA FA/graphs on); RTX 3050 hardware suites **44/44 passed** (staging 11, GPU foundation 7, CUDA native 26 incl. 5 applicable paged-KV tests; Qwen2.5 model-env test skipped). | `logs/cuda_build.log`, `logs/hw_*.log` |
| **G5 — final manifest/docs/coordination/publication** | Manifest/pin/docs/fixture checks pass; candidate committed and published by fast-forward to public `main`; exact published HEAD/readback recorded in Hub/final report comment. | `logs/check_docs.log`, `logs/check_fixtures.log`, `logs/verify_native_pin.log` |

## 2. What changed

- **Pin and setup/CI metadata:** `patches/native-manifest.json` upstream block
  (`tag b13531`, commit `517de4be6...`), `scripts/setup-native.sh`,
  `scripts/setup-native-cuda.sh`, CI native-cache keys, and current-state doc
  pin references. Exact target commit/tag verified by `verify-native-pin.sh`.
- **Native series:** all 14 patch files regenerated against target; manifest
  SHA-256/file lists/`applied_state` updated (30 changed files, 29→30 net:
  target split CUDA paths `common-context.cuh`, `fusion.cu`, `mm.cu`, `mm.cuh`
  added; removed target `iqp.cpp` and replaced old `ops.cpp`/`common.cuh`
  hunks). See [`PATCH_RECONCILIATION_MATRIX.md`](PATCH_RECONCILIATION_MATRIX.md).
- **Raw `forge-sys` ABI:** updated `llama_context_params` (removed
  `defrag_thold`; inserted `moe_cache_size`/`moe_cache_cpu_share`; appended
  `paged_kv`), `ggml_backend_dev_caps` (`fast_async_host_input`), build-probe
  specs and layout tests. No public `forge-core` API/contract version change.
- **Internal Rust paged-KV bridge:** target sequence-state serialization adds
  `n_rot_k`/`n_rot_v` widths; internal capacity/parser/writer updated for the
  target format and non-zero widths explicitly rejected for unquantized
  F32/F16/BF16 paged layouts. No public Rust signature change.
- **Tests:** no committed test expectations were weakened; both failing
  target-driven test paths were root-caused and fixed: (1) target serialized
  state format `n_rot_k`/`n_rot_v` in internal paged-KV bridge; (2) target
  model-specific `create_memory` override bypassed base paged-KV architecture
  rejection (fixed by context-construction guard in adapted patch 0006).
- **Documentation:** updated `README.md`, `docs/NATIVE.md`,
  `docs/PROJECT_STATE.md`, `docs/API_COMPATIBILITY.md`, `CHANGELOG.md`,
  `docs/NATIVE_BACKEND_MAINTENANCE.md`, `docs/VERIFICATION.md`,
  `docs/PIVOT.md`, `docs/LICENSING.md`, `docs/README.md`, roadmap and this
  dated evidence set.

## 3. Evidence map

- [`PATCH_RECONCILIATION_MATRIX.md`](PATCH_RECONCILIATION_MATRIX.md) — every
  patch's disposition, final SHA-256, files and changed-file hash inventory;
  retired/replaced hunks.
- [`ABI_FORGE_SYS_AND_PROVIDER_COMPATIBILITY.md`](ABI_FORGE_SYS_AND_PROVIDER_COMPATIBILITY.md)
  — target raw ABI drift, applied mirror/probe changes, public API verdict and
  target KV-state format adaptation.
- [`VALIDATION_AND_GIT_STATE.md`](VALIDATION_AND_GIT_STATE.md) — exact
  toolchain, commands/results, artifact hashes, git/publication state,
  preserved/changed/uncertain guarantees, blockers and adoption readiness.
- [`FINAL_REPORT.md`](FINAL_REPORT.md) — consolidated final report including
  exact revisions, manifest/patch hashes, gate results, limitations and
  Hub/RAMforge handoff state.
- `logs/` — raw command/build/test logs copied from the campaign workspace;
  `results/native_manifest_summary.json` — machine-readable manifest summary.

**Manual validation: NOT TESTED.** No real model artifact was accessed or
loaded; no inference was executed by this campaign; hardware tests (where
listed below) exercise deterministic tiny fixtures only.
