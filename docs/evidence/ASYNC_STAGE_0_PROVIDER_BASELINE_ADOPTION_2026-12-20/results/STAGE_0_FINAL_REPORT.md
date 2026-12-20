# Stage 0 final report — ASYNC-STAGE-0-PROVIDER-BASELINE-ADOPTION

**Campaign:** `ASYNC-STAGE-0-PROVIDER-BASELINE-ADOPTION` (forgeCORE-only audit).
**Date:** 2026-12-20.
**Status:** complete (audit/docs/coordination only).
**Manual validation:** **NOT TESTED**.

## 1. Executive summary and verdict

forgeCORE Stage 0 audited the public provider baseline, RAMforge-consumed pin,
native manifest/patch reproducibility, lifecycle/contract/ABI behavior and fresh
validation evidence, then produced a handoff for RAMforge's separate pin-adoption
and native-rebuild milestone.

**Final provider-baseline adoption readiness verdict: GO WITH PREREQUISITES.**

- The audited public baseline (`ed24ac250cd00f53f247d509a7d7db045a3e1074` docs HEAD;
  `635cc40de1f7661694439f9933b3e6122aa7c35c` code baseline) is internally consistent
  and reproducible. Native manifest integrity, isolated 14-patch/29-file clean
  replay including patch 0014, fresh isolated CPU/CUDA native builds, workspace CPU
  tests and RTX 3050 CUDA suites passed for the documented scope.
- **RAMforge adoption is not complete and was not performed by this audit.** The pin
  remains `55166f98327187c45be245c7b734e90555ab2192` (13 patches / 29 files, no
  patch 0014); adoption remains a separate RAMforge-owned milestone with explicit
  prerequisites (exact pin commit, full 14-patch native rebuild/relink, additive
  `fstage_buffer_drop` ABI symbol, RAMforge regressions/hardware validation, guards
  for excluded paged-KV paths, no mixed 13/14 tree).
- **Default capability verdicts are unchanged:** bounded asynchronous architecture
  design **GO WITH PREREQUISITES**; async contract implementation **NO-GO**;
  pipeline implementation **NO-GO**; real SSD→RAM→VRAM overlap **NO-GO**; production
  readiness **NO-GO**. Audit success or baseline adoption does not authorize
  implementation.
- Open findings `FC-ASYNC-F01..F10` and blockers B1/B2/B3/COW/sequence limits remain
  open; hardware fault injection/device-loss/cancellation/quarantine recovery and
  manual validation remain untested.

## 2. Audit results by area

### 2.1 Repository and revision audit

- forgeCORE public `main` HEAD: `ed24ac250cd00f53f247d509a7d7db045a3e1074` (tree
  `11c5e9b1d3fd2150a2d74b17188e72169f11a4b8`).
- Code/contract baseline: `635cc40de1f7661694439f9933b3e6122aa7c35c` (tree
  `64494bc057ffc7ce4467f57589619910d2ad0e08`); `635cc40..ed24ac2` is docs-only.
- Pre-stabilization baseline / RAMforge pin: `55166f98...`; RAMforge public `main`
  `1305190395c230cf9a2afc51ffff2f4dee28d184` at campaign start, later observed
  read-only at `0b9f38fcc17650a8a9b9d44a089d71708917f921` after independent RAMforge
  N0 metadata-only research; neither was modified by this audit.
- Native upstream pin unchanged: `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`.
- No public Rust API, crate version (`0.1.0`), MSRV (`1.88`), dependency/lockfile or
  contract-version (`1`) change; additive C ABI symbol `fstage_buffer_drop` requires
  native rebuild/relink. See [`REPOSITORY_AND_REVISION_AUDIT.md`](../REPOSITORY_AND_REVISION_AUDIT.md)
  and [`CONTRACT_COMPATIBILITY_AUDIT.md`](../CONTRACT_COMPATIBILITY_AUDIT.md).

### 2.2 Native manifest and clean replay

- Manifest schema 1; upstream `v0.5.0` `7fe450e...`; 14 ordered unique patches
  (`0001`–`0014`), 14 unique paths, no duplicate/missing/undeclared patch files;
  independent SHA-256 and declared file lists match 14/14; union of patch files
  equals the 29 `applied_state.changed_files`.
- Patch 0014 (`patches/0014-paged-kv-metadata-stream-ordering.patch`, SHA-256
  `dc5fe2f0...`) changes only `ggml/src/ggml-cuda/ggml-cuda.cu` to stream-order
  paged-KV metadata allocation/copy/free on `ctx.stream()`; absent at RAMforge pin
  `55166f9` (13 patches / 29 files).
- Isolated clean replay in `/var/tmp/forge-toolchain/stage0-audit-2026-12-20`:
  fresh pinned clone (`v0.5.0`, `7fe450e...`), 14 patches applied in order, 29 files
  hash-verified, `verify-applied`/`verify-series`/`verify-native-pin.sh` pass; fresh
  CPU and CUDA builds succeeded (`CPU_BUILD_OK`/`CUDA_BUILD_OK`); workspace CPU tests
  (544/0/78) and all RTX 3050 CUDA suites (44/0) were also rerun successfully
  against the isolated clean CPU/CUDA builds. See
  [`NATIVE_MANIFEST_AUDIT.md`](../NATIVE_MANIFEST_AUDIT.md).

### 2.3 Provider lifecycle, findings and blockers

- Existing R12–R15 identity/generation/stale checks, leases/retention/deferred
  release/completion-gated destruction, H2D/D2H/D2D stream/event ordering, timeouts
  and fail-closed quarantine behavior are implemented and validated for documented
  normal paths; source audit and test mapping are in
  [`PROVIDER_LIFECYCLE_AUDIT.md`](../PROVIDER_LIFECYCLE_AUDIT.md).
- `FC-ASYNC-F01..F10` all remain open: borrowed host async lifetime (`F01`), job/
  context epoch identity (`F02`), cancellation request/completion semantics (`F03`),
  submission/enqueue-time counters vs completion-time accounting (`F04`), unbounded
  native operation history (`F05`), current shutdown auto-drain without job-aware
  `Busy` refusal (`F06`), context CUDA event ownership validation (`F07`), paged-KV/
  memory/group limits (`F08`), no hardware fault-injection/device-loss evidence
  (`F09`), legacy staging raw external-pointer/single-in-flight boundary (`F10`).
- `B1` populated model-level GPU paged-KV fork is **UNSUPPORTED/BLOCKED** (only
  empty-sequence model fork validated; RAMforge `Memory::copy_seq` workaround is
  outside provider guarantee); `B2` generic `Context::memory()` surgery during active
  GPU paged-KV is **OPEN/BLOCKED** (no mirror sync or guard); `B3` native single-call
  group atomicity is **OPEN/PARTIAL** (safe single-owner rollback hardened; no
  native atomic op); `D08` COW spare-byte rollback/model sequence replacement is
  **PARTIAL/OPEN**. Exclusion from initial pipeline scope does not resolve them.
  See [`RISKS_AND_BLOCKERS.md`](../RISKS_AND_BLOCKERS.md).

### 2.4 Validation performed (campaign-run)

- Docs links, fixtures (28 structural + 5 model fixtures), `cargo fmt --all -- --check`,
  strict Clippy, native hash/applied/series/pin verification, isolated clean replay
  and fresh isolated CPU native build all passed.
- Workspace CPU tests: **544 passed, 0 failed, 78 ignored** (69 test-binary
  summaries; one raw summary line was interleaved with stdout and reconciled to the
  historical count), both on the verified toolchain tree and on the isolated clean
  CPU build. Focused CPU/contract suites passed: `public_api_contract` 6/6,
  `gpu_foundation` 4/4, `cuda_async_cpu_contract` 3/3,
  `gpu_paged_kv_cpu_contract` 3/3, `native_streaming_cpu_contract` 2/2,
  `gpu_backend_integration` 3/3.
- RTX 3050 CUDA suites: staging 11/11, `gpu_foundation_cuda` 7/7, `cuda_async_real`
  3/3, `cuda_deferred_release_real` 2/2, `cuda_dense_streaming_real` 2/2,
  `cuda_expert_streaming_real` 5/5, `cuda_expert_demand_streaming_real` 5/5,
  `cuda_paged_kv_ownership_real` 3/3, `cuda_paged_kv_real` 5/5 applicable (1 local
  Qwen2.5 model-env test filtered/skipped: no model path supplied),
  `gpu_backend_cuda_real` 1/1 — **44 passed, 0 failed**, reproduced identically
  against the isolated clean CUDA build.
- Ignored/skipped/untested categories and logs are itemized in
  [`VALIDATION_MATRIX.md`](../VALIDATION_MATRIX.md) and `logs/`. Historical
  stabilization/design evidence is labeled separately and not presented as
  campaign-run results.
- Untested: hardware fault injection, GPU reset/device loss, fatal CUDA error
  injection, live in-flight CUDA cancellation, quarantine recovery/same-process
  recovery, populated model fork, generic `Memory` surgery with active paged-KV,
  native single-call group atomicity, COW byte rollback/sequence replacement, async
  contract/pipeline/overlap, production readiness, manual validation (**NOT TESTED**).

### 2.5 RAMforge adoption handoff

[`RAMFORGE_ADOPTION_HANDOFF.md`](../RAMFORGE_ADOPTION_HANDOFF.md) provides the
allowed-class adoption readiness matrix and exact owners/actions/evidence/exit
criteria:

- **RAMforge engineering conversation:** authorize the separate pin-adoption/
  native-rebuild milestone and exact target commit (`ed24ac2` or `635cc40`).
- **RAMforge build/toolchain owner:** rebuild CPU/CUDA native libraries from
  `v0.5.0` + all 14 patches/29 files (no mixed 13/14 tree); verify manifest/replay
  and additive `fstage_buffer_drop` symbol.
- **RAMforge runtime/dependency owner:** update `Cargo.toml`/`Cargo.lock`, relink
  crates, verify ABI/public contract tests.
- **RAMforge validation owner:** rerun workspace CPU + focused contract + RTX 3050
  CUDA suites and record logs/ignored/skipped tests.
- **RAMforge adapter/policy owner:** guard/disable excluded B1/B2/B3/D08/XR-02 paths;
  do not treat adoption as async implementation authorization.
- **Future provider prerequisites (separate campaigns):** resolve/bound F01–F10,
  implement/decide job-aware shutdown refusal, completion-time accounting/bounded
  history, B2 guard, populated-fork/native-atomicity/COW contracts if scope expands,
  and hardware fault-injection/device-loss/cancellation validation.
- **Exit criteria:** exact pin/lock, clean 14-patch replay, CPU/CUDA builds,
  workspace/hardware regressions, ABI/relink verification, excluded-path guards, and
  adoption report recorded by RAMforge; async contract/pipeline/overlap/production
  remain **NO-GO**, manual validation **NOT TESTED**.

## 3. Scope, commits, coordination and preserved state

- **Scope:** docs/evidence and coordination only. No `crates/`, `patches/`,
  `scripts/`, `Cargo.toml`/`Cargo.lock`, build config, tests/fixtures or native
  source changed; no RAMforge/Studio/root/llama.cpp source changed; no model path
  accessed; no NemoChonk compatibility or SSD→RAM→VRAM pipeline claim.
- **Campaign worktree/branch:** `/tmp/opencode/forgeCORE-stage0-provider-adoption`
  on `campaign/async-stage-0-provider-baseline-adoption`, started clean at `ed24ac2`.
- **Deliverables:** nine required documents under
  `docs/evidence/ASYNC_STAGE_0_PROVIDER_BASELINE_ADOPTION_2026-12-20/` plus validation
  logs; central docs updated only where needed (`docs/README.md`,
  `docs/ASYNC_PIPELINE_READINESS.md`, `docs/PROVIDER_COMPATIBILITY_DECISION.md`).
- **Public commit:** docs-only coherent commit(s) fast-forward from `ed24ac2`;
  exact final HEAD recorded in Hub/issue #7 final report and readback. No force push
  or history rewrite.
- **Hub/issue records:** forgeCORE issue #7
  https://github.com/NeonMC23/forgeCORE/issues/7 and Project #6 item
  `PVTI_lAHOBCifs84BwXpczhTNQOI` (Status In Progress during work, set Done/closed
  after final report; Repository Scope forgeCORE, Workstream Architecture, Priority
  High, Work Type Audit, Owner forgeCORE, Roadmap Milestone
  `ASYNC-STAGE-0-PROVIDER-BASELINE-ADOPTION`). No shared Stage 0 parent/child item
  existed at campaign start (design parent `PVTI_lAHOBCifs84BwXpczhTEUfs` remains Done
  for the prior design campaign only); RAMforge N0 issue #17/item
  `PVTI_lAHOBCifs84BwXpczhTNOhE` is distinct and was not touched. Hub README updated
  with Stage 0 status/handoff/journal and final readback recorded in the Hub/issue
  #7 comment.
- **Preserved state:** original local forgeCORE `main`
  `33765e3244c8e33b4dc66cebc79a583768666c19` with dirty
  `docs/roadmap/R13_R17_NATIVE_EXECUTION_ROADMAP.md` untouched; all prior worktrees/
  branches preserved; existing native toolchain tree
  `/var/tmp/forge-toolchain/native-r1211` untouched by builds/tests; RAMforge pin
  `55166f9` unchanged; no RAMforge issues/Project fields modified.

## 4. Final verdict

- **Provider baseline adoption readiness:** **GO WITH PREREQUISITES** (for
  RAMforge's separate pin-adoption/native-rebuild milestone; adoption not complete).
- **Bounded asynchronous architecture design:** **GO WITH PREREQUISITES** (unchanged).
- **Async contract implementation:** **NO-GO** (unchanged).
- **Pipeline implementation:** **NO-GO** (unchanged).
- **Real SSD→RAM→VRAM overlap:** **NO-GO** (unchanged).
- **Production readiness:** **NO-GO** (unchanged).
- **Manual validation:** **NOT TESTED**.
