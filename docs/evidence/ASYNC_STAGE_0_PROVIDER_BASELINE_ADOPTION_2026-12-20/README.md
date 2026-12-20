# ASYNC-STAGE-0-PROVIDER-BASELINE-ADOPTION — evidence record (2026-12-20)

**Campaign:** `ASYNC-STAGE-0-PROVIDER-BASELINE-ADOPTION` (forgeCORE-only audit).
**Date:** 2026-12-20.
**Scope:** read-only provider baseline, native manifest/replay, lifecycle/contract/ABI
audit and fresh validation in an isolated build tree; documentation and coordination
only. No async job, scheduler or pipeline code was added; no forgeCORE source,
public API/ABI, contract version, dependency pin or native patch was changed; no
RAMforge, Studio, root or llama.cpp source was modified; no model path was accessed.
**Manual validation:** **NOT TESTED**.

## Status and verdict

- **Stage 0 audit status:** complete.
- **Provider baseline adoption readiness verdict:** **GO WITH PREREQUISITES** — the
  audited public baseline (`ed24ac2` docs HEAD / `635cc40` code baseline) is
  internally consistent, reproducible and validated on CPU and RTX 3050 CUDA for the
  documented test scope. **RAMforge adoption is not complete and was not performed
  here**; it remains a separate RAMforge-owned pin-adoption and native-rebuild
  milestone.
- **Default capability verdicts (unchanged):** bounded asynchronous architecture
  design **GO WITH PREREQUISITES**; async contract implementation **NO-GO**;
  pipeline implementation **NO-GO**; real SSD→RAM→VRAM overlap **NO-GO**; production
  readiness **NO-GO**. Adoption or audit success does not authorize implementation.
- **Prerequisites:** see [`RAMFORGE_ADOPTION_HANDOFF.md`](RAMFORGE_ADOPTION_HANDOFF.md)
  and [`RISKS_AND_BLOCKERS.md`](RISKS_AND_BLOCKERS.md): separate authorized
  RAMforge pin adoption and native rebuild (14 patches / 29 files, no mixed 13/14
  tree), ABI rebuild/relink for the additive `fstage_buffer_drop` symbol, full CPU
  and hardware regression on the adopted pin, guards for excluded paged-KV paths,
  and explicit resolution or continued exclusion of `FC-ASYNC-F01..F10`,
  `B1/B2/B3`, `D08`/`XR-02` before any async contract/pipeline work.

## Audited identities

| Item | Observed value |
|---|---|
| forgeCORE public `main` HEAD | `ed24ac250cd00f53f247d509a7d7db045a3e1074` (tree `11c5e9b1d3fd2150a2d74b17188e72169f11a4b8`) |
| forgeCORE code/contract baseline | `635cc40de1f7661694439f9933b3e6122aa7c35c` (tree `64494bc057ffc7ce4467f57589619910d2ad0e08`); `635cc40..ed24ac2` is docs-only |
| Pre-stabilization contract baseline | `55166f98327187c45be245c7b734e90555ab2192` (tree `b553a9d2b781b3328baf583a88a68d48a0f099df`) |
| RAMforge public `main` / consumed pin | `1305190395c230cf9a2afc51ffff2f4dee28d184` / `55166f98327187c45be245c7b734e90555ab2192` (read-only; unchanged) |
| Native upstream pin | `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` (unchanged) |
| Native series at public HEAD | **14 patches / 29 changed files** (0001–0014, including `0014-paged-kv-metadata-stream-ordering.patch`) |
| Native series at RAMforge pin | **13 patches / 29 changed files** (0001–0013; patch 0014 absent) |
| Crate versions / MSRV | `forge-core`, `forge-staging`, `forge-sys` all `0.1.0`; edition 2021; MSRV Rust 1.88 |
| Contract versions | All public/native contract constants remain `1` (no version bump) |
| ABI delta | Existing Rust public API and C struct layouts unchanged; additive C symbol `fstage_buffer_drop` in `forge-staging` native library (`staging.h`); `forge-sys` and `gpu_runtime.h` unchanged |
| Clean replay / build tree | `/var/tmp/forge-toolchain/stage0-audit-2026-12-20` (isolated from `/var/tmp/forge-toolchain/native-r1211`) |
| Hardware / toolchain | NVIDIA GeForce RTX 3050 Laptop GPU, driver `620.85.02`, 4096 MiB, compute capability 8.6; CUDA 13.5 / `V13.5.37`; CMake 4.5.1; GCC/G++ 16.2.1; rustc/cargo 1.100.1 |

## Deliverables

| Document | Content |
|---|---|
| [`REPOSITORY_AND_REVISION_AUDIT.md`](REPOSITORY_AND_REVISION_AUDIT.md) | Public HEAD vs code baseline vs RAMforge pin; commit/diff audit; crate/API/ABI/contract identities; worktree/branch preservation |
| [`NATIVE_MANIFEST_AUDIT.md`](NATIVE_MANIFEST_AUDIT.md) | Manifest schema, 14-patch ordering/hashes/file lists/duplicates/undeclared patches, patch 0014, isolated clean replay and fresh CPU/CUDA native builds |
| [`PROVIDER_LIFECYCLE_AUDIT.md`](PROVIDER_LIFECYCLE_AUDIT.md) | Allocation identity/generations/ABA, leases/retention/deferred release, H2D/D2H/D2D/event/fence/timeout/failure, pinned-host and legacy staging, quarantine/cancellation, shutdown/drain, `F01`–`F10`, `B1`/`B2`/`B3`/COW/sequence limits |
| [`CONTRACT_COMPATIBILITY_AUDIT.md`](CONTRACT_COMPATIBILITY_AUDIT.md) | API/ABI/contract-version compatibility between `55166f9` and `ed24ac2`/`635cc40`; additive C ABI symbol; build-time ABI probe; adoption implications |
| [`VALIDATION_MATRIX.md`](VALIDATION_MATRIX.md) | Campaign-run validation results vs historical evidence; evidence classes; ignored/skipped/untested gaps |
| [`RAMFORGE_ADOPTION_HANDOFF.md`](RAMFORGE_ADOPTION_HANDOFF.md) | Adoption readiness matrix, exact RAMforge-owned actions/evidence/exit criteria, separation from forgeCORE provider audit, handoff boundary |
| [`RISKS_AND_BLOCKERS.md`](RISKS_AND_BLOCKERS.md) | Open provider findings/blockers, non-claims, risks and owners |
| [`results/STAGE_0_FINAL_REPORT.md`](results/STAGE_0_FINAL_REPORT.md) | Final report, verdict, commits, validation summary, Hub/issue coordination and preserved state |

Validation logs are under [`logs/`](logs/). Historical evidence under
`docs/evidence/` is referenced only as historical and is not presented as
campaign-run validation.

## Validation summary (campaign-run)

- Documentation links (522 relative links in 93 files, 0 missing), fixtures
  (28 structural + 5 model fixtures), `cargo fmt --all -- --check`, strict Clippy,
  native hash/applied/series verification, and isolated clean replay passed.
- Fresh CPU and CUDA native builds from the clean 14-patch replay succeeded in the
  isolated audit tree (details and logs in
  [`NATIVE_MANIFEST_AUDIT.md`](NATIVE_MANIFEST_AUDIT.md)).
- Workspace CPU tests passed **544 passed / 0 failed / 78 ignored** on both the
  verified toolchain tree and the isolated clean CPU build; focused contract/CPU
  tests passed (see [`VALIDATION_MATRIX.md`](VALIDATION_MATRIX.md) for exact counts
  and the reconciled interleaved summary line).
- RTX 3050 CUDA suites passed **44 passed / 0 failed** on both the verified
  toolchain tree and the isolated clean CUDA build; 1 local Qwen2.5 model-env test
  was skipped/filtered (no model path supplied). See
  [`VALIDATION_MATRIX.md`](VALIDATION_MATRIX.md) for exact per-suite results and
  skipped/ignored/untested gaps.
- Not tested: hardware fault injection, GPU reset/device loss, fatal CUDA error
  injection, live in-flight CUDA cancellation, quarantine recovery/same-process
  recovery, populated model-level GPU paged-KV fork, generic `Memory` surgery during
  active GPU paged-KV, native single-call group atomicity, COW spare-byte rollback,
  async overlap/pipeline behavior, production readiness, and manual validation
  (**NOT TESTED**).

## Preservation and boundary

- Original local forgeCORE `main` `33765e3244c8e33b4dc66cebc79a583768666c19` with
  its pre-existing dirty `docs/roadmap/R13_R17_NATIVE_EXECUTION_ROADMAP.md` was not
  modified. All prior worktrees/branches were preserved.
- Campaign changes are docs-only in the clean worktree
  `/tmp/opencode/forgeCORE-stage0-provider-adoption` on branch
  `campaign/async-stage-0-provider-baseline-adoption`.
- RAMforge N0 issue #17 is distinct and was not modified; no RAMforge files, pin,
  issue or Project fields were changed by this campaign. Adoption remains
  RAMforge-owned.
