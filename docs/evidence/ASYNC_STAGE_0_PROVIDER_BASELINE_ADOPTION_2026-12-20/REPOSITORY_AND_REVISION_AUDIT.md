# Repository and revision audit

**Campaign:** `ASYNC-STAGE-0-PROVIDER-BASELINE-ADOPTION` (2026-12-20).
**Method:** local Git inspection in the campaign worktree, read-only remote
inspection via HTTPS (`git ls-remote`, GitHub API/CLI), and read-only inspection of
RAMforge public `main`/pin. No repository other than forgeCORE documentation in the
campaign worktree was modified.

## 1. Audited revisions

| Identity | Commit | Tree | Notes |
|---|---|---|---|
| forgeCORE public `main` HEAD | `ed24ac250cd00f53f247d509a7d7db045a3e1074` | `11c5e9b1d3fd2150a2d74b17188e72169f11a4b8` | Latest public commit at campaign start; docs-only convergence/results above code baseline |
| forgeCORE code/contract baseline (post-stabilization) | `635cc40de1f7661694439f9933b3e6122aa7c35c` | `64494bc057ffc7ce4467f57589619910d2ad0e08` | Engineering stabilization audit/remediation/readiness docs commit; contains stabilization fixes `f4dc835..eddaba5` |
| Pre-stabilization code/contract baseline | `55166f98327187c45be245c7b734e90555ab2192` | `b553a9d2b781b3328baf583a88a68d48a0f099df` | Contract/pin baseline consumed by RAMforge |
| RAMforge public `main` | `1305190395c230cf9a2afc51ffff2f4dee28d184` at campaign start; later observed read-only at `0b9f38fcc17650a8a9b9d44a089d71708917f921` (N0 docs) | — | Read-only observations; RAMforge final async design convergence commit, then independent N0 metadata-only research commit; no RAMforge edits by Stage 0 |
| RAMforge forgeCORE pin | `55166f98327187c45be245c7b734e90555ab2192` | — | Read-only; unchanged by this campaign; RAMforge Cargo pin remains pre-stabilization |
| Native upstream pin | `7fe450e19305b828c199d602c23a8337aaa1f03b` | — | `ggml-org/llama.cpp` tag `v0.5.0`; unchanged |
| Native manifest at public HEAD | 14 patches / 29 changed files | — | Patches 0001–0014; includes patch 0014 |
| Native manifest at RAMforge pin | 13 patches / 29 changed files | — | Patches 0001–0013; patch 0014 absent |

### Commit-chain audit (`git log --oneline 55166f9..ed24ac2`)

```text
ed24ac2 docs(async): record mutual architecture convergence and final results
c2817ce docs(async): finalize provider convergence matrix, results and validation
73d2610 docs(async): answer RAMforge convergence points and refine provider scope
d5528eb docs(async): reconcile RAMforge boundary and publish phase plan
fe7bb2e docs(async): publish independent provider architecture and lifecycle proposal
635cc40 docs: publish engineering stabilization audit, remediation, readiness and evidence
eddaba5 test(gpu): satisfy strict Clippy and remove async lifecycle race
7e9de2b fix(experts): restore pre-window expert bindings on callback rollback
9a0ec47 fix(paged-kv): retain synchronous work and harden copy/COW failure paths
6265757 fix(native): order paged-KV metadata upload and free on CUDA stream
5bc71f2 fix(gpu): fail closed on native free/destroy errors and close keepalive race
c1152ba fix(staging): retain buffers on async failure and release primary context retain
f4dc835 fix(context,experts): synchronize teardown and preserve group rollback
6bf5e93 docs: record real-model MoE CUDA compatibility audit and synthetic probes
```

- `6bf5e93..635cc40` contains the stabilization code/test/patch fixes and the
  stabilization report/evidence commit.
- `635cc40..ed24ac2` contains **only `docs/` paths** (verified with
  `git diff --name-only 635cc40..ed24ac2`): async architecture design/contract
  documents, ADR, design evidence and README/roadmap updates. No `crates/`,
  `patches/`, `scripts/`, `Cargo.toml` or `Cargo.lock` change exists in that range.
- Public `main` at `ed24ac2` and remote `refs/heads/main` matched at campaign start
  (`git ls-remote` read-only check).

### Code delta `55166f9..ed24ac2` (excluding docs)

`git diff --stat 55166f9..ed24ac2 -- crates patches scripts Cargo.toml Cargo.lock`:

```text
 crates/forge-core/src/context.rs                   | 128 +++++---
 crates/forge-core/src/context/gpu_paged_kv.rs      |  26 +-
 crates/forge-core/src/context/paged_kv.rs          |  23 +-
 crates/forge-core/src/gpu.rs                       |  56 +++-
 crates/forge-core/src/gpu/expert.rs                | 102 +++++--
 crates/forge-core/src/gpu/expert_demand.rs         | 136 +++++++--
 crates/forge-core/src/gpu/paged_kv.rs              | 208 +++++++++++--
 crates/forge-core/src/native_streaming.rs          |  49 ++++
 crates/forge-core/tests/cuda_async_real.rs         |   4 +-
 crates/forge-core/tests/cuda_expert_demand_streaming_real.rs | 326 +++++++++++++++++++++
 crates/forge-core/tests/cuda_expert_streaming_real.rs        | 112 +++++++
 crates/forge-core/tests/cuda_paged_kv_ownership_real.rs      |  24 +-
 crates/forge-core/tests/cuda_paged_kv_real.rs                |  88 ++++++
 crates/forge-staging/native/gpu_runtime.cpp       | 189 ++++++++----
 crates/forge-staging/native/staging.cpp           | 278 +++++++++++++-------
 crates/forge-staging/native/staging.h             |   1 +
 crates/forge-staging/src/lib.rs                   |  73 ++++-
 patches/0014-paged-kv-metadata-stream-ordering.patch | 40 +++
 patches/native-manifest.json                      |  11 +-
 19 files changed, 1574 insertions(+), 300 deletions(-)
```

- `crates/forge-sys/` has **no diff** between `55166f9` and `ed24ac2`.
- `Cargo.toml`, `crates/*/Cargo.toml` and `Cargo.lock` have **no diff**; no dependency
  version, feature, edition or MSRV change.
- `crates/forge-staging/native/gpu_runtime.h` has no diff; `staging.h` adds one
  declaration (`fstage_buffer_drop`), and `forge-staging` adds its FFI binding and
  safe Drop path. See [`CONTRACT_COMPATIBILITY_AUDIT.md`](CONTRACT_COMPATIBILITY_AUDIT.md).
- Patch files 0001–0013 and all `llama.h`/`ggml` public headers are unchanged between
  `55166f9` and `635cc40`; patch 0014 changes only `ggml/src/ggml-cuda/ggml-cuda.cu`.

## 2. Crate, API, ABI and contract identities

| Item | Observed value | Evidence |
|---|---|---|
| Workspace crate versions | `forge-core` `0.1.0`, `forge-staging` `0.1.0`, `forge-sys` `0.1.0` | `Cargo.toml`, `crates/*/Cargo.toml`; `public_api_contract::workspace_versions_msrv_and_metadata_are_consistent` passed |
| Rust edition / MSRV | edition `2021`; `rust-version = "1.88"` | Workspace manifest; public API contract test |
| Rust toolchain used | rustc/cargo 1.100.1 | `logs/toolchain_environment.log` |
| Public contract constants | `RESIDENCY_CONTRACT_VERSION=1`, `EXPERT_CONTRACT_VERSION=1`, `PAGED_KV_CONTRACT_VERSION=1`, `STREAMING_CONTRACT_VERSION=1`, `EXPERT_FALLBACK_CONTRACT_VERSION=1`, `GPU_RUNTIME_CONTRACT_VERSION=1`, `GPU_ASYNC_EXECUTION_CONTRACT_VERSION=1`, `GPU_SAFETY_CONTRACT_VERSION=1`, `NATIVE_STREAMING_RESOURCE_CONTRACT_VERSION=1`, `NATIVE_STREAMING_RELEASE_COMPLETION_CONTRACT_VERSION=1`, `CUDA_EXPERT_STREAMING_CONTRACT_VERSION=1`, `CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION=1`, `CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION=1`, `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION=1` | `crates/forge-core/src/**`; `logs/focused_public_api_contract.log`; `docs/API_COMPATIBILITY.md` |
| Native FFI contract constants | `FGPU_RUNTIME_CONTRACT_VERSION=1`, `FGPU_SAFETY_CONTRACT_VERSION=1` | `crates/forge-staging/src/gpu_driver.rs`, `crates/forge-staging/native/gpu_runtime.h` |
| Public Rust API delta `55166f9..ed24ac2` | No public Rust API addition/removal/change; only private FFI declaration `fstage_buffer_drop` in `forge-staging` `mod ffi` | `git diff 55166f9..635cc40 -- crates/forge-core/src crates/forge-staging/src crates/forge-sys`; public API contract tests |
| C ABI delta | Existing struct layouts/enums/signatures unchanged; additive exported symbol `fstage_buffer_drop(uint64_t)` in `staging.h` / `staging.cpp` | `staging.h` diff; native build/link |
| llama.cpp/ggml C API delta | None at public headers; patch 0014 modifies internal `ggml-cuda.cu` metadata allocation/copy/free ordering only | `patches/0014-...patch`; manifest |
| Native series | Public HEAD: 14 patches / 29 files; RAMforge pin: 13 patches / 29 files | `patches/native-manifest.json`; `git show 55166f9:patches/native-manifest.json`; clean replay logs |

`forge-sys/build.rs` verifies at build time that every bound `llama_*`/`ggml_*`
symbol is declared in the patched headers, compiles a C probe against those headers,
and generates Rust layout/enum-constant assertions. The clean build (CPU/CUDA) and
workspace build/tests exercised this probe successfully.

## 3. Worktree and branch preservation

| Location / ref | State at campaign end |
|---|---|
| `/home/neon/Documents/CODE LOCAL/forge/forgeCORE` (`main`) | `33765e3244c8e33b4dc66cebc79a583768666c19`; pre-existing dirty `docs/roadmap/R13_R17_NATIVE_EXECUTION_ROADMAP.md` preserved; untouched |
| `/tmp/opencode/forgeCORE-stage0-provider-adoption` (campaign branch) | Branch `campaign/async-stage-0-provider-baseline-adoption`; started clean at `ed24ac2`; receives docs-only Stage 0 commits |
| `/tmp/opencode/forgeCORE-async-pipeline-design` | `ed24ac2` (`campaign/async-pipeline-architecture-design`); preserved |
| `/tmp/opencode/forgeCORE-engineering-stabilization` | `635cc40`; preserved |
| `/tmp/opencode/forgeCORE-night-cuda-demand-streaming` | `55166f9`; preserved |
| `/tmp/opencode/forgeCORE-night-dynamic-expert` | `98dfd56`; preserved |
| `/tmp/opencode/forgeCORE-real-moe-cuda-validation` | `6bf5e93`; preserved |
| `/tmp/opencode/forgeCORE-r15-prep` | `c114752` (`release/r15-native-operation-safety`); preserved |
| Existing native toolchain tree `/var/tmp/forge-toolchain/native-r1211` | Upstream HEAD `7fe450e...`, 14 patches/29 files applied (verified via `verify-applied`/`verify-series`); not modified by Stage 0 build/tests |
| Isolated Stage 0 native audit tree `/var/tmp/forge-toolchain/stage0-audit-2026-12-20` | Fresh clone of pinned upstream + 14-patch replay + fresh CPU/CUDA build trees; separate from authoritative toolchain tree |

## 4. Audit conclusions

1. Public `main` (`ed24ac2`) is the design/convergence documentation HEAD above the
   actual code/test/patch baseline `635cc40`; the code baseline includes the six
   stabilization fixes and patch 0014 absent from RAMforge's consumed pin `55166f9`.
2. `55166f9..635cc40` changes behavior in context teardown, staging, GPU runtime,
   expert rollback and paged-KV/COW paths without changing public Rust API, existing
   C layouts, crate versions or contract versions. The only C ABI delta is additive
   `fstage_buffer_drop`.
3. RAMforge's pin remains `55166f9` (13 patches / 29 files, no patch 0014). This audit
   did not change that pin, RAMforge source, RAMforge issues or Project fields; N0
   issue #17 was not touched.
4. No repository/source defect was found in the audited baseline identities or
   commit chain; lifecycle findings and blockers remain as recorded in
   [`PROVIDER_LIFECYCLE_AUDIT.md`](PROVIDER_LIFECYCLE_AUDIT.md) and
   [`RISKS_AND_BLOCKERS.md`](RISKS_AND_BLOCKERS.md).
