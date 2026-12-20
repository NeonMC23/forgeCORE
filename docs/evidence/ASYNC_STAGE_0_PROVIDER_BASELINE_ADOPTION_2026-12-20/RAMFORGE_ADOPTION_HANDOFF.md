# RAMforge provider-baseline adoption handoff

**Campaign:** `ASYNC-STAGE-0-PROVIDER-BASELINE-ADOPTION` (forgeCORE audit, 2026-12-20).
**Handoff status:** forgeCORE Stage 0 audit complete; **RAMforge adoption not
performed, not authorized and not marked complete by this audit.** RAMforge owns the
separate pin-adoption/native-rebuild milestone and its issue/Project records.
**Manual validation:** **NOT TESTED**.

## 1. Adoption readiness verdict

**GO WITH PREREQUISITES** — forgeCORE's audited public baseline is reproducible and
validated for its documented scope, so RAMforge may proceed with a separate,
explicitly authorized pin-adoption/native-rebuild milestone. The prerequisites below
are mandatory before claiming adoption complete or relying on corrected behavior.

Default capability verdicts remain unchanged: bounded asynchronous architecture
design **GO WITH PREREQUISITES**; async contract implementation **NO-GO**; pipeline
implementation **NO-GO**; real SSD→RAM→VRAM overlap **NO-GO**; production readiness
**NO-GO**. Baseline adoption does not authorize async implementation.

## 2. Exact handoff target

| Item | Value |
|---|---|
| Audited forgeCORE public HEAD | `ed24ac250cd00f53f247d509a7d7db045a3e1074` (docs-only above code baseline) |
| Audited forgeCORE code/contract baseline | `635cc40de1f7661694439f9933b3e6122aa7c35c` (includes stabilization fixes `f4dc835..eddaba5`) |
| Current RAMforge pin | `55166f98327187c45be245c7b734e90555ab2192` (pre-stabilization; 13-patch native manifest) |
| Recommended adoption commit | `ed24ac250cd00f53f247d509a7d7db045a3e1074` (or `635cc40de1f7661694439f9933b3e6122aa7c35c` if RAMforge intentionally excludes the docs-only design commits; code/native manifest are identical in both). Record the exact chosen SHA in RAMforge `Cargo.toml`/`Cargo.lock` and adoption evidence. |
| Native upstream pin | `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` (unchanged) |
| Native series required | **14 patches / 29 changed files**, including `patches/0014-paged-kv-metadata-stream-ordering.patch` (hash `dc5fe2f0a432e886ce44f71e27fad50f3a02bda8ed1b26e48a85c717f358754d`) |
| Crate/API/contract compatibility | Crate versions `0.1.0` unchanged; public Rust API unchanged; existing C layouts/signatures unchanged; all contract constants remain `1`; additive C ABI symbol `fstage_buffer_drop` requires native rebuild/relink |
| Current RAMforge public `main` observed read-only | `1305190395c230cf9a2afc51ffff2f4dee28d184` at campaign start; later `0b9f38fcc17650a8a9b9d44a089d71708917f921` (independent N0 docs commit; unchanged by this campaign) |
| Distinct RAMforge N0 issue | #17 (NEMOCHONK-95B target characterization) was not touched; NemoChonk artifact was not accessed and no compatibility claim is made |

## 3. Adoption readiness matrix

Legend (allowed classes): `IMPLEMENTED`, `TESTED`, `HARDWARE-VALIDATED`,
`PARTIALLY-VALIDATED`, `UNTESTED`, `UNSUPPORTED`, `PROPOSED`, `INCONCLUSIVE`.

| Area | Readiness class | Evidence / scope | Prerequisite or limit |
|---|---|---|---|
| Public HEAD/code baseline identity and docs-only delta | `TESTED` | Git revision/tree audit; `635cc40..ed24ac2` docs-only; logs in evidence | None; use exact SHA |
| Native manifest integrity (14 patches, 29 files, order/hashes/no extras, patch 0014) | `TESTED` | Independent hash/file-list audit; `native_patches.py hash-check`; clean replay `verify-applied`/`verify-series` | Full 14-patch series only; no mixed 13/14 tree |
| Native CPU build from isolated clean replay | `TESTED` | `$AUD/build` configure/build succeeded; `logs/native_cpu_configure.log`, `logs/native_cpu_build.log` | RAMforge must rebuild its own pinned native tree |
| Native CUDA build from isolated clean replay | `TESTED` | configure/build succeeded (`CUDA_BUILD_OK`); `logs/native_cuda_configure.log`, `logs/native_cuda_build.log`, `logs/native_build_artifacts.log` | Rebuild with arch matching target GPU; no reuse of stale 13-patch CUDA artifacts |
| Workspace CPU tests and focused CPU/contract tests | `TESTED` | 544 passed / 0 failed / 78 ignored workspace; focused suites passed; see [`VALIDATION_MATRIX.md`](VALIDATION_MATRIX.md) | Re-run in RAMforge after pin/rebuild; ignored categories include hardware/model-gated tests |
| Existing R12–R15 public Rust API / ABI / contract compatibility | `TESTED` | Source diff; `forge-sys` build-time C probe/layout assertions; `public_api_contract` 6/6; contract constants unchanged | Rebuild/relink required for additive `fstage_buffer_drop`; no binary compatibility claim with stale native lib |
| Additive `fstage_buffer_drop` C ABI symbol | `IMPLEMENTED` | `staging.h` declaration, `staging.cpp` implementation, Rust Drop path; staging suite passes on RTX 3050 | Must rebuild native `forge-staging` library and relink; do not pair new Rust with old native |
| RTX 3050 staging/foundation/async/deferred-release/dense/expert/demand/paged-ownership/backend normal-path suites | `HARDWARE-VALIDATED` | 44 passed / 0 failed against verified 14-patch CUDA build and again 44/0 against isolated clean CUDA build (`logs/cuda_*.log`, `logs/clean_*.log`) | Normal paths only; no hardware fault injection/device-loss; rerun in RAMforge |
| `cuda_paged_kv_real` applicable fixture tests | `HARDWARE-VALIDATED` | 5 passed / 0 failed (1 filtered/skipped) on verified and clean CUDA builds; logs `logs/cuda_paged_kv_real.log`, `logs/clean_cuda_paged_kv_real.log` | 5 applicable tests; local Qwen2.5 model-env test skipped (no model path) |
| Local Qwen2.5 model-env paged-KV test | `UNTESTED` | Skipped by explicit `--skip` (requires `FORGE_PAGED_KV_MODEL`); no model supplied/accessed | Optional opt-in local model test; not a claim of model-level coverage |
| Existing generation/stale/ABA and deferred-release lifecycle | `PARTIALLY-VALIDATED` | CPU unit/contract tests and RTX 3050 normal/ABA paths pass; free/destroy failure injection untested | Hardware fault injection remains `UNTESTED` |
| Existing transfer/event/fence ordering and targeted waits | `PARTIALLY-VALIDATED` | RTX 3050 suites pass for documented normal/ordering/timeout paths; fault/device-loss untested | Future async contract still needs completion/accounting/lifetime work |
| Borrowed-host async lifetime (`FC-ASYNC-F01`) | `UNSUPPORTED` | `GpuTransfer` does not own borrowed host slice; source inspection | Future contract must use owned/leased pinned host handles; RAMforge must exclude borrowed/raw slices |
| Async job/context epoch identity (`F02`) | `UNSUPPORTED` | No job ID/epoch in current API | Future contract prerequisite |
| Pending cancellation semantics (`F03`) | `UNSUPPORTED` | Pending cancel returns `CancellationUnsupported`; in-flight CUDA cancellation absent | Consumer must not treat cancel request as completion; future contract prerequisite |
| Completion-time accounting / bounded operation history (`F04`/`F05`) | `UNSUPPORTED` | Transfer byte counters at submit; async consumption counters at enqueue; operations map retained until destroy | Future contract prerequisite; do not use as completion/admission truth |
| Job-aware shutdown `Busy` refusal (`F06`) | `UNSUPPORTED` (current) / `PROPOSED` (future contract) | Current `GpuRuntime::shutdown` drains contexts and destroys runtime with pending transfers; future contract requires refusal until consumer-drained terminal proof | Future contract prerequisite; current drain is not completion proof |
| Context CUDA event ownership validation (`F07`) | `UNSUPPORTED` | No runtime/device ownership check before native event record/wait | Future hardening; avoid mismatched event/context use |
| Populated model-level GPU paged-KV fork (`B1`/`D01`/`XR-02`) | `UNSUPPORTED` | Native `paged_kv_set_sequence` requires existing cells; only empty-sequence model fork validated; RAMforge `Memory::copy_seq` workaround outside guarantee | Excluded from initial pipeline; exclusion is not resolution; RAMforge must not rely on workaround |
| Generic `Context::memory()` mutation while GPU paged-KV active (`B2`/`D02`) | `UNSUPPORTED` | Direct native `llama_memory_*` calls without GPU paged-KV mirror sync or guard | Excluded from initial pipeline; separate provider fail-closed guard prerequisite before combining with async jobs |
| Native single-call group atomicity (`B3`/`D03`) | `UNSUPPORTED` | Per-resource native RPCs; safe single-owner rollback hardened; no native atomic group op | Keep owner-thread serialization mandatory; future native atomicity milestone if concurrency widened |
| Paged-KV COW spare-byte rollback / sequence replacement (`D08`) | `PARTIALLY-VALIDATED` | Normal standalone/empty-model COW transaction preserves original mapping and publishes new generation after copies; spare destination bytes not rolled back; no model sequence replacement contract | Excluded from initial pipeline; do not depend on byte rollback/sequence replacement |
| Hardware fault injection / GPU reset / device loss / fatal CUDA error injection / quarantine recovery | `UNTESTED` | No hardware fault matrix executed; fail-closed source logic only; process restart is documented recovery | Future validation campaign before production/overlap claims |
| Live in-flight CUDA cancellation | `UNSUPPORTED` / `UNTESTED` | Explicitly refused; no hardware cancellation test | Future contract/validation prerequisite |
| Async transfer-job contract and pipeline | `PROPOSED` | Design/convergence documents only; no implementation/API | Async contract and pipeline remain **NO-GO**; separate authorization required |
| Real SSD→RAM→VRAM overlap / production readiness | `PROPOSED` / `UNSUPPORTED` | No implementation, scheduler, overlap protocol or evidence | Remains **NO-GO** |
| Manual validation | `UNTESTED` | Not executed | **NOT TESTED** |
| RAMforge pin adoption itself | `PROPOSED` (not started by this audit) | Pin remains `55166f9`; no RAMforge edits | RAMforge separate milestone below |

## 4. Required RAMforge actions, evidence and exit criteria

### A. Authorize and scope the separate adoption milestone

- **Owner:** RAMforge engineering conversation.
- **Action:** create/authorize a RAMforge-owned pin-adoption/native-rebuild milestone
  (distinct from this forgeCORE audit and from N0 #17). Record the exact target
  commit (`ed24ac2` or `635cc40`) and confirm no async contract/pipeline
  implementation is included.
- **Evidence:** RAMforge milestone/issue/Project record; target commit recorded.
- **Exit criterion:** adoption milestone explicitly authorized with docs-only scope
  for forgeCORE pin change and RAMforge-owned native rebuild/tests.

### B. Rebuild pinned native libraries from the 14-patch series

- **Owner:** RAMforge build/toolchain owner.
- **Action:** obtain pinned upstream `v0.5.0` `7fe450e...`, apply all 14 patches in
  manifest order (including patch 0014), verify all 29 changed-file hashes and clean
  series replay, and build both CPU and CUDA native libraries in an isolated tree
  matching the target GPU (RTX 3050 / compute capability 8.6 observed here). Do not
  reuse or mix 13-patch native artifacts.
- **Evidence:** `native_patches.py hash-check`, `verify-applied`, `verify-series`,
  clean replay log, CPU and CUDA configure/build logs, built artifact list.
- **Exit criteria:** 14 patches/29 files verified; CPU and CUDA builds succeed;
  artifacts contain patch 0014 behavior and additive `fstage_buffer_drop` symbol; no
  stale 13-patch library in link path.

### C. Update pin and relink Rust crates; verify ABI/linkage

- **Owner:** RAMforge runtime/dependency owner.
- **Action:** update RAMforge `Cargo.toml`/`Cargo.lock` pin to the chosen exact
  commit; rebuild/relink `forge-sys`, `forge-staging`, `forge-core` against the
  rebuilt native tree; confirm public API/contract constants unchanged and the
  additive `fstage_buffer_drop` symbol links.
- **Evidence:** pin diff, lockfile diff, build/link log, symbol/link verification,
  `public_api_contract` and focused CPU contract test logs.
- **Exit criteria:** exact pin/lock consistent; clean build and link; ABI probe and
  public API contract tests pass; no unresolved symbol/mixed-tree warning.

### D. Run RAMforge regressions and hardware validation on the adopted pin

- **Owner:** RAMforge validation owner.
- **Action:** run RAMforge workspace CPU tests plus focused contract/CPU tests and
  the RTX 3050 CUDA suites (staging, GPU foundation, async, deferred release, dense,
  expert streaming, expert demand streaming, paged-KV ownership, paged-KV real
  applicable tests, backend). Record ignored/skipped tests explicitly; do not
  substitute historical logs for campaign-run evidence.
- **Evidence:** commands, exit codes, test counts, logs, hardware/driver/toolchain
  identity; explicit skipped/ignored list.
- **Exit criteria:** no new failures; all required suites pass for documented scope;
  skipped/model-env tests explicitly labeled; hardware fault injection/device-loss/
  cancellation/manual validation remain **NOT TESTED** unless separately executed.

### E. Guard excluded paged-KV/async paths in RAMforge adapter

- **Owner:** RAMforge adapter/policy owner; forgeCORE support for provider guards.
- **Action:** ensure RAMforge does not rely on populated model paged-KV fork,
  `Memory::copy_seq` workaround, generic `Memory` surgery with active GPU paged-KV,
  concurrent cross-thread group mutation, or COW spare-byte rollback; keep those
  paths disabled/guarded and document scope. Do not treat Stage 0 baseline adoption
  as authorization for async contract/pipeline work.
- **Evidence:** adapter scope guard/tests or documented disabled paths; no-workaround
  confirmation; adoption report section mapping B1/B2/B3/D08/XR-02.
- **Exit criteria:** excluded paths unreachable or explicitly guarded in initial
  scope; underlying blockers remain recorded as open, not resolved.

### F. Future provider prerequisites (separate campaigns, not adoption blockers for existing APIs)

- **Owner:** forgeCORE (provider) and RAMforge (consumer policy), separately
  authorized.
- **Actions before any async contract/pipeline implementation:** resolve or bound
  `FC-ASYNC-F01..F10`; implement/decide job-aware shutdown `Busy` refusal and
  completion-time accounting/bounded history; add provider fail-closed guard for
  B2 if combining paged-KV with async jobs; design populated paged-KV fork/native
  atomicity/COW rollback if scope expands; execute hardware fault-injection/
  device-loss/cancellation validation matrix.
- **Evidence:** future provider contract/implementation/validation campaign records.
- **Exit criteria:** separate Stage 1+ authorization; none is satisfied or authorized
  by Stage 0.

## 5. Separation of ownership and coordination record

- **forgeCORE audit (this campaign):** provider baseline/manifest/lifecycle/contract
  audit, fresh isolated validation, evidence docs and handoff; no implementation, no
  provider code/API/ABI/pin/native patch change, no RAMforge edits, no adoption
  completion claim.
- **RAMforge adoption:** pin update, native rebuild, relink, RAMforge regressions and
  adoption report remain RAMforge-owned and not started by this audit.
- **NemoChonk N0:** RAMforge issue #17/item `PVTI_lAHOBCifs84BwXpczhTNOhE` is a
  distinct characterization workstream that was completed independently by
  RAMforge during this campaign (issue closed `2026-12-20T12:21:36Z`; public
  `0b9f38f`); Stage 0 left it untouched. forgeCORE did not access the target
  artifact path and makes no compatibility or SSD→RAM→VRAM readiness claim.
- **Coordination:** handoff is recorded in forgeCORE issue #7 and the Forge Ecosystem
  Engineering Hub README; no shared Stage 0 parent item existed at campaign start
  (forgeCORE issue #7/Project item `PVTI_lAHOBCifs84BwXpczhTNQOI` is the provider
  tracking item; design parent `PVTI_lAHOBCifs84BwXpczhTEUfs` remains Done for the
  prior design campaign only).

## 6. Handoff conclusion

- **Provider baseline audit:** complete and reproducible; **GO WITH PREREQUISITES**
  for RAMforge adoption readiness.
- **RAMforge adoption:** not complete; requires the separate actions A–F above.
- **Async contract implementation, pipeline implementation, real overlap and
  production readiness:** remain **NO-GO**; manual validation **NOT TESTED**.
