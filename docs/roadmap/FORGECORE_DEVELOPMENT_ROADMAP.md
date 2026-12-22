# forgeCORE development roadmap

**Date:** 2026-12-16
**Basis:** verified source/docs/test audit at `main` @ `f78b690`
([architecture audit](../audits/FORGECORE_ARCHITECTURE_AUDIT.md)).
**Scope:** planning document only; no implementation is performed by this
campaign. This roadmap supersedes stale roadmap/status claims in historical
phase reports for current planning; those reports remain evidence records.

**N2.2 migration note (2026-12-22):** pinned native baseline was advanced
from `v0.5.0` `7fe450e1...` to tag `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5` with the 14 ordered patches
semantically re-authored (14 patches / 30 changed files) and raw `forge-sys`
ABI mirrors/probes updated; public `forge-core` API/contracts are unchanged.
See [`docs/evidence/N22_NATIVE_BASELINE_ADVANCEMENT_2026-12-22/`](../evidence/N22_NATIVE_BASELINE_ADVANCEMENT_2026-12-22/README.md).

**Current reconciliation note (2026-12-19):** implementation status has
advanced through R12–R15 and the callback-scoped CUDA demand/fallback campaign
at code contract `55166f9` (14-patch / 29-file native series after
stabilization patch 0014). Current state, readiness verdict and prerequisites
for future multi-tier/overlap work (FC-7/FC-8) are in
[`R13_R17_NATIVE_EXECUTION_ROADMAP.md`](R13_R17_NATIVE_EXECUTION_ROADMAP.md),
[`../ASYNC_PIPELINE_READINESS.md`](../ASYNC_PIPELINE_READINESS.md) and
[`../../docs/PROJECT_STATE.md`](../PROJECT_STATE.md). The FC-0/FC-1–FC-11
milestone definitions below remain the planning baseline; no asynchronous
pipeline or scheduler was implemented by the stabilization campaign.

Legend — **MUST** = mandatory for a professional, reliable, versioned
foundation; **ESSENTIAL** = required to complete the intended modular/extensible
foundation, but may be gated by a concrete consumer contract; **ADVANCED** =
defer until a real consumer design requires it; **OPTIONAL / RESEARCH** =
valuable but not required for foundation closure.

---

## 1. Existing validated foundations (preserve, do not rewrite)

These are implemented and verified by tests and/or recorded evidence. Future
work must preserve their behavior and contracts:

1. **Handle/ownership/FFI foundation:** `forge-sys` hand-written bindings,
   `repr(C)` layout tests, RAII ownership/Drop ordering, no raw pointers in
   public API, no non-test panics/unwraps.
2. **CPU model inference path:** `Model` loading/options/metadata, default CPU
   with explicit no-silent-fallback GPU refusal, `Context` open/effective
   readback/decode/logits/embeddings, `BatchBuilder`/`Batch`, state/sequence
   snapshots, cached `Memory` surgery.
3. **Tokenizer/sampler/GGUF/quant geometry primitives:** native vocab
   encode/decode and checks, greedy/dist/top-k/top-p/min-p/temp chains, safe
   payload-lazy GGUF v2/v3 structural inspector, checked block geometry.
4. **Device/backend/tensor/graph substrate:** registry/device snapshots/caps/
   props, CPU/device backends, owned tensors/views, validated eager F32 ops,
   single-backend graph/CPU plan, op support probes.
5. **Residency contract and leaf tooling:** native execution gate/lifetime
   state, Linux `madvise` page/tensor release, sampling/prefetch metadata,
   residency experiment harness, native pin/script/patch, CUDA/D2H staging
   implementation, examples and CUPTI tracer.
6. **Recorded advanced validation:** CUDA offload/staging and Vulkan/CUDA
   multi-device evidence exists in `docs/NATIVE.md`/`docs/PROJECT_STATE.md`;
   treat as recorded evidence until reproduced in automated, reproducible
   environments (see FC-4).

Guardrails for all future milestones:

- Preserve dependency direction `RAMforge Studio → RAMforge → forgeCORE → llama.cpp/ggml`.
- Keep runtime policy (budgets, residency/eviction policy, scheduling,
  selection, CLI/orchestration) in RAMforge; forgeCORE owns primitives/facts.
- Do not modify the protected native pin/patch without a pin-bump audit.
- Do not add a large framework/dependency without a concrete, tested need.
- Never mark a capability complete without executable/recorded evidence.

---

## 2. Prioritized milestone overview

| ID | Milestone | Class | Priority | Depends on | Current status | Complexity |
|---|---|---|---|---|---|---|
| FC-0 | Documentation truth and repository hygiene | MUST | P0 | — | **Complete (2026-12-16)** — orphans archived/removed, docs index/verification guide added, stale claims reconciled | Low–Medium |
| FC-1 | Verification and CI baseline | MUST | P0 | FC-0 (docs context) | **Complete locally (2026-12-16)** — fmt/clippy/tests green, committed fixtures, native check, CI workflows added; remote Actions run not yet observed | Low–Medium |
| FC-2 | API contract, packaging and release policy | MUST | P1 | FC-1, FC-3 (classification input) | **Implemented locally (2026-12-16):** metadata/MSRV 1.88, API_COMPATIBILITY/CHANGELOG policy, contract test; tag/release and publishing deliberately deferred | Medium |
| FC-3 | Modularity and backend-specific boundary cleanup | MUST | P1 | FC-1 | **Context modularization complete (2026-12-16):** context/{trace,dispatch,staging,expert}.rs; backend-neutral staging abstraction remains FC-5; orphan files removed in FC-0 | Medium–High |
| FC-4 | Native ABI/pin hardening and reproducible validation | MUST | P1 | FC-1, FC-0 | **Implemented locally (2026-12-16):** unconditional header/symbol checks, C ABI probe + compile-time layout assertions, expert FFI hardening, MSRV CI; CUDA hardware validation still environment-dependent/non-reproducible | Medium |
| FC-5 | Backend-neutral memory/staging/placement primitives | ESSENTIAL | P2 | FC-3, FC-2 | **CPU streaming foundation complete for validated scope (R11.3/R11.7/R11.8/R11.9, 2026-12-17):** static + callback-scoped dynamic external experts, dense external direct `MUL_MAT`, external paged-KV including `qwen2moe`, unified observations/lifecycle; all seven combinations + simultaneous all-three deterministic Qwen2MoE fixture validated, real Qwen dense+paged and DeepSeek dense+experts validated (`R11_9_CPU_COMPLETION.md`); R11.6 bridge retained. **R12.0 (2026-12-17):** provider-neutral safe `forge_core::gpu` device execution foundation + `forge-staging` dynamic CUDA driver layer real-GPU validated (`R12_0_GPU_ARCHITECTURE.md`). **R12.1/R12.1.1 (2026-12-17):** `forge_core::gpu::backend` explicit R12.0↔ggml device mapping, ownership/non-import contract, owned ggml sessions and safe host-tensor copy bridge; build/load pipeline + runtime-smoke; pre-existing cached CUDA 13.5.37/CMake 4.5.1 toolchain used (no install); clean pinned CUDA build/load and real native ggml CUDA F32 matmul proof with CPU parity (`R12_1_1_CUDA_ENABLEMENT.md`). **R12.2 (2026-12-17):** shared `forge_core::native_streaming` resource lifecycle (dense/expert/KV descriptors, generations, bindings, leases, operation tokens, deferred release, observations) + `GpuDenseStreaming` external CUDA device-buffer registration and direct native ggml CUDA `MUL_MAT` for contiguous F32 `blk.N.*.weight`/`output.weight` via patch 0009 (pointer-identity proof, zero staging copy, CPU parity `7.2e-7`, RTX 3050; `R12_2_CUDA_DENSE_STREAMING.md`). **R12.3 (2026-12-17):** external CUDA routed-expert streaming via `GpuExpertStreaming` + model-level `Context::gpu_expert_*` and patch 0010 (pointer-table `MUL_MAT_ID` direct consumption, atomic group binding/replacement, real RTX 3050 standalone + `tiny-qwen2moe` model proof, parity `0` GPU / `1.58e-5` CPU, overwrite proof, zero staging copy; `R12_3_CUDA_EXPERT_STREAMING.md`). **R12.4 (2026-12-17):** external CUDA paged KV/native attention via `GpuPagedKv` + model-level `Context::gpu_paged_kv_*` and patch 0011 (direct external-page store/attention, GQA/causal prefill-decode-append, multi-sequence/COW/lifecycle, real RTX 3050 standalone + `tiny-qwen2moe` parity and Qwen2.5-1.5B behavioral/remapping/corruption proof, zero payload copy; `R12_4_CUDA_PAGED_KV_ATTENTION.md`). Full arbitrary GPU model streaming/inference, generic bufts/overrides, async model scheduling and real all-three (MLA) still open | High |
| FC-6 | GGUF/quant/tokenizer contract completion and consolidation decision | ESSENTIAL | P2 | FC-2, FC-1 | **Partial**: strict 11-format geometry, 5 reference decoders, dual-reader decision open | Medium |
| FC-7 | Async/events/multi-backend scheduler and observability primitives | ADVANCED | P3 | FC-4, FC-5, concrete consumer | **Partial primitives (R12.0/R12.1/R12.2, 2026-12-17):** runtime streams/events/fences/leases/observations on real CUDA driver; R12.1/R12.1.1 explicit cross-runtime ownership (streams/events not shared), owned ggml sessions validated with real CUDA proof and benchmark; R12.2 shared resource registry with shared-read/write leases, in-flight operation leases, deferred release and native consumption observations validated on real CUDA dense; R12.3 extends in-flight leases/observations/deferred release to external CUDA experts (standalone + model-level); R12.4 extends them to external CUDA paged KV/native attention (standalone + model-level); model-level async compute/copy scheduler, overlap guarantees and cancellation remain missing | High |
| FC-8 | Backend-neutral GPU staging and additional backends | ADVANCED | P3 | FC-5, concrete consumer | **Partial foundation (R12.0/R12.1/R12.1.1/R12.2, 2026-12-17):** provider-neutral safe runtime with dynamic CUDA driver backend; R12.1/R12.1.1 ggml device identity mapping/ownership contract/session/host bridge, build-load-runtime-smoke pipeline and real native ggml CUDA F32 matmul proof/benchmark; R12.2 external CUDA dense weight buffers consumed directly by native ggml CUDA kernels via non-owning patch 0009, CPU parity/benchmark and shared capacity matrix; R12.3 external CUDA expert pointer-table `MUL_MAT_ID` consumption and tiny-qwen2moe model-level streaming validated on RTX 3050 (patch 0010); R12.4 external CUDA paged KV/native attention validated on RTX 3050 (patch 0011); no shared stream/event adoption, no arbitrary full GPU model inference, no second GPU backend | High |
| FC-9 | Concurrency / thread-safety model | ADVANCED | P3 | FC-3, FC-7 (if needed) | **Process/thread-confined model**; R12.0 runtime alive read/write gate plus native global mutex; no concurrent model/staging redesign | Medium–High |
| FC-10 | Automated external-oracle / parity regression harness | OPTIONAL / RESEARCH | P4 | FC-6, FC-1 | **Partial/manual evidence** | Medium |
| FC-11 | Residency/observation research hardening | OPTIONAL / RESEARCH | P4 | FC-7/FC-8 as needed | **Experimental, CPU/pin-specific** | Medium–High |

Recommended implementation order: **FC-0 → FC-1 → FC-3 → FC-2 + FC-4 →
FC-5 + FC-6 → (design-gated FC-7/FC-8/FC-9) → FC-10/FC-11**. FC-2 and FC-3
can overlap after FC-1; FC-4 is independent enough to run in parallel with
FC-3 after FC-1.

---

## 3. Essential / mandatory milestones

### FC-0 — Documentation truth and repository hygiene
**Class:** MUST · **Priority:** P0 · **Depends on:** none.
**Status (2026-12-16): COMPLETE.** Evidence: orphan pre-pivot files archived
under `docs/archive/forge-core-legacy/` and removed from `src/`; docs index
(`docs/README.md`) and verification guide (`docs/VERIFICATION.md`) added;
README/PROJECT_STATE/NATIVE/LICENSING/PIVOT/POST_P6 classes reconciled;
`sh scripts/check-docs.sh` passes 65 relative links in 34 files. Public
`reference::checkpoint`/`QWEN25_DIAGNOSTIC_*` retained for compatibility and
documented as non-runtime validation artifacts.

**Objectives**
- Make the current documentation set internally consistent and clearly
  distinguish authoritative current state from frozen history.
- Replace stale status claims (README "383 tests/3 ignored/streaming out of
  scope"; PROJECT_STATE "370 tests/no GPU/unvalidated GPU"; NATIVE "environment
  builds CPU-only") with verified, dated summaries linking the audit/roadmap.
- Add a single documentation index (current state, audit, roadmap, integration,
  native runbook, frozen historical reports).
- Review the five orphan files in `crates/forge-core/src/`
  (`attention.rs`, `kv.rs`, `checkpoint.rs`, `shape.rs`, `ops.rs`): archive or
  remove them in a dedicated review; remove/relabel dead public validation
  artifacts (`QWEN25_DIAGNOSTIC_*`, zero-consumer `reference::checkpoint`)
  only with explicit compatibility decision.
- Mark historical reports (`POST_P6_COMPLETENESS_AUDIT.md`, phase reports,
  `docs/handoff/*`) clearly as evidence snapshots.

**Acceptance criteria**
- No contradictory current-state claims across README/docs; every current
  statement has a test/command or is labeled recorded/historical.
- Documentation index lists each doc's authority/status.
- Orphan files are either removed or explicitly archived with provenance; no
  uncompiled duplicate source remains under `src/`.
- Relative link check across docs passes.

### FC-1 — Verification and CI baseline
**Class:** MUST · **Priority:** P0 · **Depends on:** none (use FC-0 for docs).
**Status (2026-12-16): COMPLETE locally; first remote CI run pending.**
Evidence: `cargo fmt --all -- --check`, strict Clippy and `cargo test
--workspace --locked` pass locally (421 passed, 0 failed, 36 ignored in the
default CPU run); four synthetic model fixtures and 28 structural/malformed
GGUF fixtures are committed and execute by default; fixture/external/hardware/
manual categories are explicit with no silent fixture skip; `scripts/verify.sh`
is the single entry point; `scripts/verify-native-pin.sh` verifies pin+patch;
`.github/workflows/ci.yml` and optional `cuda.yml` are implemented and locally
structurally validated. Remote GitHub Actions execution has not been observed.

**Objectives**
- Restore the claimed quality gates on current HEAD:
  - fix formatting diffs in `context.rs`, `examples/multi_device.rs`,
    `tests/expert_routing.rs`;
  - fix `clippy::needless_range_loop` in `context.rs:721` (or justify an
    allow with review);
  - keep `cargo check --workspace --locked` and tests green.
- Add CI (GitHub Actions or equivalent) running on Linux with:
  - `cargo fmt --all -- --check`;
  - `cargo clippy --workspace --all-targets --locked -- -D warnings`;
  - `cargo test --workspace --locked` with deterministic fixture generation
    (`scripts/make-tiny-gguf.py`; pin/install `gguf`/`numpy` in an isolated
    temp path) and explicit fixture variables (`FORGE_TEST_MODEL`, `_TOK`,
    `_BPE`, `_DSV4`, plus recorded-model opt-in jobs separated or documented).
- Make test skip behavior honest: fixture-gated tests currently return `ok`
  early when env vars are unset. Ensure CI/reporting distinguishes
  executed vs skipped tests (e.g. explicit skip reporting/harness or a
  canonical baseline command with fixtures), and document which tests ran.
- Record toolchain/native pin in CI and add a lightweight native setup check.

**Acceptance criteria**
- `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets
  --locked -- -D warnings`, and `cargo test --workspace --locked` all pass in
  CI on a clean checkout with generated fixtures.
- CI reports actual test counts and skips; no silent pass-by-skip for required
  fixture tests in the canonical CI job.
- Failure logs/artifacts are preserved for diagnosis.

### FC-2 — API contract, packaging and release policy
**Class:** MUST · **Priority:** P1 · **Depends on:** FC-1, FC-3 classification.

**Objectives**
- Define and document crate/API stability:
  - stable core surface (model/context/batch/tokenizer/sampler/memory/state/
    device/backend/tensor/graph/runtime/gguf/residency contract);
  - experimental/advanced surface (CUDA staging, node-dispatch/mincore/
    adaptive cache, expert routing, trace, residency experiment, `reference`).
- Decide an error strategy: preserve `Error` string compatibility for now,
  add typed/stable error categories or documented domain codes in a versioned
  change; ensure RAMforge adapter mapping remains compatible.
- Packaging/versioning: MSRV (`rust-version`), crate descriptions, metadata,
  CHANGELOG, release/tag procedure, semver policy; feature flags (at least
  optional CUDA staging/C++ build and optional reference oracles if useful).
- Add downstream contract tests/fixtures for the surface RAMforge consumes;
  establish release tags so RAMforge can pin a tag/revision deliberately.

**Acceptance criteria**
- Public API docs/README classify stable vs experimental with owners.
- `cargo metadata` has descriptions/MSRV/features; `cargo package`/docs build
  cleanly for crates intended to publish.
- First semantic tag/release created with CHANGELOG and tested install/pin
  instructions; RAMforge can update its pin with no silent breakage (verified
  by downstream contract test, not by editing RAMforge during this audit).
- Feature matrix builds: default CPU-only without CUDA staging C++ if made
  optional, and with staging enabled.

### FC-3 — Modularity and backend-specific boundary cleanup
**Class:** MUST · **Priority:** P1 · **Depends on:** FC-1.

**Objectives**
- Split `context.rs` internally into focused modules (e.g. options/open,
  decode/logits/embeddings, state snapshots, trace/routing observation,
  node-dispatch sampling, CUDA staging extension) while preserving public
  behavior and compatibility shims where needed.
- Isolate CUDA-specific staging and native-patch-specific capabilities from
  the generic decoder API boundary (extension module/type/trait or
  feature-gated API); avoid new CUDA-only names on generic `Context`.
- Resolve FC-0 orphan/dead artifacts and wire or explicitly classify
  `Buffer`/`BufferType` as facts-only vs placement primitive.
- Clean up `forge-staging` global state boundary only if behavior-preserving
  and test-backed (e.g. document serialization contract; plan per-engine
  locking when concurrency is required).

**Acceptance criteria**
- No single source file mixes unrelated domains; module boundaries documented;
  public compatibility preserved or deprecation/versioned change documented.
- CPU-only build/tests pass without CUDA driver; feature matrix from FC-2
  passes.
- Existing tests (including fixture/CUDA opt-ins where runnable) remain green
  and no behavior regression in model/context/decode/state contracts.

### FC-4 — Native ABI/pin hardening and reproducible validation
**Class:** MUST · **Priority:** P1 · **Depends on:** FC-1, FC-0.

**Objectives**
- Strengthen `forge-sys` build-time verification against the pinned headers:
  always require/verify patched native contract (not conditional on header
  presence), verify `repr(C)` struct sizes/offsets/constants against actual
  pinned headers (compile-time C assertions or header-derived checks) in
  addition to Rust layout tests.
- Document and script a pin-bump procedure: tag+SHA update, patch refresh,
  ABI re-audit, full test/benchmark re-run, recorded evidence.
- Make recorded hardware validation reproducible or explicitly mark it as
  historical:
  - add a Vulkan setup/build script if the Vulkan validation claim is retained,
    or narrow docs to CUDA-only recorded evidence;
  - document CUDA runtime library/toolkit prerequisites and provide a clean
    `--check` that catches missing `libcudart`/`cublas` before running examples;
  - add a native smoke CI job (CPU) and optional self-hosted/opt-in GPU job.
- Expand robustness tests: malformed/boundary GGUF corpus (fuzz/property or
  table-driven), state/sequence snapshot corruption, FFI validation guards
  and error mapping, staging busy/double-release/OOM paths.

**Acceptance criteria**
- Build fails early on native ABI/header/patch mismatch; C header layout
  assertions exist for all `#[repr(C)]` structs crossing FFI.
- Native rebuild (CPU) reproducible from scripts with pinned SHA/patch
  verified; hardware validation commands have documented reproducible
  prerequisites and pass or are clearly marked unavailable/skip.
- New malformed-input/fuzz corpus runs in CI with no panics/UB; recorded
  validation metadata updated.

### FC-5 — Backend-neutral memory, staging and placement primitives
**Class:** ESSENTIAL · **Priority:** P2 · **Depends on:** FC-3, FC-2; concrete
consumer design (RAMforge out-of-core/multi-device planning) required.

**Objectives**
- Wire or replace the facts-only `Buffer`/`BufferType` surface with explicit
  allocation/transfer/tensor-attachment primitives needed for placement:
  explicit buffer types (device/host/pinned), `buffer_from_host_ptr`,
  `tensor_buft_overrides`/load-time placement, sync/async copy and events.
- Define a backend-neutral staging/memory extension boundary instead of
  CUDA-only methods on `Context`; keep CUDA as first implementation behind a
  capability/extension interface that Vulkan/HIP can implement later.
- Preserve current CUDA staged pipeline behavior as an implementation of the
  generic boundary (or migrate when a second backend/consumer requires it).
- Do not move placement/eviction/scheduling policy into forgeCORE; expose
  primitives/facts and let RAMforge decide.

**R11.6 paged-KV progress (2026-12-16):** `forge_core::paged_kv` exposes
validated host block descriptors/table and explicit synchronous native
sequence-state export/import (`Context::{export_paged_kv, import_paged_kv,
observe_paged_kv}`). This copy/repack bridge remains supported.

**R11.7 native paged-KV progress (2026-12-17):** the pinned llama.cpp/ggml
tree is extended via a maintained patch series so opt-in CPU native attention
consumes externally managed host paged blocks directly through per-sequence
block tables with no internal contiguous KV allocation/copy/repack, preserving
the default contiguous path and R11.6 bridge. Validated deterministic and real
Qwen2.5-1.5B F32/F16 flash/no-flash parity is bitwise; multiple sequences,
shared prefix/COW, immutability, truncation, generations, failure recovery and
in-flight/refcount release gating are tested. CPU llama/qwen2 scope only; GPU/
device KV, quantized KV and backend-neutral buffer/generic staging remain open.
See `docs/PAGED_KV.md`, `docs/NATIVE_BACKEND_MAINTENANCE.md` and
`docs/RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md`. This is partial progress
toward FC-5, not full completion.

**R11.8 unified streaming execution progress (2026-12-17):** a model-scoped
external resource registry extends the patched native CPU backend so unrepacked
dense host matrices feed `MUL_MAT`, callback-selected routed experts feed
`MUL_MAT_ID`, and R11.7 paged blocks expose per-block read/write observations
through one lifecycle/generation/observation contract. Dense/expert native
consumption is direct (`copied_bytes=0`) with busy/stale/duplicate/rollback
checks; real Qwen2.5-1.5B dense+paged and DeepSeek-Coder-V2-Lite dynamic-expert
validation pass bitwise, deterministic combined expert+dense/dense+paged tests
pass, and JSON benchmark/evidence are recorded. CPU only; no GPU/device
streaming, async scheduler/events, global budget policy or all-three
single-model validation is claimed. See `docs/STREAMING_EXECUTION.md`,
`docs/RAMFORGE_STREAMING_EXECUTION_CONTRACT.md` and
`docs/evidence/R11_8_STREAMING_EXECUTION/`.

**R11.9 complete CPU streaming progress (2026-12-17):** patch `0008` extends
CPU paged-KV eligibility to standard-attention `qwen2moe`; deterministic
`tiny-qwen2moe.gguf` validates all seven resource combinations and simultaneous
dense + dynamic-expert + external paged-KV native consumption with parity
`0.0`, zero copied bytes and lifecycle/cancellation cleanup. Real Qwen2.5-1.5B
dense+paged and DeepSeek-Coder-V2-Lite dense+dynamic-experts are validated;
real all-three remains blocked because the only local MoE uses MLA and model
downloads are disallowed. CPU execution foundation is complete for the
validated scope; GPU/device streaming, async scheduler/events and real MLA
paged-KV remain future work. Evidence:
`docs/R11_9_CPU_COMPLETION.md` and `docs/evidence/R11_9_CPU_COMPLETION/`.

**R12.0 provider-neutral GPU/device foundation progress (2026-12-17):**
`forge_core::gpu` adds safe runtime-minted handles and validated device
primitives over a dynamic CUDA driver layer in `forge-staging`: CPU virtual
host device, CUDA discovery/init, pageable/pinned/device allocations, external
host registration, device views, streams/events/fences, pinned async/pageable
sync transfers, leases/bindings, deferred drop and observations. Seven real
CUDA driver tests and benchmark evidence pass on an RTX 3050 Laptop GPU; the
upstream pin/eight patches are unchanged; at R12.0 submission the pinned ggml
CUDA backend build/load was blocked by missing toolkit/runtime libraries, which
R12.1/R12.1.1 subsequently resolved via a pre-existing cached toolchain (clean
build/load and real ggml CUDA F32 matmul proof). This is device/runtime
foundation progress only: no CUDA dense/expert/paged-KV kernels, GPU model
streaming or real-model CUDA inference is claimed. See
`docs/R12_0_GPU_ARCHITECTURE.md`,
`docs/R12_1_1_CUDA_ENABLEMENT.md` and
`docs/evidence/R12_0_GPU_FOUNDATION/`.

**R12.4 CUDA paged KV and native attention progress (2026-12-17, complete for R12.4 scope):**
`GpuPagedKv` + model-level `Context::gpu_paged_kv_*` reuse the shared
`native_streaming` registry for externally managed CUDA device K/V blocks.
Additive patch 0011 adds the optional CUDA custom-op callback, paged-KV
descriptor/exported procs, metadata-only direct external-page store/attention
kernels (GQA, causal mask, partial pages, F32/F16/BF16, zero K/V payload
copies), `LLAMA_PAGED_KV_BLOCK_FLAG_EXTERNAL_DEVICE` and llama `paged_cuda`
mode/graph emission/`EXTERNAL_DEVICE` placement. RTX 3050 standalone proof:
GQA 12/2 head_dim 128 CPU parity `2.4e-7`, reversed logical-to-physical remap
diff `0.0`, external page corruption diff `1.19050074`, payload copy `0`,
metadata bytes `1020`, deferred release and zero-leak cleanup. Real
`tiny-qwen2moe` F32/F16/BF16 model parity <= `1.55e-5` with
prefill/decode/page-boundary append/corruption; multi-sequence/COW/error
coverage passes. Real Qwen2.5-1.5B Q4_0: argmax/top-k parity within the
model's own flash-vs-nonflash spread, exact `0.0` remapped logits, corruption
diff `13.0` (5/5 real tests). Benchmark store p50 `134,557 ns`, attention p50
`2,589,339 ns`, parity `3.6e-7`, zero payload copy (no speedup claim). Series
11 patches / 29 files; clean artifact SHA-256
`73436fe3d063f07f2764ca8e7a2c1dd4cb7056cad6405b13414d3d9beb90d2fd`. Evidence
under `docs/evidence/R12_4_CUDA_PAGED_KV_ATTENTION/`; capability matrix moves
`cuda_paged_kv` to `validated_for_external_device_paged_kv_attention`.
Quantized KV, MLA/SWA/PLE/multi-position, mixed CPU/CUDA paged placement,
strict Qwen2.5 Q4_0 logit parity, async cancellation and arbitrary full GPU
model inference are not claimed.

**R12.3 CUDA dynamic expert streaming progress (2026-12-17, complete for R12.3 scope):**
`GpuExpertStreaming` + model-level `Context::gpu_expert_*` reuse the shared
`native_streaming` registry for externally managed immutable F32 routed expert
slices (`blk.<layer>.*_exps.weight`) on R12.0 CUDA device buffers/views.
Additive patch 0010 adds non-owning expert-pointer-table buffer procs, native
`MUL_MAT_ID` external pointer consumption/counters with graph/fusion bypass,
and `LLAMA_STREAM_PLACEMENT_EXTERNAL_DEVICE` model validation/reporting.
RTX 3050 standalone proof: uploads after registration, pointer/table identity
verified, parity `4.8e-7`, update/replacement parity, stale-generation reject,
deferred release and zero-leak cleanup. Real `tiny-qwen2moe` model proof: 6
routed tensors / 24 external experts, 15/15 native consumptions, GPU parity `0`,
CPU parity `0.000015847385`, in-place external overwrite diff `0.04974506`
with 30 consumptions; bounded replacement and shared-session validation pass
(3/3 tests). Benchmark direct external `MUL_MAT_ID` p50 4,596,836 ns vs
contiguous 1,398,639 ns, cross-check parity `3.19e-3` within `0.01`, zero
staging copy (no speedup claim). Series 10 patches / 26 files; clean artifact
SHA-256 `6fa91d5b6bacda5ea2d5de5e7cc65f3daa2679715cfff72aa3c9c23d943c221c`.
Evidence under `docs/evidence/R12_3_CUDA_EXPERT_STREAMING/`; capability matrix
moves `cuda_experts` to `validated_for_f32_external_routed_experts`. At R12.3
time CUDA paged KV/attention (R12.4) remained unsupported/not started (later
added above); quantized CUDA expert parity, mutable experts, async cancellation
and arbitrary full GPU model inference are not claimed.

**R12.2 CUDA dense streaming progress (2026-12-17, complete for R12.2 scope):**
shared `forge_core::native_streaming` identity/generation/ownership/lease/
operation/deferred-release/observation substrate (descriptor coverage for dense,
expert and paged KV) plus `GpuDenseStreaming`: R12.0 CUDA device allocations/
views registered as contiguous rank-2 F32 `blk.N.*.weight`/`output.weight`
dense weights, wrapped non-owning by native patch 0009
(`ggml_backend_cuda_buffer_from_device_ptr`) and consumed directly by ggml CUDA
`MUL_MAT` with zero staging copy. RTX 3050 proof: post-registration upload parity
`7.2e-7`, in-place update parity `6e-7`, pointer identity true, native
consumption counters and deferred release validated, zero-leak cleanup;
benchmark direct external p50 40,039 ns vs contiguous baseline 35,636 ns
(no speedup claim); see `VERIFICATION.md`. Evidence under
`docs/evidence/R12_2_CUDA_DENSE_STREAMING/`; capability matrix marks CUDA
experts/R12.3 and CUDA paged KV/R12.4 unsupported. RAMforge integration:
`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`.

**R12.1/R12.1.1 CUDA native backend integration progress (2026-12-17,
complete for R12.1 scope):** `forge_core::gpu::backend` maps R12.0 CUDA
devices to ggml CUDA devices by PCI bus id, exposes explicit ownership and
non-import facts (no external device-pointer import, no shared streams/events,
owner-API copy required), opens owned ggml backend sessions with
synchronization/drop semantics and safe host-buffer↔F32-tensor bridges.
`cuda_backend_check.py` and extended `setup-native-cuda.sh` provide separated
inspect/check/runtime-smoke/configure/build/verify-artifact/verify-load/
clean-build reproducibility stages. R12.1.1 discovered a pre-existing cached
CUDA 13.5.37/CMake 4.5.1 toolchain (no installation), cleanly built the pinned
tree + eight patches, loaded `CUDA0`+`CPU`, and executed native ggml CUDA F32
matmul on the RTX 3050 with CPU parity (`max_abs_diff=2.4e-7` proof,
`3.34e-6` benchmark), repeated operations and zero-leak cleanup. Evidence:
`docs/evidence/R12_1_1_CUDA_ENABLEMENT/`; R12.1 blocker history remains under
`docs/evidence/R12_1_CUDA_NATIVE_BACKEND/`. No upstream patch was added at
R12.1 time; R12.2 later adds patch 0009 and CUDA dense streaming, R12.3 adds
patch 0010 and CUDA dynamic expert streaming, and R12.4 later adds patch 0011
and CUDA paged KV/native attention (all three subsequently added).

**Acceptance criteria**
- `Buffer`/buffer-type/transfer APIs are usable end-to-end with tests on CPU
  and at least one accelerator path where available (or explicit unsupported
  errors where not).
- Generic staging contract documented with capability queries; no new
  CUDA-specific public names added to generic `Context`.
- RAMforge design consumption validated without reverse dependency; existing
  residency/staging contracts preserved.

### FC-6 — GGUF/quantization/tokenizer contract completion and consolidation decision
**Class:** ESSENTIAL · **Priority:** P2 · **Depends on:** FC-2, FC-1.

**Objectives**
- Resolve `GGUF_OWNERSHIP.md` follow-up: choose whether RAMforge adopts
  `forge_core::gguf` descriptor validation while retaining its model-level
  parser, or keep separate readers; add shared-fixture parity to CI either way.
- Align public `QuantFormat` geometry with safely supported dtypes: either add
  reviewed reference decoders/tests for remaining exposed formats (Q2_K, Q3_K,
  Q4_K, Q5_0, Q5_K, Q8_K, and Q4_1/Q5_1/Q8_1 if added) or explicitly document
  geometry-only vs decoder-supported subsets and avoid misleading contract
  claims; verify Q5_0 geometry against GGML headers.
- Document supported dtype/GGUF version matrix (v2/v3, rejected dtypes) and
  test boundary cases (version 1/newer, arrays, alignment, duplicate names,
  non-contiguous offsets, huge metadata).
- Extend tokenizer validation where needed by concrete consumers (BPE
  pre-tokenizer variants, byte-level edge cases, streaming decode bytes);
  keep policy layers (chat templates/FIM formatting) in RAMforge unless a
  concrete native primitive is justified.

**Acceptance criteria**
- Shared GGUF fixture contract test runs in CI on both repos (or agreed
  split documented); ownership decision recorded.
- Every public `QuantFormat` has either a tested reference decoder or an
  explicit documented limitation; geometry `const` assertions cover all
  formats.
- Supported dtype/version/tokenizer matrix is documented and tested; no
  unsupported input is silently approximated.

---

## 4. Advanced architectural improvements (design-gated)

These are real future capabilities, but **must not be implemented
speculatively**. Each requires a concrete RAMforge/consumer contract first.

### FC-7 — Multi-backend scheduler graphs, events/async and observability
**Class:** ADVANCED · **Priority:** P3 · **Depends on:** FC-4, FC-5, consumer design.

- Bind `ggml_backend_sched_*` multi-backend graphs, events, async
  compute/copy, abort callback/cancellation, performance timers/counters,
  graph scratch-size query and structured logging hooks.
- Add a versioned capability/version negotiation surface beyond
  `RESIDENCY_CONTRACT_VERSION`.
- **Acceptance:** design note tied to a concrete RAMforge workflow; CPU tests
  and accelerator tests when hardware available; cancellation/timeouts and
  error codes covered; no silent fallback or unsafe public raw pointers.

### FC-8 — Backend-neutral GPU staging and additional backends
**Class:** ADVANCED · **Priority:** P3 · **Depends on:** FC-5.

- Generalize staging/transfer/events and graph integration beyond CUDA;
  provide setup/build/validation scripts for supported backends (e.g. Vulkan)
  with documented hardware evidence.
- **Acceptance:** at least one non-CUDA accelerator staging path or explicit
  backend-capability matrix with unsupported errors; real-device tests
  documented/reproducible; no source-level backend assumptions leak into
  generic contracts.

### FC-9 — Concurrency and thread-safety model
**Class:** ADVANCED · **Priority:** P3 · **Depends on:** FC-3, FC-7 if async.

- Decide whether forgeCORE stays process/thread-confined (document strongly)
  or exposes safe multi-context/work-stealing/concurrent submission APIs;
  replace global staging mutex with per-engine synchronization if concurrent
  staging is required.
- **Acceptance:** documented concurrency contract, stress/loom-appropriate
  tests for safe shared state, no accidental `Send`/`Sync` leaks, no deadlocks
  under concurrent multi-context workloads.

---

## 5. Long-term research and expansion (optional)

### FC-10 — Automated external-oracle / numerical parity regression harness
**Class:** OPTIONAL / RESEARCH · **Priority:** P4 · **Depends on:** FC-6, FC-1.

- Turn recorded llama.cpp/Pythia/Qwen comparisons into reproducible
  scripts/fixtures with pinned artifact hashes and golden logits/tokens for
  representative architectures; keep comparisons honest (no fabricated
  parity claims; tolerance/quantization conditions explicit).
- **Acceptance:** documented reproducible commands produce deterministic
  reports and pass/fail criteria in CI where artifacts permit.

### FC-11 — Residency/observation research hardening
**Class:** OPTIONAL / RESEARCH · **Priority:** P4 · **Depends on:** FC-7/FC-8
where needed.

- Generalize/validate CPU node-dispatch and MoE expert-routing observation
  beyond pinned graph names/CPU-only assumptions; document instrumentation
  overhead and measurement methodology; evaluate adaptive sampling cache
  policies with reproducible benchmarks; integrate CUPTI/profiling tooling
  into a repeatable validation recipe.
- **Acceptance:** evidence reports with bounded overhead/validity limits,
  regression tests for event/accounting invariants, explicit non-claims
  preserved (no false residency/release safety claims).

### Explicitly out of foundation scope
- Moving RAMforge planning/selection/budget/eviction/scheduling policy into
  forgeCORE.
- Studio GUI/TUI/plugin/model-engineering workflows inside forgeCORE.
- Reimplementing llama.cpp kernels/quantization/training as forgeCORE-owned
  compute; upstream remains the execution substrate.
- Native pin bump without full ABI/patch/test re-audit.

---

## 6. Risk and priority rationale

- **Delay FC-0/FC-1 risk:** contributors and downstream users act on false
  status claims and a red verification baseline; small fixes now prevent
  compounding documentation/test drift.
- **Delay FC-2/FC-3/FC-4 risk:** RAMforge remains pinned to raw git hashes and
  grows coupling to unstable/experimental APIs; large monolithic context and
  manual ABI assumptions make future pin bumps and backend additions costly and
  risky.
- **FC-5/FC-6 risk:** future out-of-core/multi-backend or model-engineering
  integrations are blocked by CUDA-specific/unwired primitives and ambiguous
  GGUF/quantization coverage; but implementing them without concrete consumer
  contracts would create speculative architecture.
- **FC-7/FC-8/FC-9 risk:** deferring is acceptable for current RAMforge flows;
  implementing prematurely would raise safety/maintenance cost without a
  consumer. Define contracts first, then build narrowly with tests.
- **FC-10/FC-11:** improve evidence quality/reproducibility and research
  capability; schedule after foundational hygiene/stability work.

**Recommended next implementation campaign:** FC-0 and FC-1 are complete
locally (pending the first remote GitHub Actions run); proceed with **FC-3 +
FC-4** (modularity boundary + ABI/native hardening), then **FC-2** (versioned
release/contract), and only then consumer-driven **FC-5/FC-6** work.
