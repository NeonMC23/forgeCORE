# forgeCORE — Architecture and Development Audit

**Date:** 2026-12-16
**Repository:** `forgeCORE` — <https://github.com/NeonMC23/forgeCORE>
**Audited revision:** `main` @ `f78b690bd610f2eea57246d2e3a902b19950ab9f`
**Audit scope:** read-only source, documentation, tests, native pin/patch,
tooling and recorded validation evidence. No source code was changed by this
audit.

> **Historical snapshot note (2026-12-17):** This audit describes revision
> `f78b690` with the former single `patches/llama-model-residency.patch`.
> Current native maintenance uses the ordered series in `patches/` and
> `patches/native-manifest.json`; current R11.7 paged-KV state is documented in
> [`PAGED_KV.md`](../PAGED_KV.md) and
> [`NATIVE_BACKEND_MAINTENANCE.md`](../NATIVE_BACKEND_MAINTENANCE.md).

---

## 1. Executive verdict

forgeCORE is a real, substantial and carefully engineered native abstraction:
not a stub or a collection of wrappers around untested FFI. Its central
CPU model-loading and inference path, tokenizer, sampler, context/batch/KV/state
primitives, device discovery, GGUF structural inspection and synchronous ggml
tensor/graph APIs are implemented with explicit validation, defensive handling
of native abort sites, and unusually thorough design documentation and tests.

The core is **usable today** for RAMforge's current static CPU execution and
GPU-offload configuration flows. The repository also contains advanced,
hardware-validated (but environment-dependent) CUDA layer-staging and residency
observation features beyond the basic inference substrate.

It is **not yet a fully professional, release-grade, extensible foundation**:

- The default verification baseline is not green at this revision:
  `cargo fmt --all -- --check` reports formatting differences in 3 files and
  strict `cargo clippy --workspace --all-targets --locked -- -D warnings` fails
  on `clippy::needless_range_loop` in `context.rs`.
- There is no CI, no release/tag history, no semver/MSRV/feature policy, and
  all crates remain version `0.1.0`.
- Current-state documentation has drifted: `README.md` and
  `docs/PROJECT_STATE.md` still contain stale test counts and outdated
  "GPU unvalidated / streaming out of scope" claims, while `docs/NATIVE.md`
  says the environment is CPU-only despite a CUDA build tree being present.
- `Context` is a 3,672-line monolith that mixes generic libllama execution,
  tracing/routing, observation state and CUDA-specific staging lifecycle APIs.
  `forge-staging` is intentionally CUDA-driver-specific with a global mutex and
  process-global handle tables, not a backend-neutral memory/staging layer.
- Five orphaned pre-pivot source files remain under `crates/forge-core/src/`
  (`attention.rs`, `kv.rs`, `checkpoint.rs`, `shape.rs`, `ops.rs`); they are not
  declared in the module tree, while newer copies live under `reference/`.
- The advanced CUDA/Vulkan validation recorded in docs is not reproducible in
  the current environment (no CUDA runtime libraries/toolkit available on the
  runtime loader path, no Vulkan build tree, and no Vulkan setup script).
- Several multi-backend/async primitives are still unbound (scheduler graphs,
  events/async compute/copy, explicit buffer-type placement and
  `tensor_buft_overrides`, abort callback, performance/timing diagnostics).

**Maturity verdict:** strong research/engineering substrate and a solid CPU
native foundation; late-alpha/production-capable for the implemented synchronous
CPU surface; **not yet** a release-grade, independently versioned foundation
with a green automated verification baseline. The gaps are primarily
professionalization, boundary cleanup, verification/reproducibility and
consumer-driven advanced primitives — not a need to rewrite the core.

---

## 2. Actual repository state

| Item | Audited state |
|---|---|
| Local path | `/home/neon/Documents/CODE LOCAL/forge/forgeCORE` |
| Remote | `origin git@github.com:NeonMC23/forgeCORE.git` (fetch/push) |
| Branch / HEAD | `main` / `f78b690bd610f2eea57246d2e3a902b19950ab9f` |
| Working tree | clean; no untracked files |
| Remote parity | GitHub `main` = `f78b690...`; local `origin/main` matches |
| Branches / worktrees | only `main`; one worktree |
| Tags / releases | none |
| GitHub metadata | public, `NeonMC23` ADMIN, default branch `main`, description/topics updated in ecosystem pass |
| CI / GitHub Actions | none (`.github/` absent) |
| Commit history | 92 commits; small, focused, documentation/evidence commits; no history rewrite observed |
| License | MIT for all three crates and repository source |
| Workspace crates | `forge-core` → `forge-staging` + `forge-sys` + `libc` (unix); `forge-staging` → `cc` build dep (compiles C++17); `forge-sys` no Cargo deps |
| Versions / edition | all `0.1.0`, edition 2021; no `rust-version`, no features, no crate description on `forge-core`/`forge-sys` |
| Native pin | llama.cpp `v0.5.0` @ `7fe450e19305b828c199d602c23a8337aaa1f03b`; workspace `native/src` HEAD matches; applied diff matches tracked `patches/llama-model-residency.patch` exactly |
| Native build trees present | `native/build` (CPU, `GGML_CUDA=OFF`) and `native/build-cuda` (CUDA, `GGML_CUDA=ON`, `GGML_VULKAN=OFF`, arch `86-real`) |
| Native runtime availability | CPU build runs; CUDA build fails to load in this environment because `libcudart.so.13`/`libcublas*.so.13` are absent; no `nvcc`; no Vulkan build tree |
| Rust source footprint | ~29,000 Rust lines including tests; `forge-core` source ~16.7k lines (including 5 orphan files and `reference/`), `context.rs` alone 3,672 lines |
| Public declarations | ~541 `pub` items/reexports across `forge-core` modules (rough grep count; broad API surface) |
| Test inventory | 427 passed, 0 failed, 23 ignored in default CPU run; 204 integration `#[test]` functions across 25 files plus unit tests in modules/crates |

### Native pin and patch

`scripts/setup-native.sh` is the single pin source (`LLAMA_TAG=v0.5.0`,
`LLAMA_SHA=7fe450e...`) and applies `patches/llama-model-residency.patch`
(idempotently). The workspace native checkout was verified at the exact SHA,
and `git diff` of the patched tree equals the tracked patch. The patch is large
(2,899 lines across 12 upstream files) and adds relocation/residency, mapping
metadata/mincore sampling, CPU node-dispatch observation, CUDA staging hooks,
memory breakdown and tensor-storage introspection. Because it is a large
out-of-tree patch against a moving upstream project, its ABI/layout and
semantics remain a first-class maintenance risk on every native pin bump.

### Documented vs reproducible validation

- **Verified this audit (CPU build):**
  - `cargo test --workspace --locked`: exit 0, **427 passed, 0 failed,
    23 ignored**. No `FORGE_*` fixture variables were set; fixture-gated tests
    return early and are counted as passing (`ok`), not as skipped. The 23
    ignored tests are the opt-in GPU/real-model/manual benchmark cases.
  - `cargo check --workspace --locked`: exit 0 (run in the preceding ecosystem
    pass and consistent with the successfully compiled test binaries).
  - `cargo run -p forge-core --example devices`: exit 0 on CPU build; reports
    one CPU device, mmap supported, GPU offload false.
- **Failed this audit (pre-existing at audited HEAD):**
  - `cargo fmt --all -- --check`: exit 1; diffs in
    `crates/forge-core/src/context.rs` (4 hunks),
    `crates/forge-core/examples/multi_device.rs` (3 hunks),
    `crates/forge-core/tests/expert_routing.rs` (1 hunk).
  - `cargo clippy --workspace --all-targets --locked -- -D warnings`: exit 101;
    `clippy::needless_range_loop` at
    `crates/forge-core/src/context.rs:721` (`source_index` indexing
    `event.sources`).
- **Not runnable in this environment:**
  - CUDA `examples/devices` with `FORGE_LLAMA_BUILD_DIR=build-cuda`: exit 127,
    missing `libcudart.so.13` (and `libcublas.so.13`, `libcublasLt.so.13`).
  - The recorded Vulkan/CUDA/multi-device validation in
    `docs/PROJECT_STATE.md` (2026-12-01) and the CUDA validation in
    `docs/NATIVE.md` (2026-11-21) are historical records; the current workspace
    has a CUDA build tree but no CUDA runtime libraries available on the
    loader path, no Vulkan build tree and no Vulkan setup script. They are not
    independently reproducible here.
  - Real-model fixture tests (tiny fixtures, DSV4, BPE/SPM tokenizer, MoE
    routing, GPT-NeoX, CUDA staging) are ignored or skipped without fixtures.
    `scripts/make-tiny-gguf.py` requires `gguf` Python package, which is not
    installed in this environment (only `numpy` is present).

---

## 3. Architectural assessment

### 3.1 Crate and module boundaries

```text
forge-sys      hand-written raw FFI: opaque types, repr(C) structs,
               constants, extern "C" declarations. Links prebuilt
               libggml/libllama/libllama-common; build.rs verifies
               patched-header symbols if llama.h exists.
forge-staging  C++17 native staging module (dlopen/libcuda) + safe Rust
               handle API: pageable/pinned host and device buffers,
               H2D/D2H, batch-to-device-pointer, direct fd reads,
               private low-priority stream, events/stats.
forge-core     safe API over forge-sys + forge-staging:
               device/backend/buffer, tensor/dtype/quant/runtime/graph,
               model/context/batch/memory/tokenizer/sampler,
               gguf structural inspection, residency/experiment,
               frozen reference oracles.
```

Dependency direction inside the repo is clean: `forge-core` → `forge-staging`
and `forge-sys`; `forge-sys` has no Rust dependencies; no crate depends on
RAMforge or Studio. `forge-staging` is compiled unconditionally, even for
CPU-only use (it compiles C++ and dynamically loads `libcuda.so` at runtime).

**Module-level detail:**

- `forge-sys` (1,463 lines, ~346 public declarations including constants): one
  deliberately hand-written FFI crate, no bindgen. Opaque handles, `#[repr(C)]`
  structs, error/status constants, and only the bound native surface. Layout
  tests pin struct sizes/offsets on x86_64 Linux.
- `forge-core::device` / `backend` / `buffer`: process-wide `OnceLock` backend
  registry (`ggml_backend_load_all`), device snapshots (`DeviceInfo`,
  `DeviceProps`, `DeviceCaps`, `OpSpec`), backend handle by CPU/device, CPU
  thread setting, synchronize/device resolution, default `BufferType`, owned
  `Buffer` allocation/query (`Buffer` is currently an unwired facts-and-alloc
  handle; no tensor attachment/transfer API).
- `forge-core::tensor` / `dtype` / `quant` / `runtime` / `graph`: owned ggml
  tensor with shared allocation/context history so views and op results keep
  ancestors alive; eager F32 ops (`add/sub/mul/div/matmul/silu/sqr/sqrt/scale/
  rms_norm/norm/soft_max/soft_max_ext/rope/get_rows/concat/cast`) with strict
  precondition validation mirroring native asserts; single-backend `Graph` with
  conservative capacity bounds; CPU-only reusable `Plan`. `quant` exposes
  checked block geometry for 11 formats and crate-private scalar decoders for
  F16/BF16/Q4_0/Q8_0/Q6_K only.
- `forge-core::model`: `Model` owns one `llama_model` through `Rc`; loading
  options cover `check_tensors`, GPU layers, split modes/devices/tensor split,
  load modes including patched `MmapNoPrefetch`, CPU weight repacking control;
  metadata getters; effective GPU layer/device readback; memory breakdown;
  tensor storage/mapping metadata; page release/prefetch/sampling; layer
  staging inventory. `Model` is `!Send + !Sync` and defaults to CPU with
  explicit no-silent-fallback checks.
- `forge-core::context`: currently a **3,672-line monolith**. It owns the
  libllama context and a model share; caches effective values read back after
  creation; validates decode/batch/sequence bounds; implements logits and
  embeddings copies; state/sequence-state snapshots; borrowed `Memory` access;
  optional trace callback; optional expert-routing observation; optional
  CPU node-dispatch observer and bounded/adaptive `mincore` sampling state; and
  the entire CUDA staged-layer lifecycle API (`stage_layer_cuda`, pending/
  delta commits, standby cache, pool limits, staging state, memory breakdown).
  The `ContextOptions`/`Context` public API therefore mixes generic decoder
  concerns with CUDA-specific and observability-specific extensions.
- `forge-core::batch`: owned immutable token/embedding batches with stable
  per-token sequence pointer store, mode exclusivity, size/value validation.
- `forge-core::memory`: borrowed native KV/memory sequence surgery, position
  shifts/scaling with model-specific guards (MROPE/IMROPE, DeepSeek-V4), owned
  `State`/`SeqState` byte snapshots.
- `forge-core::tokenizer`: borrowed-model vocab API, encode/decode options,
  vocab type/attrs/special tokens, explicit checks for native asserts (NONE
  vocab, missing special ids, token-id bounds). Supports native vocab types but
  live fixtures cover SPM and one small default BPE case.
- `forge-core::sampler`: owned sampler chain with greedy/dist/top-k/top-p/
  min-p/temp; deterministic seed reset and `apply`-based sampling over owned
  logits. Penalties/grammar/mirostat/etc. are deliberately unbound.
- `forge-core::gguf`: payload-lazy, safe-Rust structural inspector (versions
  2–3 only), bounded allocations, checked metadata types/arrays, duplicate
  rejection, tensor geometry/alignment/offset checks, absolute file ranges;
  never touches native code. Strictly aligned to the pinned reader, not a
  replacement for RAMforge's richer parser.
- `forge-core::residency` / `residency_experiment`: lifetime contract types and
  explicit `ResidencyError`; isolated Linux temp-file mapping experiment
  harness with bounded cycles/pages and explicit transition outcomes.
- `forge-core::reference`: frozen scalar validation oracles released as a
  **public** module (`pub mod reference`), compiled into the crate but never on
  an execution path; includes dead public `reference::checkpoint` and dead
  `QWEN25_DIAGNOSTIC_*` constants in `model.rs`.
- `forge-core/src/{attention,kv,checkpoint,shape,ops}.rs`: **five orphaned
  source files** not referenced by `lib.rs` or any `mod`/`path` declaration.
  They are pre-pivot leftovers (different from the active `reference/` copies)
  and are not compiled or tested.

### 3.2 Public API and interfaces

The public API is idiomatic, ownership-oriented and exposes no raw native
pointers (verified by inspection of public signatures). Strengths:

- `#[non_exhaustive]` on option structs intended to grow
  (`ModelOptions`, `ContextOptions`, `EncodeOptions`, `DecodeOptions`,
  `SampleConfig`).
- Owned copies for logits/embeddings/states/metadata; borrowed handles carry
  explicit lifetimes (`Tokenizer<'model>`, `Memory<'a>`, `Graph<'t>`,
  `Plan<'a>`, `BufferType<'a>`).
- `Drop` ordering documented and deliberate (e.g. `Tensor` field order keeps
  buffer owners alive before backend; `Context` keeps model share).
- Native failures map to explicit `Error`/`ResidencyError`/`StagingError`
  rather than panics in normal code (only one deliberate `unreachable!` in
  `model.rs:477` for a logically impossible arm; no `unwrap`/`expect`/`panic!`
  found in non-test source outside that arm).
- `Context::decode` and `BatchBuilder` pre-validate documented native abort
  sites; `Memory` validates per-operation sequence bounds (including
  DeepSeek-V4 strict unified bound); tokenizer validates per-token ids and
  special-token requirements.

Weaknesses:

- `Error` is a single `pub struct Error(pub String)` with 13 string prefix
  constructors. There are no machine-readable error categories/codes/sources;
  RAMforge has already had to define its own adapter-side error enum.
- The API surface is broad (~540 public declarations), including internal
  research/validation helpers and experimental CUDA-specific lifecycle methods.
  Stable vs experimental API is not declared.
- No feature flags: CUDA staging/C++ compilation and `reference/` oracles are
  always built; no platform/feature matrix; no `rust-version` (MSRV).
- All core handles are `!Send + !Sync` by construction (`Rc`/raw pointers);
  `forge-staging::Engine`/`StagingBuffer` are auto-`Send + Sync` through
  `Arc`/`u64` handles, with native global-mutex serialization. The concurrency
  model is therefore single-thread ownership for model/context/tensor work,
  global serialization for staging calls.
- `Buffer`/`BufferType` have no tensor-attachment or explicit placement path;
  they are facts + allocation handles only.
- `DeviceInfo::props` returns `Result<DeviceProps, crate::error::Error>`
  instead of the crate `Result` alias (cosmetic inconsistency).

### 3.3 Data structures and execution flows

- **CPU inference:** `Model::load_with_options` → `Context::open` (effective
  values read back) → `BatchBuilder::{new,push,...}.build()` →
  `Context::decode(&Batch)` → `Context::logits(index)` / `embeddings(...)` →
  `SamplerChain::sample(logits)` → next token. Verified by unit/integration
  tests and recorded real-model evidence (`llama`, `qwen2`, `gptneox`).
- **Tensor eager execution:** `Tensor::from_*/empty` →
  `runtime::{add,...,concat}` builds a scratch ggml context/graph, computes on
  the owning backend, returns a result tensor retaining ancestors' contexts/
  buffers. `Graph` collects multi-output tensors for one backend; `Plan` is
  CPU-only and reusable.
- **Observation paths:** optional scheduler `cb_eval` trace records bounded
  events; optional CPU node-dispatch observer records dispatch-start events
  with bounded storage/drop accounting; optional `mincore` sampling records
  page state with bounded budget/range merging/adaptive cache; optional MoE
  expert-routing observation copies `ffn_moe_topk-<layer>` first-token data on
  CPU. These are diagnostic/observability paths, not inference requirements.
- **Residency/staging path:** native patched context tracks graph phase/
  invalidation/quiescence; contexts/backends share execution gate; model/page
  release and tensor range release use `madvise`; CUDA staging allocates
  independent buffers per layer, exposes tensor device pointers for caller
  writes, substitutes graph sources after invalidation, and supports bounded
  pool reuse + standby cache + pending/delta commit. `forge-staging` supplies
  pinned/pageable/device buffers, async copies, direct positional fd reads and
  external-pointer batch H2D. Normal inference does not use this staging path.

### 3.4 Configuration and extensibility

- Configuration is explicit Rust structs/enums; no config files, environment
  variables in runtime API (build scripts use `FORGE_LLAMA_DIR` /
  `FORGE_LLAMA_BUILD_DIR`, staging dynamically loads CUDA driver).
- Backend selection is native-build-driven; Rust enumerates whatever registry
  is loaded and opens devices by registry index.
- Extensibility hooks available today: device discovery/caps/`supports_op`,
  backend handles, graph/tensor primitives, model/context/batch controls,
  tokenizer/sampler primitives, arbitrary callback-free instrumentation via
  documented observer/trace options, staging transfer APIs.
- Main extensibility limitations: no scheduler graphs across backends, no
  events/async APIs exposed to Rust for ggml graphs (only internal staging
  async copy), no explicit buffer-type selection/overrides, no abort
  callback/cancellation surface, no plugin/backend-neutral staging abstraction,
  no custom sampler vtable, and no public feature gating.

### 3.5 Resource, lifecycle, error and safety model

- Ownership is predominantly RAII with clear `Drop` semantics; model/context
  share lifetimes are correct; tensor history DAG prevents use-after-free of
  views/results; batch pointer stability is reasoned; staging handles keep
  engine alive and refuse release while in-flight (`Busy`) / double release /
  invalid ranges.
- Native execution gate prevents page release while contexts have in-flight
  async work (`ResidencyError::Busy`), but deliberately does not claim future
  reuse safety/intra-decode eviction.
- Safety residuals are documented rather than hidden: C++ OOM throws across
  C ABI in constructor paths, malformed-vocab native throws, debug-vs-release
  NULL/abort contracts for some `_ith` getters, upstream-dependent assert
  surfaces. These are accepted residual risks; no unsafe outside FFI wrappers
  and no public raw pointers.
- Reliability issue observed in staging: a CUDA submission failure marks the
  whole engine `usable = false`; cancellation of an in-flight copy is refused
  as `Busy` (safe, but means no bounded cancellation path). Staging native
  compiles with `warnings(false)` and uses a single global mutex for all
  engines/transfers.
- Observability: `set_log_quiet` is a process-global boolean log sink; no
  structured logging/tracing hooks; bounded in-memory trace/dispatch/routing
  summaries; staging stats and lifecycle counters; memory breakdown bridge;
  no performance timer/counter API beyond staging reports and observer events.

### 3.6 Security, isolation and trust boundaries

- Trust boundary is explicit: untrusted model files → safe GGUF inspector
  (bounded, strict) and native libllama loader; untrusted FFI → private unsafe
  wrappers with precondition checks; no public raw pointers or `Send`/`Sync`
  escapes from core handles.
- `forge-staging` accepts external device pointers (`submit_to_device_ptr`,
  batch variant); ownership/lifetime is documented as caller responsibility,
  with no pointer validation possible at this layer. Handle tables are
  process-global and serialized by a mutex.
- Dynamic loading of `libcuda.so` is local and fail-closed (`Unsupported`);
  no network access, no process sandboxing, no file-write primitives in
  runtime API (only `residency_experiment` creates temp files and
  `scripts/make-tiny-gguf.py` generates fixtures).
- Native patch is tracked and pin-verified; no upstream source vendored.
- `forge-sys/build.rs` validates required patched symbols only if `llama.h` is
  present; it does not verify `sizeof`/offsets of C structs against the actual
  native headers at build time (Rust layout tests are self-consistency checks,
  not an ABI comparison against the pinned C headers). Reproducible native
  setup currently covers CPU/CUDA only.

---

## 4. Implemented capabilities and maturity

Legend: **Mature** = implemented, exercised by automated tests in default CPU
run and suitable for downstream use; **Validated (recorded/opt-in)** =
implemented and tested, but hardware/real-model coverage requires opt-in
artifacts; **Experimental/Prototype** = implemented for specific experiments,
partially validated, or API shape still evolving; **Documented-only/Inactive**
= docs/placeholder or not wired into an execution path.

| Component | What it actually does | Maturity | Evidence / limits |
|---|---|---|---|
| FFI boundary (`forge-sys`) | Hand-written bindings to ggml/libllama, repr(C) params, constants, layout tests | Mature for bound surface | 10 layout tests; manual sync required on pin bump; no C-header ABI verification |
| Device/backend discovery | Registry load, device snapshots/caps/props, `supports_op` probes, CPU/device backend open, CPU thread count, sync | Mature CPU; GPU path source-audited/recorded | CPU test run; CUDA runtime unavailable now |
| Tensor/runtime ops | Owned ggml tensors, views/reshape/cont/transpose/permute/cast, eager F32 ops, validation vs native asserts | Mature for supported subset | 19 quant_backend_graph + tensor tests; only F32 compute ops; quantized ops limited to cast/get_rows |
| Graph/Plan | Multi-output single-backend graph, CPU reusable plan, node introspection, capacity bounds | Mature CPU | Graph tests; CPU-only plans; no sched graphs |
| Model loading/metadata | libllama model load/options, metadata getters, mmap/mlock/no-prefetch, offload options, tensor storage/mappings, page release/sample/prefetch, memory breakdown | Mature CPU; GPU/offload configuration recorded | 24 offload tests (1 GPU ignored), mapping tests; real-model fixture tests gated |
| Context/batch/KV/state | Context options, decode validation, logits/embeddings, batch builder, memory sequence ops, whole/seq state snapshots | Mature CPU | 31 context_batch + 44 kv_state tests; real-model tests gated; DSV4 fixture gated |
| Tokenizer | Native vocab encode/decode, token metadata, special tokens, strict checks | Mature core; coverage partial | 17 tests; SPM + small BPE fixtures optional; non-SPM vocab arms source-verified |
| Sampler | Greedy/dist/top-k/top-p/min-p/temp chains, seed/reset/accept/remove | Mature subset | 13 tests; missing advanced samplers |
| GGUF inspector + quant geometry | Payload-lazy v2/v3 parser, metadata/descriptors, checked ranges; geometry for 11 formats | Mature for strict contract | 12 unit/gguf tests; v1 and Q4_1/Q5_1/Q8_1/other dtypes rejected; shared fixture contract depends on fixture/env |
| Residency contract | Model/context lifetime state, execution gate, typed errors, page release (`madvise`) | Mature Linux path; platform unsupported explicit | 4 residency tests; mapping release real-model gated; contract version 1 |
| Node-dispatch observer / mincore sampling / trace | Opt-in bounded CPU dispatch events, page sampling/cache/budget, scheduler trace, expert-routing observation | Experimental/advanced | Tests cover synthetic/fixture paths; fixture-heavy tests return early without `FORGE_TEST_MODEL`; CPU-only for routing |
| CUDA layer staging lifecycle | Native patched CUDA buffers, graph invalidation/substitution, pool/standby/pending/delta commit, staging state | Experimental/hardware-specific; recorded validation | 10 ignored staged_inference tests + prototype; requires CUDA+GPU+fixture; not runnable here; CUDA-specific API on `Context` |
| `forge-staging` transfer engine | dlopen CUDA driver, pageable/pinned/device buffers, H2D/D2H, batch external ptr, direct fd read, events/stats, sync | Experimental but tested when driver available | Tests skip early on `Unsupported`; current environment cannot load CUDA build; global mutex/process handles |
| Residency experiment harness | Isolated temp-file mapping/`mincore` transition validation | Research utility | 7 unit tests (some Linux-gated); public API; no runtime dependency |
| Frozen scalar oracles | Independent reference decoders/ops/shape/checkpoint for validation | Inactive on execution path | Unit tests; public `reference` module; `checkpoint` and QWEN placeholders have no consumers |
| Scripts/examples/tools | Native setup (CPU/CUDA), tiny GGUF generator, CUDA preflight, devices/multi_device examples, optional CUPTI tracer | Usable | `devices` CPU verified; CUDA multi_device/fixtures require external artifacts; no Vulkan script |

**Test coverage note:** the default test run reports 427 passed / 23 ignored,
but many integration tests are fixture-gated in test bodies and return early as
`ok` when `FORGE_TEST_MODEL` etc. are unset. They are not failures, but they
are also not executed coverage; a default green run should not be read as
real-model or GPU validation.

---

## 5. Missing capabilities, inconsistencies and critical weaknesses

### High priority (mandatory for a professional foundation)

1. **Green verification baseline is broken at HEAD.**
   - `cargo fmt --all -- --check` fails in `context.rs`,
     `examples/multi_device.rs`, `tests/expert_routing.rs`.
   - `cargo clippy --workspace --all-targets --locked -- -D warnings` fails on
     `clippy::needless_range_loop` in `context.rs:721`.
   - No CI or pre-commit automation prevents drift.

2. **Current-state documentation drift / contradictory claims.**
   - `README.md` "Status" still says 383 tests/3 ignored and lists streaming/
     residency control as out of scope, while staging/residency code and new
     sections exist above it.
   - `docs/PROJECT_STATE.md` is headed "As of 2026-10-30", repeats 370-test
     counts and says GPU execution is not validated/no GPU hardware, while
     its own newer sections record CUDA/Vulkan/multi-device validation.
   - `docs/NATIVE.md` says the environment builds CPU-only, while a CUDA build
     tree exists and historical CUDA validation is recorded.
   - `docs/PIVOT.md` and `docs/handoff/*` are historical and clearly dated in
     places, but documentation has no single current index distinguishing
     authoritative current state from frozen historical records.
   - `docs/POST_P6_COMPLETENESS_AUDIT.md` has a top update note but many
     detailed rows remain v3.1.2-era and contradict current code (e.g. GGUF
     ownership, CUDA staging, public item counts).

3. **Reproducible validation and fixture automation are missing.**
   - No CI matrix (CPU default, fixture-generated model tests, optional GPU).
   - Fixture-gated tests silently pass-by-return instead of being reported as
     skipped; a green default suite overstates executed coverage.
   - Tiny fixture generator needs `gguf`/`numpy` not provisioned in the repo
     environment; CUDA/Vulkan validation claims depend on external artifacts
     and missing runtime libraries. There is no Vulkan setup/build script
     despite recorded Vulkan validation.
   - No fuzz/property tests for the GGUF parser, tokenizer/state malformed
     inputs, or FFI validation boundaries.

4. **Versioning, packaging and API contract are immature.**
   - All crates at `0.1.0`; no tags/releases; RAMforge pins a raw git revision
     (`631cbae`, four documentation/examples commits behind `f78b690`; no API
     difference in those four commits).
   - No MSRV/`rust-version`, no crate descriptions on `forge-core`/`forge-sys`,
     no features (CUDA staging/C++ build cannot be opted out), no CHANGELOG,
     no API stability/experimental classification, no semver policy.
   - `Error(pub String)` lacks structured error kinds; public surface includes
     dead/validation-only API (`QWEN25_DIAGNOSTIC_*`, `reference::checkpoint`).

5. **Modularity and boundary leakage.**
   - `context.rs` is a 3,672-line monolith; it mixes decoder lifecycle,
     callbacks/observers, device memory sampling, and CUDA staging lifecycle
     methods. This makes review, testing, and future backend additions harder.
   - CUDA-specific names and assumptions (`stage_layer_cuda`,
     `llama_context_stage_layer_cuda`, `GPU` position) sit directly on the
     generic `Context`/native patch; non-CUDA GPU backends cannot use this
     staging abstraction.
   - `forge-staging` is CUDA-driver-specific and uses one process-global mutex +
     global handle maps; it is not a backend-neutral transfer/memory
     abstraction. `Buffer`/`BufferType` are not wired to tensor placement.

### Medium priority (architecture/robustness debt)

6. **Native ABI/pin hardening.** Manual FFI declarations and Rust-side layout
   tests do not verify struct layout against the pinned C headers at build
   time; `forge-sys/build.rs` checks required patched symbols only when the
   header file exists. The 2,899-line patch needs a documented pin-bump audit
   procedure and contract tests against upstream headers/layout.

7. **Advanced execution primitives not bound:** multi-backend scheduler graphs
   (`ggml_backend_sched_*`), events + async compute/copy on ggml graphs,
   explicit buffer types/`buffer_from_host_ptr`/`tensor_buft_overrides`,
   abort callback/cancellation, performance/timers/system-info diagnostics,
   graph scratch query, device-resident state `_ext` APIs. These are not
   required for RAMforge's currently designed synchronous flows, but are
   required for future multi-device/async/out-of-core designs.

8. **Concurrency limitations.** Core handles are `!Send + !Sync`; there is no
   thread-safe or async execution model; staging serializes all calls on one
   global mutex. Any future concurrent serving/Studio orchestration must
   either remain process-based (RAMforge supervisor) or forgeCORE must define
   a safe ownership/concurrency contract.

9. **Dead/orphaned and inactive components.** Five uncompiled pre-pivot files
   in `src/` (`attention.rs`, `kv.rs`, `checkpoint.rs`, `shape.rs`, `ops.rs`);
   public frozen oracles with no consumers (`reference::checkpoint`), QWEN
   diagnostic constants, unwired `Buffer`, and research-only
   `residency_experiment`. Keep/archive/feature-gate deliberately after review;
   do not delete blindly.

10. **Optional capability gaps** (not currently blocking): wider sampler set
    (penalties/grammar/mirostat/etc.), tokenizer streaming byte decode/FIM
    helpers, more eager ops/quantized ops, more pre-1/v1 and Q4_1/Q5_1/Q8_1/IQ
    dtype inspection support, chat templates (policy/application layer, likely
    RAMforge/Studio), custom split model loading, model authoring/quantization
    APIs.

---

## 6. Ecosystem compatibility

- **Dependency direction is respected:** `forgeCORE` does not reference
  RAMforge or Studio code/dependencies in Rust or build scripts. RAMforge uses
  `forge-core` through its Cargo git pin and public safe API; it parses GGUF
  itself in `ramforge-core` (deliberate split documented in
  `docs/GGUF_OWNERSHIP.md`); it does not call `forge-sys` directly. Studio
  accesses RAMforge only indirectly; no direct forgeCORE coupling.
- **RAMforge's consumed surface:** model/context/batch/decode/logits,
  tokenizer/sampler primitives, device facts/backends, offload/load options,
  memory/state primitives, trace/node-dispatch/routing observation, page
  release/sampling, and CUDA staging lifecycle through its adapter
  (`crates/ramforge-runtime/src/forgecore.rs`). The adapter already maps
  forgeCORE's string error into typed `ForgeCoreAdapterError` categories.
- **Pin status:** RAMforge pins forgeCORE `631cbae`. Commit range
  `631cbae..f78b690` contains only device-capability documentation, examples,
  validation notes and README ecosystem text — no Rust API change — so the
  current pin is API-compatible with HEAD. Future updates should prefer
  tagged releases/contract checks over ad-hoc revision bumps.
- **Boundary assessment:** responsibilities are conceptually clear and mostly
  enforced: forgeCORE owns native wrappers/ABI/ownership/handles/device/
  context/graph primitives/facts; RAMforge owns policy, planning, residency
  orchestration, scheduling, budgets, CLI, supervision; Studio owns model
  engineering workflows and must not access forgeCORE directly.
- **Coupling risks:** the advanced CUDA staging/residency/observer APIs are
  RAMforge-campaign-driven features living in forgeCORE's public generic
  surface. They are legitimate native-level primitives, but they are
  CUDA/pin/model-name-specific and should be clearly separated as experimental
  or backend-specific extensions so they do not define the stable core
  contract. The GGUF dual-reader split is documented but consolidation decision
  remains a follow-up; duplication is currently intentional and isolated.
- **Contract gaps:** no version negotiation beyond `RESIDENCY_CONTRACT_VERSION`,
  no published API schema/compatibility test in CI, no formal release tags,
  no feature/backend capability matrix documented per public item.

Detailed responsibility/interface assessment is in
[`docs/INTEGRATION.md`](../INTEGRATION.md). Verified remediation sequence is in
[`docs/roadmap/FORGECORE_DEVELOPMENT_ROADMAP.md`](../roadmap/FORGECORE_DEVELOPMENT_ROADMAP.md).

---

## 7. Professional maturity assessment

**Strengths**

- Exceptional care around unsafe FFI boundaries: SAFETY comments, no raw
  pointers in public API, no unwrap/expect/panic in normal non-test paths,
  substantial native-abort precondition auditing, bounded buffers/records.
- Correct and deliberate ownership/RAII design (model/context sharing, tensor
  history DAG, batch pointer stability, staging handle lifetimes).
- Reproducible native pin by tag + SHA; tracked patch; no vendored upstream
  source; clear licensing/attribution.
- Evidence-oriented culture: phase reports, abort/validation harnesses,
  explicit distinctions between measured/planned/unknown facts, honest
  residency limitations (no overclaiming intra-decode eviction).
- Broad automated CPU test suite (427 passing default tests), multiple
  examples/scripts, useful diagnostic/observability primitives.

**Weaknesses against professional/research infrastructure expectations**

- **Release engineering:** no CI, no tags/releases, no semver/MSRV/features/
  changelog; current lint/format baseline is red; pinned downstream uses raw
  git revisions.
- **API design:** broad public surface without stable/experimental boundary;
  string-only error type; CUDA-specific methods on generic Context; large
  monolithic module; dead/orphan public artifacts.
- **Verification rigor:** fixture/GPU tests not automated and silently
  pass-by-skip without env; hardware validation not reproducible in current
  environment; no fuzzing/property-based testing of parsers/FFI guards.
- **Extensibility:** single-backend linear graphs, CPU-only reusable plans,
  no backend-neutral staging/transfer abstraction, no async/events/buft
  selection/abort surface, global staging mutex.
- **Documentation governance:** rich historical record but no current index or
  freshness discipline; README/PROJECT_STATE/NATIVE contradict implemented
  state.
- **Research reproducibility:** strong qualitative reports but no automated
  golden/external-oracle regression harness or recorded `cargo`/environment
  manifest tied to test commands.

Overall: **high-quality engineering research codebase with a solid CPU core;
professionalization and extensibility work remain**, and should proceed in the
roadmap order rather than via a rewrite.
