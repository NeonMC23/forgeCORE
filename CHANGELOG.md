# Changelog

All notable changes to forgeCORE are recorded here. The crate versions are kept
in lockstep at `0.1.0` until the first release tag is created; see
[`docs/API_COMPATIBILITY.md`](docs/API_COMPATIBILITY.md) for the compatibility
and release policy.

## Unreleased — R11.8 unified native streaming execution (2026-12-17)

### Added

- Unified native CPU streaming resource contract (`STREAMING_CONTRACT_VERSION = 1`)
  covering dynamically bound routed-expert slices, external dense weight
  matrices and existing R11.7 external paged-KV blocks.
- Native patch 0007 (`patches/0007-streaming-execution-resources.patch`) and
  updated `patches/native-manifest.json` (7-patch series, 24 changed-file
  hashes): model-scoped resource registry/bindings, external dense `MUL_MAT`
  pointer override in generic/llamafile/IQP CPU paths, callback-scoped expert
  mutation gate, dense rank-2/name/layout/size/alignment validation, unified
  resource/state C ABI and paged-KV per-block atomic read/write counters.
- Safe Rust API in `forge_core::streaming` and `Context`: `StreamingError`,
  64-byte-aligned `StreamingHostBuffer` with model-owned lifetime,
  `StreamingResourceKind`, `StreamingPlacement`,
  `StreamingResourceObservation`, `StreamingBindOutcome`,
  `StreamingExecutionState`, `StreamingExpertHandler`, callback-scoped
  `StreamingExecution`, and `Context::{streaming_register_resource,
  streaming_register_dense_buffer, streaming_register_expert_buffer,
  streaming_bind_resource, streaming_bind_dense_buffer,
  streaming_bind_expert_resource, streaming_unbind_resource,
  streaming_unregister_resource, streaming_resources, streaming_state,
  streaming_resource_bytes, set_streaming_expert_demand_handler,
  clear_streaming_expert_demand_handler}`. Failed/panicked demand callbacks
  roll back registered resources; release completion/cancel/failure/panic
  retires remaining window resources automatically.
- `forge-sys` ABI mirrors, compile-time header probe constants and layout tests
  for all streaming structs/enums/functions; contract-version/export checks in
  `public_api_contract`.
- Deterministic `streaming_execution` integration tests (10), opt-in real
  `streaming_native_real` and `streaming_expert_native_real` tests, and
  machine-readable `streaming_native_bench` example/JSON benchmark.
- Documentation: `docs/STREAMING_EXECUTION.md`,
  `docs/RAMFORGE_STREAMING_EXECUTION_CONTRACT.md`, updated paged-KV/expert/
  API/integration/project-state/verification/roadmap/native-maintenance docs
  and evidence under `docs/evidence/R11_8_STREAMING_EXECUTION/`.

### Validation

- Local real Qwen2.5-1.5B-Instruct Q4_0 dense external layer matrix parity
  `0.0`, zeroed external diff `2.740715981`, combined dense external + external
  paged KV four-case parity `0.000000000` with zero copied bytes.
- Local real DeepSeek-Coder-V2-Lite-Instruct Q4_K_M dynamic expert streaming
  parity `0.0`, 52 windows / 1290 native consumptions / zero copied bytes;
  zeroed first MoE layer external diff `15.349809647`.
- R11.4 expert, R11.6 copy-bridge and R11.7 paged-KV suites remain green; CPU
  only with no GPU/device/async/all-three-model claims.

## Unreleased — R11.7 native external paged KV execution (2026-12-17)

### Added

- Native CPU external paged-KV execution in the patched pinned llama.cpp/ggml
  root: opt-in `llama_context_params.paged_kv`, metadata-only KV cache (no
  internal contiguous KV buffer allocation), external host block registry,
  per-sequence logical-to-physical block tables, direct external-block K/V store
  and paged-attention graph custom ops, completion/busy gating, generation/stale
  validation, shared-prefix/COW/immutable rejection, truncation and explicit
  unsupported-model/config errors.
- forgeCORE safe API: `ContextOptions::paged_kv`;
  `PagedKvHostBytes`, `PagedKvExecutionBlock`, `PagedKvExecutionState`,
  `PagedKvSequenceInfo`; `Context::{paged_kv_enabled, paged_kv_configure,
  paged_kv_register_blocks, paged_kv_unregister_block, paged_kv_set_sequence,
  paged_kv_remove_sequence, paged_kv_sequence_info, paged_kv_copy_block,
  paged_kv_execution_state}`; `PagedKvError::NativeStatus`; updated
  `PagedKvCapabilities` truthful native-flag. Existing R11.6 descriptors/table
  and `export_paged_kv`/`import_paged_kv`/`observe_paged_kv` copy-bridge APIs
  are preserved.
- Native patch series maintenance system: replaced the single monolith with
  six ordered patches, added `patches/native-manifest.json` (pin, hashes,
  changed-file hashes), `scripts/native_patches.py` apply/verify commands,
  clean-checkout series replay verification, and
  `docs/NATIVE_BACKEND_MAINTENANCE.md`.
- Deterministic tests `crates/forge-core/tests/paged_kv_execution.rs` (parity
  F32/F16/BF16 flash/no-flash, block boundaries, multiple sequences, shared
  prefix/COW, immutable blocks, truncation, stale generations, failure recovery,
  in-flight/refcount/double-release lifecycle, block-table consumption,
  unsupported configs), opt-in real validation
  `crates/forge-core/tests/paged_kv_native_real.rs`, and benchmark
  `examples/paged_kv_native_bench.rs`.
- Read-only RAMforge adapter contract
  `docs/RAMFORGE_PAGED_KV_INTEGRATION_CONTRACT.md` (no RAMforge changes).
- Machine-readable R11.7 evidence under `docs/evidence/R11_7_PAGED_KV/`.

### Validation

- R11.7 deterministic and R11.6 regression suites pass in the default CPU
  workspace test run.
- Local Qwen2.5-1.5B-Instruct Q4_0 CPU validation over `paged_kv_native_real`
  matched contiguous prompt/next logits with max abs diff `0.000000000` for
  flash-f16, flash-f32, noflash-f16 and noflash-f32; fresh native build and
  manifest series verification pass.
- R11.4 expert-boundary and R11.2/R11.6 residency/copy-bridge tests remain
  green. GPU/CUDA paged execution, quantized KV and device KV tiers remain
  explicit non-claims.

## Unreleased — foundation consolidation (2026-12-16)

### Added

- Expert boundary and static MoE host-slab placement (R11.3):
  routed/shared expert tensor classification, atomic routed slice bind/unbind
  with binding generations and observed consume counters, pre-layer actual
  routed-expert demand/release callbacks, clean abort/cancel handling, and
  lifecycle/event observation (CPU host placement only).
- Header-derived ABI verification in `forge-sys/build.rs`: unconditional pinned
  header/symbol checks, a C probe compiled against the actual headers, and
  compile-time Rust assertions for every mirrored `#[repr(C)]` struct and bound
  enum constant.
- `Context` modularization into focused internal modules:
  `context/trace.rs`, `context/dispatch.rs`, `context/staging.rs`, and
  `context/expert.rs`, preserving the public `forge_core::context` paths.
- Workspace package metadata, MSRV policy (`1.88`), compatibility policy,
  public API contract test, and this changelog.
- R11.6 paged-KV boundary (`forge_core::paged_kv`): provider-neutral layout,
  block-table, generation/COW validation, capability/observation types and
  explicit synchronous native sequence-state export/import bridge
  (`Context::{export_paged_kv, import_paged_kv, observe_paged_kv}`) for
  caller-owned host paged blocks. Does **not** implement native PagedAttention;
  native attention remains contiguous and the blocker/native extension is
  documented in `docs/PAGED_KV.md`.

### Fixed / hardened

- Native expert-boundary FFI entry points catch C++ allocation/length/other
  exceptions instead of unwinding across the C ABI.
- Atomic expert bind pre-allocates slot tables and reserves binding storage
  before any model state change, preventing partial commit on allocation
  failure.
- Out-of-range expert tensor descriptor queries return an explicit error
  instead of indexing past the shared-tensor vector.
- Demand-node parsing bounds selections, validates tensor stride/alignment, and
  guards allocation failures/path exceptions inside scheduler callbacks.
- Callback-scoped expert binding is restricted to the sole active and
  in-flight context; cross-context binding and observer mutation while busy are
  rejected with `ERR_BUSY`.
- Event sequence numbering is consistent on callback-validation failures.
- Context option documentation was reattached to `ContextOptions`.
- Residency experiments now create the configured directory and missing
  parents before inspecting storage; creation failures are explicit I/O
  errors and `statfs` inspection failures are explicit observation errors
  instead of silently reporting `Unknown`. Regression tests use unique
  temporary directories and no longer depend on pre-existing `/var/tmp`
  experiment directories.

### Validation

- R11.6 deterministic `paged_kv` tests cover F16/flash and F32/transposed-V
  roundtrips, truncate/re-append, COW, validation/no-partial-write,
  import/capacity-failure recovery and empty sequences; opt-in Qwen2.5-1.5B
  validation matched contiguous logits with zero max abs diff; JSON benchmark
  and real evidence live under `docs/evidence/R11_6_PAGED_KV/`.
- Deterministic CPU tests cover static placement, binding atomicity, consume
  proof, demand ordering, failure/retry, panic/release failure, cancellation,
  callback-scoped binding exclusivity, context teardown/model unload, and raw
  FFI invalid-input rejection.
- Real DeepSeek-Coder-V2-Lite validation is retained in RAMforge's opt-in
  reference harness (see `docs/EXPERT_BOUNDARY.md`).
