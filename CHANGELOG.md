# Changelog

All notable changes to forgeCORE are recorded here. The crate versions are kept
in lockstep at `0.1.0` until the first release tag is created; see
[`docs/API_COMPATIBILITY.md`](docs/API_COMPATIBILITY.md) for the compatibility
and release policy.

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
