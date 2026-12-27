# Provider operation observation contract (FC-N3.5-01, version 1)

**Date:** 2026-12-27
**Baseline:** public `main` `fce6ffce74214aef90be996d4854395aaf85ca02`; branch
`campaign/provider-operation-observation-atomicity`; implementation commit
`6b2714af24ca3cf8fe03eb676a1057554c8417a6`.
**Status:** Implemented source/API contract, **validation deferred / NOT
EXECUTED** in this campaign. No tests, benchmarks, hardware checks or validation
campaign were run. Manual validation remains **NOT TESTED**.

## 1. Problem and rationale

RAMforge's FC-N3.5-01 provider handoff
([forgeCORE issue #19](https://github.com/NeonMC23/forgeCORE/issues/19)) identified
three concrete provider-side limitations after R15/R15.1 and FC-ASYNC-01..03:

1. `Context::decode` returns no phase timing, `Context::synchronize` is a void
   API and becomes a no-op after quarantine, and a decode failure requires a
   second `safety_observation()` read to learn whether quarantine/recovery was
   entered.
2. `GpuExpertTransferStats` has lifetime counters/bytes but no lifetime
   wait/duration totals separate from the bounded 64-entry history; per-job
   snapshots carry provider wait/duration values without an explicit
   available/unavailable phase view; retained failed jobs have counters and a
   failure record but no explicit cleanup/recovery observation.
3. Consumers need structured post-operation safety observations at the same
   boundary as a failed decode/synchronize rather than inferring them from a
   later call.

This campaign addresses those limitations inside forgeCORE's ownership
boundary with additive Rust observation APIs. It deliberately does **not** add
native llama.cpp patches, C ABI functions, scheduler/overlap policy, cache
telemetry, RAMforge/Studio dependencies, or model-specific behavior.

Other open/roadmap items were evaluated and not selected for this campaign:

- Issue #14 (ExpertStreaming registration ordering/cleanup) was already
  addressed by the published FC-N14/FC-N15 changes (`87c1a6f`, `298539d`) and
  awaits independent closure review; duplicating it would not deliver a new
  capability.
- Issue #20 (native MoE-cache residency/telemetry) requires a native
  `llama-moe-cache` implementation/patch or new provider ABI to expose private
  native cache state; it cannot be implemented honestly in Rust alone and
  would require separately authorized native changes and validation.
- R16/R17 workstreams are broad proposed roadmap work without a single
  concrete near-term consumer request; issue #19 is a concrete, actionable,
  cross-repository handoff whose requested timing/accounting/atomicity can be
  delivered additively without touching the native pin.

## 2. Contracts added (all additive, version 1)

### 2.1 Context operation observation

- **Constant:** `CONTEXT_OPERATION_OBSERVATION_CONTRACT_VERSION = 1`.
- **Source:** `ContextTimingSource::ForgeCoreWrapperClock` (`#[non_exhaustive]`)
  identifies wrapper-clock measurements, not CUDA event/kernel timers.
- **Types:** `DecodeTiming`, `DecodeObservation`, `DecodeFailure`,
  `SynchronizeObservation` (all `#[non_exhaustive]`, exported at crate root).
- **`Context::decode_observed(&Batch) -> Result<DecodeObservation, DecodeFailure>`**
  - Same validation, native call, quarantine behavior and error mapping as
    existing `Context::decode`.
  - On success returns `DecodeObservation { contract_version, timing, safety, succeeded: true }`.
  - On failure returns `DecodeFailure { error, observation }` where
    `observation.succeeded == false`, `error` preserves the original `Error`
    (including its domain prefix), and `observation.safety` is the
    `GpuContextSafetyObservation` captured immediately after the call.
  - `DecodeTiming` fields:
    - `decode_total_ns`: complete wrapper wall time (validation, preflight,
      optional trace/observer setup, native call, error mapping, quarantine
      bookkeeping).
    - `native_decode_call_ns: Option<u64>`: interval around `llama_decode` when
      invoked; `None` for preflight-rejected calls.
    - `native_synchronize_ns: Option<u64>`: always `None` here because decode
      does not call native synchronize; use `synchronize_observed` separately.
    - `logits_copy_ns: Option<u64>`: always `None` here; logits are copied by
      `Context::logits`.
    - `batch_build_ns: Option<u64>`: always `None` here; batches are built by
      `BatchBuilder`.
    - `source`: wrapper clock source.
  - Invariant: `native_decode_call_ns.unwrap_or(0) <= decode_total_ns` for every
    returned observation. Unavailable phases are explicit `None`, never
    inferred or fabricated as zero.
- **`Context::synchronize_observed() -> SynchronizeObservation`**
  - Same quarantine gate as `Context::synchronize`; skips native synchronize on
    a quarantined context (`synchronize_performed == false`,
    `native_synchronize_call_ns == None`).
  - Healthy context: performs native synchronize, returns wrapper total and
    native-call interval, source, and immediate `GpuContextSafetyObservation`.
  - Native `llama_synchronize` has no status return; no failure is invented —
    `safety` is authoritative.
- **Zero-extra-timing path:** existing `Context::decode` and
  `Context::synchronize` remain unchanged in signature and behavior; `decode`
  calls the shared implementation with no timing accumulator, and
  `synchronize` calls it with `measure=false`, so neither takes a clock
  reading.

### 2.2 Expert-transfer lifetime, phase and retained-failure observation

- **Constant:** `GPU_EXPERT_TRANSFER_OBSERVATION_CONTRACT_VERSION = 1`.
- **`GpuExpertTransferLifetimeObservation`** returned by new read-only
  `GpuRuntime::expert_transfer_lifetime_observation() -> Result<..., GpuError>`
  (remains available after a safety latch, like existing read-only observations):
  - lifetime counters/bytes: submitted/completed/failed/unknown, inflight,
    unresolved, retained failed;
  - retained-failure recovery fields: `retained_failure_recovery`
    (`ProcessRestart` when any retained failed job exists, otherwise `None`),
    `retained_failure_cleanup_supported: false` (retained failed jobs cannot be
    cleared/recovered without process restart);
  - `lifetime_wait_ns_total` / `lifetime_duration_ns_total`: saturating sums of
    terminal provider-reported `wait_ns` / `duration_ns` for every terminal job
    in this runtime epoch, including entries evicted from bounded history;
  - `history_capacity` / `history_entries` / `history_evictions` and
    `history_wait_ns_total` / `history_duration_ns_total`: sums over only the
    currently retained bounded history window (can decrease on eviction).
  - Clock/reset semantics: lifetime totals are accumulated at terminal
    completion/failure observation for the runtime epoch and are never reset by
    history eviction or read-only observation; history totals are recomputed
    from the current bounded history. Provider `wait_ns`/`duration_ns` are
    native-reported durations, not wall-clock timestamps.
- **`GpuExpertTransferPhaseObservation`** returned by new read-only
  `GpuExpertTransferJob::phase_observation()`:
  - `queue_ns`: always `None` (native provider exposes no queue-entry interval);
  - `copy_ns`: provider `duration_ns` for a completed job, otherwise `None`;
  - `completion_wait_ns`: provider `wait_ns` for a completed job, otherwise
    `None`;
  - `provider_wait_ns` / `provider_duration_ns`: raw terminal/current provider
    report fields, so unavailable split phases are never inferred and raw
    values remain accessible.
- **Preserved surfaces:** `GPU_EXPERT_TRANSFER_CONTRACT_VERSION = 1`,
  `GpuExpertTransferJob` lifecycle/retention/shutdown semantics,
  `GpuExpertTransferStats`, `GpuExpertTransferSnapshot`, capabilities/history
  records and native provider contract are unchanged. The new observation is a
  separate additive view; no existing struct gains fields and no exhaustive
  enum changes.

## 3. Contracts, ABI and compatibility impact

- New Rust public types/methods/constants only; new types are
  `#[non_exhaustive]` so future additive fields are non-breaking under the
  existing pre-1.0 policy.
- No existing public Rust item was removed, renamed, reshaped or made
  mandatory; no existing error prefix, contract version, C struct layout, raw
  FFI binding, native patch, manifest hash or upstream pin changed.
- No RAMforge or Studio dependency/source change; no model/architecture-specific
  behavior.
- Consumers may adopt the additive APIs while preserving existing
  `decode`/`synchronize`/transfer-stats paths. RAMforge pin adoption remains a
  separate consumer action.

## 4. Guarantees, limitations and risks

- **Guarantees by construction:** observed decode uses the exact existing
  validation and native path; the safety observation is read immediately after
  the call returns (before returning to the caller), including after failure;
  timing totals bound phase fields; unavailable phases are `None`; existing
  zero-timing decode/synchronize paths do not take clock readings; transfer
  lifetime totals cannot be confused with bounded-history sums and retained
  failure recovery is explicit.
- **Timing scope:** measurements are forgeCORE wrapper-clock intervals around
  wrapper/native calls; they are not kernel/CUDA-event timings and do not
  measure GPU execution asynchronously. `decode_total_ns` includes wrapper
  validation/bookkeeping. `Context` remains `!Send + !Sync`; no concurrent
  context observation is claimed.
- **Unavailable phases:** batch build/logits copy are separate operations;
  native synchronize is separate; native delegate queue/copy split is not
  exposed. Those fields remain explicit `None` rather than guessed values.
- **Native synchronize:** void native API cannot return a failure; a failure
  after a native call is observable only via the safety observation, which is
  included atomically in `SynchronizeObservation`.
- **Retained failures:** `retained_failure_cleanup_supported=false` reflects the
  existing fail-closed process-restart recovery boundary; no cleanup/reset API
  is added.
- **Validation status:** this campaign did not execute compilation, tests,
  benchmarks, hardware checks or scripts. The code and new tests are
  **UNVERIFIED** until the user authorizes execution; possible compile/lint or
  runtime issues remain to be discovered. No performance/overhead, CUDA-event,
  cross-thread or consumer-integration claim is made.

## 5. Deferred validation requirements and exact commands

All commands below are **deferred and not executed** in this campaign. Run in
a dedicated validation window with the repository's pinned native environment
(`FORGE_LLAMA_DIR`, optional `FORGE_LLAMA_BUILD_DIR`, `LD_LIBRARY_PATH` via
`scripts/env.sh`/`scripts/setup-native.sh` as documented in
[`VERIFICATION.md`](VERIFICATION.md)):

```sh
# 1. Formatting and compilation
cargo fmt --all -- --check
cargo check --workspace --all-targets --locked

# 2. New targeted tests
cargo test -p forge-core --lib context::tests::observed_decode_and_synchronize_expose_atomic_safety_and_explicit_unavailable_phases --locked -- --exact
cargo test -p forge-core --lib gpu::expert_transfer::tests::synthetic_lifetime_observation_distinguishes_lifetime_history_and_phase_splits --locked -- --exact
cargo test -p forge-core --lib gpu::expert_transfer::tests::synthetic_failure_retains_and_latches_process_in_child --locked -- --exact

# 3. Related existing tests/regressions
cargo test -p forge-core --lib gpu::expert_transfer::tests --locked
cargo test -p forge-core --lib context::tests --locked
cargo test -p forge-core --test public_api_contract --locked

# 4. Workspace/lint/docs/native verification
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked
sh scripts/verify-native-pin.sh
sh scripts/verify.sh
```

Additional deferred behavioral checks (not yet automated or requiring later
consumer/hardware coordination):

- Verify `decode_observed` success timing has `native_decode_call_ns <=
  decode_total_ns`, unavailable phases are `None`, and `decode` remains
  behaviorally identical; exercise CPU dense, CPU MoE and CUDA contexts.
- Inject/observe a decode failure in a child process (or existing quarantine
  failpoints) and confirm `DecodeFailure.observation.safety` reports the exact
  quarantine/fault epoch on the first returned observation without a second
  query; confirm preflight validation failures remain healthy with `None`
  native timing.
- Verify retained failed job observation after failure, history eviction of
  terminal records, and shutdown refusal; verify `synchronize_observed` on both
  healthy and quarantined contexts.
- RAMforge consumer review/adoption (pin update, mapping the new observation
  fields into its provider observation and N3.5 tests) is a separate
  cross-repository follow-up and is not claimed here.
