# FC-N3.5-01 — Provider operation timing, transfer lifetime observation and atomic decode safety

**Date:** 2026-12-27
**Repository:** forgeCORE (`NeonMC23/forgeCORE`)
**Baseline public `main`:** `fce6ffce74214aef90be996d4854395aaf85ca02`
**Branch:** `campaign/provider-operation-observation-atomicity`
**Implementation commit:** `6b2714af24ca3cf8fe03eb676a1057554c8417a6`
**Public API contract assertion commit:** `3b7edfde39622720c614d4b03771ffb008cb9b5c`
**Docs/evidence commit:** separate commit on the same branch; normal
fast-forward publication to `main` when ready.
**Status:** Implementation complete for the additive Rust observation contract;
**compilation, tests, benchmarks, hardware checks and validation scripts were
NOT EXECUTED in this campaign** at explicit task direction. All validation is
deferred; **manual validation NOT TESTED**. Evidence class for this report is
source inspection + contract documentation only.

## 1. Problem established from repository and Hub inspection

The current forgeCORE public baseline (`fce6ffce`) owns native resource
lifetime/safety/transfer facts, but RAMforge's FC-N3.5-01 provider handoff
([issue #19](https://github.com/NeonMC23/forgeCORE/issues/19), published from
RAMforge N3.5) recorded concrete missing provider facts:

- `Context::decode` has no phase timing; `Context::synchronize` is void and a
  no-op after quarantine; a decode failure requires a separate safety read to
  learn quarantine/recovery state (`Context::decode` and
  `Context::synchronize` in `crates/forge-core/src/context.rs`).
- `GpuExpertTransferStats` reports lifetime counters/bytes and bounded 64-entry
  history, but no lifetime wait/duration totals distinct from bounded-history
  sums; `GpuExpertTransferSnapshot` has `wait_ns`/`duration_ns` without an
  explicit unavailable-phase view; retained failed jobs have counters/failure
  record but no explicit cleanup/recovery status (`expert_transfer.rs`).
- `GpuExpertTransferLifetimeObservation`, per-job phase observations, atomic
  decode failure+safety observation and `decode_observed`/`synchronize_observed`
  did not exist.

Other open/roadmap candidates were evaluated before choosing this campaign:

- **Issue #14** (ExpertStreaming registration ordering/cleanup) was already
  implemented and published by FC-N14/FC-N15 (`87c1a6f`, `298539d`); the open
  item awaits independent closure review, not a new implementation.
- **Issue #20** (native MoE cache residency/telemetry) requires changing the
  private native `llama-moe-cache` implementation or exposing new provider ABI;
  it cannot be delivered honestly as a Rust-only observation and would require
  separately authorized native/patch work and hardware validation.
- **R16/R17 roadmap workstreams** are broad proposed directions without a single
  concrete current consumer contract; implementing them without tests/evidence
  would be speculative. Issue #19 is a concrete cross-repository handoff whose
  requested provider facts can be added additively without changing native
  upstream dependencies, ABI or contract version 1 semantics.

## 2. Architectural rationale / ownership boundary

The new capability stays strictly inside forgeCORE's native resource-management
foundation:

- **forgeCORE** supplies provider-measured wrapper operation timing, atomic
  context safety observations after decode/synchronize, and authoritative
  provider transfer lifetime/phase/retained-failure facts.
- **RAMforge** remains responsible for policy, budgets, scheduling, placement,
  caching and recovery decisions; the new APIs do not encode any runtime
  policy or model-specific behavior.
- No RAMforge or Studio dependency was added; no RAMforge/Studio source was
  modified (only public state read for handoff context).
- No native upstream, patch, manifest, CUDA artifact or C ABI change is made.

## 3. Implementation

### 3.1 Context observation (`crates/forge-core/src/context.rs`, `lib.rs`)

Added additive contract `CONTEXT_OPERATION_OBSERVATION_CONTRACT_VERSION = 1` and
non-exhaustive public types:

- `ContextTimingSource::ForgeCoreWrapperClock` (explicitly wrapper clock, not a
  CUDA event/kernel timer).
- `DecodeTiming { contract_version, decode_total_ns, native_decode_call_ns,
  native_synchronize_ns, logits_copy_ns, batch_build_ns, source }`.
- `DecodeObservation { contract_version, timing, safety, succeeded }`.
- `DecodeFailure { error, observation }` implementing `Display`/`Error`.
- `SynchronizeObservation { contract_version, synchronize_performed,
  synchronize_total_ns, native_synchronize_call_ns, source, safety }`.

Methods:

- `Context::decode_observed(&Batch) -> Result<DecodeObservation, DecodeFailure>`:
  calls the shared internal decode implementation, measures wrapper total and
  native `llama_decode` call when invoked, captures `safety_observation()`
  immediately afterward, returns success observation or `DecodeFailure` with
  the original `Error` and the same-boundary safety observation. Unavailable
  phases are explicit `None` (`batch_build_ns`, `logits_copy_ns`,
  `native_synchronize_ns`). `native_decode_call_ns` is `None` when validation
  rejects before native call. Invariant: explicit native call time <= wrapper
  total.
- `Context::synchronize_observed() -> SynchronizeObservation`: performs the
  same quarantine gate and native call as `synchronize`, reports whether the
  native call ran, wrapper/native timing, and immediate safety observation.
- Existing `decode` and `synchronize` keep their signatures and behavior; they
  call the shared implementation with no timing accumulator (`measure=false`)
  so no clock call is added on those paths.

### 3.2 Expert-transfer observation (`crates/forge-core/src/gpu/expert_transfer.rs`, `lib.rs`)

Added `GPU_EXPERT_TRANSFER_OBSERVATION_CONTRACT_VERSION = 1` and non-exhaustive
public types:

- `GpuExpertTransferLifetimeObservation`: runtime epoch, all lifetime
  counters/bytes, inflight/unresolved/retained-failed counts,
  `retained_failure_recovery` (`ProcessRestart` when retained failures exist),
  `retained_failure_cleanup_supported: false`, lifetime wait/duration totals
  (all terminal jobs including evicted history), bounded-history capacity/
  entries/evictions and history-only wait/duration totals.
- `GpuExpertTransferPhaseObservation`: job identity/state, explicit
  `queue_ns = None` (native exposes no queue interval), `copy_ns`/`completion_wait_ns`
  populated from provider duration/wait only when `Completed`, raw provider
  wait/duration fields. Pending/failed jobs expose `None` completion phases.
- `GpuRuntime::expert_transfer_lifetime_observation()`: read-only, available
  after safety latch, recomputes bounded-history sums separately from
  monotonically accumulated lifetime totals.
- `GpuExpertTransferJob::phase_observation()`: read-only per-job view.

Internal `ExpertTransferRuntimeState` now accumulates `lifetime_wait_ns_total`
and `lifetime_duration_ns_total` at terminal completion/failure (saturating),
including jobs later evicted from bounded history. Existing
`GPU_EXPERT_TRANSFER_CONTRACT_VERSION = 1`, `GpuExpertTransferStats`,
`GpuExpertTransferSnapshot`, lifecycle/retention/shutdown semantics and native
calls are unchanged.

### 3.3 Tests added (source only; NOT EXECUTED)

- `context::tests::observed_decode_and_synchronize_expose_atomic_safety_and_explicit_unavailable_phases`:
  CPU `tiny-llama` decode observation success, unavailable phases, timing
  invariant, synchronize observation, preflight-rejected oversized batch
  returning `DecodeFailure` with original error prefix and healthy atomic
  safety observation.
- `gpu::expert_transfer::tests::synthetic_lifetime_observation_distinguishes_lifetime_history_and_phase_splits`:
  synthetic pending/completed phase fields, >64-job history eviction, lifetime
  total vs bounded-history sum distinction, retained-failure default fields,
  runtime shutdown.
- Extended `synthetic_failure_retains_and_latches_process_in_child` with
  lifetime retained-failure recovery/cleanup assertions.

## 4. Contracts affected

| Contract | Change | Compatibility |
|---|---|---|
| `CONTEXT_OPERATION_OBSERVATION_CONTRACT_VERSION = 1` | New additive contract for decode/synchronize observation | New constant/types/methods only; old `decode`/`synchronize` unchanged |
| `GPU_EXPERT_TRANSFER_OBSERVATION_CONTRACT_VERSION = 1` | New additive contract for transfer lifetime/phase/retention observation | New constant/types/methods only; old stats/snapshot/job APIs unchanged |
| `GPU_EXPERT_TRANSFER_CONTRACT_VERSION = 1` | Unchanged | Existing version-1 job semantics preserved |
| Existing public Rust APIs/error prefixes/contracts | Unchanged | No removed/renamed/reshaped item; new types are `#[non_exhaustive]` |
| Native `b13531` pin, 14-patch/30-file manifest, CUDA artifact, C ABI | Unchanged | No native patch/ABI/pin modification |
| RAMforge/Studio | Unchanged | Consumer adoption/pin bump is separate |

## 5. Risks, limitations and unverified claims

- **No execution:** formatting was applied with `rustfmt` (syntax parse only);
  no `cargo check`, build, test, clippy, rustdoc, benchmark, hardware probe or
  verification script was run. Compilation/type-checking and all test results
  are **UNVERIFIED** and may expose issues to fix in the next authorized
  validation campaign. The new tests are written but unexecuted.
- **Timing semantics:** `ContextTimingSource::ForgeCoreWrapperClock` is wrapper
  wall time, not native kernel/CUDA-event timing. `decode_total_ns` includes
  wrapper validation/bookkeeping; unavailable phases remain `None` and are not
  estimated. `Context::decode`/`synchronize` avoid clock calls, but whether the
  added pointer/field branch has measurable overhead is unmeasured.
- **Atomic safety snapshot:** observation is captured immediately after the
  call on the same single-threaded `!Send + !Sync` context; no cross-thread
  atomicity/lock-free claim is made. `synchronize` native API is void, so
  recovery depends on safety state.
- **Transfer phases:** native provider does not isolate queue/copy/completion
  timing; only provider `duration_ns`/`wait_ns` raw facts and completed-job
  mapping are exposed. Lifetime totals are runtime-epoch lifetime, not
  wall-clock timestamps; no reset API is added.
- **Retained failures:** fail-closed process-restart requirement is unchanged;
  observation explicitly says cleanup is unsupported rather than adding unsafe
  cleanup.
- **Integration:** RAMforge does not consume these new APIs yet; its pinned
  forgeCORE `fce6ffce` is unchanged. No production/performance/quality/manual
  claim is made; **manual validation NOT TESTED**.

## 6. Deferred validation requirements and exact commands

Not executed in this campaign. Run only when the user explicitly authorizes
testing/validation, using the repository's pinned native environment documented
in `docs/VERIFICATION.md`:

```sh
cargo fmt --all -- --check
cargo check --workspace --all-targets --locked
cargo test -p forge-core --lib context::tests::observed_decode_and_synchronize_expose_atomic_safety_and_explicit_unavailable_phases --locked -- --exact
cargo test -p forge-core --lib gpu::expert_transfer::tests::synthetic_lifetime_observation_distinguishes_lifetime_history_and_phase_splits --locked -- --exact
cargo test -p forge-core --lib gpu::expert_transfer::tests::synthetic_failure_retains_and_latches_process_in_child --locked -- --exact
cargo test -p forge-core --lib gpu::expert_transfer::tests --locked
cargo test -p forge-core --lib context::tests --locked
cargo test -p forge-core --test public_api_contract --locked
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked
sh scripts/verify-native-pin.sh
sh scripts/verify.sh
```

Deferred follow-up validation beyond those commands:

1. Confirm compile/type correctness and fix any issues before publication if
   validation is authorized before merge; otherwise treat code as unverified.
2. Confirm timing invariants and atomic safety observations on CPU dense, CPU
   MoE and CUDA contexts, including an injected/quarantined decode failure via
   existing child/failpoint mechanisms (first observation must show quarantine
   and fault epoch).
3. Confirm transfer lifetime totals across completion/failure, >64 history
   eviction, shutdown refusal, retained failure recovery flags, and phase fields
   pending/completed/failed.
4. Strict rustdoc/links check (`sh scripts/check-docs.sh` as applicable) and
   any verification docs update.
5. RAMforge consumer review/adoption (separate repository): map new fields into
   `ProviderSafetyObservation`, timing/transfer observations and N3.5 tests;
   update pin only after provider validation/publication and consumer
   authorization.

## 7. Git / Hub state

- Branch `campaign/provider-operation-observation-atomicity` from public main
  `fce6ffce`; implementation commit
  `6b2714af24ca3cf8fe03eb676a1057554c8417a6`, public API contract assertion
  commit `3b7edfde39622720c614d4b03771ffb008cb9b5c`; docs/evidence commit
  follows; push by normal fast-forward to public `main` when ready (no
  force/history rewrite).
- Canonical local main worktree had pre-existing unrelated local commits and a
  modified `docs/roadmap/R13_R17_NATIVE_EXECUTION_ROADMAP.md`; they were
  preserved untouched and this campaign uses an isolated worktree.
- Issue #19 and Project #6 item status are updated after publication; see Hub
  record for final commit/handoff state.
