# NIGHT-DYNAMIC-EXPERT-2026-12-19 — forgeCORE expert-streaming audit and evidence

Campaign: **NIGHT-DYNAMIC-EXPERT — RAMforge × forgeCORE** (`NIGHT-DYNAMIC-EXPERT-2026-12-19`).  
Repository: `NeonMC23/forgeCORE`.  
Public base: `c114752cad44bd668003b22e88de6dd0537f2d0b` (R15/R15.1 + roadmap published).  
RAMforge pin: `52dd15a949915c27042aa3f603487ee4bf8dffba` (unchanged; no adoption claim).  
forgeCORE handoff issue: https://github.com/NeonMC23/forgeCORE/issues/1  
Follow-up proposed contract (not implemented): https://github.com/NeonMC23/forgeCORE/issues/2

## Scope and changes

This campaign audited the actual R11.8 CPU callback-scoped expert-streaming and
R12.3 quiescent-boundary CUDA external-expert contracts and made only focused,
backward-compatible changes justified by gaps:

- `e6ab431` — `fix(cuda): preserve model expert consumption counts on release`:
  `ContextGpuExpertStreaming::release_expert_buffer` and
  `release_expert_buffer_with_completion` now call `sync_from_native` before
  native unregister. Native model-level `expert_data` consumption counters are
  removed from the native resource map by unregister; synchronizing first
  preserves consumption evidence even if RAMforge releases without a prior
  observation/state query.
- `a6f0b9e` — `test(experts): cover partial binding fallback and callback replacement`:
  two deterministic `streaming_execution` cases:
  - `dynamic_expert_partial_tensor_binding_falls_back_per_slot` verifies that
    binding one routed tensor per layer while leaving the other routed tensors
    unbound still executes with model-owned storage for the unbound slots; the
    externally bound slots are natively consumed with `copied_bytes = 0`.
  - `dynamic_callback_scoped_replacement_consumes_latest_binding_and_cleans_old`
    verifies that a callback-scoped replacement leaves the old resource
    unbound/unconsumed, consumes the latest external binding, preserves parity
    across repeated tokens, and cleans up both resources after release.
- Added the release-counter-sync CUDA regression test
  `native_cuda_model_external_experts_release_syncs_native_consumption_counts`
  in `cuda_expert_streaming_real.rs` exercising both
  `gpu_expert_release_buffer` and `gpu_expert_release_buffer_with_completion`
  without a prior observation query on the RTX 3050.
- Updated public contract/handoff documentation:
  `docs/RAMFORGE_STREAMING_EXECUTION_CONTRACT.md`,
  `docs/STREAMING_EXECUTION.md`, `docs/EXPERT_PLACEMENT.md`,
  `docs/NATIVE_STREAMING_RAMFORGE_HANDOFF.md`, `docs/API_COMPATIBILITY.md`,
  `docs/VERIFICATION.md`, `docs/README.md` and `README.md`.
- No public contract version bump, no public Rust API/struct-layout change, no
  native patch change (series remains 12 patches / 29 files on pin `v0.5.0`
  `7fe450e19305b828c199d602c23a8337aaa1f03b`), and no dependency changes.
  Callback-scoped CUDA demand-time expert upload/binding remains a separate
  proposed contract (issue #2), not implemented by this campaign.

## Contract facts established

### R11.8 CPU callback-scoped expert streaming

- `StreamingExpertHandler::on_expert_demand` is invoked by the native scheduler
  callback on `ffn_moe_topk-<layer>` after top-k completion and before routed
  `MUL_MAT_ID`, on the decode thread. The request includes `execution_generation`,
  `layer`, raw token-major `selected_experts`, sorted/deduplicated
  `unique_experts`, `n_expert_used` and `n_tokens`.
- `on_expert_release` runs after `ffn_moe_out-<layer>` with `Completed`, or with
  `Cancelled` on abort/teardown, and includes `window_id`. Callback mutations
  require native `expert_in_callback` plus sole active/in-flight context; other
  contexts/in-flight mutations return `Busy`. Handler reentrancy is rejected by
  `RefCell::try_borrow_mut`. Demand errors/panics roll back resources registered
  during that demand; release errors/panics still trigger trampoline cleanup.
- `StreamingHostBuffer` is moved into the model-owned streaming store at
  registration, stays at a stable 64-byte-aligned address, and is read directly
  by CPU `MUL_MAT_ID`; `consume_count` is incremented only when the native kernel
  consumes a bound slot, and `copied_bytes = 0`.
- **Per-slot fallback:** unbound selected expert/tensor slots use model-owned
  storage (`src0->data + expert * nb[2]`) even when other slots in the layer/
  tensor are externally bound. `consume_count > 0` proves the bound resource was
  consumed, not complete external coverage. There is no fallback counter in
  contract version 1. A handler needing complete coverage must bind/verify every
  selected `(routed tensor, unique_expert)` pair for the layer before returning
  from demand.

### R12.3 CUDA external expert streaming

- Registered buffers are immutable external-device resources owned by the
  shared `NativeStreamingRegistry` payload/keepalive while registered; RAMforge
  keeps the R12.0 device allocation alive for in-place updates. Registration
  validates same runtime/device, 128-byte alignment, exact routed tensor
  `blk.<layer>.*_exps.weight` layout, matching tensor metadata, and native
  pointer-table identity; unsupported layouts/dtypes/mutation reject explicitly.
- `GpuExpertStreaming::bind_expert_group` and model-level
  `Context::gpu_expert_bind_group` bind complete per-tensor expert groups
  atomically with generation checks. Model-level replacement clears omitted
  native slots and rolls back native/Rust binding state on failure. Mutations
  require a quiescent model/context boundary (`Busy` while in flight); no
  callback-scoped CUDA binding is provided by R12.3.
- Standalone `mul_mat_id_selected*` rejects unbound/missing selected experts
  before native execution. Model-level `Context::decode` uses the external
  `expert_data` slots for bound experts and falls back per expert/tensor to
  model-owned tensor storage for unbound/omitted slots; binding all `n_expert`
  experts of a tensor guarantees external coverage for that tensor.
- RTX 3050 proof (F32 tiny-qwen2moe, all 24 routed experts bound): 6 tensors /
  24 external experts, 15 consumed resources / 15 native consumptions, GPU parity
  `0`, CPU parity `0.000015847385`; in-place external overwrite changes logits by
  `0.04974506` and raises native consumptions to 30, proving bound external
  resources are consumed directly. Quantized/F16/BF16 execution parity and
  arbitrary models remain not established.
- Model-level native consumption counters are now synchronized into shared
  observations before native unregister on release (fix `e6ab431`), so
  consumption evidence survives release even without a prior observation query.
  Deferred release/completion remains governed by the shared registry's exact
  `(resource_id, generation)` tracker and lease/retention rules.

## Validation evidence (executed on campaign code tree)

Environment: Rust/Cargo `1.100.1`, `FORGE_LLAMA_DIR` pointed at the pinned
`native-r1211` checkout, CPU `FORGE_LLAMA_BUILD_DIR=build`, CUDA
`FORGE_LLAMA_BUILD_DIR=build-cuda`; RTX 3050 Laptop GPU (driver `620.85.02`,
3790 MiB visible in test logs). No model was downloaded; no hardware
fault-injection/reset tests were performed; manual validation `NOT TESTED`.
Captured logs redact local repo/toolchain paths as `<repo>` /
`<native-pin-checkout>` without changing results.

| Command | Exit | Result / classification |
|---|---:|---|
| `sh scripts/check-docs.sh` | 0 | 346 relative links in 63 files, 0 missing (`docs_links.log`) |
| `sh scripts/check-fixtures.sh` | 0 | 28 structural fixtures + 5 model fixture SHA checks OK (`fixtures.log`) |
| `cargo fmt --all -- --check` | 0 | passed (`rustfmt.log`) |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | 0 | passed (`clippy_strict.log`) |
| `cargo test --workspace --locked` | 0 | **533 passed, 0 failed, 69 ignored** across 59 top-level test-binary summaries; child-process result lines excluded from top-level total (`workspace_cpu_summary.log`) |
| `cargo test -p forge-core --test streaming_execution --locked` | 0 | 12/12 passed (10 baseline + 2 campaign tests) (`focused_cpu_tests.log`) |
| `cargo test -p forge-core --test r11_9_cpu_completion --locked` | 0 | 14/14 passed |
| `cargo test -p forge-core --test r11_9_native_cancel --locked` | 0 | 1/1 passed |
| `cargo test -p forge-core --test native_streaming_cpu_contract --locked` | 0 | 2/2 passed |
| `cargo test -p forge-core --test public_api_contract --locked` | 0 | 6/6 passed |
| `cargo test -p forge-core --test cuda_expert_streaming_real --locked -- --ignored --nocapture --test-threads=1` | 0 | **4/4 passed** on RTX 3050 (3 baseline + new release-sync regression) (`cuda_expert_streaming_real.log`) |
| `cargo test -p forge-core --test cuda_async_real --locked -- --ignored --nocapture --test-threads=1` | 0 | 3/3 passed on RTX 3050 (`cuda_async_real.log`) |

Focused CPU/test evidence is deterministic fixture/unit integration; CUDA
results are normal-path RTX 3050 hardware evidence on immutable F32 routed
experts. No CPU test is represented as GPU hardware validation.

## Remaining limitations / follow-ups

- Callback-scoped CUDA demand-time expert upload/binding is **not implemented**
  and requires the separate proposed contract (forgeCORE issue #2), including
  demand timing, device ownership, stream/event ordering, completion, rollback,
  replacement, concurrency and consumption-evidence design.
- No hardware event-interop failure, device-loss/reset, fatal CUDA abort cleanup
  or same-process recovery validation; no quantized/F16/BF16 CUDA expert
  execution parity claim; mutable expert resources unsupported; no model
  downloads; manual validation `NOT TESTED`.
- RAMforge adoption/integration and any dependency-pin update remain separate
  RAMforge-owned decisions; the evaluation is complete for the pinned public
  R11.8/R12.3 contracts and this focused lifecycle fix.
