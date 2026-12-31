# FC-PAGED-KV full CPU/CUDA/RTX 3050 validation (2026-12-31)

**Repository:** forgeCORE (`NeonMC23/forgeCORE`)
**Tracking issue:** [#28](https://github.com/NeonMC23/forgeCORE/issues/28)
**Baseline public `main`:** `73d3bb1ed08b9d5b3987234b745d613476a53bd3`
(FC-PAGED-KV-D10 docs)
**Validation branch/worktree:** `campaign/paged-kv-full-validation` /
`/var/tmp/forgecore-paged-validation`
**Validated code HEAD:** `2b8a2964b36bc48e4aa3e23a9c87a0698ca7cdcc`
**Corrections published with this evidence:**

- `6fe9a7d7df6ee25635d5ee2bd5f2501eff2118f5` —
  `fix(cuda): reject event interop on CPU contexts before backend scan`
- `dc56d64c158b21463f57bd37143b8a5ddd524798` —
  `fix(gpu): include retained handles in release eligibility`
- `2b8a2964b36bc48e4aa3e23a9c87a0698ca7cdcc` —
  `test(cuda): account for completion promotion in expert transfer snapshot`

**Native provenance:** unchanged upstream `b13531`
`517de4be6d22b2a9d6612a384d8d4520ba519cd5`, **16 ordered patches / 30 changed
files**, manifest SHA-256
`68576294bbcb33e2da7085b8c35b5c8440b12112c481d86a3a1c942dce398c01`.
**Status:** CPU, CUDA-enabled workspace, and available RTX 3050 hardware suites
**passed** for the complete FC-PAGED-KV series (B1/FC-PAGED-FORK-01, B2, B3,
D08, D09, D10), including native patch replay/build and the two genuine defect
corrections above. The external-model Qwen2.5 test was **not run** (no model
path prerequisite). Manual validation, real-model inference, performance
benchmarks and real CUDA allocator-OOM pressure are **not claimed**.

## 1. Result summary

| Area | Result |
|---|---|
| Native provenance | Exact pin/patch order/30-file reproduction verified; CPU and CUDA builds succeed |
| CPU check/tests | Check exit 0; workspace **589 passed / 0 failed / 90 ignored** across 61 top-level test binaries |
| CUDA-linked check/tests | Check exit 0; workspace **589 passed / 0 failed / 90 ignored** across 61 top-level test binaries |
| RTX 3050 hardware suites | **53 passed / 0 failed** across 11 targeted suites (one external-model test filtered; see §5) |
| Repository CUDA smoke script | `sh scripts/verify.sh --cuda` exit 0: accelerator probe smoke 1/1, offload smoke 1/1, staging 11/11 |
| Formatting/docs/fixtures/provenance | `rustfmt` 0, docs 832 links/161 files/0 missing, fixtures OK, native pin OK, `git diff --check` 0 |
| Clippy | Standard Clippy exit 0 with 7 pre-existing library warning lines + 1 ignored ownership-test warning; strict `-D warnings` exit 101 on those 7 pre-existing library errors |
| Defects corrected | CPU-context CUDA event-interop misclassification; retained-handle release-eligibility gap; racy expert-transfer snapshot assertion |
| Not run | `native_cuda_model_paged_kv_qwen25_real_prefill_decode_append` (`FORGE_PAGED_KV_MODEL` unset) |

The two corrections touch public behavior/safety only where a demonstrated
defect existed: CPU contexts on CUDA-enabled native builds now truthfully
return `GpuError::Unsupported` for CUDA event interop, and native
`release_eligible` now accounts for retained job handle references so a pending
expert-transfer job's buffers cannot be reported releasable or accepted as a
duplicate job. No C ABI, public Rust signature, contract version, upstream pin
or patch manifest was changed.

## 2. Reproducible isolated environment

The validation was executed only in isolated locations; canonical
`/home/neon/Documents/CODE LOCAL/forge/forgeCORE` (at `33765e3` with its
pre-existing roadmap edit) and the canonical native tree were not modified,
and no RAMforge or Studio file was touched.

- Validation worktree: `/var/tmp/forgecore-paged-validation` (fresh worktree
  from public baseline `73d3bb1e`; branch `campaign/paged-kv-full-validation`).
- Validation native root: `/var/tmp/forgecore-paged-validation-native`:
  - `src/` — fresh clone at exact upstream `517de4be...` (`b13531`) with all 16
    patches applied in manifest order.
  - `build/` — CPU Release build (`GGML_CUDA=OFF`).
  - `build-cuda/` — CUDA Release build (`GGML_CUDA=ON`, CUDA compiler
    `/home/neon/.cache/ramforge-toolchain/root/opt/cuda/bin/nvcc`).
- Cargo target isolation:
  `/var/tmp/forgecore-paged-validation-target/{cpu-msrv,cuda-msrv,clippy-host}`.
- Isolated toolchain/cache: `CARGO_HOME=/var/tmp/forge-toolchain/cargo`,
  `RUSTUP_HOME=/var/tmp/forge-toolchain/rustup`; Rust 1.88.0 (MSRV) for
  check/tests, host Rust 1.100.1 for Clippy/format because the isolated 1.88
  toolchain has no Clippy component.
- Other tools: CMake 4.5.1, GCC/G++ 16.2.1, CUDA toolkit 13.5.37
  (`V13.5.37`).
- GPU: NVIDIA GeForce RTX 3050 Laptop GPU, driver `620.85.02`, compute
  capability 8.6, 4096 MiB total / 3790 MiB visible to CUDA tests. Only the
  user's `kwin_wayland` process held ~7 MiB; it was not interrupted or
  modified. No unrelated application was terminated.

Environment variables used for CPU validation:

```sh
export CARGO_HOME=/var/tmp/forge-toolchain/cargo
export RUSTUP_HOME=/var/tmp/forge-toolchain/rustup
export CARGO_TARGET_DIR=/var/tmp/forgecore-paged-validation-target/cpu-msrv
export FORGE_LLAMA_DIR=/var/tmp/forgecore-paged-validation-native
export FORGE_LLAMA_BUILD_DIR=build
export LD_LIBRARY_PATH=/var/tmp/forgecore-paged-validation-native/build/bin
```

CUDA validation used the same variables with
`CARGO_TARGET_DIR=/var/tmp/forgecore-paged-validation-target/cuda-msrv`,
`FORGE_LLAMA_BUILD_DIR=build-cuda`, `CUDA_VISIBLE_DEVICES=0`, and
`LD_LIBRARY_PATH=/var/tmp/forgecore-paged-validation-native/build-cuda/bin:/home/neon/.cache/ramforge-toolchain/root/opt/cuda/lib64`
plus the cached CUDA tools on `PATH`.

Native artifact digests:

- CPU `libllama.so`: `cf7b281aed81b67703c78eb09697266faa77a2ed37ed972ba161609b01a0d053`
- CUDA `libllama.so`: `ad88905845df58b1cc2f93dbc2bce8fcb2b55aed0bf8997af9ed2a87b0b62cd5`
- CUDA `libggml-cuda.so.1.3.0`: `c147b9efccdb56d4c4659c8c913c411318ef710f253d1138749baed842818d70`

Native provenance commands/results (all exit 0):

```sh
python3 scripts/native_patches.py verify-series ...      # 16 patches -> 30 files
python3 scripts/native_patches.py verify-applied ...
python3 scripts/native_patches.py hash-check
FORGE_LLAMA_DIR=/var/tmp/forgecore-paged-validation-native \
  sh scripts/verify-native-pin.sh
# native pin verified: b13531 517de4be...; patch series matches manifest
```

## 3. Executed validation matrix

### 3.1 CPU and CUDA-linked compile/workspace suites

Commands (run separately with the CPU and CUDA environment above):

```sh
cargo check --workspace --all-targets --offline --locked
cargo test --workspace --offline --locked
```

Results on code HEAD `2b8a296`:

- CPU check: exit 0, only two pre-existing warnings in
  `crates/forge-core/src/gpu/paged_kv.rs` (unused
  `PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION` import and unused
  `mark_failed_from_error` method).
- CUDA-linked check: exit 0, same two pre-existing warnings.
- CPU workspace tests: exit 0; **589 passed / 0 failed / 90 ignored** across
  61 top-level test binaries. Including nested child-process result blocks, the
  log contains 76 result blocks summing to 604 passed / 0 failed / 90 ignored.
- CUDA-linked workspace tests: exit 0; **589 passed / 0 failed / 90 ignored**
  across 61 top-level test binaries; including nested child-process result
  blocks, 76 result blocks summing to 603 passed / 0 failed / 90 ignored.

The full workspace run includes the B1/B2/B3/D08/D09/D10 unit/contract tests
and the new regression
`gpu::expert_transfer::tests::retained_job_handle_marks_buffer_not_release_eligible`
(passed in both builds). It also includes
`cuda_async_cpu_contract::cuda_context_rejects_cuda_event_interop_truthfully`,
which passes under both CPU-only and CUDA-enabled native builds after the
`6fe9a7d` correction.

### 3.2 RTX 3050 hardware suites

All suites were run at code HEAD `2b8a296` with
`--ignored --nocapture --test-threads=1` and `CUDA_VISIBLE_DEVICES=0`:

| Suite / command scope | Result | Coverage highlights |
|---|---|---|
| `cuda_paged_kv_ownership_real` | **6 / 0** | D2D copy/stream ordering; standalone fork/COW; B1 populated model fork; B2 mutation-integrity guards; D08 byte-transaction restoration; model fork/copy/COW |
| `cuda_paged_kv_real` (external-model test skipped) | **5 / 0 / 1 filtered** | F32/F16/BF16 GQA head-dim-128; standalone attention/append/lifecycle; tiny Qwen2MoE prefill/decode/append; multi-sequence COW/errors; sync store/attn lease retention |
| `cuda_expert_streaming_real` | **8 / 0** | Model external experts; B3 `native_cuda_model_expert_group_atomicity`; lifecycle/teardown/registration-failure coverage |
| `cuda_expert_demand_streaming_real` | **5 / 0** | Callback demand upload/bind/consume/parity, rollback and partial fallback |
| `cuda_async_real` | **3 / 0** | Dense/expert/paged-KV async variants and model context completion fence |
| `cuda_deferred_release_real` | **2 / 0** | Deferred-release completion lifecycle and ABA/reuse isolation |
| `gpu_foundation_cuda` | **7 / 0** | CUDA discovery, streams/events/fences, leases/busy/deferred drop, external host registration/device views, OOM/churn/shutdown |
| `gpu_backend_cuda_real` | **1 / 0** | Real ggml CUDA backend execution proof |
| `cuda_dense_streaming_real` | **2 / 0** | External dense direct consumption/parity and validation/id-reuse/shutdown |
| `cuda_expert_transfer_real` | **3 / 0** | FC-ASYNC-01 H2D lifecycle/ordering/validation, retained-handle duplicate rejection, pending drop/deferred release/history bound |
| `forge-staging --lib -- --ignored` | **11 / 0 / 2 filtered** | CUDA staging pinned/pageable transfers, fd read, multi-engine/primary-context retain, in-flight release rules |

**Total targeted RTX 3050 hardware evidence: 53 passed, 0 failed.** The one
filtered paged-KV test is the external-model Qwen2.5 test described in §5.

Key runtime evidence from the passing logs:

- D2D copy: `bytes=128 d2d_delta=256 h2d_delta=0 d2h_delta=0
  host_staging_bytes=0 stream_ordering=event_fence` (payload plus D08
  pre-image/transaction traffic).
- Fork/COW: `fork_shared_refs=2 cow_copied_blocks=1 cow_bytes=128
  cow_d2d_delta=256 host_staging_bytes=0 seq1_gen_after=2
  subsequent_private_noop=true`.
- GQA head-dim-128 max differences: F32 `0.000000238`, F16 `0.000258923`,
  BF16 `0.002394497`.
- Multi-sequence model paged-KV diffs: `seq0_diff=0.000000007`,
  `seq1_diff=0.000000022`, `mixed0_diff=0.000000007`,
  `mixed1_diff=0.000000007`, `single_diff=0.000000000`.
- B2/B3/D08/D09/D10 assertions exercised on hardware include
  `native_cuda_model_paged_kv_populated_fork`,
  `native_cuda_model_paged_kv_mutation_integrity_guards`,
  `native_cuda_model_expert_group_atomicity`,
  `native_cuda_paged_kv_byte_transaction_restores_destinations`, and D09
  scratch accounting inside `native_cuda_paged_kv_d2d_copy_and_stream_ordering`
  / rollback coverage.

### 3.3 Repository CUDA smoke entrypoint

```sh
sh scripts/verify.sh --cuda
```

Exit 0 at code HEAD `2b8a296`:

- Native pin check passed.
- CUDA runtime `ldd` check passed and one CUDA device was visible.
- `ggml_smoke accelerator_probe_smoke`: **1 passed / 0 failed** (8 filtered).
- `offload gpu_offload_smoke`: **1 passed / 0 failed** (23 filtered); loaded
  tiny model with output layer offloaded to CUDA0 and one CPU layer.
- `forge-staging --ignored`: **11 passed / 0 failed / 2 filtered**.

### 3.4 Formatting, documentation, fixtures and lint status

```sh
cargo fmt --all -- --check
sh scripts/check-docs.sh
sh scripts/check-fixtures.sh
git diff --check
cargo clippy --workspace --all-targets --offline --locked
cargo clippy --workspace --all-targets --offline --locked -- -D warnings
```

- Formatting: exit 0.
- Docs: `documentation links checked: 832 relative links in 161 files, 0 missing`.
- Fixtures: 28 structural fixture files match generator bytes; all five
  tiny model SHA-256 fixture checks pass.
- `git diff --check`: exit 0.
- Standard Clippy: exit 0; 7 library warning lines (unused import, dead method,
  two manual-saturating arithmetic, large `Err` variant, two `?` rewrite
  suggestions) plus one warning in ignored test
  `cuda_paged_kv_ownership_real` (`needless_range_loop`).
- **Strict Clippy: exit 101 (not a pass).** `-D warnings` fails on the same 7
  pre-existing library diagnostics in `gpu/paged_kv.rs` / related code. This
  campaign did not suppress or rewrite unrelated warnings merely to obtain a
  green lint result; the honest status is standard Clippy clean, strict Clippy
  blocked by pre-existing warnings.

## 4. Defects found and corrections

### 4.1 CPU context misclassified as CUDA-backed for event interop

- **Observed:** in the CUDA-linked workspace, run
  `cuda_async_cpu_contract::cuda_context_rejects_cuda_event_interop_truthfully`
  failed: a CPU-loaded context returned `GpuError::InvalidArgument` instead of
  the documented `GpuError::Unsupported`.
- **Cause:** `Context::memory_breakdown()` on a CUDA-enabled native build can
  include a CUDA scheduler compute entry even when the loaded model/context is
  CPU-only. `validate_context_cuda_device` treated presence of any CUDA
  compute ordinal as proof the context was CUDA-backed.
- **Fix (`6fe9a7d`):** gate validation on `self.uses_gpu()` before scanning
  backend ordinals, so CPU contexts consistently take the documented
  unsupported path. Added an explanatory comment in the CPU contract test.
- **Regression evidence:** CPU and CUDA-linked workspace tests pass; focused
  `cuda_async_cpu_contract` passes in both environments.

### 4.2 Retained job handles omitted from native `release_eligible`

- **Observed:** `cuda_expert_transfer_real::expert_transfer_multiple_jobs_retain_distinct_resources_and_complete`
  expected a duplicate pending-endpoint `submit_expert_transfer` to return
  `GpuError::Busy`, but the duplicate was not rejected as expected.
- **Cause:** `fgpu_buffer_get_info` computed `release_eligible` only from
  `resource_reserved()`, which ignores `handle_refs > 1`. Job retention
  increments native `handle_refs`; a buffer retained by a pending job could
  therefore still be reported release-eligible and pass the Rust preflight
  check instead of failing `Busy`.
- **Fix (`dc56d64`):** native `release_eligible` now also considers
  `handle_refs > 1`, `drop_requested`, quarantined resource/device state, and
  owner-view constraints, matching the true release blocking conditions.
  Added CPU unit regression
  `retained_job_handle_marks_buffer_not_release_eligible` asserting that
  retaining a handle flips `release_eligible` false, strict release returns
  `Busy`, and dropping retention restores eligibility.
- **Regression evidence:** new CPU unit passes in both CPU/CUDA workspace runs;
  `cuda_expert_transfer_real` passes **3/3**, including the duplicate-endpoint
  `Busy` assertion.

### 4.3 Timing-sensitive expert-transfer accounting assertion

- **Observed after the fix above:** the same hardware test could fail at the
  post-submission accounting snapshot because submitting the second job polls
  prior native operations, and a fast 256-byte H2D copy can already be promoted
  to `completed` before the snapshot. Asserting both operations must remain
  inflight was therefore impossible to guarantee.
- **Correction (`2b8a296`):** replaced that racy assertion with the truthful
  invariant that the two submitted operations are accounted exactly once as
  `completed_delta + inflight_delta == 2`, with each delta bounded, while
  `failed_operations` and `unknown_bytes` remain unchanged. This does not relax
  any safety assertion: duplicate rejection, cancellation state, completion
  ordering, byte accounting, retention, shutdown refusal and history checks
  remain unchanged.
- **Regression evidence:** `cuda_expert_transfer_real` passed **3/3** on three
  consecutive targeted runs and again in the final HEAD run.

## 5. Explicitly not run / limitations

- **External-model paged-KV test not run:**
  `cuda_paged_kv_real::native_cuda_model_paged_kv_qwen25_real_prefill_decode_append`
  requires `FORGE_PAGED_KV_MODEL` (or `FORGE_PAGED_KV_NATIVE_MODEL`) pointing
  at a local standard-attention GGUF. No model path was supplied and no model
  was downloaded or accessed. The suite was invoked with `--skip` for this test
  and reports `5 passed / 0 failed / 1 filtered out`.
- Other ignored external-model fixture tests in `forge-core` that require local
  Qwen/DeepSeek/streaming model environment variables were similarly not
  applicable/run; no real-model inference, NemoChonk, or manual validation was
  performed.
- D10 pressure-reclamation tests exercise OOM reclaim/single-retry via
  crate-test allocation-failure injection on CPU host-placement buffers. Real
  CUDA allocator OOM pressure, allocator fragmentation reduction and measured
  VRAM/performance gains were not measured; no performance claim is made.
- Hardware device-loss/reset, power-loss, genuine in-flight CUDA cancellation,
  forced CUDA driver fault injection and long-duration soak are outside this
  campaign's executed evidence.
- D08 hardware rollback coverage uses the existing read-only-V failure
  injection path in the paged-KV ownership suite; arbitrary native CUDA fault
  injection is not claimed.
- Strict `-D warnings` Clippy is not green (see §3.4).
- RAMforge consumer adoption/pin advancement is separate; this campaign did not
  modify RAMforge or Studio and claims provider validation only.

## 6. Evidence log index

Raw logs were retained outside the repository at
`/var/tmp/forgecore-paged-validation-evidence/` during the campaign (the
temporary evidence directory is not a durable publication location; the
commands and exact results above are the durable record):

- `environment.txt` — baseline, native manifest hash, GPU/compute-app snapshot
  and toolchain versions.
- `final-cpu-check.log`, `final-cuda-check.log`,
  `final-cpu-workspace-tests.log`, `final-cuda-workspace-tests.log`.
- `head-gpu-*.log` — final HEAD RTX 3050 targeted suites (11 files).
- `verify-cuda.log` — final repository CUDA smoke entrypoint.
- `final-rustfmt-check.log`, `final-clippy.log`, `final-clippy-strict.log`,
  `final-check-docs.log`, `final-check-fixtures.log`,
  `final-verify-native-pin.log`, `final-diff-check.log`.
- Pre-fix and correction logs: `cuda-workspace-tests.log` (initial CPU-context
  failure), `fix-cuda-async-contract-test.log`, `fix-cpu-async-contract-test.log`,
  `gpu-expert-transfer.log` (initial duplicate-endpoint failure),
  `fix-cuda-expert-transfer.log`,
  `fix-retained-release-eligibility-cpu.log`,
  `fix2-cuda-expert-transfer-{1,2,3}.log`.

## 7. Verification conclusion

For public baseline `73d3bb1e` plus the three focused commits ending at
`2b8a296`, all available CPU, CUDA-linked, native provenance and RTX 3050
targeted validation for the complete FC-PAGED-KV implementation series passes
without weakening assertions or changing contracts/ABI/pins. The only
unexecuted provider hardware test is the external-model Qwen2.5 test that
lacked its local GGUF prerequisite; strict Clippy remains blocked by
pre-existing warnings; and no manual, real-model, performance or consumer-adoption
claim is made.
