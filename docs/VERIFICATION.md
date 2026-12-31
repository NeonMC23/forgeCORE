# forgeCORE verification and developer workflow

This guide is the single entry point for local checks, fixture generation,
native integrity validation and CI expectations.

## Prerequisites

- Linux x86_64 (CI runner: `ubuntu-latest`), Rust stable with `rustfmt` and
  `clippy` components, C/C++ toolchain, CMake and git for building the pinned
  native dependency.
- Native llama.cpp checkout built outside the repository under
  `$FORGE_LLAMA_DIR` (default `/var/tmp/forge-native`, or the sibling
  `../native` checkout when present) via:

  ```sh
  sh scripts/setup-native.sh
  ```

  The native tree must resolve to the pin declared in
  `scripts/setup-native.sh` and `patches/native-manifest.json` (tag `b13531`,
  commit `517de4be6d22b2a9d6612a384d8d4520ba519cd5`; migrated 2026-12-22
  from `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`) with the
  manifest-verified 19-patch / 30-file series applied (FC-PAGED-FORK-01 patch
  0015 added 2026-12-27, FC-PAGED-KV-B3 patch 0016 added 2026-12-28,
  FC-REAL-MODEL-VALIDATION patch 0017 added 2026-12-31 and
  FC-PAGED-KV-ARCHITECTURE-EXPANSION patches 0018/0019 added 2027-01-01;
  the full 19-patch CPU/CUDA/RTX 3050 validation campaign passed on
  2026-12-31/2027-01-01, see
  [`evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](evidence/FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md),
  [`evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md`](evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md) and
  [`evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md`](evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md)).
- Python 3 is needed for documentation/fixture checks, regeneration and native
  patch-series apply/verify; running committed fixture tests does not require
  Python packages.
- Set `FORGE_LLAMA_DIR` and (if not `build`) `FORGE_LLAMA_BUILD_DIR`; the
  verification script exports `LD_LIBRARY_PATH` for the native libraries.

## Single entry point

`scripts/verify.sh` prints each command it runs (`==> ...`) and never hides
checks. Modes:

| Command | What executes |
|---|---|
| `sh scripts/verify.sh` | **Full CPU verification:** docs link check, fixture integrity, native pin/patch check, `cargo fmt --all -- --check`, strict Clippy, `cargo test --workspace --locked`, CPU `devices` example |
| `sh scripts/verify.sh --fast` | Docs/fixture integrity, formatting, `cargo check --workspace --locked` (no Clippy/tests/example) |
| `sh scripts/verify.sh --lint` | `cargo fmt --all -- --check` and strict Clippy |
| `sh scripts/verify.sh --docs` | Documentation links plus fixture byte/SHA checks |
| `sh scripts/verify.sh --fixtures` | Docs/fixture integrity plus full workspace tests (fixtures execute by default) |
| `sh scripts/verify.sh --native` | Native SHA/tag/untracked/patch-series manifest and clean-replay integrity check |
| `sh scripts/verify.sh --cuda` | Optional CUDA hardware checks (requires `FORGE_LLAMA_BUILD_DIR=build-cuda`, CUDA runtime libraries and a physical GPU) |

## Individual commands

```sh
# Formatting and strict linting
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings

# Deterministic CPU workspace tests (committed fixtures execute by default)
cargo test --workspace --locked

# MSRV check (CI runs this with Rust 1.88.0)
cargo check --workspace --locked --all-targets

# Documentation build with warnings denied
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked

# Fixture-specific deterministic suites
cargo test -p forge-core --test gguf_structural_fixtures --locked
cargo test -p forge-core --test gguf_fixture --locked
cargo test -p forge-core --test cpu_decode --locked
cargo test -p forge-core --test tokenizer --locked
cargo test -p forge-core --test kv_state --locked
cargo test -p forge-core --test expert_boundary --locked
cargo test -p forge-core --test expert_boundary_cancel --locked
cargo test -p forge-core --test expert_boundary_ffi_safety --locked
cargo test -p forge-core --test paged_kv --locked
cargo test -p forge-core --test paged_kv_execution --locked
cargo test -p forge-core --test streaming_execution --locked
cargo test -p forge-core --test r11_9_cpu_completion --locked
cargo test -p forge-core --test r11_9_native_cancel --locked
cargo test -p forge-core --test public_api_contract --locked
cargo test -p forge-core --test gpu_foundation --locked
cargo test -p forge-core --test gpu_backend_integration --locked
cargo test -p forge-core --test native_streaming_cpu_contract --locked

# Opt-in real-model paged-KV validation (requires a local standard-attention
# GGUF, e.g. Qwen2.5-1.5B). `paged_kv_native_real` validates native external
# paged execution across flash/no-flash F32/F16; `paged_kv_real` retains the
# R11.6 explicit copy/repack bridge validation.
FORGE_PAGED_KV_MODEL=/path/to/model.gguf \
  cargo test -p forge-core --test paged_kv_native_real --locked -- --ignored --nocapture
FORGE_PAGED_KV_MODEL=/path/to/model.gguf \
  cargo test -p forge-core --test paged_kv_real --locked -- --ignored --nocapture

# Opt-in real-artifact GGUF inspection/load/decode and paged-KV gate validation
# (CUDA partial-offload test additionally requires a CUDA build/GPU; filter it
# out with --skip bounded_cuda_offload_real_model_decode on a CPU-only build)
FORGE_REAL_GGUF_MODEL=/path/to/artifact.gguf \
  cargo test -p forge-core --test real_model_artifacts --locked -- --ignored --nocapture --test-threads=1

# Opt-in real-model R11.8/R11.9 dense+paged and dense+dynamic-expert validation
FORGE_STREAMING_NATIVE_MODEL=/path/to/qwen2.5-1.5b-instruct-q4_0.gguf \
  cargo test -p forge-core --test streaming_native_real --locked -- --ignored --nocapture
FORGE_STREAMING_EXPERT_MODEL=/path/to/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf \
  cargo test -p forge-core --test streaming_expert_native_real --locked -- --ignored --nocapture
# optional evidence output: FORGE_STREAMING_DENSE_EXPERT_EVIDENCE_OUT=/path.json

# Reproducible JSON microbenchmarks: R11.9 streaming, R11.7 native paged and R11.6 bridge
cargo run --quiet -p forge-core --example streaming_native_bench --locked
cargo run --quiet -p forge-core --example paged_kv_native_bench --locked
cargo run --quiet -p forge-core --example paged_kv_bench --locked

# Documentation and fixture integrity
sh scripts/check-docs.sh
sh scripts/check-fixtures.sh

# Native pin and applied-patch integrity
sh scripts/verify-native-pin.sh

# CPU device discovery example
cargo run --quiet -p forge-core --example devices --locked
```

## Test categories and honest availability

1. **Deterministic unit/integration tests (no fixture):** always run in the
   default workspace suite (`forge-core` unit tests, `forge-sys` layout tests,
   CPU/tensor/quant/sampler/error tests).
2. **Committed fixture tests (default):** `crates/forge-core/tests/support`
   resolves each fixture from an optional `FORGE_*` override or the committed
   file under `crates/forge-core/tests/fixtures/gguf/`. If neither exists the
   test fails with an actionable message instead of silently passing.
   Committed fixtures: `tiny-llama.gguf` (`FORGE_TEST_MODEL`),
   `tiny-tok.gguf` (`FORGE_TEST_MODEL_TOK`), `tiny-bpe.gguf`
   (`FORGE_TEST_MODEL_BPE`), `tiny-dsv4.gguf` (`FORGE_TEST_MODEL_DSV4`),
   `tiny-qwen2moe.gguf` (`FORGE_TEST_MODEL_QWEN2MOE`), `tiny-gptneox.gguf`
   (`FORGE_TEST_MODEL_GPTNEOX`).
3. **Opt-in external-model tests (`#[ignore]`):** require a local real GGUF
   that is intentionally not committed:
   - MoE expert-routing observation: `FORGE_TEST_MODEL=<MoE gguf>`,
     optionally `FORGE_TEST_EXPERT_COUNT`, `FORGE_TEST_EXPERT_USED`
     (`expert_routing`).
   - Disk-backed prefetch observation: `FORGE_PREFETCH_MODEL=<gguf>`
     (`mapping_prefetch`, `mapping_ranges` large-tensor test).
   - Repacked Q4_0 anonymous tensors: `FORGE_ANON_MODEL=<gguf>`
     (`mapping_ranges::repacked_tensors_are_reported_anonymous`).
   - GPT-NeoX/Pythia: `FORGE_GPTNEOX_MODEL=<gptneox gguf>`
     (`gptneox_execution`).
   - Paged-KV real-model parity: `FORGE_PAGED_KV_MODEL=<gguf>` (or
     `FORGE_PAGED_KV_NATIVE_MODEL` for the native test) for
     `paged_kv_native_real` (R11.7 native external paged execution across
     flash/no-flash F32/F16; validated on real Qwen2.5-1.5B and GPT-NeoX-20B)
     and `paged_kv_real` (R11.6 explicit copy/repack bridge preservation).
     `cuda_paged_kv_real` also consumes `FORGE_PAGED_KV_MODEL` for its real
     Qwen2.5 model-level test; tiny GPT-NeoX CUDA coverage requires no model
     env override.
   - Real GGUF artifact validation: `FORGE_REAL_GGUF_MODEL=<gguf>` for
     `real_model_artifacts` (descriptor geometry including MXFP4/Q5_0,
     bounded CPU load/decode, out-of-scope paged-KV gate rejection and
     bounded partial CUDA offload when a CUDA build/GPU is available;
     `FORGE_REAL_GGUF_GPU_LAYERS` overrides default 1 layer for the CUDA
     offload test).
   - R11.8/R11.9 streaming real-model validation:
     `FORGE_STREAMING_NATIVE_MODEL=<dense GGUF>` (falls back to
     `FORGE_PAGED_KV_NATIVE_MODEL`/`FORGE_PAGED_KV_MODEL`) for
     `streaming_native_real` (dense external buffer + combined dense/paged),
     and `FORGE_STREAMING_EXPERT_MODEL=<MoE GGUF>` for
     `streaming_expert_native_real` (callback dynamic expert binding and
     R11.9 dense+dynamic-experts; optional
     `FORGE_STREAMING_DENSE_EXPERT_EVIDENCE_OUT` writes evidence JSON).

   Run them explicitly with `cargo test ... -- --ignored`. If the required
   environment variable is missing, the test fails with a clear prerequisite
   message rather than reporting success.
4. **Hardware-dependent tests (`#[ignore]`):** require a matching native build
   and physical accelerator; they are ignored in default CPU CI and fail
   clearly when explicitly run without hardware:
   - `context_batch::gpu_context_smoke`, `kv_state::gpu_state_smoke`,
     `ggml_smoke::accelerator_probe_smoke`,
     `offload::{gpu_offload_smoke, gpu_effective_placement_readback_real_model,
     short_split_rejected_for_default_selection}`.
   - CUDA graph-integrated staging: `staged_inference`, `staging_prototype`.
   - CUDA staging transfer/driver tests in `forge-staging` (also the ignored
     transfer benchmark).
5. **Manual research/benchmark experiments (`#[ignore]`):** e.g.
   `node_dispatch_overhead`, `context::dispatch_range_merge_microbench`,
   `forge-staging::benchmarks::transfer_benchmark_matrix`. Run explicitly with
   `-- --ignored --nocapture`.

`cargo test --workspace --locked` reports ignored tests in each summary line
with their `#[ignore = "..."]` reason in `--list`/test output. A fixture-gated
test returning `ok` no longer means "prerequisite missing"; unavailable
prerequisites are either ignored by default or hard failures when explicitly
requested.

## Deterministic GGUF fixtures

### Committed model fixtures

Location: `crates/forge-core/tests/fixtures/gguf/`:
`tiny-llama.gguf`, `tiny-tok.gguf`, `tiny-bpe.gguf`, `tiny-dsv4.gguf`,
`tiny-qwen2moe.gguf`, `tiny-gptneox.gguf`, with SHA-256 manifest
`SHA256SUMS`. They are synthetic, legally redistributable MIT-licensed test
data (see `docs/LICENSING.md`), generated with fixed seeds and padded with
trailing zero bytes to a 4096-byte boundary so native page sampling sees
page-aligned mapping ranges.
`tiny-qwen2moe.gguf` (`FORGE_TEST_MODEL_QWEN2MOE`) is the R11.9 deterministic
Qwen2MoE fixture (2 layers, 4 routed experts / 2 used, shared expert) for
simultaneous dense + dynamic expert + external paged-KV validation.
`tiny-gptneox.gguf` (`FORGE_TEST_MODEL_GPTNEOX`) is the deterministic
standard-attention GPT-NeoX fixture (2 layers, fused QKV, partial RoPE 4/8,
parallel residual) for paged-KV gate/parity and CUDA model-level coverage.

Regeneration (requires `numpy` and `gguf` installed outside the repo):

```sh
sh scripts/generate-gguf-fixtures.sh
```

The wrapper invokes `scripts/make-tiny-gguf.py` for each fixture, updates
`SHA256SUMS`, and is deterministic for the pinned script/dependency versions.
Metadata/layout changes require re-checking contract tests; weights are
synthetic. Verify committed bytes with:

```sh
sh scripts/check-fixtures.sh
```

### Committed structural fixtures

Location: `crates/forge-core/tests/fixtures/gguf/structural/` (28 files).
Generator: `python3 scripts/make-structural-fixtures.py` — Python standard
library only, deterministic exact bytes. It covers valid GGUF v2/v3 headers,
metadata matrix types, zero/empty tensor boundaries, truncated headers/
metadata/tensor info/payload, invalid offsets/ranges/dtypes/ranks/names,
malformed metadata (bool, nested arrays, duplicate keys, bad/non-uint32
alignment, non-UTF8 strings, non-ASCII keys) and unsupported/ragged quant
geometry. Coverage lives in
`crates/forge-core/tests/gguf_structural_fixtures.rs`, including a
deterministic truncation-prefix sweep over `valid-v3.gguf`.

```sh
python3 scripts/make-structural-fixtures.py          # write fixtures
python3 scripts/make-structural-fixtures.py --check  # verify exact bytes
```

`tests/gguf_structural_fixtures.rs` fails if any fixture file in the directory
is not covered by the test table. Long-running fuzzers are not required for
normal CI; the deterministic malformed/truncation corpus is the regression
gate.

## Native pin and patch integrity

`scripts/setup-native.sh` declares the upstream tag/commit and
`patches/native-manifest.json` is the machine-readable source of truth for
the ordered patch series, patch hashes and resulting file hashes.
`scripts/verify-native-pin.sh` calls `scripts/native_patches.py verify-series`
and checks:

- native checkout HEAD equals the declared commit SHA and manifest pin;
- exact tag matches when available;
- no unexpected untracked/modified files exist in the native source tree;
- every series patch hash matches the manifest (currently 19 ordered patches);
- the series applies cleanly in order to a fresh pinned checkout materialized
  from `git archive` and reproduces all 30 changed files byte-for-byte.

If a pin bump occurs, update the scripts/manifest/docs together, port the
series per [`NATIVE_BACKEND_MAINTENANCE.md`](NATIVE_BACKEND_MAINTENANCE.md),
rebuild the native tree cleanly and rerun the full verification suite. Do not
edit the pinned upstream checkout or the tracked patches to work around a
failing check.

## Optional CUDA validation

Current 19-patch series status (2027-01-01): `cuda_paged_kv_real`
**7/0** with `FORGE_PAGED_KV_MODEL` set (tiny GPT-NeoX, tiny Qwen2MoE,
standalone GQA/head_dim128, multi-sequence/COW, lease hold, real Qwen2.5),
`cuda_paged_kv_ownership_real` **10/0**, and `scripts/verify.sh --cuda` exit 0;
see
[`evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md`](evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md).
CUDA is hardware-dependent and never claimed by the ordinary CPU CI job.
Required on a dedicated machine/runner:

- NVIDIA driver/kernel-module match; `nvidia-smi` works;
- CUDA toolkit with `nvcc`;
- CUDA runtime libraries (`libcudart`, `libcublas`) on the loader path;
- compatible host compiler (see `docs/NATIVE.md`);
- pinned native source plus CUDA build tree:

  ```sh
  sh scripts/setup-native.sh
  sh scripts/setup-native-cuda.sh --check
  sh scripts/setup-native-cuda.sh
  FORGE_LLAMA_BUILD_DIR=build-cuda sh scripts/verify.sh --cuda
  ```

  `verify.sh --cuda` checks the CUDA native build exists, runs `ldd` for
  missing libraries, verifies the pin/patch, then runs the selected ignored
  hardware tests. It is not part of `ci.yml`.

## Continuous integration

- `.github/workflows/ci.yml` runs on push to `main` and pull requests:
  - `docs-and-fixtures`: checkout, `scripts/check-docs.sh`,
    `scripts/check-fixtures.sh`.
  - `cpu-verify`: checkout, stable Rust toolchain, cached pinned native CPU
    build (`scripts/setup-native.sh`; cache key hashes `patches/**`),
    `scripts/verify-native-pin.sh`,
    `cargo fmt --all -- --check`, strict Clippy, `cargo test --workspace
    --locked`, CPU `devices` example. The workflow uses immutable commit SHAs
    for third-party/release actions.
- `.github/workflows/cuda.yml` is manually triggered (`workflow_dispatch`)
  only and targets a self-hosted runner labeled `cuda`; it runs the CUDA
  prerequisite check/build and `scripts/verify.sh --cuda`. It is not triggered
  by ordinary pushes/PRs and must not be reported as passing unless a real
  hardware runner executes it.

## R11.7 native paged-KV verification and evidence

- Deterministic parity/lifecycle coverage is in `paged_kv_execution` (12
  tests, including `tiny-gptneox.gguf` F32/F16/BF16 flash/no-flash) and R11.6
  bridge preservation in `paged_kv` (8 tests); both are in the default
  workspace suite.
- Local real Qwen2.5-1.5B-Instruct Q4_0 and GPT-NeoX-20B validation
  (`paged_kv_native_real`) matched contiguous prompt/next logits with max abs
  diff `0.0` for flash-f16, flash-f32, noflash-f16 and noflash-f32.
- Evidence JSON:
  `docs/evidence/R11_7_PAGED_KV/real_qwen25_1_5b_native_paged.json` and
  `docs/evidence/R11_7_PAGED_KV/paged_kv_native_benchmark.json`.
- Native integrity is checked against the manifest/patch series rather than a
  monolithic patch; see `docs/NATIVE_BACKEND_MAINTENANCE.md`.

## R11.8 unified streaming execution verification and evidence

- Default CPU workspace result at this revision: **477 passed, 0 failed, 40
  ignored**; deterministic R11.8 coverage is `streaming_execution` (10 tests)
  and the updated `public_api_contract` (6 tests) plus preserved
  `expert_boundary` (8), `expert_boundary_cancel` (1),
  `expert_boundary_ffi_safety` (1), `paged_kv_execution` (9) and `paged_kv`
  (8).
- `streaming_execution` covers external dense layer-matrix parity, native
  `MUL_MAT` consume counts with `copied_bytes = 0`, zeroed-buffer corruption,
  binding replacement, context-drop buffer lifetime, dynamic external expert
  callback registration/binding/consumption/replacement/auto-cleanup,
  partial-demand and panic rollback, combined expert+dense and dense+paged
  execution, generation/stale/busy/duplicate/unsupported-layout rejection and
  64-byte host-buffer alignment/clone.
- Opt-in real-model validation (`--ignored`):
  - `streaming_native_real` on local Qwen2.5-1.5B-Instruct Q4_0: dense-only
    `blk.0.attn_q.weight` Q4_0 parity `0.0`, zeroed external diff
    `2.740715981`, combined dense+paged flash/no-flash × F16/F32 parity
    `0.000000000`, dense consume >0 and paged reads/writes >0, copied bytes 0.
  - `streaming_expert_native_real` on local DeepSeek-Coder-V2-Lite Q4_K_M:
    prompt/next parity `0.0`, 52 windows, 1290 expert consumptions, zero
    copied bytes, zeroed first MoE layer external diff `15.349809647`.
  - R11.7 `paged_kv_native_real` Qwen evidence remains unchanged.
- Machine-readable evidence:
  `docs/evidence/R11_8_STREAMING_EXECUTION/streaming_native_benchmark.json`
  (`cargo run --quiet -p forge-core --example streaming_native_bench --locked`),
  `real_qwen25_1_5b_dense_paged.json`,
  `real_deepseek_coder_v2_lite_dynamic_experts.json`.
- Native patch series now has 7 ordered patches (`patches/0001..0007` +
  manifest); `python3 scripts/native_patches.py hash-check`,
  `verify-applied` and clean-replay `verify-series` plus a fresh native build
  pass. Limitations: CPU only, no GPU/device tier, no async completion, no
  single-model all-three validation because paged-KV and expert-demand model
  scopes are disjoint in the validated set.


## R11.9 complete CPU streaming execution verification and evidence

- Default deterministic suite additions: `r11_9_cpu_completion` (14 tests:
  seven-combination matrix, all-three Qwen2MoE parity with F32/no-flash,
  F16/flash, BF16/no-flash, independent dense/expert/KV zeroing, atomic
  replacement, ID reuse/stale handles, shared model resources/multi-context
  in-flight busy and concurrent reads, context shutdown, callback failure/
  release failure cleanup, repeated sessions) and `r11_9_native_cancel`
  (raw native cancellation with `Cancelled` release and retry).
- Native patch series now has 8 ordered patches (`patches/0001..0008` +
  manifest); `sh scripts/verify-native-pin.sh` and
  `python3 scripts/native_patches.py verify-series` clean-replay all eight
  patches and reproduce 24 changed files; fresh isolated native checkout/build
  passed. Upstream pin remains `v0.5.0` / `7fe450e19305b828c199d602c23a8337aaa1f03b`.
- Real-model validation:
  - `streaming_native_real` (Qwen2.5-1.5B Q4_0 dense+paged) preserved with
    four-case parity `0.000000000` and dense/paged counters;
  - `streaming_expert_native_real` real dense+dynamic-experts on
    DeepSeek-Coder-V2-Lite Q4_K_M: prompt/next parity `0.000000000`, dense
    consume 2, expert consume 1290, 52 windows, copied 0; independent dense/
    expert zeroing diffs `1.831229687` / `15.349809647`;
  - real all-three remains unavailable: only local MoE model is MLA
    `deepseek2`, which current validated paged-KV scope rejects explicitly.
    Deterministic `tiny-qwen2moe.gguf` exercises all three together (not
    claimed as real-model validation).
- Evidence: `docs/evidence/R11_9_CPU_COMPLETION/streaming_native_benchmark.json`
  (includes `unified.all_three_qwen2moe`, observation overhead, replacement
  and lifecycle timings) and
  `docs/evidence/R11_9_CPU_COMPLETION/real_deepseek_coder_v2_lite_dense_experts.json`.
- Full `sh scripts/verify.sh`, strict Clippy, rustdoc `-D warnings`, MSRV
  1.88, real tests and benchmark reproducibility are run at completion; local
  workspace result: **492 passed, 0 failed, 41 ignored** (see README for
  latest verified count).


## R12.0 provider-neutral GPU/device foundation verification and evidence

- Default deterministic suite additions: `forge-staging` `gpu_driver` unit
  tests (2: C ABI struct layout/offset assertions, contract version query) and
  `crates/forge-core/tests/gpu_foundation.rs` (4 CPU-safe tests: CPU runtime/
  device/default stream/observation, pageable host IO and H2H transfer with
  stats/errors, leases/bindings/deferred drop, placement/cross-runtime errors
  and runtime shutdown with live handles). Workspace default result:
  **498 passed, 0 failed, 48 ignored**.
- Native pin/patch series unchanged: `sh scripts/verify-native-pin.sh` and
  `python3 scripts/native_patches.py verify-series "$FORGE_LLAMA_DIR/src"`
  clean-replay the eight patches and reproduce 24 changed files from pin
  `v0.5.0` / `7fe450e19305b828c199d602c23a8337aaa1f03b`. No new native patch
  was added; the GPU driver layer lives in `crates/forge-staging/native/`.
- Real CUDA driver validation (opt-in/ignored, requires `libcuda.so` and a
  CUDA GPU; not run in ordinary CPU CI):

  ```sh
  cargo test -p forge-core --test gpu_foundation_cuda --locked -- --ignored --nocapture --test-threads=1
  ```

  Local result on 2026-12-17: **7 passed, 0 failed** on NVIDIA GeForce RTX
  3050 Laptop GPU (compute 8.6, 4 GiB total, driver 620.85.02, CUDA UMD 13.5).
  Coverage: discovery/init/capabilities, pinned async H2D/D2D/D2H + pageable
  synchronous H2D/D2H + H2H, external host registration (no copy), runtime-
  minted device views, leases/bindings/busy/deferred drop, events/fences and
  cross-stream handoff, same-stream reuse/unordered conflict, cancellation
  refusal (`CancellationUnsupported`) with non-destructive wait, typed OOM
  and allocation churn with counters returning to zero, shutdown with pending
  work. The existing 9 ignored `forge-staging` real-driver tests also pass.
- Benchmark/evidence:

  ```sh
  cargo run --quiet -p forge-core --example gpu_foundation_bench --locked \
    > docs/evidence/R12_0_GPU_FOUNDATION/gpu_foundation_benchmark.json
  ```

  JSON covers allocation/release, host registration, device views, pinned vs
  pageable transfers (latency and throughput sizes), D2D, H2H, stream/event/
  fence overhead, observation overhead, measured single-vs-dual stream wall
  time, final zero-leak stats and byte-verification flags. See
  [`R12_0_GPU_ARCHITECTURE.md`](R12_0_GPU_ARCHITECTURE.md) for the selected
  results table. Multi-stream numbers are measured host wall time only; no
  deterministic overlap or kernel concurrency claim is made.
- **Blocked:** pinned ggml CUDA backend build/load (`native/build-cuda` /
  `FORGE_LLAMA_BUILD_DIR=build-cuda`) because `nvcc`, CUDA toolkit headers and
  `libcudart.so.13`/`libcublas*.so.13` are absent; the existing artifact fails
  to load missing those libraries. This is a ggml CUDA backend limitation only;
  R12.0 validates the CUDA driver API without a toolkit and does not claim
  dense/expert/paged-KV CUDA kernels or GPU model execution.
- R12.0 baseline: `sh scripts/verify.sh`, strict Clippy, fmt and rustdoc
  `-D warnings` passed; at R12.1 the MSRV 1.88 check was re-run successfully
  with the isolated `/var/tmp/forge-toolchain/rustup` toolchain (see R12.1
  section below).
- Existing R11.8/R11.9 evidence directories are untouched.


## R12.1 CUDA native backend integration verification and evidence (historical blocked run; completed in R12.1.1 below)

- New CPU-safe tests: `gpu_backend_integration` (3 tests: truthful CPU/CUDA
  device mapping and explicit non-import resource contract, CPU ggml session
  open/synchronize/host-buffer bridge/shutdown behavior, unknown-device and
  shutdown typed errors). Workspace default result with R12.1:
  **501 passed, 0 failed, 49 ignored**; all existing R11.4–R11.9 and R12.0
  CPU-safe suites remain green.
- Real R12.0 hardware tests remain green: 7/7 `gpu_foundation_cuda` (including
  the new `device_pci_bus_id` query) and 9/9 ignored `forge-staging` driver
  tests. R12.0 benchmark evidence under `docs/evidence/R12_0_GPU_FOUNDATION/`
  is preserved.
- New ignored real backend proof test (requires CUDA-enabled native build +
  runtime libraries + GPU): `cargo test -p forge-core --test
  gpu_backend_cuda_real --locked -- --ignored --nocapture --test-threads=1`.
  It maps R12.0↔ggml CUDA identity, verifies an R12.0 pinned/device roundtrip,
  runs deterministic F32 matmul through ggml CUDA using R12.0 pinned host
  buffers through the safe copy bridge, compares with a scalar CPU reference
  (`<= 1e-4`), synchronizes and asserts cleanup. **Not run on this host**:
  blocked by missing CUDA toolkit/CMake; see below.
- Separated CUDA backend pipeline commands and actual results on 2026-12-17:

  ```sh
  sh scripts/setup-native-cuda.sh --inspect --json docs/evidence/R12_1_CUDA_NATIVE_BACKEND/environment_inspection.json
  sh scripts/setup-native-cuda.sh --check
  sh scripts/setup-native-cuda.sh --verify-artifact --json docs/evidence/R12_1_CUDA_NATIVE_BACKEND/existing_artifact_verification.json
  sh scripts/setup-native-cuda.sh --verify-load --json docs/evidence/R12_1_CUDA_NATIVE_BACKEND/existing_artifact_load_probe.json
  cargo run --quiet -p forge-core --example cuda_backend_proof --locked > docs/evidence/R12_1_CUDA_NATIVE_BACKEND/native_backend_proof_blocked.json
  ```

  Observed: inspect exit 0 with status `blocked` listing missing CMake, `nvcc`,
  CUDA headers, `libcudart`/`libcublas`/`libcublasLt`; DRIVER API works (13.5,
  1 GPU RTX 3050 Laptop GPU, driver 620.85.02); `--check` exits non-zero;
  `--verify-artifact` exit 0 (prebuilt artifact SHA-256
  `2145d762fb7be3b0cbc8b021ce48cefebfdab332be1d8da5bb1444024b227a8a`, symbols
  present, `GGML_CUDA=ON`, CUDA compiler 13.2.51, but stale vs current patched
  source and missing runtime libraries); `--verify-load` exit 4 with
  `libcudart.so.13: cannot open shared object file`;
  `cuda_backend_proof` exit 2 with structured blocked JSON
  (`driver_runtime_only`, `executed_on_gpu=false`).
- `--clean-build` removes only an external build directory inside
  `FORGE_LLAMA_DIR` after safety validation, and `--expected-sha256` enables
  clean-rebuild artifact hash comparison. Not runnable here without toolkit.
- Native pin/eight-patch replay remains unchanged and verified by
  `sh scripts/verify-native-pin.sh`; no new upstream patch added.
- **Blocked:** pinned ggml CUDA backend rebuild/load and native GPU execution
  proof require CMake and a CUDA development toolkit (`nvcc`, headers,
  `libcudart.so.13`/`libcublas.so.13`/`libcublasLt.so.13`). See
  [`R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md`](R12_1_CUDA_NATIVE_BACKEND_INTEGRATION.md)
  for the minimal unlock procedure.
- Documentation links/fixtures, fmt, strict Clippy, rustdoc `-D warnings`,
  `sh scripts/verify.sh` pass. MSRV 1.88 check uses the isolated
  `/var/tmp/forge-toolchain/rustup` toolchain and passes.


## R12.1.1 CUDA toolchain enablement and native GPU execution verification

R12.1.1 resolved the R12.1 toolkit blocker by discovering a pre-existing
extracted user-cache toolchain (no package installation) and validating every
stage separately. It is reported as distinct categories below.

### Environment/toolchain activation

```sh
CACHE="/home/neon/.cache/ramforge-toolchain/root"
export CUDA_HOME="$CACHE/opt/cuda" CUDA_PATH="$CACHE/opt/cuda" CUDAToolkit_ROOT="$CACHE/opt/cuda"
export PATH="$CACHE/usr/bin:$CACHE/opt/cuda/bin:$PATH"
export LD_LIBRARY_PATH="$CACHE/opt/cuda/lib64:$CACHE/opt/cuda/targets/x86_64-linux/lib:$CACHE/usr/lib:$FRESH/build-cuda/bin:${LD_LIBRARY_PATH:-}"
export FORGE_LLAMA_DIR="/var/tmp/forge-toolchain/native-r1211"
export FORGE_LLAMA_BUILD_DIR="build-cuda"
```

- Toolchain: CUDA 13.5.37 (`nvcc`, headers, `libcudart.so.13`,
  `libcublas.so.13`, `libcublasLt.so.13`), CMake 4.5.1, GCC 16.2.1 host
  compiler; driver 620.85.02 / CUDA UMD 13.5, RTX 3050 Laptop GPU.
- Fresh isolated checkout: `/var/tmp/forge-toolchain/native-r1211/src` at pin
  `7fe450e19305b828c199d602c23a8337aaa1f03b` with all eight patches applied and
  verified (24 files, clean replay). Build tree:
  `/var/tmp/forge-toolchain/native-r1211/build-cuda`.

### Commands and results

```sh
sh scripts/setup-native-cuda.sh --inspect --json docs/evidence/R12_1_1_CUDA_ENABLEMENT/environment_inspection.json
sh scripts/setup-native-cuda.sh --check --json docs/evidence/R12_1_1_CUDA_ENABLEMENT/setup_check.json
sh scripts/setup-native-cuda.sh --runtime-smoke --json docs/evidence/R12_1_1_CUDA_ENABLEMENT/cuda_runtime_smoke.json
sh scripts/setup-native-cuda.sh --clean-build
sh scripts/setup-native-cuda.sh --verify-artifact --json docs/evidence/R12_1_1_CUDA_ENABLEMENT/artifact_verification.json   --expected-sha256 1a1f6d7bbaf111edccecd11e0481ee0f7dbca9fbd530b9b926a1638c20ee4207
sh scripts/setup-native-cuda.sh --verify-load --json docs/evidence/R12_1_1_CUDA_ENABLEMENT/backend_load.json
cargo test -p forge-core --test gpu_backend_cuda_real --locked -- --ignored --nocapture --test-threads=1
cargo run --quiet -p forge-core --example cuda_backend_proof --locked > docs/evidence/R12_1_1_CUDA_ENABLEMENT/native_backend_proof.json
cargo run --quiet -p forge-core --example cuda_backend_bench --locked > docs/evidence/R12_1_1_CUDA_ENABLEMENT/cuda_backend_benchmark.json
```

Results by category:

1. **CUDA Runtime API smoke:** compile/run pass; `device_count=1`, RTX 3050
   Laptop GPU, cc 8.6, `runtime_version=driver_version=13050`, 1 MiB
   `cudaMalloc`/H2D/D2H/`cudaDeviceSynchronize` verified
   (`allocation_transfer_sync_ok=true`).
2. **ggml CUDA build/artifact/load:** clean build passed; artifact
   `libggml-cuda.so.0.25.1` SHA-256
   `1a1f6d7bbaf111edccecd11e0481ee0f7dbca9fbd530b9b926a1638c20ee4207`
   (`GGML_CUDA=ON`, `GGML_CPU=ON`, `GGML_CPU_REPACK=ON`, `GGML_CUDA_FA=ON`,
   `GGML_CUDA_GRAPHS=ON`, `GGML_CUDA_NCCL=OFF`, arch `86-real`, 1116 exported
   symbols, all required CUDA exports, no missing runtime libraries, not
   stale); dynamic load/runtime initialization passed with devices `CUDA0`
   (GPU) and `CPU`.
3. **R12.0 real CUDA Driver API tests:** `gpu_foundation_cuda` 7/7 pass
   (including PCI bus id query); `forge-staging` ignored driver tests 9/9 pass.
4. **R12.1 CPU-safe backend integration tests:** `gpu_backend_integration` 3/3
   pass (CPU mapping, explicit non-import contract, CPU session/bridge/shutdown).
5. **Native ggml CUDA computation:** `gpu_backend_cuda_real` 1/1 pass and
   `cuda_backend_proof` status `complete`, `executed_on_gpu=true`; mapping
   `PciBusId` (`0000:01:00.0` → `CUDA0`), backend `CUDA0`, default buffer type
   `CUDA0`; F32 matmul `K=16,M=4,N=8` vs scalar CPU reference
   `max_abs_diff=2.4e-7` (tolerance `1e-4`); R12.0 64 KiB async H2D/D2H data
   verified; repeated operations, second session reopen and shutdown verified;
   owned bytes/inflight/leases zero.
6. **Default CPU suites:** CPU-only build `501 passed, 0 failed, 49 ignored`;
   CUDA-enabled build default suite `501 passed, 0 failed, 49 ignored` (CPU
   execution remains functional with CUDA build).
7. **Docs/fixtures/lint/MRSV:** docs links, fixtures, fmt, strict Clippy,
   rustdoc `-D warnings`, native pin/eight-patch replay, MSRV 1.88 check
   (`RUSTUP_TOOLCHAIN=1.88.0 cargo check --workspace --locked --all-targets`),
   and `sh scripts/verify.sh` pass.
8. **Benchmark evidence:** `cuda_backend_benchmark.json` p50: backend open
   144,104 ns; idle sync 1,881 ns; R12 alloc/release pair 840,321/287,686 ns;
   R12 H2D/D2H 16 MiB 5,575,232/5,033,696 ns; ggml upload 44,679 ns; matmul
   end-to-end 46,035 ns; download 19,195 ns; sync after compute 508 ns; parity
   `max_abs_diff=3.34e-6`; cleanup zero.

Evidence directory: `docs/evidence/R12_1_1_CUDA_ENABLEMENT/` including
`environment_inspection.json`, `setup_check.json`, `cuda_runtime_smoke.json`,
`toolchain_and_build_summary.json`, `native_cuda_build.log`,
`artifact_verification.json`, `backend_load.json`, `native_backend_proof.json`,
`native_proof_test.log`, `cuda_backend_benchmark.json` and logs. Original
R12.0/R12.1 evidence is preserved. Details:
[`R12_1_1_CUDA_ENABLEMENT.md`](R12_1_1_CUDA_ENABLEMENT.md).


## R12.4 CUDA paged KV and native attention verification

R12.4 was validated on a clean eleven-patch native checkout at
`/var/tmp/forge-toolchain/native-r1211` using the pre-existing cached CUDA
13.5.37/CMake 4.5.1 toolchain (no package installation or system change).
Artifact `libggml-cuda.so.0.25.1` SHA-256
`73436fe3d063f07f2764ca8e7a2c1dd4cb7056cad6405b13414d3d9beb90d2fd`; patch 0011
SHA-256 `3775f9d4aaca848b1db51afdba6d2721a821d1c2b61d4c9e2eee3248ad1ca8d3`;
upstream pin unchanged `7fe450e19305b828c199d602c23a8337aaa1f03b` (11 patches,
29 changed files).

Commands (CUDA environment activated as in section R12.1.1):

```sh
python3 scripts/native_patches.py hash-check
python3 scripts/native_patches.py verify-series /var/tmp/forge-toolchain/native-r1211/src
FORGE_LLAMA_DIR=/var/tmp/forge-toolchain/native-r1211 sh scripts/setup-native-cuda.sh --clean-build
sh scripts/setup-native-cuda.sh --verify-artifact --expected-sha256 73436fe3d063f07f2764ca8e7a2c1dd4cb7056cad6405b13414d3d9beb90d2fd
sh scripts/setup-native-cuda.sh --verify-load
sh scripts/setup-native-cuda.sh --runtime-smoke
FORGE_PAGED_KV_MODEL=<local-qwen2.5-1.5b-q4_0.gguf>   cargo test -p forge-core --test cuda_paged_kv_real --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test gpu_paged_kv_cpu_contract --locked -- --nocapture
cargo run --quiet -p forge-core --example cuda_paged_kv_proof --locked
cargo run --quiet -p forge-core --example cuda_paged_kv_bench --locked
cargo test --workspace --locked            # CUDA-enabled build
# CPU-only full verification on isolated eleven-patch tree:
FORGE_LLAMA_DIR=/var/tmp/forge-toolchain/native-r1211 FORGE_LLAMA_BUILD_DIR=build \
  sh scripts/verify.sh
```

Results by category:

1. **Native patch replay/clean build/load:** 11 patches apply cleanly to the
   pinned v0.5.0 commit and reproduce 29 changed files; clean CUDA and CPU
   builds passed; artifact verification requires/observes the four patch-0011
   paged-KV procs (`ggml_cuda_paged_kv_store/attn`,
   `ggml_backend_cuda_paged_kv_store/attn`) plus prior exports; load probe
   registered `CUDA0` + `CPU`; runtime smoke passed.
2. **Real R12.4 CUDA paged-KV tests:** `cuda_paged_kv_real` **5/5 passed** —
   standalone GQA F32/F16/BF16 parity + append/lifecycle, tiny-qwen2moe
   F32/F16/BF16 model prefill/decode/page-boundary append/corruption,
   multi-sequence/COW/immutable/error/lifecycle coverage, and real
   Qwen2.5-1.5B Q4_0 behavioral/remapping/corruption validation. R12.3 expert
   regression **3/3**, R12.2 dense **2/2**, R12.1 proof **1/1**, R12.0 driver
   **7/7**, `forge-staging` ignored **9/9**.
3. **CUDA-enabled default workspace suite:** **511 passed, 0 failed, 59
   ignored** (includes the two new CPU-safe `gpu_paged_kv_cpu_contract` tests
   and all preserved R11.4–R12.3 tests).
4. **CPU-only full verification:** `scripts/verify.sh` on the isolated
   eleven-patch tree passed: docs 284 links in 53 files/0 missing, 28 structural fixtures,
   fixture SHA manifest, native pin replay, rustfmt, strict Clippy, workspace
   tests **511 passed, 0 failed, 59 ignored**, and `devices` example. Proof
   example emits `status=complete`, `executed_on_gpu=true`, pointer identity
   verified, CPU parity `2.4e-7`, remapped mapping diff `0.0`, corruption diff
   `1.19050074`, `payload_copy_bytes=0`, `metadata_transfer_bytes=1020`, zero
   leaks; benchmark emits `status=complete`, store p50 `134,557 ns`, attention
   p50 `2,589,339 ns`, parity `3.6e-7`, `payload_copy_bytes=0`, zero leaks.
5. **Additional checks:** `cargo fmt --all -- --check`, strict Clippy,
   `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked`, and
   MSRV Rust 1.88 `cargo check --workspace --locked --all-targets` passed.

Evidence: `docs/evidence/R12_4_CUDA_PAGED_KV_ATTENTION/` (`README.md` there
lists every JSON/log). Capability matrix:
`docs/evidence/R12_4_CUDA_PAGED_KV_ATTENTION/capability_matrix.json`. Strict
Qwen2.5 Q4_0 logit parity is not claimed; the test reports measured spread,
argmax/top-k, exact remapping and corruption proof.

## R12.3 CUDA dynamic expert streaming verification

R12.3 was validated on a clean ten-patch native checkout at
`/var/tmp/forge-toolchain/native-r1211` using the pre-existing cached CUDA
13.5.37/CMake 4.5.1 toolchain (no package installation or system change).
Artifact `libggml-cuda.so.0.25.1` SHA-256
`6fa91d5b6bacda5ea2d5de5e7cc65f3daa2679715cfff72aa3c9c23d943c221c`; patch 0010
SHA-256 `eac158e6c83bc59ed58b49c18afab94f9d2be018bfc9b6ce912398b94806a2a0`;
upstream pin unchanged `7fe450e19305b828c199d602c23a8337aaa1f03b` (10 patches,
26 changed files).

Commands (CUDA environment activated as in section R12.1.1):

```sh
python3 scripts/native_patches.py hash-check
python3 scripts/native_patches.py verify-series /var/tmp/forge-toolchain/native-r1211/src
FORGE_LLAMA_DIR=/var/tmp/forge-toolchain/native-r1211 sh scripts/setup-native-cuda.sh --clean-build
sh scripts/setup-native-cuda.sh --verify-artifact --expected-sha256 6fa91d5b6bacda5ea2d5de5e7cc65f3daa2679715cfff72aa3c9c23d943c221c
sh scripts/setup-native-cuda.sh --verify-load
sh scripts/setup-native-cuda.sh --runtime-smoke
cargo test -p forge-core --test cuda_expert_streaming_real --locked -- --ignored --nocapture --test-threads=1
cargo run --quiet -p forge-core --example cuda_expert_streaming_proof --locked
cargo run --quiet -p forge-core --example cuda_expert_streaming_bench --locked
cargo test --workspace --locked            # CUDA-enabled build
# CPU-only full verification on isolated ten-patch tree:
FORGE_LLAMA_DIR=/var/tmp/forge-toolchain/native-r1211 FORGE_LLAMA_BUILD_DIR=build \
  sh scripts/verify.sh
```

Results by category:

1. **Native patch replay/clean build/load:** 10 patches apply cleanly to the
   pinned v0.5.0 commit and reproduce 26 changed files; clean CUDA and CPU
   builds passed; artifact verification requires/observes both patch 0010
   exports plus the R12.2 device-pointer export; load probe registered `CUDA0`
   + `CPU`; runtime smoke passed.
2. **Real R12.3 CUDA expert tests:** `cuda_expert_streaming_real` **3/3
   passed** — standalone direct/policy/lifecycle test, real CUDA-offloaded
   `tiny-qwen2moe` model test (6 tensors / 24 experts, 15/15 native
   consumption, GPU parity `0`, CPU parity `0.000015847385`, overwrite logit
   change `0.04974506`, 30 total consumptions, bounded replacement, zero-leak
   cleanup), and shared-session/validation/release test. R12.2 dense
   regression **2/2**, R12.1 proof **1/1**, R12.0 driver **7/7**,
   `forge-staging` ignored **9/9**.
3. **CUDA-enabled default workspace suite:** **509 passed, 0 failed, 54
   ignored** (includes new `mul_mat_id`/CPU-refusal contract tests and shared
   registry coverage; all R11.4–R12.2 tests preserved).
4. **CPU-only full verification:** `scripts/verify.sh` on the isolated
   ten-patch tree passed: docs 259 links/0 missing, 28 structural fixtures,
   fixture SHA manifest, native pin replay, rustfmt, strict Clippy, workspace
   tests **509 passed, 0 failed, 54 ignored**, and `devices` example. Proof
   example emits `status=complete`, `executed_on_gpu=true`, pointer/table
   identity verified, `execution_staging_copy_bytes=0`, parity `4.8e-7`;
   benchmark emits `status=complete`, parity/cross-check within tolerance,
   zero staging copy and zero-leak cleanup.
5. **Additional checks:** `cargo fmt --all -- --check`, strict Clippy,
   `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked`, and
   MSRV Rust 1.88 `cargo check --workspace --locked --all-targets` passed.

Evidence: `docs/evidence/R12_3_CUDA_EXPERT_STREAMING/` (`README.md` there lists
every JSON/log). Capability matrix:
`docs/evidence/R12_3_CUDA_EXPERT_STREAMING/capability_matrix.json`. At R12.3
time R12.4 CUDA paged KV remained unsupported/not started (later added above).

## R12.2 CUDA dense streaming and shared resource architecture verification

R12.2 was validated on a clean nine-patch native checkout at
`/var/tmp/forge-toolchain/native-r1211` using the pre-existing cached CUDA
13.5.37/CMake 4.5.1 toolchain (no package installation or system change).
Artifact `libggml-cuda.so.0.25.1` SHA-256
`bf38e9f0d7446229bd17dabda22918f7675bde43db00c974827dca983687b34e`; patch 0009
SHA-256 `f66e4aafb0c4873259809c538a0b41993b641f918b306a85e014a3572a3f4345`;
upstream pin unchanged `7fe450e19305b828c199d602c23a8337aaa1f03b` (9 patches,
26 changed files).

Commands (CUDA environment activated as in section R12.1.1):

```sh
python3 scripts/native_patches.py verify-series /var/tmp/forge-toolchain/native-r1211/src
FORGE_LLAMA_DIR=/var/tmp/forge-toolchain/native-r1211 sh scripts/setup-native-cuda.sh --clean-build
sh scripts/setup-native-cuda.sh --verify-artifact --expected-sha256 bf38e9f0d7446229bd17dabda22918f7675bde43db00c974827dca983687b34e
sh scripts/setup-native-cuda.sh --verify-load
cargo test -p forge-core --test cuda_dense_streaming_real --locked -- --ignored --nocapture --test-threads=1
cargo run --quiet -p forge-core --example cuda_dense_streaming_proof --locked
cargo run --quiet -p forge-core --example cuda_dense_streaming_bench --locked
cargo test --workspace --locked            # CUDA-enabled build
# CPU-only full verification on isolated nine-patch tree:
FORGE_LLAMA_DIR=/var/tmp/forge-toolchain/native-r1211 FORGE_LLAMA_BUILD_DIR=build \
  sh scripts/verify.sh
```

Results by category:

1. **Native patch replay/clean build/load:** 9 patches apply cleanly to the
   pinned v0.5.0 commit and reproduce 26 changed files; clean CUDA build passed;
   artifact verification requires the new
   `ggml_backend_cuda_buffer_from_device_ptr` export and passed; load probe
   registered `CUDA0` + `CPU`.
2. **Real R12.2 CUDA dense tests:** `cuda_dense_streaming_real` **2/2 passed**
   (post-registration upload, direct pointer match, in-place external update,
   replacement/stale generation/ID reuse, multiple readers, unbind/release while
   in flight, deferred destruction, validation errors, failed-matmul counting,
   runtime shutdown `Busy`, RuntimeOwned vs Registered ownership, zero-leak
   cleanup). R12.1 proof test `gpu_backend_cuda_real` **1/1**, R12.0
   `gpu_foundation_cuda` **7/7**, `forge-staging` ignored **9/9**.
3. **CUDA-enabled default workspace suite:** **506 passed, 0 failed, 51
   ignored** (includes 5 new shared `native_streaming` unit tests and all
   preserved R11.4/R11.7/R11.8/R11.9/R12.0/R12.1 tests).
4. **CPU-only full verification:** `scripts/verify.sh` on the isolated
   nine-patch tree passed: docs 207 links/0 missing, 28 structural fixtures,
   fixture SHA manifest, native pin replay, rustfmt, strict Clippy, workspace
   tests **506 passed, 0 failed, 51 ignored**, and `devices` example. R12.2
   proof example emits `status=complete`, `executed_on_gpu=true`,
   `device_pointer_matches_ggml_buffer_base=true`,
   `execution_staging_copy_bytes=0`, parity `7.2e-7` / `6e-7`,
   `destroyed_after_shutdown=1`; benchmark emits `status=complete`,
   direct/contiguous parity `3.34e-6`, zero copy/leak counters.
5. **Additional checks:** `cargo fmt --all -- --check`, strict Clippy,
   `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked` and
   MSRV Rust 1.88 `cargo check --workspace --locked --all-targets` passed.

Evidence: `docs/evidence/R12_2_CUDA_DENSE_STREAMING/` (`README.md` there lists
every JSON/log). Capability matrix:
`docs/evidence/R12_2_CUDA_DENSE_STREAMING/capability_matrix.json`. At R12.2
time R12.3 CUDA experts and R12.4 CUDA paged KV remained unsupported/future
work (both later added above).


## R15/R15.1 native operation safety verification

R15 and R15.1 add no native patch. Validation uses the unchanged **12-patch /
29-file** native series on pin `v0.5.0`
`7fe450e19305b828c199d602c23a8337aaa1f03b`.

CPU workspace and lint commands (with the pinned native checkout configured
through `FORGE_LLAMA_DIR` and `FORGE_LLAMA_BUILD_DIR=build`):

```sh
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo fmt --all -- --check
```

Historical R15 validation (before R15.1 corrections) recorded:

- Top-level CPU workspace result: **524 passed, 0 failed, 67 ignored** across
  59 test-binary summaries. The earlier aggregate of **527 passed, 0 failed,
  67 ignored** included three child-process result lines from terminal
  process-latch tests (`1 passed; 0 failed; 0 ignored; 0 measured; 168 filtered
  out` each); see `docs/evidence/R15_NATIVE_OPERATION_SAFETY/README.md` for the
  preserved raw log and clarification.
- CPU/failpoint unit tests use child processes for terminal
  `process_safety_observation` latch cases and cover staging quarantine,
  initialization/shutdown gates, failed operation retention, registry
  non-destruction and CPU-only preservation. Strict Clippy and rustfmt passed.
- Real RTX 3050 normal-path regressions: `gpu_foundation_cuda` 7/7,
  `gpu_backend_cuda_real` 1/1, `cuda_dense_streaming_real` 2/2,
  `cuda_expert_streaming_real` 3/3, `cuda_async_real` 3/3,
  `cuda_deferred_release_real` 2/2, `cuda_paged_kv_ownership_real` 3/3, and
  `cuda_paged_kv_real` 4/5 (the separate `FORGE_PAGED_KV_MODEL` Qwen2.5 test
  failed at its explicit missing-environment guard; no model was fetched).

R15.1 corrective validation (2026-12-18) recorded:

- Workspace CPU (`cargo test --workspace --locked`, top-level summaries):
  **531 passed, 0 failed, 68 ignored** across 59 test-binary summaries (lib
  tests: 175 passed, 2 ignored). Strict Clippy and rustfmt passed.
- CPU/child regression coverage includes event-destroy latch propagation,
  poll-quarantine transition latch, completion-fence failure latch, CPU
  preservation with Graph/Plan and fake-GPU refusal, H1 paged-KV/dispatch
  mutator refusal, paged-copy failure/report idempotence, operation-lease
  idempotence, and streaming process-latch resource observation.
- Safe RTX 3050 normal-path regressions: `gpu_foundation_cuda` 7/7,
  `gpu_backend_cuda_real` 1/1, `cuda_dense_streaming_real` 2/2,
  `cuda_expert_streaming_real` 3/3, `cuda_async_real` 3/3,
  `cuda_deferred_release_real` 2/2, `cuda_paged_kv_ownership_real` 3/3.
- `cuda_paged_kv_real` **4/4** non-model-env tests passed; the separate
  `FORGE_PAGED_KV_MODEL` Qwen2.5 test was skipped by its documented
  environment requirement (no model supplied or downloaded).
- Opt-in L2 test
  `gpu::safety::tests::cuda_failed_operation_timestamp_is_wall_clock_not_submit_time_in_child`
  **1/1** passed on the RTX 3050 using the existing non-destructive hidden
  local-quarantine test seam after an async D2D submission.

Limitations and non-claims: no hardware event-interop failure injection, no
GPU reset/device-loss validation, no same-process recovery guarantee, fatal
CUDA abort (`CUDA_CHECK`/`GGML_ABORT`) remains process-fatal, quarantined
resources can remain retained until process exit, and paged-KV leak prevention
was not validated with allocator instrumentation. CPU/local-seam tests are not
hardware fault-containment evidence. R13/R14 public contract versions, C
layouts and the native patch series are unchanged. No RAMforge adoption or
dependency-pin update is claimed. Evidence:
`docs/evidence/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS/` (current corrective
evidence) and `docs/evidence/R15_NATIVE_OPERATION_SAFETY/` (historical R15
evidence). See `docs/R15_NATIVE_OPERATION_SAFETY.md` and
`docs/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md`.


## NIGHT-DYNAMIC-EXPERT-2026-12-19 expert-streaming contract verification

Scope: R11.8/R12.3 contract audit, per-slot fallback and callback replacement
tests, and the R12.3 model-level release consumption-counter sync fix. No
native patch or pin change; the series remains **12 patches / 29 files** on
`v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b`.

Commands (Rust/Cargo 1.100.1; `FORGE_LLAMA_DIR` at the pinned native checkout;
CPU `FORGE_LLAMA_BUILD_DIR=build`; CUDA `build-cuda`):

```sh
sh scripts/check-docs.sh
sh scripts/check-fixtures.sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo test -p forge-core --test streaming_execution --locked
cargo test -p forge-core --test r11_9_cpu_completion --locked
cargo test -p forge-core --test r11_9_native_cancel --locked
cargo test -p forge-core --test native_streaming_cpu_contract --locked
cargo test -p forge-core --test public_api_contract --locked
cargo test -p forge-core --test cuda_expert_streaming_real --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_async_real --locked -- --ignored --nocapture --test-threads=1
```

Results:

- Documentation links **344 relative links in 62 files, 0 missing**; fixtures
  **28 structural + 5 model fixtures OK**; rustfmt and strict Clippy exit 0.
- CPU workspace: **533 passed, 0 failed, 69 ignored** across 59 top-level
  test-binary summaries (9 child-process result lines excluded from the
  top-level total).
- Focused CPU suites: `streaming_execution` **12/12** (includes
  `dynamic_expert_partial_tensor_binding_falls_back_per_slot` and
  `dynamic_callback_scoped_replacement_consumes_latest_binding_and_cleans_old`),
  `r11_9_cpu_completion` 14/14, `r11_9_native_cancel` 1/1,
  `native_streaming_cpu_contract` 2/2, `public_api_contract` 6/6.
- RTX 3050 Laptop GPU (driver 620.85.02, 3790 MiB visible): normal-path
  `cuda_expert_streaming_real` **4/4** (includes new
  `native_cuda_model_external_experts_release_syncs_native_consumption_counts`,
  exercising `gpu_expert_release_buffer` and
  `gpu_expert_release_buffer_with_completion` without a prior observation
  query; baseline F32 tiny-qwen2moe proof remains `consumed_resources=15`,
  `native_consumptions=15`, GPU parity `0`, CPU parity `0.000015847385`,
  corrupted consumptions `30`, corrupted logit diff `0.04974506`);
  `cuda_async_real` **3/3**.
- Contract clarifications: unbound selected expert slots fall back per
  expert/tensor to model-owned storage on R11.8 CPU and model-level R12.3 CUDA
  while bound resources report native `consume_count` and `copied_bytes = 0`;
  standalone R12.3 `mul_mat_id_selected*` rejects unbound selected experts;
  model-level release now preserves native consumption counts; callback-scoped
  CUDA demand-time upload/binding remains unsupported and is tracked as a
  separate proposed contract.

Limitations: no hardware fault-injection/reset/device-loss or same-process
recovery validation; no quantized/F16/BF16 CUDA expert execution parity;
mutable expert resources unsupported; callback-scoped CUDA demand-time
execution not implemented; no model was downloaded; manual validation remains
`NOT TESTED`. Evidence and sanitized logs:
`docs/evidence/NIGHT_DYNAMIC_EXPERT_2026-12-19/`.


## NIGHT-CUDA-DEMAND-STREAMING-2026-12-19 callback CUDA demand and fallback verification

Scope: additive callback-scoped CUDA external-expert demand execution during
active decode (synchronous targeted H2D upload, callback-window bind/replace/
unbind/release-completion, rollback/cleanup, sole-context enforcement) and
native model-storage fallback/coverage counters. Native patch
`0013-expert-fallback-coverage-counters.patch` extends the ordered series to
**13 patches / 29 changed files** on unchanged upstream pin `v0.5.0`
`7fe450e19305b828c199d602c23a8337aaa1f03b`; public contract versions
`CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION = 1` and
`EXPERT_FALLBACK_CONTRACT_VERSION = 1`. RAMforge pin remains
`52dd15a949915c27042aa3f603487ee4bf8dffba` (unchanged).

Environment: Rust/Cargo `1.100.1`; CPU `FORGE_LLAMA_BUILD_DIR=build`, CUDA
`build-cuda`; RTX 3050 Laptop GPU driver `620.85.02` (nvidia-smi 4096 MiB
total / CUDA init logs 3790 MiB visible); committed F32 `tiny-qwen2moe`
fixture; no model downloads; no hardware fault injection/reset; manual
validation `NOT TESTED`.

```sh
python3 scripts/native_patches.py hash-check
python3 scripts/native_patches.py verify-applied "$FORGE_LLAMA_DIR/src"
python3 scripts/native_patches.py verify-series "$FORGE_LLAMA_DIR/src"
sh scripts/check-docs.sh
sh scripts/check-fixtures.sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo test -p forge-core --test streaming_execution --locked
cargo test -p forge-core --test public_api_contract --locked
cargo test -p forge-core --test cuda_expert_demand_streaming_real --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_expert_streaming_real --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_async_real --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_deferred_release_real --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_paged_kv_ownership_real --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test gpu_foundation_cuda --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test gpu_backend_cuda_real --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_dense_streaming_real --locked -- --ignored --nocapture --test-threads=1
```

Results:

- Native manifest: **13 patches verified**, clean replay reproduces 29 changed
  files; CPU and CUDA native builds succeeded.
- Docs/fixtures/formatting/strict Clippy: 365 relative links in 65 files 0
  missing; 28 structural + 5 model fixtures OK; rustfmt and strict Clippy exit 0.
- CPU workspace: **533 passed, 0 failed, 72 ignored** across 60 top-level
  test-binary/doc-test summaries (child-process result lines excluded).
- Focused CPU: `streaming_execution` **12/12** (adds full-binding fallback=0
  and partial-binding positive fallback/bytes assertions);
  `public_api_contract` **6/6** (new public types/constants).
- RTX 3050 `cuda_expert_demand_streaming_real` **3/3**:
  - upload/bind/consume/parity/corruption/replacement/release-completion:
    4 callback windows, 28 resources incl. 1 replaced probe, 27 external
    consumptions, GPU parity `0`, CPU parity `0.000015847385`, next GPU `0` /
    CPU `0.000020736828`, corruption diff `0.04974506`, stale binding/resource
    generation and invalid upload rejection, explicit completion destruction,
    zero native/runtime residue, full-binding fallback `0`;
  - failure/panic/release-error/sole-context rollback: all roll back to zero
    and retry matches baseline; second active context returns `Busy`;
  - partial/no-bind fallback: first_fallback `13` / first_bytes `6656` with
    external consumptions `2`; following no-bind decode keeps external
    consumptions `2` while cumulative fallback rises to `25`; exact per-tensor
    counts/bytes and release-callback snapshots verified.
- RTX 3050 regressions: `cuda_expert_streaming_real` **4/4** (R12.3 baseline
  remains 15 consumed resources / 15 consumptions, GPU parity `0`, CPU parity
  `0.000015847385`, corruption `0.04974506`), `cuda_async_real` **3/3**,
  `cuda_deferred_release_real` **2/2**, `cuda_paged_kv_ownership_real` **3/3**,
  `gpu_backend_cuda_real` **1/1**, `gpu_foundation_cuda` **7/7**,
  `cuda_dense_streaming_real` **2/2**.

Limitations: hardware proof is F32 `tiny-qwen2moe` only; F16/BF16/quantized
callback CUDA parity, real-model callback validation, async overlap/in-flight
cancellation and multi-context callback mutation are not claimed; fallback
counters cover routed expert tensors only and are cumulative model-lifetime
counters; no hardware fault injection/reset; no RAMforge edits/pin change;
manual validation `NOT TESTED`. Evidence logs and per-file results:
`docs/evidence/NIGHT_CUDA_DEMAND_STREAMING_2026-12-19/` and
[`CUDA_EXPERT_DEMAND_STREAMING.md`](CUDA_EXPERT_DEMAND_STREAMING.md).

`REAL-MOE-CUDA-VALIDATION-2026-12-19` audited this same contract and added no
code/API change: synthetic DeepSeek2-MLA and `Q4_K`/`Q8_0`/`Q5_0` probes passed
on RTX 3050; no local non-fixture F32 MoE artifact exists, and real DeepSeek
execution remains blocked by consumer policy/footprint rather than a native
contract gap. See [`REAL_MOE_CUDA_COMPATIBILITY.md`](REAL_MOE_CUDA_COMPATIBILITY.md)
and `docs/evidence/REAL_MOE_CUDA_VALIDATION_2026-12-19/`.

## Engineering stabilization validation (2026-12-19)

Final validation on the stabilized tree (native series **14 patches / 29
changed files**, code contract baseline `55166f9`, upstream pin `v0.5.0`
`7fe450e19305b828c199d602c23a8337aaa1f03b`; RTX 3050, CUDA toolchain cached;
no model downloads/copies; manual validation `NOT TESTED`). Logs and result
table: `docs/evidence/ENGINEERING_STABILIZATION_HARMONIZATION_2026-12-19/`;
findings/remediation/readiness:
[`ENGINEERING_STABILIZATION_AUDIT.md`](ENGINEERING_STABILIZATION_AUDIT.md),
[`ENGINEERING_STABILIZATION_REMEDIATION.md`](ENGINEERING_STABILIZATION_REMEDIATION.md),
[`ASYNC_PIPELINE_READINESS.md`](ASYNC_PIPELINE_READINESS.md),
[`CROSS_REPOSITORY_CONTRACT_MATRIX.md`](CROSS_REPOSITORY_CONTRACT_MATRIX.md)
and [`adr/0001-engineering-stabilization-async-readiness.md`](adr/0001-engineering-stabilization-async-readiness.md).

```sh
python3 scripts/native_patches.py hash-check
python3 scripts/native_patches.py verify-applied "$FORGE_LLAMA_DIR/src"
python3 scripts/native_patches.py verify-series "$FORGE_LLAMA_DIR/src"
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo test -p forge-staging --lib --locked -- --ignored --test-threads=1
cargo test -p forge-core --test gpu_foundation_cuda --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test gpu_foundation --locked -- --nocapture
cargo test -p forge-core --test cuda_async_real --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_deferred_release_real --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_dense_streaming_real --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_expert_streaming_real --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_expert_demand_streaming_real --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_paged_kv_ownership_real --locked -- --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_paged_kv_real --locked -- --ignored --nocapture --test-threads=1 \
  --skip native_cuda_model_paged_kv_qwen25_real_prefill_decode_append
cargo test -p forge-core --test gpu_backend_cuda_real --locked -- --ignored --nocapture --test-threads=1
sh scripts/check-docs.sh
sh scripts/check-fixtures.sh
```

Results:

- Native manifest: **14 patches verified**, clean replay reproduces 30 changed
  files (N2.3 folded paged multi-stream splitter fix into patch 0006; manifest
  SHA-256 `65a4b14b...`); CPU and CUDA native builds succeeded.
- Formatting/strict Clippy: exit 0; docs links 0 missing; fixtures 28
  structural + 5 model OK.
- CPU workspace: **547 passed, 0 failed, 78 ignored** across 69 top-level
  test-binary/doc-test summaries (includes N2.3 helper unit tests and
  `paged_kv_execution` **10/10** mixed multi-sequence coverage). RTX CUDA
  multi-sequence paged-KV test also includes a mixed continuation batch
  assertion.
- RTX 3050 hardware suites: `forge-staging` **11/11**; `gpu_foundation_cuda`
  **7/7**; `cuda_async_real` **3/3**; `cuda_deferred_release_real` **2/2**;
  `cuda_dense_streaming_real` **2/2**; `cuda_expert_streaming_real` **5/5**;
  `cuda_expert_demand_streaming_real` **5/5**;
  `cuda_paged_kv_ownership_real` **3/3**; `cuda_paged_kv_real` **5/5**
  applicable tests (local Qwen2.5 model-env test skipped because no model path
  was supplied); `gpu_backend_cuda_real` **1/1**; CPU `gpu_foundation`
  **4/4**.
- Limits: no hardware fault injection/device-loss, no live in-flight CUDA
  cancellation, no real-model forgeCORE execution in this campaign (RAMforge
  separately reported real DeepSeek Q4_K_M partial offload at `1bb3cfe` on
  unchanged pin `55166f9`), no populated model paged-KV fork or generic
  `Memory` surgery during GPU paged KV, no async overlap/scheduler claim and
  no performance claim. Manual validation **NOT TESTED**.
