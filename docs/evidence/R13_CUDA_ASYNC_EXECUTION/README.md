# R13 CUDA native asynchronous execution evidence

Machine-readable and log evidence for R13
(`docs/R13_CUDA_ASYNC_EXECUTION.md`):

- `native_patch_replay.log` — fresh-replay verification of all twelve patches
  on pinned v0.5.0 `7fe450e19305b828c199d602c23a8337aaa1f03b` (29 changed
  files; patch 0012 SHA-256
  `a540f7eb9880f8d1b97b6d442f4dba65a844ea4f32ef5467d8065fbc00750fb3`).
- `environment_inspection.json/.log`, `cuda_runtime_smoke.json/.log` — CUDA
  toolkit, driver, CMake, source and build-tree audit and real CUDA Runtime
  allocation/transfer/synchronize probe on the RTX 3050.
- `native_cuda_build.log`, `native_cpu_build.log` — native builds from the
  twelve-patch source (CUDA and isolated CPU).
- `artifact_verification.json/.log`, `backend_load.json/.log` — artifact hash
  `64c614ddb7d64d018861fc3d6efe36383e2643d6ba6d51a57217736c430cb192`,
  required export/proc checks (including `ggml_backend_cuda_record_event` and
  `ggml_backend_cuda_stream_wait_event`) and `CUDA0`+`CPU` load probe.
- `native_async_test.log` — real RTX 3050 `cuda_async_real` tests
  (**3 passed, 0 failed**): dense async event ordering/lifecycle/file staging,
  model context completion fence, async expert + paged-KV variants.
- `cuda_async_cpu_contract.log` — CPU-safe R13 contract tests
  (**3 passed, 0 failed**): host file staging, wait_timeout contracts, truthful
  CPU session/context rejection.
- `native_async_proof.json/.stderr` — JSON proof `status=ok`,
  `executed_on_gpu=true`, explicit event interop, dense async-vs-sync diff
  `0.0`, ordering change `8.404663086`, expert parity `4.768e-7`, paged-KV
  parity `8.941e-8`, model fence parity `0.0`, `copied_bytes=0`, deferred
  release, zero leaks.
- `cuda_async_benchmark.json/.stderr` — one measured RTX 3050 run: dense sync
  vs async targeted wait latencies, idle fence overhead, 16 MiB host staging
  throughput, and concurrent transfer+compute timeline (observed overlap ratio
  `1.0507` this run; no speedup claim).
- `cuda_build_workspace_tests.log` — CUDA-enabled default workspace suite
  (**514 passed, 0 failed, 62 ignored**).
- `cpu_full_verify.log` — full CPU `scripts/verify.sh` output on the isolated
  twelve-patch tree (**514 passed, 0 failed, 62 ignored**), including strict
  Clippy, docs, fixtures, native replay and example devices.
- `r12_4_paged_kv_regression_test.log` (5/5, with local Qwen2.5 Q4_0 model),
  `r12_3_expert_regression_test.log` (3/3), `r12_2_dense_regression_test.log`
  (2/2), `r12_1_proof_regression_test.log` (1/1),
  `r12_0_driver_regression_test.log` (7/7),
  `r12_0_staging_regression_test.log` (9/9, 2 filtered) — preserved real GPU
  regression evidence.
- `msrv_1_88_check.log` — Rust 1.88 workspace `--all-targets` MSRV check.
- `rustdoc.log` — `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked`.
- `capability_matrix.json` — evidence-backed R13 capability matrix including
  explicit event interop, async dense/expert/paged-KV, model completion fence,
  host staging and truthful unsupported entries (in-flight cancellation,
  shared stream adoption, multi-tier transitions, overlapped scheduler).
- `toolchain_and_build_summary.json` — concise hashes, artifact reference and
  validation counts.

Historical R11.6–R12.4 evidence directories are unchanged.
