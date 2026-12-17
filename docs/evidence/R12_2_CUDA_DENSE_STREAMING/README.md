# R12.2 CUDA dense streaming evidence

Machine-readable and log evidence for R12.2 (`docs/R12_2_CUDA_DENSE_STREAMING.md`):

- `native_patch_replay.log` — fresh-replay verification of all nine patches on
  pinned v0.5.0 `7fe450e19305b828c199d602c23a8337aaa1f03b` (26 changed files).
- `environment_inspection.json/.log`, `setup_check.json/.log` — CUDA toolkit,
  driver, CMake, source and build-tree audit.
- `cuda_runtime_smoke.json/.log` — real CUDA Runtime 1 MiB allocation/H2D/D2H/
  synchronize probe on the RTX 3050.
- `native_cuda_build.log` — clean CUDA backend rebuild from the nine-patch
  source, including artifact verification and dynamic load probe.
- `native_cpu_build.log` — isolated nine-patch CPU native build used for full
  CPU regressions.
- `artifact_verification.json/.log`, `backend_load.json/.log` — artifact hash
  `bf38e9f0d7446229bd17dabda22918f7675bde43db00c974827dca983687b34e`,
  required export/proc checks and `CUDA0`+`CPU` load probe.
- `native_dense_test.log` — real RTX 3050 external dense registration,
  post-registration upload, direct native consumption, in-place update,
  replacement, stale generation, multiple readers, unbind/release while in
  flight, deferred destruction, validation errors, ID reuse and shutdown.
- `native_dense_proof.json/.stderr` — JSON proof `status=complete`,
  `executed_on_gpu=true`, `device_pointer_matches_ggml_buffer_base=true`,
  `execution_staging_copy_bytes=0`, parity `7.2e-7` / `6e-7`.
- `cuda_dense_streaming_benchmark.json/.stderr` — separated lifecycle,
  bind/unbind, post-registration upload, direct external matmul, contiguous
  baseline, observation and synchronization medians, parity `3.34e-6` and
  zero-leak cleanup.
- `cuda_build_workspace_tests.log` — CUDA-enabled default workspace suite
  (**506 passed, 0 failed, 51 ignored**).
- `cpu_full_verify.log` — full CPU `scripts/verify.sh` output on the isolated
  nine-patch tree (**506 passed, 0 failed, 51 ignored**), including strict
  Clippy, docs, fixtures, native replay and example devices.
- `r12_1_proof_test.log`, `r12_0_driver_tests.log`,
  `r12_0_staging_driver_tests.log` — preserved real GPU driver/backend
  regression evidence.
- `capability_matrix.json` — evidence-backed three-domain capability matrix.
- `toolchain_and_build_summary.json` — concise hashes and artifact references.

Historical R12.0/R12.1/R12.1.1 evidence directories are unchanged.
