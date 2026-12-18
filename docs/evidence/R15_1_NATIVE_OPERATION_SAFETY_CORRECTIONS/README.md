# R15.1 evidence — native operation safety corrections

Validation commands were run on 2026-12-18 against the R15.1 corrective
implementation commits, which are preserved in dependency order on the R15/R15.1
publication candidate:

- R15 implementation commits: `75b7562`, `a7eacbb`, `7bc2000`, `e39fa9a`,
  `f4241a2`
- R15.1 corrective commits: `78462ae`, `3a1f917`, `b79288b`, `42eaa91`,
  `06a4ba0`, `134c729`
- Public base before integration: `c35f08b23c0b8c5105e31c4d62f1b943f4cfe298`
  (R13/R14 code baseline `52dd15a949915c27042aa3f603487ee4bf8dffba` preserved)
- Native toolchain: pinned 12-patch / 29-file checkout with
  `FORGE_LLAMA_BUILD_DIR=build` for CPU tests and `build-cuda` with the CUDA 13
  runtime library directory for CUDA tests. No model was downloaded.
- Captured compiler output in the logs redacts the local workspace path as
  `<repo>` and the local toolchain checkout path in the command header as
  `<native-pin-checkout>`; test names, commands, counts and results are
  unchanged.

- `workspace_cpu_summary.log` — top-level summaries from
  `cargo test --workspace --locked`: **531 passed, 0 failed, 68 ignored**
  (59 test-binary summaries; lib tests 175 passed, 2 ignored). Child-process
  test output is omitted from this summary file.
- `clippy_strict.log` — `cargo clippy --workspace --all-targets --locked -- -D
  warnings` passed; `cargo fmt --all -- --check` passed.
- `cpu_r151_regression_tests.log` — named R15.1 unit/child regression test
  results from the CPU workspace run.
- `cuda_operation_timestamp.log` — RTX 3050 Laptop GPU, driver 620.85.02,
  3790 MiB visible: opt-in
  `gpu::safety::tests::cuda_failed_operation_timestamp_is_wall_clock_not_submit_time_in_child`
  passed 1/1 using the existing hidden local-quarantine test seam after an
  async D2D submission (no destructive hardware fault injection/reset).
- `cuda_regression_suites.log` — normal-path RTX 3050:
  `gpu_foundation_cuda` 7/7, `gpu_backend_cuda_real` 1/1,
  `cuda_dense_streaming_real` 2/2, `cuda_expert_streaming_real` 3/3,
  `cuda_async_real` 3/3, `cuda_deferred_release_real` 2/2,
  `cuda_paged_kv_ownership_real` 3/3.
- `cuda_paged_kv_real.log` — normal-path RTX 3050: 4/4 non-model-env tests
  passed; the external `FORGE_PAGED_KV_MODEL` Qwen2.5 test was skipped as
  documented and no model was supplied or downloaded.

CPU/mock/child tests and normal-path RTX 3050 tests are automated evidence.
The L2 test uses a non-destructive hidden test seam to quarantine a device; it
is not hardware fault injection. No GPU reset, device-loss, fatal CUDA abort
containment or same-process recovery is claimed. See
`docs/R15_1_NATIVE_OPERATION_SAFETY_CORRECTIONS.md`.
