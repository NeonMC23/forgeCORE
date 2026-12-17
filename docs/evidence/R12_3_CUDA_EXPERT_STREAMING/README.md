# R12.3 CUDA dynamic expert streaming evidence

Machine-readable and log evidence for R12.3 (`docs/R12_3_CUDA_EXPERT_STREAMING.md`):

- `native_patch_replay.log` — fresh-replay verification of all ten patches on
  pinned v0.5.0 `7fe450e19305b828c199d602c23a8337aaa1f03b` (26 changed files).
- `environment_inspection.json/.log`, `setup_check.json/.log` — CUDA toolkit,
  driver, CMake, source and build-tree audit.
- `cuda_runtime_smoke.json/.log` — real CUDA Runtime 1 MiB allocation/H2D/D2H/
  synchronize probe on the RTX 3050.
- `native_cuda_build.log` — clean CUDA backend rebuild from the ten-patch
  source, including artifact verification and dynamic load probe.
- `native_cpu_build.log` — isolated ten-patch CPU native build used for full
  CPU regressions.
- `artifact_verification.json/.log`, `backend_load.json/.log` — artifact hash
  `6fa91d5b6bacda5ea2d5de5e7cc65f3daa2679715cfff72aa3c9c23d943c221c`,
  required export/proc checks (including
  `ggml_backend_cuda_buffer_from_expert_ptrs` and
  `ggml_backend_cuda_buffer_get_expert_ptr`) and `CUDA0`+`CPU` load probe.
- `native_expert_test.log` — real RTX 3050 standalone direct/multi-expert,
  real tiny-qwen2moe model-level, and shared-session/validation/release tests
  (**3 passed, 0 failed**). Model metrics: 6 routed tensors / 24 external
  experts, 15 consumed resources / 15 native consumptions, overwritten external
  allocations 30 consumptions with logit change `0.04974506`, GPU parity `0`,
  CPU parity `0.000015847385`.
- `native_expert_proof.json/.stderr` — standalone JSON proof
  `status=complete`, `executed_on_gpu=true`, direct pointer/table identity
  verified, uploads after registration, in-place update/replacement parity
  `4.8e-7`, stale generation rejected, deferred release while in flight and
  zero-leak cleanup.
- `cuda_expert_streaming_benchmark.json/.stderr` — benchmark of registration,
  post-registration uploads, bind/replace/unbind/release, direct external
  `MUL_MAT_ID` `p50=4,596,836 ns` vs contiguous baseline `p50=1,398,639 ns`,
  observation/synchronize, parity cross-check and zero-leak cleanup. No speedup
  is claimed; the validated benefit is zero execution-time staging copy.
- `cuda_build_workspace_tests.log` — CUDA-enabled default workspace suite
  (**509 passed, 0 failed, 54 ignored**).
- `cpu_full_verify.log` — full CPU `scripts/verify.sh` output on the isolated
  ten-patch tree (**509 passed, 0 failed, 54 ignored**), including strict
  Clippy, docs, fixtures, native replay and example devices.
- `r12_2_dense_regression_test.log`, `r12_1_proof_regression_test.log`,
  `r12_0_driver_regression_test.log`, `r12_0_staging_regression_test.log` —
  preserved real GPU regression evidence (2/2 dense, 1/1 native proof, 7/7
  driver, 9/9 staging driver).
- `msrv_1_88_check.log` — Rust 1.88 workspace `--all-targets` MSRV check.
- `rustdoc.log` — `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked`
  documentation build.
- `capability_matrix.json` — evidence-backed three-mechanism capability matrix
  with `cuda_experts` updated from `unsupported` to
  `validated_for_f32_external_routed_experts`.
- `toolchain_and_build_summary.json` — concise hashes and artifact references.

Historical R11.6–R12.2 evidence directories are unchanged.
