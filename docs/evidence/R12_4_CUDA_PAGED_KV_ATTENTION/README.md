# R12.4 CUDA paged KV and native attention evidence

Machine-readable and log evidence for R12.4
(`docs/R12_4_CUDA_PAGED_KV_ATTENTION.md`):

- `native_patch_replay.log` — fresh-replay verification of all eleven patches on
  pinned v0.5.0 `7fe450e19305b828c199d602c23a8337aaa1f03b` (29 changed files;
  patch 0011 SHA-256
  `3775f9d4aaca848b1db51afdba6d2721a821d1c2b61d4c9e2eee3248ad1ca8d3`).
- `environment_inspection.json/.log`, `setup_check.json/.log` — CUDA toolkit,
  driver, CMake, source and build-tree audit.
- `cuda_runtime_smoke.json/.log` — real CUDA Runtime 1 MiB allocation/H2D/D2H/
  synchronize probe on the RTX 3050.
- `native_cuda_build.log` — clean CUDA backend rebuild from the eleven-patch
  source; `native_cpu_build.log` — isolated eleven-patch CPU native build.
- `artifact_verification.json/.log`, `backend_load.json/.log` — artifact hash
  `73436fe3d063f07f2764ca8e7a2c1dd4cb7056cad6405b13414d3d9beb90d2fd`,
  required export/proc checks (including `ggml_cuda_paged_kv_store/attn` and
  `ggml_backend_cuda_paged_kv_store/attn`) and `CUDA0`+`CPU` load probe.
- `native_paged_kv_test.log` — real RTX 3050 standalone F32/F16/BF16 GQA,
  standalone append/lifecycle, tiny-qwen2moe F32/F16/BF16 model
  prefill/decode/append, multi-sequence/COW/error and real Qwen2.5-1.5B Q4_0
  behavioral/remapping/corruption tests (**5 passed, 0 failed**).
- `gpu_paged_kv_cpu_contract.log` — CPU-safe layout validation and CPU/unpaged
  refusal contract tests (**2 passed, 0 failed**).
- `native_paged_kv_proof.json/.stderr` — standalone JSON proof
  `status=complete`, `executed_on_gpu=true`, direct pointer identity verified,
  CPU attention parity `2.4e-7`, remapped mapping diff `0.0`, in-place external
  page corruption diff `1.19050074`, `payload_copy_bytes=0`,
  `metadata_transfer_bytes=1020`, deferred release and zero-leak cleanup.
- `cuda_paged_kv_benchmark.json/.stderr` — benchmark of registration, binding,
  direct external store (`p50=134,557 ns` for 48 tokens x two layers), native
  paged attention (`p50=2,589,339 ns` for 4 queries over 48 keys, GQA 12/2,
  head_dim 128), observations/synchronize, parity `3.6e-7`,
  `payload_copy_bytes=0`, `copied_bytes=0` and zero-leak cleanup. No speedup
  over a contiguous KV cache is claimed.
- `cuda_build_workspace_tests.log` — CUDA-enabled default workspace suite
  (**511 passed, 0 failed, 59 ignored**).
- `cpu_full_verify.log` — full CPU `scripts/verify.sh` output on the isolated
  eleven-patch tree (**511 passed, 0 failed, 59 ignored**), including strict
  Clippy, docs, fixtures, native replay and example devices.
- `r12_3_expert_regression_test.log`, `r12_2_dense_regression_test.log`,
  `r12_1_proof_regression_test.log`, `r12_0_driver_regression_test.log`,
  `r12_0_staging_regression_test.log` — preserved real GPU regression evidence
  (3/3 expert, 2/2 dense, 1/1 native proof, 7/7 driver, 9/9 staging driver).
- `msrv_1_88_check.log` — Rust 1.88 workspace `--all-targets` MSRV check.
- `rustdoc.log` — `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked`
  documentation build.
- `capability_matrix.json` — evidence-backed six-mechanism capability matrix
  with `cuda_paged_kv` updated from `unsupported` to
  `validated_for_external_device_paged_kv_attention`.
- `toolchain_and_build_summary.json` — concise hashes and artifact references.

Historical R11.6–R12.3 evidence directories are unchanged.
