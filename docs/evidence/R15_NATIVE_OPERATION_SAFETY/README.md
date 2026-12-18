# R15 evidence — native operation safety

Historical validation snapshot from 2026-12-18 (before the R15.1
corrections; preserved as historical evidence). Commands were run with
`FORGE_LLAMA_DIR` pointing at the pinned 12-patch native checkout. CPU logs use
`FORGE_LLAMA_BUILD_DIR=build`; CUDA logs use `FORGE_LLAMA_BUILD_DIR=build-cuda`
plus the CUDA 13 runtime library directory. Captured compiler output in the
logs redacts the local workspace path as `<repo>`; test names, counts and
results are unchanged.

- `workspace_cpu_summary.log` — raw top-level test-result summaries from
  `cargo test --workspace --locked`, including three child-process result lines
  (`1 passed; 0 failed; 0 ignored; 0 measured; 168 filtered out` each). The
  actual top-level count across the 59 test-binary summaries is **524 passed,
  0 failed, 67 ignored**. The earlier aggregate of **527 passed, 0 failed,
  67 ignored** included those three child-process result lines from terminal
  process-latch tests; they are child-process outputs, not additional
  top-level test-binary results. This historical pre-R15.1 tree is superseded
  by the R15.1 corrective validation below.
- `cuda_foundation_backend_dense_real.log` — normal RTX 3050 path:
  `gpu_foundation_cuda` 7/7, `gpu_backend_cuda_real` 1/1,
  `cuda_dense_streaming_real` 2/2.
- `cuda_async_deferred_release_real.log` — normal RTX 3050 path:
  `cuda_async_real` 3/3, `cuda_deferred_release_real` 2/2.
- `cuda_expert_paged_kv_ownership_real.log` — normal RTX 3050 path:
  `cuda_expert_streaming_real` 3/3,
  `cuda_paged_kv_ownership_real` 3/3,
  `cuda_paged_kv_real` 4/5 passed. The remaining Qwen2.5 real-model test
  refused explicitly because `FORGE_PAGED_KV_MODEL` was not supplied; no
  external model was fetched or fabricated.

CPU/failpoint evidence is in the crate unit tests (`gpu::safety`,
`gpu::async_exec`) and uses child processes for terminal process-latch cases.
Strict Clippy and rustfmt passed. Native pin and applied patch verification
passed with the unchanged 12-patch / 29-file series. No hardware fault
injection, device reset, or hardware-validated quarantine/recovery test was
performed. See `docs/R15_NATIVE_OPERATION_SAFETY.md`.
