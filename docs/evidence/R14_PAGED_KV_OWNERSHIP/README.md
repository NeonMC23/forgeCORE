# R14 ownership extension evidence (deferred release + paged-KV copy/fork/COW)

Machine-readable and log evidence for the RAMforge M3 dependency scope
(`docs/R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md`):

- `deferred_release_real_test.log` — real RTX 3050 `cuda_deferred_release_real`
  (**2 passed, 0 failed**): dense async release completion with leases/retained
  output, `ReleaseRequested -> Destroyed`, ABA/id-reuse isolation; paged
  standalone + model-level deferred release/cleanup. Logged evidence
  `outcome_deferred=true`, `generation_reuse_isolated=true`, `leaked=false`.
- `paged_kv_ownership_real_test.log` — real RTX 3050
  `cuda_paged_kv_ownership_real` (**3 passed, 0 failed**): D2D copy stats
  `bytes=128 d2d_delta=128 h2d_delta=0 d2h_delta=0 host_staging_bytes=0`,
  payload readback parity, event-fence ordered attention, mapped/immutable
  rejection, release-while-copy-pending; fork/COW stats
  `fork_shared_refs=2 cow_copied_blocks=1 cow_bytes=128 cow_d2d_delta=128
  host_staging_bytes=0`, original/other sequence unchanged, rollback negative
  cases, private-write no-op; model-level fork/copy/COW native table checks.
- `native_streaming_unit_tests.log` — deferred-release state/ABA/retention
  unit tests (**9 passed, 0 failed**).
- `cpu_contract_tests.log` — CPU-safe paged-KV ownership/version contracts and
  R13 async contracts (**6 passed, 0 failed**).
- `cpu_full_verify.log` — full CPU `scripts/verify.sh` on final code
  (**518 passed, 0 failed, 67 ignored**).
- `cuda_build_workspace_tests.log` — CUDA-enabled workspace suite
  (**518 passed, 0 failed, 67 ignored**).
- `r12_4_paged_kv_regression.log` (**5/5**, with local Qwen2.5-1.5B Q4_0
  behavioral fixture), `r13_async_regression.log` (**3/3**),
  `r12_3_expert_regression.log` (**3/3**), `r12_2_dense_regression.log`
  (**2/2**), `r12_1_proof_regression.log` (**1/1**),
  `r12_0_driver_regression.log` (**7/7**), `r12_0_staging_regression.log`
  (**9/9**, 2 filtered).
- `msrv_1_88_check.log`, `rustdoc.log` — Rust 1.88 all-targets check and
  `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked`.
- `capability_matrix.json` — evidence-backed capability/limitations matrix.
- `toolchain_and_build_summary.json` — hashes, counts and measured evidence.

No new native patch was added; the pinned 12-patch series and R13 artifact
remain unchanged. Historical R11.6–R13 evidence directories are unchanged.
