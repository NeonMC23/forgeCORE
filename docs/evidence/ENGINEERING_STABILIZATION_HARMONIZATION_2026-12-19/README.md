# Engineering stabilization evidence (2026-12-19)

Campaign `ENGINEERING-STABILIZATION-HARMONIZATION`, forgeCORE-only.
Code baseline before remediation: `55166f98327187c45be245c7b734e90555ab2192`
(public docs/evidence `6bf5e93b27394ea4f60f768d0d7c76c2fbef04fa`); corrective
commits `f4dc835`, `c1152ba`, `5bc71f2`, `6265757`, `9a0ec47`, `7e9de2b` and
test hygiene `eddaba5`. Native pin unchanged `v0.5.0`
`7fe450e19305b828c199d602c23a8337aaa1f03b`; ordered series is **14 patches /
29 changed files** after additive patch
`0014-paged-kv-metadata-stream-ordering.patch`. RAMforge pin unchanged
`55166f9`; no RAMforge/Studio/root edits, no model downloads/copies. Manual
validation **NOT TESTED**.

Environment: RTX 3050 Laptop GPU (compute capability 8.6, 3790 MiB visible),
CUDA 13.5.37 + CMake 4.5.1 cached toolchain, native tree
`/var/tmp/forge-toolchain/native-r1211` (`build` CPU / `build-cuda` CUDA).
No hardware fault injection, GPU reset/device-loss or live in-flight
cancellation hardware test was available.

## Result table and logs

| Check | Result | Classification | Log |
|---|---|---|---|
| `cargo fmt --all -- --check` | exit 0 | formatting | `final_fmt.log` |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | exit 0 | static | `final_clippy.log` |
| `sh scripts/check-docs.sh` | pass (count recorded in log) | docs links | `final_docs.log` |
| `sh scripts/check-fixtures.sh` | pass, 28 structural + 5 model fixtures OK | fixtures | `final_fixtures.log` |
| `native_patches.py hash-check` / `verify-applied` / `verify-series` | 14 patches / 29 files clean replay | native manifest | `final_native.log` |
| `cargo test --workspace --locked` | **544 passed, 0 failed, 78 ignored** (69 summaries) | CPU/default tests | `final_workspace.log` |
| `cargo test -p forge-staging --lib --locked -- --ignored` | **11/11 passed** | RTX 3050 hardware | `final_staging.log` |
| `gpu_foundation_cuda --ignored` | **7/7 passed** | RTX 3050 hardware | `final_gpu_foundation_cuda.log` |
| `gpu_foundation` | **4/4 passed** | CPU | `final_gpu_foundation_cpu.log` |
| `cuda_async_real --ignored` | **3/3 passed** | RTX 3050 hardware | `final_cuda_async_real.log` |
| `cuda_deferred_release_real --ignored` | **2/2 passed** | RTX 3050 hardware | `final_cuda_deferred_release_real.log` |
| `cuda_dense_streaming_real --ignored` | **2/2 passed** | RTX 3050 hardware | `final_cuda_dense_streaming_real.log` |
| `cuda_expert_streaming_real --ignored` | **5/5 passed** | RTX 3050 hardware | `final_cuda_expert_streaming_real.log` |
| `cuda_expert_demand_streaming_real --ignored` | **5/5 passed** | RTX 3050 hardware | `final_cuda_expert_demand_streaming_real.log` |
| `cuda_paged_kv_ownership_real --ignored` | **3/3 passed** | RTX 3050 hardware | `final_cuda_paged_kv_ownership_real.log` |
| `cuda_paged_kv_real --ignored --skip native_cuda_model_paged_kv_qwen25_real_prefill_decode_append` | **5/5 applicable passed**; local Qwen2.5 model-env test skipped (no model path supplied) | RTX 3050 hardware / skipped | `final_cuda_paged_kv_real.log` |
| `gpu_backend_cuda_real --ignored` | **1/1 passed** | RTX 3050 hardware | `final_gpu_backend_cuda_real.log` |

Targeted tests added/extended during stabilization:
`native_cuda_context_drop_without_sync_cleans_model_bindings`,
`native_cuda_callback_rollback_preserves_preexisting_full_group`,
`native_cuda_demand_rollback_restores_preexisting_bindings`,
`drop_while_in_flight_defers_release_until_wait`,
`multiple_engines_share_primary_context_retain_safely`,
`native_cuda_standalone_sync_store_and_attn_hold_leases_until_sync`,
`streaming_keepalive_rejects_shutdown_runtime`,
`register_rejects_reusing_released_same_generation`. Test-stability change
removed the completion timing race in `cuda_async_real` lifecycle assertion
and Clippy counter-loop cleanup in `cuda_expert_streaming_real`.

## Classification and limits

- **Implemented / Tested / Hardware-validated (RTX 3050):** synchronous
  callback-scoped CUDA expert demand/binding/rollback, context teardown
  synchronization/fail-closed cleanup, staging async retention/deferred
  Drop/shared primary-context release, GPU runtime foundation/async/deferred
  release, synchronous paged-KV lease retention and stream-ordered metadata
  (patch 0014), dense streaming and empty-sequence fork/COW.
- **Partially validated:** quantized/MLA callback fixtures from prior
  campaigns; real DeepSeek-Coder-V2-Lite Q4_K_M partial-offload execution was
  validated in a separate RAMforge campaign at `1bb3cfe` (consumer evidence,
  not rerun here). Failure paths requiring CUDA error injection (`cuMemFree`,
  destroy, etc.) are source-audited fail-closed but **Untested** on hardware.
- **Untested / Unsupported / Blocked:** populated model-level GPU paged-KV
  fork, generic `Memory` surgery while GPU paged KV is open, native
  single-call group atomicity, hardware fault injection/device-loss, live
  in-flight CUDA cancellation, async overlap/scheduler, MTP/shared/dense
  fallback counters, non-validated dtypes/architectures, performance claims.
  Readiness verdict: **Go with prerequisites** for design, **No-Go for
  implementation today**; see `docs/ASYNC_PIPELINE_READINESS.md`.
- **Manual validation:** **NOT TESTED**.
