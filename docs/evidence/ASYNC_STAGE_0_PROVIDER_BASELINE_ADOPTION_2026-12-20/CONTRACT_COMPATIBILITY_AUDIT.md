# Contract, API and ABI compatibility audit

**Campaign:** `ASYNC-STAGE-0-PROVIDER-BASELINE-ADOPTION` (2026-12-20).
**Comparison:** RAMforge-consumed pin `55166f98327187c45be245c7b734e90555ab2192`
vs forgeCORE public HEAD `ed24ac250cd00f53f247d509a7d7db045a3e1074` (code baseline
`635cc40de1f7661694439f9933b3e6122aa7c35c`).

## 1. Summary

| Surface | Delta | Compatibility impact |
|---|---|---|
| Workspace crate versions | None (`forge-core`, `forge-staging`, `forge-sys` remain `0.1.0`) | No version bump; pre-1.0 additive policy applies |
| Rust edition / MSRV | None (`2021` / `1.88`) | Compatible |
| Dependencies / `Cargo.lock` | None | Compatible |
| `forge-core` public Rust API | No public item added, removed or changed; behavior fixes only | Source-compatible for existing callers |
| `forge-sys` bindings and generated ABI probe | No diff in `crates/forge-sys` | Existing layout/constant assertions unchanged |
| Public/native contract constants | All remain `1` | No contract-version bump |
| `gpu_runtime.h` (`forge-staging` native) | No diff | Existing FFI structs/functions unchanged |
| `staging.h` / `staging.cpp` | Additive `FSTAGE_API int32_t fstage_buffer_drop(uint64_t buffer)` | **Additive C ABI symbol**; native library must be rebuilt/relinked with the Rust crate; existing layouts/signatures unchanged |
| llama.cpp/ggml public headers | No change (patches 0001–0013 unchanged; patch 0014 changes only internal `ggml/src/ggml-cuda/ggml-cuda.cu`) | Existing native C API/layouts unchanged |
| Native patch series | Pin: 13 patches / 29 files; HEAD: 14 patches / 29 files (patch 0014) | Adopting HEAD requires the full 14-patch native rebuild; no mixed 13/14 tree |

**Audit verdict:** API/ABI compatibility is **compatible with rebuild/relink
requirements** for the documented public surfaces; no breaking Rust API or C layout
change was found. RAMforge must rebuild its pinned native libraries and relink the
Rust crates as part of its separate adoption milestone; the additive
`fstage_buffer_drop` symbol is required by the updated `forge-staging` Drop path and
must not be paired with a 13-patch/stale native library.

## 2. Contract-version audit

The following public and native contract constants were inspected in source at
`ed24ac2` and compared with the pin baseline history; all remain `1`:

- `RESIDENCY_CONTRACT_VERSION = 1` (`crates/forge-core/src/residency.rs`)
- `EXPERT_CONTRACT_VERSION = 1` (`crates/forge-core/src/expert.rs`)
- `PAGED_KV_CONTRACT_VERSION = 1` (`crates/forge-core/src/paged_kv.rs`)
- `STREAMING_CONTRACT_VERSION = 1` (`crates/forge-core/src/streaming.rs`)
- `EXPERT_FALLBACK_CONTRACT_VERSION = 1` (`crates/forge-core/src/streaming.rs`)
- `GPU_RUNTIME_CONTRACT_VERSION = 1` (`crates/forge-core/src/gpu.rs`)
- `GPU_ASYNC_EXECUTION_CONTRACT_VERSION = 1` (`crates/forge-core/src/gpu/async_exec.rs`)
- `GPU_SAFETY_CONTRACT_VERSION = 1` (`crates/forge-core/src/gpu/safety.rs`)
- `NATIVE_STREAMING_RESOURCE_CONTRACT_VERSION = 1` and
  `NATIVE_STREAMING_RELEASE_COMPLETION_CONTRACT_VERSION = 1`
  (`crates/forge-core/src/native_streaming.rs`)
- `CUDA_EXPERT_STREAMING_CONTRACT_VERSION = 1` and
  `CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION = 1`
  (`crates/forge-core/src/gpu/expert.rs`)
- `CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION = 1` and
  `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1`
  (`crates/forge-core/src/gpu/paged_kv.rs`)
- `FGPU_RUNTIME_CONTRACT_VERSION = 1` and `FGPU_SAFETY_CONTRACT_VERSION = 1`
  (`crates/forge-staging/src/gpu_driver.rs`, `gpu_runtime.h`)

`public_api_contract` (6 tests) passed, including workspace version/MSRV metadata,
error-domain/contract-version stability, root exports and streaming/paged-KV surface
checks. Focused CPU contract suites passed: `cuda_async_cpu_contract` 3/3,
`gpu_paged_kv_cpu_contract` 3/3, `native_streaming_cpu_contract` 2/2.

## 3. Additive C ABI symbol `fstage_buffer_drop`

Diff `55166f9..635cc40` in `crates/forge-staging/native/staging.h`:

```c
 FSTAGE_API int32_t fstage_buffer_release(uint64_t buffer);
+FSTAGE_API int32_t fstage_buffer_drop(uint64_t buffer);
 FSTAGE_API int32_t fstage_buffer_get_info(uint64_t buffer, fstage_buffer_info * out);
```

- `crates/forge-staging/src/lib.rs` adds the matching private FFI declaration and
  the safe Rust Drop path uses deferred drop while an in-flight DMA still reads the
  buffer; completion drains dropped buffers before returning.
- No existing `fstage_*` signature, `fstage_buffer_info`, `fstage_transfer_report`
  or other struct layout changed.
- `crates/forge-staging/native/staging.cpp` implements `fstage_buffer_drop`:
  returns `FSTAGE_OK` if already released; sets `drop_requested`; returns `FSTAGE_OK`
  without freeing while `inflight`; otherwise releases storage (and marks the engine
  unusable when the engine exists) and returns the release status. On failed
  transfers, `fail_transfer_locked` clears in-flight ownership only when quiescence is
  proven (synchronous completion or successful stream synchronization); otherwise
  buffers remain in flight and unreleasable.
- This is an **additive ABI symbol** for the `forge-staging` native library, which is
  linked by `forge-core`/`forge-staging`; existing compiled callers that do not use
  the new symbol remain binary-compatible in layout terms, but the provider's own
  Rust and native artifacts must be built together. Adoption must not mix the updated
  Rust crate with a pre-`c1152ba` native `libforge_staging` lacking
  `fstage_buffer_drop`. The compiled campaign `libforge_staging_native.a` was checked
  with `nm -g --defined-only`: both `fstage_buffer_drop` and `fstage_buffer_release`
  are defined global text symbols (`logs/staging_symbol_check.log`).

## 4. Native build-time ABI verification

`crates/forge-sys/build.rs` (unchanged between pin and HEAD) performs:

1. header presence checks for `llama.h`, `ggml.h`, `ggml-backend.h`, `ggml-cpu.h`,
   `ggml-alloc.h`;
2. verification that every bound `llama_*`/`ggml_*` function is declared in the
   patched headers;
3. compilation of a small C probe against the actual patched headers;
4. generation of Rust `#[repr(C)]` layout and enum-constant assertions, so layout
   drift fails the build.

The clean replay build and workspace builds succeeded against the 14-patch headers,
and `public_api_contract` plus the focused CPU suites passed. This is build-time ABI
verification, not a claim of binary compatibility with an unbuilt/older native
library.

## 5. Behavioral compatibility notes relevant to adoption

- Stabilization fixes change behavior without changing public API/ABI/versions:
  context teardown synchronization/fail-closed cleanup; expert group rollback;
  staging async failure retention/deferred Drop/shared primary-context release; GPU
  runtime free/destroy fail-closed handling and keepalive race; deferred-release
  generation shadowing; synchronous paged-KV retention/copy/COW error ownership;
  model COW committed-token sync; stream-ordered paged-KV metadata via patch 0014.
- These behavior changes are the reason RAMforge's `55166f9` pin lacks corrections
  that the async design assumes. Designing against `635cc40` while running on
  `55166f9` remains blocked (`ADOPTION REQUIRED BEFORE IMPLEMENTATION`); this audit
  confirms that recommendation and does not change it.
- No async job contract, scheduler API or new public async type was added. The
  existing `GpuTransfer`, `GpuAsyncOperation`, `NativeStreaming*`, `GpuPagedKv*` and
  context event/fence surfaces remain the current provider API; their documented
  gaps (`FC-ASYNC-F01..F10`) remain open.

## 6. Conclusion

- **Compatible for a separate RAMforge pin-adoption/native-rebuild milestone** with
  the prerequisites in [`RAMFORGE_ADOPTION_HANDOFF.md`](RAMFORGE_ADOPTION_HANDOFF.md).
- **Not compatible with a mixed tree** (old native 13-patch build with new Rust
  sources, or vice versa).
- No contract-version bump is required or present for adopting `635cc40`/`ed24ac2`.
- No implementation contract is agreed or authorized by this audit; async contract
  implementation, pipeline implementation, real overlap and production readiness
  remain **NO-GO**.
