# N2.2 — ABI, `forge-sys` mirrors/probe and provider compatibility result

**Campaign:** `N2.2-NATIVE-BASELINE-ADVANCEMENT-IMPLEMENTATION` (forgeCORE-only;
issue [#12](https://github.com/NeonMC23/forgeCORE/issues/12), Project #6 item
`PVTI_lAHOBCifs84BwXpczhT57vg`). **Date:** 2026-12-22. **Manual validation:
NOT TESTED.**

**Baselines compared:** previous pin `v0.5.0`
`7fe450e19305b828c199d602c23a8337aaa1f03b` (14 patches / 29 files) vs target
`517de4be6d22b2a9d6612a384d8d4520ba519cd5` (tag `b13531`, 14 adapted patches /
30 files). Target headers and source were built in a clean CPU build and a
clean CUDA build (see `VALIDATION_AND_GIT_STATE.md`).

## 1. Verdicts

| Dimension | Result after N2.2 adaptation |
|---|---|
| **Native C ABI / linkage** | Raw `forge-sys` mirrors, probe field specs and compile-time assertions were updated for real target drift; clean target build and `forge-sys` build-script probe/assertions pass. This is not drop-in compatibility with the old prebuilt native libraries: consumers must rebuild against the adapted native build and updated `forge-sys`. |
| **Public `forge-core` Rust API / contracts** | **Unchanged.** No public Rust API, `ContextOptions`/`ModelOptions` field, contract-version constant, C wrapper name/semantic or crate version changed. `forge-sys` remains an internal implementation detail. |
| **Provider semantics** | Preserved by semantic re-authoring of all 14 patches (no silent drops); two obsolete hunks retired/replaced with target-path hooks, documented in `PATCH_RECONCILIATION_MATRIX.md`. Target state-blob format addition handled internally in `forge-core` (no public API change). |
| **Symbol coverage** | All 275 `forge-sys` bound functions remain declared by adapted target headers or the re-authored patch series (195 upstream target declarations + 80 patch-added declarations; 0 upstream-used removals; 0 patch-name collisions). The `forge-sys` build script scans bound declarations against the patched target headers at build time. |

## 2. Raw mirror and probe changes actually applied

- **`llama_context_params` (target upstream size 160 → 176; patched forge
  struct size 168 → 184):**
  - Removed `defrag_thold` (target removed it).
  - Inserted `moe_cache_size: usize` at offset 112 and
    `moe_cache_cpu_share: f32` at offset 120 after `type_v`; later fields
    shifted +16 bytes (`abort_callback` 128, `abort_callback_data` 136,
    boolean block 144–149, `samplers` 152, `n_samplers` 160, `ctx_other` 168).
  - Kept additive `paged_kv` appended last at offset **176** (patched size
    **184**), after target `ctx_other`.
  - `ContextOptions` does **not** expose `moe_cache_size`/`moe_cache_cpu_share`;
    both stay at the target default 0, preserving existing `ContextOptions`
    behavior and API.
  - Updated `crates/forge-sys/src/lib.rs` mirror + `llama_context_params_layout`
    test, and `crates/forge-sys/build.rs` `StructSpec`.
- **`ggml_backend_dev_caps` (5 → 6 bytes):** added
  `fast_async_host_input: bool` at offset 5; updated raw mirror, build-probe
  spec and `ggml_backend_dev_caps_layout` test. `ggml_backend_dev_props`
  remains 56 bytes with `caps` at offset 48; public `DeviceCaps` Rust struct
  was not expanded (additive API decision left out of scope).
- **`llama_load_mode`:** patch 0005 preserves additive
  `LLAMA_LOAD_MODE_MMAP_NO_PREFETCH = 5` on target enum values -1..4.
- **Patch-added C structs/functions** (residency/mapping/lifetime, expert
  boundary/demand/fallback, paged-KV, streaming, CUDA external device/paged-KV/
  events/staging): declared by the re-authored headers/patch series and bound
  by `forge-sys`; exact layout tests (`llama_tensor_mapping`,
  `llama_paged_kv_*`, `llama_streaming_*`, `llama_expert_*`, etc.) pass.
- **`ggml_tensor`:** target keeps the 336-byte size; patch 0001 replaces the
  `padding[8]` bytes with `expert_data` in place (size/offset unchanged).

## 3. Target-only serialized KV-state format adaptation (internal)

Target `llama_kv_cache::state_write_data` adds two serialized `u32` fields
(`n_rot_k`, `n_rot_v`) after `n_layer`, and import validates them against the
context. The N2.2 migration updated only internal paged-KV bridge code:

- `crates/forge-core/src/context/paged_kv.rs`: constructed state capacity and
  writer now include the two zero rotation widths.
- `crates/forge-core/src/paged_kv.rs`: parser reads both widths and explicitly
  rejects non-zero widths as unsupported by the unquantized F32/F16/BF16 paged
  bridge (native rotation is disabled for those cache types).

This does not change any public Rust signature or C ABI; it restores the
existing paged-KV round-trip/validation guarantees against the target blob
format. Target `llama_kv_cache::state_seq_*` opaque snapshot APIs remain
byte-opaque to public callers.

## 4. Validation evidence

- `cargo test -p forge-sys --lib --locked`: **13 passed / 0 failed / 0 ignored**
  (`logs/forge_sys_lib_test.log`).
- Clean target CPU build compiled the `forge-sys` build-script generated ABI
  probe and assertions against target headers (`logs/cpu_build.log`).
- Full workspace CPU tests: **544 passed / 0 failed / 78 ignored** across 69
  test binaries (`logs/workspace_cpu_tests.log`), including
  `paged_kv`, `paged_kv_execution`, `paged_kv_real`, `streaming_execution`,
  `expert_boundary*`, `residency_contract`, `mapping_*`, `public_api_contract`
  and `forge-sys` layout tests.
- Clean CUDA build and hardware regression details are recorded in
  `VALIDATION_AND_GIT_STATE.md`; they do not alter the public API/ABI verdict.

**Manual validation: NOT TESTED.** No NemoChonk or other real model artifact
was accessed or loaded; no inference/decode was executed for manual validation.
