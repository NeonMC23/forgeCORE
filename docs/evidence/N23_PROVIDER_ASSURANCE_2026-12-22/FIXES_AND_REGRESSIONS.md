# N2.3 — Targeted fixes and regression tests

**Campaign:** `N2.3-POST-MIGRATION-PROVIDER-ASSURANCE` (forgeCORE-only).
**Date:** 2026-12-22. **Baseline:** published N2.2 public `main`
`38ee3ed907a5759ebffd2df887df0c39eaf4b315`. **Manual validation: NOT TESTED.**

No public Rust API, C ABI declaration/symbol, contract-version constant,
structure layout or crate version changed. The fixes are confined to an
internal native patch line, internal Rust architecture/effective-mode helpers,
and tests/documentation.

## FC-N23-01 — native paged multi-stream batch grouping

### Before

In the applied native tree, `llama_kv_cache::init_batch` selected
`balloc.split_simple` whenever `paged` or `n_stream == 1`:

```cpp
auto ubatch = (paged || n_stream == 1) ? balloc.split_simple(n_ubatch)
            : embd_all ? balloc.split_seq(n_ubatch)
            : balloc.split_equal(n_ubatch, true, 0);
```

For paged contexts with multiple sequences, `n_stream` is the sequence count
or unified stream count. A batch containing tokens from multiple sequences in
one batch could be left ungrouped by sequence, reaching the native `find_slot`
assert at `src/llama-kv-cache.cpp:1216` and aborting the process (confirmed
with the temporary probe: SIGABRT, before-fix log `logs/probe_before_fix_abort.log`).

### After

```cpp
auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch)
            : embd_all ? balloc.split_seq(n_ubatch)
            : balloc.split_equal(n_ubatch, true, 0);
```

Non-paged single-stream behavior is unchanged; multi-stream paged contexts now
use the same target `split_equal` grouping as ordinary multi-stream contexts.
After the one-line fix, the temporary mixed-sequence probe passed for split
and unified 2/3-sequence cases (log `logs/probe_after_fix.log`).

### Permanent regression tests

1. **CPU integration** —
   `multi_sequence_mixed_batch_matches_contiguous` in
   `crates/forge-core/tests/paged_kv_execution.rs`.
   - Runs both `kv_unified = false` and `true` on `tiny-llama.gguf` F32.
   - Uses three sequences with unequal token counts (3, 1, 2), an interleaved
     prefill batch whose per-sequence positions stay ordered, and a second
     mixed batch continuing all three sequences in a different order.
   - Compares every token's logits against per-sequence contiguous baselines
     (`<= 1e-5`), verifies native token-write counts (`9 × n_layer`), active
     sequences, registered blocks, committed tokens, and full sequence/block
     teardown.
2. **CUDA hardware regression** —
   mixed continuation batch added to
   `native_cuda_model_paged_kv_multisequence_cow_and_errors` in
   `crates/forge-core/tests/cuda_paged_kv_real.rs`.
   - After the existing two-sequence tiny-Qwen2MoE model-level paged CUDA
     prefill, pushes sequence 0 and sequence 1 continuation tokens in one
     batch, synchronizes, and compares both outputs against contiguous
     single-sequence baselines (`<= 2e-4`).
   - This exercises the shared native `init_batch` path on RTX 3050.

### Patch-series fold and manifest

The fix is folded into the existing ordered patch 0006 (not a new patch):

- scratch ordered branch rebuilt from `47f5652da` with the amended 0006
  commit `62e2dae60`, then 0007–0014 replayed on top; final scratch HEAD
  `67c381813`.
- new final tree differs from N2.2's `77a6670a6` only by the one-line native
  edit above.
- regenerated patches: 0006 content changed by one line; 0007/0008/0011 only
  update the changed `src/llama-kv-cache.cpp` git blob index line; all other
  patches are byte-identical to N2.2.
- manifest remains schema 1, **14 ordered patches / 30 changed files**, new
  manifest SHA-256
  `65a4b14b9f19a8d78c9ff7626b78e3a2b7c46a3951ef2dd62157585f11f0c02c`.
- updated series hashes: patch 0006
  `fc2ac23299f223ad20b2daa8056584b054c07d17c3f2d2b144876bd670e09df`,
  patch 0007
  `347a32e780332d50d053ceceb9d3be645c400a4070874efff09e3cc16b259bf1`,
  patch 0008
  `8b79053e0a7ec09c0f6580a917f34640bc9ac196cc29439bd659625c1308b718`,
  patch 0011
  `49b6b091ae19b386c0b987abf0ad3590310c4e68879f359fb1f257a654ea3bca`.
- resulting `src/llama-kv-cache.cpp` SHA-256
  `19d87fce74713b1915a603d56e1d340109b404027af18fa0360ebc156325b5bc`.

## FC-N23-02 — target `deepseek41` DSV4 memory detection

- **Change:** private `uses_dsv4_memory_class(architecture: &str) -> bool` in
  `crates/forge-core/src/context.rs` matches `"deepseek4"` and `"deepseek41"`.
  `Context::open` uses it for the cached `dsv4_memory` flag, which already
  drives the strict `n_seq_max` validation in `decode`, `Memory::seq_limit`,
  `check_state_seq` and the explicit paged copy-bridge rejection.
- **Why:** target routes `deepseek41` to `llama_model_deepseek41 : public
  llama_model_deepseek4`, inheriting DSV4 `create_memory` /
  `llama_kv_cache_dsv4` and its strict per-sequence asserts even under
  unified KV. Source-inspection defect only; no `deepseek41` fixture was
  available/authorized.
- **Regression:** unit test
  `context::tests::dsv4_memory_class_covers_target_deepseek_variants`.
  Existing `tiny-dsv4.gguf` (`deepseek4`) integration tests in
  `crates/forge-core/tests/kv_state.rs` continue to cover the strict bound
  path. Runtime execution for `deepseek41` remains **untested** (FC-N23-05).
- **Documentation:** internal comments in `context.rs`, `memory.rs` and
  `crates/forge-sys/src/lib.rs` updated to name both architecture strings.

## FC-N23-03 — target `hy_v4_flash` effective unified mode

- **Change:** private
  `resolved_kv_unified(requested: bool, architecture: &str, n_seq_max: u32) ->
  bool` returns `requested || (architecture == "hy_v4_flash" && n_seq_max > 1)`.
  `Context::open` caches this effective value in `Context.kv_unified` instead
  of the raw request, while `params.kv_unified` still passes the caller's
  request to native so native resolves it identically.
- **Why:** target `src/llama-context.cpp:408-411` forces unified KV for
  `LLM_ARCH_HY_V4_FLASH` when requested split and `n_seq_max > 1`; caching
  split mode produced conservative sequence-bound mismatches and wrong
  effective mode facts. No `hy_v4_flash` fixture was available/authorized.
- **Regression:** unit test
  `context::tests::resolved_kv_unified_tracks_native_hy4_forcing`.
  Runtime execution for `hy_v4_flash` remains **untested** (FC-N23-05).

## Removed temporary probe

`crates/forge-core/tests/tmp_probe.rs` was removed before any commit; its
coverage was replaced by the permanent tests described above.

## Regression-suite impact

- `paged_kv_execution` binary grows from 9 to **10 tests** (the new
  mixed-sequence test is committed).
- `cuda_paged_kv_real` hardware suite contains the added mixed-batch
  assertions inside an existing ignored hardware test; hardware test count
  remains 44 total (see `VALIDATION_AND_GIT_STATE.md` for the final counts).
- No test expectations were weakened, ignored, or marked skipped.
