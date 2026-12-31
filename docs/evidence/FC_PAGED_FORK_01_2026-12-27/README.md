# FC-PAGED-FORK-01 — Transactional populated model-level GPU paged-KV fork

> **Post-publication validation addendum (2026-12-31):** this dated
> publication-time record is preserved as history. Full CPU/CUDA/RTX 3050
> validation is recorded in
> [`../FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md`](../FC_PAGED_KV_FULL_VALIDATION_2026-12-31/README.md);
> that campaign supersedes the deferred/unexecuted validation status below and
> includes focused defect corrections `6fe9a7d`, `dc56d64` and `2b8a296`.

**Date:** 2026-12-27
**Repository:** forgeCORE (`NeonMC23/forgeCORE`), issue
[#21](https://github.com/NeonMC23/forgeCORE/issues/21)
**Baseline public `main`:** `2c854f8c198dc3592b255174e7c53fe0011f611a`
(FC-N3.5-01 published baseline)
**Branch:** `campaign/paged-kv-populated-fork`
**Status:** implementation/docs published as coherent commits; **compilation,
native replay, tests, benchmarks, hardware checks and validation scripts NOT
EXECUTED** in this campaign at explicit task direction. Manual validation
**NOT TESTED**. Evidence class: source inspection + contract documentation only.

## 1. Selection rationale

After FC-N3.5-01 (observation-only provider timing/safety facts), the next
highest-value substantive provider gap was the open model-level GPU paged-KV
populated fork blocker:

- RAMforge's populated model-level fork relied on a placeholder +
  `Memory::copy_seq` workaround (`FC-STAB-D02`/B2) because
  `Context::gpu_paged_kv_fork_sequence` used native
  `llama_context_paged_kv_set_sequence`, which rejects a fresh destination
  whose committed cells are zero (`FC-STAB-D01`/B1).
- Issue #20 (native MoE cache telemetry) is primarily observation and requires
  separate native MoE-cache private-state work; #14 is already implemented
  pending closure review; #1 is an old audit; R16/R17 broad roadmap workstreams
  have no single concrete consumer contract. Populated paged-KV fork is an
  established concrete capability gap inside forgeCORE's native resource
  ownership, unlocks shared-prefix/forked KV sequences for RAMforge without
  relying on generic `Memory` mutation, and is implementable as an additive
  native transaction plus Rust mirror coherence.

## 2. Implementation scope

- **Native patch 0015**
  `patches/0015-paged-kv-populated-sequence-fork.patch` adds:
  - `llama_memory_i::paged_kv_fork_sequence` default unsupported;
  - `llama_kv_cache::paged_kv_fork_sequence` atomic native transaction
    (exact source/destination generation validation, staged block table/ref
    maps, cell/head snapshot and rollback on allocation failure, shared block
    refs, populated/empty source support, destination replacement);
  - `llama_context_paged_kv_fork_sequence` C wrapper with paged/inflight/
    sequence-range checks and FFI exception guard;
  - declaration in `include/llama.h` and override in `llama-kv-cache.h`.
- **Manifest:** series 15 patches / 30 changed files on unchanged upstream
  `b13531` `517de4be6d22b2a9d6612a384d8d4520ba519cd5`; patch SHA-256
  `27ac810b422c37d1708c5ad89d28e77d1478e54f7a92faf79d8be8c3b4521b8e`;
  manifest SHA-256
  `5c5c61b40f704689a19ca9deb3d26fb5c4d27011005d1883f3174cafda7ec0cf`.
- **Rust/provider API:** additive
  `CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION = 1`; existing
  `Context::gpu_paged_kv_fork_sequence` signature unchanged; native source
  committed-token query/prevalidation, native transaction call, atomic mirror
  commit of source committed tokens and destination sequence/retentions.
  Existing `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1`,
  `CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION = 1`, error prefixes, public
  structs/enums and C struct layouts unchanged. `forge-sys` declares the
  additive C symbol.
- **Tests added (unrun):** `cuda_paged_kv_ownership_real.rs`
  `native_cuda_model_paged_kv_populated_fork` covers real populated prefill,
  provider fork sharing refs/exact committed count/generation, stale
  destination rejection without mutation, COW unshare and continued decode
  parity against a non-paged baseline; `public_api_contract.rs` asserts the
  new contract version constant.
- **Docs:** `docs/PAGED_KV_POPULATED_FORK.md`, plus updates to `PAGED_KV.md`,
  `NATIVE.md`, `API_COMPATIBILITY.md`, `R14_PAGED_KV_OWNERSHIP_AND_DEFERRED_RELEASE.md`,
  `PAGED_KV_SCOPE_AND_LIMITATIONS.md`, `RESOURCE_OWNERSHIP_AND_COMPLETION.md`,
  `CROSS_REPOSITORY_CONTRACT_MATRIX.md`, `PROJECT_STATE.md`, `README.md`,
  `docs/README.md`, `VERIFICATION.md` and `CHANGELOG.md`.

## 3. Preserved contracts / boundaries

- No RAMforge or RAMforge Studio source edits; no dependency added; no
  model-specific behavior.
- No upstream pin advancement; no existing patch rewritten (additive 0015 only).
- B2 generic `Memory` mutation guard/mirror-aware wrappers are **not**
  implemented; B3 native group atomicity and COW byte rollback (D08) remain
  open.
- No RAMforge pin update/adoption claimed; RAMforge must separately adopt the
  provider revision/native rebuild and stop relying on the `Memory::copy_seq`
  workaround in its own campaign.
- Manual validation **NOT TESTED**; no production/performance claim.

## 4. Deferred validation commands (NOT RUN)

Run from a fresh worktree of the published commit with a clean native tree.
Do not use the currently loaded user game GPU environment during gaming.

```sh
# Static manifest/patch checks (no build/hardware)
python3 scripts/native_patches.py hash-check
# Fresh replay/build on pinned b13531 + all 15 patches
export FORGE_LLAMA_DIR=/var/tmp/forge-native-fc-paged-fork
rm -rf "$FORGE_LLAMA_DIR"
sh scripts/setup-native.sh
python3 scripts/native_patches.py verify-applied "$FORGE_LLAMA_DIR/src"
python3 scripts/native_patches.py verify-series "$FORGE_LLAMA_DIR/src"
sh scripts/verify-native-pin.sh

# Rust compile/format/lint/contracts (CPU, no GPU tests)
cargo fmt --all -- --check
cargo check --workspace --all-targets --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test -p forge-sys --lib --locked
cargo test -p forge-core --test public_api_contract --locked
cargo test --workspace --locked
sh scripts/check-docs.sh
sh scripts/check-fixtures.sh

# CUDA native rebuild + RTX 3050 hardware validation (deferred; GPU required)
sh scripts/setup-native-cuda.sh
export FORGE_LLAMA_BUILD_DIR=build-cuda
cargo test -p forge-core --test cuda_paged_kv_ownership_real --locked -- \
  --ignored --nocapture --test-threads=1 \
  native_cuda_model_paged_kv_populated_fork
cargo test -p forge-core --test cuda_paged_kv_ownership_real --locked -- \
  --ignored --nocapture --test-threads=1
cargo test -p forge-core --test cuda_paged_kv_real --locked -- \
  --ignored --nocapture --test-threads=1 \
  --skip native_cuda_model_paged_kv_qwen25_real_prefill_decode_append
```

## 5. Unresolved risks / limitations

- **C++ compile/behavior risk:** patch 0015 was authored by source inspection
  against the patched b13531 tree without compiling. In particular:
  copy/move operations on `llama_kv_cells` containers (`used` set,
  `seq_bits` vectors, `seq_pos` sets) and the `v_cells = std::move(saved_cells)`
  rollback must compile; the cell mutation must preserve paged sequence
  positions/attention behavior; cross-stream destination stream reset assumes
  the existing `n_stream`/`seq_to_stream` invariant used by `seq_cp`.
- **Exception-safety coverage:** staging maps/cells before mutation was
  designed for `std::bad_alloc`/`length_error`, but no allocation-failure
  injection test exists for this path; the snapshot copy cost/behavior on
  larger contexts is unmeasured.
- **Rust/native ABI probe:** `forge-sys/build.rs` must accept the new header
  declaration/symbol and layout probe after native rebuild; this has not run.
- **Hardware behavior/parity:** populated fork + C++ cell membership + COW
  continuation parity on RTX 3050 is added as an ignored test but unrun. Any
  divergence in native cell/position behavior after fork or cross-stream fork
  remains unproven.
- **B2/B3/D08 remain open** as documented; generic `Memory` mutations while GPU
  paged-KV is active still diverge from the mirror, so consumers must use
  explicit `gpu_paged_kv_*` methods.
- **Adoption:** RAMforge still pins its older provider revision and must adopt
  the new provider/native series in its own validated milestone.
