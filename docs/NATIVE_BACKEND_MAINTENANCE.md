# Native backend maintenance and patch-series runbook

Status: **current reference** (R11.7, 2026-12-17). Covers the pinned
llama.cpp/ggml backend, the tracked native patch series, its machine-readable
manifest, verification/reproduction, upstream upgrades and conflict/porting
procedures. See [`NATIVE.md`](NATIVE.md) for build/cuda runbooks and
[`PAGED_KV.md`](PAGED_KV.md) for the R11.7 paged-KV contract.

## 1. Pin and source-of-truth layout

- Upstream repository: `https://github.com/ggml-org/llama.cpp`
- Pin: tag `v0.5.0`, commit `7fe450e19305b828c199d602c23a8337aaa1f03b`
- Native checkout (outside the Rust workspace): `$FORGE_LLAMA_DIR/src`
- Native build tree: `$FORGE_LLAMA_DIR/build` (CPU) and optional `build-cuda`
- Tracked series: `patches/0001-*.patch` … `patches/0006-*.patch`
- Machine-readable manifest: `patches/native-manifest.json`
- Verification/apply helper: `scripts/native_patches.py`

The upstream checkout HEAD **always remains the pinned commit**. Native
extensions are tracked exclusively as the ordered patch series. No fork
revision or rewritten upstream history is used.

## 2. Patch series and manifest

The series replaces the former single `llama-model-residency.patch` monolith
with ordered subsystem patches:

| Order | Patch | Scope |
|---|---|---|
| 1 | `0001-ggml-backend-observability-and-expert-hooks.patch` | GGML CPU node-dispatch observer, scheduler abort propagation, host expert-slice override hooks |
| 2 | `0002-llama-mmap-load-mode-and-page-control.patch` | `mmap-no-prefetch`, page release/prefetch/mincore sampling, mapping-range helpers |
| 3 | `0003-llama-model-residency-and-expert-contracts.patch` | Model lifetime/residency contracts, tensor-mapping metadata, memory breakdown, MoE expert-slice binding |
| 4 | `0004-llama-context-runtime-staging-and-expert.patch` | Context lifetime gate, node observation, expert demand/release boundary, CUDA staging/pooling contracts, C wrappers |
| 5 | `0005-llama-public-api-contracts.patch` | Public C ABI declarations/structs for the above contracts |
| 6 | `0006-paged-kv-native-execution.patch` | R11.7 opt-in external paged-KV registry, per-sequence block tables, direct paged K/V store + attention custom ops, metadata-only KV cache, C ABI |

Patches apply **in manifest order** to a clean checkout of the pinned commit.
Each entry records its path, SHA-256, file list and summary. The manifest also
records the 24 changed paths and their resulting file SHA-256 hashes after the
whole series is applied.

`scripts/native_patches.py` commands:

```sh
python3 scripts/native_patches.py hash-check
python3 scripts/native_patches.py apply "$FORGE_LLAMA_DIR/src"
python3 scripts/native_patches.py verify-applied "$FORGE_LLAMA_DIR/src"
python3 scripts/native_patches.py verify-series "$FORGE_LLAMA_DIR/src"
```

- `hash-check` validates manifest schema, ordering and patch hashes.
- `apply` requires a clean pinned checkout (or an already fully applied tree),
  applies patches in order, and verifies all resulting file hashes.
- `verify-applied` verifies HEAD, no unexpected untracked/modified files, and
  every manifest file hash.
- `verify-series` additionally materializes a clean upstream tree from `git
  archive`, applies the full series in order, and compares the result byte for
  byte with the active native checkout (ignoring `.git`, `__pycache__`, `*.pyc`).

`scripts/setup-native.sh` calls `apply`; `scripts/verify-native-pin.sh` calls
`verify-series`; `scripts/setup-native-cuda.sh` calls `verify-applied`.

## 3. R11.7 native design summary

`llama_context_params.paged_kv` opts a context into external paged execution.
For supported `llama`/`qwen2` standard-attention CPU models,
`llama_model::create_memory` creates a `llama_kv_cache` in paged mode:

- metadata (`v_cells` position/sequence bookkeeping) is retained;
- internal contiguous K/V tensor buffers are **not allocated**;
- CPU-only layer/output placement and homogeneous attention geometry are
  required; SWA/MLA/PLE/multi-position/ALiBi/soft-cap/hybrid/recurrent models
  and quantized KV types are rejected explicitly at context creation;
- `llama_graph_context::build_attn` emits two CPU custom ops per layer: a K/V
  store op writing directly into external `[layer][slot][kv_head][head_dim]`
  host blocks, and a paged-attention op consuming the bound per-sequence block
  table. There is no contiguous-cache copy or repack during decode;
- the paged attention arithmetic reuses the same CPU vector/softmax kernels
  (`ggml_vec_dot_*`, `ggml_vec_soft_max_f32`, tinyBLAS-equivalent F16/BF16 dot
  behavior and flash-style F16 online accumulation when flash attention is
  selected) so contiguous-vs-paged logits are bitwise identical on validated
  formats and models;
- lifecycle mutations (`configure`, block register/unregister, sequence
  table/remove) are rejected with `LLAMA_PAGED_KV_BUSY` while a graph is in
  flight; block unregister also requires zero sequence references;
- unsupported model/config errors are explicit and never fall back silently to
  the contiguous path.

Native C ABI additions live in `include/llama.h` under the paged-KV contract
version 1 section and `src/llama-context.cpp` wrappers. Mirroring Rust
bindings/layout probes are in `crates/forge-sys`; safe API is in
`crates/forge-core/src/paged_kv.rs` and `context/paged_kv.rs`.

## 4. Reproducing the native build

```sh
. scripts/env.sh                         # optional: picks up ephemeral cmake
sh scripts/setup-native.sh
sh scripts/verify-native-pin.sh
```

Fresh rebuild:

```sh
rm -rf "$FORGE_LLAMA_DIR/src" "$FORGE_LLAMA_DIR/build"
sh scripts/setup-native.sh
sh scripts/verify-native-pin.sh
```

`setup-native.sh` refuses a dirty/partially modified checkout (use a fresh
checkout or reset only the external `$FORGE_LLAMA_DIR/src` tree, never the
Rust repository). It does not modify RAMforge or forgeCORE's Rust lockfile.

## 5. Adding or changing a native patch

1. Start from the pinned checkout with the current series applied.
2. Make the focused native change; avoid unrelated formatting/comments.
3. Regenerate only the affected patch (or append a new numbered patch). Ensure
   patches remain ordered and each patch has a clear subsystem name.
4. Update `patches/native-manifest.json`:
   - patch `sha256` (and `files`/summary) for every changed patch;
   - `applied_state.changed_files` and `files_sha256` from `git -C
     "$FORGE_LLAMA_DIR/src" diff --name-only` and the working files.
5. Update `include/llama.h` mirrors/ABI specs in `crates/forge-sys/build.rs`
   and `crates/forge-sys/src/lib.rs` if C ABI/layout changed; add layout tests.
6. Run `python3 scripts/native_patches.py verify-series "$FORGE_LLAMA_DIR/src"`,
   rebuild native, run forgeCORE tests, real-model validation if applicable,
   strict Clippy, fmt, MSRV and docs checks.
7. Update this file, `NATIVE.md`, `PAGED_KV.md`/API docs, evidence and
   `CHANGELOG.md` in the same commit.

## 6. Upgrading the upstream pin

1. Pick the new upstream tag/commit and update `LLAMA_TAG`/`LLAMA_SHA` in
   `scripts/setup-native.sh` **and** `upstream.tag`/`commit` in
   `patches/native-manifest.json` together.
2. Clone/checkout the new pinned commit into a fresh external native tree.
3. Apply the series in order and resolve conflicts per patch:
   - port behavior into the new upstream structure rather than replacing
     upstream files wholesale;
   - preserve R11.7 external-block/no-internal-cache guarantees and the
     explicit unsupported-feature rejections;
   - refresh each patch diff and manifest hashes.
4. Rebuild `forge-sys` (its build script compiles a C ABI probe against the
   actual headers and fails on layout/symbol drift).
5. Validate native integrity with a fresh `setup-native.sh` and
   `verify-series`, then run the full CPU/R11.7/expert/residency suites,
   optional real-model validation, benchmarks, MSRV, docs and CI.
6. Record the pin bump and conflict-porting decisions in `CHANGELOG.md` and the
   verification evidence. Do not claim unchanged upstream behavior where the
   port changed it.

## 7. Conflict resolution and porting rules

- Resolve conflicts in the **patch**, never by editing only the external
  checkout and skipping manifest regeneration.
- Keep upstream layering: public C API (`include/llama.h`) + `src/llama-context.cpp`
  wrappers; model/cache logic in `src/`; generic GGML hooks in `ggml/`.
- Preserve existing contracts: R11.2 residency/lifetime, R11.3/R11.4 expert
  boundary and concurrency guarantees, R11.6 copy bridge, and R11.7 native
  paged execution. If an upstream API forces a contract change, bump the native
  contract version and document the breaking change.
- Never add hidden fallback from paged to contiguous attention; keep explicit
  status/error returns (`LLAMA_PAGED_KV_*`).
- For unsupported CPU SIMD/architecture paths, keep the documented scalar/ggml
  fallback explicit and validate parity on the reference x86_64 CPU build;
  CUDA/GPU paged execution is not claimed.

## 8. Verification commands

```sh
sh scripts/verify-native-pin.sh
sh scripts/verify.sh
FORGE_PAGED_KV_MODEL=/path/to/model.gguf \
  cargo test -p forge-core --test paged_kv_native_real --locked -- --ignored --nocapture
cargo run --quiet -p forge-core --example paged_kv_native_bench --locked
```
