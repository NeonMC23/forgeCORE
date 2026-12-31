# R12.4 CUDA paged KV and native attention

Status: **COMPLETE for the R12.4 scope** (2026-12-17). R12.4 delivers native
CUDA store and attention kernels that read and write caller-owned external
device K/V pages directly through a bound logical-to-physical page table, with
real RTX 3050 prefill, decode, incremental page-boundary append, GQA/causal
attention, multi-sequence isolation, lifecycle/COW safety, standalone and
model-level parity, benchmark evidence and RAMforge handoff.

## 1. Scope, baseline and boundary

- Repository: `/home/neon/Documents/CODE LOCAL/forge/forgeCORE`, branch `main`.
- R12.4 initial HEAD: `97f3482a2731f758549c3856e611f0bf2d0b7d6b` (R12.3
  completion); worktree was clean.
- Upstream pin unchanged: `v0.5.0`, commit
  `7fe450e19305b828c199d602c23a8337aaa1f03b`.
- Existing patches `0001`–`0010` are preserved; one additive patch
  `0011-cuda-native-paged-kv-attention.patch` touches twelve upstream files
  (hash `3775f9d4aaca848b1db51afdba6d2721a821d1c2b61d4c9e2eee3248ad1ca8d3`).
  The series is now **11 ordered patches / 29 changed upstream files**.
- No package installation, system configuration change, driver change,
  RAMforge/root-forge modification, model-weight modification or pinned
  upstream revision change.
- Existing R11.4–R12.3 APIs, C ABI layouts, contract versions and evidence are
  preserved. New `CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION = 1`; the shared
  `NATIVE_STREAMING_RESOURCE_CONTRACT_VERSION = 1` registry is reused for
  standalone `GpuPagedKv` and model-level `Context::gpu_paged_kv_*`; no second
  CUDA resource registry was introduced.
- Native attention consumes external physical pages directly. It performs no
  full-cache reconstruction/copy, no CPU fallback and no KV payload staging:
  proof/benchmark/tests report `payload_copy_bytes=0` and
  `registry.copied_bytes=0`; only small per-op page/sequence metadata is
  uploaded.

**Real-model validation update (2026-12-31, FC-REAL-MODEL-VALIDATION):**
RTX 3050 `cuda_paged_kv_real` **6/0** includes the real Qwen2.5-1.5B
model-level CUDA paged-KV prefill/decode/append/remap/corruption test
(`prompt_diff=0.304083824` within the allowed flash-vs-nonflash spread
`0.318765879`, argmax/top-10 overlap, remap diffs `0.000000000`, reads `12096`,
writes `224`, metadata bytes `517504`). The real Qwen2.5 CPU paged-KV parity
defect was fixed separately by native patch 0017 (see
[`evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md`](evidence/FC_REAL_MODEL_VALIDATION_2026-12-31/README.md)).
NemoChonk and DeepSeek model-level paged-KV contexts reject fail-closed outside
the documented architecture scope; NemoChonk's one-layer RTX 3050 CUDA offload
(`CUDA0` 855,650,432 B) is bounded real-model partial-offload evidence only.

**Architecture expansion update (2027-01-01,
FC-PAGED-KV-ARCHITECTURE-EXPANSION):** native patch 0018 extends the shared
paged-KV capability gate to `gptneox` (standard-attention single homogeneous
KV cache; 44 layers, 64/64 heads, head dim 96, partial RoPE 24, fused QKV,
parallel residual) and keeps NemoChonk/DeepSeek fail-closed; patch 0019 matches
baseline flash numerical accumulation for CPU paged attention. RTX 3050
`cuda_paged_kv_real` is now **7/0** when `FORGE_PAGED_KV_MODEL` is set,
including the new tiny GPT-NeoX F32/F16/BF16 model-level CUDA paged-KV test in
addition to tiny Qwen2MoE and real Qwen2.5. Real GPT-NeoX-20B was validated on
CPU paged-KV only (13 GB artifact cannot be fully offloaded to 4 GiB VRAM);
see
[`evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md`](evidence/FC_PAGED_KV_ARCHITECTURE_EXPANSION_2027-01-01/README.md).

## 2. Native patch 0011

### 2.1 Optional CUDA custom-op callback

`ggml/include/ggml.h`, `ggml/src/ggml.c`, `ggml/src/ggml-impl.h`,
`ggml/src/ggml-cpu/ggml-cpu.cpp` and `ggml/src/ggml-cpu/ops.cpp` extend
`GGML_OP_CUSTOM` with an optional `ggml_custom_cuda_op_t cuda_fun` callback and
`ggml_custom_4d_cuda(...)`. The existing CPU `ggml_custom_4d(...)` signature and
behavior are unchanged (its `cuda_fun` is `NULL`). CPU `supports_op` rejects
CUDA-only custom ops and CPU compute guards against them. The CUDA backend
dispatches `params.cuda_fun(dst, &ctx, 0, 1, params.userdata)` and disables
CUDA graph capture for custom ops carrying a CUDA callback, because paged-KV
ops upload per-op metadata and page pointers dynamically.

### 2.2 Paged KV descriptor and exported procs

`ggml/include/ggml-cuda.h` adds `ggml_cuda_paged_kv_desc`,
`ggml_cuda_paged_kv_store_fn`, `ggml_cuda_paged_kv_attn_fn` and exported:

```c
uint64_t ggml_cuda_paged_kv_store(void * cuda_ctx, struct ggml_tensor * dst,
        const struct ggml_cuda_paged_kv_desc * desc);
uint64_t ggml_cuda_paged_kv_attn(void * cuda_ctx, struct ggml_tensor * dst,
        const struct ggml_cuda_paged_kv_desc * desc);
uint64_t ggml_backend_cuda_paged_kv_store(ggml_backend_t backend,
        const struct ggml_tensor * k_cur, const struct ggml_tensor * v_cur,
        const struct ggml_tensor * positions, const struct ggml_tensor * seq_ids,
        struct ggml_tensor * out, const struct ggml_cuda_paged_kv_desc * desc);
uint64_t ggml_backend_cuda_paged_kv_attn(ggml_backend_t backend,
        const struct ggml_tensor * q, const struct ggml_tensor * positions,
        const struct ggml_tensor * seq_ids, struct ggml_tensor * out,
        const struct ggml_cuda_paged_kv_desc * desc);
```

All four are also published through the CUDA backend registry proc-address
table, and `scripts/cuda_backend_check.py` now requires all four symbols.

### 2.3 Direct external-page store and attention kernels

`ggml/src/ggml-cuda/ggml-cuda.cu` adds the metadata-only CUDA paged KV
implementation:

- The descriptor carries layout/type/row/layer-stride facts, block device
  pointer arrays (`block_k_ptrs`, `block_v_ptrs`), per-sequence block-table
  offsets/indices and active key positions (`seq_pos_offsets`,
  `seq_positions`), scale/softcap/causal flags. Per-op metadata is serialized
  into a small host buffer, copied to a temporary device allocation, consumed
  by the kernel and freed synchronously; K/V payloads are never copied.
- The store kernel reads `k_cur`/`v_cur` from their tensor strides, looks up
  each token's sequence/position in the bound block table, and writes directly
  into the external device page at the layer/slot/head/dim offset in F32, F16
  or BF16.
- The attention kernel launches one thread per `(query token, query head)`,
  resolves the GQA KV head as `h / (n_head / n_head_kv)`, walks only the active
  key positions for that sequence, applies the causal mask (`pk <= pos`) and
  partial-page slot mapping, computes the Q·K dot product (F32 accumulation,
  Q rounded to K storage type for F16/BF16), online softmax and F32 V
  accumulation, and writes the output in `[token][head][dim]` order. ALiBi is
  explicitly rejected (`max_bias == 0`); logit softcap is supported.
- Null/zero-count metadata arrays are handled safely; unsupported layouts,
  types or misalignment are rejected before launch.

### 2.4 llama paged CUDA cache mode and graph emission

`include/llama.h` adds `LLAMA_PAGED_KV_BLOCK_FLAG_EXTERNAL_DEVICE = 1` in the
existing `llama_paged_kv_block.reserved` field, preserving the C ABI layout.

`src/llama-kv-cache.h/.cpp` adds `paged_cuda` mode when all model layers and
the output are CUDA and `offload_kqv=true`; CPU-only paged execution remains
the existing path and mixed CPU/CUDA placement is an explicit error. CUDA
paged execution supports standard-attention llama, qwen2 and qwen2moe with
homogeneous non-zero GQA geometry (`head_dim <= 256`), equal K/V dtype in
F32/F16/BF16, and requires the external-device flag plus 128-byte-aligned
block pointers. The native metadata builder derives block pointers and
per-sequence active positions from the registered blocks and KV cells; host
read/write counters and metadata-transfer bytes are updated at op submission.
`streaming_kv_block_info` reports `EXTERNAL_DEVICE` placement for CUDA blocks.
The existing `paged_validate_ubatch` enforces immutable-block and shared-block
COW rejection before any write in both CPU and CUDA paged modes.

`src/llama-graph.cpp` records ubatch positions/sequence ids for metadata
construction and emits CUDA custom-op callbacks for paged store and attention
when `paged_cuda`; the CPU paged custom-op path is unchanged.

## 3. Public R12.4 API

Root exports (also through `forge_core::gpu::paged_kv`):

- `GpuPagedKvLayout` (`n_layer`, `n_head`, `n_head_kv`, `head_dim_k`,
  `head_dim_v`, `block_tokens`, `dtype_k`, `dtype_v`) and
  `validate() -> GpuPagedKvLayoutDerived` with `row_bytes_*`, `layer_stride_*`
  and `block_bytes_*`; `CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION = 1`.
- `GpuPagedKvBlockDescriptor::new(resource_id, resource_generation, block_id,
  block_generation, immutable)` plus optional K/V byte offsets.
- `GpuPagedKv` standalone session: `open(&GpuRuntime, GpuDeviceId, layout)`,
  `layout`, `mapping`, `resource_contract`, `backend_name`, `session`,
  `cuda_ordinal`, `synchronize`, `register_block`, `bind_sequence`,
  `unbind_sequence`, `sequence`, `sequences`, `block_observation`, `blocks`,
  `acquire_read_lease`, `acquire_write_lease`, `acquire_operation_lease`,
  `release_block`, `store_layer`, `attn_layer`, `resource_observation`,
  `resources`, `state`, `shutdown`.
- Model-level `Context::gpu_paged_kv_{open, register_block, bind_sequence,
  unbind_sequence, release_block, resource_observation, resources, sequence,
  sequences, state, acquire_read_lease, acquire_write_lease,
  acquire_operation_lease}` on a context opened with `paged_kv = true` and a
  CUDA-offloaded standard-attention model. `Drop` cleanup unbinds/unregisters
  and shuts down the shared store.
- Observations: `GpuPagedKvBlockObservation` (shared
  `NativeStreamingObservation`, K/V bytes, sequence refs, mapped logical
  blocks, device-pointer verification), `GpuPagedKvSequenceObservation`,
  `GpuPagedKvOpObservation` (metadata transfer bytes, K/V payload copy bytes),
  `GpuPagedKvState` (native counters, metadata bytes, registry state).

### 3.1 Supported and rejected scope

Supported: CUDA device buffers/views belonging to the same R12.0 runtime and
mapped device, 128-byte aligned, exact K/V block byte sizes, F32/F16/BF16,
GQA with `n_head % n_head_kv == 0`, `head_dim` 1..=256, `block_tokens > 0`,
partial final pages, non-contiguous physical block ids, logical-to-physical
remapping, causal mask, multiple query tokens, multi-sequence isolation, and
model-level standard-attention llama/qwen2/qwen2moe/gptneox with equal model-level K/V
dtype.

Rejected with typed errors/no fallback: unsupported dtypes (e.g. quantized
KV), invalid geometry/head dims, stale generations, missing/duplicate blocks,
capacity overflow, shared mutable-block writes or immutable-block writes
(COW required), mapped-block release (`Busy`), foreign-runtime/device buffers,
CPU/unpaged/CPU-paged contexts for the GPU API, mismatched model head count,
and ALiBi/softcap-unsupported model-level combinations where applicable.
`GpuPagedKv`/`Context` remain single-threaded handles.

### 3.2 Lifetime, leases and deferred release

Block mappings are held as sequence retentions in the shared
`NativeStreamingRegistry`. Releasing a mapped block returns `Busy`; releasing
an unbound block while an operation lease (or retained tensor history for
standalone) still references it reports `deferred=true` and physical
destruction occurs after the last retention drops. Shutdown reports zero live
resources/bound resources/copied bytes, owners have zero live views, and R12.0
runtime owned/registered bytes and in-flight operations return to zero.

### 3.3 Context-created paged-copy lifetime (FC-CONTEXT-RETIREMENT, 2026-12-31)

`Context::gpu_paged_kv_copy_block` returns a caller-owned, intentionally
unassociated `GpuPagedKvCopyOperation` (`retirement: None`). It owns its R12
transfers/completion fence, operation/read/write leases over the registered
`PagedKvBlockPayload` view buffers and runtime keepalive, and pre-image scratch
leases. `Context::drop` returns no success status and drops only Context-local
llama and paged-KV store references; it does not destroy resources retained by
an unresolved operation. Callers keep base `GpuBuffer` owners alive until the
operation/queue is terminal, and may drop Context before or after owner-thread
queue drain; both orders and queue-before-Context destruction are validated on
RTX 3050. Standalone `GpuPagedKv` copy operations keep their session retirement
association. See
[`evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md`](evidence/FC_CONTEXT_RETIREMENT_2026-12-31/README.md).

## 4. Real RTX 3050 proof

Device: NVIDIA GeForce RTX 3050 Laptop GPU, compute capability 8.6, PCI
`0000:01:00.0`, driver 620.85.02, CUDA UMD/driver API 13050, ggml `CUDA0` via
`PciBusId`. Evidence:
`docs/evidence/R12_4_CUDA_PAGED_KV_ATTENTION/native_paged_kv_proof.json`,
`native_paged_kv_test.log` and `cuda_paged_kv_benchmark.json`.

### 4.1 Standalone proof and lifecycle

`cuda_paged_kv_proof` uses a two-layer GQA 12/2, head_dim 128, block_tokens 2,
F32 layout with three non-contiguous external blocks `[30, 10, 20]`
(block_bytes 4096 each). Blocks are registered from R12.0 device
allocations/views **before** data is stored (`device_pointer_identity_verified=
true`, `copied_bytes=0`). K/V is stored directly through the native CUDA store
kernel for positions 0–4 across page boundaries and attention runs over query
positions `[4, 2]` with causal masking.

- CPU scalar attention parity: `max_abs_diff=2.4e-7` (tolerance `1e-4`).
- Logical-to-physical remapping: unbinding and rebinding the sequence with
  reversed physical order `[20, 10, 30]`, re-storing the same logical K/V and
  re-running attention changes output by `0.0`.
- Direct external consumption: zeroing the first external block in place
  changes attention output by `1.19050074` without touching any contiguous
  cache.
- `payload_copy_bytes=0`, `metadata_transfer_bytes=1020`,
  `total_block_reads=288`, `total_token_writes=10`, `native_attention_paged=
  true`. Mapped release returns `Busy`; unbound release under an operation
  lease reports deferred; shutdown leaves zero registered blocks/sequences/
  live resources/bound resources/copied bytes, zero owner views and zero R12.0
  bytes/in-flight operations.

### 4.2 Real test suite (`cuda_paged_kv_real`, 5/5 passed)

| Test | Coverage and result |
|---|---|
| `native_cuda_external_paged_kv_standalone_attention_append_and_lifecycle` | Non-contiguous blocks, prefix store + page-boundary append, GQA 2/1, causal attention vs CPU reference (`<=1e-4`), shared-block COW rejection, unshare write, mapped-release `Busy`, deferred release via operation lease, zero-leak cleanup (`reads=32 writes=10 metadata_bytes=1544`) |
| `native_cuda_external_paged_kv_gqa_head_dim_128_dtypes` | GQA 12/2, head_dim 128, block_tokens 2, two layers, two blocks, F32/F16/BF16 parity vs F32 CPU reference: max diffs `2.38e-7`, `2.589e-4`, `2.394e-3` |
| `native_cuda_model_paged_kv_qwen2moe_prefill_decode_append` | Real CUDA-offloaded tiny-qwen2moe (2 layers, heads 2/2, head_dim 8, block_tokens 2) for F32/F16/BF16: 3-token prefill, token 4 decode, page-boundary extension + token 5, external block corruption change `~1.45e-2`, counters/cleanup. Parity F32 `7e-9/1.5e-8/7e-9`, F16 `1.52e-5/1.26e-5/3.0e-6`, BF16 `1.08e-5/8.2e-8/2.6e-8` |
| `native_cuda_model_paged_kv_multisequence_cow_and_errors` | Two isolated sequences on distinct blocks match their single-sequence baselines (`seq0_diff=7e-9`, `seq1_diff=7e-9`); binding stale-generation/missing/duplicate/overflow errors; shared mutable block decode rejected then private block succeeds (`single_diff=0`); immutable block decode rejected; mapped release `Busy`; deferred release; zero-leak cleanup |
| `native_cuda_model_paged_kv_qwen25_real_prefill_decode_append` | Real Qwen2.5-1.5B Q4_0 (28 layers, 12/2 heads, head_dim 128, F16 KV, block_tokens 3): 5-token prefill, next-1..3 decode with page-boundary extension at position 6, reversed physical mapping equivalence, and corruption proof |

### 4.3 Real Qwen2.5-1.5B validation and precision note

For the Q4_0 Qwen2.5-1.5B model, quantized matmuls amplify tiny attention
accumulation differences: even the contiguous baseline's own flash-attention
vs non-flash attention paths differ by up to `0.856`–`1.520` max logits. The
R12.4 test therefore validates real-model behavior against the accurate
flash-attention baseline with explicit spread bounds, argmax/top-k and
self-consistency checks:

- Prompt: argmax equal, top-10 overlap `9/10`, max logit diff `1.0376`
  (baseline attention-path spread `0.8563`, bounded by `1.5*spread + 0.25`).
- Next-1/2/3: argmax equal, top-10 overlaps `9/9/8`, max diffs
  `1.2532/1.2245/1.2744` vs spreads `1.5203/1.2439/1.2547`; all bounded by
  `1.5*spread + 0.25`.
- Reversed logical-to-physical mapping for prefill and next-1..3 changes
  logits by exactly `0.0` (`remap_diffs=0/0/0/0`), proving page-table mapping
  and direct external reads.
- Corrupting the first external block changes the next-token logits by
  `13.0047` relative to the uncorrupted remapped run.
- State: `registered_blocks=3`, `mapped_blocks=3`, `total_block_reads=12096`,
  `total_token_writes=224`, `metadata_transfer_bytes=517504`,
  `registry.copied_bytes=0`, zero-leak cleanup.

Strict logit parity (`<=1e-4`/`2e-4`/`5e-3`) is claimed on the F32-weight
tiny-qwen2moe fixture and standalone CPU references; the Qwen2.5 Q4_0 result is
a behavioral/remapping/corruption validation and is reported with its measured
logit spread rather than hidden behind a loose tolerance.

## 5. Benchmark

Command/evidence:
`docs/evidence/R12_4_CUDA_PAGED_KV_ATTENTION/cuda_paged_kv_benchmark.json`
(RTX 3050, F32, 2 layers, heads 12/2, head_dim 128, block_tokens 16, 4 external
blocks, 48 committed tokens, 4 query tokens, host wall-clock medians).

| Measurement | Value |
|---|---:|
| Register 4 blocks (total) | 67,375 ns |
| Zero upload after registration (total) | 6,295,588 ns |
| Bind sequence | 11,139 ns |
| Store 48 tokens x two layers end-to-end (p50, 12 iterations) | 134,557 ns |
| Attention 4 queries over 48 keys end-to-end (p50, 12 iterations) | 2,589,339 ns |
| State observation p50 | 1,758 ns |
| Idle session synchronize p50 | 270 ns |
| Unbind sequence | 3,146 ns |
| Release 4 blocks (total) | 28,492 ns |

Parity `attention_max_abs_diff=3.6e-7` (tolerance `1e-4`),
`payload_copy_bytes=0`, `metadata_transfer_bytes=12544`, `copied_bytes=0`,
`total_block_reads=17808`, `total_token_writes=1344`, zero-leak cleanup.
**No speedup is claimed**: the attention kernel is a correctness-oriented
one-thread-per-(token,head) direct-page kernel; its demonstrated benefit is
native direct consumption of external pages with zero payload staging copy.

## 6. Build, toolchain and validation

Clean isolated native tree: `/var/tmp/forge-toolchain/native-r1211/src` at pin
`7fe450e19305b828c199d602c23a8337aaa1f03b` with all eleven patches applied.
Cached toolchain only: CUDA 13.5.37, CMake 4.5.1, GCC 16.2.1, driver 620.85.02;
nothing installed or modified outside the workspace/native tree.

- Clean CUDA build artifact `libggml-cuda.so.0.25.1` SHA-256:
  `73436fe3d063f07f2764ca8e7a2c1dd4cb7056cad6405b13414d3d9beb90d2fd`.
  Artifact verification checked structure, required exports (including all
  four patch-0011 paged-KV procs), config and load dependencies; dynamic
  load/runtime probe registered `CUDA0` and `CPU`; CUDA Runtime smoke passed.
- Clean CPU native build `/var/tmp/forge-toolchain/native-r1211/build` passed.

| Validation | Result |
|---|---|
| `native_patches.py hash-check / verify-applied / verify-series` | 11 patches clean, 29 changed files |
| Clean 11-patch CUDA build + artifact + load | passed (SHA above; `CUDA0`+`CPU`) |
| Clean 11-patch CPU native build | passed |
| R12.4 real RTX 3050 paged-KV tests (`cuda_paged_kv_real`, ignored) | **5 passed, 0 failed** |
| R12.4 CPU contract tests (`gpu_paged_kv_cpu_contract`) | **2 passed, 0 failed** |
| R12.4 standalone proof JSON (`cuda_paged_kv_proof`) | `complete`, parity `2.4e-7`, remap `0.0`, corruption `1.19050074`, zero copy bytes |
| R12.4 benchmark JSON (`cuda_paged_kv_bench`) | `complete`, parity `3.6e-7`, zero payload copy, zero-leak cleanup |
| R12.3 expert regression (`cuda_expert_streaming_real`) | 3 passed |
| R12.2 dense regression (`cuda_dense_streaming_real`) | 2 passed |
| R12.1 native CUDA proof regression (`gpu_backend_cuda_real`) | 1 passed |
| R12.0 CUDA driver regression (`gpu_foundation_cuda`) | 7 passed |
| Legacy `forge-staging` ignored driver tests | 9 passed, 0 failed (2 filtered) |
| CUDA-enabled default workspace suite | **511 passed, 0 failed, 59 ignored** |
| Full CPU `scripts/verify.sh` on isolated eleven-patch tree | passed; **511 passed, 0 failed, 59 ignored** |
| fmt, strict Clippy (`-D warnings`), docs links, fixtures, native replay | passed |
| MSRV Rust 1.88 `cargo check --workspace --locked --all-targets` | passed |
| `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked` | passed |

The default-suite delta from R12.3 is +2 CPU passed (`gpu_paged_kv_cpu_contract`)
and +5 ignored real GPU tests (`cuda_paged_kv_real`); all prior R12.0–R12.3
evidence directories are unchanged.

## 7. Capability matrix update

Machine-readable:
`docs/evidence/R12_4_CUDA_PAGED_KV_ATTENTION/capability_matrix.json`.
R12.4 moves the `cuda_paged_kv` column from `unsupported` to
`validated_for_external_device_paged_kv_attention`; all prior CPU/CUDA
dense/expert rows are preserved.

| Capability | CPU dense | CUDA dense | CPU experts | CUDA experts | CPU paged KV | CUDA paged KV |
|---|---|---|---|---|---|---|
| External registration | validated | validated | validated | validated | validated | validated |
| Native consumption | validated | validated | validated | validated | validated | validated |
| Dynamic replacement | validated | validated | validated | validated | validated | validated |
| Generation validation | validated | validated | validated | validated | validated | validated |
| In-flight leases | unsupported | validated | validated | validated | unsupported | validated |
| Deferred release | unsupported | validated | validated | validated | unsupported | validated |
| Native observations | validated | validated | validated | validated | validated | validated |
| Numerical parity | validated | validated | validated | validated | validated | validated |
| Real-model proof | validated | unsupported | validated | validated | validated | validated |

## 8. RAMforge handoff

Exact API usage, lifetime/ownership rules and acceptance criteria are in
[`NATIVE_STREAMING_RAMFORGE_HANDOFF.md`](NATIVE_STREAMING_RAMFORGE_HANDOFF.md).
Summary for R12.4:

- **Usable now:** standalone `GpuPagedKv` and model-level
  `Context::gpu_paged_kv_*` for externally managed CUDA paged KV blocks with
  F32/F16/BF16 K/V, standard-attention llama/qwen2/qwen2moe/gptneox, prefill/decode,
  incremental append across page boundaries, GQA/causal attention, sequence
  block-table remapping and shared `native_streaming` lifecycle/observations.
  RAMforge supplies R12.0 device allocations/views (no raw foreign pointers),
  registers blocks with 128-byte alignment, binds sequence block tables with
  generation checks, decodes normally (or calls standalone `store_layer`/
  `attn_layer`), observes native reads/writes/metadata bytes, unbinds/releases
  and shuts down with zero leaks.
- **Still unsupported:** CPU fallback for CUDA paged KV, mixed CPU/CUDA paged
  placement, quantized KV dtypes, MLA/SWA/PLE/multi-position models, ALiBi,
  asynchronous completion/cancellation tokens, shared stream/event adoption,
  arbitrary full-model GPU inference, and foreign pointer/stream adoption.
- RAMforge retains policy ownership (block allocation, eviction, logical
  mapping, when to bind/release); forgeCORE owns validation, native pointer
  identity, generations, leases, deferred destruction and observations. No
  hidden copy or CPU fallback is permitted.

## 9. Unsupported items and explicit non-claims

- **Hardware-scope limit:** RTX 3050 (4,096 MiB reported / 3,790 MiB ggml
  visible) validated standalone F32/F16/BF16 GQA attention, tiny-qwen2moe
  model-level F32/F16/BF16, and Qwen2.5-1.5B Q4_0 F16 behavioral/remapping.
- **No strict Qwen2.5 logit-parity claim:** Q4_0 matmul amplification makes
  strict logit parity across different attention implementations unattainable;
  the Qwen2.5 test reports measured spread, argmax/top-k, exact remapping and
  corruption proof. Strict parity is claimed on the F32-weight fixture and
  standalone CPU references.
- **No quantized KV claim:** F32/F16/BF16 only; Q4_0 KV and other quantized
  KV types are rejected.
- **Limited architecture scope:** model-level paged CUDA supports standard
  llama/qwen2/qwen2moe/gptneox only after the 2027-01-01 architecture
  expansion; NemoChonk hybrid/recurrent+indexer, MLA/SWA/PLE/multi-position
  and mixed placement remain unsupported and fail closed.
- **No performance claim:** the benchmark reports measured latency; no speedup
  over a contiguous KV cache is claimed.
- **No async/cancellation claim:** execution is eager/synchronous; shared
  stream/event adoption remains absent.
- **No hidden copy/fallback:** no CPU fallback, full-cache reconstruction,
  staging copy or model-weight modification is used in the validated path.

## 10. Native patch maintenance / rebase guide

Patch `0011-cuda-native-paged-kv-attention.patch` is additive and touches
twelve upstream files. To rebase on a future upstream revision: replay patches
`0001`–`0010`, then re-apply patch 0011's semantic changes in order—(1) add
the optional CUDA custom-op callback and `ggml_custom_4d_cuda`, with CPU
rejection and CUDA dispatch/graph-capture bypass; (2) add the paged-KV
descriptor, exported store/attn procs and registry proc-address entries; (3)
add the metadata-only CUDA store/attention kernels and safe metadata upload;
(4) add `LLAMA_PAGED_KV_BLOCK_FLAG_EXTERNAL_DEVICE` and the llama paged_cuda
cache mode, block/geometry validation, metadata builder, counters and
placement reporting; (5) emit CUDA custom paged store/attn callbacks in the
llama graph while leaving CPU paged execution unchanged. If upstream adds an
equivalent external paged-KV CUDA contract, adopt it and retire this patch
rather than keeping a parallel path. Regenerate manifest patch/applied hashes
with `scripts/native_patches.py hash-check`, `apply`, `verify-applied`, and
`verify-series` on a fresh pinned checkout. The current series remains
**11 patches / 29 changed files**; patch 0011 SHA-256 is
`3775f9d4aaca848b1db51afdba6d2721a821d1c2b61d4c9e2eee3248ad1ca8d3`.

## 11. Evidence directory

All machine-readable/log evidence is under
`docs/evidence/R12_4_CUDA_PAGED_KV_ATTENTION/` (see its `README.md`): patch
replay, clean CPU/CUDA builds, environment inspection/check, runtime smoke,
artifact verification, backend load, standalone proof/benchmark, real paged-KV
tests, CPU contract tests, workspace/CPU verification, regressions, MSRV,
rustdoc, capability matrix and toolchain summary.
