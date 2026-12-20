# N2 — minimal native/provider increment proposal (no implementation)

**Campaign:** `N2-NEMOCHONK-EXECUTION-GAP-ANALYSIS-DESIGN` (2026-12-20).
**Baseline:** forgeCORE public `main` `0f254cb6f3dcf61e9781e78e48ed8bf220533bee`
(code baseline `635cc40...`); native pin `v0.5.0` `7fe450e...` + 14 patches;
RAMforge pin `55166f9...` (13/29).
**Upstream comparison (read-only):** llama.cpp `master` `9a618ae...`; NemoChonk
commits `80ca635...`, `3ea58b1...`, `b8cf501...`; `tekken-num3` commit
`78feec0...`.
**Status:** design proposal only; **nothing below is implemented or
authorized**. No model artifact access/load, no inference, no hardware
validation. Manual validation **NOT TESTED**.

## 1. N2 provider conclusion: explicit no-change for implementation now

**No forgeCORE source/API/ABI/version/native-patch/pin/provider-behavior change
is implemented or authorized by N2.** No forgeCORE-only change makes NemoChonk
executable at the current pin. The current execution blocker is the pinned
native substrate (`v0.5.0` + forgeCORE patches) lacking `nemochonk` and
`tekken-num3`; upstream llama.cpp master now implements both. Implementing a
second NemoChonk architecture inside forgeCORE's pinned native tree would
duplicate upstream work and is not the smallest justified increment.

## 2. Smallest justified native increment: pin advancement + patch rebase/adoption gate

Because upstream already implements NemoChonk and `tekken-num3`, the smallest
justified **native** increment toward first real inference is a separately
authorized **native pin advancement and forgeCORE native-patch rebase/adoption
milestone**:

1. **Select an audited upstream candidate commit** at/after NemoChonk support:
   - `80ca635e13fe0baadbb82861e5937b0400ce7ba2` — PR #35028 (2026-12-17), adds
     NemoChonk Nano/Flash architecture, tensor mapping, DSA/indexer, GDP/SSM,
     hyper-connections, MoE, conversion, chat template, synthetic
     `test-llama-archs` entry.
   - `3ea58b123c87a5a9f414fd9cd7476092655e6b8f` — PR #35052 (2026-12-18),
     built-in MTP for NemoChonk (optional for first smoke; first commit with
     both architecture + MTP).
   - `b8cf501a3b19f7c474770e1af8dc87d58af4f9de` — PR #35070 (2026-12-18),
     later `create_memory`→model-class `get_memory_layers` refactor.
   - Current `master` observed at `9a618ae3ffc12abc4a205b6413cd7935d1c617c1`
     (2026-12-20) contains all of the above plus later fixes (e.g.,
     `517de4be...` TEKKEN Unicode case splitting, 2026-12-19).
   - `tekken-num3` support predates NemoChonk: added by
     `78feec062d50ec9e8940244cac918ac4480b60cb` (PR #31376, 2026-10-29), present
     in tags v0.9.0–v1.2.0; v0.5.0 pin lacks it. Tag `v1.2.0`
     (`7b923e60af99...`, 2026-12-16) predates NemoChonk; no tag containing
     NemoChonk was observed at audit time.
   - **Candidate selection is not final in N2.** A pin-adoption feasibility
     review should compare patch-conflict/rebase cost (e.g., `3ea58b1` before
     the `create_memory` refactor vs later master with tokenizer fixes) and
     choose one exact SHA; no mixed upstream revision is acceptable.
2. **Rebase/re-author the 14 forgeCORE native patches (29 files)** onto the
   selected candidate: external CUDA expert pointer table/binding (0010),
   CUDA paged-KV attention (0011), CUDA event interop (0012), expert fallback
   coverage counters (0013), paged-KV metadata stream ordering (0014), and
   earlier residency/expert/streaming patches. Resolve conflicts in
   `llama-model.cpp`, `llama-context.cpp`, `ggml-cuda.cu`, `llama.h`,
   `ggml.h`, etc.; update `patches/native-manifest.json` and checksums.
3. **Update native pin/build/bindings**: `scripts/setup-native.sh` pin,
   `scripts/native_patches.py`/manifest verification, `forge-sys` headers/
   bindings/build-time ABI probes for upstream API/ABI changes (llama.cpp/
   ggml headers evolved substantially from v0.5.0; e.g., model/context/graph
   structs and APIs changed), and contract/ABI compatibility review. No
   mixed old/new native library pairing.
4. **Clean native CPU/CUDA builds and validation** from the rebased series:
   native manifest/series verify; forgeCORE workspace CPU tests; focused
   contract/ABI tests; RTX 3050 CUDA suites for existing features; upstream
   synthetic `test-llama-archs -a nemochonk` CPU/CUDA (if built) for
   source-level architecture parity; tokenizer `tekken-num3` tests; no real
   model artifact access until separately authorized.
5. **Separate RAMforge pin adoption and N3**: RAMforge decides pin adoption,
   rebuilds/relinks, updates capability/preflight/admission, and only then
   runs a bounded real smoke (tiny context, mmap-no-prefetch, measured
   admission, finite logits/determinism/cleanup, explicit non-claims).

**Why this is the smallest justified native increment:** it reuses upstream's
NemoChonk implementation instead of reimplementing the architecture, tokenizer
pre-type, hybrid memory and graph in the pinned tree. It is still large because
the pin is ~2,298 commits behind `80ca635` and forgeCORE's 14 patches must be
ported; this must not be underestimated or presented as a thin wrapper change.

## 3. Optional bounded provider increment (P1, separate authorization)

If provider-level structural inspection or external MXFP4 expert streaming is
pursued, the smallest bounded provider increment is the N1 P1 proposal:

- add `forge-sys::ggml_type::MXFP4 = 39` and build-time assertion;
- add `DType::MXFP4 = 39` (`from_ggml`, `name`, native `is_quantized`/
  `block_len`/`type_size` already return 32/17);
- add `QuantFormat::MXFP4` 32/17 and map `DType::MXFP4`; also map
  `DType::Q5_0` in `QuantFormat::from_dtype` (fixes existing Q5_0 rejection);
- add synthetic CPU tests and update format coverage docs; no native patch
  needed for geometry.

**Not required for canonical native NemoChonk execution** (native loader and
kernels handle MXFP4 weights; `Model::load` passes path; `tensor_storage` uses
native strings; `ExpertTensorInfo` reports raw `i32`). It **is** a prerequisite
for `forge_core::gguf::inspect` on MXFP4 GGUFs and for safe external CUDA
expert descriptors (`GpuExpertBufferDescriptor.dtype: DType`), where
`supported_expert_dtype` must also admit MXFP4 only after native validation.
N2 does not authorize P1.

## 4. Prerequisites

1. **Authorization:** separate explicit milestone(s) for native pin advancement
   + patch rebase; optional provider P1; RAMforge pin adoption; N3 model access
   and inference. N2 authorizes none.
2. **Native patch rebase feasibility:** exact candidate SHA chosen; all 14
   patches cleanly replayed; manifest/checksums updated; `forge-sys` bindings
   and ABI probes updated; no API/ABI contract break without version review.
3. **Clean builds/regression:** CPU and CUDA native builds; forgeCORE CPU/CUDA
   tests; synthetic `nemochonk` architecture/tokenizer tests; no real model
   artifact during provider validation unless separately authorized.
4. **RAMforge adoption/policy:** pin adoption decision, native rebuild/relink,
   metadata/capability/preflight update, measured memory admission (including
   KV/SSM/indexer state unknowns), tiny-context first-smoke plan.
5. **Upstream evidence review:** PR #35028/#35052 reports are upstream-published
   only; confirm exact upstream candidate includes tokenizer fixes and any
   required MXFP4/CUDA behavior; do not treat them as local validation.

## 5. Validation scenarios (future; not run in N2)

| Scenario | Scope | Expected evidence | Non-claims |
|---|---|---|---|
| **V0 — Native pin/rebase verification** | Selected upstream candidate + rebased 14 patches | `verify-native-pin`/manifest/checksum match; clean replay; CPU+CUDA builds; `forge-sys` ABI probe; diff/contract review | No model load/inference; no hardware behavior claim beyond build |
| **V1 — Synthetic NemoChonk architecture test** | Upstream `test-llama-archs` synthetic fixture (no real artifact) on CPU and RTX 3050 CUDA if available | CPU/backend logits parity for synthetic `nemochonk`; tokenizer pre-type `tekken-num3` round-trip/split tests | Synthetic only; not real artifact compatibility or performance |
| **V2 — forgeCORE provider regression** | Rebuilt forgeCORE against candidate pin | Workspace/focused CPU tests, contract/ABI tests, CUDA suites; existing supported models/features preserved | No NemoChonk execution unless V3/N3 |
| **V3 — RAMforge adoption + admission** | RAMforge pin adoption/native rebuild; metadata/capability/preflight; memory admission | Exact adopted SHA/manifest; typed capability/preflight; measured admission or typed capacity refusal; KV/SSM/indexer unknowns handled | No forced load; no inference until N3 |
| **V4 — Bounded N3 real smoke** (only if separately authorized) | Local NemoChonk artifact, tiny context, mmap-no-prefetch, explicit admission, plain text/token IDs; no dynamic streaming/overlap | Finite logits/argmax/determinism or bounded behavioral evidence; clean teardown; recorded hardware/toolchain/model identity; no throughput claim | No full context, no 177B, no async overlap, no performance claim; manual validation only if executed/recorded |
| **V5 — Optional MXFP4 external expert streaming** (only if separately authorized) | P1 + MXFP4 admission + rebased patch 0010/0013 + synthetic/real tests | Dtype/descriptor validation, parity/corruption/rollback/fallback counters, CUDA sync-fallback evidence; async separately after contract | No overlap/async claim from V5; no provider admission policy move |

## 6. What N2 explicitly does not do

- No implementation of NemoChonk architecture, tokenizer, hybrid memory, graph,
  MXFP4 kernels, provider APIs, async pipeline or scheduler.
- No forgeCORE source/API/ABI/version/native-patch/pin change; no RAMforge,
  RAMforge Studio, llama.cpp/ggml or upstream checkout modification.
- No model artifact access/load/inference; no CUDA/hardware validation claim;
  manual validation **NOT TESTED**.
