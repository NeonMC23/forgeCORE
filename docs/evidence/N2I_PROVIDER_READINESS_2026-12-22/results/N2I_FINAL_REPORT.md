# N2-I — FINAL REPORT: provider readiness & consumer requirements investigation

**Campaign:** `N2-I-PROVIDER-READINESS` (forgeCORE-only investigation/design/
coordination; counterpart to RAMforge N2-R bounded CPU foundations, issue #22).
**Date:** 2026-12-22.
**Tracking:** forgeCORE issue #10 (`https://github.com/NeonMC23/forgeCORE/issues/10`),
Project #6 item `PVTI_lAHOBCifs84BwXpczhT3NdQ`.
**Status:** investigation/design/evidence complete; **manual validation NOT
TESTED**.

## 1. Scope and boundary compliance

- forgeCORE-only investigation/design/docs/coordination; no provider source,
  public API/ABI/version, native patch, native pin, native baseline or
  RAMforge/Studio/llama.cpp/ggml implementation change.
- No NemoChonk artifact access/load, no inference/decode on a real model, no
  CUDA/RTX/hardware validation, no model-inference readiness claim.
- RAMforge repository not modified; its pre-existing dirty worktree was read
  only and preserved; all prior local branches/worktrees preserved.
- Common N2-I handoff from RAMforge was **not present** at checks (last
  provenance capture `2026-12-22T12:33:07Z`, `../logs/n2i_coordination_check.log`).
  Requirements were reconciled from published RAMforge #22/N2 material plus
  read-only observation of RAMforge's uncommitted N2-R WIP (labelled
  `[CONSUMER-WIP]`, non-authoritative); no handoff content was invented.

## 2. Exact revisions and baseline

| Item | Value |
|---|---|
| forgeCORE public `main` baseline at start/final pre-publish | `2670523f4c72dafb60a38a6fcddb3e776192b79a` (N2 audit docs-only) |
| forgeCORE code/contract baseline | `635cc40de1f7661694439f9933b3e6122aa7c35c` |
| Native pin | llama.cpp/ggml `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` |
| Native patch series | **14 patches / 29 changed files** (0001–0014); verified |
| RAMforge consumed forgeCORE pin | `55166f98327187c45be245c7b734e90555ab2192` (13/29; patch 0014 absent) |
| RAMforge public `main` observed read-only | `c814d4f4436a1d0484fa3f104d82687a2b33a7eb` |
| RAMforge local N2-R worktree | dirty/uncommitted at HEAD `c814d4f` when observed; not authoritative, untouched |
| Campaign worktree / branch | `/tmp/opencode/forgeCORE-n2i-provider-readiness`, `campaign/n2i-provider-readiness` |
| Publication | docs-only fast-forward from `2670523...`; exact final public SHA in issue #10/Hub readback |

## 3. Provider readiness conclusion

**No forgeCORE provider change is required for the bounded CPU execution path
scoped by RAMforge N2-R.** Existing stable contracts — available at both the
current code baseline and RAMforge's pinned forgeCORE `55166f9` — provide:

1. **CPU-only load and placement readback**: `GpuLayers::Cpu` default,
   `effective_gpu_layers`/`layer_device_type`/`output_device_type`.
2. **File-backed no-prefetch + no-repack load**: `ModelLoadMode::MmapNoPrefetch`
   (native `LLAMA_LOAD_MODE_MMAP_NO_PREFETCH`, no bulk `MAP_POPULATE`/prefault)
   and `ModelOptions::without_cpu_weight_repacking()` (`use_extra_bufts=false`).
3. **Actual post-load residency facts**: `Model::tensor_storage()` exposes each
   tensor's real `is_host`/`file_backed` flags (`file_backed` from actual
   model-mapping range containment, not requested flags);
   `Model::tensor_mappings()` exposes exact offsets, page bounds, mapping
   id/generation, file path/size.
4. **Bounded context/effective readback**: `ContextOptions` (n_ctx, batch,
   ubatch, n_seq_max, threads, KV dtypes, flash, offload flags, unified KV,
   no trace/routing/paged-KV by consumer choice) and effective getters.
   Upstream pads `n_ctx` (requested 64 → effective 256 on fixtures); consumers
   must use effective values.
5. **Explicit token IDs / deterministic decode / logits**: `BatchBuilder` +
   immutable `Batch` + `Context::decode` + `Context::logits`; validates token
   range/empty/batch/ubatch/sequence bounds, returns typed errors for native
   KV/position failures, needs no tokenizer. Provider does not sanitize logits;
   finite-logit checking is consumer-owned.
6. **Memory/state facts with explicit limits**: `Context::memory_breakdown`
   snapshots reserved model/context/compute buffers grouped by buffer type
   (point-in-time, includes reserved compute, no KV/non-KV split or process-wide
   usage); `state_size` is serialization bytes only. No provider admission/policy
   API by design.
7. **Quiescence, release and cleanup**: `decode` holds the shared execution
   gate until `synchronize()`/`logits`/context drop; page-release calls return
   `ResidencyError::Busy` before that and succeed after sync; `Drop` cleans CPU
   contexts/models; GPU quarantine latch leaves CPU execution usable.
8. **API/pin compatibility**: bounded-CPU modules (`model.rs`, `residency.rs`,
   `batch.rs`, `memory.rs`) are identical between pin `55166f9` and code
   baseline `635cc40`; later differences are context teardown/compute hardening
   and CUDA-only patch 0014. No pin bump is needed for N2-R policy work.

### Concrete answers to observed N2-R questions (`[CONSUMER-WIP]` §7.3)

- **Q1 all-tensor `file_backed` after post-NemoChonk pin adoption:** cannot be
  tested at current pin (no `nemochonk`); provider computes `file_backed` from
  actual mapping containment, not from the mode flag. On committed tiny
  fixtures with `MmapNoPrefetch` + no-repack, probe observed all tensors
  host+file-backed (12/12 `tiny-llama`, 37/37 `tiny-qwen2moe`, all `CPU_Mapped`).
  Must be re-validated on the real target after pin adoption; keep fail-closed
  if any tensor is anonymous.
- **Q2 tiny-context memory breakdown vs RAMforge allowance:** fixture probe
  observed host context+compute = 8,192 + 53,056 bytes (`tiny-llama`) and
  32,768 + 58,304 (`tiny-qwen2moe`) at requested 64/effective 256 context,
  far below conservative allowance; these are tiny-fixture numbers, not
  NemoChonk projections. Re-measure on target after adoption.
- **Q3 per-layer KV/SSM/indexer state facts and cleanup:** not available at
  current pin; `state_size` is serialization-only; `memory_breakdown` is
  aggregate; `n_head_kv` is layer-0 scalar. RAMforge's fail-closed
  `RequiredResourcesUnknown` for NemoChonk is correct. Measure through adopted
  native context after pin adoption; any per-layer state contract requires
  separate evidence/authorization.
- **Q4 native `tekken-num3` behavior:** absent at pin and untested locally;
  upstream master implements it. Explicit token IDs avoid text tokenization,
  but model load still needs native pre-type support; no tokenizer-parity claim.
  Validate native tokenizer after adoption or remain explicit-token-only.
- **Q5 provider changes required by N2-R:** **none**. Remaining items are
  RAMforge-owned policy/validation and separately authorized native pin
  advancement for NemoChonk.

## 4. Prioritized deliverables

- **P0 required provider deliverables for bounded CPU path:** **none**.
- **P1 separate native/NemoChonk prerequisites (not authorized here):** native
  pin advancement to NemoChonk-capable commit + rebase/re-author 14 patches,
  manifest/ABI/build/regression, re-audit patches 0002/0003/0004 mapping/
  residency/quiescence behavior, real-target state/memory measurements, native
  `tekken-num3` validation; optional per-layer state contract only if measured
  facts cannot bound admission.
- **P2 useful non-blocking docs/tests (future):** clarify CPU post-decode
  quiescence/gate in `synchronize`/release docs; add committed tiny-fixture
  all-tensor file-backed test; optional additive typed host marker on
  `BufferMemory`; optional bounded load convenience/readback; memory-accounting
  handoff note.
- **RAMforge-owned responsibilities:** policy/admission/OS+cgroup/headroom,
  estimates and unknown rejection, effective padded context check (64→256),
  sync-before-release ordering, finite-logit/determinism checks, tokenizer
  decision, pin-adoption/N3 authorization, memory-fact interpretation.

## 5. Validation actually performed

- Clean 14-patch native CPU test run across 17 suite results: **183 passed,
  0 failed, 16 ignored** (`../VALIDATION_AND_GIT_STATE.md`, `../logs/`).
  Ignored cases require GPU hardware or external real-model env variables; not
  counted as passed.
- Native pin verification passed: 14 patches / 29 files on `v0.5.0`
  `7fe450e...`; 14 patch hashes verified.
- Out-of-tree probe on committed tiny fixtures (no decode/inference): all
  tensors host/file-backed/CPU_Mapped; effective context 256 for requested 64;
  host memory breakdown values recorded; no repo change from probe.
- Documentation: baseline 563 links/113 files/0 missing; final count in
  `../VALIDATION_AND_GIT_STATE.md` / `../logs/n2i_docs_links.log`;
  `git diff --check` clean; docs-only diff.
- **Not performed:** NemoChonk access/load/inference, hardware/CUDA execution,
  actual tests at forgeCORE pin `55166f9` (13-patch build), or manual
  validation. **Manual validation: NOT TESTED.**

## 6. Deliverables and publication

Full evidence set: [`../README.md`](../README.md),
[`../CONSUMER_REQUIREMENTS_AND_SOURCE_MAP.md`](../CONSUMER_REQUIREMENTS_AND_SOURCE_MAP.md),
[`../CAPABILITY_EVIDENCE_MATRIX.md`](../CAPABILITY_EVIDENCE_MATRIX.md),
[`../GAPS_OWNERSHIP_AND_DELIVERABLES.md`](../GAPS_OWNERSHIP_AND_DELIVERABLES.md),
[`../VALIDATION_AND_GIT_STATE.md`](../VALIDATION_AND_GIT_STATE.md), `../logs/`.

Publication status: docs-only fast-forward from `2670523...`; final commit SHA,
issue #10 Done/Project #6 field readback, RAMforge #22 response URL and Hub
readback are recorded in issue #10 final comment. Manual validation remains
**NOT TESTED**.
