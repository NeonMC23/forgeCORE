# N2-I — gaps, ownership and prioritized provider deliverables

**Campaign:** `N2-I-PROVIDER-READINESS` (forgeCORE-only investigation/design/
coordination; counterpart to RAMforge N2-R issue #22).
**Date:** 2026-12-22. **Manual validation:** **NOT TESTED**.
**Scope:** evidence-based prioritization only. No provider/native/RAMforge
implementation, API/ABI/version/pin/patch change, model load/inference or
hardware validation is performed or authorized here.

## 1. Bottom line

**For the bounded CPU execution path defined by RAMforge issue #22, RAMforge
N2, and RAMforge's observed N2-R work, the required forgeCORE provider
deliverables are: none.** The existing stable provider contracts at both the
current code baseline (`635cc40` / public `2670523`) and RAMforge's pinned
forgeCORE revision (`55166f9`) already supply CPU-only load control,
file-backed no-prefetch/no-repack options and actual post-load tensor
residency facts, bounded context options with effective readback, explicit
token-ID batches/decode/logits, basic derivation of memory facts, quiescence
and release errors, and clean CPU lifecycle. The remaining gaps are either
RAMforge-owned policy/validation, native/platform caveats, or the separately
authorized NemoChonk native pin advancement/architecture work from N2
(N2-B01/B02/B03/B05).

## 2. Prioritized provider deliverables

### P0 — Required for RAMforge N2-R bounded CPU path: none

| Candidate | Decision | Reason / exact evidence |
|---|---|---|
| CPU-only load / placement readback | Already satisfied | `GpuLayers::Cpu` default, `effective_gpu_layers`/`layer_device_type`; `[TEST]` + `[PROBE]` tiny fixtures 0 offloaded layers |
| File-backed no-prefetch mode + no-repack | Already satisfied | `ModelLoadMode::MmapNoPrefetch` → native `MMAP_NO_PREFETCH`; `without_cpu_weight_repacking()` sets `use_extra_bufts=false`; native patch 0002 + `llama-model.cpp:1963,2222-2224`; probe all 12/12 and 37/37 tensors `CPU_Mapped`/host/file-backed |
| Post-load residency verification facts | Already satisfied | `tensor_storage()` `is_host`/`file_backed` from live buffer/mapping ownership; `tensor_mappings()` exact page/offset/generation/path metadata; `[TEST]` `mapping_ranges` 4/4, `mapping_release` 1/1, probe 12/12 & 37/37 |
| Explicit token IDs / deterministic decode / logits | Already satisfied | `BatchBuilder`/`Batch`/`Context::decode`/`logits`; validation rules tested in `context_batch` 30/1 ignored, `cpu_decode` 9/9, `cpu_exec_proof` 24/24, `streaming_execution` 12/12; no tokenizer needed |
| Bounded context options and effective readback | Already satisfied | `ContextOptions` + getters; `context_batch`/`kv_state` pass; probe requested 64 → effective 256 exposed by `n_ctx()` |
| Memory/accounting facts | Already satisfied as facts | `tensor_storage`, `memory_breakdown`, `state_size` serialization-only; probe shows host `CPU` context/compute separately from file-backed `CPU_Mapped` model entry; policy/admission intentionally RAMforge-owned |
| Quiescence/release/lifecycle | Already satisfied | `lifetime_state`, `synchronize`, `residency_contract` 4/4, gate until sync at `55166f9` and current baseline; `Drop` sync/cleanup; CPU usable after GPU latch (`gpu::safety` 7/1 ignored) |
| GPU/async/paged-KV/streaming contracts | Not required | Bounded CPU N3 is synchronous CPU-only; Stage 0 async verdict remains NO-GO/prerequisites; streaming/expert contracts exist but are unused by bounded policy |
| API/ABI/pin change | Not required | Every consumed bounded-CPU API already exists at RAMforge pin `55166f9`; diff to `635cc40` leaves bounded modules identical and only adds CUDA-only patch 0014 and teardown hardening in `context.rs` |

**Conclusion:** do not manufacture provider code/API work for N2-R policy.
RAMforge can complete/harden its bounded CPU policy and synthetic tests against
its current pin.

### P1 — Native/provider prerequisites for actual NemoChonk bounded execution (separate authorization)

These are **not** bounded-CPU provider API gaps, but real NemoChonk N3
execution cannot start until they are separately authorized/completed:

1. **Native pin advancement + patch series rebase/adoption** (N2 finding):
   pinned `v0.5.0` lacks `nemochonk` and `tekken-num3`; upstream llama.cpp
   master implements both (`80ca635...`, `3ea58b1...`, `78feec0...`). This
   requires pin/manifest/checksum changes, `forge-sys`/ABI verification, clean
   CPU (and if claimed CUDA) builds, and regression; no such change is made or
   authorized here.
2. **Re-audit bounded-CPU guarantees on the adopted pin:** patches 0002
   (mmap/no-prefetch/page helpers), 0003 (mapping metadata, tensor storage,
   residency lifetime), 0004 (execution gate, context lifetime, memory
   breakdown) and `docs/MAPPING_LIFECYCLE.md` assumptions must be re-verified
   after rebase; `file_backed`/`is_host`/quiescence/release behavior is not
   assumed invariant under native advancement.
3. **Authoritative NemoChonk KV/SSM/indexer state bytes and reload/cleanup
   facts:** after pin adoption measure through the adopted native context
   (`Context::memory_breakdown`, `state_size`, export/import, lifetime) before
   replacing RAMforge's `RequiredResourcesUnknown` rejection. If aggregate
   measurements cannot bound admission or separate state components, a future
   additive provider/native contract would need separate evidence and
   authorization (N2 said none is justified now).
4. **Native `tekken-num3` tokenizer behavior and leaf validation:** needed for
   any text-prompt path; explicit token IDs bypass text tokenization but model
   load still needs native pre-type support. No tokenizer-parity claim now.

### P2 — Useful, non-blocking provider improvements (future; do not block N2-R)

| Priority | Improvement | Why useful / scope | Required? |
|---|---|---|---|
| P2-1 | **Clarify quiescence documentation** in `Context::synchronize` (`context.rs:1030-1042` currently says "near-no-op on CPU execution"), `Context::decode`, `Model::release_mapping_pages`/`release_tensor_pages`, and `residency.rs` docs: state explicitly that on CPU too, `decode` leaves the shared model gate held until `synchronize()`/`logits`/context drop, so `release_*` returns `Busy` immediately after decode. | Prevents consumer/operator surprise; docs/comments only, no API/ABI change; behavior already correct/tested. | No |
| P2-2 | **Add a committed CPU fixture contract test** asserting all tensors are `is_host && file_backed` under `MmapNoPrefetch` + `without_cpu_weight_repacking()` on `tiny-llama.gguf` and `tiny-qwen2moe.gguf` (and a negative case with repacking enabled if practical). | Turns N2-I's out-of-tree `[PROBE]` into repeatable CI evidence; test-only, no public API change; does not replace real-model validation. | No |
| P2-3 | **Optional typed placement/host marker on `BufferMemory`** (or documented canonical CPU labels/helper) so consumers need not classify `buffer_type`/`device_name` strings (`"CPU"` vs `"CPU_Mapped"`). | Additive API change with `#[non_exhaustive]` safe path; current string classification covers observed CPU entries; requires separate authorization/API review if pursued. | No |
| P2-4 | **Optional convenience/readback for bounded-CPU load options** (e.g., documented recipe or additive helper applying no-prefetch + no-repack; optional readback of effective load flags). | Reduces opt-in mistakes (repack and no-prefetch are not defaults); post-load `tensor_storage`/`tensor_mappings` already empirically verify actual facts; likely docs sufficient. Any API addition is out of scope here. | No |
| P2-5 | **Memory-accounting handoff note** restating N1/N2 caveats next to `Context::memory_breakdown`/`BufferMemory` and `state_size`: model mapping bytes included, buffer-type grouping, point-in-time reserve snapshot, no KV/non-KV split, not admission ledger. | Consumers could otherwise sum entries or use `state_size` as residency; existing docs cover most caveats; documentation alignment only. | No |

## 3. Already-satisfied requirements (summary)

| Requirement (see matrix) | Provider status | Evidence |
|---|---|---|
| R1 CPU-only / no offload | Satisfied | `GpuLayers::Cpu`; readback; `cpu_decode`, probe |
| R2 file-backed mmap-no-prefetch | Satisfied (opt-in + platform caveat) | `MmapNoPrefetch`; native patch 0002; `mapping_ranges`, `mapping_release`, probe |
| R3 repack disabled | Satisfied (opt-in) | `without_cpu_weight_repacking`; probe all `CPU_Mapped` |
| R4 all-tensor host/file-backed verification | Satisfied for provider facts | `tensor_storage`/`tensor_mappings`; `mapping_ranges`, probe |
| R5 bounded context/effective readback | Satisfied | `ContextOptions`/getters; `context_batch`, `kv_state`, probe |
| R6 admission/accounting | Satisfied as provider facts; policy intentionally absent | `memory_breakdown`, `state_size`; probe; N1 audit |
| R7 explicit token IDs | Satisfied | `BatchBuilder`/`decode`; `context_batch`, `cpu_decode`, `streaming_execution` |
| R8 deterministic decode / typed errors / finite-check | Satisfied; finiteness consumer-owned | `cpu_exec_proof`, `streaming_execution`, `context_batch`; no sanitizer claimed |
| R9 quiescence/release/cleanup/CPU safety | Satisfied (docs clarity optional P2-1) | `residency_contract`, `mapping_release`, `gpu::safety` |
| R10 memory-fact caveats | Satisfied | N1 audit, `BufferMemory` docs, probe |
| R11 scope discipline | Satisfied by this audit | docs-only; no implementation/pin change |
| R12 pin compatibility `55166f9` | Satisfied by source diff; direct test at pin not run | bounded modules unchanged; only CUDA patch 0014 added later |

## 4. RAMforge-owned responsibilities (not provider gaps)

1. **Policy and admission**: bounded policy values (max context/sequences,
   headroom, utilization), OS/cgroup/swap observation, component estimates
   (KV/non-KV state, compute/runtime overhead), unknown-to-reject logic,
   separate storage/artifact supervision, capability/preflight taxonomy.
2. **Effective-context check (actionable consumer finding):** RAMforge's
   observed N2-R work passes requested `context_tokens` to `Context::open` and
   computes requirements from requested tokens, but upstream pads `n_ctx` to a
   multiple of 256 (and `n_seq_max`); probe: 64 → 256. The local draft records
   `effective_context` only for zero check and then measures breakdown; it
   should also check effective `session.context_length()` (and per-seq) against
   `BoundedCpuPolicy.max_context_tokens` or recompute admission using the
   padded effective size. Provider already exposes readback; no provider change
   needed. (Finding based on `[CONSUMER-WIP]`, uncommitted draft.)
3. **Quiescence/release ordering:** any future bounded path that calls
   `release_mapping_pages`/`release_tensor_pages` must `synchronize()` first or
   drop the context; immediate post-decode release returns `Busy`. The current
   observed bounded draft does not call page release and relies on drop
   cleanup (fine for bounded CPU); document/assert if added later.
4. **Finite-logit/determinism verification:** provider returns exact native
   floats without sanitization; RAMforge checks finiteness/parity for N3.
5. **Post-load residency handling:** preserve fail-closed rejection when
   `tensor_storage` is empty or any tensor is non-host/non-file-backed, and
   collect diagnostic tensor names on real target after pin adoption.
6. **Tokenizer and API input policy:** explicit token ID validation; no
   tokenizer-parity claim; native `tekken-num3` adoption/validation is separate.
7. **Pin adoption decision and N3 authorization:** pin `55166f9` is sufficient
   for N2-R; any bump to `635cc40` or newer (for teardown hardening/CUDA fixes)
   or to a NemoChonk-capable native pin is a RAMforge/native-governance
   decision with separate validation, not a bounded-CPU provider prerequisite.
8. **Memory facts interpretation:** do not use `size_bytes`, `buffer_bytes`
   (repeated), `state_size` (serialization), or grouped breakdowns as
   process-wide usage/admission; continue using separate classes/estimates.

## 5. Native and platform dependencies

| Dependency | Impact on bounded CPU | Status / validation need |
|---|---|---|
| Linux/POSIX mmap + `madvise` | `MmapNoPrefetch`, page release, sampling rely on Linux/POSIX behavior; unsupported platforms return `ENOTSUP` and explicit `Unsupported`; non-mmap platforms warn/fallback to `NoMmap` and `file_backed=false` triggers consumer rejection | Supported Linux; non-Linux paths not tested in N2-I (`[NO-HW]`); VS10 |
| OS page cache / page reclaim behavior | `MADV_DONTNEED`/`POSIX_FADV_DONTNEED` advisory; probe/prior tests show RSS drop on disk-backed FS; tmpfs cannot drop; no guarantee pages nonresident or resident | Existing tests + docs (`MAPPING_LIFECYCLE`, `RESIDENCY_VALIDATION`); real model/NemoChonk not tested; VS3, VS7 |
| Native patch series 0002/0003/0004 | Supply no-prefetch mode, mapping/range metadata, residency/lifetime, execution gate, memory breakdown | Native 14-patch verified; re-audit on any pin advancement; VS11/VS12 |
| NemoChonk architecture/tokenizer/hybrid state | Absent at pinned `v0.5.0`; N2 established upstream master implementation | **Blocked** at pin; pin advancement + rebase + real validation separate authorization; no N2-R provider change |
| CUDA/GPU/async | Not used by bounded CPU N3; R15 GPU latch leaves CPU usable; async pipeline NO-GO/prereqs | Out of scope; no hardware validation claimed; VS9 |

## 6. Cross-repository decisions and questions

Answers to the observed N2-R questions (`[CONSUMER-WIP]` §7.3) are in
[`CONSUMER_REQUIREMENTS_AND_SOURCE_MAP.md`](CONSUMER_REQUIREMENTS_AND_SOURCE_MAP.md#4-concrete-consumer-questions-and-provider-findings);
decisions/questions for the next handoff:

- **Q1 (Decision asked of RAMforge):** Confirm **no forgeCORE change is
  required for N2-R** and keep provider pin `55166f9` unchanged for the bounded
  CPU foundation work. Recommended: yes.
- **Q2 (Consumer decision/finding):** Should bounded policy/admission use
  effective padded `Context::n_ctx()` (64→256 observed) instead of only
  requested context? Recommended: yes — enforce effective `n_ctx`/`n_ctx_seq`
  against policy and budget or reject; this is RAMforge-owned and does not need
  a provider API.
- **Q3 (Consumer verification):** Confirm whether the bounded path ever calls
  page release APIs; if so, require `synchronize()` (or context drop) before
  release because CPU post-decode also returns `Busy`. Recommended: bounded N3
  uses context/model drop cleanup; add page release only with sync ordering.
- **Q4 (Provider optional question):** Does RAMforge want an additive typed
  host placement flag on `BufferMemory` / canonical CPU label contract, or is
  the current string classifier (`"CPU"`, `device_name=""`, excluding
  `"CPU_Mapped"` model bytes) sufficient? Recommended: sufficient for N3; P2
  optional only if evidence shows misclassification on adopted pin.
- **Q5 (Cross-repo/native question):** For NemoChonk after pin adoption, can
  existing aggregate `Context::memory_breakdown()` + `state_size` and native
  source establish conservative KV/SSM/indexer admission bounds, or is a new
  per-layer state-byte contract required? Recommended: measure first on adopted
  pin; only propose an additive contract if measurement cannot bound admission;
  separate authorization.
- **Q6 (Handoff question to RAMforge):** Publish/confirm the N2-R requirements
  or common N2-I handoff through Project #6 when available; forgeCORE N2-I
  used published #22/N2 plus observed local WIP and will reconcile any delta in
  a follow-up without changing provider code.

## 7. Minimal deliverables and prerequisites

### For RAMforge N2-R bounded CPU foundations (current pin `55166f9`)

- **Provider deliverables:** none.
- **Provider facts to cite/consume:** see recipe in
  [`CONSUMER_REQUIREMENTS_AND_SOURCE_MAP.md`](CONSUMER_REQUIREMENTS_AND_SOURCE_MAP.md#5-provider-bounded-cpu-recipe-existing-api-no-change-implemented).
- **RAMforge prerequisites:** keep fail-closed unknown handling; check
  effective context padding; keep `mmap-no-prefetch` + `use_extra_bufts=false`
  set before load; verify `tensor_storage` all host/file-backed after load and
  host breakdown after context open; call sync before any release; check finite
  logits/determinism at N3; no NemoChonk execution/tokenizer-parity/hardware
  claim from synthetic fixtures.

### For first real NemoChonk bounded CPU inference (N3; not authorized)

1. Native pin advancement to a NemoChonk-capable upstream commit (exact SHA
   selection/rebase plan in N2) + rebase/re-author the 14 forgeCORE patches;
   manifest/checksums/pin/`forge-sys` ABI checks.
2. Clean CPU build and base regressions; re-audit bounded-CPU mapping,
   residency, quiescence and memory-fact patches.
3. Real target validation: model loads with `MmapNoPrefetch` + no repack;
   `tensor_storage` reports all target tensors `is_host && file_backed` or
   documents exceptions; `Context::memory_breakdown` measured within RAMforge
   admitted anonymous budget at effective tiny context; KV/SSM/indexer state
   facts measured; cleanup verified.
4. Native `tekken-num3` load/encode/decode and RAMforge tokenizer decision, or
   explicit-token-only scope.
5. Separate N3 execution authorization, hardware/artifact access, and manual
   validation. No NemoChonk inference claim until then; manual validation **NOT
   TESTED**.

## 8. Validation scenarios (for future execution; none is hardware validation)

| ID | Scenario | Expected result |
|---|---|---|
| **VS1** | Load committed tiny fixtures (`tiny-llama`, `tiny-qwen2moe`) with CPU layers, `MmapNoPrefetch`, `without_cpu_weight_repacking()`; query `tensor_storage`/`tensor_mappings`/`effective_gpu_layers` | All tensors `is_host && file_backed` (`CPU_Mapped`), `effective_gpu_layers=0` (already probe-confirmed at current baseline; repeat at consumer pin/build) |
| **VS2** | At current pin, attempt NemoChonk metadata preflight/load | No provider claim; native must fail cleanly before execution (unknown arch/tokenizer); RAMforge policy can reject metadata-only/unknown; no execution attempted |
| **VS3** | After authorized pin adoption, load target with bounded options; inspect every tensor, mapping path/size/page bounds, buffer types; measure RSS/page cache before/after release where safe | All weight tensors host/file-backed or explicit documented exception; no anonymous repacked copies; `file_backed` facts match actual mappings; release advisory only where supported |
| **VS4** | Request `n_ctx=64` (and boundary values) under tiny policy; read back `n_ctx`, `n_ctx_seq`, batch/ubatch; check policy and post-open host `memory_breakdown` | Effective padding (256 etc.) observed and enforced/budgeted; host context+compute within admitted allowance or typed rejection/unload |
| **VS5** | Explicit token-ID decode on fixture/target: valid IDs, out-of-vocab, gapped positions, oversize batch/ubatch, out-of-range sequence, KV exhaustion; check logits finite and deterministic across runs/thread counts | Valid decodes succeed with finite logits; invalid inputs yield typed errors (no abort for pre-checked cases); repeated/threaded runs match for CPU fixture |
| **VS6** | Admission and post-context check with missing/unknown KV or non-KV state; over-budget host memory/headroom; then post-open measured overshoot | Fail closed with typed rejection (`RequiredResourcesUnknown`, `InsufficientHostMemory`, etc.); unknown never treated as zero; overshoot unloads and reports measured bytes |
| **VS7** | Decode, attempt `release_mapping_pages`/`release_tensor_pages` before and after `synchronize()`/context drop; observe RSS on disk-backed FS; decode again | `Busy` before sync; success after sync; model-scoped RSS drop where supported, other model unaffected, pointers valid and inference refaults; repeated release idempotent |
| **VS8** | Repeated bounded load/context/decode/drop cycles; inspect lifetime fields and process state | `active_contexts=0`, `inflight_contexts=0`, `quiescent=true`; no CPU quarantine/latch; no leaked model/context ownership; page cache may legitimately retain file pages |
| **VS9** | In a child process, trigger GPU safety latch/quarantine; then create/use CPU model/context/decode and verify GPU load blocked | CPU path remains usable while GPU execution is quarantined; no hardware validation claim for real model |
| **VS10** | On non-Linux/unsupported platforms (or simulated absence of mmap), attempt no-prefetch/file-backed bounded plan | Mode/fallback is explicit; `file_backed`/sampling/release return documented `Unsupported`/false facts; consumer rejects fail-closed, no false file-backed claim |
| **VS11** | Run bounded-CPU contract suites/consumer checks against forgeCORE pin `55166f9` build (separate build) | Same results as current baseline expected by source diff; direct execution pending (not run in N2-I) |
| **VS12** | Post-pin-adoption NemoChonk bounded CPU smoke (separate N3 authorization): metadata/state admission, load, tiny context, explicit tokens, finite logits, cleanup, hardware observation | All admission/residency/state/lifecycle assertions pass with measured numbers, or typed capacity rejection; otherwise do not claim execution readiness; manual validation remains NOT TESTED until performed |
