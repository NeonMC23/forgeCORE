# N2.1 final report — native baseline advancement and patch reconciliation design

**Campaign:** `N2.1-NATIVE-BASELINE-ADVANCEMENT-DESIGN` (forgeCORE-only
investigation/design/docs/coordination; issue
[`#11`](https://github.com/NeonMC23/forgeCORE/issues/11), Project #6 item
`PVTI_lAHOBCifs84BwXpczhT4ISo`). **Date:** 2026-12-22.
**Manual validation: NOT TESTED.**
**No baseline migration, pin/patch/manifest/source/API/ABI/version/build
change, llama.cpp/ggml/RAMforge edit, NemoChonk artifact access/load,
tokenizer execution, inference or hardware validation occurred.**

## 1. Revisions

| Item | Exact value |
|---|---|
| forgeCORE public `main` at campaign start | `3b9632a1cf17a68b6797ec4b9c84061d70d1ebce` (N2-I evidence+addendum; code/contract baseline `635cc40de1f7661694439f9933b3e6122aa7c35c`) |
| Current native pin | llama.cpp/ggml `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + 14 patches / 29 files |
| **Recommended target** | **`517de4be6d22b2a9d6612a384d8d4520ba519cd5`**, exact upstream tag **`b13531`** (2026-12-19 20:28:01 +0100) |
| Upstream observed `master` | `de66854b32405bd7a174e32a4b7f6782cc960ed9` (2026-12-22; 83 commits after target; not selected) |
| Upstream delta `v0.5.0 → target` | 2,385 commits; 4,590 files changed (+934,025/−293,854); src `.cpp` 187→230; CUDA files 282→347 |
| RAMforge observed (read-only) | public main start `332d02b196f94c996e73c2c4c5bd03382a42695e`; convergence `3bc5cf36...` → closeout docs `20c2adba...`; pin `55166f98327187c45be245c7b734e90555ab2192` (13/29) unchanged |
| RAMforge N2-I convergence | issue #23 CLOSED/Done `2026-12-22T13:11:09Z`: bounded CPU provider contract readiness **GO**; NemoChonk bounded CPU N3 **NO-GO** now; mandatory gates M1–M6 |

## 2. Target selection conclusion

Recommended pin is exact commit `517de4be6...` / tag `b13531`. It is the
earliest coherent upstream commit containing: NemoChonk architecture, hparams/
tensors/graph (`80ca635`), built-in MTP support (`3ea58b1`), NextN width fix
(`77ea610`), model-class `create_memory`/`get_memory_layers` (`b8cf501`),
dedicated pre-tokenizer regex engine/init fix (`af0cdb0`/`76559a2`),
NemoChonk recurrent rollback (`67c5ad3`), `tekken-num3` support lineage
(`78feec0`) and TEKKEN/GPT4O Unicode case-splitting fix (`517de4be6`).
Excluded: `9a618ae` (20 later commits; unrelated CUDA/tokenizer/etc. for
NemoChonk CPU) and current master (83 later commits; optional `--kv-offload-dir`
`20dfac565`, MoE cache warmup, Quark, CUDA/OpenCL changes). Target is an
upstream build tag, not a release tag (`v1.2.0` predates NemoChonk); exact
SHA+tag must be pinned in the manifest. `3ea58b1` MTP is bundled but not
required for first no-MTP bounded CPU decode; it is kept for coherent target
load semantics.

## 3. Patch reconciliation conclusion

**All 14 current patches fail direct `git apply --check` at target**; none has
an upstream replacement for its forgeCORE contract. Required approach:
semantic re-authoring of all 14, preserving provider behavior/API/status/
ownership intent; only obsolete `iqp.cpp` hunks are retired with replacement
hooks asserted on target CPU paths. No silent drops.

- **CPU core first:** 0001 (CPU hooks + `expert_data` + abort + `ggml_cpu`
  plan/observer; retire `iqp.cpp`; cover stock/tiled/repack), 0002 (mmap/page
  control; drop duplicate `llama_file::path`; adapt target `llama_prefetch`/
  mappings), 0003 (model residency/mapping/expert state on target model
  classes/`impl`), 0005 (re-insert public ABI/structs + load mode 5), 0004
  (execution gate/observer/expert callbacks around target context/scheduler),
  0006 + 0008 (paged-KV around target `llama_memory_i` transaction model and
  model-class `create_memory`; qwen2moe eligibility separate), 0007 (unified
  streaming across target model/context/KV + CPU tiled/repack hooks).
- **CUDA group:** 0011+0014 together (custom/internal ops + paged-KV metadata
  stream ordering), 0009 (buffer vtable), 0010 (external experts in target
  `mm.cu`/fusion/CUDA graph paths), 0012 (event procs), 0013 (fallback
  counters in target CPU/CUDA paths); preserve public C API/proc names and
  guard target fusion/CUDA graph/MoE cache interactions.
- **High-risk target interactions:** `llama_moe_cache`/`sched_copy_experts`
  vs external expert pointers (default `moe_cache_size=0`; target throws at
  context creation when `required(model)` is true; explicit reject/design
  needed for `>0`); `llama_memory_i` KV transaction rewrite and SWA/MLA/
  recurrent/indexer rejection; context scheduler/parent-child/graph reuse;
  CPU fusion/tiled/repack hook coverage; target `ggml_custom_4d`/internal-op
  sentinel vs CUDA callback field.

## 4. ABI / `forge-sys` / provider conclusion

- **Symbols:** 275 `forge-sys` bound functions; 195 present in target public
  headers; **80 absent and all 80 forgeCORE patch-added**; 0 upstream-used
  symbols removed; 0 patch-name collisions.
- **`llama_context_params`:** upstream 160→176 bytes; `defrag_thold` removed;
  `moe_cache_size` at 112 and `moe_cache_cpu_share` at 120 inserted after
  `type_v`; later fields shift +16. Forge `paged_kv` stays appended after
  `ctx_other` → expected size 184 (offset 176). Update `forge-sys` struct,
  `build.rs` ABI probe spec and manual layout test; keep `moe_cache_*` at
  default 0 (not exposed in `ContextOptions` in this migration).
- **`ggml_backend_dev_caps`:** 5→6 bytes; add `fast_async_host_input` at
  offset 5; update raw mirror/probe/layout test. `ggml_backend_dev_props`
  stays 56 bytes/caps offset 48. `llama_model_params` 80, `llama_batch` 56,
  token/sampler structs unchanged; `ggml_tensor` 336 with `padding[8]`
  replaced in-place by `expert_data`. Target adds new high `ggml_type` IDs
  (`F8_E4M3=43`, `PTQ1_0=143`, count 144) and `PLAMO3=8` without changing
  existing bound values; `ggml_op` additions are not bound by `forge-sys`.
- **Verdicts:** native C ABI is **not drop-in** (needs raw mirror/probe/header
  updates and clean rebuild); public `forge-core` Rust API/contract versions
  can stay **unchanged**; provider internal semantics require **re-authoring**
  and full re-validation. `forge-sys` is an implementation detail per
  `docs/API_COMPATIBILITY.md`.

## 5. Validation and migration gates (proposed future work)

G0 authorization/baseline preservation → G1 clean target checkout/unpatched
build → G2 adapted header/raw ABI probe compile → G3 adapted CPU patch series
+ full CPU/fixture/contract tests + native pin/verify-series checks → G4 CUDA
group clean CUDA build + CUDA contract tests on available hardware (or
explicitly recorded blocked/not-tested limitation, no CUDA claim) → G5 final
manifest hashes, full verification, docs/evidence, fast-forward publication.
Tests/checks expected in a future campaign include full `cargo test --workspace
--locked`, targeted residency/mapping/paged-KV/streaming/expert/contract/
tokenizer suites, target tiled/repack/fusion external hooks, MoE-cache default
guard/typed error, target custom/internal-op compatibility, and clean CUDA
build/hardware suites if CUDA is claimed. All gates are future requirements;
none was executed in N2.1.

## 6. RAMforge implications and coordination

- RAMforge N2-I convergence #23 already determined **no provider change is
  needed** for the N2-R bounded CPU foundations and **NO-GO for NemoChonk
  bounded CPU N3 now**. N2.1 adds the detailed target proposal and M1 native
  migration plan; it does **not** change RAMforge pin `55166f98...`, edit
  RAMforge, or authorize N3.
- Target preserves the conditions behind RAMforge's two open consumer gaps:
  `n_ctx` is still padded to 256 in target (`GGML_PAD(n_ctx, 256)`) so X1
  effective-context policy/re-admission remains RAMforge M5; provider still
  returns raw native logits, so X2 finite-logit guard remains RAMforge M5.
- RAMforge's unresolved post-adoption questions Q1–Q5 map to future M2–M4
  evidence (host/file-backed facts, memory breakdown, state bytes,
  `tekken-num3` validation, determinism/cleanup) after separately authorized
  pin adoption. No per-layer state contract or API addition is proposed now.

## 7. N2.1 validation performed and final state

- **Executed:** exact target/tag/ancestry/diffstat inspection in read-only
  scratch clone; per-patch `git apply --check` (14/14 fail); C header layout
  probes old vs target; symbol audit 275/195/80; read-only RAMforge/pin/Hub
  inspection; baseline and final docs link checks; `git diff --check`.
- **Not executed:** any native target build or Cargo/native test in N2.1, any
  patch adaptation, ModelLoad/context/tokenizer/inference, NemoChonk artifact
  access, CUDA/hardware validation, manual validation.
- **Publication:** docs-only evidence set committed on isolated branch
  `campaign/n21-native-baseline-advancement` and fast-forward pushed to public
  `main` from base `3b9632a...`; exact final SHA, issue #11 closeout comment,
  RAMforge #23 coordination comment and Project #6 readback are recorded in
  those closeout records. Evidence set:
  [`../README.md`](../README.md). Raw logs: [`../logs/`](../logs/).
- **Manual validation remains NOT TESTED.**
