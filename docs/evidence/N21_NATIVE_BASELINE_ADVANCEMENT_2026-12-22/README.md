# N2.1 — NATIVE BASELINE ADVANCEMENT & PATCH RECONCILIATION DESIGN — evidence record (2026-12-22)

**Campaign:** `N2.1-NATIVE-BASELINE-ADVANCEMENT-DESIGN` (forgeCORE-only
read-only investigation/design/docs/coordination; tracking issue
[`#11`](https://github.com/NeonMC23/forgeCORE/issues/11), Project #6 item
`PVTI_lAHOBCifs84BwXpczhT4ISo`). **Date:** 2026-12-22. **Manual validation:**
**NOT TESTED**.

**Scope:** establish an evidence-based native llama.cpp/ggml migration
proposal from current `v0.5.0` (`7fe450e...` + 14 forgeCORE patches / 29 files)
to an upstream revision supporting NemoChonk: target selection, full 14-patch
reconciliation matrix, ABI/`forge-sys`/provider compatibility, CPU/CUDA
build/regression strategy, risks/decisions, phased gates and RAMforge
coordination. **Investigation/design/docs/coordination only:** no baseline
migration, source/API/ABI/version/patch/pin/manifest/build change, llama.cpp/
ggml/RAMforge edit, NemoChonk artifact access/load, tokenizer execution,
inference/decode or hardware validation. N3 remains not authorized.

## Audited revisions and observed state

| Item | Observed value |
|---|---|
| forgeCORE public `main` at campaign start | `3b9632a1cf17a68b6797ec4b9c84061d70d1ebce` (N2-I evidence `3c9ce1b...` + addendum; code/contract baseline `635cc40de1f7661694439f9933b3e6122aa7c35c`) |
| forgeCORE current native pin | upstream llama.cpp/ggml `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + **14 patches / 29 changed files** (0001–0014; unchanged) |
| **Proposed upstream target** | **`517de4be6d22b2a9d6612a384d8d4520ba519cd5`** (2026-12-19 20:28:01 +0100; exact upstream tag **`b13531`**) |
| Upstream current `master` observed | `de66854b32405bd7a174e32a4b7f6782cc960ed9` (2026-12-22 03:00 -0800; 83 commits after target; not selected) |
| Distance current pin → target | 2,385 commits; 4,590 files changed (+934,025/-293,854); `src/*.cpp` 187→230; CUDA tree 282→347 files |
| RAMforge public `main` observed (read-only) | campaign start `332d02b196f94c996e73c2c4c5bd03382a42695e`; later N2-I convergence `3bc5cf361385c7cd9f10805fc19d38c722d24cb5` → closeout docs `20c2adba0a5e8fb7d3fce46c05fa776a781fd03c` |
| RAMforge consumed forgeCORE pin | `55166f98327187c45be245c7b734e90555ab2192` (13 patches / 29 files; patch 0014 absent) — unchanged |
| RAMforge N2-I convergence | issue #23 closed/Done `2026-12-22T13:11:09Z`; provider-contract readiness **GO** for N2-R bounded CPU (no provider change required); **NO-GO** for NemoChonk bounded CPU N3 now; mandatory gates M1–M6 |
| Read-only upstream scratch clone | `/tmp/opencode/llama-cpp-audit` (`--filter=blob:none`; reference only, not a repository edit) |
| N2.1 worktree | `/tmp/opencode/forgeCORE-n21-native-baseline-advancement`, branch `campaign/n21-native-baseline-advancement`, based on public `main` `3b9632a...`; docs-only diff |

## Bottom line

1. **Recommended target: exact commit `517de4be6...` / tag `b13531`.** It is
   the earliest coherent upstream revision containing NemoChonk
   architecture/loader/graph/hybrid memory (`80ca635`), built-in NemoChonk MTP
   completion (`3ea58b1`), model-class `create_memory` refactor and
   `get_memory_layers` (`b8cf501`), dedicated pre-tokenizer regex engine +
   initialization fix (`af0cdb0`/`76559a2`), NemoChonk recurrent rollback
   (`67c5ad3`), `tekken-num3` pre-type (`78feec0` lineage) and the TEKKEN/
   GPT4O Unicode case-splitting fix (`517de4be6`). It excludes the 20 later
   commits to `9a618ae` and 83 later commits to current `master`, including
   optional `--kv-offload-dir` (`20dfac565`) and MoE cache warmup. Target is an
   upstream build tag, not a release tag; exact SHA+tag is required in the
   manifest.
2. **All 14 patches fail direct `git apply --check` at target.** None has an
   upstream replacement for its forgeCORE-owned provider contract. Every
   patch needs **semantic re-authoring** (not mechanical merge) while
   preserving ownership intent/API/status/behavior; only obsolete `iqp.cpp`
   hunks (file deleted upstream) are retired, with replacement hooks validated
   on target stock/tiled/repack CPU paths. CPU core (0001–0008) should be
   adapted/validated first, then CUDA contracts (0009–0014; 0011+0014 together);
   no patch may be silently dropped.
3. **ABI drift is explicit and quantifiable.** `llama_context_params` grows
   160→176 bytes upstream (`defrag_thold` removed; `moe_cache_size` at 112 and
   `moe_cache_cpu_share` at 120 inserted after `type_v`; fields after shift
   +16; forge `paged_kv` appended after `ctx_other` → expected 184 bytes).
   `ggml_backend_dev_caps` grows 5→6 bytes (`fast_async_host_input` at offset
   5). Of 275 `forge-sys` bound functions, **195 present at target, 80 absent
   and all 80 patch-added**, zero upstream-used symbols removed, zero name
   collisions. Public `forge-core` API/contract versions can stay unchanged;
   `forge-sys` mirrors, build probe and layout tests must be updated and
   rebuilt.
4. **Provider semantic risk is concentrated in target rewrites:** model
   classes/`create_memory`; context `decode`/`process_ubatch`/scheduler/
   parent-child/`llama_process`; `llama_memory_i` transaction KV rewrite;
   guaranteed default-off `llama_moe_cache`/`sched_copy_experts` (throws when
   required without cache; conflict policy needed for `moe_cache_size>0` ×
   external experts/streaming); CPU tiled/repack/fusion hooks; and CUDA file
   split/buffer vtable/custom-functional internal ops/streams. Phased gates
   G0–G5 and a CPU/CUDA regression matrix define how a future authorized
   migration must prove target behavior.
5. **RAMforge coordination aligned without merging authorizations.** RAMforge
   N2-I convergence confirms the existing bounded CPU provider contract needs
   no change and its two open consumer gaps remain RAMforge-owned M5:
   effective padded context policy (target still pads `n_ctx` to 256) and
   finite-logit guard. N2.1 supplies the detailed M1 native migration plan
   and target proposal; M2–M4 measurements, M5 hardening, M6/N3 remain
   separate and not authorized. RAMforge pin stays `55166f98...`.
6. **N2.1 itself performed no build, test, migration, artifact access/load,
   tokenizer run, inference or hardware validation.** Only source/header/
   ancestry verification, patch `git apply --check`, C-offset probes against
   headers and documentation checks were run. **Manual validation: NOT
   TESTED.**

## Deliverables

| Document | Content |
|---|---|
| [`TARGET_SELECTION_AND_UPSTREAM_ANALYSIS.md`](TARGET_SELECTION_AND_UPSTREAM_ANALYSIS.md) | Verified current baselines, candidate commit ordering/ancestry, target rationale (`517de4be6`/`b13531`), exclusions, required vs optional upstream features and affected source anchors |
| [`PATCH_RECONCILIATION_MATRIX.md`](PATCH_RECONCILIATION_MATRIX.md) | Patch-by-patch matrix (0001–0014): intent/files, direct-apply result, target conflicts/anchors, retain/redesign/retire disposition, interaction notes and acceptance checklist |
| [`ABI_FORGE_SYS_AND_PROVIDER_COMPATIBILITY.md`](ABI_FORGE_SYS_AND_PROVIDER_COMPATIBILITY.md) | Separate native ABI / Rust API / provider semantic verdicts; symbol audit (275/195/80); exact C struct offsets/sizes; `forge-sys` build-probe/layout update list; behavior changes (`llama_moe_cache`, custom ops, `iqp.cpp`) and recommended policies |
| [`VALIDATION_AND_MIGRATION_GATES.md`](VALIDATION_AND_MIGRATION_GATES.md) | Proposed phased migration sequence (G0–G5) + post-migration RAMforge handoff (G6/M1–M6), CPU/CUDA build/regression matrix, high-risk target checks, evidence/rollback rules |
| [`RISKS_DECISIONS_AND_RAMFORGE_COORDINATION.md`](RISKS_DECISIONS_AND_RAMFORGE_COORDINATION.md) | Decisions D1–D9, risk register R1–R12, observed RAMforge/Pin/Project state, M1–M6 alignment, open questions and coordination performed |
| [`VALIDATION_AND_GIT_STATE.md`](VALIDATION_AND_GIT_STATE.md) | Evidence classes, exact commands/checks actually executed, raw log index, Git revision/state and preservation, limits and publication/coordination status |
| [`results/N21_FINAL_REPORT.md`](results/N21_FINAL_REPORT.md) | Final report summary with target proposal, reconciliation/ABI/gate summary, RAMforge implications and explicit non-claims |

Raw logs are under [`logs/`](logs/): target revision/ancestry/diffstat
(`n21_target_revision_checks.log`), per-patch apply checks
(`n21_patch_apply_check.log`), C ABI probes old/target
(`n21_c_abi_probe_old.log`, `n21_c_abi_probe_target.log`), symbol audit
(`n21_forge_sys_symbol_check.log`), baseline Git/pin/docs/coordination logs
and final docs/Git logs added at publication.

## Validation summary (N2.1 campaign-run)

- **No Cargo/native build or test was run** in N2.1 (docs/design-only; target
  patches are not implemented). Prior N2-I tests (183 passed/0 failed/16
  ignored; 14-patch `635cc40` baseline) are cited historical context only and
  are not N2.1 migration validation.
- **Executed checks:** target revision/tag/ancestry and diffstat against
  scratch upstream clone; per-patch `git apply --check` at target (14/14 fail
  direct apply, as expected); C header layout probes (old 160-byte context
  params/5-byte caps vs target 176/6); `forge-sys` symbol scan (275 declared =
  195 present + 80 patch-added absent; 0 missing from patches; 0 collisions);
  baseline/final documentation link checks and `git diff --check`; read-only
  RAMforge/Pin/Hub inspection. Full command/results details:
  [`VALIDATION_AND_GIT_STATE.md`](VALIDATION_AND_GIT_STATE.md).
- **Not performed:** target build or test, patch implementation/rebase,
  `forge-sys` update, ABI-adapted probe run, NemoChonk artifact access/load,
  context/tokenizer/decode/inference, CUDA/hardware validation, RAMforge
  edits, manual validation. **Manual validation: NOT TESTED.**

## Coordination and publication status

- forgeCORE issue #11 / Project #6 item `PVTI_lAHOBCifs84BwXpczhT4ISo` is the
  campaign record (fields set at start: In Progress, Repository Scope
  forgeCORE, Workstream Architecture, Priority High, Work Type Architecture,
  Owner forgeCORE, Roadmap Milestone
  `N2.1-NATIVE-BASELINE-ADVANCEMENT-DESIGN`).
- Evidence set is docs-only on branch `campaign/n21-native-baseline-advancement`
  above public `main` `3b9632a1cf17a68b6797ec4b9c84061d70d1ebce`. Publication is
  performed by fast-forward push from the isolated clone; **the exact final
  public commit SHA, issue #11 closeout comment URL, RAMforge #23
  coordination comment URL and Hub readback are recorded in the issue #11
  closeout comment and Project #6 README**, rather than inside this
  self-referential commit.
- No pin/manifest/patch/API/ABI/build/RAMforge change; RAMforge #23 closed
  state and NO-GO for N3 unaffected; no N3 authorization.
- **Manual validation remains NOT TESTED; no model/inference/hardware claim.**
