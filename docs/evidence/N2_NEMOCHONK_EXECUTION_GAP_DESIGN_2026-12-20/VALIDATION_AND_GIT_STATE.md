# N2 — validation evidence, Git state and publication status

**Campaign:** `N2-NEMOCHONK-EXECUTION-GAP-ANALYSIS-DESIGN` (forgeCORE-only
investigation/design, 2026-12-20).
**Manual validation:** **NOT TESTED**.
**No model artifact access, model loading, inference or hardware validation**
was performed in this campaign. No source/API/ABI/version/native patch/pin/
provider behavior was changed.

## 1. Evidence classes

| Class | What was done | Limits |
|---|---|---|
| **Source-level pinned (`[SOURCE-PIN]`)** | Read-only inspection of forgeCORE public source and pinned native tree `/var/tmp/forge-toolchain/stage0-audit-2026-12-20/src` (`v0.5.0` `7fe450e...` + 14 patches / 29 files), native patches and docs | Source proves code paths at these revisions, not runtime behavior on arbitrary models/hardware |
| **Source-level upstream (`[SOURCE-UPSTREAM]`)** | Read-only GitHub API/raw inspection of llama.cpp `master` `9a618ae...` and commits `80ca635...`, `3ea58b1...`, `b8cf501...`, `78feec0...`; no upstream checkout, build or test | Upstream is not adopted; not built/tested here; moving target |
| **Upstream PR evidence (`[UPSTREAM-PR]`)** | Read PR #35028/#35052 body test claims and commit metadata via GitHub API | External upstream claims; not reproduced; not local artifact/RTX 3050 validation |
| **RAMforge inputs (`[RAMFORGE-N0/N1]`)** | Read RAMforge N0/N1 published reports and N2 handoff issue #21 at public `main` `8d80a9b...` | Not re-measured by forgeCORE N2; no artifact access; RAMforge-owned |
| **Automated tests (`[TEST]`)** | Campaign-run focused non-model CPU unit/contract tests listed below using clean 14-patch native CPU build | Existing supported formats/GGUF fixtures only; no new tests added; no MXFP4/NemoChonk execution tests |
| **Hardware validation (`[NO-HW]`)** | **None in this campaign.** No CUDA/RTX build/test, no model load/inference, no manual validation | Prior RTX/real-model evidence is historical and not presented as N2 execution |
| **Historical context** | Stage 0/N1/async docs cited for baseline/readiness/async findings | Historical; not rerun except where listed below |

## 2. Campaign-run automated validation (`[TEST]`)

Environment: Linux x86_64; `FORGE_LLAMA_DIR=/var/tmp/forge-toolchain/stage0-audit-2026-12-20`,
`FORGE_LLAMA_BUILD_DIR=build`, clean 14-patch native CPU build,
`CARGO_TARGET_DIR=/var/tmp/forge-toolchain/stage0-audit-2026-12-20/target-cpu`;
no model environment variables set; no model files opened.

| Command | Result | Log |
|---|---|---|
| `sh scripts/verify-native-pin.sh` | `native-patches: verified 14 patches apply cleanly to v0.5.0 7fe450e... and reproduce 29 changed files`; `native pin verified: v0.5.0 7fe450e...; patch series matches manifest` | `logs/n2_verify_native_pin.log` |
| `cargo test -p forge-core --lib quant::tests --locked` | **36 passed, 0 failed** | `logs/n2_quant_unit.log` |
| `cargo test -p forge-core --lib dtype::tests --locked` | **2 passed, 0 failed** | `logs/n2_dtype_unit.log` |
| `cargo test -p forge-core --lib gguf::tests --locked` | **12 passed, 0 failed** | `logs/n2_gguf_unit.log` |
| `cargo test -p forge-core --test quant_contract --locked` | **5 passed, 0 failed** (frozen reference oracle) | `logs/n2_quant_contract.log` |
| `cargo test -p forge-core --test gguf_structural_fixtures --locked` | **5 passed, 0 failed** (structural fixtures, no model load) | `logs/n2_gguf_structural.log` |
| **Total** | **60 passed, 0 failed, 0 ignored** | — |
| `sh scripts/check-docs.sh` (baseline before N2 docs) | `544 relative links in 102 files, 0 missing` | `logs/n2_docs_links_baseline.log` |
| `sh scripts/check-docs.sh` (final after N2 docs/index) | `563 relative links in 113 files, 0 missing` | `logs/n2_docs_links.log` |
| `git diff --check` | clean at commit time | `logs/n2_git_diff_check.log` |
| Diff scope | docs-only (`docs/` paths) | `logs/n2_diff_scope.log` |

These tests establish automated evidence for existing supported
geometry/GGUF/expert-adjacent contracts only. They do **not** establish MXFP4
support, NemoChonk architecture/tokenizer/execution, upstream candidate
compatibility, CUDA behavior or hardware validation.

## 3. Source-level findings not covered by executed tests

1. Pinned native tree has zero `nemochonk` refs; `llama_model_create` rejects
   `nemochonk`; `tokenizer.ggml.pre=tekken-num3` is rejected; no NemoChonk
   tensor/hparams/graph/hybrid-memory wiring.
2. Upstream llama.cpp master implements `nemochonk` (`80ca635...`, `3ea58b1...`,
   `b8cf501...`) and `tekken-num3` (`78feec0...`, present since v0.9.0);
   `v0.5.0` pin predates both; `v1.2.0` predates NemoChonk. Upstream PR
   #35028/#35052 report real Nano/Flash tests (Metal/CUDA) but are external
   evidence only.
3. forgeCORE `DType`/`forge-sys`/`QuantFormat`/`gguf::inspect` reject MXFP4;
   `QuantFormat::from_dtype` omits Q5_0; CUDA external expert dtype validation
   excludes MXFP4; provider has no per-layer hybrid state API; memory facts are
   snapshots not admission policy.
4. `general.file_type=38` is `LLAMA_FTYPE_MOSTLY_MXFP4_MOE` (known at pin), not
   an unknown file type; actual MXFP4 tensor id 39 drives kernels.
5. Expert layout `ne[2]==n_expert`, `ne[3]==1`, `slice_bytes=nb[2]` matches
   NemoChonk routed tensors; upstream `build_moe_ffn` emits
   `ffn_moe_topk`/`ffn_moe_out`; no NemoChonk load/observer test was run.
6. Async contract/pipeline/overlap remain design-only/NO-GO; Stage 0
   `FC-ASYNC-F01..F10` and `B1`/`B2`/`B3` remain open/excluded; no async
   implementation in N2.

## 4. Documentation validation

- Baseline before N2 docs: **544 relative links in 102 files, 0 missing**
  (`logs/n2_docs_links_baseline.log`).
- Final after adding N2 evidence set and `docs/README.md` index row: **563
  relative links in 113 files, 0 missing** (`logs/n2_docs_links.log`).
- `git diff --check`: clean; diff scope only `docs/` paths (`logs/n2_diff_scope.log`).

## 5. Exact Git state and preservation

| Item | State |
|---|---|
| Campaign worktree | `/tmp/opencode/forgeCORE-n2-nemochonk-execution-gap-design` |
| Campaign branch | `campaign/n2-nemochonk-execution-gap-design` |
| Base commit at campaign start | `0f254cb6f3dcf61e9781e78e48ed8bf220533bee` (public `main`; code/contract baseline `635cc40de1f7661694439f9933b3e6122aa7c35c`; `635cc40..0f254cb` docs-only) |
| Remote `main` observed at start | `0f254cb6f3dcf61e9781e78e48ed8bf220533bee` (verified unchanged before publication) |
| Campaign changes | docs-only N2 evidence/design set + minimal `docs/README.md` index row; docs-only commit fast-forward from `0f254cb`; exact final public HEAD recorded in issue #9 final comment/Hub readback |
| Implementation unchanged | No source/API/ABI/version/native patch/pin/provider behavior change; no `crates/`, `patches/`, `scripts/`, `Cargo.*` diff; no native rebuild/modification |
| Original local forgeCORE `main` | `33765e3244c8e33b4dc66cebc79a583768666c19` with pre-existing dirty `docs/roadmap/R13_R17_NATIVE_EXECUTION_ROADMAP.md` preserved; untouched |
| Prior worktrees/branches | Preserved: `/tmp/opencode/forgeCORE-async-pipeline-design` (`ed24ac2`), `forgeCORE-engineering-stabilization` (`635cc40`), `forgeCORE-night-cuda-demand-streaming` (`55166f9`), `forgeCORE-night-dynamic-expert` (`98dfd56`), `forgeCORE-real-moe-cuda-validation` (`6bf5e93`), `forgeCORE-r15-prep` (`c114752`), `forgeCORE-stage0-provider-adoption` (`e241cab`), `forgeCORE-n1-native-contract-audit` (`0f254cb`) |
| Native toolchain trees | Existing `/var/tmp/forge-toolchain/native-r1211` and isolated Stage 0 audit tree `/var/tmp/forge-toolchain/stage0-audit-2026-12-20` inspected read-only for source/tests; no native patch/pin change; no authoritative tree overwritten |
| Upstream comparison | Read-only GitHub API/raw reads; no upstream checkout/clone/build/test; no upstream file modified; candidate commits/SHAs recorded in docs |
| RAMforge | No files/repository/implementation/pin/Project-field change by forgeCORE N2; read-only review of public `main` `8d80a9b...`, N0/N1 docs, issues #20/#21; coordination comment on #21 only; RAMforge pin `55166f9` unchanged |
| Model access | No model files opened/loaded/converted/copied/downloaded; NemoChonk artifact path not accessed; no inference or manual validation performed |

## 6. Hub and coordination synchronization

- forgeCORE tracking issue #9:
  https://github.com/NeonMC23/forgeCORE/issues/9, Project item
  `PVTI_lAHOBCifs84BwXpczhTRSYA` (fields set: In Progress, forgeCORE, MoE, High,
  Architecture, Owner forgeCORE, Roadmap Milestone
  `N2-NEMOCHONK-EXECUTION-GAP-ANALYSIS-DESIGN`).
- RAMforge N2 tracking #20, shared campaign parent
  `PVTI_lAHOBCifs84BwXpczhTRQkQ`, provider handoff #21 (answers posted as
  coordination comment; no RAMforge implementation/repository/pin change).
- Hub README updated with N2 result, upstream finding and links; final readback
  recorded in issue #9 final report/Hub readback.
- N2 is distinct from Stage 0 provider-baseline adoption (complete, adoption not
  complete), N1 audit (complete), and any future native pin-adoption, provider
  P1, async contract or N3 model-inference authorization (none granted).

## 7. Publication status

- Evidence set is docs-only and prepared for fast-forward publication from
  public `main` `0f254cb6f3dcf61e9781e78e48ed8bf220533bee` via HTTPS credential
  helper; no force push. Exact final public commit SHA, issue #9 closeout,
  Project #6 field readback, RAMforge #21 comment URL and Hub readback are
  recorded in the issue #9 final report comment and Hub readback.
- Manual validation remains **NOT TESTED**; no hardware/model validation claim.
