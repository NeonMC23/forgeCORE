# N2.1 — validation evidence, exact Git state and publication status

**Campaign:** `N2.1-NATIVE-BASELINE-ADVANCEMENT-DESIGN` (forgeCORE-only
read-only investigation/design/docs/coordination; issue
[`#11`](https://github.com/NeonMC23/forgeCORE/issues/11), Project #6 item
`PVTI_lAHOBCifs84BwXpczhT4ISo`). **Date:** 2026-12-22. **Manual validation:**
**NOT TESTED**.

---

## 1. Evidence classes and limitations

| Class | What was actually done in N2.1 | Limit |
|---|---|---|
| `[ANALYSIS]` | Fresh read-only review of upstream target `517de4be6` headers/source/commit history in `/tmp/opencode/llama-cpp-audit`; exact ancestry/date/diffstat/line-anchor checks; full 14-patch semantic conflict audit | Source inspection only; no target build or runtime test; line numbers are target-specific and ephemeral |
| `[PATCH-CHECK]` | `git apply --check` for each of the 14 current patch files against clean checkout of target `517de4be6` | Proves direct application failure/hunks, not adapted-patch validity |
| `[ABI-PROBE]` | Compiled and ran small C programs with local `cc` against actual `v0.5.0` and target `517de4be6` headers to print `sizeof`/`offsetof` for relevant public structs | Header layout only; no compiled llama/ggml library; x86_64 host only |
| `[SYMBOL-AUDIT]` | Extracted 275 `extern "C"` function names from `crates/forge-sys/src/lib.rs` and checked presence in target public headers and current patch files | Declared functions only; not linked symbols; runtime resolution not tested |
| `[GIT/DOCS]` | Public/remote revision checks, worktree creation/status, baseline/final documentation link checks, `git diff --check` | Docs/coordination only |
| `[RAMFORGE-READONLY]` | Read-only `git log`/`Cargo.toml`/`Cargo.lock`/issue/doc inspection of RAMforge convergence state | No RAMforge files edited or built; local dirty worktree preserved untouched |

**Not executed / not claimed:**

- No `setup-native.sh`/`setup-native-cuda.sh`, CMake/compile of target, no
  `cargo check`/`clippy`/`test`/`doc` of the migrated native tree, no
  `verify-native-pin.sh` run for a migrated manifest (current manifest stays
  at `v0.5.0`; no migration performed).
- No adapted patch generation/application, no `forge-sys` edits/probe run with
  target headers (probe outputs above are standalone C probes, not the
  build-script probe), no symbol linkage test.
- No NemoChonk artifact access/download/load, no context creation, tokenizer
  execution, decode/inference, CUDA/GPU/hardware validation.
- No RAMforge code/test execution or edits; no N3 authorization.
- **Manual validation: NOT TESTED.**

Prior published N2-I evidence (183 passed/0 failed/16 ignored on a clean
14-patch CPU build at `635cc40`; tiny-fixture no-decode probes; docs link
check 590 links/120 files) is **historical context only**, not N2.1 execution
evidence. N2.1 adds no new native test result.

---

## 2. Executed checks and raw logs

| Check / command | Result | Log |
|---|---|---|
| `git ls-remote origin refs/heads/main` + `git rev-parse HEAD` baseline | public/worktree `main` = `3b9632a1cf17a68b6797ec4b9c84061d70d1ebce`; branch `campaign/n21-native-baseline-advancement`; clean baseline | [`logs/n21_git_baseline.log`](logs/n21_git_baseline.log) |
| `git describe --tags --exact-match 517de4be6`; commit metadata/ancestry; counts; `git diff --shortstat`; file counts | target `517de4be6d22b2a9d6612a384d8d4520ba519cd5` = tag `b13531`; 2,385 commits from `v0.5.0`; 4,590 files changed (+934,025/-293,854); `src` cpp 187→230; CUDA files 282→347; master `de66854...` 83 commits later; only `20dfac565` touches `nemochonk.cpp` after target | [`logs/n21_target_revision_checks.log`](logs/n21_target_revision_checks.log), [`logs/n21_target_diffstat.log`](logs/n21_target_diffstat.log) |
| `git apply --check` for `patches/0001...0014` at clean target | **14/14 fail** direct apply (missing `iqp.cpp`, moved headers/context/model/kv/cuda implementation anchors); expected — migration needs semantic re-authoring | [`logs/n21_patch_apply_check.log`](logs/n21_patch_apply_check.log) |
| C compile/run layout probe against `v0.5.0` headers | `llama_context_params` size 160 (field offsets listed); `ggml_backend_dev_caps` size 5; `ggml_backend_dev_props` size 56 (caps offset 48) | [`logs/n21_c_abi_probe_old.log`](logs/n21_c_abi_probe_old.log) |
| C compile/run layout probe against target `517de4be6` headers | `llama_context_params` size 176 (`moe_cache_size=112`, `moe_cache_cpu_share=120`, `abort_callback=128`, `ctx_other=168`); caps size 6 (`fast_async_host_input=5`); props size 56; `llama_model_params` 80; batch 56; token data 12; sampler chain params 1; `ggml_tensor` 336 | [`logs/n21_c_abi_probe_target.log`](logs/n21_c_abi_probe_target.log) |
| `forge-sys` symbol audit against target public headers/patches | 275 declared extern functions: 195 present at target; 80 absent, all 80 mentioned in forgeCORE patches, 0 missing from patches; 0 upstream-used symbols removed; 0 collisions for key patch-added API terms | [`logs/n21_forge_sys_symbol_check.log`](logs/n21_forge_sys_symbol_check.log) |
| `sh scripts/check-docs.sh` baseline | 590 relative links in 120 files, 0 missing | [`logs/n21_docs_links_baseline.log`](logs/n21_docs_links_baseline.log) |
| `sh scripts/check-docs.sh` after adding N2.1 evidence | 626 relative links in 128 files, 0 missing | [`logs/n21_docs_links_final.log`](logs/n21_docs_links_final.log) |
| `git diff --check` on staged/working docs | clean (no whitespace errors; see final Git log) | [`logs/n21_git_final.log`](logs/n21_git_final.log) |
| Active pin-reference surface scan (`grep` for current pin/version) | 155 files mention current pin/version strings across active source/scripts/docs + historical evidence snapshots; authorized migration must update active build/verification files, not rewrite historical evidence snapshots | [`logs/n21_pin_reference_files.log`](logs/n21_pin_reference_files.log) |
| RAMforge read-only observation | public main observed `20c2adba...`; consumed pin `55166f98327187c45be245c7b734e90555ab2192`; issues #22/#21/#23 closed; local `main` has pre-existing uncommitted modified files preserved untouched (7 paths observed; see log) | [`logs/n21_ramforge_observation.log`](logs/n21_ramforge_observation.log) |

Coordination snapshot at campaign start: [`logs/n21_coordination_start.log`](logs/n21_coordination_start.log).

### 2.1 What these results mean (and do not mean)

- The target contains the required NemoChonk/vocab/memory source features and
  exact tag identity — **source-level existence only**; target buildability
  and behavior are untested.
- Direct-apply failure of all 14 patches is a confirmed baseline fact, not a
  judgment that patches are unnecessary; intent compatibility is analyzed in
  the matrix.
- C offsets/sizes confirm the ABI update requirement; they do not validate an
  adapted `forge-sys` build.
- 195/80 symbol result confirms no upstream-removed used symbol break and
  identifies the 80 patch-added declarations that adapted patches must
  preserve; it does not prove linkage.
- Docs checks confirm this evidence set is internally linked; they do not
  validate claims.

---

## 3. Exact Git state and preservation

### 3.1 forgeCORE

| Item | Value |
|---|---|
| Public `main` at campaign start (verified via `git ls-remote`) | `3b9632a1cf17a68b6797ec4b9c84061d70d1ebce` |
| Campaign worktree | `/tmp/opencode/forgeCORE-n21-native-baseline-advancement` (isolated clone of `https://github.com/NeonMC23/forgeCORE.git`) |
| Branch | `campaign/n21-native-baseline-advancement` |
| Baseline HEAD | `3b9632a1cf17a68b6797ec4b9c84061d70d1ebce` |
| Code/contract baseline (unchanged) | `635cc40de1f7661694439f9933b3e6122aa7c35c` |
| Changes made | Docs-only under `docs/evidence/N21_NATIVE_BASELINE_ADVANCEMENT_2026-12-22/` plus `docs/README.md` index row (no source/API/ABI/version/pin/patch/manifest/build/RAMforge change) |
| Previous N2-I worktree | `/tmp/opencode/forgeCORE-n2i-provider-readiness` at `3b9632a...` clean, preserved untouched |
| Other worktrees/clones under `/tmp/opencode/forgeCORE-*` | preserved untouched (no edits) |
| Native pin/patch manifest | `v0.5.0` `7fe450e...` + 14 patches / 29 files, unchanged hashes/files |
| Publication | Docs-only fast-forward push to public `main` from this isolated clone; exact final public commit SHA is recorded in the issue #11 closeout comment and Project #6 README |

### 3.2 RAMforge (read-only; not modified)

| Item | Value |
|---|---|
| Public/local observed `main` | public docs at closeout observed `20c2adb...` (N2-I convergence closeout); earlier `3bc5cf3...` then `20c2adb...`; campaign start `332d02b...` |
| forgeCORE dependency pin | `55166f98327187c45be245c7b734e90555ab2192` in `Cargo.toml` / `Cargo.lock` (13 patches / 29 files, patch 0014 absent) — unchanged |
| Local worktree state | Pre-existing uncommitted modifications observed read-only and left untouched (7 modified files observed: `bounded_cpu.rs`, `inference_service.rs`, `lib.rs`, `runtime_intel/continuous.rs`, `sampling.rs`, `speculative.rs`, `tests/bounded_cpu_foundations.rs`; live count/list may change; exact observation in log); not part of or validated by N2.1, no claim about their content/status |
| RAMforge issues | #22 closed `2026-12-22T12:34:21Z`; #21 closed `2026-12-22T13:09:04Z`; #23 closed `2026-12-22T13:11:09Z` — not edited by N2.1 |
| N2-I convergence decision | provider-contract readiness **GO** for N2-R bounded CPU (no provider change required); **NO-GO** for NemoChonk bounded CPU N3 now; M1–M6 mandatory gates; X1/X2 RAMforge-owned M5 |

### 3.3 Upstream scratch clone (reference only)

- `/tmp/opencode/llama-cpp-audit`: isolated scratch clone of
  `https://github.com/ggml-org/llama.cpp.git` (`--filter=blob:none`),
  detached/checked-out at `517de4be6...`; `origin/master` observed
  `de66854b...`. Not a project repository; no upstream branch/repo edits;
  additional scratch headers extracted under `/tmp/opencode/n21_inc_*`.
- No `llama.cpp`, `ggml`, `RAMforge`, Studio or other repository file was
  modified.

---

## 4. Coordination and publication status

- **Tracking:** forgeCORE issue
  [`#11`](https://github.com/NeonMC23/forgeCORE/issues/11), Project #6 item
  `PVTI_lAHOBCifs84BwXpczhT4ISo`, fields at creation set In Progress,
  Repository Scope `forgeCORE`, Workstream `Architecture`, Priority `High`,
  Work Type `Architecture`, Owner `forgeCORE`, Roadmap Milestone
  `N2.1-NATIVE-BASELINE-ADVANCEMENT-DESIGN`. Closeout records Done transition
  and field preservation in issue #11 and Project #6 README.
- **RAMforge coordination:** read-only inspection only; after publication a
  factual N2.1 handoff comment is posted to RAMforge #23 (N2-I convergence
  issue) with the target proposal/evidence link and explicit non-authorization
  /no-pin-change/N3-NO-GO notes. No RAMforge issue is created or edited beyond
  that comment; no RAMforge source/pin change.
- **Hub:** Project #6 README updated via GraphQL with N2.1 completion and
  read back; exact readback/comment URLs and final commit SHA are recorded in
  issue #11 closeout comment and Hub readback (not self-referential inside the
  pre-publication evidence commit).
- **Publication:** this evidence set is committed docs-only in the isolated
  campaign clone and pushed by fast-forward to public `main`; no force push,
  no history rewrite, exact resulting public `main` SHA confirmed by
  `git ls-remote` after push and recorded in closeout comment/Hub.
- **No migration or execution claim:** activation of G0–G5 requires separate
  authorization; RAMforge M1–M6 and N3 remain not started/not authorized;
  manual validation remains **NOT TESTED**.
