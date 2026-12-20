# N1 audit — validation evidence and Git state

**Campaign:** `N1-NATIVE-CONTRACT-METADATA-CAPABILITY-AUDIT` (forgeCORE-only audit,
2026-12-20).
**Manual validation:** **NOT TESTED**.
**No model loading, inference or hardware validation** was performed in this
audit. The audit is read-only with respect to implementation: no source, API, ABI,
version, native patch, pin or provider behavior was changed.

## 1. Evidence classes

| Class | What was done | Limits |
|---|---|---|
| **Source-level (`[SOURCE]`)** | Read-only inspection of forgeCORE source, pinned native source at `/var/tmp/forge-toolchain/stage0-audit-2026-12-20/src` (`v0.5.0` `7fe450e...` + 14 patches), native patches, and provider/ownership docs at public HEAD `e241cab`/code baseline `635cc40` | Source inspection proves code paths/contracts at these revisions, not runtime behavior on arbitrary models or hardware |
| **Automated test (`[TEST]`)** | Campaign-run focused CPU unit/contract tests listed below, using the clean 14-patch native CPU build; no model loading, no hardware execution | Existing tests cover supported formats/GGUF fixtures; no new tests were added (audit-only); MXFP4/Q5_0 from_dtype omission and layer-0 getter behavior are source-level findings, not newly executed tests |
| **Hardware-validated (`[NO-HW]`)** | **None in this audit.** No CUDA/RTX execution, no model load/inference, no manual validation | Existing RTX/real-model evidence from earlier campaigns is historical and not cited as N1 campaign validation |
| **Historical context** | Stage 0 audit (`docs/evidence/ASYNC_STAGE_0_PROVIDER_BASELINE_ADOPTION_2026-12-20/`) and prior provider tests cited for baseline/manifest/ABI context | Historical; not rerun here except where noted; N1 findings extend Stage 0 with metadata/tensor-geometry/memory-accounting coverage |

## 2. Campaign-run automated tests (`[TEST]`)

Environment: Linux x86_64; `FORGE_LLAMA_DIR=/var/tmp/forge-toolchain/stage0-audit-2026-12-20`,
`FORGE_LLAMA_BUILD_DIR=build`, clean 14-patch native CPU build, rustc/cargo 1.100.1;
no model environment variables set; no model files opened.

| Command (filter) | Result | Log |
|---|---|---|
| `cargo test -p forge-core --lib quant::tests --locked` | **36 passed, 0 failed** | `logs/n1_quant_unit.log` |
| `cargo test -p forge-core --lib dtype::tests --locked` | **2 passed, 0 failed** | `logs/n1_dtype_unit.log` |
| `cargo test -p forge-core --lib gguf::tests --locked` | **12 passed, 0 failed** | `logs/n1_gguf_unit.log` |
| `cargo test -p forge-core --test quant_contract --locked` | **5 passed, 0 failed** (tests `reference::quant` frozen oracle) | `logs/n1_quant_contract.log` |
| `cargo test -p forge-core --test gguf_structural_fixtures --locked` | **5 passed, 0 failed** (in-memory/fixture structural inspection, no model load) | `logs/n1_gguf_structural.log` |
| **Total** | **60 passed, 0 failed, 0 ignored** | — |

These tests establish automated evidence for existing supported geometry/GGUF
inspection behavior. They do **not** establish MXFP4 support (which is absent),
Q5_0 `from_dtype` support (which is absent), NemoChonk execution, or hardware
behavior.

## 3. Source-level findings not covered by executed tests

The following are `[SOURCE]` findings from exact code lines (details in
[`TENSOR_FORMAT_GEOMETRY_AUDIT.md`](TENSOR_FORMAT_GEOMETRY_AUDIT.md),
[`METADATA_AND_EXPERT_LAYOUT_AUDIT.md`](METADATA_AND_EXPERT_LAYOUT_AUDIT.md),
[`MEMORY_ACCOUNTING_AND_ADMISSION_AUDIT.md`](MEMORY_ACCOUNTING_AND_ADMISSION_AUDIT.md)):

1. `DType`/`forge-sys`/`QuantFormat`/`gguf::inspect` do not map MXFP4 (native id
   39, 32 values/17 bytes); `gguf::inspect` fails on an MXFP4-containing GGUF.
2. `QuantFormat::from_dtype` omits `DType::Q5_0` despite `QuantFormat::Q5_0`
   variant/32-22 geometry; `gguf::inspect` rejects Q5_0.
3. `Model::n_head()`/`n_head_kv()`/`expert_info().n_expert_used` use native
   default layer 0; no per-layer array/hybrid/SSM/indexer metadata API.
4. `Model::expert_tensors`/native routed layout convention is `ne[2] == n_expert`,
   `ne[3] == 1`, `slice_bytes = nb[2]`; requires loaded native model; no
   metadata-only expert-axis helper; native loader has no `nemochonk` support.
5. `Model::size_bytes` is a native tensor byte sum; `tensor_storage`/layer plan
   expose payload bytes/buffer grouping; `memory_breakdown` is buffer-type grouped
   snapshot (not process-wide; do not sum blindly); `state_size` is serialization
   only; CPU virtual device memory is a creation-time `sysconf` snapshot; CUDA
   `device_memory` refreshes via `cuMemGetInfo`; runtime stats cover provider
   runtime only.
6. Native pinned tree has MXFP4 ggml type/block geometry and CPU/CUDA source
   references, but zero `nemochonk` architecture references and no safe provider
   MXFP4 execution path.

## 4. Documentation validation

- `sh scripts/check-docs.sh`: initial baseline **522 relative links in 93 files, 0
  missing** (`logs/docs_links_initial.log`); final pass after adding this evidence
  set and the central index row: **544 relative links in 102 files, 0 missing**
  (`logs/docs_links.log`).
- `git diff --check`: clean (no whitespace errors) at commit time.
- Diff scope: only `docs/` paths changed; no `crates/`, `patches/`, `scripts/`,
  `Cargo.toml`/`Cargo.lock`, build config, tests/fixtures or native source
  changes. `logs/validation_diff_scope.log` records the changed path list.

## 5. Exact Git state and preservation

| Item | State |
|---|---|
| Campaign worktree | `/tmp/opencode/forgeCORE-n1-native-contract-audit` |
| Campaign branch | `campaign/n1-native-contract-metadata-capability-audit` |
| Base commit at campaign start | `e241cabadf88e10c20b265c0fd4bb6600bfc4b4c` (public `main`; code/contract baseline `635cc40de1f7661694439f9933b3e6122aa7c35c`; `635cc40..e241cab` docs-only) |
| Remote `main` observed at start | `e241cabadf88e10c20b265c0fd4bb6600bfc4b4c` |
| Campaign changes | docs-only audit evidence + minimal `docs/README.md` index row; coherent docs-only commit fast-forward from `e241cab`; exact final HEAD recorded in Hub/issue #8 final comment/readback |
| Implementation unchanged | No source/API/ABI/version/native patch/pin/provider behavior change; no `crates/`, `patches/`, `scripts/`, `Cargo.*` diff; no native rebuild/modification |
| Original local forgeCORE `main` | `33765e3244c8e33b4dc66cebc79a583768666c19` with pre-existing dirty `docs/roadmap/R13_R17_NATIVE_EXECUTION_ROADMAP.md` preserved; untouched |
| Prior worktrees/branches | All preserved: `/tmp/opencode/forgeCORE-async-pipeline-design` (`ed24ac2`), `forgeCORE-engineering-stabilization` (`635cc40`), `forgeCORE-night-cuda-demand-streaming` (`55166f9`), `forgeCORE-night-dynamic-expert` (`98dfd56`), `forgeCORE-real-moe-cuda-validation` (`6bf5e93`), `forgeCORE-r15-prep` (`c114752`), `forgeCORE-stage0-provider-adoption` (`e241cab`) |
| Native toolchain trees | Existing `/var/tmp/forge-toolchain/native-r1211` and isolated Stage 0 audit tree `/var/tmp/forge-toolchain/stage0-audit-2026-12-20` inspected read-only for source/tests; no native patch/pin change; no authoritative tree overwritten |
| RAMforge | No files/issues/Project fields/implementation modified by this audit; read-only review of public `main` `0b9f38f...`, issues #18/#19 and N0 docs; RAMforge pin `55166f9` unchanged; RAMforge N1 implementation remains RAMforge-owned |
| Model access | No model files opened/loaded/converted/copied/downloaded; NemoChonk path not accessed; no inference or manual validation performed |

## 6. Hub and coordination synchronization

- forgeCORE tracking issue #8:
  https://github.com/NeonMC23/forgeCORE/issues/8, Project item
  `PVTI_lAHOBCifs84BwXpczhTQlw4`.
- RAMforge coordination issue #19 acknowledged with factual answers to Q1–Q4
  (no RAMforge implementation/repository change); shared N1 campaign item
  `PVTI_lAHOBCifs84BwXpczhTQmEs` and RAMforge items remain owned by their
  respective conversations.
- Hub README updated with N1 audit status, findings, links and relationship to
  RAMforge N1; final readback recorded in issue #8 final report/closeout.
- N1 audit is distinct from Stage 0 provider-baseline adoption (complete, adoption
  not complete) and does not authorize N2 native implementation, pin adoption,
  async contract/pipeline work or model loading.

## 7. Conclusion of validation

- Source-level audit is complete and exact paths/revisions are documented.
- Campaign-run automated tests (60 passed) support existing supported
  geometry/GGUF inspection paths; no failures observed.
- No hardware validation, model loading/inference or manual validation was
  performed; manual validation remains **NOT TESTED**.
- Implementation remained unchanged; all pre-existing worktrees/branches/dirty
  files were preserved.
