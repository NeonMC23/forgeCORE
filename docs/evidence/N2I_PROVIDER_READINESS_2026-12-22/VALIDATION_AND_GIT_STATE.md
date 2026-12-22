# N2-I — validation evidence, Git state and publication status

**Campaign:** `N2-I-PROVIDER-READINESS` (forgeCORE-only investigation/design/
coordination, 2026-12-22).
**Manual validation:** **NOT TESTED**.
**No NemoChonk artifact access, model loading, inference, CUDA/hardware
validation, provider implementation, API/ABI/version change, native patch/pin
change or native baseline advancement was performed.** No RAMforge repository
files were modified; its pre-existing dirty worktree was read only.

## 1. Evidence classes

| Class | What was done | Limits |
|---|---|---|
| `[SRC-FC]` | Read-only inspection of forgeCORE `main` `2670523...` (code baseline `635cc40...`), plus Git source comparison with RAMforge pin `55166f9...` and RAMforge public N2 docs/WIP read-only | Source proof at these revisions; not runtime execution on NemoChonk/real target |
| `[SRC-NATIVE]` | Read-only inspection of native audit tree `/var/tmp/forge-toolchain/stage0-audit-2026-12-20/src` (`v0.5.0` `7fe450e...` + 14 patches/29 files), patch files `0001..0014`, provider bridge sources | Native behavior at pinned revision only; a future NemoChonk-capable pin/rebased patch series is unaudited and unbuilt |
| `[RAMFORGE-22]` | Read RAMforge issue #22 mission/scope/planned work and coordination comment | Requirements/client context only; no RAMforge implementation by forgeCORE; issue still open at checks |
| `[RAMFORGE-N2]` | Read RAMforge N2 published report at public `main` `c814d4f...` | Historical design input; N2 did not authorize provider/native changes |
| `[CONSUMER-WIP]` | Read-only observation of RAMforge local uncommitted N2-R files at `2026-12-22T12:33:07Z` (HEAD `c814d4f`, dirty; bounded_cpu, inference_service, runtime_plan, tests, draft N2-R report) | **Not published/authoritative**; may change; used only to identify concrete consumer expectations/questions and explicitly marked |
| `[TEST]` | Campaign-run focused CPU tests on clean 14-patch native CPU build | Only committed tiny fixtures/existing supported CPU surfaces; no new provider tests added; 16 ignored tests not executed |
| `[PROBE]` | Out-of-tree temp Cargo probe `/tmp/opencode/n2i_probe` with path dependency on this worktree; loaded committed tiny fixtures and opened a context; **no decode/inference**; no repo file created/modified | Fixture-only observations; not a committed test, not real-model/NemoChonk evidence; probe crate outside repo |
| `[HISTORICAL]` | Prior N1/N2/Stage 0 docs and test/evidence logs cited for established findings | Not re-run except where listed in §2 |
| `[NO-HW]` | No NemoChonk model load/inference, no CUDA/RTX execution, no manual validation | Manual validation remains **NOT TESTED** |

## 2. Campaign-run automated validation (`[TEST]`)

Environment:

- Linux x86_64; clean 14-patch native CPU build at
  `FORGE_LLAMA_DIR=/var/tmp/forge-toolchain/stage0-audit-2026-12-20`,
  `FORGE_LLAMA_BUILD_DIR=build`,
  `CARGO_TARGET_DIR=/var/tmp/forge-toolchain/stage0-audit-2026-12-20/target-cpu`,
  `LD_LIBRARY_PATH` includes `$FORGE_LLAMA_DIR/build/bin` and toolchain root
  `usr/lib`, `PATH` includes `/var/tmp/forge-toolchain/cargo/bin`.
- All model override variables unset (`FORGE_TEST_MODEL`,
  `FORGE_PREFETCH_MODEL`, `FORGE_ANON_MODEL`, `FORGE_PAGED_KV_MODEL`,
  `FORGE_PAGED_KV_NATIVE_MODEL`, `FORGE_GPTNEOX_MODEL`); no NemoChonk/real
  model path used by tests or probe.
- Worktree `/tmp/opencode/forgeCORE-n2i-provider-readiness`, branch
  `campaign/n2i-provider-readiness`, base `2670523...` (code baseline
  `635cc40...`).

| Suite / command | Result | Log |
|---|---|---|
| `sh scripts/verify-native-pin.sh` with explicit `FORGE_LLAMA_DIR` | `native-patches: verified 14 patches apply cleanly to v0.5.0 7fe450e... and reproduce 29 changed files`; `native pin verified: v0.5.0 7fe450e...; patch series matches manifest` | `logs/n2i_verify_native_pin.log` |
| `python3 scripts/native_patches.py verify-series /var/tmp/forge-toolchain/stage0-audit-2026-12-20/src` | verified 14 patches / 29 files cleanly | (console; same result recorded in verify log) |
| `python3 scripts/native_patches.py hash-check` | `native-patches: 14 patch hashes verified` | (console) |
| `cargo test -p forge-core --test residency_contract` | **4 passed, 0 failed** | `logs/n2i_residency_contract.log` |
| `cargo test -p forge-core --test mapping_ranges` | **4 passed, 0 failed, 2 ignored** | `logs/n2i_mapping_ranges.log` |
| `cargo test -p forge-core --test mapping_release` | **1 passed, 0 failed** | `logs/n2i_mapping_release.log` |
| `cargo test -p forge-core --test cpu_decode` | **9 passed, 0 failed** | `logs/n2i_cpu_decode.log` |
| `cargo test -p forge-core --test context_batch` | **30 passed, 0 failed, 1 ignored** | `logs/n2i_context_batch.log` |
| `cargo test -p forge-core --test kv_state` | **43 passed, 0 failed, 1 ignored** | `logs/n2i_kv_state.log` |
| `cargo test -p forge-core --test gpu_foundation` | **4 passed, 0 failed** | `logs/n2i_gpu_foundation.log` |
| `cargo test -p forge-core --test native_streaming_cpu_contract` | **2 passed, 0 failed** | `logs/n2i_native_streaming_cpu_contract.log` |
| `cargo test -p forge-core --test streaming_execution` | **12 passed, 0 failed** | `logs/n2i_streaming_execution.log` |
| `cargo test -p forge-core --test cuda_async_cpu_contract` | **3 passed, 0 failed** | `logs/n2i_cuda_async_cpu_contract.log` |
| `cargo test -p forge-core --test gpu_paged_kv_cpu_contract` | **3 passed, 0 failed** | `logs/n2i_gpu_paged_kv_cpu_contract.log` |
| `cargo test -p forge-core --test public_api_contract` | **6 passed, 0 failed** | `logs/n2i_public_api_contract.log` |
| `cargo test -p forge-core --test tokenizer` | **17 passed, 0 failed** | `logs/n2i_tokenizer.log` |
| `cargo test -p forge-core --lib native_streaming::tests` | **12 passed, 0 failed** | `logs/n2i_native_streaming_unit.log` |
| `cargo test -p forge-core --lib gpu::safety::tests` | **7 passed, 0 failed, 1 ignored** (includes child latch/CPU-preservation tests) | `logs/n2i_gpu_safety_unit.log` |
| `cargo test -p forge-staging --lib` | **2 passed, 0 failed, 11 ignored** | `logs/n2i_staging_unit.log` |
| `cargo test -p forge-core --test cpu_exec_proof` | **24 passed, 0 failed** | `logs/n2i_cpu_exec_proof.log` |
| **Total across 17 suite results** | **183 passed, 0 failed, 16 ignored** | `logs/` |

Notes:

- Ignored cases are explicit prerequisites for GPU hardware or external real
  model files (e.g., `mapping_ranges` real-model release/repack tests require
  `FORGE_PREFETCH_MODEL`/`FORGE_ANON_MODEL`; GPU smoke/CUDA-only staging cases;
  one ignored each in `context_batch`, `kv_state`, `gpu::safety`). None is a
  failed CPU assertion; none is reported as passed.
- Tests ran at current code baseline `635cc40`/HEAD `2670523` with the
  14-patch native CPU build. Direct test execution at RAMforge's consumed pin
  `55166f9` (13-patch manifest) was **not performed**; source diff shows
  bounded-CPU modules identical and only CUDA patch 0014 added later (§5).
- Earlier logs from prior campaigns are not re-used as N2-I execution except
  as `[HISTORICAL]` context.

Copied raw logs were whitespace-normalized (trailing spaces on lines removed and trailing blank lines trimmed at EOF) so `git diff --check` passes; test output/result content is otherwise unchanged.

## 3. Out-of-tree fixture probe (`[PROBE]`)

Purpose: check actual provider facts consumed by RAMforge's bounded residency
checks on the two committed tiny fixtures, without modifying the repo and
without decode/inference.

- Crate: `/tmp/opencode/n2i_probe` (`forge-core` path dependency on worktree);
  environment same as §2; no external model env variables.
- Options: `ModelOptions::default().without_cpu_weight_repacking()` with
  `load_mode = ModelLoadMode::MmapNoPrefetch`.
- Context options: `n_ctx=64`, `n_threads=2`, `n_threads_batch=2`, `n_batch=16`,
  `n_ubatch=16`, `n_seq_max=1`, `offload_kqv=false`, `op_offload=false`,
  `flash_attn=Disabled`; context opened then dropped; **no `decode`/**logits**.

Results (`logs/n2i_fixture_probe.log`):

| Fixture | tensor_storage | tensor_mappings | `effective_gpu_layers` | `size_bytes` | Model memory breakdown | Effective context | Host context + compute bytes | `state_size` |
|---|---|---|---|---|---|---|---|---|
| `tiny-llama.gguf` | 12 tensors: 12 host, 12 file-backed, all `CPU_Mapped` | 12 entries, 12 file-backed, generation 1 | 0 | 4,704 | `CPU_Mapped` model=4,704 context=0 compute=0 | requested 64 → `n_ctx=256`, `n_ctx_seq=256`; batch=16, ubatch=16, seq_max=1 | `CPU` context=8,192, compute=53,056, total=61,248 | 17 |
| `tiny-qwen2moe.gguf` | 37 tensors: 37 host, 37 file-backed, all `CPU_Mapped` | 37 entries, 37 file-backed, generation 2 | 0 | 27,456 | `CPU_Mapped` model=27,456 context=0 compute=0 | requested 64 → `n_ctx=256`, `n_ctx_seq=256`; batch=16, ubatch=16, seq_max=1 | `CPU` context=32,768, compute=58,304, total=91,072 | 20 |

- Probe lifecycle print confirms context/model active=1 while open, model
  in-flight contexts=0 and context `inflight=false`/`synchronized=true` before
  any decode, `quiescent=true`, and after context drop active=0/inflight=0/
  quiescent=true. (Busy-until-sync behavior is proven by `[TEST]`
  `residency_contract`, not by the probe, because the probe did not decode.)
- These are tiny synthetic fixtures only; they do **not** establish NemoChonk
  tensor counts, all-tensor file-backed status, or real-model memory numbers.
- The temp probe crate and its target artifacts live outside the repository;
  worktree remained clean before docs writes.

## 4. Documentation validation

| Check | Result | Log |
|---|---|---|
| `sh scripts/check-docs.sh` before N2-I docs | `documentation links checked: 563 relative links in 113 files, 0 missing` | `logs/n2i_docs_links_baseline.log` |
| `sh scripts/check-docs.sh` after N2-I evidence set and `docs/README.md` index row | `documentation links checked: 590 relative links in 120 files, 0 missing` | `logs/n2i_docs_links.log` |
| `git diff --check` / `git diff --cached --check` | clean; no whitespace errors | `logs/n2i_git_diff_check.log` |
| Diff scope check | docs-only (`docs/evidence/N2I_PROVIDER_READINESS_2026-12-22/`, `docs/README.md`); no `crates/`, `patches/`, `scripts/`, `Cargo.*` changes | `logs/n2i_diff_scope.log` |

## 5. Exact Git state and preservation

| Item | State |
|---|---|
| Campaign worktree | `/tmp/opencode/forgeCORE-n2i-provider-readiness` |
| Campaign branch | `campaign/n2i-provider-readiness` |
| Base commit at campaign start | `2670523f4c72dafb60a38a6fcddb3e776192b79a` (public `main`; code/contract baseline `635cc40de1f7661694439f9933b3e6122aa7c35c`) |
| Remote `main` observed before publication | `2670523f4c72dafb60a38a6fcddb3e776192b79a` (unchanged; verified again immediately before fast-forward push) |
| Campaign change scope | docs-only N2-I evidence set + one `docs/README.md` index row; committed docs-only and fast-forward pushed; final public SHA recorded in issue #10 final comment/Hub readback |
| Implementation unchanged | No provider source, tests, `crates/`, `patches/`, `scripts/`, `Cargo.*`, API/ABI/version, native patch/pin or native build change; no native rebuild beyond existing audit tree use |
| Native pin/patch series | `v0.5.0` `7fe450e19305b828c199d602c23a8337aaa1f03b` + 14 patches / 29 files unchanged; verified clean/reproducible; manifest/checksums unchanged |
| RAMforge pin | `55166f98327187c45be245c7b734e90555ab2192` unchanged; RAMforge public `main` `c814d4f4436a1d0484fa3f104d82687a2b33a7eb` observed; no RAMforge file modified |
| RAMforge local worktree | Pre-existing dirty/uncommitted N2-R files (bounded CPU etc. + untracked draft report) observed read-only at `2026-12-22T12:33:07Z`; not staged/committed/modified/deleted by forgeCORE; preserved |
| Prior worktrees/branches | Preserved untouched: `forgeCORE-n2-nemochonk-execution-gap-design` @ `2670523`, `forgeCORE-n1-native-contract-audit` @ `0f254cb`, `forgeCORE-stage0-provider-adoption` @ `e241cab`, `forgeCORE-async-pipeline-design` @ `ed24ac2`, `forgeCORE-engineering-stabilization` @ `635cc40`, `forgeCORE-night-cuda-demand-streaming` @ `55166f9`, `forgeCORE-night-dynamic-expert` @ `98dfd56`, `forgeCORE-real-moe-cuda-validation` @ `6bf5e93`, `forgeCORE-r15-prep` @ `c114752` |
| Original local forgeCORE `main` | `33765e3244c8e33b4dc66cebc79a583768666c19` + pre-existing dirty roadmap preserved untouched |
| Model access | No NemoChonk artifact accessed/loaded/copied/downloaded; no inference; probe/tests touched only committed tiny GGUF fixtures; no hardware validation |
| Hub / coordinates | forgeCORE issue #10 / Project item `PVTI_lAHOBCifs84BwXpczhT3NdQ`; RAMforge #22 / item `PVTI_lAHOBCifs84BwXpczhT3EOs`; shared campaign `PVTI_lAHOBCifs84BwXpczhT3ERg`; Project #6 `PVT_kwHOBCifs84BwXpc` |

## 6. Preservation and coordination notes

- Common N2-I handoff from RAMforge was not present at campaign checks; only
  RAMforge #22 mission text, published N2 report and observed local WIP were
  available (`logs/n2i_coordination_check.log`). No handoff content was
  invented; local WIP is labelled `[CONSUMER-WIP]` and read-only.
- `docs/design` or provider contract docs were not modified; N2-I outputs are
  evidence/report docs only under this evidence directory plus the docs index.
- Project #6 fields for forgeCORE issue #10 are set to Done at closeout with a
  factual summary; RAMforge #22 receives the provider conclusions/questions
  (or a common handoff if one appears) without changing RAMforge code/pin.
- Hub README is patched via GraphQL after closeout and read back; final
  readback recorded in issue #10 final report comment.

## 6.1 Post-publication addendum (RAMforge N2-R closeout)

After N2-I's first docs-only publication at
`3c9ce1b15d8a58318378d931ef436950f3ca3c60`, RAMforge published N2-R code
`795250e48cca8ee9f771104a64c3bc2fc72a935d` and docs
`332d02b196f94c996e73c2c4c5bd03382a42695e`, and closed issue #22 at
`2026-12-22T12:34:21Z` (final comment
`#issuecomment-7951039953`). The published N2-R report retains the same five
N2-I questions, confirms no provider change is requested, reports
`effective_context_tokens`, and documents upstream context rounding. Answers and
provider deliverables are unchanged; details in
[`ADDENDUM_PUBLISHED_N2R_2026-12-22.md`](ADDENDUM_PUBLISHED_N2R_2026-12-22.md).
No provider/RAMforge source/API/pin/native/model change was made.

## 7. Limitations

- Requirements were reconstructed without a published common N2-I handoff;
  RAMforge's local N2-R WIP may differ from its final committed version.
- Tests ran at code baseline `635cc40`/`2670523` with 14 native patches, not at
  RAMforge pin `55166f9` 13-patch build; source diff shows bounded-CPU APIs and
  CPU native patches identical, but direct pin test execution is pending.
- Real-model/NemoChonk all-tensor `file_backed` status, actual effective-context
  memory breakdown, KV/SSM/indexer state bytes and cleanup are **not measured**;
  tiny-fixture probe numbers are not NemoChonk evidence.
- Quiescence/release guarantees are established for pinned/Linux CPU behavior;
  non-Linux platforms return explicit unsupported results and are untested.
- No hardware validation, no model load/inference, no manual validation;
  **manual validation: NOT TESTED**.

## 8. Publication status

- Evidence set is docs-only, prepared for fast-forward publication from public
  `main` `2670523f4c72dafb60a38a6fcddb3e776192b79a` via HTTPS credential helper
  (no force push). Exact final public commit SHA, issue #10 closeout, Project
  #6 field readback, RAMforge #22 response URL and Hub readback are recorded in
  the issue #10 final comment and Hub readback after push.
- Manual validation remains **NOT TESTED**; no NemoChonk execution or
  hardware-validation claim.
