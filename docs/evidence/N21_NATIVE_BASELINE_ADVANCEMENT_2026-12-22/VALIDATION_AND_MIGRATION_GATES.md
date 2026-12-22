# N2.1 — CPU/CUDA build and regression strategy, phased migration sequence and gates

**Campaign:** `N2.1-NATIVE-BASELINE-ADVANCEMENT-DESIGN` (read-only
investigation/design; issue
[`#11`](https://github.com/NeonMC23/forgeCORE/issues/11), Project #6 item
`PVTI_lAHOBCifs84BwXpczhT4ISo`). **Date:** 2026-12-22. **Manual validation:**
**NOT TESTED**. **No build, test, migration, pin, patch, manifest, API, ABI or
build-configuration change was performed or authorized by N2.1.**

This is a proposed plan for a **separately authorized** future native-baseline
migration campaign. Gates and expected checks below are requirements for that
future campaign; they are **not** claimed results of N2.1. Existing baseline
test counts are historical context from published evidence, not N2.1 runs.

**Target:** `517de4be6d22b2a9d6612a384d8d4520ba519cd5` (upstream tag `b13531`,
2026-12-19). **Current baseline:** `v0.5.0`
`7fe450e19305b828c199d602c23a8337aaa1f03b` + 14 patches / 29 files.

---

## 1. What the future implementation must change (scope boundary)

Only under a new, explicit authorization (separate from N2.1 and from any N3
execution authorization):

1. Pin the upstream source to `517de4be6...` / tag `b13531` in the native setup
   and manifest workflow (`patches/native-manifest.json` `upstream` block,
   `scripts/setup-native.sh` tag/SHA, `scripts/setup-native-cuda.sh` SHA and
   active verification/pin references; historical evidence documents stay
   historical).
2. Re-author the ordered 14-patch series (0001–0014) against target structure
   per [`PATCH_RECONCILIATION_MATRIX.md`](PATCH_RECONCILIATION_MATRIX.md) and
   regenerate patch files, manifest file lists, checksums and
   `applied_state` hashes.
3. Update `forge-sys` raw mirrors/probe/layout tests for target ABI drift
   per [`ABI_FORGE_SYS_AND_PROVIDER_COMPATIBILITY.md`](ABI_FORGE_SYS_AND_PROVIDER_COMPATIBILITY.md)
   while keeping `forge-core` public API/contract surfaces unchanged.
4. Clean-rebuild CPU (and, for claimed CUDA support, CUDA) native libraries
   and run the native pin/patch verification plus the CPU regression suites
   and any claimed CUDA suites.
5. Record all results and limitations (compiler/CUDA/toolchain, target commit,
   patch hashes, pass/fail/ignored counts, adapt/redesign decisions and any
   retired obsolete hunk) in a new dated evidence record; update current
   reference docs (`docs/NATIVE.md`, `docs/PROJECT_STATE.md`,
   `docs/API_COMPATIBILITY.md`, `CHANGELOG.md`, etc.) in the same change that
   actually alters behavior.

**Out of scope / must stay separate:** RAMforge pin adoption, RAMforge
runtime changes (including its mandatory X1/M5 effective-context and X2/M5
finite-logit fixes), NemoChonk artifact access/load, decode/inference,
CUDA/hardware validation claims not actually run, and N3 authorization.

---

## 2. Patch adaptation order and staging model

All 14 old patches fail direct `git apply --check` at target (see matrix and
`logs/n21_patch_apply_check.log`). Recommended implementation/validation
order:

```
Stage A (CPU core)        0001 -> 0002 -> 0003 -> 0005 -> 0004 -> 0006 -> 0007 -> 0008
Stage B (CUDA contracts)  0011 + 0014 (together) -> 0009 -> 0010 -> 0012 -> 0013
```

Rationale:

- **0005 early** (after 0001–0003) establishes the adapted public header
  surface/structs so CPU contracts can be compiled by `forge-sys`; its
  placement in the final manifest remains 0005 in the existing order. If
  maintaining manifest order strictly during development is preferred, adapt
  0004/0005 in either order on a development branch as long as the published
  series applies cleanly in manifest order and all hash checks pass.
- **0001 first** establishes `ggml_tensor::expert_data`, CPU dispatch hooks,
  scheduler abort behavior and node observation fields; it is needed by
  0002/0004/0007/0013 semantics.
- **0002/0003** adapt mmap/page helpers and model/mapping/residency contracts
  on target model classes.
- **0004** execution gate/observer/expert callbacks must be adapted after
  model/context header surface exists and before paged-KV/streaming contracts
  rely on context state.
- **0006/0008** re-author paged-KV in target memory transaction model and
  model-class `create_memory`; keep 0008 separate to preserve manifest
  identity/ownership unless an explicit authorized decision folds it.
- **0007** unified streaming depends on context gate and model/tensor/KV
  structures; CPU path must be validated before CUDA work.
- **CUDA group**: adapt **0011 and 0014 together** (0014's stream-ordered
  metadata depends on 0011's paged-KV CUDA metadata code; neither old patch
  applies). Adapt 0009/0010/0012/0013 into target split CUDA files
  (`ggml-cuda.cu`, `mm.cu`, `internal-ops.cu/.cuh`, `fusion.cu`, headers);
  preserve proc exports and target internal-op/custom-op conventions.
- **Manifest/publication rule:** a new pin/manifest must not be published
  with silently dropped or untested-for-intent patches. If CUDA contracts
  cannot be validated in the authorized environment, record an explicit
  deferral/scope decision; do not imply CUDA compatibility. The recommended
  path completes both groups so the updated `forge-sys`/provider contract is
  coherent.

---

## 3. Gate sequence (proposed)

### Gate G0 — Authorization, baseline preservation, isolated workspace

**Preconditions / actions:**

- Separate explicit authorization for native pin advancement/patch
  re-authoring/ABI updates (and, if applicable, CUDA validation); N2.1 itself
  does not authorize it.
- Create an isolated clone/worktree from current public `main`
  (`3b9632a...` until later docs advance it; implementation branch based on
  actual public head at start) and verify clean status; preserve all existing
  worktrees/branches/dirty changes.
- Record mission-start revisions: forgeCORE head, current pin 14/29,
  RAMforge consumed pin `55166f98...` and native 13/29, target
  `517de4be6...`/`b13531`, toolchain/CUDA availability.
- No NemoChonk artifact access/load or inference is part of this gate.

**Exit criteria:** authorization recorded; isolated clean branch; exact
baseline/target manifest; no unrelated repository edits.

### Gate G1 — Target checkout, manifest/pin update and clean unpatched build

**Actions:**

- Fetch exact target `517de4be6...`; verify tag `b13531` and commit SHA; update
  setup scripts/manifest pin metadata. Keep a clean replay check:
  `python3 scripts/native_patches.py hash-check` must still validate any
  series in the branch;
- Build target with pinned toolchain (CPU first) in a fresh build directory.
  Do not reuse old build trees or old prebuilt `libllama.so`/`libggml.so`.
- Confirm CMake/toolchain prerequisites (target added sources/files; C++/CUDA
  requirements must be observed from actual configure/build output).

**Exit criteria:** clean target source checkout verified at exact SHA/tag;
fresh CPU configure/build succeeds (or blocker is documented with exact
tool/version/command output; no "works" claim without clean build); build
artifacts/dependency files recorded for reproducibility.

### Gate G2 — Header/ABI adaptation and raw binding compile gate

**Actions/checks:**

- Adapt patch 0005 (+0006 for `paged_kv`) and `forge-sys` mirrors/probe specs:
  `llama_context_params` layout (size 184 with appended `paged_kv`; upstream
  component 176), `ggml_backend_dev_caps` (6 bytes), updated manual layout
  tests and build-probe field lists; `LLAMA_LOAD_MODE_MMAP_NO_PREFETCH=5`.
- Verify all 80 patch-added C symbols are declared by adapted headers and all
  195 upstream-used symbols remain declared; no collisions with target
  additions.
- Build `forge-sys` against the freshly built target libraries so
  `build.rs` runs its symbol scan + C ABI probe + generated `native_abi.rs`
  assertions. Any mismatch fails the gate (do not loosen/bypass assertions).
- Run workspace compile/lint checks under the existing toolchain:
  `cargo check --workspace --all-targets --locked`,
  `cargo clippy --workspace --all-targets --locked -- -D warnings` (subject to
  the repository's existing allow-listed warnings policy; record exact
  output), `cargo fmt --all -- --check`.

**Exit criteria:** probe/assertions pass; all declared symbols found; public
`forge-core` API/contract version unchanged; no raw-mirror drift; compile and
lint evidence recorded.

### Gate G3 — CPU patch series adaptation and CPU behavioral regression gate

**Actions:**

- Complete adapted patches 0001–0008 in manifest order on the branch; verify
  `python3 scripts/native_patches.py verify-series "$FORGE_LLAMA_DIR/src"`
  and `sh scripts/verify-native-pin.sh` pass with updated manifest/pin;
  no patch needs manual post-apply edits; patch file SHA-256 values verified;
  `applied_state.changed_files` and `files_sha256` match the clean replay.
- Clean CPU build from patched target; ensure old `iqp.cpp` hunks are retired
  (documented) and replacement paths (`ggml-cpu.c` stock/tiled, `tiled.cpp`,
  `repack.cpp`) implement override/counter semantics; run external-hook tests
  with `tiled`/`repack` and CPU fusion effect checked.
- Run the CPU verification suites (full `cargo test --workspace --locked` and
  targeted suites; see §4). Include fixture/model-class tests for target
  `create_memory`/`get_memory_layers`, paged-KV supported models and explicit
  unsupported-combination rejections, streaming contract, expert boundary and
  fallback counters, safety/lifecycle, and N2-I tiny-fixture no-decode probe
  parity if the authorized campaign extends tests.
- Validate target `llama_moe_cache` default interaction:
  - default context creation (`moe_cache_size=0`, `moe_cache_cpu_share=0`) on
    the bounded CPU fixture path succeeds and `required(model)` is false;
  - if non-host CPU expert buffers trigger target's required-cache error,
    provider maps it to a typed context error; no silent bypass;
  - if `moe_cache_size>0` is tested, external expert/streaming combination is
    rejected or explicitly handled by documented policy (no overwrite of
    external pointers).
- Run native pin verification + `git diff --check` + `sh scripts/check-docs.sh`.

**Exit criteria:** clean CPU build; all applicable CPU tests pass with only
documented ignored tests (GPU/hardware/external-real-model cases); zero
failed; manifest replay/hash/pin checks pass; runtime paths re-authored and
regression evidence recorded. Record exact test counts and suite names from
the actual run (do not reuse N2-I's 183/0/16 count as the migration result
unless freshly observed).

### Gate G4 — CUDA patch group adaptation and CUDA build/behavior gate

**Actions (only if CUDA support is claimed/validated in this campaign):**

- Re-author 0009–0014 against target CUDA split and verify by clean CUDA
  configure/build (`setup-native-cuda.sh` paths; new build tree; record
  CUDA/driver/GPU versions). Header compile of CUDA declarations under CPU
  build must remain clean; CPU build must still link without CUDA runtime.
- CUDA contract tests/suites:
  - 0009 non-owning external device buffer ownership/free/unsupported vtable
    methods;
  - 0010 external expert pointer-table buffer, `MUL_MAT_ID` consumption in
    `mm.cu`, sync/fusion/CUDA-graph guards, fallback counters with target
    MoE cache requiring explicit policy;
  - 0011/0014 paged-KV custom-op/internal-op integration, descriptor/proc
    exports, metadata stream ordering (`cudaMallocAsync`/`cudaMemcpyAsync`/
    `cudaFreeAsync` on context stream) checked under async/non-blocking
    streams and CUDA graph/reallocation interactions;
  - 0012 backend event record/wait procs, targeted fence ordering, no global
    sync;
  - 0004 CUDA staging/pooling lifecycle if retained/claimed, adapted to
    target streams/graphs.
- Where hardware is unavailable, record **blocked/not tested**; do not claim
  CUDA validation or silently omit patches from the manifest. Publication of
  a pin with untested CUDA claims is a separate explicit limitation decision,
  not an automatic pass.

**Exit criteria:** clean CUDA build succeeds (if claimed), CUDA contract
suites pass on available GPU hardware; all CPU gates remain green; exact
versions/results/limitations recorded. If CUDA environment is missing, gate is
blocked/not executed and recorded as such.

### Gate G5 — Final pin/manifest integrity and documentation/release gate

**Actions/checks:**

- `sh scripts/verify-native-pin.sh`; `python3 scripts/native_patches.py
  hash-check`; `verify-series`; check patch ordering/file counts/checksums and
  applied file hashes; verify no untracked edits left in patched source.
- Full `sh scripts/verify.sh` (docs/fixtures/fmt/clippy/tests/CPU devices
  example) if environment supports; record every command exit code.
- Update documentation in one change with actual behavior/pin:
  `docs/NATIVE.md`, `docs/NATIVE_BACKEND_MAINTENANCE.md` upgrade notes,
  `docs/API_COMPATIBILITY.md` (public API/contract version unchanged; raw
  `forge-sys` ABI updated), `docs/PROJECT_STATE.md`, `CHANGELOG.md`; add new
  dated evidence set with logs and decisions.
- Review all diff content: docs/code/native manifest changes limited to
  authorized scope; no RAMforge files; no pin/model/hardware claims beyond
  evidence.

**Exit criteria:** reproducible pin verification passes; full applicable
test set green; docs links clean; exact commit SHA published by fast-forward
from public `main`; final evidence readback. This gate is the only one that
publishes a new native pin/manifest.

### Gate G6 — Post-migration handoff to RAMforge / N3 prerequisites (separate)

Not part of forgeCORE pin migration authorization. After a verified pin
advancement, RAMforge separately decides pin adoption and executes its
mandatory gates from RAMforge convergence #23 (`M1–M6`):

- **M1** (native NemoChonk-capable pin + patch rebase/manifest/ABI/build/
  regression) is detailed by G0–G5 above and must be separately authorized.
- **M2** real NemoChonk bounded-CPU residency/memory/cleanup measurement on
  adopted pin (every tensor host/file-backed; effective context; anonymous
  memory vs allowance; quiescence/drop cleanup).
- **M3** authoritative KV/SSM/indexer state bytes/measurement; no
  `state_size`-as-residency claim; no per-layer API unless separately
  justified/authorized.
- **M4** `tekken-num3` load/encode/decode validation + RAMforge tokenizer
  decision (explicit-token-only allowed; no parity claim without evidence).
- **M5** RAMforge-owned consumer hardening (effective padded `n_ctx`/`n_ctx_seq`/
  `n_seq_max` policy/re-admission; finite-logit guard; N3 determinism checks;
  preserve fail-closed unknowns). Target retains upstream `GGML_PAD(n_ctx,
  256)` (`llama-context.cpp:446`), so X1 remains mandatory for RAMforge.
- **M6** explicit N3 execution authorization, artifact/hardware access and
  bounded validation; manual validation currently **NOT TESTED**; N3
  **NO-GO** until M1–M5 are satisfied and M6 is authorized.

---

## 4. CPU/CUDA build and regression matrix (future gate expectations)

| Area | Build/config | Expected checks / suites (authorized migration) | Pass criterion |
|---|---|---|---|
| **Documentation/repo integrity** | current branch | `sh scripts/check-docs.sh`, `sh scripts/check-fixtures.sh`, `git diff --check` | 0 broken relative links; fixtures unchanged; clean diff |
| **Native pin/series** | target `517de4be6` / `b13531`; patched source | `native_patches.py hash-check`, `verify-series`, `sh scripts/verify-native-pin.sh` | all 14 adapted patch hashes/files match; clean replay applies in order to exact target; 29-file baseline may change if target-required files added — record actual file list/hashes honestly |
| **Header/ABI** | clean native build; `FORGE_LLAMA_DIR` points to target build | `forge-sys` build C probe `native_abi.rs` compile-time assertions; manual layout tests; symbols 195 target + 80 patch; build.rs header symbol scan | probe compiles/runs; all size/offset/constant assertions pass; 0 missing symbols; no unintended public `forge-core` API change |
| **CPU workspace/lint** | clean CPU build; Rust unchanged public API | `cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets --locked -- -D warnings`; `cargo check --workspace --all-targets --locked`; `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked` | all exit 0 (record toolchain/MSRV; no new warnings/denies) |
| **CPU full tests** | clean CPU build (14 adapted patches) | `cargo test --workspace --locked`; `sh scripts/verify.sh` (full) | 0 failed; ignored only documented GPU/hardware/external-real-model cases; exact counts recorded |
| **Core CPU contracts** | clean CPU build | targeted suites: `residency_contract`, `mapping_ranges`, `mapping_release`, `cpu_decode`, `context_batch`, `kv_state`, `paged_kv`/`paged_kv_execution`, `streaming_execution`, `native_streaming_cpu_contract`, `r11_9_cpu_completion`, `r11_9_native_cancel`, `expert_boundary*`, `public_api_contract`, `tokenizer`, `gpu::safety`, `cpu_exec_proof`, fixture/structural tests | all applicable tests green; CPU external dense/expert/paged/streaming behavior preserved |
| **Target-new CPU paths** | clean CPU build | tests/checks for: model-class `create_memory`/`get_memory_layers`; target `tiled.cpp` MUL_MAT_ID + `repack.cpp` + stock hooks with external override/counters; CPU fusion bypass/equivalence; target custom/internal-op `ggml_custom_4d` compatibility; `moe_cache_size=0` default and required-cache error mapping; target tokenizer `tekken-num3` load/pre-tokenization fixture checks (no real NemoChonk model load in migration unless separately authorized) | all new/adapted paths pass; no double/missed counters or hidden copies; explicit typed rejection for unsupported combos |
| **CUDA build** | separate clean CUDA build (`FORGE_LLAMA_BUILD_DIR=build-cuda`, matching CUDA toolkit/driver/GPU) | CMake configure/build; `setup-native-cuda.sh` verification/artifact/load checks as applicable | clean CUDA build and library load on target; record toolkit/driver/GPU and exact artifact SHA |
| **CUDA behavior** | CUDA build + available GPU hardware | targeted CUDA suites/tests for 0009/0010/0011/0012/0013/0014 + 0004 staging where claimed; existing `gpu_backend_cuda_real`, paged-KV, async/event, expert-demand/fallback, staging/pooling tests | all claimed CUDA tests pass; CUDA graph/fusion/MoE-cache interactions verified; if no hardware/toolkit, explicitly blocked/not tested (no CUDA compatibility claim) |
| **Non-Linux/platform fallback** | optional/out-of-scope | existing platform-gated compile/tests; explicit unsupported errors | no claim without platform run; document limitations |

### 4.1 Explicit expected checks for high-risk target behaviors

1. **External expert hooks on tiled/repack/fused CPU graph.** With external
   expert pointer overrides or streaming bindings active, verify every
   `MUL_MAT_ID` path either consumes `expert_data` pointers/counters or is
   disabled for that op; verify `ith==0`-style single counting, no
   zero/expert-skipped counting, and correctness parity with/without CPU
   fusion. Include `ggml-cpu` target tiled path and repack path explicitly.
2. **Execution gate and target scheduler.** Decode holds the model gate until
   `synchronize()`/logits/context drop; `release_*`/context creation checks
   observe `Busy` before sync and succeed after; target parent/child scheduler
   (`ctx_other`), `sched_copy_experts` and graph reuse do not bypass the gate,
   call user/demand callbacks outside allowed scope, or deadlock; context
   destructor syncs/cleans in target order.
3. **Paged-KV on target memory transactions.** Standard `llama`, `qwen2`,
   `qwen2moe` paged fixtures exercise prefill/decode/append, multi-sequence/
   COW, export/import/observe, error codes and lifetime; SWA/MLA/recurrent/
   indexer/hybrid/GPU-unsupported combinations are rejected explicitly; no
   target contiguous allocation or rotation happens in paged mode.
4. **Target MoE cache default/guard.** `moe_cache_size=0` default on bounded
   CPU fixtures yields no MoE cache interference and no `required(model)`
   error; non-host CPU expert buffers surface the target "needs MoE cache"
   error as typed failure; any opt-in `moe_cache_size>0` path has documented
   conflict handling with external expert/streaming APIs.
5. **Tokenizer/vocab target code.** `tekken-num3` enum/pre-tokenizer support
   exists in target sources; provider `Tokenizer` suites run; real NemoChonk
   tokenizer artifact validation is deferred to M4/N3 authorization, not
   claimed here.

---

## 5. Evidence and rollback requirements for the future campaign

- Record exact output/exit codes for every gate command in a dated evidence
  directory with raw logs under `logs/`; do not summarize failures away.
- If a gate fails, fix patch/source/ABI or record blocker; do not mark done
  without a passing check.
- Keep migration work on an isolated branch from public `main`; fast-forward
  publication only; no force push; do not modify RAMforge or other
  repositories/worktrees.
- Rollback path: revert the migration commit(s) and restore old pin/manifest
  (or keep old branch) — target never replaces public baseline until G5
  passes; RAMforge stays on its pin independently.
- **Validation state of N2.1 itself:** no native build/test executed; all
  gates above are proposed future work. **Manual validation: NOT TESTED.**
