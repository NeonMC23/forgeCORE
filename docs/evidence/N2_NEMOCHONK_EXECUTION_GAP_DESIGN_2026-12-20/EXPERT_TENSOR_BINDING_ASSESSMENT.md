# N2 — expert tensor and binding assessment

**Campaign:** `N2-NEMOCHONK-EXECUTION-GAP-ANALYSIS-DESIGN` (2026-12-20).
**Baseline:** forgeCORE public `main` `0f254cb6f3dcf61e9781e78e48ed8bf220533bee`
(code baseline `635cc40...`); native pin `v0.5.0` `7fe450e...` + 14 patches;
RAMforge pin `55166f9...` (13/29).
**Upstream comparison (read-only):** llama.cpp `master` `9a618ae...`, NemoChonk
commits `80ca635...`, `3ea58b1...`, `b8cf501...`.
**Scope:** source/evidence audit only; no model artifact access/load, no
inference, no hardware validation, no implementation change. Manual validation
**NOT TESTED**.

## 1. NemoChonk MoE/expert layout (from RAMforge N0/N1 metadata facts)

`[RAMFORGE-N0/N1]` (published RAMforge N0/N1 reports; not re-measured by N2):

- 40 layers total; 28 MoE layers (indices 3,4,5,7,8,9,10,12,13,14,15,17,18,19,
  20,22,23,24,25,27,28,29,30,32,33,34,36,37); 512 routed experts per MoE layer;
  top-10 routed (`expert_used_count=10`); 1 shared expert.
- Routed expert tensors: 2 per MoE layer × 28 = **56 MXFP4 tensors**:
  - `blk.<L>.ffn_up_exps.weight`: dimensions `[768, 4096, 512, 1]`
    (ggml `ne[0]=768`, `ne[1]=4096`, `ne[2]=512`, `ne[3]=1`);
  - `blk.<L>.ffn_down_exps.weight`: dimensions `[4096, 768, 512, 1]`.
  - Expert axis is `ne[2]=512`; trailing `ne[3]=1`; per-expert bytes
    **3,342,336**; per MoE layer 1,711,276,032 B; total routed
    **47,915,728,896 B (44.625 GiB)**; 14,336 total experts.
- Shared experts: 2 Q8_0 tensors per MoE layer (`ffn_up_shexp.weight`
  `[3072, 4096, 1, 1]`, `ffn_down_shexp.weight` `[4096, 3072, 1, 1]`), 56
  tensors, **748,683,264 B (0.697 GiB)**.
- Router/auxiliary: `ffn_gate_inp.weight` F32 `[3072, 512, 1, 1]` (6,291,456 B
  per layer), `ffn_exp_probs_b.bias` F32 `[512, 1, 1, 1]` (2,048 B per layer);
  no gate-expert tensor in the artifact. `ffn_pre_exp_norm`, `ffn_routed_norm`,
  `ffn_norm` present.
- MoE latent: `ffn_latent_down.weight` Q8_0 `[3072, 768, 1, 1]` and
  `ffn_latent_up.weight` Q8_0 `[768, 3072, 1, 1]` (2,506,752 B each per layer),
  consistent with `moe_latent_size=768`.
- Other tensor families: dense FFN at layers 0,1,38,39 (Q8_0); SSM tensors on
  recurrent layers; indexer tensors (7 per indexer layer) on attention layers
  3,7,12,17,22,27,32,36; hyper-connection `hc_attn_*`/`hc_ffn_*` across layers,
  `hc_moe_read` on MoE layers, `hc_head_read` global; Q8_0 embeddings/output and
  attention projections; F32 norms/biases/router/small projections.

## 2. Native convention and forgeCORE expert surface

### 2.1 Native convention (`[SOURCE-PIN]`, N1 revalidated)

- Routed expert tensors use `ne[2] == n_expert`, `ne[3] == 1`, contiguous,
  `ggml_nbytes == nb[2] * ne[2]`, `slice_bytes = nb[2]` (N1
  `METADATA_AND_EXPERT_LAYOUT_AUDIT.md`; native `llama-model.cpp`
  `llama_model_expert_*` 4190–4355; `include/llama.h` 897–940).
- `ExpertTensorInfo` (`crates/forge-core/src/expert.rs` 54–74) reports `name`,
  `layer`, `kind`, raw `tensor_type: i32`, `n_expert`, `ne[4]`, `nb[4]`,
  `slice_bytes`, `tensor_bytes`, `host_buffer`, `repacked`, `contiguous`,
  `bindable`. It requires a loaded model (`model.rs` `expert_tensors`
  1156–1181); there is no metadata-only provider expert helper.
- `Model::expert_info()` (`expert.rs` 41–52; `model.rs` 1143–1154) reports
  `is_moe`, `n_expert`, `n_expert_used` (layer-0 scalar), `n_layer`,
  `routed_tensor_count`, `shared_tensor_count`, `binding_generation`,
  `observer_contract_version`.
- NemoChonk's 56 routed tensors satisfy the `ne[2]`/`ne[3]` convention and
  `*_exps.weight` naming; shared Q8_0 `*_shexp` tensors are classified shared
  and are **not** host-slab bindable (`docs/EXPERT_BOUNDARY.md` 68–96, 161–193).
  Latent/router/norm/dense/attention/SSM/indexer/hyper-connection tensors are
  not routed expert weights.

### 2.2 Provider CPU binding and demand boundary (`[SOURCE-PIN]`)

- `Context::bind_expert_slices` (`context/expert.rs` 120–168): atomic
  validation then native copy into model-owned 64-byte-aligned host slab;
  requires CPU model execution, quiescent model or sole active/in-flight demand
  callback; `unbind_expert_slices`/`unbind_all_experts` 170–228.
- `set_expert_demand_handler` (`context/expert.rs` 19–62): CPU only; rejects
  GPU-offloaded models. Native observer is installed via
  `llama_context_set_expert_demand_observer` (`include/llama.h` 980–1019;
  `llama-context.cpp` 933–953); eval callback `expert_eval_callback`
  (`llama-context.cpp` 955–999) triggers on `ffn_moe_topk-<layer>` before
  routed `MUL_MAT_ID` and `ffn_moe_out-<layer>` after output
  (`handle_expert_demand_node` 1001–1150; `handle_expert_release_node`
  1152–1188). Native `llama-graph.cpp` emits those node names at 2138/2382 at
  pin (upstream master 2552/2853).
- ForgeCORE CPU streaming (`streaming.rs` 156–540; `docs/EXPERT_BOUNDARY.md`
  125–149): callback-scoped external host buffers, direct pointer consumption
  (`copied_bytes=0`), rollback/cleanup, sole active/in-flight context rule;
  synchronous decode thread; no GPU/VRAM/async claim.
- Limitation: observer requires native graph to produce `ffn_moe_topk`/
  `ffn_moe_out` and `n_expert`/routed tensors; NemoChonk's upstream `build_moe`
  uses `build_moe_ffn` which emits those nodes (source-level compatibility), but
  no NemoChonk model load/observer test was run.

### 2.3 Provider CUDA external expert binding (`[SOURCE-PIN]`)

- `GpuExpertBufferDescriptor` (`gpu/expert.rs` 81–124) requires
  `dtype: DType`; `supported_expert_dtype` (194–211) excludes MXFP4;
  `validate_expert_descriptor` (227–297) requires routed name, immutable,
  `n_expert` 1..=1048576, accepted dtype, block divisibility, exact slice bytes;
  `prepare_expert_slice` (299–346) requires device-local memory, bounds and
  128-byte alignment; `GpuExpertStreaming::register_expert_buffer` (920–973)
  verifies same runtime/device and native pointer identity.
- Binding: `ExpertStore::validate_and_register` (367–446),
  `bind_expert_group_replacing` (517–526), `unbind_group` (528–536),
  `release`/`release_with_completion` (538–590); native model-level
  `stream_register_resource`/`stream_bind_resource` (patch 0010; native
  `llama-model.cpp` 4270+, 4435–4603) writes `tensor->expert_data` slot table
  and per-slot consume counters; `stream_unbind_resource` clears slot
  (4546–4603). Callback-scoped API `Context::gpu_expert_*`
  (`context/gpu_expert.rs` 96–333) and `GpuExpertDemandExecution`
  (`gpu/expert_demand.rs` 1–260) run synchronously on decode thread, sole
  active/in-flight context, with automatic rollback/cleanup.
- CUDA external expert execution (patch 0010/0013; native `ggml-cuda.cu`
  1992–2024, 2026–2207): fast `MUL_MAT_ID` path is bypassed when external
  experts or expert table exists; synchronized fallback loop sorts selected
  tokens and calls `ggml_cuda_mul_mat` per expert with external pointer
  (2144–2155, 2196); pointer must be 128-byte aligned; unbound selected slot
  aborts; fallback counters increment on model-storage branch (patch 0013).
  External/table path forces sync (`needs_sync` true) and disables CUDA graph
  fusion, so it is not an async/overlap path.
- **MXFP4 gap:** provider cannot represent or register MXFP4 external CUDA
  expert slices (`DType` lacks MXFP4; `supported_expert_dtype` excludes it);
  validated historical matrix is F32/Q4_K/Q5_0/Q8_0. CPU raw-slice binding does
  not require provider MXFP4 `DType`, but NemoChonk CPU host-slab binding was
  not tested and full-model CPU residency is infeasible on this host.

## 3. Upstream NemoChonk tensor expectations (`[SOURCE-UPSTREAM]`)

- `src/models/nemochonk.cpp` `load_arch_tensors` 84–186 expects exactly the
  tensor families observed in N0/N1:
  - `ffn_up_exps` `{d=768, f=4096, n_expert=512}` and `ffn_down_exps`
    `{f=4096, d=768, n_expert=512}` (lines 180–181);
  - `ffn_up_shexp` `{n_embd, f}` and `ffn_down_shexp` `{f, n_embd}` (182–183);
  - `ffn_latent_down/up` `{n_embd, d}` / `{d, n_embd}`, `ffn_routed_norm`
    `{d}`, `ffn_pre_exp_norm` `{n_embd}`, `ffn_gate_inp` `{n_embd, n_expert}`,
    `ffn_exp_probs_b` `{n_expert}` (174–179);
  - hyper-connection `hc_attn_read/write/mix`, `hc_ffn_read/write/mix`,
    `hc_moe_read`, `hc_head_read` (97, 112–114, 159–161, 172);
  - SSM tensors on `is_recr` layers (117–134), attention/indexer tensors on
    non-recurrent layers (135–151), dense FFN on `n_ff` layers (164–166).
- `build_moe` (319–342): router logits from `ffn_gate_inp`; latent down
  projection; `build_moe_ffn` with `ffn_up_exps`/`ffn_down_exps` and
  `ffn_exp_probs_b`, `n_expert`, `n_expert_used(il)`, sigmoid gating, weights
  norm/scale; routed norm; shared expert dense FFN; latent up projection and
  sum. `build_moe_ffn` emits `ffn_moe_topk`/`ffn_moe_out` in upstream
  `llama-graph.cpp` 2552/2853.
- Source-level alignment with N0/N1 metadata/tensor names is strong; actual
  load, tensor validation, observer callback and execution on the local
  artifact remain **untested** (no model access in N2).

## 4. Assessment summary

| Aspect | Finding | Evidence |
|---|---|---|
| Routed expert layout | 56 MXFP4 tensors; `ne[2]=512`, `ne[3]=1`; 3,342,336 B/expert; 47,915,728,896 B total; 14,336 experts | `[RAMFORGE-N0/N1]`, `[SOURCE-PIN]`, `[SOURCE-UPSTREAM]` |
| Provider CPU binding | Raw-slice host-slab/streaming path exists and is layout-generic; requires loaded CPU model; no MXFP4 model test; full-model CPU load/residency infeasible | `[SOURCE-PIN]`, `[RAMFORGE-N0/N1]` |
| Provider CUDA binding | External expert pointer-table/callback path exists; dtype validation excludes MXFP4; no provider `DType::MXFP4`; no local MXFP4 test | `[SOURCE-PIN]`, `[HISTORICAL]` |
| Upstream NemoChonk tensor/MoE graph | Upstream loads/uses the same routed/shared/latent/hyper-connection/SSM/indexer tensor families; source-level alignment | `[SOURCE-UPSTREAM]` |
| Callback boundary | Upstream `build_moe_ffn` emits `ffn_moe_topk`/`ffn_moe_out`; source-level compatible with forgeCORE observer node naming; unvalidated on NemoChonk | `[SOURCE-PIN]`, `[SOURCE-UPSTREAM]` |
| N3 first-smoke implication | Canonical native mmap path does not need external expert streaming; native pin advancement/rebase is prerequisite; dynamic MXFP4 streaming deferred | `[RAMFORGE-N0/N1]`, RAMforge #21 |
