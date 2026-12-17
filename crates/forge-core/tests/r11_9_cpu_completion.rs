//! R11.9 complete CPU combination matrix, simultaneous three-resource
//! execution and lifecycle/safety validation on the deterministic
//! `tiny-qwen2moe.gguf` fixture.
//!
//! Fixture architecture: Qwen2MoE (standard GQA attention + routed/shared
//! expert FFNs), 2 layers, 2 heads, 2 KV heads, head_dim 8, hidden 16,
//! 4 experts / 2 used. It exercises genuine native MUL_MAT (dense external
//! matrix), MUL_MAT_ID (dynamic routed expert slices) and paged attention
//! (external KV blocks) in one model/context/session.

mod support;

use forge_core::model::set_log_quiet;
use forge_core::{
    BatchBuilder, Context, ContextOptions, DType, ExpertDemandRequest, ExpertReleaseRequest,
    ExpertTensorKind, ExpertWindowOutcome, FlashAttnType, Model, ModelLoadMode, ModelOptions,
    PagedKvBlockId, PagedKvExecutionBlock, PagedKvFormat, PagedKvLayout, StreamingError,
    StreamingExecution, StreamingExpertHandler, StreamingHostBuffer, StreamingPlacement,
    StreamingResourceKind,
};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::rc::Rc;

const DENSE_TENSOR: &str = "blk.0.attn_v.weight";
const DENSE_ID: u64 = 700;
const DENSE_GENERATION: u64 = 1;
const PAGED_BLOCK_GENERATION: u64 = 17;
const PAGED_BLOCK_BASE: u64 = 4000;
const PAGED_BLOCK_TOKENS: u32 = 2;
const PAGED_INITIAL_BLOCKS: usize = 3;
const PAGED_SPARE_BLOCKS: usize = 3;
const PAGED_ALL_BLOCKS: usize = PAGED_INITIAL_BLOCKS + PAGED_SPARE_BLOCKS;
const FLASH_F16_TOLERANCE: f32 = 2e-4;
const F32_TOLERANCE: f32 = 1e-5;

fn qwen2moe_fixture() -> PathBuf {
    support::fixture_path("FORGE_TEST_MODEL_QWEN2MOE", support::TINY_QWEN2MOE)
}

fn load_qwen2moe() -> Model {
    set_log_quiet(true);
    let mut options = ModelOptions::default().without_cpu_weight_repacking();
    options.load_mode = ModelLoadMode::MmapNoPrefetch;
    Model::load_with_options(&qwen2moe_fixture(), &options).expect("tiny-qwen2moe loads")
}

fn options_for(paged: bool, flash: FlashAttnType, dtype: DType) -> ContextOptions {
    let mut options = ContextOptions::default();
    options.n_ctx = 64;
    options.n_threads = 1;
    options.n_threads_batch = 1;
    options.n_batch = 16;
    options.n_ubatch = 16;
    options.n_seq_max = 1;
    options.flash_attn = flash;
    options.type_k = dtype;
    options.type_v = dtype;
    options.paged_kv = paged;
    options
}

fn decode_step(context: &mut Context, vocab: u32, tokens: &[u32], start_position: u32) -> Vec<f32> {
    let mut builder = BatchBuilder::new(vocab);
    for (index, &token) in tokens.iter().enumerate() {
        builder
            .push(
                token,
                start_position + index as u32,
                index + 1 == tokens.len(),
            )
            .expect("push token");
    }
    context
        .decode(&builder.build().expect("batch"))
        .expect("decode");
    let logits = context
        .logits((tokens.len() - 1) as u32)
        .expect("logits")
        .values()
        .to_vec();
    assert!(
        logits.iter().all(|value| value.is_finite()),
        "non-finite logits"
    );
    logits
}

fn max_abs_diff(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn read_tensor(model: &Model, name: &str, len: usize, offset: u64) -> Vec<u8> {
    let mut bytes = vec![0u8; len];
    model
        .read_tensor_bytes(name, offset, &mut bytes)
        .unwrap_or_else(|error| panic!("read {name}: {error}"));
    bytes
}

fn dense_tensor_bytes(model: &Model, name: &str) -> Vec<u8> {
    let info = model
        .tensor_storage()
        .expect("tensor storage")
        .into_iter()
        .find(|info| info.name == name)
        .unwrap_or_else(|| panic!("dense tensor {name}"));
    read_tensor(model, name, info.tensor_bytes as usize, 0)
}

fn paged_layout(model: &Model, format: PagedKvFormat) -> PagedKvLayout {
    let n_layer = model.n_layer().unwrap();
    let n_head = model.n_head().unwrap();
    let n_kv_head = model.n_head_kv().unwrap();
    let head_dim = model.n_embd().unwrap() / n_head;
    PagedKvLayout::new(
        format,
        n_layer,
        n_kv_head,
        head_dim,
        head_dim,
        PAGED_BLOCK_TOKENS,
    )
    .expect("qwen2moe paged layout")
}

struct PagedState {
    layout: PagedKvLayout,
    all_ids: Vec<PagedKvBlockId>,
    initial_ids: Vec<PagedKvBlockId>,
    spare_ids: Vec<PagedKvBlockId>,
}

fn install_paged(context: &mut Context, model: &Model, format: PagedKvFormat) -> PagedState {
    let layout = paged_layout(model, format);
    context
        .paged_kv_configure(&layout)
        .expect("configure paged KV");
    let all_ids: Vec<PagedKvBlockId> = (0..PAGED_ALL_BLOCKS)
        .map(|index| PagedKvBlockId::new(PAGED_BLOCK_BASE + index as u64))
        .collect();
    let blocks: Vec<PagedKvExecutionBlock> = all_ids
        .iter()
        .map(|id| {
            PagedKvExecutionBlock::zeroed(*id, PAGED_BLOCK_GENERATION, false, &layout)
                .expect("paged block")
        })
        .collect();
    context
        .paged_kv_register_blocks(blocks)
        .expect("register blocks");
    let initial_ids = all_ids[..PAGED_INITIAL_BLOCKS].to_vec();
    let spare_ids = all_ids[PAGED_INITIAL_BLOCKS..].to_vec();
    context
        .paged_kv_set_sequence(0, 1, 0, &initial_ids, 0)
        .expect("bind initial sequence table");
    PagedState {
        layout,
        all_ids,
        initial_ids,
        spare_ids,
    }
}

fn cleanup_paged(context: &mut Context, state: &PagedState) {
    context.synchronize();
    if let Ok(info) = context.paged_kv_sequence_info(0) {
        context
            .paged_kv_remove_sequence(0, info.generation)
            .expect("remove sequence");
    }
    for id in &state.all_ids {
        context
            .paged_kv_unregister_block(*id, PAGED_BLOCK_GENERATION)
            .expect("unregister paged block");
    }
    let _ = &state.layout;
    let _ = &state.initial_ids;
    let _ = &state.spare_ids;
}

#[derive(Debug, Clone)]
struct PendingResource {
    id: u64,
    generation: u64,
    name: String,
    expert: u32,
}

#[derive(Debug, Clone)]
struct ReleaseRecord {
    layer: u32,
    window: u64,
    outcome: ExpertWindowOutcome,
    resources: usize,
    total_consume: u64,
    copied_bytes: u64,
}

#[derive(Clone)]
struct HandlerConfig {
    corrupt_layer: Option<u32>,
    fail_layer: Option<u32>,
    fail_after_bind_layer: Option<u32>,
    duplicate_window_layer: Option<u32>,
    fail_release_layer: Option<u32>,
    manual_cleanup: bool,
}

impl Default for HandlerConfig {
    fn default() -> Self {
        Self {
            corrupt_layer: None,
            fail_layer: None,
            fail_after_bind_layer: None,
            duplicate_window_layer: None,
            fail_release_layer: None,
            manual_cleanup: true,
        }
    }
}

struct ExpertCore {
    model: Model,
    tensors_by_layer: BTreeMap<u32, Vec<(String, usize)>>,
    config: HandlerConfig,
    next_resource: u64,
    next_window: u64,
    last_window: u64,
    pending: BTreeMap<u64, Vec<PendingResource>>,
    releases: Vec<ReleaseRecord>,
    registered_calls: usize,
    bind_calls: usize,
}

struct DynamicExpertHandler {
    core: Rc<RefCell<ExpertCore>>,
}

impl StreamingExpertHandler for DynamicExpertHandler {
    fn on_expert_demand(
        &mut self,
        execution: &mut StreamingExecution<'_>,
        request: &ExpertDemandRequest,
    ) -> Result<u64, String> {
        let mut core = self.core.borrow_mut();
        if core.config.fail_layer == Some(request.layer) {
            return Err("injected demand failure".to_string());
        }
        let names = core
            .tensors_by_layer
            .get(&request.layer)
            .cloned()
            .unwrap_or_default();
        let corrupt = core.config.corrupt_layer == Some(request.layer);
        let mut pending = Vec::new();
        for &expert in &request.unique_experts {
            for (name, slice_bytes) in &names {
                let id = core.next_resource;
                core.next_resource += 1;
                let mut buffer =
                    StreamingHostBuffer::zeroed(*slice_bytes).map_err(|e| e.to_string())?;
                if !corrupt {
                    core.model
                        .read_tensor_bytes(
                            name,
                            u64::from(expert) * *slice_bytes as u64,
                            buffer.as_mut_slice(),
                        )
                        .map_err(|e| format!("read {name} expert {expert}: {e}"))?;
                }
                execution
                    .register_expert_buffer(id, 1, name, expert, buffer)
                    .map_err(|e| e.to_string())?;
                execution
                    .bind_expert_resource(id, 1, 0)
                    .map_err(|e| e.to_string())?;
                core.registered_calls += 1;
                core.bind_calls += 1;
                pending.push(PendingResource {
                    id,
                    generation: 1,
                    name: name.clone(),
                    expert,
                });
            }
        }
        if core.config.fail_after_bind_layer == Some(request.layer) {
            return Err("injected demand failure after binding".to_string());
        }
        let duplicate = core.config.duplicate_window_layer == Some(request.layer);
        let window = if duplicate {
            core.last_window
        } else {
            let window = core.next_window;
            core.next_window += 1;
            core.last_window = window;
            window
        };
        if !duplicate {
            core.pending.insert(window, pending);
        }
        Ok(window)
    }

    fn on_expert_release(
        &mut self,
        execution: &mut StreamingExecution<'_>,
        request: &ExpertReleaseRequest,
    ) -> Result<(), String> {
        let mut core = self.core.borrow_mut();
        let pending = core
            .pending
            .remove(&request.window_id)
            .ok_or_else(|| format!("unknown window {}", request.window_id))?;
        if core.config.fail_release_layer == Some(request.layer) {
            return Err("injected release failure".to_string());
        }
        let observations = execution
            .resources(Some(StreamingResourceKind::Expert))
            .map_err(|e| e.to_string())?;
        let mut total_consume = 0u64;
        let mut copied_bytes = 0u64;
        for item in &pending {
            let obs = observations
                .iter()
                .find(|obs| obs.resource_id == item.id)
                .ok_or_else(|| format!("missing resource {}", item.id))?;
            if obs.resource_generation != item.generation
                || obs.tensor_name != item.name
                || obs.expert != Some(item.expert)
                || obs.placement != StreamingPlacement::ExternalHost
            {
                return Err(format!("resource identity mismatch {}", item.id));
            }
            if obs.consume_count == 0 {
                return Err(format!("resource {} not natively consumed", item.id));
            }
            total_consume += obs.consume_count;
            copied_bytes += obs.copied_bytes;
        }
        if core.config.manual_cleanup {
            for item in &pending {
                execution
                    .unbind_resource(StreamingResourceKind::Expert, item.id, item.generation, 0)
                    .map_err(|e| e.to_string())?;
                execution
                    .unregister_resource(StreamingResourceKind::Expert, item.id, item.generation, 0)
                    .map_err(|e| e.to_string())?;
            }
        }
        core.releases.push(ReleaseRecord {
            layer: request.layer,
            window: request.window_id,
            outcome: request.outcome,
            resources: pending.len(),
            total_consume,
            copied_bytes,
        });
        Ok(())
    }
}

fn install_handler(
    context: &mut Context,
    model: &Model,
    config: HandlerConfig,
) -> Rc<RefCell<ExpertCore>> {
    let mut tensors_by_layer: BTreeMap<u32, Vec<(String, usize)>> = BTreeMap::new();
    for tensor in model.expert_tensors().expect("expert tensors") {
        if tensor.kind != ExpertTensorKind::Routed || !tensor.bindable {
            continue;
        }
        let Some(layer) = tensor.layer else {
            continue;
        };
        tensors_by_layer
            .entry(layer)
            .or_default()
            .push((tensor.name, tensor.slice_bytes as usize));
    }
    assert_eq!(
        tensors_by_layer.len(),
        2,
        "tiny-qwen2moe has two MoE layers"
    );
    for names in tensors_by_layer.values() {
        assert_eq!(names.len(), 3, "each MoE layer has 3 routed tensors");
    }
    let core = Rc::new(RefCell::new(ExpertCore {
        model: model.clone(),
        tensors_by_layer,
        config,
        next_resource: 10_000,
        next_window: 1,
        last_window: 0,
        pending: BTreeMap::new(),
        releases: Vec::new(),
        registered_calls: 0,
        bind_calls: 0,
    }));
    context
        .set_streaming_expert_demand_handler(Box::new(DynamicExpertHandler {
            core: Rc::clone(&core),
        }))
        .expect("install streaming handler");
    core
}

#[derive(Clone, Copy, Debug)]
struct Combination {
    dense: bool,
    experts: bool,
    paged: bool,
    dense_zeroed: bool,
    expert_corrupt_layer: Option<u32>,
}

impl Combination {
    const fn new(dense: bool, experts: bool, paged: bool) -> Self {
        Self {
            dense,
            experts,
            paged,
            dense_zeroed: false,
            expert_corrupt_layer: None,
        }
    }
}

struct LiveCombo {
    dense_id: Option<(u64, u64)>,
    handler: Option<Rc<RefCell<ExpertCore>>>,
    paged: Option<PagedState>,
}

struct ComboLogits {
    prompt: Vec<f32>,
    next: Vec<f32>,
    next2: Vec<f32>,
}

fn open_combo(
    model: &Model,
    combo: Combination,
    flash: FlashAttnType,
    dtype: DType,
) -> (Context, LiveCombo) {
    let vocab = model.vocab_size().expect("vocab");
    let mut context = Context::open(model, &options_for(combo.paged, flash, dtype))
        .expect("open combination context");
    let paged = combo.paged.then(|| {
        install_paged(
            &mut context,
            model,
            PagedKvFormat::from_dtype(dtype).expect("paged format"),
        )
    });
    let dense_id = combo.dense.then(|| {
        let mut bytes = dense_tensor_bytes(model, DENSE_TENSOR);
        if combo.dense_zeroed {
            bytes.fill(0);
        }
        context
            .streaming_register_dense_buffer(
                DENSE_ID,
                DENSE_GENERATION,
                DENSE_TENSOR,
                StreamingHostBuffer::from_bytes(&bytes).expect("aligned dense buffer"),
            )
            .expect("register dense");
        context
            .streaming_bind_dense_buffer(DENSE_ID, DENSE_GENERATION, 0)
            .expect("bind dense");
        (DENSE_ID, DENSE_GENERATION)
    });
    let handler = combo.experts.then(|| {
        install_handler(
            &mut context,
            model,
            HandlerConfig {
                corrupt_layer: combo.expert_corrupt_layer,
                ..HandlerConfig::default()
            },
        )
    });
    let _ = vocab;
    (
        context,
        LiveCombo {
            dense_id,
            handler,
            paged,
        },
    )
}

fn decode_prompt_and_next(context: &mut Context, vocab: u32) -> ComboLogits {
    let prompt = decode_step(context, vocab, &[1, 5, 6], 0);
    context.synchronize();
    let next = decode_step(context, vocab, &[7], 3);
    context.synchronize();
    let next2 = decode_step(context, vocab, &[8], 4);
    context.synchronize();
    ComboLogits {
        prompt,
        next,
        next2,
    }
}

fn assert_combo_observations(
    context: &Context,
    combo: Combination,
    live: &LiveCombo,
    expected_tokens: u64,
) {
    let state = context.streaming_state().expect("streaming state");
    assert_eq!(state.total_copy_bytes, 0);
    assert!(!state.inflight);
    assert!(state.synchronized);
    assert_eq!(state.active_windows, 0);
    assert_eq!(state.bound_expert_resources, 0);
    assert_eq!(state.registered_expert_resources, 0);
    let resources = context.streaming_resources(None).expect("resources");
    for resource in &resources {
        assert_eq!(resource.copied_bytes, 0);
        assert_eq!(resource.placement, StreamingPlacement::ExternalHost);
    }

    if combo.dense {
        assert_eq!(state.registered_dense_resources, 1);
        assert_eq!(state.bound_dense_resources, 1);
        assert!(state.total_dense_consumptions > 0);
        let dense = resources
            .iter()
            .find(|item| item.kind == StreamingResourceKind::Dense)
            .expect("dense observation");
        assert_eq!(dense.resource_id, DENSE_ID);
        assert_eq!(dense.resource_generation, DENSE_GENERATION);
        assert_eq!(dense.tensor_name, DENSE_TENSOR);
        assert!(dense.bound);
        assert!(dense.consume_count > 0);
        assert_eq!(dense.copied_bytes, 0);
        assert!(dense.byte_size > 0);
    } else {
        assert_eq!(state.registered_dense_resources, 0);
        assert_eq!(state.bound_dense_resources, 0);
        assert!(resources
            .iter()
            .all(|item| item.kind != StreamingResourceKind::Dense));
    }

    if combo.experts {
        let core = live.handler.as_ref().expect("handler");
        let core_ref = core.borrow();
        assert_eq!(core_ref.pending.len(), 0);
        assert!(!core_ref.releases.is_empty());
        assert!(core_ref.registered_calls > 0);
        assert_eq!(core_ref.registered_calls, core_ref.bind_calls);
        for release in &core_ref.releases {
            assert_eq!(release.outcome, ExpertWindowOutcome::Completed);
            assert!(release.window > 0);
            assert!(release.resources >= 3);
            assert_eq!(release.resources % 3, 0);
            assert!(release.total_consume >= release.resources as u64);
            assert_eq!(release.copied_bytes, 0);
        }
        let layers: std::collections::BTreeSet<u32> =
            core_ref.releases.iter().map(|r| r.layer).collect();
        assert_eq!(layers.len(), 2, "both MoE layers exercised");
        drop(core_ref);
        assert!(state.total_expert_consumptions > 0);
        assert!(resources
            .iter()
            .all(|item| item.kind != StreamingResourceKind::Expert));
    } else {
        assert!(live.handler.is_none());
        assert_eq!(state.total_expert_consumptions, 0);
    }

    if combo.paged {
        let paged_state = context.paged_kv_execution_state().expect("paged state");
        assert!(paged_state.native_attention_paged);
        assert_eq!(state.paged_registered_blocks, PAGED_ALL_BLOCKS as u32);
        assert_eq!(state.paged_active_sequences, 1);
        assert!(state.paged_block_reads > 0);
        assert_eq!(state.paged_token_writes, expected_tokens * 2);
        assert!(state.last_table_generation >= 1);
        let kv: Vec<_> = resources
            .iter()
            .filter(|item| item.kind == StreamingResourceKind::PagedKv)
            .collect();
        assert_eq!(kv.len(), PAGED_ALL_BLOCKS);
        for block in &kv {
            assert_eq!(block.copied_bytes, 0);
            assert_eq!(block.resource_generation, PAGED_BLOCK_GENERATION);
            assert!(block.read_count <= state.paged_block_reads);
            assert!(block.write_count <= state.paged_token_writes);
        }
        assert_eq!(
            kv.iter().map(|b| b.read_count).sum::<u64>(),
            state.paged_block_reads
        );
        assert_eq!(
            kv.iter().map(|b| b.write_count).sum::<u64>(),
            state.paged_token_writes
        );
        assert!(kv.iter().any(|b| b.read_count > 0));
        assert!(kv.iter().any(|b| b.write_count > 0));
    } else {
        assert_eq!(state.paged_registered_blocks, 0);
        assert_eq!(state.paged_active_sequences, 0);
        assert_eq!(state.paged_block_reads, 0);
        assert_eq!(state.paged_token_writes, 0);
        assert!(resources
            .iter()
            .all(|item| item.kind != StreamingResourceKind::PagedKv));
    }
}

fn cleanup_combo(context: &mut Context, live: LiveCombo) {
    context.synchronize();
    if live.handler.is_some() {
        context
            .clear_streaming_expert_demand_handler()
            .expect("clear streaming handler");
    }
    if let Some((id, generation)) = live.dense_id {
        context
            .streaming_unbind_resource(StreamingResourceKind::Dense, id, generation, 0)
            .expect("unbind dense");
        context
            .streaming_unregister_resource(StreamingResourceKind::Dense, id, generation, 0)
            .expect("unregister dense");
    }
    if let Some(paged) = live.paged {
        cleanup_paged(context, &paged);
    }
    let state = context.streaming_state().expect("state after cleanup");
    assert_eq!(state.registered_dense_resources, 0);
    assert_eq!(state.bound_dense_resources, 0);
    assert_eq!(state.registered_expert_resources, 0);
    assert_eq!(state.bound_expert_resources, 0);
    assert_eq!(state.paged_registered_blocks, 0);
    assert_eq!(state.paged_active_sequences, 0);
    assert_eq!(state.active_windows, 0);
    assert_eq!(state.total_copy_bytes, 0);
    if let Some(handler) = live.handler {
        let core = handler.borrow();
        assert_eq!(core.pending.len(), 0);
        assert!(core
            .releases
            .iter()
            .all(|release| release.outcome == ExpertWindowOutcome::Completed));
    }
}

fn baseline_logits(model: &Model, flash: FlashAttnType, dtype: DType, vocab: u32) -> ComboLogits {
    let mut baseline = Context::open(model, &options_for(false, flash, dtype))
        .expect("baseline contiguous context");
    decode_prompt_and_next(&mut baseline, vocab)
}

fn run_combination(
    model: &Model,
    combo: Combination,
    flash: FlashAttnType,
    dtype: DType,
) -> ComboLogits {
    let vocab = model.vocab_size().unwrap();
    let expected = baseline_logits(model, flash, dtype, vocab);
    let (mut context, live) = open_combo(model, combo, flash, dtype);
    let actual = decode_prompt_and_next(&mut context, vocab);
    let tolerance = if dtype == DType::F32 {
        F32_TOLERANCE
    } else {
        FLASH_F16_TOLERANCE
    };
    for (label, left, right) in [
        ("prompt", &expected.prompt, &actual.prompt),
        ("next", &expected.next, &actual.next),
        ("next2", &expected.next2, &actual.next2),
    ] {
        let diff = max_abs_diff(left, right);
        assert!(
            diff <= tolerance,
            "{combo:?} {dtype:?} {label} parity diff {diff} > {tolerance}"
        );
    }
    assert_combo_observations(&context, combo, &live, 5);
    cleanup_combo(&mut context, live);
    drop(context);
    actual
}

#[test]
fn matrix_01_dense_only() {
    let model = load_qwen2moe();
    let combo = Combination::new(true, false, false);
    let vocab = model.vocab_size().unwrap();
    let expected = baseline_logits(&model, FlashAttnType::Disabled, DType::F32, vocab);
    let (mut context, live) = open_combo(&model, combo, FlashAttnType::Disabled, DType::F32);
    let actual = decode_prompt_and_next(&mut context, vocab);
    let tolerance = F32_TOLERANCE;
    for (l, r) in [
        (&expected.prompt, &actual.prompt),
        (&expected.next, &actual.next),
        (&expected.next2, &actual.next2),
    ] {
        assert!(max_abs_diff(l, r) <= tolerance);
    }
    assert_combo_observations(&context, combo, &live, 5);
    cleanup_combo(&mut context, live);
    drop(context);

    // Zeroing the external dense buffer must change output and still proof
    // native consumption.
    let zero_combo = Combination {
        dense_zeroed: true,
        ..combo
    };
    let (mut zero_ctx, zero_live) =
        open_combo(&model, zero_combo, FlashAttnType::Disabled, DType::F32);
    let zero = decode_prompt_and_next(&mut zero_ctx, vocab);
    assert_combo_observations(&zero_ctx, zero_combo, &zero_live, 5);
    let diff = max_abs_diff(&expected.prompt, &zero.prompt);
    assert!(
        diff > 1e-6,
        "zeroed dense external matrix did not change dense-only logits ({diff})"
    );
    cleanup_combo(&mut zero_ctx, zero_live);
    drop(zero_ctx);
}

#[test]
fn matrix_02_experts_only() {
    let model = load_qwen2moe();
    let combo = Combination::new(false, true, false);
    let vocab = model.vocab_size().unwrap();
    let expected = baseline_logits(&model, FlashAttnType::Disabled, DType::F32, vocab);
    let (mut context, live) = open_combo(&model, combo, FlashAttnType::Disabled, DType::F32);
    let actual = decode_prompt_and_next(&mut context, vocab);
    for (l, r) in [
        (&expected.prompt, &actual.prompt),
        (&expected.next, &actual.next),
        (&expected.next2, &actual.next2),
    ] {
        assert!(max_abs_diff(l, r) <= F32_TOLERANCE);
    }
    assert_combo_observations(&context, combo, &live, 5);
    cleanup_combo(&mut context, live);
    drop(context);

    let corrupt_combo = Combination {
        expert_corrupt_layer: Some(0),
        ..combo
    };
    let (mut corrupt_ctx, corrupt_live) =
        open_combo(&model, corrupt_combo, FlashAttnType::Disabled, DType::F32);
    let corrupt = decode_prompt_and_next(&mut corrupt_ctx, vocab);
    assert_combo_observations(&corrupt_ctx, corrupt_combo, &corrupt_live, 5);
    let diff = max_abs_diff(&expected.prompt, &corrupt.prompt);
    assert!(
        diff > 1e-6,
        "zeroed external expert slices did not change expert-only logits ({diff})"
    );
    cleanup_combo(&mut corrupt_ctx, corrupt_live);
    drop(corrupt_ctx);
}

#[test]
fn matrix_03_paged_kv_only() {
    let model = load_qwen2moe();
    let combo = Combination::new(false, false, true);
    let vocab = model.vocab_size().unwrap();
    let expected = baseline_logits(&model, FlashAttnType::Disabled, DType::F32, vocab);
    let (mut context, live) = open_combo(&model, combo, FlashAttnType::Disabled, DType::F32);
    let actual = decode_prompt_and_next(&mut context, vocab);
    for (l, r) in [
        (&expected.prompt, &actual.prompt),
        (&expected.next, &actual.next),
        (&expected.next2, &actual.next2),
    ] {
        assert!(max_abs_diff(l, r) <= F32_TOLERANCE);
    }
    assert_combo_observations(&context, combo, &live, 5);
    cleanup_combo(&mut context, live);
    drop(context);

    // Replace the sequence table with zeroed spare blocks after the prompt
    // decode. The next-token attention reads those external blocks through
    // the native table; output must change versus the valid cached baseline.
    let (mut swap_ctx, swap_live) = open_combo(&model, combo, FlashAttnType::Disabled, DType::F32);
    let _prompt = decode_step(&mut swap_ctx, vocab, &[1, 5, 6], 0);
    swap_ctx.synchronize();
    let info = swap_ctx.paged_kv_sequence_info(0).unwrap();
    let paged = swap_live.paged.as_ref().expect("paged state");
    swap_ctx
        .paged_kv_set_sequence(
            0,
            info.generation + 1,
            info.generation,
            &paged.spare_ids,
            info.committed_tokens,
        )
        .unwrap();
    let swapped_next = decode_step(&mut swap_ctx, vocab, &[7], 3);
    swap_ctx.synchronize();
    let diff = max_abs_diff(&expected.next, &swapped_next);
    assert!(
        diff > 1e-6,
        "zeroed spare external paged blocks did not change attention output ({diff})"
    );
    let kv_state = swap_ctx.paged_kv_execution_state().unwrap();
    assert!(kv_state.total_block_reads > 0);
    cleanup_combo(&mut swap_ctx, swap_live);
    drop(swap_ctx);
}

#[test]
fn matrix_04_dense_and_experts() {
    let model = load_qwen2moe();
    let combo = Combination::new(true, true, false);
    run_combination(&model, combo, FlashAttnType::Disabled, DType::F32);
}

#[test]
fn matrix_05_dense_and_kv() {
    let model = load_qwen2moe();
    let combo = Combination::new(true, false, true);
    run_combination(&model, combo, FlashAttnType::Disabled, DType::F32);
}

#[test]
fn matrix_06_experts_and_kv() {
    let model = load_qwen2moe();
    let combo = Combination::new(false, true, true);
    run_combination(&model, combo, FlashAttnType::Disabled, DType::F32);
}

#[test]
fn matrix_07_dense_experts_and_kv_all_three() {
    let model = load_qwen2moe();
    let combo = Combination::new(true, true, true);
    for (flash, dtype, label) in [
        (FlashAttnType::Disabled, DType::F32, "f32-noflash"),
        (FlashAttnType::Enabled, DType::F16, "f16-flash"),
        (FlashAttnType::Disabled, DType::BF16, "bf16-noflash"),
    ] {
        eprintln!("all-three parity case {label}");
        run_combination(&model, combo, flash, dtype);
    }

    let vocab = model.vocab_size().unwrap();
    let expected = baseline_logits(&model, FlashAttnType::Disabled, DType::F32, vocab);

    // Independent dense zeroing while experts and paged KV remain externally
    // bound and natively consumed.
    let dense_zero = Combination {
        dense_zeroed: true,
        ..combo
    };
    let (mut dense_ctx, dense_live) =
        open_combo(&model, dense_zero, FlashAttnType::Disabled, DType::F32);
    let dense_logits = decode_prompt_and_next(&mut dense_ctx, vocab);
    assert_combo_observations(&dense_ctx, dense_zero, &dense_live, 5);
    let dense_diff = max_abs_diff(&expected.prompt, &dense_logits.prompt);
    assert!(
        dense_diff > 1e-6,
        "all-three dense zeroing did not change logits ({dense_diff})"
    );
    cleanup_combo(&mut dense_ctx, dense_live);
    drop(dense_ctx);

    // Independent expert zeroing while dense and paged KV remain external.
    let expert_zero = Combination {
        expert_corrupt_layer: Some(0),
        ..combo
    };
    let (mut expert_ctx, expert_live) =
        open_combo(&model, expert_zero, FlashAttnType::Disabled, DType::F32);
    let expert_logits = decode_prompt_and_next(&mut expert_ctx, vocab);
    assert_combo_observations(&expert_ctx, expert_zero, &expert_live, 5);
    let expert_diff = max_abs_diff(&expected.prompt, &expert_logits.prompt);
    assert!(
        expert_diff > 1e-6,
        "all-three expert zeroing did not change logits ({expert_diff})"
    );
    cleanup_combo(&mut expert_ctx, expert_live);
    drop(expert_ctx);

    // Independent external KV zeroing by swapping to spare zeroed blocks after
    // prompt decode, with dense and expert resources still external.
    let (mut kv_ctx, kv_live) = open_combo(&model, combo, FlashAttnType::Disabled, DType::F32);
    let _prompt = decode_step(&mut kv_ctx, vocab, &[1, 5, 6], 0);
    kv_ctx.synchronize();
    let info = kv_ctx.paged_kv_sequence_info(0).unwrap();
    let paged = kv_live.paged.as_ref().expect("paged state");
    kv_ctx
        .paged_kv_set_sequence(
            0,
            info.generation + 1,
            info.generation,
            &paged.spare_ids,
            info.committed_tokens,
        )
        .unwrap();
    let kv_next = decode_step(&mut kv_ctx, vocab, &[7], 3);
    kv_ctx.synchronize();
    let kv_diff = max_abs_diff(&expected.next, &kv_next);
    assert!(
        kv_diff > 1e-6,
        "all-three KV zeroing did not change attention logits ({kv_diff})"
    );
    let state = kv_ctx.streaming_state().unwrap();
    assert!(state.total_dense_consumptions > 0);
    assert!(state.total_expert_consumptions > 0);
    assert!(state.paged_block_reads > 0);
    assert_eq!(state.total_copy_bytes, 0);
    cleanup_combo(&mut kv_ctx, kv_live);
    drop(kv_ctx);
    eprintln!(
        "all-three independent corruption diffs: dense={dense_diff:.9} expert={expert_diff:.9} kv={kv_diff:.9}"
    );
}

fn prompt_batch(tokens: &[u32], start: u32, vocab: u32) -> forge_core::Batch {
    let mut builder = BatchBuilder::new(vocab);
    for (index, &token) in tokens.iter().enumerate() {
        builder
            .push(token, start + index as u32, index + 1 == tokens.len())
            .unwrap();
    }
    builder.build().unwrap()
}

fn assert_prompt_parity(expected: &[f32], actual: &[f32], tolerance: f32, label: &str) {
    let diff = max_abs_diff(expected, actual);
    assert!(diff <= tolerance, "{label}: logits differ by {diff}");
}

fn probe_prompt_logits(model: &Model) -> Vec<f32> {
    let vocab = model.vocab_size().unwrap();
    let mut probe = Context::open(
        model,
        &options_for(false, FlashAttnType::Disabled, DType::F32),
    )
    .unwrap();
    decode_step(&mut probe, vocab, &[1, 5, 6], 0)
}

#[test]
fn lifecycle_atomic_dense_replacement_and_failed_replacement() {
    let model = load_qwen2moe();
    let vocab = model.vocab_size().unwrap();
    let expected = decode_step(
        &mut Context::open(
            &model,
            &options_for(false, FlashAttnType::Disabled, DType::F32),
        )
        .unwrap(),
        vocab,
        &[1, 5, 6],
        0,
    );
    let bytes = dense_tensor_bytes(&model, DENSE_TENSOR);
    let mut context = Context::open(
        &model,
        &options_for(false, FlashAttnType::Disabled, DType::F32),
    )
    .unwrap();
    context
        .streaming_register_dense_buffer(
            810,
            1,
            DENSE_TENSOR,
            StreamingHostBuffer::from_bytes(&bytes).unwrap(),
        )
        .unwrap();
    let first = context.streaming_bind_dense_buffer(810, 1, 0).unwrap();
    let got = probe_prompt_logits(&model);
    assert_prompt_parity(&expected, &got, F32_TOLERANCE, "first dense bind");

    context
        .streaming_register_dense_buffer(
            811,
            1,
            DENSE_TENSOR,
            StreamingHostBuffer::from_bytes(&bytes).unwrap(),
        )
        .unwrap();
    let stale = context
        .streaming_bind_dense_buffer(811, 1, first.binding_generation + 17)
        .unwrap_err();
    assert!(matches!(stale, StreamingError::StaleGeneration));

    // A stale resource generation must also fail without disturbing 810.
    let stale_resource = context.streaming_bind_dense_buffer(811, 2, 0).unwrap_err();
    assert!(matches!(stale_resource, StreamingError::StaleGeneration));
    let resources = context
        .streaming_resources(Some(StreamingResourceKind::Dense))
        .unwrap();
    let old = resources.iter().find(|r| r.resource_id == 810).unwrap();
    let candidate = resources.iter().find(|r| r.resource_id == 811).unwrap();
    assert!(old.bound);
    assert!(old.consume_count > 0);
    assert!(!candidate.bound);
    assert_eq!(candidate.consume_count, 0);
    let got_after_failure = probe_prompt_logits(&model);
    assert_prompt_parity(
        &expected,
        &got_after_failure,
        F32_TOLERANCE,
        "binding intact after failed replacement",
    );

    // Failed new registration (invalid size) leaves the active binding intact.
    let short = StreamingHostBuffer::zeroed(bytes.len() - 1).unwrap();
    assert!(matches!(
        context.streaming_register_dense_buffer(812, 1, DENSE_TENSOR, short),
        Err(StreamingError::SizeMismatch(_))
    ));
    assert!(
        context
            .streaming_resources(Some(StreamingResourceKind::Dense))
            .unwrap()
            .iter()
            .find(|r| r.resource_id == 810)
            .unwrap()
            .bound
    );

    let current = context.streaming_state().unwrap().model_binding_generation;
    let replaced = context
        .streaming_bind_dense_buffer(811, 1, current)
        .unwrap();
    assert_eq!(replaced.bound_count, 1);
    assert_eq!(replaced.replaced_count, 1);
    assert_eq!(replaced.copied_bytes, 0);
    assert!(replaced.binding_generation > current);
    let resources = context
        .streaming_resources(Some(StreamingResourceKind::Dense))
        .unwrap();
    assert!(
        !resources
            .iter()
            .find(|r| r.resource_id == 810)
            .unwrap()
            .bound
    );
    let new_active = resources.iter().find(|r| r.resource_id == 811).unwrap();
    assert!(new_active.bound);
    assert_eq!(new_active.consume_count, 0);
    let got_replaced = probe_prompt_logits(&model);
    assert_prompt_parity(&expected, &got_replaced, F32_TOLERANCE, "replacement bind");
    let new_active = context
        .streaming_resources(Some(StreamingResourceKind::Dense))
        .unwrap()
        .into_iter()
        .find(|r| r.resource_id == 811)
        .unwrap();
    assert!(new_active.consume_count > 0);

    context.synchronize();
    context
        .streaming_unbind_resource(StreamingResourceKind::Dense, 811, 1, 0)
        .unwrap();
    context
        .streaming_unregister_resource(StreamingResourceKind::Dense, 811, 1, 0)
        .unwrap();
    context
        .streaming_unregister_resource(StreamingResourceKind::Dense, 810, 1, 0)
        .unwrap();
    let state = context.streaming_state().unwrap();
    assert_eq!(state.registered_dense_resources, 0);
    assert_eq!(state.bound_dense_resources, 0);
    assert_eq!(state.total_copy_bytes, 0);
    assert!(matches!(
        context.streaming_unregister_resource(StreamingResourceKind::Dense, 810, 1, 0),
        Err(StreamingError::NotFound(_))
    ));
}

#[test]
fn lifecycle_resource_identifier_reuse_and_stale_handles() {
    let model = load_qwen2moe();
    let vocab = model.vocab_size().unwrap();
    let mut baseline = Context::open(
        &model,
        &options_for(false, FlashAttnType::Disabled, DType::F32),
    )
    .unwrap();
    let expected = decode_step(&mut baseline, vocab, &[1, 5, 6], 0);
    drop(baseline);

    let bytes = dense_tensor_bytes(&model, DENSE_TENSOR);
    let mut context = Context::open(
        &model,
        &options_for(false, FlashAttnType::Disabled, DType::F32),
    )
    .unwrap();
    context
        .streaming_register_dense_buffer(
            820,
            4,
            DENSE_TENSOR,
            StreamingHostBuffer::from_bytes(&bytes).unwrap(),
        )
        .unwrap();
    context.streaming_bind_dense_buffer(820, 4, 0).unwrap();
    let got = probe_prompt_logits(&model);
    assert_prompt_parity(&expected, &got, F32_TOLERANCE, "first generation of id 820");
    let current = context.streaming_state().unwrap().model_binding_generation;
    context
        .streaming_unbind_resource(StreamingResourceKind::Dense, 820, 4, current)
        .unwrap();
    let removed = context
        .streaming_unregister_resource(StreamingResourceKind::Dense, 820, 4, 0)
        .unwrap();
    assert_eq!(removed.removed_count, 1);
    assert_eq!(removed.released_bytes, bytes.len() as u64);
    assert!(matches!(
        context.streaming_bind_dense_buffer(820, 4, 0),
        Err(StreamingError::NotFound(_))
    ));
    assert!(matches!(
        context.streaming_unbind_resource(StreamingResourceKind::Dense, 820, 4, 0),
        Err(StreamingError::NotFound(_))
    ));
    assert!(matches!(
        context.streaming_unregister_resource(StreamingResourceKind::Dense, 820, 4, 0),
        Err(StreamingError::NotFound(_))
    ));

    // Reuse the same id with a new generation and zeroed bytes. Old generation
    // handles stay invalid, the new resource is consumed, and output changes.
    context
        .streaming_register_dense_buffer(
            820,
            5,
            DENSE_TENSOR,
            StreamingHostBuffer::zeroed(bytes.len()).unwrap(),
        )
        .unwrap();
    let obs = context
        .streaming_resources(Some(StreamingResourceKind::Dense))
        .unwrap()
        .into_iter()
        .find(|item| item.resource_id == 820)
        .unwrap();
    assert_eq!(obs.resource_generation, 5);
    assert!(!obs.bound);
    assert!(matches!(
        context.streaming_bind_dense_buffer(820, 4, 0),
        Err(StreamingError::StaleGeneration)
    ));
    context.streaming_bind_dense_buffer(820, 5, 0).unwrap();
    let zeroed = probe_prompt_logits(&model);
    let diff = max_abs_diff(&expected, &zeroed);
    assert!(
        diff > 1e-6,
        "reused id did not use new external bytes ({diff})"
    );
    let obs = context
        .streaming_resources(Some(StreamingResourceKind::Dense))
        .unwrap()
        .into_iter()
        .find(|item| item.resource_id == 820)
        .unwrap();
    assert!(obs.bound);
    assert!(obs.consume_count > 0);
    assert_eq!(obs.copied_bytes, 0);
    context.synchronize();
    context
        .streaming_unbind_resource(StreamingResourceKind::Dense, 820, 5, 0)
        .unwrap();
    context
        .streaming_unregister_resource(StreamingResourceKind::Dense, 820, 5, 0)
        .unwrap();
    assert_eq!(
        context
            .streaming_state()
            .unwrap()
            .registered_dense_resources,
        0
    );
}

#[test]
fn lifecycle_shared_model_resources_and_multicontext_busy() {
    let model = load_qwen2moe();
    let vocab = model.vocab_size().unwrap();
    let mut baseline = Context::open(
        &model,
        &options_for(false, FlashAttnType::Disabled, DType::F32),
    )
    .unwrap();
    let expected_prompt = decode_step(&mut baseline, vocab, &[1, 5, 6], 0);
    let expected_next = decode_step(&mut baseline, vocab, &[7], 3);
    drop(baseline);

    let bytes = dense_tensor_bytes(&model, DENSE_TENSOR);
    let mut ctx_a = Context::open(
        &model,
        &options_for(false, FlashAttnType::Disabled, DType::F32),
    )
    .unwrap();
    ctx_a
        .streaming_register_dense_buffer(
            830,
            1,
            DENSE_TENSOR,
            StreamingHostBuffer::from_bytes(&bytes).unwrap(),
        )
        .unwrap();
    ctx_a.streaming_bind_dense_buffer(830, 1, 0).unwrap();

    let mut ctx_b = Context::open(
        &model,
        &options_for(false, FlashAttnType::Disabled, DType::F32),
    )
    .unwrap();
    let b_prompt = decode_step(&mut ctx_b, vocab, &[1, 5, 6], 0);
    ctx_b.synchronize();
    assert_prompt_parity(&expected_prompt, &b_prompt, F32_TOLERANCE, "shared prompt");
    let b_resources = ctx_b
        .streaming_resources(Some(StreamingResourceKind::Dense))
        .unwrap();
    let shared = b_resources.iter().find(|r| r.resource_id == 830).unwrap();
    assert!(shared.bound);
    assert!(shared.consume_count > 0);
    assert_eq!(shared.copied_bytes, 0);

    // Keep ctx_a in flight (decode returns before synchronize). Mutations from
    // ctx_b must be rejected without altering the binding.
    ctx_a.decode(&prompt_batch(&[1, 5, 6], 0, vocab)).unwrap();
    let in_flight = ctx_a.lifetime_state().unwrap();
    assert!(
        in_flight.inflight,
        "decode must leave the execution gate held until synchronize"
    );
    let mut new_buffer = StreamingHostBuffer::from_bytes(&bytes).unwrap();
    new_buffer.as_mut_slice()[0] ^= 1;
    assert!(matches!(
        ctx_b.streaming_register_dense_buffer(831, 1, DENSE_TENSOR, new_buffer),
        Err(StreamingError::Busy)
    ));
    assert!(matches!(
        ctx_b.streaming_bind_dense_buffer(830, 1, 0),
        Err(StreamingError::Busy)
    ));
    assert!(matches!(
        ctx_b.streaming_unbind_resource(StreamingResourceKind::Dense, 830, 1, 0),
        Err(StreamingError::Busy)
    ));
    assert!(matches!(
        ctx_b.streaming_unregister_resource(StreamingResourceKind::Dense, 830, 1, 0),
        Err(StreamingError::Busy)
    ));

    // A second context can still read the shared immutable external buffer
    // while the first context's graph is in flight.
    let b_next = decode_step(&mut ctx_b, vocab, &[7], 3);
    ctx_b.synchronize();
    assert_prompt_parity(
        &expected_next,
        &b_next,
        F32_TOLERANCE,
        "concurrent shared read",
    );
    ctx_a
        .decode(&prompt_batch(&[7], 3, vocab))
        .expect("ctx_a next token");
    ctx_a.synchronize();
    let a_logits = ctx_a.logits(0).unwrap().values().to_vec();
    assert_prompt_parity(&expected_next, &a_logits, F32_TOLERANCE, "ctx_a next token");
    let state = ctx_b.streaming_state().unwrap();
    assert_eq!(state.registered_dense_resources, 1);
    assert_eq!(state.bound_dense_resources, 1);
    assert!(state.total_dense_consumptions > 0);
    assert_eq!(state.total_copy_bytes, 0);

    ctx_b.synchronize();
    ctx_a
        .streaming_unbind_resource(StreamingResourceKind::Dense, 830, 1, 0)
        .unwrap();
    ctx_a
        .streaming_unregister_resource(StreamingResourceKind::Dense, 830, 1, 0)
        .unwrap();
    let state_b = ctx_b.streaming_state().unwrap();
    assert_eq!(state_b.registered_dense_resources, 0);
    assert_eq!(state_b.bound_dense_resources, 0);
}

#[test]
fn lifecycle_context_shutdown_inflight_and_paged_state() {
    let model = load_qwen2moe();
    let vocab = model.vocab_size().unwrap();
    let mut baseline = Context::open(
        &model,
        &options_for(false, FlashAttnType::Disabled, DType::F32),
    )
    .unwrap();
    let expected = decode_step(&mut baseline, vocab, &[1, 5, 6], 0);
    drop(baseline);

    let bytes = dense_tensor_bytes(&model, DENSE_TENSOR);
    let mut first = Context::open(
        &model,
        &options_for(false, FlashAttnType::Disabled, DType::F32),
    )
    .unwrap();
    first
        .streaming_register_dense_buffer(
            840,
            1,
            DENSE_TENSOR,
            StreamingHostBuffer::from_bytes(&bytes).unwrap(),
        )
        .unwrap();
    first.streaming_bind_dense_buffer(840, 1, 0).unwrap();
    let got = decode_step(&mut first, vocab, &[1, 5, 6], 0);
    assert_prompt_parity(&expected, &got, F32_TOLERANCE, "before dense context drop");
    // Drop without calling synchronize: native teardown synchronizes while
    // the model-owned external buffer remains alive.
    drop(first);

    let mut second = Context::open(
        &model,
        &options_for(false, FlashAttnType::Disabled, DType::F32),
    )
    .unwrap();
    let after_drop = decode_step(&mut second, vocab, &[1, 5, 6], 0);
    assert_prompt_parity(
        &expected,
        &after_drop,
        F32_TOLERANCE,
        "after dense context drop",
    );
    let obs = second
        .streaming_resources(Some(StreamingResourceKind::Dense))
        .unwrap()
        .into_iter()
        .find(|item| item.resource_id == 840)
        .unwrap();
    assert!(obs.bound);
    assert!(obs.consume_count > 0);
    second
        .streaming_unbind_resource(StreamingResourceKind::Dense, 840, 1, 0)
        .unwrap();
    second
        .streaming_unregister_resource(StreamingResourceKind::Dense, 840, 1, 0)
        .unwrap();
    drop(second);

    // Paged-KV context shutdown with an active sequence and registered
    // external blocks drops native state before Rust block buffers.
    let mut paged = Context::open(
        &model,
        &options_for(true, FlashAttnType::Disabled, DType::F32),
    )
    .unwrap();
    let _paged_state = install_paged(&mut paged, &model, PagedKvFormat::F32);
    let paged_got = decode_step(&mut paged, vocab, &[1, 5, 6], 0);
    assert_prompt_parity(&expected, &paged_got, F32_TOLERANCE, "paged before drop");
    drop(paged);

    let mut after_paged = Context::open(
        &model,
        &options_for(false, FlashAttnType::Disabled, DType::F32),
    )
    .unwrap();
    let after_paged_got = decode_step(&mut after_paged, vocab, &[1, 5, 6], 0);
    assert_prompt_parity(
        &expected,
        &after_paged_got,
        F32_TOLERANCE,
        "after paged context drop",
    );
    let state = after_paged.streaming_state().unwrap();
    assert_eq!(state.registered_dense_resources, 0);
    assert_eq!(state.registered_expert_resources, 0);
    assert_eq!(state.paged_registered_blocks, 0);
}

#[test]
fn lifecycle_callback_failure_release_failure_cleanup_and_retry() {
    let model = load_qwen2moe();
    let vocab = model.vocab_size().unwrap();
    let mut baseline = Context::open(
        &model,
        &options_for(false, FlashAttnType::Disabled, DType::F32),
    )
    .unwrap();
    let expected = decode_step(&mut baseline, vocab, &[1, 5, 6], 0);
    drop(baseline);

    // Layer-1 failure after layer-0 completed (layer-0 resources are already
    // released) and while layer-1 resources were registered/bound in the
    // callback: the Rust trampoline must roll back layer-1 resources.
    let mut failing = Context::open(
        &model,
        &options_for(false, FlashAttnType::Disabled, DType::F32),
    )
    .unwrap();
    let failing_core = install_handler(
        &mut failing,
        &model,
        HandlerConfig {
            fail_after_bind_layer: Some(1),
            ..HandlerConfig::default()
        },
    );
    assert!(failing.decode(&prompt_batch(&[1, 5, 6], 0, vocab)).is_err());
    let core_ref = failing_core.borrow();
    assert_eq!(core_ref.pending.len(), 0);
    assert!(core_ref.registered_calls >= 9);
    assert!(core_ref
        .releases
        .iter()
        .all(|release| release.outcome == ExpertWindowOutcome::Completed
            && release.resources >= 3
            && release.total_consume >= release.resources as u64));
    drop(core_ref);
    let state = failing.streaming_state().unwrap();
    assert_eq!(state.registered_expert_resources, 0);
    assert_eq!(state.bound_expert_resources, 0);
    assert_eq!(state.active_windows, 0);
    assert_eq!(state.total_copy_bytes, 0);
    assert!(failing.expert_bindings().unwrap().is_empty());
    failing.clear_streaming_expert_demand_handler().unwrap();
    let got = decode_step(&mut failing, vocab, &[1, 5, 6], 0);
    assert_prompt_parity(
        &expected,
        &got,
        F32_TOLERANCE,
        "retry after layer-1 failure",
    );
    drop(failing);

    // Release callback failure/early termination: the window is retired by
    // the trampoline even though the handler exits before its own cleanup.
    let mut release_fail = Context::open(
        &model,
        &options_for(false, FlashAttnType::Disabled, DType::F32),
    )
    .unwrap();
    let release_core = install_handler(
        &mut release_fail,
        &model,
        HandlerConfig {
            fail_release_layer: Some(0),
            ..HandlerConfig::default()
        },
    );
    assert!(release_fail
        .decode(&prompt_batch(&[1, 5, 6], 0, vocab))
        .is_err());
    assert!(release_core.borrow().registered_calls > 0);
    assert!(release_core.borrow().releases.is_empty());
    assert_eq!(release_core.borrow().pending.len(), 0);
    let state = release_fail.streaming_state().unwrap();
    assert_eq!(state.registered_expert_resources, 0);
    assert_eq!(state.bound_expert_resources, 0);
    assert_eq!(state.active_windows, 0);
    assert_eq!(state.total_copy_bytes, 0);
    release_fail
        .clear_streaming_expert_demand_handler()
        .unwrap();
    let retry = decode_step(&mut release_fail, vocab, &[1, 5, 6], 0);
    assert_prompt_parity(
        &expected,
        &retry,
        F32_TOLERANCE,
        "retry after release failure",
    );
}

#[test]
fn lifecycle_auto_cleanup_after_release_failure() {
    let model = load_qwen2moe();
    let vocab = model.vocab_size().unwrap();
    let mut baseline = Context::open(
        &model,
        &options_for(false, FlashAttnType::Disabled, DType::F32),
    )
    .unwrap();
    let expected = decode_step(&mut baseline, vocab, &[1, 5, 6], 0);
    drop(baseline);
    let mut context = Context::open(
        &model,
        &options_for(false, FlashAttnType::Disabled, DType::F32),
    )
    .unwrap();
    let _core = install_handler(
        &mut context,
        &model,
        HandlerConfig {
            manual_cleanup: false,
            ..HandlerConfig::default()
        },
    );
    let got = decode_step(&mut context, vocab, &[1, 5, 6], 0);
    context.synchronize();
    assert_prompt_parity(&expected, &got, F32_TOLERANCE, "auto cleanup completed");
    let state = context.streaming_state().unwrap();
    assert_eq!(state.registered_expert_resources, 0);
    assert_eq!(state.bound_expert_resources, 0);
    assert_eq!(state.active_windows, 0);
    assert_eq!(state.total_copy_bytes, 0);
    assert!(context.expert_bindings().unwrap().is_empty());
}

#[test]
fn lifecycle_repeated_all_three_sessions_no_leaks() {
    let model = load_qwen2moe();
    let vocab = model.vocab_size().unwrap();
    let expected = baseline_logits(&model, FlashAttnType::Disabled, DType::F32, vocab);
    let combo = Combination::new(true, true, true);
    for iteration in 0..6 {
        eprintln!("repeated all-three session {iteration}");
        let (mut context, live) = open_combo(&model, combo, FlashAttnType::Disabled, DType::F32);
        let actual = decode_prompt_and_next(&mut context, vocab);
        for (label, left, right) in [
            ("prompt", &expected.prompt, &actual.prompt),
            ("next", &expected.next, &actual.next),
            ("next2", &expected.next2, &actual.next2),
        ] {
            let diff = max_abs_diff(left, right);
            assert!(
                diff <= F32_TOLERANCE,
                "session {iteration} {label} diff {diff}"
            );
        }
        assert_combo_observations(&context, combo, &live, 5);
        cleanup_combo(&mut context, live);
        drop(context);
    }
    // A fresh context observes no leaked model-scoped resources.
    let mut probe = Context::open(
        &model,
        &options_for(false, FlashAttnType::Disabled, DType::F32),
    )
    .unwrap();
    let actual = decode_step(&mut probe, vocab, &[1, 5, 6], 0);
    assert_prompt_parity(&expected.prompt, &actual, F32_TOLERANCE, "post-loop probe");
    let state = probe.streaming_state().unwrap();
    assert_eq!(state.registered_dense_resources, 0);
    assert_eq!(state.bound_dense_resources, 0);
    assert_eq!(state.registered_expert_resources, 0);
    assert_eq!(state.bound_expert_resources, 0);
    assert_eq!(state.paged_registered_blocks, 0);
    assert_eq!(state.paged_active_sequences, 0);
    assert_eq!(state.total_copy_bytes, 0);
    assert!(probe.streaming_resources(None).unwrap().is_empty());
}
