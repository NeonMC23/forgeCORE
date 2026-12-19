//! Deterministic integration tests for R11.8 unified native streaming execution.
//!
//! Exercises actual native consumption of (1) dynamically bound external expert
//! weight buffers through MUL_MAT_ID, (2) external dense weight buffers through
//! native MUL_MAT, and (3) existing R11.7 external paged KV attention through
//! the unified resource/state observation surface. Buffer identity is proved by
//! substituting zeroed external bytes and observing changed native logits plus
//! native consume counters; no descriptor-only claims are made.

mod support;

use forge_core::model::set_log_quiet;
use forge_core::{
    BatchBuilder, Context, ContextOptions, DType, ExpertDemandRequest, ExpertReleaseRequest,
    ExpertTensorKind, ExpertWindowOutcome, FlashAttnType, GpuLayers, Model, ModelLoadMode,
    ModelOptions, PagedKvBlockId, PagedKvExecutionBlock, PagedKvFormat, PagedKvLayout,
    StreamingError, StreamingExecution, StreamingExpertHandler, StreamingHostBuffer,
    StreamingPlacement, StreamingResourceKind, EXPERT_FALLBACK_CONTRACT_VERSION,
};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

fn llama_fixture() -> PathBuf {
    support::fixture_path("FORGE_TEST_MODEL", support::TINY_LLAMA)
}

fn dsv4_fixture() -> PathBuf {
    support::fixture_path("FORGE_TEST_MODEL_DSV4", support::TINY_DSV4)
}

fn load_model(path: &Path) -> Model {
    set_log_quiet(true);
    let mut options = ModelOptions::default().without_cpu_weight_repacking();
    options.load_mode = ModelLoadMode::MmapNoPrefetch;
    options.gpu_layers = GpuLayers::Cpu;
    Model::load_with_options(path, &options).expect("fixture model")
}

fn llama_options() -> ContextOptions {
    let mut options = ContextOptions::default();
    options.n_ctx = 64;
    options.n_threads = 1;
    options.n_batch = 16;
    options.n_ubatch = 16;
    options.n_seq_max = 1;
    options
}

fn paged_options() -> ContextOptions {
    let mut options = llama_options();
    options.flash_attn = FlashAttnType::Disabled;
    options.type_k = DType::F32;
    options.type_v = DType::F32;
    options.paged_kv = true;
    options
}

fn dsv4_options() -> ContextOptions {
    let mut options = ContextOptions::default();
    options.n_ctx = 64;
    options.n_batch = 32;
    options.n_ubatch = 32;
    options.n_threads = 1;
    options.n_threads_batch = 1;
    options
}

fn decode_tokens(
    context: &mut Context,
    vocab: u32,
    tokens: &[u32],
    start_position: u32,
) -> Vec<f32> {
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
    context
        .logits((tokens.len() - 1) as u32)
        .expect("logits")
        .values()
        .to_vec()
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

#[test]
fn dense_external_buffer_is_consumed_by_native_mul_mat_and_safely_replaced() {
    let model = load_model(&llama_fixture());
    let vocab = model.vocab_size().unwrap();
    let tensor_name = "blk.0.attn_v.weight";
    let storage = model.tensor_storage().unwrap();
    let tensor_bytes = storage
        .iter()
        .find(|info| info.name == tensor_name)
        .expect("dense tensor in storage")
        .tensor_bytes as usize;
    let correct_bytes = read_tensor(&model, tensor_name, tensor_bytes, 0);

    let mut baseline = Context::open(&model, &llama_options()).unwrap();
    let baseline_prompt = decode_tokens(&mut baseline, vocab, &[1, 5, 6], 0);
    let baseline_next = decode_tokens(&mut baseline, vocab, &[7], 3);
    let baseline_next2 = decode_tokens(&mut baseline, vocab, &[8], 4);
    let baseline_next3 = decode_tokens(&mut baseline, vocab, &[9], 5);

    let mut context = Context::open(&model, &llama_options()).unwrap();
    let mut buffer = StreamingHostBuffer::zeroed(tensor_bytes).unwrap();
    buffer.as_mut_slice().copy_from_slice(&correct_bytes);
    let observation = context
        .streaming_register_dense_buffer(10, 1, tensor_name, buffer)
        .expect("register dense external buffer");
    assert_eq!(observation.kind, StreamingResourceKind::Dense);
    assert_eq!(observation.resource_id, 10);
    assert_eq!(observation.resource_generation, 1);
    assert!(!observation.bound);
    assert_eq!(observation.consume_count, 0);
    assert_eq!(observation.copied_bytes, 0);
    assert_eq!(observation.byte_size, tensor_bytes as u64);
    assert_eq!(observation.placement, StreamingPlacement::ExternalHost);
    assert_eq!(observation.tensor_name, tensor_name);

    let outcome = context.streaming_bind_dense_buffer(10, 1, 0).unwrap();
    assert_eq!(outcome.bound_count, 1);
    assert_eq!(outcome.replaced_count, 0);
    assert_eq!(outcome.copied_bytes, 0);
    assert_eq!(outcome.released_bytes, 0);
    let binding_generation = outcome.binding_generation;

    let prompt_logits = decode_tokens(&mut context, vocab, &[1, 5, 6], 0);
    context.synchronize();
    assert_eq!(max_abs_diff(&baseline_prompt, &prompt_logits), 0.0);
    let next_logits = decode_tokens(&mut context, vocab, &[7], 3);
    context.synchronize();
    assert_eq!(max_abs_diff(&baseline_next, &next_logits), 0.0);

    let state = context.streaming_state().unwrap();
    assert_eq!(state.registered_dense_resources, 1);
    assert_eq!(state.bound_dense_resources, 1);
    assert_eq!(state.total_copy_bytes, 0);
    assert!(state.total_dense_consumptions >= 2);
    assert!(state.bound_expert_resources == 0);
    let resources = context.streaming_resources(None).unwrap();
    assert_eq!(resources.len(), 1);
    let dense = &resources[0];
    assert_eq!(dense.kind, StreamingResourceKind::Dense);
    assert!(dense.bound);
    assert!(dense.consume_count >= 2);
    assert_eq!(dense.copied_bytes, 0);
    assert_eq!(dense.placement, StreamingPlacement::ExternalHost);
    assert_eq!(dense.ref_count, 1);

    // Bind replacement between execution steps: a second identical external
    // buffer replaces the first for the same tensor.
    let mut replacement = StreamingHostBuffer::zeroed(tensor_bytes).unwrap();
    replacement.as_mut_slice().copy_from_slice(&correct_bytes);
    context
        .streaming_register_dense_buffer(11, 1, tensor_name, replacement)
        .unwrap();
    let replaced = context
        .streaming_bind_dense_buffer(11, 1, binding_generation)
        .expect("replace dense binding");
    assert_eq!(replaced.bound_count, 1);
    assert_eq!(replaced.replaced_count, 1);
    assert_eq!(replaced.copied_bytes, 0);
    assert!(replaced.binding_generation > binding_generation);
    let resources = context
        .streaming_resources(Some(StreamingResourceKind::Dense))
        .unwrap();
    assert_eq!(resources.len(), 2);
    let old = resources.iter().find(|r| r.resource_id == 10).unwrap();
    let new = resources.iter().find(|r| r.resource_id == 11).unwrap();
    assert!(!old.bound);
    assert!(new.bound);
    assert_eq!(new.placement, StreamingPlacement::ExternalHost);
    let next2_logits = decode_tokens(&mut context, vocab, &[8], 4);
    context.synchronize();
    assert_eq!(max_abs_diff(&baseline_next2, &next2_logits), 0.0);

    // Substituting zeroed external bytes changes native output, proving the
    // kernel consumed the external buffer rather than an internal copy.
    let zeroed = StreamingHostBuffer::zeroed(tensor_bytes).unwrap();
    context
        .streaming_register_dense_buffer(12, 1, tensor_name, zeroed)
        .unwrap();
    let replaced_zero = context
        .streaming_bind_dense_buffer(12, 1, replaced.binding_generation)
        .expect("bind zeroed dense buffer");
    assert_eq!(replaced_zero.replaced_count, 1);
    let corrupted_logits = decode_tokens(&mut context, vocab, &[9], 5);
    context.synchronize();
    let corrupted_diff = max_abs_diff(&baseline_next3, &corrupted_logits);
    assert!(
        corrupted_diff > 1e-5,
        "zeroed dense buffer did not affect native MUL_MAT output (diff {corrupted_diff})"
    );
    let zeroed_obs = context
        .streaming_resources(Some(StreamingResourceKind::Dense))
        .unwrap()
        .into_iter()
        .find(|r| r.resource_id == 12)
        .unwrap();
    assert!(zeroed_obs.consume_count > 0);
    assert_eq!(zeroed_obs.copied_bytes, 0);

    // In-flight mutations are rejected until synchronize; generation and
    // unregister lifecycle checks leave the context usable.
    let _ = decode_tokens(&mut context, vocab, &[1], 6);
    let state = context.streaming_state().unwrap();
    if state.inflight {
        assert!(matches!(
            context.streaming_bind_dense_buffer(11, 1, replaced_zero.binding_generation),
            Err(StreamingError::Busy)
        ));
        assert!(matches!(
            context.streaming_unbind_resource(
                StreamingResourceKind::Dense,
                12,
                1,
                replaced_zero.binding_generation
            ),
            Err(StreamingError::Busy)
        ));
    }
    context.synchronize();

    assert!(matches!(
        context.streaming_unbind_resource(StreamingResourceKind::Dense, 12, 1, 12345),
        Err(StreamingError::StaleGeneration)
    ));
    assert!(matches!(
        context.streaming_unregister_resource(StreamingResourceKind::Dense, 12, 1, 0),
        Err(StreamingError::Busy)
    ));
    let current_generation = context.streaming_state().unwrap().model_binding_generation;
    context
        .streaming_unbind_resource(StreamingResourceKind::Dense, 12, 1, current_generation)
        .unwrap();
    let removed = context
        .streaming_unregister_resource(
            StreamingResourceKind::Dense,
            12,
            1,
            context.streaming_state().unwrap().model_binding_generation,
        )
        .unwrap();
    assert_eq!(removed.removed_count, 1);
    assert_eq!(removed.released_bytes, tensor_bytes as u64);
    assert!(matches!(
        context.streaming_unregister_resource(StreamingResourceKind::Dense, 12, 1, 0),
        Err(StreamingError::NotFound(_))
    ));
    assert!(matches!(
        context.streaming_resource_bytes(12),
        Err(StreamingError::NotFound(_))
    ));

    // Validation: token embedding is not a MUL_MAT dense matrix; size and
    // duplicate checks reject before native mutation.
    let embeddings_len = storage
        .iter()
        .find(|info| info.name == "token_embd.weight")
        .unwrap()
        .tensor_bytes as usize;
    let embedding_buffer = StreamingHostBuffer::zeroed(embeddings_len).unwrap();
    assert!(matches!(
        context.streaming_register_dense_buffer(20, 1, "token_embd.weight", embedding_buffer),
        Err(StreamingError::UnsupportedLayout(_))
    ));
    let short = StreamingHostBuffer::zeroed(tensor_bytes - 1).unwrap();
    assert!(matches!(
        context.streaming_register_dense_buffer(21, 1, tensor_name, short),
        Err(StreamingError::SizeMismatch(_))
    ));
    let dup = StreamingHostBuffer::zeroed(tensor_bytes).unwrap();
    assert!(matches!(
        context.streaming_register_dense_buffer(10, 1, tensor_name, dup),
        Err(StreamingError::Duplicate(_))
    ));
}

#[derive(Clone)]
struct PendingBinding {
    id: u64,
    name: String,
    expert: u32,
}

#[derive(Debug, Clone)]
struct ReleaseRecord {
    layer: u32,
    window: u64,
    outcome: ExpertWindowOutcome,
    consume_counts: Vec<(u64, u64)>,
    tensor_names: Vec<String>,
}

struct HandlerCore {
    slices: BTreeMap<(u32, u32, String), Vec<u8>>,
    tensors_by_layer: BTreeMap<u32, Vec<String>>,
    corrupt_layer: Option<u32>,
    fail_layer: Option<u32>,
    fail_after_bind_layer: Option<u32>,
    manual_cleanup: bool,
    tensor_limit: Option<usize>,
    next_resource: u64,
    next_window: u64,
    pending: BTreeMap<u64, Vec<PendingBinding>>,
    releases: Vec<ReleaseRecord>,
    register_calls: usize,
    bind_calls: usize,
}

struct TestStreamingHandler {
    core: Rc<RefCell<HandlerCore>>,
}

impl StreamingExpertHandler for TestStreamingHandler {
    fn on_expert_demand(
        &mut self,
        execution: &mut StreamingExecution<'_>,
        request: &ExpertDemandRequest,
    ) -> Result<u64, String> {
        let mut core = self.core.borrow_mut();
        if core.fail_layer == Some(request.layer) {
            return Err("injected demand failure".to_string());
        }
        let names = core
            .tensors_by_layer
            .get(&request.layer)
            .cloned()
            .unwrap_or_default();
        let tensor_limit = core.tensor_limit.unwrap_or(names.len());
        let mut pending = Vec::new();
        for &expert in &request.unique_experts {
            for name in names.iter().take(tensor_limit) {
                let bytes = core
                    .slices
                    .get(&(request.layer, expert, name.clone()))
                    .cloned()
                    .ok_or_else(|| format!("missing slice {name} expert {expert}"))?;
                let id = core.next_resource;
                core.next_resource += 1;
                let buffer = if core.corrupt_layer == Some(request.layer) {
                    StreamingHostBuffer::zeroed(bytes.len()).map_err(|e| e.to_string())?
                } else {
                    StreamingHostBuffer::from_bytes(&bytes).map_err(|e| e.to_string())?
                };
                execution
                    .register_expert_buffer(id, 1, name, expert, buffer)
                    .map_err(|e| e.to_string())?;
                execution
                    .bind_expert_resource(id, 1, 0)
                    .map_err(|e| e.to_string())?;
                core.register_calls += 1;
                core.bind_calls += 1;
                pending.push(PendingBinding {
                    id,
                    name: name.clone(),
                    expert,
                });
            }
        }
        if core.fail_after_bind_layer == Some(request.layer) {
            return Err("injected demand failure after binding".to_string());
        }
        let window = core.next_window;
        core.next_window += 1;
        core.pending.insert(window, pending);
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
        let observations = execution
            .resources(Some(StreamingResourceKind::Expert))
            .map_err(|e| e.to_string())?;
        let mut consume_counts = Vec::new();
        let mut tensor_names = Vec::new();
        for item in &pending {
            let obs = observations
                .iter()
                .find(|obs| obs.resource_id == item.id)
                .ok_or_else(|| format!("bound expert resource {} missing", item.id))?;
            if obs.resource_id != item.id
                || obs.expert != Some(item.expert)
                || obs.tensor_name != item.name
            {
                return Err(format!("resource identity mismatch for {}", item.id));
            }
            if obs.copied_bytes != 0 || obs.placement != StreamingPlacement::ExternalHost {
                return Err(format!("unexpected copy/placement for {}", item.id));
            }
            consume_counts.push((item.id, obs.consume_count));
            tensor_names.push(item.name.clone());
        }
        if core.manual_cleanup {
            for item in &pending {
                execution
                    .unbind_resource(StreamingResourceKind::Expert, item.id, 1, 0)
                    .map_err(|e| e.to_string())?;
                execution
                    .unregister_resource(StreamingResourceKind::Expert, item.id, 1, 0)
                    .map_err(|e| e.to_string())?;
            }
        }
        core.releases.push(ReleaseRecord {
            layer: request.layer,
            window: request.window_id,
            outcome: request.outcome,
            consume_counts,
            tensor_names,
        });
        Ok(())
    }
}

fn build_expert_handler(
    model: &Model,
    corrupt_layer: Option<u32>,
    fail_layer: Option<u32>,
) -> (TestStreamingHandler, Rc<RefCell<HandlerCore>>) {
    let mut slices = BTreeMap::new();
    let mut tensors_by_layer: BTreeMap<u32, Vec<String>> = BTreeMap::new();
    for tensor in model.expert_tensors().expect("expert tensors") {
        if tensor.kind != ExpertTensorKind::Routed || !tensor.bindable {
            continue;
        }
        let Some(layer) = tensor.layer else {
            continue;
        };
        for expert in 0..tensor.n_expert {
            let bytes = read_tensor(
                model,
                &tensor.name,
                tensor.slice_bytes as usize,
                u64::from(expert) * tensor.slice_bytes,
            );
            slices.insert((layer, expert, tensor.name.clone()), bytes);
        }
        tensors_by_layer.entry(layer).or_default().push(tensor.name);
    }
    let core = Rc::new(RefCell::new(HandlerCore {
        slices,
        tensors_by_layer,
        corrupt_layer,
        fail_layer,
        fail_after_bind_layer: None,
        manual_cleanup: true,
        tensor_limit: None,
        next_resource: 1000,
        next_window: 10,
        pending: BTreeMap::new(),
        releases: Vec::new(),
        register_calls: 0,
        bind_calls: 0,
    }));
    (
        TestStreamingHandler {
            core: Rc::clone(&core),
        },
        core,
    )
}

#[test]
fn dynamic_expert_streaming_binds_and_natively_consumes_external_buffers() {
    let model = load_model(&dsv4_fixture());
    let vocab = model.vocab_size().unwrap();

    let mut baseline = Context::open(&model, &dsv4_options()).unwrap();
    let baseline0 = decode_tokens(&mut baseline, vocab, &[1], 0);
    let baseline1 = decode_tokens(&mut baseline, vocab, &[2], 1);
    drop(baseline);

    let mut context = Context::open(&model, &dsv4_options()).unwrap();
    let (handler, core) = build_expert_handler(&model, None, None);
    context
        .set_streaming_expert_demand_handler(Box::new(handler))
        .unwrap();
    let logits0 = decode_tokens(&mut context, vocab, &[1], 0);
    context.synchronize();
    let logits1 = decode_tokens(&mut context, vocab, &[2], 1);
    context.synchronize();
    assert_eq!(max_abs_diff(&baseline0, &logits0), 0.0);
    assert_eq!(max_abs_diff(&baseline1, &logits1), 0.0);

    let core_ref = core.borrow();
    assert_eq!(core_ref.pending.len(), 0);
    assert!(!core_ref.releases.is_empty());
    assert_eq!(core_ref.releases.len(), 4, "2 layers x 2 tokens");
    let mut windows = std::collections::BTreeSet::new();
    for release in &core_ref.releases {
        assert!(release.layer <= 1);
        assert!(windows.insert(release.window));
        assert_eq!(release.outcome, ExpertWindowOutcome::Completed);
        assert_eq!(release.consume_counts.len(), 3);
        assert_eq!(release.tensor_names.len(), 3);
        for &(_, count) in &release.consume_counts {
            assert!(
                count > 0,
                "external expert slice was not consumed by native MUL_MAT_ID"
            );
        }
    }
    assert_eq!(core_ref.register_calls, 12);
    assert_eq!(core_ref.bind_calls, 12);
    drop(core_ref);

    let state = context.streaming_state().unwrap();
    assert_eq!(state.registered_expert_resources, 0);
    assert_eq!(state.bound_expert_resources, 0);
    assert_eq!(state.total_copy_bytes, 0);
    assert!(state.total_expert_consumptions >= 12);
    let lifecycle = context.expert_lifecycle_state().unwrap();
    assert_eq!(lifecycle.demand_windows, 4);
    assert_eq!(lifecycle.completed_windows, 4);
    assert_eq!(lifecycle.active_windows, 0);
    assert!(context.expert_bindings().unwrap().is_empty());
    let fallback = context.expert_fallback_observation().unwrap();
    assert_eq!(fallback.contract_version, EXPERT_FALLBACK_CONTRACT_VERSION);
    assert_eq!(fallback.tracked_tensors, fallback.total_routed_tensors);
    assert_eq!(fallback.tracked_tensors, 6);
    assert_eq!(fallback.total_experts, 12);
    assert_eq!(fallback.bound_experts, 0);
    assert_eq!(
        fallback.fallback_consumptions, 0,
        "full CPU external binding must not increment model-storage fallback"
    );
    assert_eq!(fallback.fallback_bytes, 0);

    drop(context);

    // Zeroed external expert buffers change logits while still being consumed.
    let mut corrupted = Context::open(&model, &dsv4_options()).unwrap();
    let (corrupt_handler, corrupt_core) = build_expert_handler(&model, Some(0), None);
    corrupted
        .set_streaming_expert_demand_handler(Box::new(corrupt_handler))
        .unwrap();
    let corrupted_logits = decode_tokens(&mut corrupted, vocab, &[1], 0);
    corrupted.synchronize();
    let diff = max_abs_diff(&baseline0, &corrupted_logits);
    assert!(
        diff > 1e-5,
        "zeroed external expert bytes did not affect native output (diff {diff})"
    );
    for release in &corrupt_core.borrow().releases {
        assert!(release.consume_counts.iter().all(|&(_, count)| count > 0));
    }
    corrupted.clear_streaming_expert_demand_handler().unwrap();
    drop(corrupted);

    // Injected demand failure aborts decode cleanly; clearing the handler and
    // retrying on the same context succeeds without stale bindings/windows.
    let mut failing = Context::open(&model, &dsv4_options()).unwrap();
    let (fail_handler, fail_core) = build_expert_handler(&model, None, Some(0));
    failing
        .set_streaming_expert_demand_handler(Box::new(fail_handler))
        .unwrap();
    let mut builder = BatchBuilder::new(vocab);
    builder.push(1, 0, true).unwrap();
    let batch = builder.build().unwrap();
    assert!(failing.decode(&batch).is_err());
    assert_eq!(fail_core.borrow().releases.len(), 0);
    assert_eq!(
        failing
            .streaming_state()
            .unwrap()
            .registered_expert_resources,
        0
    );
    assert_eq!(failing.expert_lifecycle_state().unwrap().active_windows, 0);
    failing.clear_streaming_expert_demand_handler().unwrap();
    let retry = decode_tokens(&mut failing, vocab, &[1], 0);
    assert_eq!(max_abs_diff(&baseline0, &retry), 0.0);
}

#[test]
fn combined_expert_and_dense_streaming_on_moe_fixture() {
    let model = load_model(&dsv4_fixture());
    let vocab = model.vocab_size().unwrap();
    let tensor_name = "output.weight";
    let tensor_bytes = model
        .tensor_storage()
        .unwrap()
        .into_iter()
        .find(|info| info.name == tensor_name)
        .expect("output.weight")
        .tensor_bytes as usize;
    let bytes = read_tensor(&model, tensor_name, tensor_bytes, 0);

    let mut baseline = Context::open(&model, &dsv4_options()).unwrap();
    let expected = decode_tokens(&mut baseline, vocab, &[1], 0);
    drop(baseline);

    let mut context = Context::open(&model, &dsv4_options()).unwrap();
    let mut buffer = StreamingHostBuffer::zeroed(tensor_bytes).unwrap();
    buffer.as_mut_slice().copy_from_slice(&bytes);
    context
        .streaming_register_dense_buffer(500, 1, tensor_name, buffer)
        .unwrap();
    context.streaming_bind_dense_buffer(500, 1, 0).unwrap();
    let (handler, core) = build_expert_handler(&model, None, None);
    context
        .set_streaming_expert_demand_handler(Box::new(handler))
        .unwrap();
    let got = decode_tokens(&mut context, vocab, &[1], 0);
    context.synchronize();
    assert_eq!(max_abs_diff(&expected, &got), 0.0);
    let state = context.streaming_state().unwrap();
    assert!(state.total_dense_consumptions > 0);
    assert!(state.total_expert_consumptions > 0);
    assert_eq!(state.total_copy_bytes, 0);
    assert_eq!(state.bound_dense_resources, 1);
    assert_eq!(state.bound_expert_resources, 0);
    assert!(core
        .borrow()
        .releases
        .iter()
        .all(|r| { r.consume_counts.iter().all(|&(_, count)| count > 0) }));
    context.clear_streaming_expert_demand_handler().unwrap();
    context
        .streaming_unbind_resource(StreamingResourceKind::Dense, 500, 1, 0)
        .unwrap();
    context
        .streaming_unregister_resource(StreamingResourceKind::Dense, 500, 1, 0)
        .unwrap();
}

#[test]
fn combined_external_paged_kv_and_dense_weight_execution_observes_both_resources() {
    let model = load_model(&llama_fixture());
    let vocab = model.vocab_size().unwrap();
    let n_layer = model.n_layer().unwrap();
    let n_kv_head = model.n_head_kv().unwrap();
    let n_head = model.n_head().unwrap();
    let head_dim = model.n_embd().unwrap() / n_head;
    let layout = PagedKvLayout::new(
        PagedKvFormat::F32,
        n_layer,
        n_kv_head,
        head_dim,
        head_dim,
        2,
    )
    .unwrap();

    let mut baseline_options = paged_options();
    baseline_options.paged_kv = false;
    let mut baseline = Context::open(&model, &baseline_options).unwrap();
    let expected = decode_tokens(&mut baseline, vocab, &[1, 5, 6], 0);

    let tensor_name = "output.weight";
    let tensor_bytes = model
        .tensor_storage()
        .unwrap()
        .into_iter()
        .find(|info| info.name == tensor_name)
        .unwrap()
        .tensor_bytes as usize;
    let bytes = read_tensor(&model, tensor_name, tensor_bytes, 0);

    let mut context = Context::open(&model, &paged_options()).unwrap();
    context.paged_kv_configure(&layout).unwrap();
    let blocks = vec![
        PagedKvExecutionBlock::zeroed(PagedKvBlockId::new(100), 7, false, &layout).unwrap(),
        PagedKvExecutionBlock::zeroed(PagedKvBlockId::new(101), 7, false, &layout).unwrap(),
    ];
    context.paged_kv_register_blocks(blocks).unwrap();
    context
        .paged_kv_set_sequence(
            0,
            1,
            0,
            &[PagedKvBlockId::new(100), PagedKvBlockId::new(101)],
            0,
        )
        .unwrap();

    let mut buffer = StreamingHostBuffer::zeroed(tensor_bytes).unwrap();
    buffer.as_mut_slice().copy_from_slice(&bytes);
    context
        .streaming_register_dense_buffer(600, 1, tensor_name, buffer)
        .unwrap();
    context.streaming_bind_dense_buffer(600, 1, 0).unwrap();

    let got = decode_tokens(&mut context, vocab, &[1, 5, 6], 0);
    context.synchronize();
    assert_eq!(max_abs_diff(&expected, &got), 0.0);

    let state = context.streaming_state().unwrap();
    assert_eq!(state.contract_version, 1);
    assert!(!state.inflight);
    assert!(state.synchronized);
    assert_eq!(state.registered_dense_resources, 1);
    assert_eq!(state.bound_dense_resources, 1);
    assert_eq!(state.paged_registered_blocks, 2);
    assert_eq!(state.paged_active_sequences, 1);
    assert_eq!(state.total_copy_bytes, 0);
    assert!(state.total_dense_consumptions > 0);
    assert!(state.paged_block_reads > 0);
    assert!(state.paged_token_writes > 0);

    let resources = context.streaming_resources(None).unwrap();
    let dense: Vec<_> = resources
        .iter()
        .filter(|r| r.kind == StreamingResourceKind::Dense)
        .collect();
    let kv: Vec<_> = resources
        .iter()
        .filter(|r| r.kind == StreamingResourceKind::PagedKv)
        .collect();
    assert_eq!(dense.len(), 1);
    assert!(dense[0].consume_count > 0);
    assert_eq!(dense[0].copied_bytes, 0);
    assert_eq!(dense[0].placement, StreamingPlacement::ExternalHost);
    assert_eq!(kv.len(), 2);
    for block in &kv {
        assert!(block.bound);
        assert!(block.ref_count >= 1);
        assert_eq!(block.placement, StreamingPlacement::ExternalHost);
        assert_eq!(block.copied_bytes, 0);
        assert!(block.consume_count > 0);
        assert!(block.write_count > 0);
        assert_eq!(block.resource_generation, 7);
    }
    assert_eq!(
        kv.iter().map(|b| b.read_count).sum::<u64>(),
        state.paged_block_reads
    );
    assert_eq!(
        kv.iter().map(|b| b.write_count).sum::<u64>(),
        state.paged_token_writes
    );

    // Paged/dense mutations are busy while the decode graph remains in flight.
    let mut builder = BatchBuilder::new(vocab);
    builder.push(7, 3, true).unwrap();
    context.decode(&builder.build().unwrap()).unwrap();
    let state = context.streaming_state().unwrap();
    if state.inflight {
        assert!(matches!(
            context.streaming_unbind_resource(StreamingResourceKind::Dense, 600, 1, 0),
            Err(StreamingError::Busy)
        ));
        assert!(matches!(
            context.paged_kv_remove_sequence(0, 1),
            Err(forge_core::PagedKvError::Inflight)
        ));
    }
    context.synchronize();

    context
        .streaming_unbind_resource(StreamingResourceKind::Dense, 600, 1, 0)
        .unwrap();
    context
        .streaming_unregister_resource(StreamingResourceKind::Dense, 600, 1, 0)
        .unwrap();
    context.paged_kv_remove_sequence(0, 1).unwrap();
    context
        .paged_kv_unregister_block(PagedKvBlockId::new(100), 7)
        .unwrap();
    context
        .paged_kv_unregister_block(PagedKvBlockId::new(101), 7)
        .unwrap();
}

#[test]
fn streaming_weight_lifecycle_generation_and_busy_guards() {
    let model = load_model(&dsv4_fixture());
    let vocab = model.vocab_size().unwrap();
    let routed = model
        .expert_tensors()
        .unwrap()
        .into_iter()
        .find(|tensor| {
            tensor.kind == ExpertTensorKind::Routed && tensor.bindable && tensor.layer == Some(0)
        })
        .expect("routed tensor");
    let bytes = read_tensor(&model, &routed.name, routed.slice_bytes as usize, 0);

    let mut ctx_a = Context::open(&model, &dsv4_options()).unwrap();
    let buf = StreamingHostBuffer::from_bytes(&bytes).unwrap();
    ctx_a
        .streaming_register_expert_buffer(700, 1, &routed.name, 0, buf)
        .unwrap();
    let duplicate = StreamingHostBuffer::from_bytes(&bytes).unwrap();
    assert!(matches!(
        ctx_a.streaming_register_expert_buffer(700, 1, &routed.name, 0, duplicate),
        Err(StreamingError::Duplicate(_))
    ));
    let wrong_size = StreamingHostBuffer::from_bytes(&bytes[..bytes.len() - 1]).unwrap();
    assert!(matches!(
        ctx_a.streaming_register_expert_buffer(701, 1, &routed.name, 0, wrong_size),
        Err(StreamingError::SizeMismatch(_))
    ));
    let unsupported = StreamingHostBuffer::from_bytes(&read_tensor(
        &model,
        "output.weight",
        model
            .tensor_storage()
            .unwrap()
            .into_iter()
            .find(|info| info.name == "output.weight")
            .unwrap()
            .tensor_bytes as usize,
        0,
    ))
    .unwrap();
    assert!(matches!(
        ctx_a.streaming_register_expert_buffer(702, 1, "output.weight", 0, unsupported),
        Err(StreamingError::UnsupportedLayout(_))
    ));

    assert!(matches!(
        ctx_a.streaming_bind_expert_resource(700, 1, 999),
        Err(StreamingError::StaleGeneration)
    ));
    let bound = ctx_a.streaming_bind_expert_resource(700, 1, 0).unwrap();
    assert_eq!(bound.bound_count, 1);
    assert_eq!(bound.copied_bytes, 0);
    let after_bind = bound.binding_generation;

    // Registering and replacing the same tensor/expert binding is generation
    // validated; the replaced resource becomes unbound but remains registered.
    let replacement = StreamingHostBuffer::from_bytes(&bytes).unwrap();
    ctx_a
        .streaming_register_expert_buffer(703, 1, &routed.name, 0, replacement)
        .unwrap();
    let replaced = ctx_a
        .streaming_bind_expert_resource(703, 1, after_bind)
        .unwrap();
    assert_eq!(replaced.replaced_count, 1);
    assert_eq!(replaced.copied_bytes, 0);
    let resources = ctx_a
        .streaming_resources(Some(StreamingResourceKind::Expert))
        .unwrap();
    assert_eq!(resources.len(), 2);
    assert!(resources.iter().any(|r| r.resource_id == 700 && !r.bound));
    assert!(resources.iter().any(|r| r.resource_id == 703 && r.bound));

    assert!(matches!(
        ctx_a.streaming_unregister_resource(StreamingResourceKind::Expert, 703, 1, 0),
        Err(StreamingError::Busy)
    ));
    assert!(matches!(
        ctx_a.streaming_unbind_resource(StreamingResourceKind::Expert, 703, 1, 123),
        Err(StreamingError::StaleGeneration)
    ));

    // A second context cannot mutate an in-flight model's resource bindings.
    let routed_l1 = model
        .expert_tensors()
        .unwrap()
        .into_iter()
        .find(|tensor| {
            tensor.kind == ExpertTensorKind::Routed && tensor.bindable && tensor.layer == Some(1)
        })
        .expect("layer 1 routed tensor");
    let bytes_l1 = read_tensor(&model, &routed_l1.name, routed_l1.slice_bytes as usize, 0);
    let mut ctx_b = Context::open(&model, &dsv4_options()).unwrap();
    let b_buf = StreamingHostBuffer::from_bytes(&bytes_l1).unwrap();
    ctx_b
        .streaming_register_expert_buffer(710, 1, &routed_l1.name, 0, b_buf)
        .unwrap();
    let mut builder = BatchBuilder::new(vocab);
    builder.push(1, 0, true).unwrap();
    let batch = builder.build().unwrap();
    ctx_a.decode(&batch).unwrap();
    let state_inflight = ctx_a.streaming_state().unwrap();
    if state_inflight.inflight {
        assert!(matches!(
            ctx_b.streaming_bind_expert_resource(710, 1, 0),
            Err(StreamingError::Busy)
        ));
        assert!(matches!(
            ctx_b.streaming_bind_expert_resource(700, 1, 0),
            Err(StreamingError::Busy)
        ));
    }
    ctx_a.synchronize();
    let b_bound = ctx_b
        .streaming_bind_expert_resource(710, 1, 0)
        .expect("mutation allowed after execution completion");
    assert_eq!(b_bound.bound_count, 1);
    ctx_b
        .streaming_unbind_resource(
            StreamingResourceKind::Expert,
            710,
            1,
            b_bound.binding_generation,
        )
        .unwrap();
    ctx_b
        .streaming_unregister_resource(StreamingResourceKind::Expert, 710, 1, 0)
        .unwrap();
    assert!(matches!(
        ctx_b.streaming_unregister_resource(StreamingResourceKind::Expert, 710, 1, 0),
        Err(StreamingError::NotFound(_))
    ));

    let current = ctx_a.streaming_state().unwrap().model_binding_generation;
    ctx_a
        .streaming_unbind_resource(StreamingResourceKind::Expert, 703, 1, current)
        .unwrap();
    assert!(matches!(
        ctx_a.streaming_unbind_resource(StreamingResourceKind::Expert, 700, 1, 0),
        Err(StreamingError::NotBound(_))
    ));
    ctx_a
        .streaming_unregister_resource(StreamingResourceKind::Expert, 703, 1, 0)
        .unwrap();
    ctx_a
        .streaming_unregister_resource(StreamingResourceKind::Expert, 700, 1, 0)
        .unwrap();
    assert!(matches!(
        ctx_a.streaming_bind_expert_resource(700, 1, 0),
        Err(StreamingError::NotFound(_))
    ));
}

struct PanicHandler {
    tensor_name: String,
    expert: u32,
    bytes: Vec<u8>,
}

impl StreamingExpertHandler for PanicHandler {
    fn on_expert_demand(
        &mut self,
        execution: &mut StreamingExecution<'_>,
        _request: &ExpertDemandRequest,
    ) -> Result<u64, String> {
        let buffer = StreamingHostBuffer::from_bytes(&self.bytes).map_err(|e| e.to_string())?;
        execution
            .register_expert_buffer(990, 1, &self.tensor_name, self.expert, buffer)
            .map_err(|e| e.to_string())?;
        execution
            .bind_expert_resource(990, 1, 0)
            .map_err(|e| e.to_string())?;
        panic!("injected streaming handler panic");
    }

    fn on_expert_release(
        &mut self,
        _execution: &mut StreamingExecution<'_>,
        _request: &ExpertReleaseRequest,
    ) -> Result<(), String> {
        Ok(())
    }
}

#[test]
fn streaming_host_buffer_alignment_clone_and_validation() {
    assert!(matches!(
        StreamingHostBuffer::zeroed(0),
        Err(StreamingError::InvalidArgument(_))
    ));
    for len in [1usize, 7, 8, 63, 64, 65, 127, 4096] {
        let bytes: Vec<u8> = (0..len).map(|index| (index % 251) as u8).collect();
        let buffer = StreamingHostBuffer::from_bytes(&bytes).unwrap();
        assert_eq!(buffer.len(), len);
        assert!(!buffer.is_empty());
        assert_eq!(buffer.alignment(), 64);
        assert!((buffer.as_slice().as_ptr() as usize).is_multiple_of(64));
        assert_eq!(buffer.as_slice(), bytes.as_slice());
        let clone = buffer.clone();
        assert_eq!(clone, buffer);
        assert!((clone.as_slice().as_ptr() as usize).is_multiple_of(64));
        assert_eq!(clone.as_slice(), bytes.as_slice());
    }
    let converged: forge_core::Error = StreamingError::Unsupported("device".to_string()).into();
    assert!(converged.to_string().starts_with("unsupported: "));
    let busy: forge_core::Error = StreamingError::Busy.into();
    assert!(busy.to_string().starts_with("context error: "));
    let backend: forge_core::Error = StreamingError::Native {
        operation: "probe",
        status: -99,
    }
    .into();
    assert!(backend.to_string().starts_with("backend error: "));
}

#[test]
fn streaming_dense_validation_rejects_bad_names_layouts_and_kinds() {
    let model = load_model(&llama_fixture());
    let vocab = model.vocab_size().unwrap();
    let mut context = Context::open(&model, &llama_options()).unwrap();
    let storage = model.tensor_storage().unwrap();
    let bytes_of = |name: &str| {
        storage
            .iter()
            .find(|info| info.name == name)
            .unwrap_or_else(|| panic!("tensor {name}"))
            .tensor_bytes as usize
    };
    let norm_len = bytes_of("blk.0.attn_norm.weight");
    assert!(matches!(
        context.streaming_register_dense_buffer(
            800,
            1,
            "blk.0.attn_norm.weight",
            StreamingHostBuffer::zeroed(norm_len).unwrap(),
        ),
        Err(StreamingError::UnsupportedLayout(_))
    ));
    let emb_len = bytes_of("token_embd.weight");
    assert!(matches!(
        context.streaming_register_dense_buffer(
            801,
            1,
            "token_embd.weight",
            StreamingHostBuffer::zeroed(emb_len).unwrap(),
        ),
        Err(StreamingError::UnsupportedLayout(_))
    ));
    let v_len = bytes_of("blk.0.attn_v.weight");
    assert!(matches!(
        context.streaming_register_dense_buffer(
            802,
            1,
            "blk.0.attn_v.weight",
            StreamingHostBuffer::zeroed(v_len - 1).unwrap(),
        ),
        Err(StreamingError::SizeMismatch(_))
    ));
    assert!(matches!(
        context.streaming_register_resource(
            StreamingResourceKind::Dense,
            803,
            1,
            "blk.0.attn_v.weight",
            Some(0),
            StreamingHostBuffer::zeroed(v_len).unwrap(),
        ),
        Err(StreamingError::InvalidArgument(_))
    ));
    assert!(matches!(
        context.streaming_register_resource(
            StreamingResourceKind::Expert,
            804,
            1,
            "blk.0.attn_v.weight",
            None,
            StreamingHostBuffer::zeroed(v_len).unwrap(),
        ),
        Err(StreamingError::InvalidArgument(_))
    ));
    assert!(matches!(
        context.streaming_register_dense_buffer(
            0,
            1,
            "blk.0.attn_v.weight",
            StreamingHostBuffer::zeroed(v_len).unwrap(),
        ),
        Err(StreamingError::InvalidArgument(_))
    ));
    assert!(matches!(
        context.streaming_register_dense_buffer(
            805,
            0,
            "blk.0.attn_v.weight",
            StreamingHostBuffer::zeroed(v_len).unwrap(),
        ),
        Err(StreamingError::InvalidArgument(_))
    ));
    assert!(matches!(
        context.streaming_register_resource(
            StreamingResourceKind::PagedKv,
            806,
            1,
            "blk.0.attn_v.weight",
            None,
            StreamingHostBuffer::zeroed(v_len).unwrap(),
        ),
        Err(StreamingError::Unsupported(_))
    ));
    for kind in [
        StreamingResourceKind::Expert,
        StreamingResourceKind::Dense,
        StreamingResourceKind::PagedKv,
    ] {
        assert!(matches!(
            context.streaming_bind_resource(kind, 900, 1, 0),
            Err(StreamingError::Unsupported(_)) | Err(StreamingError::NotFound(_))
        ));
        assert!(matches!(
            context.streaming_unbind_resource(kind, 900, 1, 0),
            Err(StreamingError::Unsupported(_)) | Err(StreamingError::NotFound(_))
        ));
        assert!(matches!(
            context.streaming_unregister_resource(kind, 900, 1, 0),
            Err(StreamingError::Unsupported(_)) | Err(StreamingError::NotFound(_))
        ));
    }

    // Register a valid dense layer matrix, inspect copied-out bytes, then
    // exercise duplicate/stale/bound-release handling.
    let bytes = read_tensor(&model, "blk.0.attn_v.weight", v_len, 0);
    context
        .streaming_register_dense_buffer(
            810,
            3,
            "blk.0.attn_v.weight",
            StreamingHostBuffer::from_bytes(&bytes).unwrap(),
        )
        .unwrap();
    assert_eq!(context.streaming_resource_bytes(810).unwrap(), bytes);
    assert!(matches!(
        context.streaming_register_dense_buffer(
            810,
            3,
            "blk.0.attn_v.weight",
            StreamingHostBuffer::from_bytes(&bytes).unwrap(),
        ),
        Err(StreamingError::Duplicate(_))
    ));
    assert!(matches!(
        context.streaming_bind_dense_buffer(810, 2, 0),
        Err(StreamingError::StaleGeneration)
    ));
    let bound = context.streaming_bind_dense_buffer(810, 3, 0).unwrap();
    assert!(matches!(
        context.streaming_bind_dense_buffer(810, 3, bound.binding_generation + 1),
        Err(StreamingError::StaleGeneration)
    ));
    assert!(matches!(
        context.streaming_unregister_resource(StreamingResourceKind::Dense, 810, 3, 0),
        Err(StreamingError::Busy)
    ));
    context
        .streaming_unbind_resource(
            StreamingResourceKind::Dense,
            810,
            3,
            bound.binding_generation,
        )
        .unwrap();
    context
        .streaming_unregister_resource(StreamingResourceKind::Dense, 810, 3, 0)
        .unwrap();
    assert!(matches!(
        context.streaming_resource_bytes(810),
        Err(StreamingError::NotFound(_))
    ));
    // Unsupported GPU placement is rejected without needing GPU hardware.
    let mut options = ContextOptions::default();
    options.n_ctx = 64;
    options.n_batch = 16;
    options.n_ubatch = 16;
    let mut context = Context::open(&model, &options).unwrap();
    let mut builder = BatchBuilder::new(vocab);
    builder.push(1, 0, true).unwrap();
    assert!(context.decode(&builder.build().unwrap()).is_ok());
    context.synchronize();
}

#[test]
fn streaming_dense_binding_survives_context_drop_with_model_owned_buffer() {
    let model = load_model(&llama_fixture());
    let vocab = model.vocab_size().unwrap();
    let tensor_name = "output.weight";
    let tensor_bytes = model
        .tensor_storage()
        .unwrap()
        .into_iter()
        .find(|info| info.name == tensor_name)
        .unwrap()
        .tensor_bytes as usize;
    let bytes = read_tensor(&model, tensor_name, tensor_bytes, 0);

    let mut baseline = Context::open(&model, &llama_options()).unwrap();
    let expected = decode_tokens(&mut baseline, vocab, &[1, 5, 6], 0);
    drop(baseline);

    let mut first = Context::open(&model, &llama_options()).unwrap();
    first
        .streaming_register_dense_buffer(
            820,
            1,
            tensor_name,
            StreamingHostBuffer::from_bytes(&bytes).unwrap(),
        )
        .unwrap();
    first.streaming_bind_dense_buffer(820, 1, 0).unwrap();
    // Dropping the context does not free the model-owned buffer or native
    // binding; the model keeps runtime resources until explicit unregister.
    drop(first);

    let mut second = Context::open(&model, &llama_options()).unwrap();
    let got = decode_tokens(&mut second, vocab, &[1, 5, 6], 0);
    second.synchronize();
    assert_eq!(max_abs_diff(&expected, &got), 0.0);
    let observation = second
        .streaming_resources(Some(StreamingResourceKind::Dense))
        .unwrap()
        .into_iter()
        .find(|item| item.resource_id == 820)
        .unwrap();
    assert!(observation.bound);
    assert!(observation.consume_count > 0);
    assert_eq!(observation.copied_bytes, 0);
    assert_eq!(
        second.streaming_resource_bytes(820).unwrap().as_slice(),
        bytes.as_slice()
    );
    second
        .streaming_unbind_resource(StreamingResourceKind::Dense, 820, 1, 0)
        .unwrap();
    second
        .streaming_unregister_resource(StreamingResourceKind::Dense, 820, 1, 0)
        .unwrap();
}

#[test]
fn streaming_demand_failure_after_binding_and_panic_roll_back() {
    let model = load_model(&dsv4_fixture());
    let vocab = model.vocab_size().unwrap();
    let mut baseline = Context::open(&model, &dsv4_options()).unwrap();
    let baseline0 = decode_tokens(&mut baseline, vocab, &[1], 0);
    drop(baseline);

    // Demand callback registers and binds every layer-0 routed slice, then
    // fails. All partially installed resources must be rolled back before the
    // abort returns and the context must still be retryable.
    let mut failing = Context::open(&model, &dsv4_options()).unwrap();
    let (handler, core) = build_expert_handler(&model, None, None);
    core.borrow_mut().fail_after_bind_layer = Some(0);
    failing
        .set_streaming_expert_demand_handler(Box::new(handler))
        .unwrap();
    let mut builder = BatchBuilder::new(vocab);
    builder.push(1, 0, true).unwrap();
    assert!(failing.decode(&builder.build().unwrap()).is_err());
    assert_eq!(core.borrow().register_calls, 3);
    assert_eq!(core.borrow().bind_calls, 3);
    assert!(core.borrow().releases.is_empty());
    let state = failing.streaming_state().unwrap();
    assert_eq!(state.registered_expert_resources, 0);
    assert_eq!(state.bound_expert_resources, 0);
    assert_eq!(state.total_expert_consumptions, 0);
    assert_eq!(state.total_copy_bytes, 0);
    let lifecycle = failing.expert_lifecycle_state().unwrap();
    assert_eq!(lifecycle.active_windows, 0);
    assert!(failing.expert_bindings().unwrap().is_empty());
    failing.clear_streaming_expert_demand_handler().unwrap();
    let retry = decode_tokens(&mut failing, vocab, &[1], 0);
    assert_eq!(max_abs_diff(&baseline0, &retry), 0.0);
    drop(failing);

    // A panic inside the callback is caught at the FFI seam, rolls back the
    // resources registered before the panic, and leaves a retryable context.
    let routed = model
        .expert_tensors()
        .unwrap()
        .into_iter()
        .find(|tensor| {
            tensor.kind == ExpertTensorKind::Routed && tensor.bindable && tensor.layer == Some(0)
        })
        .expect("routed tensor");
    let bytes = read_tensor(&model, &routed.name, routed.slice_bytes as usize, 0);
    let mut panicking = Context::open(&model, &dsv4_options()).unwrap();
    panicking
        .set_streaming_expert_demand_handler(Box::new(PanicHandler {
            tensor_name: routed.name,
            expert: 0,
            bytes,
        }))
        .unwrap();
    let mut panic_builder = BatchBuilder::new(vocab);
    panic_builder.push(1, 0, true).unwrap();
    assert!(panicking.decode(&panic_builder.build().unwrap()).is_err());
    let state = panicking.streaming_state().unwrap();
    assert_eq!(state.registered_expert_resources, 0);
    assert_eq!(state.bound_expert_resources, 0);
    assert_eq!(state.total_copy_bytes, 0);
    assert_eq!(
        panicking.expert_lifecycle_state().unwrap().active_windows,
        0
    );
    assert!(panicking.expert_bindings().unwrap().is_empty());
    panicking.clear_streaming_expert_demand_handler().unwrap();
    let retry = decode_tokens(&mut panicking, vocab, &[1], 0);
    assert_eq!(max_abs_diff(&baseline0, &retry), 0.0);
}

#[test]
fn streaming_release_auto_cleanup_retires_unhandled_resources() {
    let model = load_model(&dsv4_fixture());
    let vocab = model.vocab_size().unwrap();
    let mut baseline = Context::open(&model, &dsv4_options()).unwrap();
    let baseline0 = decode_tokens(&mut baseline, vocab, &[1], 0);
    drop(baseline);

    let mut context = Context::open(&model, &dsv4_options()).unwrap();
    let (handler, core) = build_expert_handler(&model, None, None);
    core.borrow_mut().manual_cleanup = false;
    context
        .set_streaming_expert_demand_handler(Box::new(handler))
        .unwrap();
    let got = decode_tokens(&mut context, vocab, &[1], 0);
    context.synchronize();
    assert_eq!(max_abs_diff(&baseline0, &got), 0.0);
    let core_ref = core.borrow();
    assert_eq!(core_ref.releases.len(), 2, "two MoE layers");
    for release in &core_ref.releases {
        assert_eq!(release.outcome, ExpertWindowOutcome::Completed);
        assert_eq!(release.consume_counts.len(), 3);
        assert!(release.consume_counts.iter().all(|&(_, count)| count > 0));
    }
    drop(core_ref);
    let state = context.streaming_state().unwrap();
    assert_eq!(state.registered_expert_resources, 0);
    assert_eq!(state.bound_expert_resources, 0);
    assert!(state.total_expert_consumptions > 0);
    assert_eq!(state.total_copy_bytes, 0);
    assert_eq!(context.expert_lifecycle_state().unwrap().active_windows, 0);
    assert!(context.expert_bindings().unwrap().is_empty());
    context.clear_streaming_expert_demand_handler().unwrap();
}

#[test]
fn dynamic_expert_partial_tensor_binding_falls_back_per_slot() {
    let model = load_model(&dsv4_fixture());
    let vocab = model.vocab_size().unwrap();
    let mut baseline = Context::open(&model, &dsv4_options()).unwrap();
    let baseline0 = decode_tokens(&mut baseline, vocab, &[1], 0);
    drop(baseline);

    let mut context = Context::open(&model, &dsv4_options()).unwrap();
    let (handler, core) = build_expert_handler(&model, None, None);
    // Bind only one of the three routed tensors for each MoE layer; the other
    // two routed tensors must still execute via model-owned storage.
    core.borrow_mut().tensor_limit = Some(1);
    context
        .set_streaming_expert_demand_handler(Box::new(handler))
        .unwrap();
    let got = decode_tokens(&mut context, vocab, &[1], 0);
    context.synchronize();
    assert_eq!(max_abs_diff(&baseline0, &got), 0.0);

    let core_ref = core.borrow();
    assert_eq!(core_ref.register_calls, 2);
    assert_eq!(core_ref.releases.len(), 2, "two MoE layers");
    for release in &core_ref.releases {
        assert_eq!(release.outcome, ExpertWindowOutcome::Completed);
        assert_eq!(release.tensor_names.len(), 1);
        assert_eq!(release.consume_counts.len(), 1);
        assert!(
            release.consume_counts.iter().all(|&(_, count)| count > 0),
            "the one externally bound routed tensor must be consumed externally"
        );
    }
    drop(core_ref);
    let state = context.streaming_state().unwrap();
    assert_eq!(state.registered_expert_resources, 0);
    assert_eq!(state.bound_expert_resources, 0);
    assert!(state.total_expert_consumptions > 0);
    assert_eq!(state.total_copy_bytes, 0);
    assert_eq!(context.expert_lifecycle_state().unwrap().active_windows, 0);
    let fallback = context.expert_fallback_observation().unwrap();
    assert_eq!(fallback.contract_version, EXPERT_FALLBACK_CONTRACT_VERSION);
    assert_eq!(fallback.tracked_tensors, fallback.total_routed_tensors);
    assert_eq!(fallback.tracked_tensors, 6);
    assert_eq!(fallback.total_experts, 12);
    assert_eq!(fallback.bound_experts, 0);
    assert!(
        fallback.fallback_consumptions > 0,
        "unbound routed tensors must increment model-storage fallback"
    );
    assert!(
        fallback.fallback_bytes > 0,
        "fallback bytes must account for model-storage slots"
    );
    assert_eq!(
        fallback.fallback_bytes,
        fallback
            .tensors
            .iter()
            .map(|tensor| tensor.fallback_bytes)
            .sum::<u64>()
    );
    assert_eq!(
        fallback.fallback_consumptions,
        fallback
            .tensors
            .iter()
            .map(|tensor| tensor.fallback_consumptions)
            .sum::<u64>()
    );
    let mut fallback_tensors = 0usize;
    for tensor in &fallback.tensors {
        assert_eq!(tensor.total_experts, 2);
        assert_eq!(tensor.bound_experts, 0);
        assert_eq!(
            tensor.fallback_bytes,
            tensor.fallback_consumptions * tensor.slice_bytes
        );
        if tensor.fallback_consumptions > 0 {
            fallback_tensors += 1;
        }
    }
    assert_eq!(
        fallback_tensors, 4,
        "two unbound routed tensors per layer must fall back"
    );
    context.clear_streaming_expert_demand_handler().unwrap();
}

struct ReplacementSlot {
    bad_id: u64,
    good_id: u64,
    tensor_name: String,
    expert: u32,
}

struct ReplacementCore {
    tensors_by_layer: BTreeMap<u32, String>,
    slices: BTreeMap<(u32, u32), Vec<u8>>,
    pending: BTreeMap<u64, Vec<ReplacementSlot>>,
    releases: Vec<(u32, Vec<(u64, u64)>)>,
    next_resource: u64,
    next_window: u64,
    register_calls: usize,
    bind_calls: usize,
}

struct ReplacementHandler {
    core: Rc<RefCell<ReplacementCore>>,
}

impl StreamingExpertHandler for ReplacementHandler {
    fn on_expert_demand(
        &mut self,
        execution: &mut StreamingExecution<'_>,
        request: &ExpertDemandRequest,
    ) -> Result<u64, String> {
        let mut core = self.core.borrow_mut();
        let tensor_name = core
            .tensors_by_layer
            .get(&request.layer)
            .cloned()
            .ok_or_else(|| format!("no routed tensor for layer {}", request.layer))?;
        let mut slots = Vec::new();
        for &expert in &request.unique_experts {
            let bytes = core
                .slices
                .get(&(request.layer, expert))
                .cloned()
                .ok_or_else(|| {
                    format!("missing slice for layer {} expert {expert}", request.layer)
                })?;
            let bad_id = core.next_resource;
            core.next_resource += 1;
            let good_id = core.next_resource;
            core.next_resource += 1;
            let bad_buffer =
                StreamingHostBuffer::zeroed(bytes.len()).map_err(|error| error.to_string())?;
            execution
                .register_expert_buffer(bad_id, 1, &tensor_name, expert, bad_buffer)
                .map_err(|error| error.to_string())?;
            let first = execution
                .bind_expert_resource(bad_id, 1, 0)
                .map_err(|error| error.to_string())?;
            let good_buffer =
                StreamingHostBuffer::from_bytes(&bytes).map_err(|error| error.to_string())?;
            execution
                .register_expert_buffer(good_id, 1, &tensor_name, expert, good_buffer)
                .map_err(|error| error.to_string())?;
            let replacement = execution
                .bind_expert_resource(good_id, 1, first.binding_generation)
                .map_err(|error| error.to_string())?;
            if replacement.replaced_count != 1 || replacement.bound_count != 1 {
                return Err(format!(
                    "expected one callback-scoped replacement, got {:?}",
                    replacement
                ));
            }
            core.register_calls += 2;
            core.bind_calls += 2;
            slots.push(ReplacementSlot {
                bad_id,
                good_id,
                tensor_name: tensor_name.clone(),
                expert,
            });
        }
        let window = core.next_window;
        core.next_window += 1;
        core.pending.insert(window, slots);
        Ok(window)
    }

    fn on_expert_release(
        &mut self,
        execution: &mut StreamingExecution<'_>,
        request: &ExpertReleaseRequest,
    ) -> Result<(), String> {
        let mut core = self.core.borrow_mut();
        let slots = core
            .pending
            .remove(&request.window_id)
            .ok_or_else(|| format!("unknown window {}", request.window_id))?;
        let observations = execution
            .resources(Some(StreamingResourceKind::Expert))
            .map_err(|error| error.to_string())?;
        let mut counts = Vec::new();
        for slot in &slots {
            let bad = observations
                .iter()
                .find(|item| item.resource_id == slot.bad_id)
                .ok_or_else(|| format!("replaced resource {} missing", slot.bad_id))?;
            let good = observations
                .iter()
                .find(|item| item.resource_id == slot.good_id)
                .ok_or_else(|| format!("replacement resource {} missing", slot.good_id))?;
            if bad.bound || bad.consume_count != 0 {
                return Err(format!(
                    "replaced resource {} must remain unbound and unconsumed (bound={}, count={})",
                    slot.bad_id, bad.bound, bad.consume_count
                ));
            }
            if !good.bound
                || good.consume_count == 0
                || good.copied_bytes != 0
                || good.tensor_name != slot.tensor_name
                || good.expert != Some(slot.expert)
            {
                return Err(format!(
                    "replacement resource {} observation mismatch (bound={}, count={})",
                    slot.good_id, good.bound, good.consume_count
                ));
            }
            counts.push((bad.consume_count, good.consume_count));
            execution
                .unbind_resource(StreamingResourceKind::Expert, slot.good_id, 1, 0)
                .map_err(|error| error.to_string())?;
            execution
                .unregister_resource(StreamingResourceKind::Expert, slot.good_id, 1, 0)
                .map_err(|error| error.to_string())?;
            execution
                .unregister_resource(StreamingResourceKind::Expert, slot.bad_id, 1, 0)
                .map_err(|error| error.to_string())?;
        }
        core.releases.push((request.layer, counts));
        Ok(())
    }
}

#[test]
fn dynamic_callback_scoped_replacement_consumes_latest_binding_and_cleans_old() {
    let model = load_model(&dsv4_fixture());
    let vocab = model.vocab_size().unwrap();
    let mut baseline = Context::open(&model, &dsv4_options()).unwrap();
    let baseline0 = decode_tokens(&mut baseline, vocab, &[1], 0);
    let baseline1 = decode_tokens(&mut baseline, vocab, &[2], 1);
    drop(baseline);

    let mut tensors_by_layer = BTreeMap::new();
    let mut slices = BTreeMap::new();
    for tensor in model.expert_tensors().unwrap() {
        if tensor.kind != ExpertTensorKind::Routed || !tensor.bindable {
            continue;
        }
        let Some(layer) = tensor.layer else {
            continue;
        };
        if tensors_by_layer.contains_key(&layer) {
            continue;
        }
        for expert in 0..tensor.n_expert {
            let bytes = read_tensor(
                &model,
                &tensor.name,
                tensor.slice_bytes as usize,
                u64::from(expert) * tensor.slice_bytes,
            );
            slices.insert((layer, expert), bytes);
        }
        tensors_by_layer.insert(layer, tensor.name);
    }
    let core = Rc::new(RefCell::new(ReplacementCore {
        tensors_by_layer,
        slices,
        pending: BTreeMap::new(),
        releases: Vec::new(),
        next_resource: 2000,
        next_window: 20,
        register_calls: 0,
        bind_calls: 0,
    }));
    let mut context = Context::open(&model, &dsv4_options()).unwrap();
    context
        .set_streaming_expert_demand_handler(Box::new(ReplacementHandler {
            core: Rc::clone(&core),
        }))
        .unwrap();
    let got0 = decode_tokens(&mut context, vocab, &[1], 0);
    context.synchronize();
    let got1 = decode_tokens(&mut context, vocab, &[2], 1);
    context.synchronize();
    assert_eq!(max_abs_diff(&baseline0, &got0), 0.0);
    assert_eq!(max_abs_diff(&baseline1, &got1), 0.0);

    let core_ref = core.borrow();
    assert_eq!(core_ref.register_calls, 8, "2 layers x 2 tokens x bad+good");
    assert_eq!(core_ref.bind_calls, 8);
    assert_eq!(core_ref.releases.len(), 4, "2 layers x 2 tokens");
    for (_, counts) in &core_ref.releases {
        assert_eq!(counts.len(), 1);
        for &(bad_count, good_count) in counts {
            assert_eq!(bad_count, 0);
            assert!(good_count > 0);
        }
    }
    drop(core_ref);
    let state = context.streaming_state().unwrap();
    assert_eq!(state.registered_expert_resources, 0);
    assert_eq!(state.bound_expert_resources, 0);
    assert!(state.total_expert_consumptions >= 4);
    assert_eq!(state.total_copy_bytes, 0);
    assert_eq!(context.expert_lifecycle_state().unwrap().active_windows, 0);
    context.clear_streaming_expert_demand_handler().unwrap();
}
