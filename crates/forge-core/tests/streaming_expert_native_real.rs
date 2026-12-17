//! Opt-in real-model validation of R11.8 callback-scoped dynamic expert
//! streaming on a MoE GGUF (validated locally with DeepSeek-Coder-V2-Lite).
//!
//! ```text
//! FORGE_STREAMING_EXPERT_MODEL=/path/to/moe.gguf \
//!   cargo test -p forge-core --test streaming_expert_native_real -- --ignored --nocapture
//! ```
//!
//! The handler reads the actual selected routed-expert slices from the model
//! on demand, moves them into aligned external host buffers, and registers and
//! binds them from inside the native pre-layer demand callback. Native
//! `MUL_MAT_ID` consumes those external pointers directly; compare logits with
//! the model-storage baseline, then substitute zeroed external layer-0 slices
//! to prove the output actually depends on the external buffers.

mod support;

use forge_core::model::set_log_quiet;
use forge_core::{
    BatchBuilder, Context, ContextOptions, ExpertDemandRequest, ExpertReleaseRequest,
    ExpertTensorKind, ExpertWindowOutcome, Model, ModelLoadMode, ModelOptions, StreamingError,
    StreamingExecution, StreamingExpertHandler, StreamingHostBuffer, StreamingResourceKind,
};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::Instant;

fn model_path() -> PathBuf {
    let value = std::env::var_os("FORGE_STREAMING_EXPERT_MODEL")
        .or_else(|| std::env::var_os("FORGE_EXPERT_NATIVE_MODEL"))
        .unwrap_or_else(|| panic!("set FORGE_STREAMING_EXPERT_MODEL to a local MoE GGUF model"));
    let path = PathBuf::from(value);
    assert!(path.is_file(), "model not found: {}", path.display());
    path
}

fn options() -> ContextOptions {
    let mut options = ContextOptions::default();
    options.n_ctx = 128;
    options.n_batch = 16;
    options.n_ubatch = 16;
    options.n_threads = 4;
    options.n_threads_batch = 4;
    options
}

fn decode_logits(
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

fn dense_tensor(model: &Model, name: &str) -> (Vec<u8>, String) {
    let info = model
        .tensor_storage()
        .expect("tensor storage")
        .into_iter()
        .find(|info| info.name == name)
        .unwrap_or_else(|| panic!("dense tensor {name} not found"));
    let mut bytes = vec![0u8; info.tensor_bytes as usize];
    model
        .read_tensor_bytes(name, 0, &mut bytes)
        .unwrap_or_else(|error| panic!("read dense {name}: {error}"));
    (bytes, info.type_name)
}

fn argmax(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(index, _)| index as u32)
        .expect("non-empty logits")
}

#[derive(Debug, Clone)]
struct ReleaseSummary {
    layer: u32,
    outcome: ExpertWindowOutcome,
    resources: usize,
    total_consume: u64,
    copied_bytes: u64,
}

type PendingSlice = (u64, u64, String, u32, u64);

struct Core {
    model: Model,
    tensors_by_layer: BTreeMap<u32, Vec<(String, usize)>>,
    corrupt_layer: Option<u32>,
    next_resource: u64,
    next_window: u64,
    pending: BTreeMap<u64, Vec<PendingSlice>>,
    releases: Vec<ReleaseSummary>,
}

struct RealStreamingHandler {
    core: Rc<RefCell<Core>>,
}

impl StreamingExpertHandler for RealStreamingHandler {
    fn on_expert_demand(
        &mut self,
        execution: &mut StreamingExecution<'_>,
        request: &ExpertDemandRequest,
    ) -> Result<u64, String> {
        let mut core = self.core.borrow_mut();
        let names = core
            .tensors_by_layer
            .get(&request.layer)
            .cloned()
            .unwrap_or_default();
        let corrupt = core.corrupt_layer == Some(request.layer);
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
                pending.push((id, 1, name.clone(), expert, *slice_bytes as u64));
            }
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
        let mut total_consume = 0u64;
        let mut copied_bytes = 0u64;
        for (id, _, name, expert, byte_size) in &pending {
            let obs = observations
                .iter()
                .find(|obs| obs.resource_id == *id)
                .ok_or_else(|| format!("missing observation for resource {id}"))?;
            if obs.tensor_name != *name || obs.expert != Some(*expert) {
                return Err(format!("identity mismatch for resource {id}"));
            }
            if obs.consume_count == 0 {
                return Err(format!("resource {id} was not consumed natively"));
            }
            total_consume += obs.consume_count;
            let _ = byte_size;
            copied_bytes += obs.copied_bytes;
        }
        for (id, generation, _, _, _) in &pending {
            execution
                .unbind_resource(StreamingResourceKind::Expert, *id, *generation, 0)
                .map_err(|e| e.to_string())?;
            execution
                .unregister_resource(StreamingResourceKind::Expert, *id, *generation, 0)
                .map_err(|e| e.to_string())?;
        }
        core.releases.push(ReleaseSummary {
            layer: request.layer,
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
    corrupt_layer: Option<u32>,
) -> (Rc<RefCell<Core>>, usize) {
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
    let layers = tensors_by_layer.len();
    let core = Rc::new(RefCell::new(Core {
        model: model.clone(),
        tensors_by_layer,
        corrupt_layer,
        next_resource: 10_000,
        next_window: 1,
        pending: BTreeMap::new(),
        releases: Vec::new(),
    }));
    context
        .set_streaming_expert_demand_handler(Box::new(RealStreamingHandler {
            core: Rc::clone(&core),
        }))
        .expect("install streaming handler");
    (core, layers)
}

#[test]
#[ignore = "requires FORGE_STREAMING_EXPERT_MODEL=<local MoE GGUF with native expert demand nodes>"]
fn real_moe_model_dynamic_expert_streaming_matches_baseline() {
    set_log_quiet(true);
    let path = model_path();
    let mut model_options = ModelOptions::default().without_cpu_weight_repacking();
    model_options.load_mode = ModelLoadMode::MmapNoPrefetch;
    let model = Model::load_with_options(&path, &model_options).expect("load MoE model");
    let vocab = model.vocab_size().expect("vocab");
    let tokenizer = forge_core::Tokenizer::open(&model).expect("tokenizer");
    let prompt = tokenizer
        .encode("Hi", &forge_core::EncodeOptions::default())
        .expect("encode prompt");
    assert!(!prompt.is_empty(), "prompt must have at least one token");
    let info = model.expert_info().expect("expert info");
    assert!(info.is_moe && info.n_expert > 1);
    let first_moe_layer = model
        .expert_tensors()
        .expect("expert tensors")
        .into_iter()
        .filter(|tensor| tensor.kind == ExpertTensorKind::Routed && tensor.bindable)
        .filter_map(|tensor| tensor.layer)
        .min()
        .expect("at least one routed expert layer");
    let started = Instant::now();

    // Baseline with model-storage routed experts.
    let mut baseline = Context::open(&model, &options()).expect("baseline context");
    let baseline_prompt = decode_logits(&mut baseline, vocab, &prompt, 0);
    baseline.synchronize();
    let next_token = argmax(&baseline_prompt);
    let baseline_next = decode_logits(&mut baseline, vocab, &[next_token], prompt.len() as u32);
    baseline.synchronize();
    drop(baseline);

    // Streamed context: callback reads/binds actual selected experts into
    // external aligned buffers, then unbinds/unregisters them at release.
    let mut streamed = Context::open(&model, &options()).expect("streamed context");
    let (core, n_moe_layers) = install_handler(&mut streamed, &model, None);
    let streamed_prompt = decode_logits(&mut streamed, vocab, &prompt, 0);
    streamed.synchronize();
    let streamed_next = decode_logits(&mut streamed, vocab, &[next_token], prompt.len() as u32);
    streamed.synchronize();
    let state = streamed.streaming_state().expect("streaming state");
    let prompt_diff = max_abs_diff(&baseline_prompt, &streamed_prompt);
    let next_diff = max_abs_diff(&baseline_next, &streamed_next);
    assert_eq!(
        prompt_diff, 0.0,
        "streamed prompt logits differ: {prompt_diff}"
    );
    assert_eq!(next_diff, 0.0, "streamed next logits differ: {next_diff}");
    assert_eq!(state.registered_expert_resources, 0);
    assert_eq!(state.bound_expert_resources, 0);
    assert_eq!(state.total_copy_bytes, 0);
    assert!(state.total_expert_consumptions > 0);
    let lifecycle = streamed.expert_lifecycle_state().expect("lifecycle");
    assert_eq!(lifecycle.active_windows, 0);
    assert!(lifecycle.completed_windows >= 2 * n_moe_layers as u64);
    {
        let core_ref = core.borrow();
        assert_eq!(core_ref.pending.len(), 0);
        assert!(!core_ref.releases.is_empty());
        assert!(core_ref
            .releases
            .iter()
            .all(|r| r.outcome == ExpertWindowOutcome::Completed
                && r.resources > 0
                && r.total_consume > 0
                && r.copied_bytes == 0));
    }
    streamed.clear_streaming_expert_demand_handler().unwrap();
    let streamed_consume = state.total_expert_consumptions;
    let streamed_release_count = core.borrow().releases.len();
    let streamed_window_count = core
        .borrow()
        .releases
        .iter()
        .filter(|r| r.layer == first_moe_layer)
        .count();
    drop(core);
    drop(streamed);

    // Corrupt external slices for the first actual MoE layer (some feed-forward
    // architectures use dense prefix layers) and prove output changes while
    // native consumption still occurs.
    let corrupt_layer = first_moe_layer;
    let mut corrupted = Context::open(&model, &options()).expect("corrupted context");
    let (_corrupt_core, _) = install_handler(&mut corrupted, &model, Some(corrupt_layer));
    let corrupt_logits = decode_logits(&mut corrupted, vocab, &prompt, 0);
    corrupted.synchronize();
    let corrupt_diff = max_abs_diff(&baseline_prompt, &corrupt_logits);
    assert!(
        corrupt_diff > 1e-4,
        "zeroed external expert slices did not change real MoE output (diff {corrupt_diff})"
    );
    assert_eq!(
        corrupted
            .streaming_state()
            .unwrap()
            .registered_expert_resources,
        0
    );
    corrupted.clear_streaming_expert_demand_handler().unwrap();
    let elapsed_ms = started.elapsed().as_millis();
    println!(
        "streaming_expert_native_real: prompt_tokens={} layers={} windows={} first_layer_windows={} consume={} prompt_diff={prompt_diff:.9} next_diff={next_diff:.9} corrupt_layer={corrupt_layer} corrupt_diff={corrupt_diff:.9} elapsed_ms={elapsed_ms}",
        prompt.len(),
        n_moe_layers,
        streamed_release_count,
        streamed_window_count,
        streamed_consume,
    );
    if let Some(out) = std::env::var_os("FORGE_STREAMING_EXPERT_EVIDENCE_OUT") {
        let model_path = path
            .to_string_lossy()
            .replace('\\', "\\\\")
            .replace('"', "\\\"");
        let evidence = format!(
            "{{\"schema_version\":1,\"backend\":\"CPU\",\"model\":\"{model_path}\",\"architecture\":\"{}\",\"is_moe\":{},\"n_expert\":{},\"n_layer\":{},\"prompt_tokens\":{},\"prompt\":\"Hi\",\"streamed_prompt_max_abs_diff\":{prompt_diff:.9},\"streamed_next_max_abs_diff\":{next_diff:.9},\"first_moe_layer\":{first_moe_layer},\"corrupted_expert_layer\":{corrupt_layer},\"zeroed_expert_layer_max_abs_diff\":{corrupt_diff:.9},\"native_expert_consumptions\":{streamed_consume},\"windows\":{streamed_release_count},\"first_moe_layer_windows\":{streamed_window_count},\"total_copy_bytes\":0,\"elapsed_ms\":{elapsed_ms},\"note\":\"Demand callback registered and bound actual selected routed-expert slices from aligned external host buffers; native MUL_MAT_ID consumed them directly (consume_count>0, copied_bytes=0); release callback unbound/unregistered them with zero active windows after decode.\"}}\n",
            model.description().unwrap_or_default().replace('"', "\\\""),
            info.is_moe,
            info.n_expert,
            info.n_layer,
            prompt.len(),
        );
        std::fs::write(out, evidence).expect("write expert evidence JSON");
    }
    let _ = StreamingError::Busy;
}

#[test]
#[ignore = "requires FORGE_STREAMING_EXPERT_MODEL=<local MoE GGUF> for real dense + dynamic expert CPU validation"]
fn real_moe_model_dense_and_expert_streaming_matches_baseline() {
    set_log_quiet(true);
    let path = model_path();
    let mut model_options = ModelOptions::default().without_cpu_weight_repacking();
    model_options.load_mode = ModelLoadMode::MmapNoPrefetch;
    let model = Model::load_with_options(&path, &model_options).expect("load MoE model");
    let vocab = model.vocab_size().expect("vocab");
    let tokenizer = forge_core::Tokenizer::open(&model).expect("tokenizer");
    let prompt = tokenizer
        .encode("Hi", &forge_core::EncodeOptions::default())
        .expect("encode prompt");
    assert!(!prompt.is_empty(), "prompt must have at least one token");
    let info = model.expert_info().expect("expert info");
    assert!(info.is_moe && info.n_expert > 1);
    let first_moe_layer = model
        .expert_tensors()
        .expect("expert tensors")
        .into_iter()
        .filter(|tensor| tensor.kind == ExpertTensorKind::Routed && tensor.bindable)
        .filter_map(|tensor| tensor.layer)
        .min()
        .expect("at least one routed expert layer");
    let dense_name = "blk.1.attn_q.weight";
    let (dense_bytes, dense_type) = dense_tensor(&model, dense_name);
    assert!(!dense_bytes.is_empty());
    let started = Instant::now();

    // Baseline with model storage only.
    let mut baseline = Context::open(&model, &options()).expect("baseline context");
    let baseline_prompt = decode_logits(&mut baseline, vocab, &prompt, 0);
    baseline.synchronize();
    let next_token = argmax(&baseline_prompt);
    let baseline_next = decode_logits(&mut baseline, vocab, &[next_token], prompt.len() as u32);
    baseline.synchronize();
    drop(baseline);

    // Dense external layer matrix + callback-scoped dynamic routed experts.
    let mut streamed = Context::open(&model, &options()).expect("streamed context");
    let dense_id = 800;
    streamed
        .streaming_register_dense_buffer(
            dense_id,
            1,
            dense_name,
            StreamingHostBuffer::from_bytes(&dense_bytes).expect("aligned dense buffer"),
        )
        .expect("register dense");
    streamed
        .streaming_bind_dense_buffer(dense_id, 1, 0)
        .expect("bind dense");
    let (core, _) = install_handler(&mut streamed, &model, None);
    let streamed_prompt = decode_logits(&mut streamed, vocab, &prompt, 0);
    streamed.synchronize();
    let streamed_next = decode_logits(&mut streamed, vocab, &[next_token], prompt.len() as u32);
    streamed.synchronize();
    let prompt_diff = max_abs_diff(&baseline_prompt, &streamed_prompt);
    let next_diff = max_abs_diff(&baseline_next, &streamed_next);
    assert_eq!(
        prompt_diff, 0.0,
        "dense+expert prompt logits differ: {prompt_diff}"
    );
    assert_eq!(
        next_diff, 0.0,
        "dense+expert next logits differ: {next_diff}"
    );
    let state = streamed.streaming_state().expect("streaming state");
    assert_eq!(state.registered_dense_resources, 1);
    assert_eq!(state.bound_dense_resources, 1);
    assert!(state.total_dense_consumptions > 0);
    assert!(state.total_expert_consumptions > 0);
    assert_eq!(state.registered_expert_resources, 0);
    assert_eq!(state.bound_expert_resources, 0);
    assert_eq!(state.total_copy_bytes, 0);
    let dense_obs = streamed
        .streaming_resources(Some(StreamingResourceKind::Dense))
        .expect("dense resources")
        .into_iter()
        .find(|item| item.resource_id == dense_id)
        .expect("dense observation");
    assert!(dense_obs.bound);
    assert!(dense_obs.consume_count > 0);
    assert_eq!(dense_obs.copied_bytes, 0);
    assert_eq!(dense_obs.tensor_name, dense_name);
    let streamed_consume = state.total_expert_consumptions;
    let dense_consume = dense_obs.consume_count;
    let window_count = core.borrow().releases.len();
    assert!(!core.borrow().releases.is_empty());
    assert!(core.borrow().releases.iter().all(|release| {
        release.outcome == ExpertWindowOutcome::Completed
            && release.resources > 0
            && release.total_consume > 0
            && release.copied_bytes == 0
    }));
    streamed.clear_streaming_expert_demand_handler().unwrap();
    streamed.synchronize();
    streamed
        .streaming_unbind_resource(StreamingResourceKind::Dense, dense_id, 1, 0)
        .unwrap();
    streamed
        .streaming_unregister_resource(StreamingResourceKind::Dense, dense_id, 1, 0)
        .unwrap();
    drop(core);
    drop(streamed);

    // Independent dense zeroing: experts stay external and are consumed.
    let mut dense_zero_ctx = Context::open(&model, &options()).expect("dense zero context");
    dense_zero_ctx
        .streaming_register_dense_buffer(
            dense_id,
            1,
            dense_name,
            StreamingHostBuffer::zeroed(dense_bytes.len()).unwrap(),
        )
        .unwrap();
    dense_zero_ctx
        .streaming_bind_dense_buffer(dense_id, 1, 0)
        .unwrap();
    let (zero_dense_core, _) = install_handler(&mut dense_zero_ctx, &model, None);
    let dense_zero_logits = decode_logits(&mut dense_zero_ctx, vocab, &prompt, 0);
    dense_zero_ctx.synchronize();
    let dense_zero_diff = max_abs_diff(&baseline_prompt, &dense_zero_logits);
    assert!(
        dense_zero_diff > 1e-4,
        "zeroed dense buffer did not change real MoE logits ({dense_zero_diff})"
    );
    let dense_zero_state = dense_zero_ctx.streaming_state().unwrap();
    assert!(dense_zero_state.total_dense_consumptions > 0);
    assert!(dense_zero_state.total_expert_consumptions > 0);
    assert_eq!(dense_zero_state.total_copy_bytes, 0);
    assert_eq!(dense_zero_state.bound_expert_resources, 0);
    assert!(zero_dense_core
        .borrow()
        .releases
        .iter()
        .all(|r| { r.total_consume > 0 && r.copied_bytes == 0 }));
    dense_zero_ctx
        .clear_streaming_expert_demand_handler()
        .unwrap();
    dense_zero_ctx.synchronize();
    dense_zero_ctx
        .streaming_unbind_resource(StreamingResourceKind::Dense, dense_id, 1, 0)
        .unwrap();
    dense_zero_ctx
        .streaming_unregister_resource(StreamingResourceKind::Dense, dense_id, 1, 0)
        .unwrap();
    drop(zero_dense_core);
    drop(dense_zero_ctx);

    // Independent expert zeroing on the first MoE layer with valid external
    // dense bytes; native consumption still occurs for both categories.
    let mut expert_zero_ctx = Context::open(&model, &options()).expect("expert zero context");
    expert_zero_ctx
        .streaming_register_dense_buffer(
            dense_id,
            1,
            dense_name,
            StreamingHostBuffer::from_bytes(&dense_bytes).unwrap(),
        )
        .unwrap();
    expert_zero_ctx
        .streaming_bind_dense_buffer(dense_id, 1, 0)
        .unwrap();
    let (zero_expert_core, _) =
        install_handler(&mut expert_zero_ctx, &model, Some(first_moe_layer));
    let expert_zero_logits = decode_logits(&mut expert_zero_ctx, vocab, &prompt, 0);
    expert_zero_ctx.synchronize();
    let expert_zero_diff = max_abs_diff(&baseline_prompt, &expert_zero_logits);
    assert!(
        expert_zero_diff > 1e-4,
        "zeroed external expert slices did not change real MoE logits ({expert_zero_diff})"
    );
    let expert_zero_state = expert_zero_ctx.streaming_state().unwrap();
    assert!(expert_zero_state.total_dense_consumptions > 0);
    assert!(expert_zero_state.total_expert_consumptions > 0);
    assert_eq!(expert_zero_state.total_copy_bytes, 0);
    assert_eq!(expert_zero_state.bound_expert_resources, 0);
    assert!(zero_expert_core
        .borrow()
        .releases
        .iter()
        .all(|r| { r.total_consume > 0 && r.copied_bytes == 0 }));
    expert_zero_ctx
        .clear_streaming_expert_demand_handler()
        .unwrap();
    expert_zero_ctx.synchronize();
    expert_zero_ctx
        .streaming_unbind_resource(StreamingResourceKind::Dense, dense_id, 1, 0)
        .unwrap();
    expert_zero_ctx
        .streaming_unregister_resource(StreamingResourceKind::Dense, dense_id, 1, 0)
        .unwrap();
    drop(zero_expert_core);
    drop(expert_zero_ctx);

    let elapsed_ms = started.elapsed().as_millis();
    println!(
        "streaming_expert_native_real dense+experts: prompt_tokens={} dense={dense_name} dense_type={dense_type} prompt_diff={prompt_diff:.9} next_diff={next_diff:.9} dense_consume={dense_consume} expert_consume={streamed_consume} windows={window_count} dense_zero_diff={dense_zero_diff:.9} expert_zero_diff={expert_zero_diff:.9} elapsed_ms={elapsed_ms}",
        prompt.len()
    );
    if let Some(out) = std::env::var_os("FORGE_STREAMING_DENSE_EXPERT_EVIDENCE_OUT") {
        let model_path = path
            .to_string_lossy()
            .replace('\\', "\\\\")
            .replace('"', "\\\"");
        let evidence = format!(
            "{{\"schema_version\":1,\"backend\":\"CPU\",\"model\":\"{model_path}\",\"architecture\":\"{}\",\"is_moe\":{},\"n_expert\":{},\"n_layer\":{},\"prompt_tokens\":{},\"prompt\":\"Hi\",\"dense_tensor\":\"{dense_name}\",\"dense_tensor_type\":\"{dense_type}\",\"streamed_prompt_max_abs_diff\":{prompt_diff:.9},\"streamed_next_max_abs_diff\":{next_diff:.9},\"dense_consume_count\":{dense_consume},\"native_expert_consumptions\":{streamed_consume},\"expert_windows\":{window_count},\"dense_zero_max_abs_diff\":{dense_zero_diff:.9},\"expert_zero_max_abs_diff\":{expert_zero_diff:.9},\"first_moe_layer\":{first_moe_layer},\"total_copy_bytes\":0,\"elapsed_ms\":{elapsed_ms},\"note\":\"Real DeepSeek-Coder-V2-Lite CPU context simultaneously consumed a model-owned external dense layer matrix (native MUL_MAT) and callback-scoped dynamic external routed-expert slices (native MUL_MAT_ID), with zero copied bytes. Independent zeroing of each category changed logits. MLA architecture prevents the current paged-KV CPU scope (llama/qwen2/qwen2moe) from attaching here; dense+paged and all-three deterministic validation are separate evidence.\"}}\n",
            model.description().unwrap_or_default().replace('"', "\\\""),
            info.is_moe,
            info.n_expert,
            info.n_layer,
            prompt.len(),
        );
        std::fs::write(out, evidence).expect("write dense+expert evidence JSON");
    }
}
