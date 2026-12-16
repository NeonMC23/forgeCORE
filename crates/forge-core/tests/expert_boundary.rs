//! Deterministic MoE expert boundary and static placement tests.
//!
//! Uses the committed `tiny-dsv4.gguf` fixture (2 layers, 2 routed experts /
//! 1 used, shared expert, F32) by default. The real DeepSeek-Coder-V2-Lite
//! validation is opt-in through RAMforge's `FORGE_TEST_MODEL` harness.

mod support;

use forge_core::model::set_log_quiet;
use forge_core::{
    Batch, BatchBuilder, Context, ContextOptions, ExpertBoundaryEventKind, ExpertDemandHandler,
    ExpertDemandRequest, ExpertPlacement, ExpertReleaseRequest, ExpertRoutingOptions, ExpertSlice,
    ExpertSliceId, ExpertTensorKind, ExpertWindowOutcome, GpuLayers, Model, ModelLoadMode,
    ModelOptions,
};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

fn dsv4_path() -> PathBuf {
    support::fixture_path("FORGE_TEST_MODEL_DSV4", support::TINY_DSV4)
}

fn load_dsv4() -> Model {
    set_log_quiet(true);
    let mut options = ModelOptions::default();
    options.gpu_layers = GpuLayers::Cpu;
    options.load_mode = ModelLoadMode::MmapNoPrefetch;
    options.use_extra_bufts = Some(false);
    Model::load_with_options(&dsv4_path(), &options).expect("DSV4 fixture model must load")
}

fn single_token_batch(token: u32, position: u32) -> Batch {
    let mut builder = BatchBuilder::new(32);
    builder.push(token, position, true).expect("push token");
    builder.build().expect("build batch")
}

fn context_options(routing: bool) -> ContextOptions {
    let mut options = ContextOptions::default();
    options.n_ctx = 64;
    options.n_batch = 32;
    options.n_ubatch = 32;
    options.n_threads = 1;
    options.n_threads_batch = 1;
    if routing {
        options.routing = Some(ExpertRoutingOptions {
            max_observations: 64,
            expert_count: 2,
            expert_used_count: 1,
        });
    }
    options
}

fn max_abs_diff(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn layer_zero_routed(model: &Model) -> Vec<forge_core::ExpertTensorInfo> {
    model
        .expert_tensors()
        .expect("expert tensors")
        .into_iter()
        .filter(|tensor| {
            tensor.kind == ExpertTensorKind::Routed && tensor.layer == Some(0) && tensor.bindable
        })
        .collect()
}

fn read_expert_slices(
    model: &Model,
    tensors: &[forge_core::ExpertTensorInfo],
    expert: u32,
) -> Vec<(String, Vec<u8>)> {
    tensors
        .iter()
        .map(|tensor| {
            let mut bytes = vec![0u8; tensor.slice_bytes as usize];
            model
                .read_tensor_bytes(
                    &tensor.name,
                    u64::from(expert) * tensor.slice_bytes,
                    &mut bytes,
                )
                .expect("read expert slice");
            (tensor.name.clone(), bytes)
        })
        .collect()
}

fn bind_owned(
    context: &Context,
    generation: u64,
    owned: &[(String, Vec<u8>)],
    expert: u32,
) -> forge_core::ExpertBindOutcome {
    let slices: Vec<ExpertSlice<'_>> = owned
        .iter()
        .map(|(name, bytes)| ExpertSlice {
            tensor_name: name.as_str(),
            expert,
            data: bytes.as_slice(),
        })
        .collect();
    context
        .bind_expert_slices(generation, &slices)
        .expect("bind expert slices")
}

fn selected_layer_expert(context: &Context, layer: i32) -> u32 {
    context
        .routing_observations()
        .into_iter()
        .find(|observation| observation.layer == Some(layer))
        .expect("routing observation for layer")
        .selected_experts[0]
}

#[test]
fn model_expert_metadata_distinguishes_routed_and_shared() {
    let model = load_dsv4();
    let info = model.expert_info().expect("expert info");
    assert!(info.is_moe);
    assert_eq!(info.n_expert, 2);
    assert_eq!(info.n_expert_used, 1);
    assert_eq!(info.n_layer, 2);
    assert_eq!(info.routed_tensor_count, 6);
    assert_eq!(info.shared_tensor_count, 6);
    assert_eq!(info.binding_generation, 0);
    assert_eq!(info.observer_contract_version, 1);

    let tensors = model.expert_tensors().expect("expert tensors");
    assert_eq!(tensors.len(), 12);
    let routed: Vec<_> = tensors
        .iter()
        .filter(|tensor| tensor.kind == ExpertTensorKind::Routed)
        .collect();
    let shared: Vec<_> = tensors
        .iter()
        .filter(|tensor| tensor.kind == ExpertTensorKind::Shared)
        .collect();
    assert_eq!(routed.len(), 6);
    assert_eq!(shared.len(), 6);
    for tensor in routed {
        assert!(tensor.name.contains("_exps"), "{}", tensor.name);
        assert_eq!(tensor.n_expert, 2);
        assert!(tensor.bindable);
        assert!(tensor.host_buffer);
        assert!(!tensor.repacked);
        assert!(tensor.contiguous);
        assert!(tensor.layer.is_some());
        assert_eq!(
            tensor.slice_bytes * u64::from(tensor.n_expert),
            tensor.tensor_bytes
        );
        assert_eq!(tensor.ne[2], 2);
        assert_eq!(tensor.nb[2], tensor.slice_bytes);
    }
    for tensor in shared {
        assert!(tensor.name.contains("_shexp"), "{}", tensor.name);
        assert_eq!(tensor.n_expert, 1);
        assert!(!tensor.bindable);
        assert_eq!(tensor.slice_bytes, tensor.tensor_bytes);
    }

    let dense = Model::load(&support::fixture_path(
        "FORGE_TEST_MODEL",
        support::TINY_LLAMA,
    ))
    .expect("dense fixture");
    let dense_info = dense.expert_info().expect("dense info");
    assert!(!dense_info.is_moe);
    assert!(dense.expert_tensors().expect("dense tensors").is_empty());
}

#[test]
fn static_binding_preserves_logits_records_consumption_and_unloads() {
    let model = load_dsv4();

    // Baseline decode of two tokens to identify an actually routed expert and
    // capture logits at both positions.
    let mut baseline = Context::open(&model, &context_options(true)).expect("baseline");
    baseline
        .decode(&single_token_batch(1, 0))
        .expect("baseline token 0");
    let baseline_logits_0 = baseline.logits(0).expect("logits 0").values().to_vec();
    let selected_expert = selected_layer_expert(&baseline, 0);
    baseline
        .decode(&single_token_batch(2, 1))
        .expect("baseline token 1");
    let baseline_logits_1 = baseline.logits(0).expect("logits 1").values().to_vec();

    let routed = layer_zero_routed(&model);
    assert_eq!(routed.len(), 3, "gate/up/down routed tensors");
    let owned = read_expert_slices(&model, &routed, selected_expert);
    let slice_bytes: u64 = routed.iter().map(|tensor| tensor.slice_bytes).sum();

    let mut bound_context = Context::open(&model, &context_options(false)).expect("bound");
    assert!(bound_context.expert_bindings().unwrap().is_empty());
    let outcome = bind_owned(&bound_context, 0, &owned, selected_expert);
    assert_eq!(outcome.binding_generation, 1);
    assert_eq!(outcome.bound_count, 3);
    assert_eq!(outcome.replaced_count, 0);
    assert_eq!(outcome.copied_bytes, slice_bytes);
    let info = model.expert_info().unwrap();
    assert_eq!(info.binding_generation, 1);

    let bindings = bound_context.expert_bindings().unwrap();
    assert_eq!(bindings.len(), 3);
    for binding in &bindings {
        assert!(binding.bound);
        assert_eq!(binding.effective_placement, ExpertPlacement::HostBoundSlab);
        assert_eq!(binding.expert, selected_expert);
        assert_eq!(binding.layer, 0);
        assert_eq!(binding.consume_count, 0);
        assert_eq!(binding.binding_generation, 1);
    }

    // The bound bytes are identical to the file-backed slices, so logits must
    // match the baseline; the consume counters prove the slab was actually read
    // by the CPU MUL_MAT_ID kernels for the selected expert.
    bound_context
        .decode(&single_token_batch(1, 0))
        .expect("bound token 0");
    let bound_logits_0 = bound_context.logits(0).expect("logits").values().to_vec();
    assert_eq!(max_abs_diff(&baseline_logits_0, &bound_logits_0), 0.0);
    for binding in bound_context.expert_bindings().unwrap() {
        assert!(
            binding.consume_count > 0,
            "bound slice {} was never consumed",
            binding.tensor_name
        );
    }

    // Explicit release restores the default model storage and keeps decoding.
    let refs: Vec<ExpertSliceId> = routed
        .iter()
        .map(|tensor| ExpertSliceId {
            tensor_name: tensor.name.clone(),
            expert: selected_expert,
        })
        .collect();
    let released = bound_context
        .unbind_expert_slices(1, &refs)
        .expect("unbind");
    assert_eq!(released.binding_generation, 2);
    assert_eq!(released.removed_count, 3);
    assert_eq!(released.released_bytes, slice_bytes);
    assert!(bound_context.expert_bindings().unwrap().is_empty());
    assert_eq!(model.expert_info().unwrap().binding_generation, 2);

    bound_context
        .decode(&single_token_batch(2, 1))
        .expect("token after unbind");
    let logits_after_unbind = bound_context.logits(0).expect("logits").values().to_vec();
    assert_eq!(max_abs_diff(&baseline_logits_1, &logits_after_unbind), 0.0);
}

#[test]
fn bindings_survive_context_teardown_and_clean_model_unload() {
    let model = load_dsv4();
    let mut baseline = Context::open(&model, &context_options(true)).expect("baseline");
    baseline
        .decode(&single_token_batch(1, 0))
        .expect("baseline token");
    let baseline_logits = baseline.logits(0).unwrap().values().to_vec();
    let selected_expert = selected_layer_expert(&baseline, 0);
    let routed = layer_zero_routed(&model);
    let owned = read_expert_slices(&model, &routed, selected_expert);

    {
        let binding_context = Context::open(&model, &context_options(false)).expect("bind");
        let outcome = bind_owned(&binding_context, 0, &owned, selected_expert);
        assert_eq!(outcome.bound_count, 3);
        assert_eq!(model.expert_info().unwrap().binding_generation, 1);
        // Dropping the context must not free model-owned slabs or leave a
        // dangling native observer/binding pointer.
    }
    assert_eq!(model.expert_info().unwrap().binding_generation, 1);

    let mut second = Context::open(&model, &context_options(false)).expect("second context");
    assert_eq!(second.expert_bindings().unwrap().len(), 3);
    second
        .decode(&single_token_batch(1, 0))
        .expect("decode on new context with model bindings");
    let logits = second.logits(0).unwrap().values().to_vec();
    assert_eq!(max_abs_diff(&baseline_logits, &logits), 0.0);
    for binding in second.expert_bindings().unwrap() {
        assert!(binding.consume_count > 0);
    }
    let generation = model.expert_info().unwrap().binding_generation;
    let released = second.unbind_all_experts(generation).unwrap();
    assert_eq!(released.removed_count, 3);
    assert!(second.expert_bindings().unwrap().is_empty());
    drop(second);
    drop(baseline);
    drop(model);
}

#[test]
fn bound_bytes_are_consumed_not_silently_ignored() {
    let model = load_dsv4();
    let mut baseline = Context::open(&model, &context_options(true)).expect("baseline");
    baseline
        .decode(&single_token_batch(1, 0))
        .expect("baseline");
    let baseline_logits = baseline.logits(0).unwrap().values().to_vec();
    let selected_expert = selected_layer_expert(&baseline, 0);

    let routed = layer_zero_routed(&model);
    let corrupted: Vec<(String, Vec<u8>)> = routed
        .iter()
        .map(|tensor| (tensor.name.clone(), vec![0u8; tensor.slice_bytes as usize]))
        .collect();

    let context = Context::open(&model, &context_options(false)).expect("context");
    bind_owned(&context, 0, &corrupted, selected_expert);
    let mut context = context;
    context
        .decode(&single_token_batch(1, 0))
        .expect("decode with zeroed bound slices");
    let corrupted_logits = context.logits(0).unwrap().values().to_vec();
    assert!(corrupted_logits.iter().all(|value| value.is_finite()));
    assert!(
        max_abs_diff(&baseline_logits, &corrupted_logits) > 1e-4,
        "zeroed bound expert slices must change the routed layer output"
    );
    for binding in context.expert_bindings().unwrap() {
        assert!(binding.consume_count > 0);
    }
    context.unbind_all_experts(1).expect("unbind all");
    assert!(context.expert_bindings().unwrap().is_empty());
}

#[test]
fn binding_validation_is_atomic_and_rejects_bad_requests() {
    let model = load_dsv4();
    let context = Context::open(&model, &context_options(false)).expect("context");
    let routed = layer_zero_routed(&model);
    let tokenizer = routed[0].name.clone();
    let valid = read_expert_slices(&model, &routed[..1], 0);

    // A batch with one valid and one mismatched slice must leave zero bindings.
    let bad = vec![
        ExpertSlice {
            tensor_name: valid[0].0.as_str(),
            expert: 0,
            data: valid[0].1.as_slice(),
        },
        ExpertSlice {
            tensor_name: routed[1].name.as_str(),
            expert: 0,
            data: &valid[0].1[..valid[0].1.len() - 1],
        },
    ];
    assert!(context.bind_expert_slices(0, &bad).is_err());
    assert!(context.expert_bindings().unwrap().is_empty());
    assert_eq!(model.expert_info().unwrap().binding_generation, 0);

    // Bind one valid slice, then verify stale-generation and duplicate errors
    // leave the existing binding untouched.
    let first = bind_owned(&context, 0, &[(valid[0].0.clone(), valid[0].1.clone())], 0);
    assert_eq!(first.binding_generation, 1);
    let before = context.expert_bindings().unwrap();
    assert_eq!(before.len(), 1);
    assert!(context
        .bind_expert_slices(
            99,
            &[ExpertSlice {
                tensor_name: valid[0].0.as_str(),
                expert: 0,
                data: valid[0].1.as_slice(),
            }],
        )
        .is_err());
    assert_eq!(context.expert_bindings().unwrap(), before);

    // Out-of-range expert, shared tensor, duplicate slice and bad size.
    assert!(context
        .bind_expert_slices(
            1,
            &[ExpertSlice {
                tensor_name: valid[0].0.as_str(),
                expert: 2,
                data: valid[0].1.as_slice(),
            }],
        )
        .is_err());
    let shared = model
        .expert_tensors()
        .unwrap()
        .into_iter()
        .find(|tensor| tensor.kind == ExpertTensorKind::Shared)
        .unwrap();
    assert!(context
        .bind_expert_slices(
            1,
            &[ExpertSlice {
                tensor_name: shared.name.as_str(),
                expert: 0,
                data: &vec![0u8; shared.slice_bytes as usize],
            }],
        )
        .is_err());
    assert!(context
        .bind_expert_slices(
            1,
            &[
                ExpertSlice {
                    tensor_name: valid[0].0.as_str(),
                    expert: 1,
                    data: valid[0].1.as_slice(),
                },
                ExpertSlice {
                    tensor_name: valid[0].0.as_str(),
                    expert: 1,
                    data: valid[0].1.as_slice(),
                },
            ],
        )
        .is_err());
    assert!(context
        .bind_expert_slices(
            1,
            &[ExpertSlice {
                tensor_name: valid[0].0.as_str(),
                expert: 0,
                data: &valid[0].1[..valid[0].1.len() - 1],
            }],
        )
        .is_err());
    assert_eq!(context.expert_bindings().unwrap().len(), 1);

    // Unknown tensor and non-empty requirement.
    assert!(context
        .bind_expert_slices(
            1,
            &[ExpertSlice {
                tensor_name: "no.such.tensor",
                expert: 0,
                data: valid[0].1.as_slice(),
            }],
        )
        .is_err());
    assert!(context.bind_expert_slices(1, &[]).is_err());

    // Duplicate/missing refs and stale generations reject atomically.
    let existing = ExpertSliceId {
        tensor_name: tokenizer,
        expert: 0,
    };
    assert!(context
        .unbind_expert_slices(99, std::slice::from_ref(&existing))
        .is_err());
    assert_eq!(context.expert_bindings().unwrap().len(), 1);
    assert!(context
        .unbind_expert_slices(1, &[existing.clone(), existing.clone()])
        .is_err());
    let missing = ExpertSliceId {
        tensor_name: routed[1].name.clone(),
        expert: 0,
    };
    assert!(context
        .unbind_expert_slices(1, &[existing.clone(), missing])
        .is_err());
    assert_eq!(context.expert_bindings().unwrap().len(), 1);
    let released = context.unbind_expert_slices(1, &[existing]).unwrap();
    assert_eq!(released.removed_count, 1);
    assert_eq!(released.binding_generation, 2);
}

#[derive(Default)]
struct RecordingState {
    demands: Vec<ExpertDemandRequest>,
    releases: Vec<ExpertReleaseRequest>,
    next_window: u64,
    fail_demand_layer: Option<u32>,
    fail_release_layer: Option<u32>,
    panic_demand_layer: Option<u32>,
}

struct RecordingHandler {
    state: Arc<Mutex<RecordingState>>,
}

impl ExpertDemandHandler for RecordingHandler {
    fn on_expert_demand(&mut self, request: &ExpertDemandRequest) -> Result<u64, String> {
        let mut state = self.state.lock().unwrap();
        if state.panic_demand_layer == Some(request.layer) {
            panic!("injected handler panic");
        }
        if state.fail_demand_layer == Some(request.layer) {
            return Err(format!(
                "injected demand failure at layer {}",
                request.layer
            ));
        }
        state.demands.push(request.clone());
        let window_id = 100 + state.next_window;
        state.next_window += 1;
        Ok(window_id)
    }

    fn on_expert_release(&mut self, request: &ExpertReleaseRequest) -> Result<(), String> {
        let mut state = self.state.lock().unwrap();
        if state.fail_release_layer == Some(request.layer) {
            return Err(format!(
                "injected release failure at layer {}",
                request.layer
            ));
        }
        state.releases.push(request.clone());
        Ok(())
    }
}

fn install_handler(context: &mut Context, state: Arc<Mutex<RecordingState>>) {
    context
        .set_expert_demand_handler(Box::new(RecordingHandler { state }))
        .expect("install handler");
}

#[test]
fn demand_boundary_observes_actual_experts_matches_routing_and_releases() {
    let model = load_dsv4();
    let mut plain = Context::open(&model, &context_options(false)).expect("plain");
    plain
        .decode(&single_token_batch(1, 0))
        .expect("plain decode");
    let plain_logits = plain.logits(0).unwrap().values().to_vec();

    let mut context = Context::open(&model, &context_options(true)).expect("observed");
    let state = Arc::new(Mutex::new(RecordingState::default()));
    install_handler(&mut context, Arc::clone(&state));
    assert!(context.expert_lifecycle_state().unwrap().observer_installed);
    context
        .decode(&single_token_batch(1, 0))
        .expect("decode with handler");
    let logits = context.logits(0).unwrap().values().to_vec();
    assert_eq!(max_abs_diff(&plain_logits, &logits), 0.0);

    // The routing observer still works through the combined native callback.
    let routing = context.routing_observations();
    let mut routing_by_layer: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for observation in &routing {
        routing_by_layer.insert(
            observation.layer.unwrap() as u32,
            observation.selected_experts.clone(),
        );
    }

    let naive = state.lock().unwrap();
    assert_eq!(naive.demands.len(), 2, "two MoE layers");
    assert_eq!(naive.releases.len(), 2);
    for (index, demand) in naive.demands.iter().enumerate() {
        assert_eq!(demand.layer, index as u32);
        assert_eq!(demand.n_tokens, 1);
        assert_eq!(demand.n_expert_used, 1);
        assert_eq!(demand.selected_experts.len(), 1);
        let expected = routing_by_layer.get(&demand.layer).expect("routing layer");
        assert_eq!(demand.selected_experts, *expected);
        assert_eq!(demand.unique_experts, vec![demand.selected_experts[0]]);
    }
    for (index, release) in naive.releases.iter().enumerate() {
        assert_eq!(release.layer, index as u32);
        assert_eq!(release.outcome, ExpertWindowOutcome::Completed);
        assert_eq!(release.window_id, 100 + index as u64);
        assert_eq!(
            release.execution_generation,
            naive.demands[index].execution_generation
        );
    }
    drop(naive);

    let events = context.expert_boundary_events();
    assert_eq!(events.len(), 4);
    assert!(events
        .iter()
        .zip([
            (ExpertBoundaryEventKind::Demand, 0),
            (ExpertBoundaryEventKind::Release, 0),
            (ExpertBoundaryEventKind::Demand, 1),
            (ExpertBoundaryEventKind::Release, 1),
        ])
        .all(|(event, (kind, layer))| event.kind == kind && event.layer == layer && event.success));
    assert!(events.iter().all(|event| event.error.is_none()));

    let summary = context.expert_boundary_summary().unwrap();
    assert_eq!(summary.demand_events, 2);
    assert_eq!(summary.release_events, 2);
    assert_eq!(summary.failed_events, 0);
    assert_eq!(summary.retained_events, 4);

    let lifecycle = context.expert_lifecycle_state().unwrap();
    assert!(lifecycle.observer_installed);
    assert_eq!(lifecycle.active_windows, 0);
    assert_eq!(lifecycle.demand_windows, 2);
    assert_eq!(lifecycle.completed_windows, 2);
    assert_eq!(lifecycle.failed_windows, 0);
    assert_eq!(lifecycle.cancelled_windows, 0);
    assert_eq!(lifecycle.aborted_executions, 0);
    assert_eq!(lifecycle.last_layer, Some(1));
    assert_eq!(lifecycle.last_status, 0);
}

#[test]
fn demand_failure_aborts_cleanly_and_context_recovers_on_retry() {
    let model = load_dsv4();
    let mut plain = Context::open(&model, &context_options(false)).expect("plain");
    plain.decode(&single_token_batch(1, 0)).expect("plain");
    let baseline = plain.logits(0).unwrap().values().to_vec();

    let mut context = Context::open(&model, &context_options(false)).expect("context");
    let state = Arc::new(Mutex::new(RecordingState {
        fail_demand_layer: Some(1),
        ..RecordingState::default()
    }));
    install_handler(&mut context, Arc::clone(&state));
    let error = context
        .decode(&single_token_batch(1, 0))
        .expect_err("layer 1 demand failure must abort decode");
    assert!(
        error.to_string().contains("expert demand boundary"),
        "unexpected error: {error}"
    );
    assert!(
        error
            .to_string()
            .contains("injected demand failure at layer 1"),
        "unexpected error: {error}"
    );

    let locking = state.lock().unwrap();
    assert_eq!(locking.demands.len(), 1, "layer 0 demand succeeded");
    assert_eq!(locking.demands[0].layer, 0);
    assert_eq!(
        locking.releases.len(),
        1,
        "layer 0 MoE completed before layer 1"
    );
    assert_eq!(locking.releases[0].layer, 0);
    assert_eq!(locking.releases[0].outcome, ExpertWindowOutcome::Completed);
    assert_eq!(locking.releases[0].window_id, 100);
    drop(locking);

    let lifecycle = context.expert_lifecycle_state().unwrap();
    assert_eq!(lifecycle.active_windows, 0);
    assert_eq!(lifecycle.demand_windows, 2, "layer 0 ok + layer 1 failed");
    assert_eq!(lifecycle.completed_windows, 1);
    assert!(lifecycle.failed_windows >= 1);
    assert_eq!(lifecycle.cancelled_windows, 0);
    assert_eq!(lifecycle.aborted_executions, 1);
    assert_eq!(lifecycle.last_layer, Some(1));
    assert_eq!(lifecycle.last_status, forge_sys::expert::ERR_CALLBACK);

    // The failed ubatch positions are rolled back by native decode; clearing
    // the fault lets the same context retry and match a fresh baseline.
    state.lock().unwrap().fail_demand_layer = None;
    context
        .decode(&single_token_batch(1, 0))
        .expect("retry after clean abort");
    let retried = context.logits(0).unwrap().values().to_vec();
    assert_eq!(max_abs_diff(&baseline, &retried), 0.0);
    let lifecycle = context.expert_lifecycle_state().unwrap();
    assert_eq!(lifecycle.active_windows, 0);
    assert_eq!(lifecycle.completed_windows, 3);
    assert_eq!(lifecycle.aborted_executions, 1);
    assert!(context
        .expert_boundary_events()
        .iter()
        .any(|event| event.kind == ExpertBoundaryEventKind::Demand
            && event.layer == 1
            && !event.success));
}

#[test]
fn handler_panic_and_release_failure_are_reported_and_do_not_leak_windows() {
    let model = load_dsv4();
    let mut context = Context::open(&model, &context_options(false)).expect("context");
    let state = Arc::new(Mutex::new(RecordingState {
        panic_demand_layer: Some(0),
        ..RecordingState::default()
    }));
    install_handler(&mut context, Arc::clone(&state));
    let error = context
        .decode(&single_token_batch(1, 0))
        .expect_err("handler panic must fail decode");
    assert!(error.to_string().contains("panicked"), "{error}");
    let lifecycle = context.expert_lifecycle_state().unwrap();
    assert_eq!(lifecycle.active_windows, 0);
    assert_eq!(lifecycle.aborted_executions, 1);
    assert!(lifecycle.failed_windows >= 1);

    // Clear handler and verify the context still works without a handler.
    context
        .clear_expert_demand_handler()
        .expect("clear handler");
    assert!(context.expert_boundary_events().is_empty());
    context
        .decode(&single_token_batch(1, 0))
        .expect("decode without handler after failure");
    context.synchronize();

    // Release failure aborts the execution cleanly and leaves no active window.
    // Use a fresh context at position 0 so DSV4's partial-position rollback
    // limitation cannot mask the expert-boundary cleanup check.
    let mut release_context = Context::open(&model, &context_options(false)).expect("context");
    let state = Arc::new(Mutex::new(RecordingState {
        fail_release_layer: Some(0),
        ..RecordingState::default()
    }));
    install_handler(&mut release_context, Arc::clone(&state));
    let error = release_context
        .decode(&single_token_batch(2, 0))
        .expect_err("release failure must fail decode");
    assert!(
        error.to_string().contains("expert release handler failed"),
        "{error}"
    );
    let lifecycle = release_context.expert_lifecycle_state().unwrap();
    assert_eq!(lifecycle.active_windows, 0);
    assert!(lifecycle.failed_windows >= 1);
    assert_eq!(lifecycle.last_layer, Some(0));
    assert_eq!(lifecycle.aborted_executions, 1);

    state.lock().unwrap().fail_release_layer = None;
    release_context
        .clear_expert_demand_handler()
        .expect("clear failing handler");
    release_context
        .decode(&single_token_batch(2, 0))
        .expect("retry after release failure");
}
