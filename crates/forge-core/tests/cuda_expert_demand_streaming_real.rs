//! Real CUDA callback-scoped external-expert demand streaming validation.
//!
//! Requires the CUDA-enabled native build (patches 0009/0010 plus the expert
//! observer boundary), CUDA runtime libraries, a working NVIDIA driver and a
//! physical CUDA GPU. Ignored by default so CPU-only CI stays green. Run with:
//!
//!   FORGE_LLAMA_DIR=/var/tmp/forge-toolchain/native-r1211 \
//!   FORGE_LLAMA_BUILD_DIR=build-cuda \
//!   cargo test -p forge-core --test cuda_expert_demand_streaming_real --locked \
//!     -- --ignored --nocapture --test-threads=1

mod support;

use forge_core::model::set_log_quiet;
use forge_core::{
    BatchBuilder, Context, ContextOptions, DType, DeviceType, ExpertDemandRequest,
    ExpertFallbackObservation, ExpertReleaseRequest, ExpertTensorKind, ExpertWindowOutcome,
    GpuBackend, GpuBuffer, GpuDeviceId, GpuError, GpuExpertBufferDescriptor,
    GpuExpertDemandExecution, GpuExpertDemandHandler, GpuExpertUploadReport,
    GpuGgmlDeviceMappingState, GpuGgmlIntegrationStatus, GpuLayers, GpuMemoryAccess, GpuRuntime,
    Model, ModelLoadMode, ModelOptions, NativeStreamingPlacement, NativeStreamingResourceRef,
    SplitMode, CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION, EXPERT_FALLBACK_CONTRACT_VERSION,
};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::Path;
use std::rc::Rc;

fn mapped_cuda() -> (GpuRuntime, GpuDeviceId) {
    let runtime = GpuRuntime::new().expect("R12.0 GPU runtime");
    let integration = runtime.ggml_integration().expect("ggml integration");
    assert!(
        matches!(
            integration.status,
            GpuGgmlIntegrationStatus::NativeCudaAvailable { .. }
        ),
        "native ggml CUDA backend unavailable: {:?}",
        integration.status
    );
    let mapping = integration
        .mappings
        .iter()
        .find_map(|state| match state {
            GpuGgmlDeviceMappingState::Mapped(mapping) if mapping.backend == GpuBackend::Cuda => {
                Some(mapping)
            }
            _ => None,
        })
        .expect("mapped CUDA device");
    let initialized = runtime
        .initialize_device(mapping.gpu_device)
        .expect("initialize CUDA device");
    assert!(initialized.available);
    (runtime, mapping.gpu_device)
}

fn load_model(path: &Path, gpu: Option<forge_core::DeviceInfo>) -> Model {
    set_log_quiet(true);
    let mut options = ModelOptions::default().without_cpu_weight_repacking();
    options.load_mode = ModelLoadMode::MmapNoPrefetch;
    if let Some(gpu) = gpu {
        options.gpu_layers = GpuLayers::All;
        options.split_mode = SplitMode::None;
        options.devices = Some(vec![gpu]);
    } else {
        options.gpu_layers = GpuLayers::Cpu;
    }
    Model::load_with_options(path, &options).expect("model load")
}

fn context_options() -> ContextOptions {
    let mut options = ContextOptions::default();
    options.n_ctx = 64;
    options.n_batch = 16;
    options.n_ubatch = 16;
    options.n_seq_max = 1;
    options.n_threads = 1;
    options.n_threads_batch = 1;
    options
}

fn max_abs_diff(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

#[derive(Clone)]
struct TensorHostData {
    name: String,
    layer: u32,
    n_expert: u32,
    dtype: DType,
    shape: [usize; 2],
    slice_bytes: usize,
    slices: Vec<Vec<u8>>,
}

struct UploadedResource {
    id: u64,
    generation: u64,
    tensor_name: String,
    expert: u32,
    _slice_bytes: usize,
    replaced_probe: bool,
}

struct PendingWindow {
    resources: Vec<UploadedResource>,
    _owners: Vec<GpuBuffer>,
}

#[derive(Debug, Clone)]
struct ReleaseRecord {
    layer: u32,
    window: u64,
    outcome: ExpertWindowOutcome,
    total_consumptions: u64,
    copied_bytes: u64,
    resources: Vec<(u64, u32, String, u64, bool, bool)>, // id, expert, tensor, consume, bound, copied_zero
}

struct HandlerCore {
    tensors_by_layer: BTreeMap<u32, Vec<TensorHostData>>,
    next_resource: u64,
    next_window: u64,
    pending: BTreeMap<u64, PendingWindow>,
    releases: Vec<ReleaseRecord>,
    demand_requests: Vec<ExpertDemandRequest>,
    upload_reports: Vec<GpuExpertUploadReport>,
    stale_rejections: u64,
    resource_stale_rejections: u64,
    validation_probes: u64,
    validation_probe_done: bool,
    use_completion_release: bool,
    completion_releases: u64,
    register_calls: u64,
    bind_calls: u64,
    corrupt: bool,
    fail_after_bind_layer: Option<u32>,
    panic_after_bind_layer: Option<u32>,
    fail_on_release: bool,
    manual_cleanup: bool,
    replacement_probe_pending: bool,
    bind_expert_limit: Option<usize>,
    bind_tensor_limit: Option<usize>,
    query_fallback_in_release: bool,
    fallback_queries: Vec<ExpertFallbackObservation>,
    replacements_observed: Vec<(u64, u64, u32, bool, u64, u64)>, // bad_id, good_id, expert, bad_bound?, bad_consume, good_consume
}

struct CudaDemandHandler {
    core: Rc<RefCell<HandlerCore>>,
}

impl GpuExpertDemandHandler for CudaDemandHandler {
    fn on_expert_demand(
        &mut self,
        execution: &mut GpuExpertDemandExecution<'_>,
        request: &ExpertDemandRequest,
    ) -> Result<u64, String> {
        let mut core = self.core.borrow_mut();
        core.demand_requests.push(request.clone());
        let tensors = core
            .tensors_by_layer
            .get(&request.layer)
            .cloned()
            .unwrap_or_default();
        let corrupt = core.corrupt;
        let bind_tensor_limit = core.bind_tensor_limit.unwrap_or(tensors.len());
        let bind_expert_limit = core.bind_expert_limit;
        let mut resources = Vec::new();
        let mut owners = Vec::new();
        let mut first_tensor = true;
        for (tensor_index, tensor) in tensors.iter().enumerate() {
            if tensor_index >= bind_tensor_limit {
                first_tensor = false;
                continue;
            }
            let unique_count = bind_expert_limit
                .unwrap_or(request.unique_experts.len())
                .min(request.unique_experts.len());
            if unique_count == 0 {
                first_tensor = false;
                continue;
            }
            let bind_unique = &request.unique_experts[..unique_count];
            let mut refs = Vec::new();
            if first_tensor && core.replacement_probe_pending {
                // Bind a deliberately wrong external copy for expert 0, then
                // atomically replace the whole tensor group with the real
                // callback-uploaded resources. The replaced resource must have
                // zero native consumption and must be cleaned up automatically.
                let bad_expert = request.unique_experts[0];
                let bad_id = core.next_resource;
                core.next_resource += 1;
                let bad_owner = execution
                    .allocate_device_buffer(tensor.slice_bytes as u64)
                    .map_err(|error| format!("allocate probe buffer: {error}"))?;
                let bad_bytes = vec![0u8; tensor.slice_bytes];
                let bad_upload = execution
                    .upload_host_bytes(&bad_owner, 0, &bad_bytes)
                    .map_err(|error| format!("upload probe buffer: {error}"))?;
                assert_eq!(bad_upload.byte_length, tensor.slice_bytes as u64);
                let bad_view = bad_owner
                    .device_view(0, tensor.slice_bytes as u64, GpuMemoryAccess::ReadOnly)
                    .map_err(|error| format!("probe view: {error}"))?;
                execution
                    .register_expert_buffer(
                        bad_view,
                        GpuExpertBufferDescriptor::new(
                            bad_id,
                            1,
                            &tensor.name,
                            tensor.layer,
                            bad_expert,
                            tensor.n_expert,
                            tensor.dtype,
                            tensor.shape,
                        ),
                    )
                    .map_err(|error| format!("register probe buffer: {error}"))?;
                core.register_calls += 1;
                execution
                    .bind_expert_group(
                        &tensor.name,
                        &[NativeStreamingResourceRef::new(bad_id, 1)],
                        0,
                    )
                    .map_err(|error| format!("bind probe buffer: {error}"))?;
                core.bind_calls += 1;
                owners.push(bad_owner);
                resources.push(UploadedResource {
                    id: bad_id,
                    generation: 1,
                    tensor_name: tensor.name.clone(),
                    expert: bad_expert,
                    _slice_bytes: tensor.slice_bytes,
                    replaced_probe: true,
                });
                core.upload_reports.push(bad_upload);
            }
            for &expert in bind_unique {
                let bytes = &tensor.slices[expert as usize];
                let id = core.next_resource;
                core.next_resource += 1;
                let owner = execution
                    .allocate_device_buffer(tensor.slice_bytes as u64)
                    .map_err(|error| format!("allocate callback expert buffer: {error}"))?;
                if !core.validation_probe_done {
                    core.validation_probe_done = true;
                    match execution.upload_host_bytes(&owner, 0, &[]) {
                        Err(GpuError::InvalidArgument(_)) => {}
                        other => return Err(format!("empty upload was not rejected: {other:?}")),
                    }
                    match execution.upload_host_bytes(&owner, tensor.slice_bytes as u64, &[0u8; 4])
                    {
                        Err(GpuError::SizeMismatch(_)) => {}
                        other => {
                            return Err(format!("out-of-range upload was not rejected: {other:?}"))
                        }
                    }
                    core.validation_probes += 1;
                }
                let host_bytes: Vec<u8> = if corrupt {
                    let unit = 0.5f32.to_ne_bytes();
                    let mut pattern = Vec::with_capacity(tensor.slice_bytes);
                    while pattern.len() < tensor.slice_bytes {
                        pattern.extend_from_slice(&unit);
                    }
                    pattern.truncate(tensor.slice_bytes);
                    pattern
                } else {
                    bytes.clone()
                };
                let upload = execution
                    .upload_host_bytes(&owner, 0, &host_bytes)
                    .map_err(|error| format!("callback H2D upload: {error}"))?;
                assert_eq!(
                    upload.contract_version,
                    CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION
                );
                assert_eq!(upload.device, execution.device());
                assert_eq!(upload.offset, 0);
                assert_eq!(upload.byte_length, tensor.slice_bytes as u64);
                assert_eq!(upload.host_staging_bytes, tensor.slice_bytes as u64);
                core.upload_reports.push(upload);
                let view = owner
                    .device_view(0, tensor.slice_bytes as u64, GpuMemoryAccess::ReadOnly)
                    .map_err(|error| format!("callback expert view: {error}"))?;
                let observation = execution
                    .register_expert_buffer(
                        view,
                        GpuExpertBufferDescriptor::new(
                            id,
                            1,
                            &tensor.name,
                            tensor.layer,
                            expert,
                            tensor.n_expert,
                            tensor.dtype,
                            tensor.shape,
                        ),
                    )
                    .map_err(|error| format!("callback register_expert_buffer: {error}"))?;
                assert_eq!(
                    observation.placement,
                    NativeStreamingPlacement::ExternalDevice
                );
                assert_eq!(observation.copied_bytes, 0);
                assert!(observation.direct_pointer_binding_verified);
                core.register_calls += 1;
                owners.push(owner);
                resources.push(UploadedResource {
                    id,
                    generation: 1,
                    tensor_name: tensor.name.clone(),
                    expert,
                    _slice_bytes: tensor.slice_bytes,
                    replaced_probe: false,
                });
                refs.push(NativeStreamingResourceRef::new(id, 1));
                if first_tensor && refs.len() == 1 {
                    // Stale binding generation must refuse without changing
                    // the binding or native state.
                    match execution.bind_expert_group(
                        &tensor.name,
                        std::slice::from_ref(&refs[0]),
                        u64::MAX,
                    ) {
                        Err(GpuError::StaleGeneration(_)) => core.stale_rejections += 1,
                        other => {
                            return Err(format!(
                                "stale binding generation was not rejected: {other:?}"
                            ))
                        }
                    }
                    // Stale resource generation must refuse the same way.
                    let stale_resource = NativeStreamingResourceRef::new(
                        refs[0].resource_id,
                        refs[0].resource_generation + 1,
                    );
                    match execution.bind_expert_group(&tensor.name, &[stale_resource], 0) {
                        Err(GpuError::StaleGeneration(_)) => core.resource_stale_rejections += 1,
                        other => {
                            return Err(format!(
                                "stale resource generation was not rejected: {other:?}"
                            ))
                        }
                    }
                }
            }
            execution
                .bind_expert_group(&tensor.name, &refs, 0)
                .map_err(|error| format!("callback bind_expert_group {}: {error}", tensor.name))?;
            core.bind_calls += 1;
            if first_tensor {
                if core.replacement_probe_pending {
                    core.replacement_probe_pending = false;
                }
                if core.fail_after_bind_layer == Some(request.layer) {
                    return Err("injected callback demand failure after binding".to_string());
                }
                if core.panic_after_bind_layer == Some(request.layer) {
                    panic!("injected callback demand panic after binding");
                }
            }
            first_tensor = false;
        }
        let window = core.next_window;
        core.next_window += 1;
        core.pending.insert(
            window,
            PendingWindow {
                resources,
                _owners: owners,
            },
        );
        Ok(window)
    }

    fn on_expert_release(
        &mut self,
        execution: &mut GpuExpertDemandExecution<'_>,
        request: &ExpertReleaseRequest,
    ) -> Result<(), String> {
        let mut core = self.core.borrow_mut();
        let pending = core
            .pending
            .remove(&request.window_id)
            .ok_or_else(|| format!("unknown callback window {}", request.window_id))?;
        let observations = execution
            .resources()
            .map_err(|error| format!("callback release resources: {error}"))?;
        if core.query_fallback_in_release {
            let fallback = execution
                .fallback_observation()
                .map_err(|error| format!("callback fallback_observation: {error}"))?;
            core.fallback_queries.push(fallback);
        }
        let mut total_consumptions = 0u64;
        let mut copied_bytes = 0u64;
        let mut summary = Vec::new();
        for resource in &pending.resources {
            let observation = observations
                .iter()
                .find(|item| {
                    item.resource_id == resource.id
                        && item.resource_generation == resource.generation
                })
                .ok_or_else(|| {
                    format!(
                        "callback resource {}/{} missing during release",
                        resource.id, resource.generation
                    )
                })?;
            assert_eq!(
                observation.tensor_name.as_deref(),
                Some(resource.tensor_name.as_str())
            );
            assert_eq!(observation.expert, Some(resource.expert));
            assert_eq!(observation.copied_bytes, 0);
            assert_eq!(
                observation.placement,
                NativeStreamingPlacement::ExternalDevice
            );
            if !resource.replaced_probe && request.outcome == ExpertWindowOutcome::Completed {
                assert!(
                    observation.consume_count > 0,
                    "callback resource {} ({} expert {}) was not consumed natively",
                    resource.id,
                    resource.tensor_name,
                    resource.expert
                );
            }
            if resource.replaced_probe {
                assert_eq!(
                    observation.consume_count, 0,
                    "replaced probe resource {} was unexpectedly consumed",
                    resource.id
                );
                if let Some(good) = pending.resources.iter().find(|candidate| {
                    !candidate.replaced_probe
                        && candidate.tensor_name == resource.tensor_name
                        && candidate.expert == resource.expert
                }) {
                    let good_obs = observations
                        .iter()
                        .find(|item| item.resource_id == good.id)
                        .expect("good replacement observation");
                    core.replacements_observed.push((
                        resource.id,
                        good.id,
                        resource.expert,
                        observation.bound,
                        observation.consume_count,
                        good_obs.consume_count,
                    ));
                }
            }
            total_consumptions += observation.consume_count;
            copied_bytes += observation.copied_bytes;
            summary.push((
                resource.id,
                resource.expert,
                resource.tensor_name.clone(),
                observation.consume_count,
                observation.bound,
                observation.copied_bytes == 0,
            ));
            if core.manual_cleanup {
                if observation.bound {
                    execution
                        .unbind_expert_buffer(resource.id, resource.generation, 0)
                        .map_err(|error| {
                            format!("manual callback unbind {}: {error}", resource.id)
                        })?;
                }
                if core.use_completion_release {
                    let (outcome, completion) = execution
                        .release_expert_buffer_with_completion(resource.id, resource.generation)
                        .map_err(|error| {
                            format!(
                                "manual callback release_with_completion {}: {error}",
                                resource.id
                            )
                        })?;
                    assert!(
                        !outcome.deferred,
                        "manual completion release should not defer"
                    );
                    assert!(
                        completion.is_destroyed(),
                        "completion handle should observe destroyed payload for {}",
                        resource.id
                    );
                    core.completion_releases += 1;
                } else {
                    execution
                        .release_expert_buffer(resource.id, resource.generation)
                        .map_err(|error| {
                            format!("manual callback release {}: {error}", resource.id)
                        })?;
                }
            }
        }
        core.releases.push(ReleaseRecord {
            layer: request.layer,
            window: request.window_id,
            outcome: request.outcome,
            total_consumptions,
            copied_bytes,
            resources: summary,
        });
        if core.fail_on_release {
            return Err("injected callback release failure".to_string());
        }
        Ok(())
    }
}

fn build_handler_core(model: &Model) -> HandlerCore {
    let mut tensors_by_layer: BTreeMap<u32, Vec<TensorHostData>> = BTreeMap::new();
    for tensor in model.expert_tensors().expect("expert tensors") {
        if tensor.kind != ExpertTensorKind::Routed {
            continue;
        }
        let layer = tensor.layer.expect("routed tensor layer");
        let dtype = DType::from_ggml(tensor.tensor_type).expect("dtype");
        assert_eq!(dtype, DType::F32, "this proof is F32-only");
        let shape = [tensor.ne[0] as usize, tensor.ne[1] as usize];
        let slice_bytes = tensor.slice_bytes as usize;
        assert_eq!(slice_bytes, shape[0] * shape[1] * 4);
        let mut full_bytes = vec![0u8; tensor.tensor_bytes as usize];
        model
            .read_tensor_bytes(&tensor.name, 0, &mut full_bytes)
            .expect("read model routed expert tensor");
        let mut slices = Vec::with_capacity(tensor.n_expert as usize);
        for expert in 0..tensor.n_expert as usize {
            let start = expert * slice_bytes;
            slices.push(full_bytes[start..start + slice_bytes].to_vec());
        }
        tensors_by_layer
            .entry(layer)
            .or_default()
            .push(TensorHostData {
                name: tensor.name,
                layer,
                n_expert: tensor.n_expert,
                dtype,
                shape,
                slice_bytes,
                slices,
            });
    }
    assert_eq!(
        tensors_by_layer.len(),
        2,
        "tiny-qwen2moe has two MoE layers"
    );
    for tensors in tensors_by_layer.values() {
        assert_eq!(tensors.len(), 3, "each MoE layer has three routed tensors");
    }
    HandlerCore {
        tensors_by_layer,
        next_resource: 10_000,
        next_window: 1,
        pending: BTreeMap::new(),
        releases: Vec::new(),
        demand_requests: Vec::new(),
        upload_reports: Vec::new(),
        stale_rejections: 0,
        resource_stale_rejections: 0,
        validation_probes: 0,
        validation_probe_done: false,
        use_completion_release: false,
        completion_releases: 0,
        register_calls: 0,
        bind_calls: 0,
        corrupt: false,
        fail_after_bind_layer: None,
        panic_after_bind_layer: None,
        fail_on_release: false,
        manual_cleanup: false,
        replacement_probe_pending: false,
        bind_expert_limit: None,
        bind_tensor_limit: None,
        query_fallback_in_release: false,
        fallback_queries: Vec::new(),
        replacements_observed: Vec::new(),
    }
}

fn install_handler(context: &mut Context, model: &Model) -> Rc<RefCell<HandlerCore>> {
    let core = Rc::new(RefCell::new(build_handler_core(model)));
    context
        .set_gpu_expert_demand_handler(Box::new(CudaDemandHandler {
            core: Rc::clone(&core),
        }))
        .expect("install callback-scoped CUDA demand handler");
    core
}

fn decode_at(context: &mut Context, vocab: u32, tokens: &[u32], start_position: u32) -> Vec<f32> {
    let mut builder = BatchBuilder::new(vocab);
    for (index, token) in tokens.iter().enumerate() {
        builder
            .push(
                *token,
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

fn assert_zero_callback_residue(context: &Context, expected_destroyed: u64) {
    let state = context
        .gpu_expert_state()
        .expect("GPU expert state after callback decode");
    assert_eq!(state.live_resources, 0, "CPU/Rust live resources leaked");
    assert_eq!(state.bound_resources, 0, "native binding leaked");
    assert_eq!(state.copied_bytes, 0, "native path must stay zero-copy");
    assert_eq!(
        state.destroyed_resources, expected_destroyed,
        "callback resource destruction count mismatch"
    );
    let resources = context
        .gpu_expert_resources()
        .expect("GPU expert resources after callback decode");
    assert!(
        resources.is_empty(),
        "registered resources remained: {resources:?}"
    );
    let streaming = context.streaming_state().expect("native streaming state");
    assert_eq!(streaming.active_windows, 0);
    assert_eq!(streaming.registered_expert_resources, 0);
    assert_eq!(streaming.bound_expert_resources, 0);
}

fn try_decode_at(
    context: &mut Context,
    vocab: u32,
    tokens: &[u32],
    start_position: u32,
) -> Result<Vec<f32>, forge_core::Error> {
    let mut builder = BatchBuilder::new(vocab);
    for (index, token) in tokens.iter().enumerate() {
        builder
            .push(
                *token,
                start_position + index as u32,
                index + 1 == tokens.len(),
            )
            .expect("push token");
    }
    context.decode(&builder.build().expect("batch"))?;
    Ok(context
        .logits((tokens.len() - 1) as u32)
        .expect("logits")
        .values()
        .to_vec())
}

#[test]
#[ignore = "requires R12.3 CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_callback_scoped_failure_panic_release_and_sole_context_safety() {
    let path = support::fixture_path("FORGE_TEST_MODEL_QWEN2MOE", support::TINY_QWEN2MOE);
    let gpu = forge_core::enumerate_devices()
        .into_iter()
        .find(|device| matches!(device.device_type, DeviceType::Gpu | DeviceType::Igpu))
        .expect("CUDA GPU device");
    let gpu_model = load_model(&path, Some(gpu));
    let vocab = gpu_model.vocab_size().unwrap();
    let token = [1u32];
    let mut baseline_context =
        Context::open(&gpu_model, &context_options()).expect("baseline GPU context");
    let baseline = try_decode_at(&mut baseline_context, vocab, &token, 0).expect("baseline");
    drop(baseline_context);

    let (runtime, device) = mapped_cuda();

    // 1. Demand failure after registering and binding a partial tensor group:
    // rollback must remove resources and the same context must be retryable.
    let mut failing = Context::open(&gpu_model, &context_options()).expect("failing context");
    failing
        .gpu_expert_streaming_open(&runtime, device)
        .expect("open failing store");
    let failing_core = install_handler(&mut failing, &gpu_model);
    failing_core.borrow_mut().fail_after_bind_layer = Some(0);
    let error = try_decode_at(&mut failing, vocab, &token, 0)
        .expect_err("injected demand failure must abort decode");
    let message = format!("{error:?}");
    assert!(
        message.contains("injected callback demand failure after binding"),
        "missing callback error detail: {message}"
    );
    assert!(failing_core.borrow().register_calls > 0);
    assert!(failing_core.borrow().bind_calls > 0);
    assert!(failing_core.borrow().releases.is_empty());
    let failed_registers = failing_core.borrow().register_calls;
    assert_zero_callback_residue(&failing, failed_registers);
    assert_eq!(failing.gpu_expert_state().unwrap().total_consumptions, 0);
    failing_core.borrow_mut().fail_after_bind_layer = None;
    let retry = try_decode_at(&mut failing, vocab, &token, 0).expect("retry after demand failure");
    failing.synchronize();
    assert!(max_abs_diff(&retry, &baseline) <= 1e-4);
    let retry_registers = failing_core.borrow().register_calls;
    assert!(retry_registers > failed_registers);
    assert_zero_callback_residue(&failing, retry_registers);
    failing.clear_gpu_expert_demand_handler().unwrap();
    drop(failing);

    // 2. Panic inside the callback is caught at the FFI seam, rolls back
    // partial resources, and leaves the context retryable.
    let mut panicking = Context::open(&gpu_model, &context_options()).expect("panic context");
    panicking
        .gpu_expert_streaming_open(&runtime, device)
        .expect("open panic store");
    let panic_core = install_handler(&mut panicking, &gpu_model);
    panic_core.borrow_mut().panic_after_bind_layer = Some(0);
    let error = try_decode_at(&mut panicking, vocab, &token, 0)
        .expect_err("injected callback panic must abort decode");
    let message = format!("{error:?}");
    assert!(
        message.contains("injected callback demand panic after binding"),
        "missing callback panic detail: {message}"
    );
    let panic_registers = panic_core.borrow().register_calls;
    assert!(panic_registers > 0);
    assert_zero_callback_residue(&panicking, panic_registers);
    panic_core.borrow_mut().panic_after_bind_layer = None;
    let retry = try_decode_at(&mut panicking, vocab, &token, 0).expect("retry after panic");
    panicking.synchronize();
    assert!(max_abs_diff(&retry, &baseline) <= 1e-4);
    let panic_retry_registers = panic_core.borrow().register_calls;
    assert_zero_callback_residue(&panicking, panic_retry_registers);
    panicking.clear_gpu_expert_demand_handler().unwrap();
    drop(panicking);

    // 3. Release callback failure still retires every callback-created
    // resource and does not leave a native binding behind.
    let mut release_fail =
        Context::open(&gpu_model, &context_options()).expect("release-fail context");
    release_fail
        .gpu_expert_streaming_open(&runtime, device)
        .expect("open release-fail store");
    let release_core = install_handler(&mut release_fail, &gpu_model);
    release_core.borrow_mut().fail_on_release = true;
    let error = try_decode_at(&mut release_fail, vocab, &token, 0)
        .expect_err("injected release failure must abort decode");
    let message = format!("{error:?}");
    assert!(
        message.contains("injected callback release failure"),
        "missing release failure detail: {message}"
    );
    assert_eq!(release_core.borrow().releases.len(), 1);
    let release_registers = release_core.borrow().register_calls;
    assert_zero_callback_residue(&release_fail, release_registers);
    release_core.borrow_mut().fail_on_release = false;
    let retry =
        try_decode_at(&mut release_fail, vocab, &token, 0).expect("retry after release failure");
    release_fail.synchronize();
    assert!(max_abs_diff(&retry, &baseline) <= 1e-4);
    let release_retry_registers = release_core.borrow().register_calls;
    assert_zero_callback_residue(&release_fail, release_retry_registers);
    release_fail.clear_gpu_expert_demand_handler().unwrap();
    drop(release_fail);

    // 4. A second live context on the same model violates the sole-active /
    // sole-inflight rule: callback mutations must be rejected with Busy and
    // roll back cleanly; after dropping the second context the same callback
    // context succeeds.
    let mut exclusive = Context::open(&gpu_model, &context_options()).expect("exclusive context");
    exclusive
        .gpu_expert_streaming_open(&runtime, device)
        .expect("open exclusive store");
    let exclusive_core = install_handler(&mut exclusive, &gpu_model);
    let blocker = Context::open(&gpu_model, &context_options()).expect("blocker context");
    let error = try_decode_at(&mut exclusive, vocab, &token, 0)
        .expect_err("callback mutation with a second active context must fail");
    let message = format!("{error:?}");
    assert!(
        message.contains("busy") || message.contains("Busy"),
        "expected sole-context Busy rejection: {message}"
    );
    assert_eq!(exclusive_core.borrow().register_calls, 0);
    assert_zero_callback_residue(&exclusive, 0);
    drop(blocker);
    let retry = try_decode_at(&mut exclusive, vocab, &token, 0)
        .expect("sole-context callback decode after blocker drop");
    exclusive.synchronize();
    assert!(max_abs_diff(&retry, &baseline) <= 1e-4);
    let exclusive_registers = exclusive_core.borrow().register_calls;
    assert!(exclusive_registers > 0);
    assert_zero_callback_residue(&exclusive, exclusive_registers);
    exclusive.clear_gpu_expert_demand_handler().unwrap();
    drop(exclusive);

    drop(gpu_model);
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime
        .shutdown()
        .expect("runtime shutdown after failure/rollback proof");
    println!(
        "cuda callback failure/rollback proof OK: failure={failed_registers} panic={panic_registers} release={release_registers} exclusive={exclusive_registers}"
    );
}

#[test]
#[ignore = "requires R12.3 CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_callback_scoped_demand_upload_bind_consume_and_parity() {
    let path = support::fixture_path("FORGE_TEST_MODEL_QWEN2MOE", support::TINY_QWEN2MOE);
    let gpu = forge_core::enumerate_devices()
        .into_iter()
        .find(|device| matches!(device.device_type, DeviceType::Gpu | DeviceType::Igpu))
        .expect("CUDA GPU device");
    let tokens = [1u32, 2u32];
    let next_tokens = [3u32];

    let cpu_model = load_model(&path, None);
    let mut cpu_context = Context::open(&cpu_model, &context_options()).expect("CPU context");
    let cpu_logits = decode_at(
        &mut cpu_context,
        cpu_model.vocab_size().unwrap(),
        &tokens,
        0,
    );
    let cpu_next = decode_at(
        &mut cpu_context,
        cpu_model.vocab_size().unwrap(),
        &next_tokens,
        2,
    );

    let gpu_model = load_model(&path, Some(gpu));
    assert!(gpu_model.effective_gpu_layers().unwrap() > 0);
    let vocab = gpu_model.vocab_size().unwrap();
    let mut normal_context =
        Context::open(&gpu_model, &context_options()).expect("normal GPU context");
    let normal_logits = decode_at(&mut normal_context, vocab, &tokens, 0);
    let normal_next = decode_at(&mut normal_context, vocab, &next_tokens, 2);
    drop(normal_context);

    let (runtime, device) = mapped_cuda();
    let mut context = Context::open(&gpu_model, &context_options()).expect("streaming context");
    context
        .gpu_expert_streaming_open(&runtime, device)
        .expect("open model GPU expert store");
    let core = install_handler(&mut context, &gpu_model);
    core.borrow_mut().replacement_probe_pending = true;

    let logits = decode_at(&mut context, vocab, &tokens, 0);
    context.synchronize();
    let diff_gpu = max_abs_diff(&logits, &normal_logits);
    let diff_cpu = max_abs_diff(&logits, &cpu_logits);
    assert!(
        diff_gpu <= 1e-4,
        "callback logits differ from GPU baseline: {diff_gpu}"
    );
    assert!(
        diff_cpu <= 1e-3,
        "callback logits differ from CPU baseline: {diff_cpu}"
    );

    let next_logits = decode_at(&mut context, vocab, &next_tokens, 2);
    context.synchronize();
    let next_diff_gpu = max_abs_diff(&next_logits, &normal_next);
    let next_diff_cpu = max_abs_diff(&next_logits, &cpu_next);
    assert!(
        next_diff_gpu <= 1e-4,
        "decoded next logits differ from GPU: {next_diff_gpu}"
    );
    assert!(
        next_diff_cpu <= 1e-3,
        "decoded next logits differ from CPU: {next_diff_cpu}"
    );

    let core_ref = core.borrow();
    assert_eq!(
        core_ref.demand_requests.len(),
        4,
        "two layers x two decodes"
    );
    assert_eq!(core_ref.releases.len(), 4);
    assert_eq!(
        core_ref
            .releases
            .iter()
            .map(|release| release.layer)
            .collect::<Vec<_>>(),
        vec![0, 1, 0, 1]
    );
    let mut window_ids: Vec<u64> = core_ref
        .releases
        .iter()
        .map(|release| release.window)
        .collect();
    window_ids.sort_unstable();
    window_ids.dedup();
    assert_eq!(window_ids.len(), 4);
    assert_eq!(core_ref.stale_rejections, 4);
    assert_eq!(core_ref.resource_stale_rejections, 4);
    assert_eq!(core_ref.validation_probes, 1);
    assert!(!core_ref.upload_reports.is_empty());
    assert!(core_ref.upload_reports.iter().all(|report| {
        report.contract_version == CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION
            && report.device == device
            && report.offset == 0
            && report.byte_length > 0
            && report.host_staging_bytes == report.byte_length
    }));
    assert!(core_ref
        .demand_requests
        .iter()
        .all(|request| request.n_tokens == 2 || request.n_tokens == 1));
    assert!(core_ref
        .demand_requests
        .iter()
        .all(|request| !request.unique_experts.is_empty()
            && request.selected_experts.len()
                == (request.n_tokens * request.n_expert_used) as usize));
    assert_eq!(
        core_ref
            .demand_requests
            .iter()
            .map(|request| request.layer)
            .collect::<Vec<_>>(),
        vec![0, 1, 0, 1]
    );
    let first_generation = core_ref.demand_requests[0].execution_generation;
    assert!(first_generation > 0);
    assert!(core_ref
        .demand_requests
        .iter()
        .all(|request| request.execution_generation >= first_generation));

    let mut release_consumptions = 0u64;
    for release in &core_ref.releases {
        assert_eq!(release.outcome, ExpertWindowOutcome::Completed);
        assert_eq!(release.copied_bytes, 0);
        assert!(!release.resources.is_empty());
        assert!(release.resources.len() >= 3);
        assert!(release
            .resources
            .iter()
            .all(|(_, _, _, _, _, copied_zero)| *copied_zero));
        let good: Vec<_> = release
            .resources
            .iter()
            .filter(|(id, _, _, consume, _, _)| {
                !core_ref
                    .replacements_observed
                    .iter()
                    .any(|(bad_id, _, _, _, _, _)| bad_id == id)
                    && *consume > 0
            })
            .collect();
        assert!(!good.is_empty());
        for item in &release.resources {
            let is_probe = core_ref
                .replacements_observed
                .iter()
                .any(|(bad_id, _, _, _, _, _)| bad_id == &item.0);
            if is_probe {
                assert_eq!(item.3, 0, "replaced probe must not be consumed");
            } else {
                assert!(
                    item.3 > 0,
                    "bound external resource {} not consumed: {:?}",
                    item.0,
                    item
                );
            }
        }
        release_consumptions += release.total_consumptions;
    }
    assert_eq!(
        core_ref.replacements_observed.len(),
        1,
        "one probe during first callback window"
    );
    for (bad_id, good_id, expert, bad_bound, bad_consume, good_consume) in
        &core_ref.replacements_observed
    {
        assert!(!*bad_bound, "replaced probe {bad_id} remained bound");
        assert_eq!(*bad_consume, 0);
        assert!(
            *good_consume > 0,
            "replacement {good_id} expert {expert} not consumed"
        );
    }
    let registered = core_ref.register_calls;
    drop(core_ref);

    let state = context.gpu_expert_state().expect("GPU expert state");
    assert_eq!(state.total_consumptions, release_consumptions);
    assert_zero_callback_residue(&context, registered);

    // Full callback binding covers every selected routed slot: no selected
    // slot executed through model storage, so the native fallback counter
    // must remain zero while external consumption is non-zero.
    let fallback = context
        .expert_fallback_observation()
        .expect("full-binding fallback observation");
    assert_eq!(fallback.contract_version, EXPERT_FALLBACK_CONTRACT_VERSION);
    assert_eq!(fallback.total_routed_tensors, 6);
    assert_eq!(fallback.tracked_tensors, 6);
    assert_eq!(fallback.total_experts, 24);
    assert_eq!(fallback.bound_experts, 0);
    assert_eq!(fallback.fallback_consumptions, 0);
    assert_eq!(fallback.fallback_bytes, 0);
    assert_eq!(fallback.tensors.len(), 6);
    for tensor in &fallback.tensors {
        assert_eq!(tensor.total_experts, 4);
        assert_eq!(tensor.bound_experts, 0);
        assert_eq!(tensor.fallback_consumptions, 0);
        assert_eq!(tensor.fallback_bytes, 0);
        assert!(tensor.slice_bytes > 0);
    }

    // Corrupt callback-uploaded external data only for layer 0: logits must
    // change, proving native CUDA MUL_MAT_ID consumed the callback payload.
    context
        .clear_gpu_expert_demand_handler()
        .expect("clear handler");
    drop(context);
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);

    let mut corrupted = Context::open(&gpu_model, &context_options()).expect("corrupt context");
    corrupted
        .gpu_expert_streaming_open(&runtime, device)
        .expect("open corrupt store");
    let corrupt_core = install_handler(&mut corrupted, &gpu_model);
    corrupt_core.borrow_mut().corrupt = true;
    let corrupt_logits = decode_at(&mut corrupted, vocab, &tokens, 0);
    corrupted.synchronize();
    let corrupt_diff = max_abs_diff(&corrupt_logits, &normal_logits);
    assert!(
        corrupt_diff > 1e-2,
        "mutated callback expert did not change logits: {corrupt_diff}"
    );
    let corrupt_ref = corrupt_core.borrow();
    assert_eq!(corrupt_ref.releases.len(), 2);
    assert!(corrupt_ref.releases.iter().all(|release| {
        release.outcome == ExpertWindowOutcome::Completed
            && release.total_consumptions > 0
            && release.copied_bytes == 0
    }));
    let corrupt_registered = corrupt_ref.register_calls;
    drop(corrupt_ref);
    let corrupt_state = corrupted.gpu_expert_state().unwrap();
    assert!(corrupt_state.total_consumptions > 0);
    assert_zero_callback_residue(&corrupted, corrupt_registered);
    corrupted.clear_gpu_expert_demand_handler().unwrap();
    drop(corrupted);

    // Explicit callback release path (unbind + release inside release handler).
    let mut manual = Context::open(&gpu_model, &context_options()).expect("manual context");
    manual
        .gpu_expert_streaming_open(&runtime, device)
        .expect("open manual store");
    let manual_core = install_handler(&mut manual, &gpu_model);
    manual_core.borrow_mut().manual_cleanup = true;
    manual_core.borrow_mut().use_completion_release = true;
    let manual_logits = decode_at(&mut manual, vocab, &tokens, 0);
    manual.synchronize();
    assert!(max_abs_diff(&manual_logits, &normal_logits) <= 1e-4);
    let manual_registers = manual_core.borrow().register_calls;
    assert_eq!(
        manual_core.borrow().completion_releases,
        manual_registers,
        "every callback resource must release through exact completion"
    );
    let manual_state = manual.gpu_expert_state().unwrap();
    assert_eq!(
        manual_state.total_consumptions,
        manual_core
            .borrow()
            .releases
            .iter()
            .map(|release| release.total_consumptions)
            .sum::<u64>()
    );
    assert_zero_callback_residue(&manual, manual_registers);
    manual.clear_gpu_expert_demand_handler().unwrap();
    assert_eq!(manual_state.copied_bytes, 0);
    drop(manual);
    drop(gpu_model);
    drop(cpu_context);
    drop(runtime);
    println!(
        "cuda callback demand proof OK: windows=4 diff_gpu={diff_gpu} diff_cpu={diff_cpu} next_diff_gpu={next_diff_gpu} next_diff_cpu={next_diff_cpu} corrupted_diff={corrupt_diff} releases_consumed={release_consumptions} registered={registered}"
    );
}

fn expected_tensor_fallbacks(
    core: &HandlerCore,
    requests: &[ExpertDemandRequest],
    tensor_limit: usize,
    expert_limit: usize,
) -> BTreeMap<String, u64> {
    let mut expected: BTreeMap<String, u64> = BTreeMap::new();
    for request in requests {
        let tensors = core
            .tensors_by_layer
            .get(&request.layer)
            .expect("layer tensors");
        let unique = request.unique_experts.len();
        for (index, tensor) in tensors.iter().enumerate() {
            let bound = if index < tensor_limit {
                expert_limit.min(unique)
            } else {
                0
            };
            *expected.entry(tensor.name.clone()).or_default() += (unique - bound) as u64;
        }
    }
    expected
}

fn verify_fallback_observation(
    observation: &ExpertFallbackObservation,
    expected: &BTreeMap<String, u64>,
    core: &HandlerCore,
) {
    assert_eq!(
        observation.contract_version,
        EXPERT_FALLBACK_CONTRACT_VERSION
    );
    assert_eq!(observation.total_routed_tensors, 6);
    assert_eq!(observation.tracked_tensors, 6);
    assert_eq!(observation.total_experts, 24);
    assert_eq!(observation.bound_experts, 0);
    assert_eq!(observation.tensors.len(), 6);
    let mut total_fallback = 0u64;
    let mut total_bytes = 0u64;
    for tensor in &observation.tensors {
        let want = *expected
            .get(&tensor.tensor_name)
            .unwrap_or_else(|| panic!("unexpected fallback tensor {}", tensor.tensor_name));
        let core_tensor = core
            .tensors_by_layer
            .get(&tensor.layer)
            .and_then(|tensors| tensors.iter().find(|item| item.name == tensor.tensor_name))
            .expect("tensor metadata");
        assert_eq!(tensor.total_experts, 4);
        assert_eq!(tensor.bound_experts, 0, "cleanup must leave no bound slot");
        assert_eq!(tensor.slice_bytes, core_tensor.slice_bytes as u64);
        assert_eq!(
            tensor.fallback_consumptions, want,
            "fallback mismatch for {}",
            tensor.tensor_name
        );
        assert_eq!(tensor.fallback_bytes, want * tensor.slice_bytes);
        total_fallback += want;
        total_bytes += want * tensor.slice_bytes;
    }
    assert_eq!(observation.fallback_consumptions, total_fallback);
    assert_eq!(observation.fallback_bytes, total_bytes);
}

#[test]
#[ignore = "requires R12.3 CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_callback_scoped_partial_fallback_counters() {
    let path = support::fixture_path("FORGE_TEST_MODEL_QWEN2MOE", support::TINY_QWEN2MOE);
    let gpu = forge_core::enumerate_devices()
        .into_iter()
        .find(|device| matches!(device.device_type, DeviceType::Gpu | DeviceType::Igpu))
        .expect("CUDA GPU device");
    let gpu_model = load_model(&path, Some(gpu));
    let vocab = gpu_model.vocab_size().unwrap();
    let tokens = [1u32, 2u32, 3u32, 4u32];
    let next_tokens = [5u32];

    // Normal GPU baseline before fallback tables exist for this model.
    let mut normal = Context::open(&gpu_model, &context_options()).expect("normal GPU context");
    let normal_logits = decode_at(&mut normal, vocab, &tokens, 0);
    let normal_next = decode_at(&mut normal, vocab, &next_tokens, 4);
    drop(normal);

    let (runtime, device) = mapped_cuda();
    let mut context = Context::open(&gpu_model, &context_options()).expect("partial context");
    context
        .gpu_expert_streaming_open(&runtime, device)
        .expect("open partial store");
    let core = install_handler(&mut context, &gpu_model);
    {
        let mut state = core.borrow_mut();
        state.bind_expert_limit = Some(1);
        state.bind_tensor_limit = Some(1);
        state.query_fallback_in_release = true;
    }

    // First decode: bind one selected expert for one of the three routed
    // tensors per layer. The other tensors and the remaining selected experts
    // must execute from model storage and be counted only in fallback.
    let logits = decode_at(&mut context, vocab, &tokens, 0);
    context.synchronize();
    assert!(max_abs_diff(&logits, &normal_logits) <= 1e-4);
    let first_requests: Vec<ExpertDemandRequest> = core
        .borrow()
        .demand_requests
        .iter()
        .take(2)
        .cloned()
        .collect();
    assert_eq!(first_requests.len(), 2);
    assert_eq!(first_requests[0].layer, 0);
    assert_eq!(first_requests[1].layer, 1);
    let expected_first = {
        let core_ref = core.borrow();
        expected_tensor_fallbacks(&core_ref, &first_requests, 1, 1)
    };
    let first_observation = context
        .expert_fallback_observation()
        .expect("partial fallback observation");
    {
        let core_ref = core.borrow();
        verify_fallback_observation(&first_observation, &expected_first, &core_ref);
        let external_consumptions: u64 = core_ref
            .releases
            .iter()
            .map(|release| release.total_consumptions)
            .sum();
        assert_eq!(external_consumptions, 2, "one bound slice per layer");
        assert_eq!(core_ref.releases.len(), 2);
        assert_eq!(core_ref.fallback_queries.len(), 2);
        assert_eq!(
            core_ref.fallback_queries[1].fallback_consumptions,
            first_observation.fallback_consumptions
        );
        let layer0_expected: u64 = {
            let layer0_request = &first_requests[0];
            let unique = layer0_request.unique_experts.len() as u64;
            (unique - 1) + unique + unique
        };
        assert_eq!(
            core_ref.fallback_queries[0].fallback_consumptions,
            layer0_expected
        );
    }
    let first_state = context.gpu_expert_state().unwrap();
    assert_eq!(first_state.total_consumptions, 2);
    assert!(first_observation.fallback_consumptions > 0);
    assert!(first_observation.fallback_bytes > 0);

    // Second decode: bind nothing at all. Every selected routed slot must now
    // fall back and increment only fallback counters; external consumption
    // must not change.
    {
        let mut state = core.borrow_mut();
        state.bind_expert_limit = Some(0);
        state.bind_tensor_limit = None;
    }
    let next_logits = decode_at(&mut context, vocab, &next_tokens, 4);
    context.synchronize();
    assert!(max_abs_diff(&next_logits, &normal_next) <= 1e-4);
    let all_requests: Vec<ExpertDemandRequest> = core.borrow().demand_requests.clone();
    assert_eq!(all_requests.len(), 4);
    let second_requests = &all_requests[2..];
    let expected_second = {
        let core_ref = core.borrow();
        expected_tensor_fallbacks(&core_ref, second_requests, 3, 0)
    };
    let mut cumulative = expected_first.clone();
    for (name, count) in expected_second {
        *cumulative.entry(name).or_default() += count;
    }
    let second_observation = context
        .expert_fallback_observation()
        .expect("cumulative fallback observation");
    {
        let core_ref = core.borrow();
        verify_fallback_observation(&second_observation, &cumulative, &core_ref);
        assert_eq!(core_ref.releases.len(), 4);
        assert!(core_ref.releases[2].resources.is_empty());
        assert!(core_ref.releases[3].resources.is_empty());
        assert_eq!(core_ref.fallback_queries.len(), 4);
        assert_eq!(
            core_ref.fallback_queries[3].fallback_consumptions,
            second_observation.fallback_consumptions
        );
        assert_eq!(core_ref.register_calls, 2, "no resources in second decode");
    }
    assert!(second_observation.fallback_consumptions > first_observation.fallback_consumptions);
    let second_state = context.gpu_expert_state().unwrap();
    assert_eq!(
        second_state.total_consumptions,
        first_state.total_consumptions
    );
    assert_eq!(second_state.live_resources, 0);
    assert_eq!(second_state.bound_resources, 0);
    assert_eq!(second_state.copied_bytes, 0);
    context.clear_gpu_expert_demand_handler().unwrap();
    drop(context);
    drop(gpu_model);
    drop(runtime);
    println!(
        "cuda callback fallback counters OK: first_fallback={} first_bytes={} second_fallback={} external_consumptions={}",
        first_observation.fallback_consumptions,
        first_observation.fallback_bytes,
        second_observation.fallback_consumptions,
        second_state.total_consumptions,
    );
}

struct UnbindRollbackProbe {
    resource_id: u64,
    observed_error: Rc<RefCell<Option<String>>>,
}

impl GpuExpertDemandHandler for UnbindRollbackProbe {
    fn on_expert_demand(
        &mut self,
        execution: &mut GpuExpertDemandExecution<'_>,
        _request: &ExpertDemandRequest,
    ) -> Result<u64, String> {
        let result = execution.unbind_expert_buffer(self.resource_id, 1, 0);
        *self.observed_error.borrow_mut() = Some(match result {
            Ok(outcome) => format!("unexpected unbind success: {outcome:?}"),
            Err(error) => format!("{error:?}"),
        });
        Err("injected unbind rollback probe".to_string())
    }

    fn on_expert_release(
        &mut self,
        _execution: &mut GpuExpertDemandExecution<'_>,
        _request: &ExpertReleaseRequest,
    ) -> Result<(), String> {
        Ok(())
    }
}

#[test]
#[ignore = "requires R12.3 CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_callback_rollback_preserves_preexisting_full_group() {
    let path = support::fixture_path("FORGE_TEST_MODEL_QWEN2MOE", support::TINY_QWEN2MOE);
    let gpu = forge_core::enumerate_devices()
        .into_iter()
        .find(|device| matches!(device.device_type, DeviceType::Gpu | DeviceType::Igpu))
        .expect("CUDA GPU device");
    let gpu_model = load_model(&path, Some(gpu));
    assert!(
        gpu_model.effective_gpu_layers().unwrap() > 0,
        "model must be GPU-offloaded"
    );
    let (runtime, device) = mapped_cuda();
    let mut context = Context::open(&gpu_model, &context_options()).expect("context");
    context
        .gpu_expert_streaming_open(&runtime, device)
        .expect("open model GPU expert streaming");

    let tensors: Vec<_> = gpu_model
        .expert_tensors()
        .expect("expert tensors")
        .into_iter()
        .filter(|tensor| tensor.kind == ExpertTensorKind::Routed)
        .collect();
    let tensor = tensors
        .iter()
        .find(|tensor| tensor.layer == Some(0))
        .expect("layer 0 routed tensor");
    let layer = tensor.layer.expect("layer");
    let dtype = DType::from_ggml(tensor.tensor_type).expect("dtype");
    assert_eq!(dtype, DType::F32);
    let shape = [tensor.ne[0] as usize, tensor.ne[1] as usize];
    let slice_bytes = tensor.slice_bytes;
    let mut owners = Vec::new();
    let mut refs = Vec::new();
    for expert in 0..2u32 {
        let owner = runtime
            .allocate_device(device, slice_bytes)
            .expect("allocate expert device slice");
        let view = owner
            .device_view(0, slice_bytes, GpuMemoryAccess::ReadOnly)
            .expect("expert view");
        let id = 900 + expert as u64;
        context
            .gpu_expert_register_buffer(
                view,
                GpuExpertBufferDescriptor::new(
                    id,
                    1,
                    &tensor.name,
                    layer,
                    expert,
                    tensor.n_expert,
                    dtype,
                    shape,
                ),
            )
            .expect("register expert");
        refs.push(NativeStreamingResourceRef::new(id, 1));
        owners.push(owner);
    }
    context
        .gpu_expert_bind_group(&tensor.name, &refs, 0)
        .expect("bind complete pre-existing group");
    assert_eq!(
        context
            .gpu_expert_bound_ids(&tensor.name)
            .expect("bound ids"),
        vec![0, 1]
    );

    let observed_error = Rc::new(RefCell::new(None));
    context
        .set_gpu_expert_demand_handler(Box::new(UnbindRollbackProbe {
            resource_id: refs[0].resource_id,
            observed_error: Rc::clone(&observed_error),
        }))
        .expect("install rollback probe handler");
    let blocker = Context::open(&gpu_model, &context_options()).expect("blocker context");
    let error = try_decode_at(&mut context, gpu_model.vocab_size().unwrap(), &[1], 0)
        .expect_err("injected callback unbind failure must abort decode");
    let message = format!("{error:?}");
    assert!(
        message.contains("injected unbind rollback probe"),
        "missing injected probe detail: {message}"
    );
    let probe_error = observed_error
        .borrow()
        .clone()
        .expect("probe must observe native unbind error");
    assert!(
        probe_error.to_ascii_lowercase().contains("busy"),
        "expected sole-context Busy rejection, got {probe_error}"
    );
    assert_eq!(
        context
            .gpu_expert_bound_ids(&tensor.name)
            .expect("bound ids after rollback"),
        vec![0, 1],
        "rollback must restore the complete previous binding group"
    );
    let resources = context
        .gpu_expert_resources()
        .expect("resource observations after rollback");
    assert_eq!(resources.len(), 2);
    assert!(
        resources.iter().all(|observation| observation.bound),
        "both pre-existing resources must remain bound after rollback: {resources:?}"
    );
    assert_eq!(
        context
            .gpu_expert_state()
            .expect("expert state after rollback")
            .bound_resources,
        2
    );

    drop(blocker);
    context
        .clear_gpu_expert_demand_handler()
        .expect("clear rollback probe handler");
    context
        .gpu_expert_unbind_group(&tensor.name, &refs, 0)
        .expect("unbind after rollback proof");
    for reference in &refs {
        context
            .gpu_expert_release_buffer(reference.resource_id, reference.resource_generation)
            .expect("release after rollback proof");
    }
    drop(context);
    for mut owner in owners {
        assert_eq!(owner.info().unwrap().view_count, 0);
        owner.release().expect("release owner");
    }
    runtime.shutdown().expect("runtime shutdown");
}

struct PreexistingBindProbe {
    tensor_name: String,
    resources: Vec<NativeStreamingResourceRef>,
}

impl GpuExpertDemandHandler for PreexistingBindProbe {
    fn on_expert_demand(
        &mut self,
        execution: &mut GpuExpertDemandExecution<'_>,
        _request: &ExpertDemandRequest,
    ) -> Result<u64, String> {
        execution
            .bind_expert_group(&self.tensor_name, &self.resources, 0)
            .map_err(|error| format!("probe bind pre-existing resource: {error}"))?;
        Err("injected failure after binding pre-existing resource".to_string())
    }

    fn on_expert_release(
        &mut self,
        _execution: &mut GpuExpertDemandExecution<'_>,
        _request: &ExpertReleaseRequest,
    ) -> Result<(), String> {
        Ok(())
    }
}

#[test]
#[ignore = "requires R12.3 CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_demand_rollback_restores_preexisting_bindings() {
    let path = support::fixture_path("FORGE_TEST_MODEL_QWEN2MOE", support::TINY_QWEN2MOE);
    let gpu = forge_core::enumerate_devices()
        .into_iter()
        .find(|device| matches!(device.device_type, DeviceType::Gpu | DeviceType::Igpu))
        .expect("CUDA GPU device");
    let gpu_model = load_model(&path, Some(gpu));
    let (runtime, device) = mapped_cuda();
    let mut context = Context::open(&gpu_model, &context_options()).expect("context");
    context
        .gpu_expert_streaming_open(&runtime, device)
        .expect("open model GPU expert streaming");
    let tensor = gpu_model
        .expert_tensors()
        .expect("expert tensors")
        .into_iter()
        .filter(|tensor| tensor.kind == ExpertTensorKind::Routed)
        .find(|tensor| tensor.layer == Some(0))
        .expect("layer 0 routed tensor");
    let layer = tensor.layer.expect("layer");
    let dtype = DType::from_ggml(tensor.tensor_type).expect("dtype");
    assert_eq!(dtype, DType::F32);
    let shape = [tensor.ne[0] as usize, tensor.ne[1] as usize];
    let slice_bytes = tensor.slice_bytes;
    let mut owners = Vec::new();
    let mut refs = Vec::new();
    for expert in 0..2u32 {
        let owner = runtime
            .allocate_device(device, slice_bytes)
            .expect("allocate slice");
        let view = owner
            .device_view(0, slice_bytes, GpuMemoryAccess::ReadOnly)
            .expect("view");
        let id = 1200 + expert as u64;
        context
            .gpu_expert_register_buffer(
                view,
                GpuExpertBufferDescriptor::new(
                    id,
                    1,
                    &tensor.name,
                    layer,
                    expert,
                    tensor.n_expert,
                    dtype,
                    shape,
                ),
            )
            .expect("register");
        refs.push(NativeStreamingResourceRef::new(id, 1));
        owners.push(owner);
    }
    context
        .gpu_expert_bind_group(&tensor.name, &refs, 0)
        .expect("initial bind");
    assert_eq!(
        context
            .gpu_expert_bound_ids(&tensor.name)
            .expect("bound ids"),
        vec![0, 1]
    );

    // Phase 1: a callback mutation replaces the pre-existing full group with a
    // subset and fails; rollback must restore the complete original group.
    context
        .set_gpu_expert_demand_handler(Box::new(PreexistingBindProbe {
            tensor_name: tensor.name.clone(),
            resources: vec![refs[0]],
        }))
        .expect("install handler");
    let error = try_decode_at(&mut context, gpu_model.vocab_size().unwrap(), &[1], 0)
        .expect_err("injected failure must abort decode");
    assert!(
        format!("{error:?}").contains("binding pre-existing resource"),
        "missing injected error detail: {error:?}"
    );
    assert_eq!(
        context
            .gpu_expert_bound_ids(&tensor.name)
            .expect("bound ids after failure"),
        vec![0, 1],
        "failed callback must restore the complete pre-existing group"
    );
    assert!(context
        .gpu_expert_resources()
        .expect("resources")
        .iter()
        .all(|observation| observation.bound));
    context
        .clear_gpu_expert_demand_handler()
        .expect("clear phase 1 handler");

    // Phase 2: with no pre-existing group, a callback bind left active by a
    // failing handler must be rolled back to unbound.
    context
        .gpu_expert_unbind_group(&tensor.name, &refs, 0)
        .expect("unbind initial group");
    context
        .set_gpu_expert_demand_handler(Box::new(PreexistingBindProbe {
            tensor_name: tensor.name.clone(),
            resources: vec![refs[0]],
        }))
        .expect("install phase 2 handler");
    let _ = try_decode_at(&mut context, gpu_model.vocab_size().unwrap(), &[1], 0)
        .expect_err("injected phase 2 failure must abort decode");
    assert!(
        context
            .gpu_expert_bound_ids(&tensor.name)
            .expect("bound ids phase 2")
            .is_empty(),
        "empty pre-existing binding must remain empty after failed callback"
    );
    assert_eq!(
        context.gpu_expert_state().expect("state").bound_resources,
        0
    );
    context
        .clear_gpu_expert_demand_handler()
        .expect("clear phase 2 handler");
    for reference in &refs {
        context
            .gpu_expert_release_buffer(reference.resource_id, reference.resource_generation)
            .expect("release");
    }
    drop(context);
    for mut owner in owners {
        assert_eq!(owner.info().unwrap().view_count, 0);
        owner.release().expect("release owner");
    }
    runtime.shutdown().expect("shutdown runtime");
}
