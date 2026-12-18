//! Real CUDA deferred-release completion validation (R14/Milestone A).

mod support;

use std::time::Duration;

use forge_core::model::set_log_quiet;
use forge_core::{
    Context, ContextOptions, DType, FlashAttnType, GpuBackend, GpuBuffer, GpuDenseBufferDescriptor,
    GpuDenseStreaming, GpuDeviceId, GpuError, GpuGgmlDeviceMappingState, GpuGgmlIntegrationStatus,
    GpuMemoryAccess, GpuPagedKv, GpuPagedKvBlockDescriptor, GpuPagedKvLayout, GpuRuntime,
    GpuStream, GpuStreamKind, GpuTransferRequest, Model, ModelLoadMode, ModelOptions,
    NativeStreamingReleaseState, NativeStreamingResourceRef, SplitMode, Tensor,
    NATIVE_STREAMING_RELEASE_COMPLETION_CONTRACT_VERSION,
};

fn mapped_cuda() -> (GpuRuntime, GpuDeviceId) {
    let runtime = GpuRuntime::new().expect("GPU runtime");
    let integration = runtime.ggml_integration().expect("ggml integration");
    assert!(matches!(
        integration.status,
        GpuGgmlIntegrationStatus::NativeCudaAvailable { .. }
    ));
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
        .expect("initialize CUDA");
    assert!(initialized.available);
    (runtime, mapping.gpu_device)
}

fn upload(
    runtime: &GpuRuntime,
    stream: &GpuStream,
    host: &GpuBuffer,
    device: &GpuBuffer,
    bytes: &[u8],
) {
    host.write_host(0, bytes).expect("host write");
    let transfer = runtime
        .submit_transfer(
            stream,
            GpuTransferRequest::between(host, 0, device, 0, bytes.len() as u64),
        )
        .expect("submit H2D");
    assert!(transfer.wait().expect("wait H2D").completed);
}

#[test]
#[ignore = "requires CUDA native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_deferred_release_completion_dense_lifecycle_and_aba() {
    assert_eq!(NATIVE_STREAMING_RELEASE_COMPLETION_CONTRACT_VERSION, 1);
    let (runtime, device) = mapped_cuda();
    let mut dense = GpuDenseStreaming::open(&runtime, device).expect("open dense");
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("transfer stream");

    let (k, m, n) = (16usize, 8usize, 4usize);
    let weight_len = k * m * 4;
    let host = runtime
        .allocate_host_pinned(device, weight_len as u64)
        .expect("pinned host");
    let owner = runtime
        .allocate_device(device, weight_len as u64)
        .expect("owner device");
    let weights: Vec<f32> = (0..k * m)
        .map(|index| ((index * 37 + 11) % 61) as f32 / 30.5 - 1.0)
        .collect();
    let weight_bytes: Vec<u8> = weights
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    let view = owner
        .device_view(0, weight_len as u64, GpuMemoryAccess::ReadOnly)
        .expect("view");
    dense
        .register_dense_buffer(
            view,
            GpuDenseBufferDescriptor::f32_matrix(1, 1, "blk.0.attn_q.weight", [k, m]),
        )
        .expect("register");
    upload(&runtime, &stream, &host, &owner, &weight_bytes);
    dense.bind_dense_resource(1, 1, 0).expect("bind");
    let activation: Vec<f32> = (0..k * n)
        .map(|index| ((index * 19 + 3) % 53) as f32 / 27.5 - 0.75)
        .collect();
    let activation_tensor =
        Tensor::from_f32(dense.session().backend(), &[k, n], &activation).expect("activation");

    // Outstanding async operation + output retention defer destruction.
    let inflight = dense
        .matmul_bound_async(1, 1, &activation_tensor)
        .expect("async matmul");
    // Obtain a completion handle before release to prove active observation.
    let active_completion = dense.release_completion(1, 1).expect("active completion");
    assert_eq!(
        active_completion.query().state,
        NativeStreamingReleaseState::Active
    );
    assert!(!active_completion.query().release_requested);

    let (outcome, completion) = dense
        .release_dense_resource_with_completion(1, 1)
        .expect("release with completion");
    assert!(outcome.deferred, "in-flight operation must defer release");
    assert_eq!(completion.resource_id(), 1);
    assert_eq!(completion.resource_generation(), 1);
    let waiting = completion.query();
    assert_eq!(waiting.state, NativeStreamingReleaseState::ReleaseRequested);
    assert!(waiting.release_requested && waiting.retired && !waiting.destroyed);
    assert!(waiting.outstanding_operations >= 1);
    assert!(waiting.outstanding_read_leases >= 1);
    assert!(matches!(
        completion.wait_timeout(Duration::from_millis(1)),
        Err(GpuError::NotReady(_))
    ));
    // Repeated release request returns the same recorded outcome/state.
    let (repeat_outcome, repeat_completion) = dense
        .release_dense_resource_with_completion(1, 1)
        .expect("repeated release with completion");
    assert_eq!(repeat_outcome, outcome);
    assert_eq!(repeat_completion.query(), waiting);
    assert_eq!(active_completion.query(), waiting);

    let output = inflight.wait().expect("consume async output");
    let after_op = completion.query();
    assert_eq!(after_op.outstanding_operations, 0);
    assert_eq!(after_op.outstanding_read_leases, 0);
    assert!(after_op.outstanding_retained_references >= 1);
    assert_eq!(
        after_op.state,
        NativeStreamingReleaseState::ReleaseRequested
    );
    assert!(matches!(
        completion.wait_timeout(Duration::from_millis(1)),
        Err(GpuError::NotReady(_))
    ));
    drop(output);
    let done = completion
        .wait_timeout(Duration::from_secs(5))
        .expect("destroyed after output drop");
    assert_eq!(done.state, NativeStreamingReleaseState::Destroyed);
    assert!(done.destroyed && !done.deferred);
    assert_eq!(done.outstanding_operations, 0);
    assert_eq!(done.outstanding_read_leases, 0);
    assert_eq!(done.outstanding_write_leases, 0);
    assert_eq!(done.outstanding_retained_references, 0);
    assert!(completion.is_destroyed());
    assert_eq!(dense.release_completion(1, 1).unwrap().query(), done);

    // ABA: reusing resource id 1 with generation 2 must not affect gen-1 handle.
    let owner2 = runtime
        .allocate_device(device, weight_len as u64)
        .expect("owner2");
    let view2 = owner2
        .device_view(0, weight_len as u64, GpuMemoryAccess::ReadOnly)
        .expect("view2");
    dense
        .register_dense_buffer(
            view2,
            GpuDenseBufferDescriptor::f32_matrix(1, 2, "blk.0.attn_q.weight", [k, m]),
        )
        .expect("register gen2");
    assert_eq!(completion.query(), done);
    assert_eq!(dense.release_completion(1, 1).unwrap().query(), done);
    assert!(matches!(
        dense.release_completion(1, 99),
        Err(GpuError::StaleGeneration(_))
    ));
    assert_eq!(
        dense
            .release_dense_resource_with_completion(1, 1)
            .unwrap()
            .0,
        outcome
    );
    let obs2 = dense.resource_observation(1, 2).expect("gen2 stays live");
    assert!(!obs2.release_requested);
    // Release an active generation also exposes the exact completion.
    let (outcome2, completion2) = dense
        .release_dense_resource_with_completion(1, 2)
        .expect("release gen2");
    assert!(!outcome2.deferred);
    let done2 = completion2.wait_timeout(Duration::from_secs(1)).unwrap();
    assert_eq!(done2.state, NativeStreamingReleaseState::Destroyed);
    assert_eq!(done2.resource_generation, 2);
    assert_eq!(completion.query(), done);
    println!(
        "Deferred-release dense evidence: outcome_deferred={} released_state=ReleaseRequested destroyed_state=Destroyed generation_reuse_isolated=true leaked=false",
        outcome.deferred
    );

    let shutdown = dense.shutdown().expect("shutdown dense");
    assert_eq!(shutdown.live_resources, 0);
    assert_eq!(shutdown.inflight_operations, 0);
    let mut host = host;
    host.release().expect("release host");
    let mut owner = owner;
    owner.release().expect("release owner");
    let mut owner2 = owner2;
    owner2.release().expect("release owner2");
    let mut stream = stream;
    stream.release().expect("release stream");
    let stats = runtime.stats().expect("stats");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("shutdown runtime");
}

#[test]
#[ignore = "requires CUDA native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_deferred_release_completion_paged_standalone_and_model() {
    let (runtime, device) = mapped_cuda();
    let layout = GpuPagedKvLayout {
        n_layer: 1,
        n_head: 2,
        n_head_kv: 1,
        head_dim_k: 8,
        head_dim_v: 8,
        block_tokens: 2,
        dtype_k: DType::F32,
        dtype_v: DType::F32,
    };
    let derived = layout.validate().unwrap();
    let mut gpu = GpuPagedKv::open(&runtime, device, layout).expect("open paged standalone");
    let owner_k = runtime
        .allocate_device(device, derived.block_bytes_k)
        .expect("k owner");
    let owner_v = runtime
        .allocate_device(device, derived.block_bytes_v)
        .expect("v owner");
    let view_k = owner_k
        .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
        .unwrap();
    let view_v = owner_v
        .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
        .unwrap();
    gpu.register_block(
        view_k,
        view_v,
        GpuPagedKvBlockDescriptor::new(7001, 1, 11, 1, false),
    )
    .expect("register block");
    let lease = gpu
        .acquire_operation_lease(&[NativeStreamingResourceRef::new(7001, 1)])
        .expect("operation lease");
    let (outcome, completion) = gpu
        .release_block_with_completion(7001, 1)
        .expect("release block with completion");
    assert!(outcome.deferred);
    let waiting = completion.query();
    assert_eq!(waiting.state, NativeStreamingReleaseState::ReleaseRequested);
    assert_eq!(waiting.outstanding_operations, 1);
    assert!(matches!(
        completion.wait_timeout(Duration::from_millis(1)),
        Err(GpuError::NotReady(_))
    ));
    let (repeat, repeat_completion) = gpu
        .release_block_with_completion(7001, 1)
        .expect("repeat release");
    assert_eq!(repeat, outcome);
    assert_eq!(repeat_completion.query(), waiting);
    // Stale generation never observes the exact block.
    assert!(matches!(
        gpu.release_completion(7001, 2),
        Err(GpuError::StaleGeneration(_))
    ));
    drop(lease);
    let done = completion
        .wait_timeout(Duration::from_secs(5))
        .expect("block destroyed");
    assert_eq!(done.state, NativeStreamingReleaseState::Destroyed);
    println!(
        "Deferred-release paged evidence: outcome_deferred={} waiting_state=ReleaseRequested destroyed_state=Destroyed exact_generation={}",
        outcome.deferred, done.resource_generation
    );
    assert_eq!(done.outstanding_operations, 0);
    assert_eq!(owner_k.info().unwrap().view_count, 0);
    assert_eq!(owner_v.info().unwrap().view_count, 0);
    let shutdown = gpu.shutdown().expect("shutdown paged");
    assert_eq!(shutdown.registry.live_resources, 0);
    assert_eq!(shutdown.registry.inflight_operations, 0);
    let mut owner_k = owner_k;
    let mut owner_v = owner_v;
    owner_k.release().unwrap();
    owner_v.release().unwrap();

    // Model-level Context entry point with deferred completion.
    set_log_quiet(true);
    let gpu_info = forge_core::enumerate_devices()
        .into_iter()
        .find(|info| {
            matches!(
                info.device_type,
                forge_core::DeviceType::Gpu | forge_core::DeviceType::Igpu
            )
        })
        .expect("GPU device info");
    let mut model_opts = ModelOptions::default().without_cpu_weight_repacking();
    model_opts.load_mode = ModelLoadMode::MmapNoPrefetch;
    model_opts.gpu_layers = forge_core::GpuLayers::All;
    model_opts.split_mode = SplitMode::None;
    model_opts.devices = Some(vec![gpu_info]);
    let path = support::fixture_path("FORGE_TEST_MODEL", support::TINY_LLAMA);
    let model = Model::load_with_options(&path, &model_opts).expect("load model");
    let mut opts = ContextOptions::default();
    opts.n_ctx = 64;
    opts.n_batch = 16;
    opts.n_ubatch = 16;
    opts.n_seq_max = 1;
    opts.n_threads = 1;
    opts.n_threads_batch = 1;
    opts.flash_attn = FlashAttnType::Disabled;
    opts.type_k = DType::F16;
    opts.type_v = DType::F16;
    opts.paged_kv = true;
    let mut context = Context::open(&model, &opts).expect("open context");
    let m_layout = GpuPagedKvLayout {
        n_layer: 1,
        n_head: model.n_head().unwrap(),
        n_head_kv: model.n_head_kv().unwrap(),
        head_dim_k: model.n_embd().unwrap() / model.n_head().unwrap(),
        head_dim_v: model.n_embd().unwrap() / model.n_head().unwrap(),
        block_tokens: 2,
        dtype_k: DType::F16,
        dtype_v: DType::F16,
    };
    let m_derived = m_layout.validate().unwrap();
    context
        .gpu_paged_kv_open(&runtime, device, m_layout)
        .expect("open model gpu paged kv");
    let mk = runtime
        .allocate_device(device, m_derived.block_bytes_k)
        .expect("mk");
    let mv = runtime
        .allocate_device(device, m_derived.block_bytes_v)
        .expect("mv");
    let mk_view = mk
        .device_view(0, m_derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
        .unwrap();
    let mv_view = mv
        .device_view(0, m_derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
        .unwrap();
    context
        .gpu_paged_kv_register_block(
            mk_view,
            mv_view,
            GpuPagedKvBlockDescriptor::new(8001, 1, 21, 1, false),
        )
        .expect("register model block");
    let m_lease = context
        .gpu_paged_kv_acquire_operation_lease(&[NativeStreamingResourceRef::new(8001, 1)])
        .expect("model lease");
    let (m_outcome, m_completion) = context
        .gpu_paged_kv_release_block_with_completion(8001, 1)
        .expect("model release with completion");
    assert!(m_outcome.deferred);
    assert_eq!(
        m_completion.query().state,
        NativeStreamingReleaseState::ReleaseRequested
    );
    assert!(matches!(
        m_completion.wait_timeout(Duration::from_millis(1)),
        Err(GpuError::NotReady(_))
    ));
    let (m_repeat, m_repeat_completion) = context
        .gpu_paged_kv_release_block_with_completion(8001, 1)
        .expect("model repeated release");
    assert_eq!(m_repeat, m_outcome);
    assert_eq!(m_repeat_completion.query(), m_completion.query());
    drop(m_lease);
    let m_done = m_completion.wait_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(m_done.state, NativeStreamingReleaseState::Destroyed);
    assert_eq!(
        context
            .gpu_paged_kv_release_completion(8001, 1)
            .unwrap()
            .query(),
        m_done
    );
    assert_eq!(mk.info().unwrap().view_count, 0);
    assert_eq!(mv.info().unwrap().view_count, 0);
    drop(context);
    let mut mk = mk;
    let mut mv = mv;
    mk.release().unwrap();
    mv.release().unwrap();
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("runtime shutdown");
}
