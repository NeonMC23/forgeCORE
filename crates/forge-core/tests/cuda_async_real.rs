//! Real CUDA asynchronous execution foundation validation (R13).
//!
//! Requires the CUDA-enabled native build with patch 0012, CUDA runtime libs,
//! a working NVIDIA driver and a physical CUDA GPU. Ignored by default.
//!
//!   FORGE_LLAMA_DIR=/var/tmp/forge-toolchain/native-r1211 \
//!   FORGE_LLAMA_BUILD_DIR=build-cuda \
//!   cargo test -p forge-core --test cuda_async_real --locked -- \
//!     --ignored --nocapture --test-threads=1

mod support;

use std::io::Write;
use std::time::Duration;

use forge_core::model::set_log_quiet;
use forge_core::{
    BatchBuilder, Context, ContextOptions, DType, DeviceInfo, DeviceType, FlashAttnType,
    GpuAsyncState, GpuBackend, GpuBuffer, GpuCancellationOutcome, GpuDenseBufferDescriptor,
    GpuDenseStreaming, GpuDeviceId, GpuError, GpuExpertBufferDescriptor, GpuExpertStreaming,
    GpuGgmlDeviceMappingState, GpuGgmlIntegrationStatus, GpuMemoryAccess,
    GpuOwnerRetirementObservation, GpuOwnerRetirementOutcome, GpuOwnerRetirementQueue, GpuPagedKv,
    GpuPagedKvBlockDescriptor, GpuPagedKvLayout, GpuRuntime, GpuSessionRetirementObservation,
    GpuStream, GpuStreamKind, GpuTransferRequest, Model, ModelLoadMode, ModelOptions,
    NativeStreamingResourceRef, SplitMode, Tensor, GPU_OWNER_RETIREMENT_CONTRACT_VERSION,
    GPU_SESSION_RETIREMENT_CONTRACT_VERSION,
};

struct TestUnsafeSend<T>(T);
// Test-only: moves an owner-thread session to a foreign thread solely to
// verify its new retirement entry points reject before touching native state.
unsafe impl<T> Send for TestUnsafeSend<T> {}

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
    assert!(mapping.ggml_backend_name.eq_ignore_ascii_case("CUDA"));
    let initialized = runtime
        .initialize_device(mapping.gpu_device)
        .expect("initialize CUDA device");
    assert!(initialized.available);
    (runtime, mapping.gpu_device)
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

fn cpu_matmul_reference(k: usize, m: usize, n: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut result = vec![0.0f32; m * n];
    for mm in 0..m {
        for nn in 0..n {
            let mut sum = 0.0f32;
            for kk in 0..k {
                sum += a[mm * k + kk] * b[nn * k + kk];
            }
            result[mm + nn * m] = sum;
        }
    }
    result
}

fn max_abs_diff(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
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
        .expect("H2D submit");
    let report = transfer.wait().expect("H2D wait");
    assert!(report.completed);
    assert_eq!(report.byte_length, bytes.len() as u64);
}

fn weights_for(matrices: usize, k: usize, m: usize, seed: u32) -> Vec<Vec<f32>> {
    (0..matrices)
        .map(|expert| {
            (0..k * m)
                .map(|index| {
                    let value = ((index as u32 * 37 + expert as u32 * 11 + seed) % 61) as f32;
                    value / 30.5 - 1.0
                })
                .collect()
        })
        .collect()
}

fn cpu_mul_mat_id_reference(
    weights: &[Vec<f32>],
    ids: &[i32],
    n_used: usize,
    n_tokens: usize,
    activation: &[f32],
    k: usize,
    m: usize,
) -> Vec<f32> {
    let mut result = vec![0.0f32; m * n_used * n_tokens];
    for token in 0..n_tokens {
        for used in 0..n_used {
            let expert = ids[token * n_used + used] as usize;
            let matrix = &weights[expert];
            for row in 0..m {
                let mut sum = 0.0f32;
                for col in 0..k {
                    sum += matrix[row * k + col] * activation[token * k + col];
                }
                result[row + m * (used + n_used * token)] = sum;
            }
        }
    }
    result
}

#[test]
#[ignore = "requires R13 CUDA-enabled native build (patch 0012), CUDA runtime libs and a physical GPU"]
fn native_cuda_dense_async_event_ordering_and_lifecycle() {
    let (runtime, device) = mapped_cuda();
    let mut streaming = GpuDenseStreaming::open(&runtime, device).expect("open dense session");
    let contract = streaming.resource_contract();
    assert!(
        contract.explicit_cuda_event_interop,
        "patch 0012 CUDA event interop procs must be reported"
    );
    assert!(!contract.shared_stream);
    assert!(!contract.shared_event_or_fence);

    let transfer_stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("transfer stream");
    let (k, m, n) = (64usize, 32usize, 16usize);
    let weight_len = k * m * 4;
    let host_weight = runtime
        .allocate_host_pinned(device, weight_len as u64)
        .expect("pinned weight");
    let device_weight = runtime
        .allocate_device(device, weight_len as u64)
        .expect("device weight");
    let weight_view = device_weight
        .device_view(0, weight_len as u64, GpuMemoryAccess::ReadOnly)
        .expect("weight view");
    streaming
        .register_dense_buffer(
            weight_view,
            GpuDenseBufferDescriptor::f32_matrix(1, 1, "blk.0.attn_q.weight", [k, m]),
        )
        .expect("register dense buffer");
    streaming
        .bind_dense_resource(1, 1, 0)
        .expect("bind dense resource");

    let w1: Vec<f32> = (0..k * m)
        .map(|index| ((index * 37 + 11) % 61) as f32 / 30.5 - 1.0)
        .collect();
    let w2: Vec<f32> = (0..k * m)
        .map(|index| ((index * 19 + 3) % 53) as f32 / 27.5 - 0.75)
        .collect();
    let activation_values: Vec<f32> = (0..k * n)
        .map(|index| ((index * 53 + 7) % 59) as f32 / 29.5 - 1.0)
        .collect();
    let expected1 = cpu_matmul_reference(k, m, n, &w1, &activation_values);
    let expected2 = cpu_matmul_reference(k, m, n, &w2, &activation_values);
    assert!(max_abs_diff(&expected1, &expected2) > 1e-2);

    // Stage initial weights from a file (SSD/host storage) into pinned RAM,
    // then upload H2D.
    let stage_path = std::env::temp_dir().join(format!(
        "forge_r13_dense_{}_{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    {
        let mut file = std::fs::File::create(&stage_path).expect("create weight file");
        file.write_all(&f32_bytes(&w1)).expect("write weight file");
    }
    let weight_file = std::fs::File::open(&stage_path).expect("open weight file");
    let stage_report = runtime
        .stage_host_from_file(&host_weight, 0, &weight_file, 0, weight_len as u64)
        .expect("stage weights from file");
    assert!(stage_report.pinned);
    assert_eq!(stage_report.bytes_written, weight_len as u64);
    let transfer = runtime
        .submit_transfer(
            &transfer_stream,
            GpuTransferRequest::between(&host_weight, 0, &device_weight, 0, weight_len as u64),
        )
        .expect("H2D weight transfer");
    transfer
        .wait_timeout(Duration::from_secs(10))
        .expect("H2D wait");
    let _ = std::fs::remove_file(&stage_path);

    let activation = Tensor::from_f32(streaming.session().backend(), &[k, n], &activation_values)
        .expect("activation tensor");

    // Ordering 1: R12.0 transfer -> native ggml compute. Overwrite weights with
    // w2 asynchronously and make the ggml stream wait on the transfer fence
    // before submitting async matmul; output must match w2.
    host_weight.write_host(0, &f32_bytes(&w2)).expect("host w2");
    let transfer2 = runtime
        .submit_transfer(
            &transfer_stream,
            GpuTransferRequest::between(&host_weight, 0, &device_weight, 0, weight_len as u64),
        )
        .expect("H2D w2 transfer");
    let transfer_fence = transfer_stream.record_fence().expect("transfer fence");
    streaming
        .session()
        .wait_for_fence(&transfer_fence)
        .expect("ggml stream waits for transfer fence");
    let mut async_out = streaming
        .matmul_bound_async(1, 1, &activation)
        .expect("async matmul");
    assert_eq!(async_out.operation().state(), GpuAsyncState::Pending);
    assert_eq!(
        streaming.resource_observation(1, 1).unwrap().consume_count,
        0,
        "dense async enqueue must not increment consumption"
    );
    let state = async_out
        .wait_timeout(Duration::from_secs(10))
        .expect("async matmul wait_timeout");
    assert_eq!(state, GpuAsyncState::Completed);
    let completed_dense = streaming.resource_observation(1, 1).unwrap();
    assert_eq!(completed_dense.consume_count, 1);
    assert_eq!(completed_dense.read_count, 1);
    let transfer_report = transfer2.wait().expect("transfer2 completion");
    assert!(transfer_report.completed);
    // Completed request_cancel reports completion before cancellation; legacy
    // cancel returns the completed state without error.
    assert_eq!(
        async_out.request_cancel().unwrap(),
        GpuCancellationOutcome::CompletedBeforeCancellation
    );
    assert_eq!(
        async_out.cancel().expect("completed cancel"),
        GpuAsyncState::Completed
    );
    let out2 = async_out.wait().expect("consume async output");
    let got2 = out2.to_vec_f32().expect("download out2");
    // Compare against the synchronous native path over the same updated
    // external weights (same CUDA kernel, ordering already proven by change
    // from expected1); the CPU reference is a secondary sanity check.
    let sync_out = streaming
        .matmul_bound(1, 1, &activation)
        .expect("synchronous matmul over updated weights");
    let got_sync = sync_out.to_vec_f32().expect("download sync output");
    let sync_vs_async = max_abs_diff(&got2, &got_sync);
    assert!(
        sync_vs_async <= 1e-5,
        "async vs sync parity diff={sync_vs_async}"
    );
    let diff2 = max_abs_diff(&got2, &expected2);
    assert!(diff2 <= 1e-2, "async w2 CPU parity diff={diff2}");
    assert!(max_abs_diff(&got2, &expected1) > 1e-2);
    let obs = streaming.resource_observation(1, 1).unwrap();
    assert_eq!(obs.copied_bytes, 0);
    assert!(obs.direct_pointer_binding_verified);
    drop((out2, sync_out));

    // Ordering 2: native compute -> R12.0 transfer. Submit async matmul, make
    // the transfer stream wait on its completion fence, then perform a D2H
    // copy on that stream and wait.
    let async_out3 = streaming
        .matmul_bound_async(1, 1, &activation)
        .expect("async matmul 2");
    let completion = async_out3.completion_fence();
    completion
        .wait_on_stream(&transfer_stream)
        .expect("transfer stream waits on native completion fence");
    let host_readback = runtime
        .allocate_host_pinned(device, 4096)
        .expect("readback host");
    let readback = runtime
        .submit_transfer(
            &transfer_stream,
            GpuTransferRequest::between(&device_weight, 0, &host_readback, 0, 4096),
        )
        .expect("D2H readback after compute fence");
    assert!(
        readback
            .wait_timeout(Duration::from_secs(10))
            .expect("readback wait_timeout")
            .completed
    );
    assert_eq!(
        completion.query().expect("completion fence state"),
        forge_core::GpuEventState::Complete
    );
    let mut readback_bytes = vec![0u8; 4096];
    host_readback
        .read_host(0, &mut readback_bytes)
        .expect("read readback");
    assert_eq!(readback_bytes, f32_bytes(&w2)[..4096]);
    let out3 = async_out3.wait().expect("consume async output 3");
    drop(out3);
    let mut host_readback = host_readback;
    host_readback.release().expect("release readback");

    // Lifecycle: an in-flight GpuAsyncTensor retains operation/read leases so
    // release is deferred until completion and handle consumption.
    let mut inflight = streaming
        .matmul_bound_async(1, 1, &activation)
        .expect("async matmul lifecycle");
    // Cancellation in flight is unsupported; a racing completion is accepted.
    match inflight.request_cancel().unwrap() {
        GpuCancellationOutcome::CompletedBeforeCancellation => {}
        GpuCancellationOutcome::CancellationRequestedNotInterruptible => {
            assert_eq!(inflight.operation().state(), GpuAsyncState::Pending);
        }
        other => panic!("unexpected cancellation outcome: {other:?}"),
    }
    match inflight.cancel() {
        Ok(state) => assert_eq!(state, GpuAsyncState::Completed),
        Err(GpuError::CancellationUnsupported(_)) => {
            assert_eq!(inflight.operation().state(), GpuAsyncState::Pending);
        }
        Err(other) => panic!("unexpected cancel error: {other:?}"),
    }
    let pre_destroyed = streaming.state().destroyed_resources;
    let release = streaming
        .release_dense_resource(1, 1)
        .expect("release in-flight dense resource");
    assert!(release.deferred, "async handle must retain resource lease");
    // The GPU op may complete before this observation; the handle must still
    // retain the resource lease until the completion handle is consumed.
    assert!(streaming.state().inflight_operations <= 1);
    let out4 = inflight.wait().expect("wait lifecycle output");
    assert_eq!(streaming.state().inflight_operations, 0);
    assert_eq!(streaming.state().destroyed_resources, pre_destroyed);
    assert!(max_abs_diff(&out4.to_vec_f32().unwrap(), &expected2) <= 1e-2);
    drop(out4);
    assert_eq!(streaming.state().destroyed_resources, pre_destroyed + 1);

    let shutdown = streaming.shutdown().expect("shutdown dense session");
    assert_eq!(shutdown.live_resources, 0);
    assert_eq!(shutdown.inflight_operations, 0);
    assert_eq!(shutdown.copied_bytes, 0);
    let mut host_weight = host_weight;
    host_weight.release().expect("release host weight");
    let mut device_weight = device_weight;
    device_weight.release().expect("release device weight");
    let mut transfer_stream = transfer_stream;
    transfer_stream.release().expect("release transfer stream");
    let stats = runtime.stats().expect("stats");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("runtime shutdown");
}

fn load_model(path: &std::path::Path, gpu: Option<DeviceInfo>) -> Model {
    set_log_quiet(true);
    let mut options = ModelOptions::default().without_cpu_weight_repacking();
    options.load_mode = ModelLoadMode::MmapNoPrefetch;
    if let Some(gpu) = gpu {
        options.gpu_layers = forge_core::GpuLayers::All;
        options.split_mode = SplitMode::None;
        options.devices = Some(vec![gpu]);
    } else {
        options.gpu_layers = forge_core::GpuLayers::Cpu;
    }
    Model::load_with_options(path, &options).expect("model load")
}

fn decode_one(context: &mut Context, vocab: u32, token: u32, position: u32) -> Vec<f32> {
    let mut builder = BatchBuilder::new(vocab);
    builder.push(token, position, true).expect("push token");
    context
        .decode(&builder.build().expect("batch"))
        .expect("decode");
    context.logits(0).expect("logits").values().to_vec()
}

#[test]
#[ignore = "requires R13 CUDA-enabled native build (patch 0012), CUDA runtime libs and a physical GPU"]
fn native_cuda_model_context_completion_fence() {
    set_log_quiet(true);
    let (runtime, device) = mapped_cuda();
    let gpu_info = forge_core::enumerate_devices()
        .into_iter()
        .find(|info| matches!(info.device_type, DeviceType::Gpu | DeviceType::Igpu))
        .expect("CUDA GPU device");
    let path = support::fixture_path("FORGE_TEST_MODEL", support::TINY_LLAMA);
    let model = load_model(&path, Some(gpu_info));
    let vocab = model.vocab_size().expect("vocab");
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
    let mut context = Context::open(&model, &opts).expect("open CUDA context");

    // Ordering: make the model stream wait on an R12.0 transfer fence before
    // decoding. The transfer copies zeros into a device buffer; the event
    // interop call must succeed on a single-CUDA-backend context.
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("transfer stream");
    let host = runtime.allocate_host_pinned(device, 4096).expect("pinned");
    host.write_host(0, &vec![0u8; 4096]).expect("write zeros");
    let target = runtime.allocate_device(device, 4096).expect("device");
    let transfer = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&host, 0, &target, 0, 4096),
        )
        .expect("submit transfer");
    let transfer_fence = stream.record_fence().expect("transfer fence");
    context
        .cuda_wait_for_fence(&transfer_fence)
        .expect("context waits for transfer fence");
    assert!(transfer.wait().expect("transfer wait").completed);

    let logits = decode_one(&mut context, vocab, 1, 0);
    assert!(logits.iter().all(|value| value.is_finite()));
    let fence = context
        .cuda_record_completion_fence(&runtime, device)
        .expect("record model completion fence");
    fence
        .wait_timeout(Duration::from_secs(10))
        .expect("targeted completion wait");
    assert_eq!(
        fence.query().expect("fence query"),
        forge_core::GpuEventState::Complete
    );
    // Explicit event record/wait path on the same context.
    let explicit = runtime.create_event(device).expect("event");
    context
        .cuda_record_event(&explicit)
        .expect("record explicit event");
    explicit
        .wait_timeout(Duration::from_secs(10))
        .expect("explicit event wait_timeout");
    context
        .cuda_wait_for_event(&explicit)
        .expect("context wait for explicit event");

    // F07: event ownership/device validation rejects mismatched events with a
    // typed error before native interop and keeps the healthy context usable.
    let cpu_device = runtime
        .devices()
        .expect("devices")
        .into_iter()
        .find(|device| device.backend == GpuBackend::Cpu)
        .expect("cpu device")
        .id;
    let cpu_event = runtime.create_event(cpu_device).expect("cpu event");
    assert!(matches!(
        context.cuda_record_event(&cpu_event),
        Err(GpuError::InvalidArgument(_))
    ));
    assert!(matches!(
        context.cuda_wait_for_event(&cpu_event),
        Err(GpuError::InvalidArgument(_))
    ));
    let other_runtime = GpuRuntime::new().expect("second runtime");
    let other_mapping = other_runtime
        .ggml_integration()
        .expect("second integration")
        .mappings
        .into_iter()
        .find_map(|state| match state {
            GpuGgmlDeviceMappingState::Mapped(mapping) if mapping.backend == GpuBackend::Cuda => {
                Some(mapping)
            }
            _ => None,
        })
        .expect("second mapped CUDA device");
    other_runtime
        .initialize_device(other_mapping.gpu_device)
        .expect("initialize second runtime CUDA device");
    let foreign_event = other_runtime
        .create_event(other_mapping.gpu_device)
        .expect("foreign runtime event");
    assert!(matches!(
        context.cuda_record_event(&foreign_event),
        Err(GpuError::InvalidArgument(_))
    ));
    assert!(matches!(
        context.cuda_wait_for_event(&foreign_event),
        Err(GpuError::InvalidArgument(_))
    ));
    assert_eq!(
        context.safety_observation().health,
        forge_core::GpuScopeHealth::Healthy
    );

    // Parity against a fresh CUDA context executing the same token with the
    // ordinary synchronous read path.
    let mut context_b = Context::open(&model, &opts).expect("second CUDA context");
    let logits_b = decode_one(&mut context_b, vocab, 1, 0);
    let diff = max_abs_diff(&logits, &logits_b);
    assert!(diff <= 1e-4, "CUDA decode parity diff={diff}");

    drop((
        host,
        target,
        stream,
        cpu_event,
        foreign_event,
        other_runtime,
    ));
    runtime.shutdown().expect("runtime shutdown");
}

#[test]
#[ignore = "requires R13 CUDA-enabled native build (patch 0012), CUDA runtime libs and a physical GPU"]
fn native_cuda_expert_and_paged_kv_async_variants() {
    let (runtime, device) = mapped_cuda();
    let transfer_stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("transfer stream");

    // ---- Expert async ----
    let mut experts_session =
        GpuExpertStreaming::open(&runtime, device).expect("open expert session");
    let (k, m, n_expert, n_tokens, n_used) = (16usize, 8usize, 4usize, 3usize, 2usize);
    let tensor_name = "blk.0.ffn_gate_exps.weight";
    let weights = weights_for(n_expert, k, m, 11);
    let bytes = k * m * 4;
    let mut owners = Vec::new();
    let mut refs = Vec::new();
    for (expert, matrix) in weights.iter().enumerate() {
        let owner = runtime
            .allocate_device(device, bytes as u64)
            .expect("allocate expert");
        let view = owner
            .device_view(0, bytes as u64, GpuMemoryAccess::ReadOnly)
            .expect("expert view");
        let id = expert as u64 + 1;
        experts_session
            .register_expert_buffer(
                view,
                GpuExpertBufferDescriptor::new(
                    id,
                    1,
                    tensor_name,
                    0,
                    expert as u32,
                    n_expert as u32,
                    DType::F32,
                    [k, m],
                ),
            )
            .expect("register expert");
        let host = runtime
            .allocate_host_pinned(device, bytes as u64)
            .expect("pinned expert");
        upload(
            &runtime,
            &transfer_stream,
            &host,
            &owner,
            &f32_bytes(matrix),
        );
        let mut host = host;
        host.release().expect("release pinned expert");
        owners.push(owner);
        refs.push(NativeStreamingResourceRef::new(id, 1));
    }
    let selected = [refs[0], refs[2]];
    let bind = experts_session
        .bind_expert_group(tensor_name, &selected, 0)
        .expect("bind experts");
    assert_eq!(bind.bound_count, 2);
    let activation_values: Vec<f32> = (0..k * n_tokens)
        .map(|index| ((index * 19 + 7) % 43) as f32 / 21.5 - 1.0)
        .collect();
    let ids = [0i32, 2, 2, 0, 0, 2];
    let expected =
        cpu_mul_mat_id_reference(&weights, &ids, n_used, n_tokens, &activation_values, k, m);
    let activation = Tensor::from_f32(
        experts_session.session().backend(),
        &[k, 1, n_tokens],
        &activation_values,
    )
    .expect("expert activation");
    let mut async_expert = experts_session
        .mul_mat_id_selected_async(tensor_name, &activation, &ids, n_used)
        .expect("async MUL_MAT_ID");
    assert_eq!(
        experts_session
            .resource_observation(refs[0].resource_id, 1)
            .unwrap()
            .consume_count,
        0,
        "expert async enqueue must not increment consumption"
    );
    assert_eq!(
        experts_session
            .resource_observation(refs[2].resource_id, 1)
            .unwrap()
            .consume_count,
        0
    );
    let state = async_expert
        .wait_timeout(Duration::from_secs(10))
        .expect("expert async wait_timeout");
    assert_eq!(state, GpuAsyncState::Completed);
    let expert_out = async_expert.wait().expect("expert output");
    let got = expert_out.to_vec_f32().expect("download expert output");
    let diff = max_abs_diff(&got, &expected);
    assert!(diff <= 1e-4, "async MUL_MAT_ID parity diff={diff}");
    let obs = experts_session
        .resource_observation(refs[0].resource_id, 1)
        .unwrap();
    assert_eq!(obs.consume_count, 1);
    assert_eq!(obs.copied_bytes, 0);
    drop(expert_out);

    // Expert-session retirement gate: hold a second async expert operation
    // behind a real pending transfer fence, retire it, and verify repeated
    // session shutdown refusal until the owner thread drains the queue.
    let large_bytes = 64 * 1024 * 1024usize;
    let large_data = vec![0x33u8; large_bytes];
    let large_source = runtime
        .allocate_host_pinned(device, large_bytes as u64)
        .expect("expert large pinned source");
    let large_destination = runtime
        .allocate_device(device, large_bytes as u64)
        .expect("expert large device destination");
    large_source
        .write_host(0, &large_data)
        .expect("write expert large source");
    let large_transfer = runtime
        .submit_transfer(
            &transfer_stream,
            GpuTransferRequest::between(
                &large_source,
                0,
                &large_destination,
                0,
                large_bytes as u64,
            ),
        )
        .expect("submit expert large H2D");
    assert!(matches!(
        large_transfer.wait_timeout(Duration::from_millis(1)),
        Err(GpuError::NotReady(_))
    ));
    let transfer_fence = transfer_stream
        .record_fence()
        .expect("expert transfer fence");
    experts_session
        .session()
        .wait_for_fence(&transfer_fence)
        .expect("expert ggml stream waits on transfer fence");
    let async_expert2 = experts_session
        .mul_mat_id_selected_async(tensor_name, &activation, &ids, n_used)
        .expect("async MUL_MAT_ID behind transfer");
    let mut expert_retirement = GpuOwnerRetirementQueue::new();
    let expert_outcome = expert_retirement
        .retire_async_tensor(async_expert2)
        .expect("retire expert tensor");
    match expert_outcome {
        GpuOwnerRetirementOutcome::PendingOwnerThreadDrain => {
            let expert_retirement_obs: GpuSessionRetirementObservation = experts_session
                .retirement_observation()
                .expect("expert session retirement observation");
            assert_eq!(
                expert_retirement_obs.contract_version,
                GPU_SESSION_RETIREMENT_CONTRACT_VERSION
            );
            assert_eq!(expert_retirement_obs.pending, 1);
            assert!(!expert_retirement_obs.is_clear());
            assert!(!experts_session.safety_observation().can_shutdown);
            for _ in 0..3 {
                assert!(matches!(
                    experts_session.try_shutdown(),
                    Err(GpuError::Busy(_))
                ));
                assert_eq!(experts_session.retirement_observation().unwrap().pending, 1);
            }
            assert_eq!(expert_retirement.drain().unwrap().pending, 1);
            experts_session
                .synchronize()
                .expect("synchronize expert backend");
            assert!(matches!(
                experts_session.try_shutdown(),
                Err(GpuError::Busy(_))
            ));
            let drained_expert = expert_retirement.drain().expect("drain expert retirement");
            assert_eq!(drained_expert.pending, 0);
            assert_eq!(drained_expert.completed_and_released, 1);
        }
        GpuOwnerRetirementOutcome::CompletedAndReleased => {
            // Tiny expert work can complete before the retirement poll even
            // behind the transfer fence; accept the honest completed race.
            experts_session
                .synchronize()
                .expect("synchronize expert backend");
        }
        other => panic!("unexpected expert retirement outcome: {other:?}"),
    }
    let expert_retired = experts_session.retirement_observation().unwrap();
    assert_eq!(expert_retired.pending, 0);
    assert_eq!(expert_retired.completed_and_released, 1);
    assert!(expert_retired.is_clear());
    assert_eq!(expert_retirement.observation().unwrap().pending, 0);
    assert!(
        large_transfer
            .wait()
            .expect("wait expert large H2D")
            .completed
    );
    let mut large_source = large_source;
    let mut large_destination = large_destination;
    large_source.release().expect("release expert large source");
    large_destination
        .release()
        .expect("release expert large destination");
    let shutdown = experts_session.shutdown().expect("shutdown expert session");
    assert_eq!(shutdown.inflight_operations, 0);
    assert_eq!(shutdown.copied_bytes, 0);
    for mut owner in owners {
        owner.release().expect("release expert owner");
    }

    // ---- Paged KV async ----
    let layout = GpuPagedKvLayout {
        n_layer: 1,
        n_head: 4,
        n_head_kv: 2,
        head_dim_k: 16,
        head_dim_v: 16,
        block_tokens: 2,
        dtype_k: DType::F32,
        dtype_v: DType::F32,
    };
    let derived = layout.validate().expect("layout");
    let mut gpu = GpuPagedKv::open(&runtime, device, layout).expect("open paged KV");
    let owner_k = runtime
        .allocate_device(device, derived.block_bytes_k)
        .expect("k block");
    let owner_v = runtime
        .allocate_device(device, derived.block_bytes_v)
        .expect("v block");
    let host_zero = runtime
        .allocate_host_pinned(device, derived.block_bytes_k)
        .expect("zero host");
    host_zero
        .write_host(0, &vec![0u8; derived.block_bytes_k as usize])
        .expect("zero");
    upload(
        &runtime,
        &transfer_stream,
        &host_zero,
        &owner_k,
        &vec![0u8; derived.block_bytes_k as usize],
    );
    upload(
        &runtime,
        &transfer_stream,
        &host_zero,
        &owner_v,
        &vec![0u8; derived.block_bytes_v as usize],
    );
    let view_k = owner_k
        .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
        .expect("k view");
    let view_v = owner_v
        .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
        .expect("v view");
    gpu.register_block(
        view_k,
        view_v,
        GpuPagedKvBlockDescriptor::new(5001, 1, 42, 1, false),
    )
    .expect("register block");
    gpu.bind_sequence(0, 1, 0, &[42], 0).expect("bind sequence");

    let value = |layer: u32, pos: u32, h: u32, d: u32, salt: u32| -> f32 {
        let raw = (layer * 97 + pos * 53 + h * 29 + d * 17 + salt * 31) % 101;
        raw as f32 / 50.0 - 1.0
    };
    let backend = gpu.session().backend().clone();
    let positions = [0i32, 1];
    let store_k = Tensor::from_f32(
        &backend,
        &[16, 2, 2],
        &(0..2u32)
            .flat_map(|t| {
                (0..2u32).flat_map(move |h| (0..16u32).map(move |d| value(0, t, h, d, 0)))
            })
            .collect::<Vec<_>>(),
    )
    .expect("k tensor");
    let store_v = Tensor::from_f32(
        &backend,
        &[16, 2, 2],
        &(0..2u32)
            .flat_map(|t| {
                (0..2u32).flat_map(move |h| (0..16u32).map(move |d| value(0, t, h, d, 7)))
            })
            .collect::<Vec<_>>(),
    )
    .expect("v tensor");
    let store_op = gpu
        .store_layer_async(0, 0, &positions, &store_k, &store_v)
        .expect("async paged store");
    let before_store = gpu.block_observation(5001, 1).unwrap().observation;
    assert_eq!(
        before_store.write_count, 0,
        "paged async store write accounting must wait for completion"
    );
    assert_eq!(
        before_store.consume_count, 0,
        "paged async store enqueue must not increment consumption"
    );
    let mut retirement = GpuOwnerRetirementQueue::new();
    let retired = retirement
        .retire_async_operation(store_op)
        .expect("retire async paged store");
    assert!(matches!(
        retired,
        GpuOwnerRetirementOutcome::PendingOwnerThreadDrain
            | GpuOwnerRetirementOutcome::CompletedAndReleased
    ));
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        let observation = retirement
            .drain()
            .expect("drain owner-thread retirement queue");
        assert_eq!(
            observation.contract_version,
            GPU_OWNER_RETIREMENT_CONTRACT_VERSION
        );
        if observation.pending == 0 {
            assert_eq!(observation.completed_and_released, 1);
            assert_eq!(observation.failed_retained, 0);
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "paged async store did not retire after completion"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    let retired_shutdown: GpuOwnerRetirementObservation = retirement
        .try_shutdown()
        .expect("owner-thread retirement queue shutdown");
    assert_eq!(retired_shutdown.pending, 0);
    let after_store = gpu.block_observation(5001, 1).unwrap().observation;
    assert_eq!(after_store.write_count, positions.len() as u64);
    assert_eq!(after_store.consume_count, 0);
    gpu.bind_sequence(0, 2, 1, &[42], 2)
        .expect("update committed tokens");

    let scale = 1.0f32 / (16.0f32).sqrt();
    let q_positions = [1i32];
    let q_seq_ids = [0i32];
    let q_values: Vec<f32> = (0..4u32)
        .flat_map(|h| (0..16u32).map(move |d| value(0, 1, h, d, 13)))
        .collect();
    let q_tensor = Tensor::from_f32(&backend, &[16, 4, 1], &q_values).expect("q tensor");
    let mut attn_async = gpu
        .attn_layer_async(0, &q_tensor, &q_positions, &q_seq_ids, true, scale)
        .expect("async paged attention");
    assert_eq!(
        gpu.block_observation(5001, 1)
            .unwrap()
            .observation
            .read_count,
        0,
        "paged async attention read accounting must wait for completion"
    );
    assert_eq!(
        attn_async
            .wait_timeout(Duration::from_secs(10))
            .expect("attn wait_timeout"),
        GpuAsyncState::Completed
    );
    let after_attn = gpu.block_observation(5001, 1).unwrap().observation;
    assert_eq!(
        after_attn.read_count,
        2 * layout.n_head as u64,
        "completion promotes exact per-head reads"
    );
    assert_eq!(after_attn.consume_count, after_attn.read_count);
    assert_eq!(after_attn.write_count, positions.len() as u64);
    let attn_out = attn_async.wait().expect("attn output");
    let got = attn_out.to_vec_f32().expect("download attention");
    // CPU reference for one query token at position 1, causal over 2 tokens.
    let mut expected = vec![0.0f32; 4 * 16];
    let gqa = 4 / 2;
    for h in 0..4u32 {
        let h_kv = h / gqa;
        let mut scores = Vec::new();
        for pk in 0..2u32 {
            let mut dot = 0.0f32;
            for d in 0..16u32 {
                dot += q_values[(d + 16 * h) as usize] * value(0, pk, h_kv, d, 0);
            }
            scores.push(dot * scale);
        }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = scores.iter().map(|s| (s - max).exp()).sum();
        for d in 0..16u32 {
            let mut acc = 0.0f32;
            for pk in 0..2u32 {
                let w = (scores[pk as usize] - max).exp() / sum;
                acc += w * value(0, pk, h_kv, d, 7);
            }
            expected[(h * 16 + d) as usize] = acc;
        }
    }
    let diff = max_abs_diff(&got, &expected);
    assert!(diff <= 1e-4, "async paged attention parity diff={diff}");
    let state = gpu.state().expect("paged state");
    assert_eq!(state.registry.copied_bytes, 0);
    assert!(state.total_block_reads > 0);
    assert!(state.total_token_writes > 0);
    drop((attn_out, store_k, store_v, q_tensor));
    gpu.unbind_sequence(0, 2).expect("unbind sequence");
    let release = gpu.release_block(5001, 1).expect("release paged block");
    assert!(!release.deferred);
    let mut owner_k = owner_k;
    let mut owner_v = owner_v;
    let mut host_zero = host_zero;
    owner_k.release().expect("release k");
    owner_v.release().expect("release v");
    host_zero.release().expect("release zero host");
    let mut transfer_stream = transfer_stream;
    transfer_stream.release().expect("release transfer stream");
    runtime.shutdown().expect("runtime shutdown");
}

#[test]
#[ignore = "requires CUDA driver (libcuda.so) and a CUDA GPU"]
fn native_cuda_transfer_cancel_completion_race_and_abandon_contracts() {
    let (runtime, device) = mapped_cuda();
    let bytes = 64 * 1024usize;
    let data = (0..bytes)
        .map(|index| 17u8.wrapping_add((index as u8).wrapping_mul(13)))
        .collect::<Vec<_>>();
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("transfer stream");
    let source = runtime
        .allocate_host_pinned(device, bytes as u64)
        .expect("pinned source");
    let destination = runtime
        .allocate_device(device, bytes as u64)
        .expect("device destination");
    source.write_host(0, &data).expect("write source");
    let mut transfer = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&source, 0, &destination, 0, bytes as u64),
        )
        .expect("submit H2D");
    let fence = stream.record_fence().expect("completion fence");
    fence.wait().expect("wait completion fence directly");
    // The transfer handle itself has not been queried yet; request_cancel must
    // poll completion before deciding non-interruptibility.
    assert_eq!(
        transfer.request_cancel().unwrap(),
        GpuCancellationOutcome::CompletedBeforeCancellation
    );
    assert!(
        transfer
            .query()
            .unwrap()
            .expect("observed completed transfer")
            .completed
    );
    drop(transfer);

    // Abandon a genuinely pending large H2D copy. The provider worker keeps
    // endpoint references and memory retained until completion is proven.
    let large_bytes = 64 * 1024 * 1024usize;
    let large_data = vec![0x66u8; large_bytes];
    let mut large_source = runtime
        .allocate_host_pinned(device, large_bytes as u64)
        .expect("large pinned source");
    let mut large_destination = runtime
        .allocate_device(device, large_bytes as u64)
        .expect("large device destination");
    large_source
        .write_host(0, &large_data)
        .expect("write large source");
    let large_stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("large transfer stream");
    let mut large_transfer = runtime
        .submit_transfer(
            &large_stream,
            GpuTransferRequest::between(
                &large_source,
                0,
                &large_destination,
                0,
                large_bytes as u64,
            ),
        )
        .expect("submit large H2D");
    // Timeout/abandonment of a wait does not cancel native work; repeated
    // cancellation requests remain honest and non-destructive.
    assert!(matches!(
        large_transfer.wait_timeout(Duration::from_millis(1)),
        Err(GpuError::NotReady(_))
    ));
    assert_eq!(
        large_transfer.request_cancel().unwrap(),
        GpuCancellationOutcome::CancellationRequestedNotInterruptible
    );
    assert_eq!(
        large_transfer.request_cancel().unwrap(),
        GpuCancellationOutcome::CancellationRequestedNotInterruptible
    );
    assert_eq!(
        large_transfer.abandon().unwrap(),
        GpuCancellationOutcome::AbandonedPendingCompletion,
        "64 MiB H2D should still be pending at immediate abandon"
    );
    assert!(matches!(large_source.release(), Err(GpuError::Busy(_))));
    assert!(matches!(
        large_destination.release(),
        Err(GpuError::Busy(_))
    ));
    large_stream
        .synchronize()
        .expect("synchronize abandoned operation stream");
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        if large_source.info().unwrap().release_eligible
            && large_destination.info().unwrap().release_eligible
        {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "abandoned transfer resources were not released after completion"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    large_source.release().expect("release large source");
    large_destination
        .release()
        .expect("release large destination");
    let mut large_stream = large_stream;
    large_stream
        .release()
        .expect("release large transfer stream");

    let mut source = source;
    let mut destination = destination;
    source.release().expect("release source");
    destination.release().expect("release destination");
    let mut stream = stream;
    stream.release().expect("release stream");
    runtime
        .shutdown()
        .expect("shutdown after abandonment drain");
}

#[test]
#[ignore = "requires R13 CUDA-enabled native build (patch 0012), CUDA runtime libs and a physical GPU"]
fn native_cuda_owner_thread_retirement_pending_session_shutdown() {
    let (runtime, device) = mapped_cuda();
    let mut streaming = GpuDenseStreaming::open(&runtime, device).expect("open dense session");
    let transfer_stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("transfer stream");
    let (k, m, n) = (2048usize, 2048usize, 2048usize);
    let weight_len = k * m * 4;
    let host_weight = runtime
        .allocate_host_pinned(device, weight_len as u64)
        .expect("pinned weight");
    let device_weight = runtime
        .allocate_device(device, weight_len as u64)
        .expect("device weight");
    let weights: Vec<f32> = (0..k * m)
        .map(|index| ((index * 17 + 5) % 47) as f32 / 23.5 - 1.0)
        .collect();
    upload(
        &runtime,
        &transfer_stream,
        &host_weight,
        &device_weight,
        &f32_bytes(&weights),
    );
    let mut host_weight = host_weight;
    host_weight.release().expect("release weight upload host");
    let weight_view = device_weight
        .device_view(0, weight_len as u64, GpuMemoryAccess::ReadOnly)
        .expect("weight view");
    streaming
        .register_dense_buffer(
            weight_view,
            GpuDenseBufferDescriptor::f32_matrix(1, 1, "blk.0.attn_q.weight", [k, m]),
        )
        .expect("register dense buffer");
    streaming
        .bind_dense_resource(1, 1, 0)
        .expect("bind dense resource");
    let activation_values: Vec<f32> = (0..k * n)
        .map(|index| ((index * 13 + 3) % 41) as f32 / 20.5 - 1.0)
        .collect();
    let activation = Tensor::from_f32(streaming.session().backend(), &[k, n], &activation_values)
        .expect("activation tensor");

    // Hold the ggml compute stream behind a real pending 64 MiB transfer so
    // the async matmul completion fence must still be pending at retirement.
    let large_bytes = 64 * 1024 * 1024usize;
    let large_data = vec![0x5au8; large_bytes];
    let large_source = runtime
        .allocate_host_pinned(device, large_bytes as u64)
        .expect("large pinned source");
    let large_destination = runtime
        .allocate_device(device, large_bytes as u64)
        .expect("large device destination");
    large_source
        .write_host(0, &large_data)
        .expect("write large source");
    let large_transfer = runtime
        .submit_transfer(
            &transfer_stream,
            GpuTransferRequest::between(
                &large_source,
                0,
                &large_destination,
                0,
                large_bytes as u64,
            ),
        )
        .expect("submit large H2D");
    assert!(matches!(
        large_transfer.wait_timeout(Duration::from_millis(1)),
        Err(GpuError::NotReady(_))
    ));
    let transfer_fence = transfer_stream.record_fence().expect("transfer fence");
    streaming
        .session()
        .wait_for_fence(&transfer_fence)
        .expect("ggml stream waits on transfer fence");
    let async_tensor = streaming
        .matmul_bound_async(1, 1, &activation)
        .expect("async dense matmul behind transfer");

    let mut retirement = GpuOwnerRetirementQueue::new();
    assert_eq!(
        retirement
            .retire_async_tensor(async_tensor)
            .expect("retire pending async tensor"),
        GpuOwnerRetirementOutcome::PendingOwnerThreadDrain
    );
    assert_eq!(retirement.observation().unwrap().pending, 1);
    let session_retirement: GpuSessionRetirementObservation = streaming
        .retirement_observation()
        .expect("dense session retirement observation");
    assert_eq!(
        session_retirement.contract_version,
        GPU_SESSION_RETIREMENT_CONTRACT_VERSION
    );
    assert_eq!(session_retirement.pending, 1);
    assert!(!session_retirement.is_clear());
    assert!(!streaming.safety_observation().can_shutdown);

    // Release the dense resource while the retired handle is still pending;
    // the queue retains its operation/read leases and tensors.
    let (release, completion) = streaming
        .release_dense_resource_with_completion(1, 1)
        .expect("release dense resource with pending retired handle");
    assert!(release.deferred);
    assert_eq!(
        completion.query().state,
        forge_core::NativeStreamingReleaseState::ReleaseRequested
    );
    assert!(!completion.is_destroyed());
    assert_eq!(streaming.state().live_resources, 1);
    assert_eq!(streaming.state().destroyed_resources, 0);
    // Repeated retirement drain requests while pending are idempotent, and
    // repeated session shutdown attempts must refuse Busy without mutating the
    // session or releasing pending resources.
    assert_eq!(retirement.drain().unwrap().pending, 1);
    let pending_retirement = streaming.retirement_observation().unwrap();
    for _ in 0..3 {
        assert!(matches!(streaming.try_shutdown(), Err(GpuError::Busy(_))));
        assert_eq!(
            streaming.retirement_observation().unwrap(),
            pending_retirement
        );
        assert_eq!(streaming.state().live_resources, 1);
        assert_eq!(streaming.state().destroyed_resources, 0);
    }
    assert!(matches!(retirement.try_shutdown(), Err(GpuError::Busy(_))));
    assert!(!completion.is_destroyed());

    // Completing native work alone does not clear retirement ownership: the
    // queue must be drained on the owner thread before session shutdown can
    // succeed.
    streaming.synchronize().expect("synchronize dense backend");
    assert!(matches!(streaming.try_shutdown(), Err(GpuError::Busy(_))));
    assert!(!completion.is_destroyed());
    let drained = retirement.drain().expect("drain completed retired tensor");
    assert_eq!(drained.pending, 0);
    assert_eq!(drained.completed_and_released, 1);
    assert_eq!(drained.failed_retained, 0);
    assert!(completion.is_destroyed());
    let retired = streaming.retirement_observation().unwrap();
    assert_eq!(retired.pending, 0);
    assert_eq!(retired.completed_and_released, 1);
    assert!(retired.is_clear());
    let shutdown_state = streaming.try_shutdown().expect("shutdown dense session");
    assert_eq!(shutdown_state.live_resources, 0);
    assert_eq!(shutdown_state.destroyed_resources, 1);
    assert_eq!(shutdown_state.inflight_operations, 0);
    assert!(shutdown_state.shutdown);
    assert!(matches!(
        streaming.try_shutdown(),
        Err(GpuError::InvalidState(_))
    ));
    let shutdown = retirement
        .try_shutdown()
        .expect("shutdown empty retirement queue");
    assert_eq!(shutdown.completed_and_released, 1);

    assert!(large_transfer.wait().expect("wait large H2D").completed);
    let mut large_source = large_source;
    let mut large_destination = large_destination;
    large_source.release().expect("release large source");
    large_destination
        .release()
        .expect("release large destination");
    let mut device_weight = device_weight;
    device_weight.release().expect("release device weight");
    let mut transfer_stream = transfer_stream;
    transfer_stream.release().expect("release transfer stream");
    let stats = runtime.stats().expect("runtime stats");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("runtime shutdown");
}

#[test]
#[ignore = "requires R13 CUDA-enabled native build (patch 0012), CUDA runtime libs and a physical GPU"]
fn native_cuda_consuming_dense_shutdown_refuses_pending_retirement() {
    let (runtime, device) = mapped_cuda();
    let streaming = GpuDenseStreaming::open(&runtime, device).expect("open dense session");
    let wrapped = TestUnsafeSend(streaming);
    let wrapped = std::thread::scope(|scope| {
        scope
            .spawn(move || {
                let mut wrapped = wrapped;
                assert!(matches!(
                    wrapped.0.retirement_observation(),
                    Err(GpuError::InvalidState(_))
                ));
                assert!(matches!(
                    wrapped.0.try_shutdown(),
                    Err(GpuError::InvalidState(_))
                ));
                wrapped
            })
            .join()
            .expect("foreign session access thread")
    });
    let mut streaming = wrapped.0;
    let transfer_stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("transfer stream");
    let (k, m, n) = (2048usize, 2048usize, 2048usize);
    let weight_len = k * m * 4;
    let host_weight = runtime
        .allocate_host_pinned(device, weight_len as u64)
        .expect("pinned weight");
    let device_weight = runtime
        .allocate_device(device, weight_len as u64)
        .expect("device weight");
    let weights: Vec<f32> = (0..k * m)
        .map(|index| (index % 31) as f32 / 15.5 - 1.0)
        .collect();
    upload(
        &runtime,
        &transfer_stream,
        &host_weight,
        &device_weight,
        &f32_bytes(&weights),
    );
    let mut host_weight = host_weight;
    host_weight.release().expect("release weight upload host");
    let weight_view = device_weight
        .device_view(0, weight_len as u64, GpuMemoryAccess::ReadOnly)
        .expect("weight view");
    streaming
        .register_dense_buffer(
            weight_view,
            GpuDenseBufferDescriptor::f32_matrix(1, 1, "blk.0.attn_q.weight", [k, m]),
        )
        .expect("register dense buffer");
    streaming
        .bind_dense_resource(1, 1, 0)
        .expect("bind dense resource");
    let activation_values: Vec<f32> = (0..k * n)
        .map(|index| (index % 29) as f32 / 14.5 - 1.0)
        .collect();
    let activation = Tensor::from_f32(streaming.session().backend(), &[k, n], &activation_values)
        .expect("activation tensor");
    let large_bytes = 64 * 1024 * 1024usize;
    let large_data = vec![0x6bu8; large_bytes];
    let large_source = runtime
        .allocate_host_pinned(device, large_bytes as u64)
        .expect("large pinned source");
    let large_destination = runtime
        .allocate_device(device, large_bytes as u64)
        .expect("large device destination");
    large_source
        .write_host(0, &large_data)
        .expect("write large source");
    let large_transfer = runtime
        .submit_transfer(
            &transfer_stream,
            GpuTransferRequest::between(
                &large_source,
                0,
                &large_destination,
                0,
                large_bytes as u64,
            ),
        )
        .expect("submit large H2D");
    assert!(matches!(
        large_transfer.wait_timeout(Duration::from_millis(1)),
        Err(GpuError::NotReady(_))
    ));
    let transfer_fence = transfer_stream.record_fence().expect("transfer fence");
    streaming
        .session()
        .wait_for_fence(&transfer_fence)
        .expect("ggml stream waits on transfer fence");
    let async_tensor = streaming
        .matmul_bound_async(1, 1, &activation)
        .expect("async dense matmul behind transfer");
    let mut retirement = GpuOwnerRetirementQueue::new();
    assert_eq!(
        retirement
            .retire_async_tensor(async_tensor)
            .expect("retire pending tensor"),
        GpuOwnerRetirementOutcome::PendingOwnerThreadDrain
    );
    assert_eq!(streaming.retirement_observation().unwrap().pending, 1);

    // The consuming legacy shutdown signature must also refuse rather than
    // reporting success with pending associated retirement. Dropping the
    // consumed session does not drain the external queue; the queue outlives
    // the session and still owns the non-Send handle until drained.
    let error = streaming
        .shutdown()
        .expect_err("consuming shutdown must refuse pending retirement");
    assert!(matches!(error, GpuError::Busy(_)), "{error:?}");
    assert_eq!(retirement.observation().unwrap().pending, 1);
    assert!(large_transfer.wait().expect("wait large H2D").completed);
    let drained = retirement.drain().expect("drain retired tensor");
    assert_eq!(drained.pending, 0);
    assert_eq!(drained.completed_and_released, 1);
    assert_eq!(
        retirement
            .try_shutdown()
            .expect("shutdown queue after session drop")
            .total_retired,
        1
    );

    let mut large_source = large_source;
    let mut large_destination = large_destination;
    large_source.release().expect("release large source");
    large_destination
        .release()
        .expect("release large destination");
    let mut device_weight = device_weight;
    device_weight.release().expect("release device weight");
    let mut transfer_stream = transfer_stream;
    transfer_stream.release().expect("release transfer stream");
    let stats = runtime.stats().expect("runtime stats");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("runtime shutdown");
}
