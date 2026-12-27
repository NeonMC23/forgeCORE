//! Real CUDA external expert streaming validation (R12.3).
//!
//! Requires the CUDA-enabled native build with patches 0009/0010, matching
//! CUDA runtime libraries, a working NVIDIA driver and a physical CUDA GPU.
//! Ignored by default so CPU-only CI stays green. Run explicitly:
//!
//!   FORGE_LLAMA_DIR=/var/tmp/forge-toolchain/native-r1211 \
//!   FORGE_LLAMA_BUILD_DIR=build-cuda \
//!   cargo test -p forge-core --test cuda_expert_streaming_real --locked -- \
//!     --ignored --nocapture --test-threads=1

mod support;

use forge_core::model::set_log_quiet;
use forge_core::{
    BatchBuilder, Context, ContextOptions, DType, DeviceType, ExpertTensorKind, GpuBackend,
    GpuBuffer, GpuDeviceId, GpuError, GpuExpertBufferDescriptor, GpuExpertStreaming,
    GpuGgmlDeviceMappingState, GpuGgmlIntegrationStatus, GpuLayers, GpuMemoryAccess,
    GpuMemoryPlacement, GpuRuntime, GpuStream, GpuStreamKind, GpuTransferRequest, Model,
    ModelLoadMode, ModelOptions, NativeStreamingPlacement, NativeStreamingResourceRef, SplitMode,
    StreamingError, StreamingPlacement, StreamingResourceKind, Tensor,
};
use std::path::Path;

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

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

fn upload(
    runtime: &GpuRuntime,
    stream: &GpuStream,
    host: &GpuBuffer,
    device: &GpuBuffer,
    values: &[f32],
) {
    let bytes = f32_bytes(values);
    host.write_host(0, &bytes).expect("pinned host write");
    let transfer = runtime
        .submit_transfer(
            stream,
            GpuTransferRequest::between(host, 0, device, 0, bytes.len() as u64),
        )
        .expect("R12.0 H2D submit");
    let report = transfer.wait().expect("R12.0 H2D wait");
    assert!(report.completed);
    assert_eq!(report.byte_length, bytes.len() as u64);
}

fn upload_bytes(
    runtime: &GpuRuntime,
    stream: &GpuStream,
    host: &GpuBuffer,
    device: &GpuBuffer,
    bytes: &[u8],
) {
    host.write_host(0, bytes).expect("pinned host write");
    let transfer = runtime
        .submit_transfer(
            stream,
            GpuTransferRequest::between(host, 0, device, 0, bytes.len() as u64),
        )
        .expect("R12.0 H2D submit");
    let report = transfer.wait().expect("R12.0 H2D wait");
    assert!(report.completed);
    assert_eq!(report.byte_length, bytes.len() as u64);
}

fn cpu_mul_mat_id_reference(
    weights: &[Vec<f32>],
    ids: &[i32],
    n_expert_used: usize,
    n_tokens: usize,
    activation: &[f32],
    k: usize,
    m: usize,
) -> Vec<f32> {
    let mut output = vec![0.0f32; m * n_expert_used * n_tokens];
    for token in 0..n_tokens {
        for used in 0..n_expert_used {
            let expert = ids[token * n_expert_used + used] as usize;
            let weight = &weights[expert];
            for row in 0..m {
                let mut sum = 0.0f32;
                for col in 0..k {
                    sum += weight[row * k + col] * activation[token * k + col];
                }
                output[row + used * m + token * n_expert_used * m] = sum;
            }
        }
    }
    output
}

fn max_abs_diff(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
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

struct RegisteredExpert {
    id: u64,
    generation: u64,
    owner: GpuBuffer,
}

#[allow(clippy::too_many_arguments)]
fn register_experts(
    runtime: &GpuRuntime,
    stream: &GpuStream,
    session: &mut GpuExpertStreaming,
    device: GpuDeviceId,
    tensor_name: &str,
    layer: u32,
    k: usize,
    m: usize,
    weights: &[Vec<f32>],
) -> Vec<RegisteredExpert> {
    let n_expert = weights.len();
    let bytes = k * m * 4;
    let mut registered = Vec::new();
    for (expert, matrix) in weights.iter().enumerate() {
        let owner = runtime
            .allocate_device(device, bytes as u64)
            .expect("allocate external expert");
        assert_eq!(
            owner.info().unwrap().placement,
            GpuMemoryPlacement::DeviceLocal
        );
        let view = owner
            .device_view(0, bytes as u64, GpuMemoryAccess::ReadOnly)
            .expect("external expert view");
        let id = layer as u64 * 1000 + expert as u64 + 1;
        let observation = session
            .register_expert_buffer(
                view,
                GpuExpertBufferDescriptor::new(
                    id,
                    1,
                    tensor_name,
                    layer,
                    expert as u32,
                    n_expert as u32,
                    DType::F32,
                    [k, m],
                ),
            )
            .expect("register external expert");
        assert_eq!(observation.kind, StreamingResourceKind::Expert);
        assert_eq!(observation.resource_id, id);
        assert_eq!(observation.resource_generation, 1);
        assert_eq!(observation.expert, Some(expert as u32));
        assert_eq!(observation.layer, Some(layer));
        assert_eq!(observation.tensor_name.as_deref(), Some(tensor_name));
        assert_eq!(
            observation.placement,
            NativeStreamingPlacement::ExternalDevice
        );
        assert_eq!(observation.device, Some(device));
        assert!(observation.immutable);
        assert!(observation.direct_pointer_binding_verified);
        assert_eq!(observation.copied_bytes, 0);
        let mut host = runtime
            .allocate_host_pinned(device, bytes as u64)
            .expect("pinned expert upload");
        upload(runtime, stream, &host, &owner, matrix);
        host.release().expect("pinned upload release");
        registered.push(RegisteredExpert {
            id,
            generation: 1,
            owner,
        });
    }
    registered
}

#[test]
#[ignore = "requires R12.3 CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_external_mul_mat_id_consumption_and_dynamic_selection() {
    let (runtime, device) = mapped_cuda();
    let mut streaming = GpuExpertStreaming::open(&runtime, device).expect("open expert session");
    assert_eq!(streaming.backend_name(), "CUDA0");
    assert!(streaming.cuda_ordinal() >= 0);
    assert!(
        streaming
            .resource_contract()
            .explicit_non_owning_device_buffer_wrap
    );
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("R12 transfer stream");

    let (k, m, n_expert, n_tokens, n_used) = (16usize, 8usize, 4usize, 3usize, 2usize);
    let tensor_name = "blk.0.ffn_gate_exps.weight";
    let weights1 = weights_for(n_expert, k, m, 11);
    let mut experts = register_experts(
        &runtime,
        &stream,
        &mut streaming,
        device,
        tensor_name,
        0,
        k,
        m,
        &weights1,
    );
    let refs: Vec<NativeStreamingResourceRef> = experts
        .iter()
        .map(|expert| NativeStreamingResourceRef::new(expert.id, expert.generation))
        .collect();

    // Select experts 0 and 2 only; 1 and 3 remain unbound (bounded residency).
    let selected_group = [refs[0], refs[2]];
    let bind = streaming
        .bind_expert_group(tensor_name, &selected_group, 0)
        .expect("bind selected expert group");
    assert_eq!(bind.bound_count, 2);
    assert_eq!(bind.replaced_count, 0);
    assert_eq!(bind.removed_count, 0);
    assert_eq!(streaming.bound_expert_ids(tensor_name).unwrap(), vec![0, 2]);
    assert!(
        streaming
            .resource_observation(experts[0].id, 1)
            .unwrap()
            .bound
    );
    assert!(
        !streaming
            .resource_observation(experts[1].id, 1)
            .unwrap()
            .bound
    );
    assert!(
        streaming
            .resource_observation(experts[2].id, 1)
            .unwrap()
            .bound
    );
    assert!(
        !streaming
            .resource_observation(experts[3].id, 1)
            .unwrap()
            .bound
    );

    let activation1: Vec<f32> = (0..k * n_tokens)
        .map(|index| ((index * 19 + 7) % 43) as f32 / 21.5 - 1.0)
        .collect();
    let ids1 = [0i32, 2, 2, 0, 0, 2]; // token-major [n_tokens][n_used]
    let expected1 =
        cpu_mul_mat_id_reference(&weights1, &ids1, n_used, n_tokens, &activation1, k, m);
    let activation_tensor = Tensor::from_f32(
        streaming.session().backend(),
        &[k, 1, n_tokens],
        &activation1,
    )
    .expect("external expert activation");
    let output = streaming
        .mul_mat_id_selected(tensor_name, &activation_tensor, &ids1, n_used)
        .expect("native CUDA MUL_MAT_ID over selected external experts");
    let got = output.to_vec_f32().expect("download MUL_MAT_ID output");
    assert_eq!(output.shape(), &[m, n_used, n_tokens]);
    let diff = max_abs_diff(&got, &expected1);
    assert!(diff <= 1e-4, "MUL_MAT_ID parity diff={diff}");
    let obs0 = streaming.resource_observation(experts[0].id, 1).unwrap();
    let obs2 = streaming.resource_observation(experts[2].id, 1).unwrap();
    assert_eq!(obs0.consume_count, 1);
    assert_eq!(obs2.consume_count, 1);
    assert_eq!(obs0.read_count, 1);
    assert_eq!(obs2.read_count, 1);
    assert_eq!(obs0.copied_bytes, 0);
    assert_eq!(obs2.copied_bytes, 0);
    assert_eq!(
        streaming
            .resource_observation(experts[1].id, 1)
            .unwrap()
            .consume_count,
        0
    );
    assert_eq!(
        streaming
            .resource_observation(experts[3].id, 1)
            .unwrap()
            .consume_count,
        0
    );

    // Selecting an unbound expert must fail explicitly before native execution.
    let ids_missing = [0i32, 1, 2, 0, 0, 2];
    assert!(matches!(
        streaming.mul_mat_id_selected(tensor_name, &activation_tensor, &ids_missing, n_used),
        Err(GpuError::InvalidState(_))
    ));
    assert_eq!(
        streaming
            .resource_observation(experts[0].id, 1)
            .unwrap()
            .consume_count,
        1
    );
    assert_eq!(
        streaming
            .resource_observation(experts[1].id, 1)
            .unwrap()
            .consume_count,
        0
    );

    // In-place update of an already-registered external allocation; no
    // rebinding. A copied/stale substitute would fail this parity check.
    let weights2 = weights_for(n_expert, k, m, 47);
    for expert in 0..n_expert {
        let mut host = runtime
            .allocate_host_pinned(device, (k * m * 4) as u64)
            .unwrap();
        upload(
            &runtime,
            &stream,
            &host,
            &experts[expert].owner,
            &weights2[expert],
        );
        host.release().unwrap();
    }
    let expected2 =
        cpu_mul_mat_id_reference(&weights2, &ids1, n_used, n_tokens, &activation1, k, m);
    let output2 = streaming
        .mul_mat_id_selected(tensor_name, &activation_tensor, &ids1, n_used)
        .expect("MUL_MAT_ID after in-place expert update");
    let got2 = output2.to_vec_f32().unwrap();
    let diff2 = max_abs_diff(&got2, &expected2);
    assert!(diff2 <= 1e-4, "in-place MUL_MAT_ID parity diff={diff2}");
    assert!(max_abs_diff(&got2, &expected1) > 1e-2);
    assert_eq!(
        streaming
            .resource_observation(experts[0].id, 1)
            .unwrap()
            .consume_count,
        2
    );
    assert_eq!(
        streaming
            .resource_observation(experts[2].id, 1)
            .unwrap()
            .consume_count,
        2
    );

    // Atomic group replacement with a different selected expert pair [1,3].
    let replacement = [refs[1], refs[3]];
    let pre_generation = bind.binding_generation;
    let stale = streaming.bind_expert_group(tensor_name, &replacement, pre_generation + 1);
    assert!(matches!(stale, Err(GpuError::StaleGeneration(_))));
    assert_eq!(streaming.bound_expert_ids(tensor_name).unwrap(), vec![0, 2]);
    assert!(matches!(runtime.shutdown(), Err(GpuError::Busy(_))));
    let replaced = streaming
        .bind_expert_group(tensor_name, &replacement, pre_generation)
        .expect("replace selected expert group atomically");
    assert_eq!(replaced.bound_count, 2);
    assert_eq!(replaced.replaced_count, 0);
    assert_eq!(replaced.removed_count, 2);
    assert_eq!(streaming.bound_expert_ids(tensor_name).unwrap(), vec![1, 3]);
    // Failed group validation leaves the previous group intact.
    let bad_group = [refs[0], NativeStreamingResourceRef::new(9999, 1)];
    assert!(streaming
        .bind_expert_group(tensor_name, &bad_group, replaced.binding_generation)
        .is_err());
    assert_eq!(streaming.bound_expert_ids(tensor_name).unwrap(), vec![1, 3]);

    let ids3 = [1i32, 3, 3, 1, 1, 3];
    let expected3 =
        cpu_mul_mat_id_reference(&weights2, &ids3, n_used, n_tokens, &activation1, k, m);
    let output3 = streaming
        .mul_mat_id_selected(tensor_name, &activation_tensor, &ids3, n_used)
        .expect("MUL_MAT_ID replacement group");
    let got3 = output3.to_vec_f32().unwrap();
    let diff3 = max_abs_diff(&got3, &expected3);
    assert!(diff3 <= 1e-4, "replacement MUL_MAT_ID parity diff={diff3}");
    assert_eq!(
        streaming
            .resource_observation(experts[1].id, 1)
            .unwrap()
            .consume_count,
        1
    );
    assert_eq!(
        streaming
            .resource_observation(experts[3].id, 1)
            .unwrap()
            .consume_count,
        1
    );
    assert_eq!(
        streaming
            .resource_observation(experts[0].id, 1)
            .unwrap()
            .consume_count,
        2
    );
    assert_eq!(
        streaming
            .resource_observation(experts[2].id, 1)
            .unwrap()
            .consume_count,
        2
    );

    // Release while outputs retain the bound expert tensor history: deferred.
    let pre_destroyed = streaming.state().destroyed_resources;
    let inflight = streaming
        .acquire_operation_lease(&replacement)
        .expect("expert operation lease");
    let release = streaming
        .release_expert_resource(experts[1].id, 1)
        .expect("release bound expert while in flight");
    assert!(release.deferred);
    assert!(release.was_bound);
    assert_eq!(streaming.bound_expert_ids(tensor_name).unwrap(), vec![3]);
    assert_eq!(streaming.state().inflight_operations, 1);
    assert_eq!(streaming.state().destroyed_resources, pre_destroyed);
    drop(inflight);
    assert_eq!(streaming.state().inflight_operations, 0);
    assert_eq!(
        streaming.state().destroyed_resources,
        pre_destroyed,
        "output tensor history must retain the released expert payload"
    );

    // Drop outputs and remaining resources; cleanup must reach zero.
    drop((output, output2, output3, activation_tensor));
    assert_eq!(streaming.state().destroyed_resources, pre_destroyed + 1);
    for idx in [0usize, 2, 3] {
        let outcome = streaming
            .release_expert_resource(experts[idx].id, 1)
            .expect("release remaining expert");
        assert!(!outcome.deferred);
    }
    let shutdown = streaming.shutdown().expect("expert session shutdown");
    assert_eq!(shutdown.live_resources, 0);
    assert_eq!(shutdown.inflight_operations, 0);
    assert_eq!(shutdown.copied_bytes, 0);
    assert!(shutdown.shutdown);
    for expert in &mut experts {
        assert_eq!(expert.owner.info().unwrap().view_count, 0);
        expert.owner.release().expect("release expert owner");
    }
    drop(stream);
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime
        .shutdown()
        .expect("runtime shutdown after expert cleanup");
}

#[derive(Debug)]
struct ModelTensorBinding {
    name: String,
    refs: Vec<NativeStreamingResourceRef>,
}

fn decode_tokens(context: &mut Context, vocab: u32, tokens: &[u32]) -> Vec<f32> {
    let mut builder = BatchBuilder::new(vocab);
    for (index, token) in tokens.iter().enumerate() {
        builder
            .push(*token, index as u32, index + 1 == tokens.len())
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

#[test]
#[ignore = "requires R12.3 CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_model_external_experts_real_qwen2moe() {
    let path = support::fixture_path("FORGE_TEST_MODEL_QWEN2MOE", support::TINY_QWEN2MOE);
    let gpu = forge_core::enumerate_devices()
        .into_iter()
        .find(|device| matches!(device.device_type, DeviceType::Gpu | DeviceType::Igpu))
        .expect("CUDA GPU device");
    let tokens = [1u32, 2u32];

    let cpu_model = load_model(&path, None);
    let mut cpu_context = Context::open(&cpu_model, &context_options()).expect("CPU context");
    let cpu_logits = decode_tokens(&mut cpu_context, cpu_model.vocab_size().unwrap(), &tokens);

    let gpu_model = load_model(&path, Some(gpu));
    assert!(
        gpu_model.effective_gpu_layers().unwrap() > 0,
        "model must be GPU-offloaded for model-level CUDA expert streaming"
    );
    let mut gpu_normal_context =
        Context::open(&gpu_model, &context_options()).expect("normal GPU context");
    let normal_logits = decode_tokens(
        &mut gpu_normal_context,
        gpu_model.vocab_size().unwrap(),
        &tokens,
    );

    let (runtime, device) = mapped_cuda();
    let mut streaming_context =
        Context::open(&gpu_model, &context_options()).expect("streaming GPU context");
    streaming_context
        .gpu_expert_streaming_open(&runtime, device)
        .expect("open model GPU expert streaming");
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("R12 transfer stream");

    let expert_tensors: Vec<_> = gpu_model
        .expert_tensors()
        .expect("expert tensors")
        .into_iter()
        .filter(|tensor| tensor.kind == ExpertTensorKind::Routed)
        .collect();
    assert_eq!(
        expert_tensors.len(),
        6,
        "two MoE layers x three routed tensors"
    );
    let mut owners: Vec<GpuBuffer> = Vec::new();
    let mut owner_sizes: Vec<usize> = Vec::new();
    let mut bindings = Vec::new();
    let mut next_resource_id = 1u64;
    for tensor in &expert_tensors {
        let layer = tensor.layer.expect("routed tensor layer");
        assert_eq!(tensor.n_expert, 4);
        let dtype = DType::from_ggml(tensor.tensor_type).expect("dtype");
        assert_eq!(dtype, DType::F32);
        let shape = [tensor.ne[0] as usize, tensor.ne[1] as usize];
        let slice_bytes = tensor.slice_bytes as usize;
        assert_eq!(slice_bytes, shape[0] * shape[1] * 4);
        assert_eq!(
            tensor.tensor_bytes as usize,
            slice_bytes * tensor.n_expert as usize
        );
        let mut full_bytes = vec![0u8; tensor.tensor_bytes as usize];
        gpu_model
            .read_tensor_bytes(&tensor.name, 0, &mut full_bytes)
            .expect("read real model expert tensor");
        let mut refs = Vec::new();
        for expert in 0..tensor.n_expert {
            let owner = runtime
                .allocate_device(device, slice_bytes as u64)
                .expect("allocate external expert slice");
            let view = owner
                .device_view(0, slice_bytes as u64, GpuMemoryAccess::ReadOnly)
                .expect("external expert view");
            let resource_id = next_resource_id;
            next_resource_id += 1;
            let observation = streaming_context
                .gpu_expert_register_buffer(
                    view,
                    GpuExpertBufferDescriptor::new(
                        resource_id,
                        1,
                        &tensor.name,
                        layer,
                        expert,
                        tensor.n_expert,
                        dtype,
                        shape,
                    ),
                )
                .expect("register model external expert");
            assert_eq!(observation.kind, StreamingResourceKind::Expert);
            assert_eq!(
                observation.placement,
                NativeStreamingPlacement::ExternalDevice
            );
            assert_eq!(observation.device, Some(device));
            assert!(observation.direct_pointer_binding_verified);
            assert_eq!(observation.copied_bytes, 0);
            let mut host = runtime
                .allocate_host_pinned(device, slice_bytes as u64)
                .expect("pinned expert host upload");
            let start = expert as usize * slice_bytes;
            upload_bytes(
                &runtime,
                &stream,
                &host,
                &owner,
                &full_bytes[start..start + slice_bytes],
            );
            host.release().expect("pinned host release");
            refs.push(NativeStreamingResourceRef::new(resource_id, 1));
            owners.push(owner);
            owner_sizes.push(slice_bytes);
        }
        let bind = streaming_context
            .gpu_expert_bind_group(&tensor.name, &refs, 0)
            .expect("bind real model expert group");
        assert_eq!(bind.bound_count, 4);
        bindings.push(ModelTensorBinding {
            name: tensor.name.clone(),
            refs,
        });
    }
    let before = streaming_context.gpu_expert_resources().unwrap();
    assert_eq!(before.len(), 24);
    assert!(before.iter().all(|observation| observation.bound));
    assert!(before
        .iter()
        .all(|observation| observation.placement == NativeStreamingPlacement::ExternalDevice));
    assert!(before
        .iter()
        .all(|observation| observation.copied_bytes == 0));
    assert!(before
        .iter()
        .all(|observation| observation.consume_count == 0));

    let streamed_logits = decode_tokens(
        &mut streaming_context,
        gpu_model.vocab_size().unwrap(),
        &tokens,
    );
    let diff_gpu = max_abs_diff(&streamed_logits, &normal_logits);
    let diff_cpu = max_abs_diff(&streamed_logits, &cpu_logits);
    assert!(
        diff_gpu <= 1e-4,
        "model external expert logits differ from normal GPU baseline: {diff_gpu}"
    );
    assert!(
        diff_cpu <= 1e-3,
        "model external expert logits differ from CPU baseline: {diff_cpu}"
    );
    let after = streaming_context.gpu_expert_resources().unwrap();
    let consumed_resources = after
        .iter()
        .filter(|observation| observation.consume_count > 0)
        .count();
    let total_consumed: u64 = after
        .iter()
        .map(|observation| observation.consume_count)
        .sum();
    assert!(
        consumed_resources > 0,
        "no external expert was natively consumed"
    );
    assert!(total_consumed > 0);
    assert!(after
        .iter()
        .all(|observation| observation.copied_bytes == 0));
    let native_resources = streaming_context
        .streaming_resources(Some(StreamingResourceKind::Expert))
        .expect("native streaming resources");
    assert_eq!(native_resources.len(), 24);
    assert!(native_resources
        .iter()
        .all(|observation| observation.placement == StreamingPlacement::ExternalDevice));
    let native_consumed: u64 = native_resources
        .iter()
        .map(|observation| observation.consume_count)
        .sum();
    assert_eq!(native_consumed, total_consumed);
    assert_eq!(
        streaming_context
            .gpu_expert_state()
            .unwrap()
            .total_consumptions,
        total_consumed
    );

    // Overwrite every external routed-expert allocation in place with a
    // deterministic finite pattern. Model-owned weights are untouched: changed
    // logits prove native CUDA MUL_MAT_ID read the external allocations
    // themselves (no hidden fallback/copy).
    let pattern_unit = 0.5f32.to_ne_bytes();
    for (owner, size) in owners.iter_mut().zip(owner_sizes.iter()) {
        let mut pattern = Vec::with_capacity(*size);
        while pattern.len() < *size {
            pattern.extend_from_slice(&pattern_unit);
        }
        pattern.truncate(*size);
        let mut host = runtime
            .allocate_host_pinned(device, *size as u64)
            .expect("mutated host");
        upload_bytes(&runtime, &stream, &host, owner, &pattern);
        host.release().unwrap();
    }
    streaming_context.memory().unwrap().clear(true);
    let corrupted_logits = decode_tokens(
        &mut streaming_context,
        gpu_model.vocab_size().unwrap(),
        &tokens,
    );
    let diff_corrupt = max_abs_diff(&corrupted_logits, &normal_logits);
    assert!(
        diff_corrupt > 1e-2,
        "overwriting external experts did not change logits: {diff_corrupt}"
    );
    let after_corrupt = streaming_context.gpu_expert_resources().unwrap();
    let total_consumed_corrupt: u64 = after_corrupt
        .iter()
        .map(|observation| observation.consume_count)
        .sum();
    assert!(total_consumed_corrupt > total_consumed);
    assert!(after_corrupt
        .iter()
        .all(|observation| observation.copied_bytes == 0));

    // Bounded replacement at model level must clear omitted native slots so
    // the excluded external resources can be released without a native busy
    // state or stale tensor->expert_data pointers.
    let replaced = bindings.remove(0);
    let subset = replaced.refs[..2].to_vec();
    let replace_outcome = streaming_context
        .gpu_expert_bind_group(&replaced.name, &subset, 0)
        .expect("model-level bounded replacement");
    assert_eq!(replace_outcome.bound_count, 2);
    assert_eq!(replace_outcome.removed_count, 2);
    assert_eq!(
        streaming_context
            .gpu_expert_bound_ids(&replaced.name)
            .expect("model bound ids after replacement"),
        vec![0, 1]
    );
    for excluded in &replaced.refs[2..] {
        let outcome = streaming_context
            .gpu_expert_release_buffer(excluded.resource_id, excluded.resource_generation)
            .expect("release excluded model expert");
        assert!(!outcome.was_bound);
    }
    bindings.push(ModelTensorBinding {
        name: replaced.name,
        refs: subset,
    });

    for binding in bindings.iter().rev() {
        streaming_context
            .gpu_expert_unbind_group(&binding.name, &binding.refs, 0)
            .expect("unbind model expert group");
    }
    for binding in &bindings {
        for reference in &binding.refs {
            let outcome = streaming_context
                .gpu_expert_release_buffer(reference.resource_id, reference.resource_generation)
                .expect("release model expert");
            assert!(!outcome.was_bound);
        }
    }
    let state = streaming_context.gpu_expert_state().unwrap();
    assert_eq!(state.live_resources, 0);
    assert_eq!(state.bound_resources, 0);
    assert_eq!(state.total_consumptions, total_consumed_corrupt);
    assert_eq!(state.copied_bytes, 0);
    assert_eq!(state.destroyed_resources, 24);
    for (owner, _) in owners.iter_mut().zip(owner_sizes.iter()) {
        assert_eq!(owner.info().unwrap().view_count, 0);
        owner.release().expect("release expert owner");
    }
    drop(stream);
    drop(streaming_context);
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime
        .shutdown()
        .expect("runtime shutdown after model proof");
    println!(
        "model CUDA expert streaming OK: tensors=6 experts=24 consumed_resources={consumed_resources} native_consumptions={total_consumed} corrupted_consumptions={total_consumed_corrupt} parity_gpu={diff_gpu} parity_cpu={diff_cpu} corrupted_logit_diff={diff_corrupt}"
    );
}

#[test]
#[ignore = "requires R12.3 CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_external_experts_shared_sessions_validation_and_release() {
    let (runtime, device) = mapped_cuda();
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("transfer stream");
    let mut session_a = GpuExpertStreaming::open(&runtime, device).expect("session A");
    let mut session_b = GpuExpertStreaming::open(&runtime, device).expect("session B");
    let (k, m, n_expert, n_used) = (8usize, 4usize, 2usize, 2usize);
    let tensor_name = "blk.1.ffn_up_exps.weight";
    let weights = weights_for(n_expert, k, m, 5);
    let bytes = k * m * 4;
    let mut owners = Vec::new();
    let mut refs_a = Vec::new();
    let mut refs_b = Vec::new();
    for (expert, matrix) in weights.iter().enumerate() {
        let owner = runtime
            .allocate_device(device, bytes as u64)
            .expect("shared owner");
        let view_a = owner
            .device_view(0, bytes as u64, GpuMemoryAccess::ReadOnly)
            .unwrap();
        let view_b = owner
            .device_view(0, bytes as u64, GpuMemoryAccess::ReadOnly)
            .unwrap();
        assert_eq!(owner.info().unwrap().view_count, 2);
        let id = expert as u64 + 1;
        let desc = GpuExpertBufferDescriptor::new(
            id,
            1,
            tensor_name,
            1,
            expert as u32,
            n_expert as u32,
            DType::F32,
            [k, m],
        );
        let obs_a = session_a
            .register_expert_buffer(view_a, desc.clone())
            .expect("register session A view");
        let obs_b = session_b
            .register_expert_buffer(view_b, desc)
            .expect("register session B view");
        assert!(obs_a.direct_pointer_binding_verified);
        assert!(obs_b.direct_pointer_binding_verified);
        assert_eq!(obs_a.device, Some(device));
        let mut host = runtime
            .allocate_host_pinned(device, bytes as u64)
            .expect("pinned upload");
        upload(&runtime, &stream, &host, &owner, matrix);
        host.release().unwrap();
        refs_a.push(NativeStreamingResourceRef::new(id, 1));
        refs_b.push(NativeStreamingResourceRef::new(id, 1));
        owners.push(owner);
    }
    let bind_a = session_a
        .bind_expert_group(tensor_name, &refs_a, 0)
        .unwrap();
    let bind_b = session_b
        .bind_expert_group(tensor_name, &refs_b, 0)
        .unwrap();
    assert_eq!(bind_a.bound_count, 2);
    assert_eq!(bind_b.bound_count, 2);
    let activation_values: Vec<f32> = (0..k)
        .map(|index| ((index * 17 + 3) % 31) as f32 / 15.5 - 1.0)
        .collect();
    let ids = [0i32, 1];
    let expected = cpu_mul_mat_id_reference(&weights, &ids, n_used, 1, &activation_values, k, m);
    let activation = Tensor::from_f32(
        session_a.session().backend(),
        &[k, 1, 1],
        &activation_values,
    )
    .unwrap();
    let activation_b = Tensor::from_f32(
        session_b.session().backend(),
        &[k, 1, 1],
        &activation_values,
    )
    .unwrap();
    let output_a = session_a
        .mul_mat_id_selected(tensor_name, &activation, &ids, n_used)
        .expect("session A MUL_MAT_ID");
    let output_b = session_b
        .mul_mat_id_selected(tensor_name, &activation_b, &ids, n_used)
        .expect("session B MUL_MAT_ID");
    let got_a = output_a.to_vec_f32().unwrap();
    let got_b = output_b.to_vec_f32().unwrap();
    assert!(max_abs_diff(&got_a, &expected) <= 1e-4);
    assert!(max_abs_diff(&got_b, &expected) <= 1e-4);
    assert!(max_abs_diff(&got_a, &got_b) <= 1e-6);
    assert_eq!(
        session_a.resource_observation(1, 1).unwrap().consume_count,
        1
    );
    assert_eq!(
        session_b.resource_observation(2, 1).unwrap().consume_count,
        1
    );

    // Releasing session A resources must not invalidate session B's shared
    // immutable expert allocations (R12 owner views keep the allocation).
    drop(output_a);
    for reference in &refs_a {
        let outcome = session_a
            .release_expert_resource(reference.resource_id, 1)
            .expect("release session A expert");
        assert!(outcome.was_bound);
    }
    let shutdown_a = session_a.shutdown().expect("shutdown session A");
    assert_eq!(shutdown_a.live_resources, 0);
    for owner in &owners {
        assert_eq!(owner.info().unwrap().view_count, 1);
    }
    let output_b2 = session_b
        .mul_mat_id_selected(tensor_name, &activation_b, &ids, n_used)
        .expect("session B MUL_MAT_ID after session A release");
    assert!(max_abs_diff(&output_b2.to_vec_f32().unwrap(), &expected) <= 1e-4);
    assert_eq!(
        session_b.resource_observation(1, 1).unwrap().consume_count,
        2
    );
    drop((output_b, output_b2, activation, activation_b));
    for reference in &refs_b {
        session_b
            .release_expert_resource(reference.resource_id, 1)
            .expect("release session B expert");
    }
    let shutdown_b = session_b.shutdown().expect("shutdown session B");
    assert_eq!(shutdown_b.live_resources, 0);
    assert_eq!(shutdown_b.copied_bytes, 0);
    for owner in &mut owners {
        assert_eq!(owner.info().unwrap().view_count, 0);
        owner.release().expect("release shared owner");
    }

    // Validation errors must reject before native state changes.
    let mut session = GpuExpertStreaming::open(&runtime, device).expect("validation session");
    let info = runtime.allocate_device(device, 512).unwrap();
    let view = info.device_view(0, 512, GpuMemoryAccess::ReadOnly).unwrap();
    let desc = GpuExpertBufferDescriptor::new(
        41,
        1,
        "blk.0.ffn_gate_exps.weight",
        0,
        0,
        4,
        DType::F32,
        [8, 4],
    );
    session
        .register_expert_buffer(view, desc.clone())
        .expect("baseline validation resource");
    // Duplicate tensor metadata mismatches.
    let view = info.device_view(0, 512, GpuMemoryAccess::ReadOnly).unwrap();
    let mut mismatch = desc.clone();
    mismatch.resource_id = 42;
    mismatch.expert = 1;
    mismatch.n_expert = 8;
    assert!(matches!(
        session.register_expert_buffer(view, mismatch),
        Err(GpuError::InvalidArgument(_))
    ));
    // Unsupported layout/name/dtype/kind and bounds.
    for (bad, expected_invalid) in [
        (
            {
                let mut d = desc.clone();
                d.resource_id = 43;
                d.tensor_name = "blk.0.ffn_gate.weight".to_string();
                d
            },
            true,
        ),
        (
            {
                let mut d = desc.clone();
                d.resource_id = 44;
                d.layer = 1;
                d
            },
            true,
        ),
        (
            {
                let mut d = desc.clone();
                d.resource_id = 45;
                d.expert = 4;
                d
            },
            true,
        ),
        (
            {
                let mut d = desc.clone();
                d.resource_id = 46;
                d.immutable = false;
                d
            },
            true,
        ),
        (
            {
                let mut d = desc.clone();
                d.resource_id = 47;
                d.dtype = DType::Q4_0;
                d
            },
            true,
        ),
        (
            {
                let mut d = desc.clone();
                d.resource_id = 48;
                d.shape = [16, 4];
                d
            },
            true,
        ),
    ] {
        let view = info.device_view(0, 512, GpuMemoryAccess::ReadOnly).unwrap();
        let error = session
            .register_expert_buffer(view, bad)
            .expect_err("invalid descriptor must be rejected");
        assert!(expected_invalid);
        match error {
            GpuError::Unsupported(_) | GpuError::InvalidArgument(_) => {}
            other => panic!("unexpected validation error: {other:?}"),
        }
    }
    // Buffer too small for the declared slice metadata.
    let too_small = info.device_view(0, 64, GpuMemoryAccess::ReadOnly).unwrap();
    let mut short = desc.clone();
    short.resource_id = 49;
    short.expert = 1;
    assert!(matches!(
        session.register_expert_buffer(too_small, short),
        Err(GpuError::SizeMismatch(_))
    ));
    // Misaligned external pointer.
    let misaligned = info
        .device_view(64, 128, GpuMemoryAccess::ReadOnly)
        .unwrap();
    let mut aligned_bad = desc.clone();
    aligned_bad.resource_id = 50;
    aligned_bad.expert = 1;
    assert!(matches!(
        session.register_expert_buffer(misaligned, aligned_bad),
        Err(GpuError::Misaligned(_))
    ));
    // Duplicate resource id.
    let view = info.device_view(0, 512, GpuMemoryAccess::ReadOnly).unwrap();
    let mut duplicate = desc.clone();
    duplicate.expert = 1;
    assert!(matches!(
        session.register_expert_buffer(view, duplicate),
        Err(GpuError::InvalidArgument(_))
    ));
    // Bad selection / binding failures.
    session
        .bind_expert_group(
            "blk.0.ffn_gate_exps.weight",
            &[NativeStreamingResourceRef::new(41, 1)],
            0,
        )
        .unwrap();
    let activation_2 =
        Tensor::from_f32(session.session().backend(), &[8, 1, 2], &[0.0; 16]).unwrap();
    assert!(matches!(
        session.mul_mat_id_selected(
            "blk.0.ffn_gate_exps.weight",
            &activation_2,
            &[0, 0, 1, 0],
            2
        ),
        Err(GpuError::InvalidArgument(_))
    ));
    assert!(matches!(
        session.mul_mat_id_selected(
            "blk.0.ffn_gate_exps.weight",
            &activation_2,
            &[0, 1, 1, 0],
            2
        ),
        Err(GpuError::InvalidState(_))
    ));
    assert_eq!(
        session.resource_observation(41, 1).unwrap().consume_count,
        0
    );
    assert!(session.release_expert_resource(41, 1).is_ok());
    assert!(session.release_expert_resource(41, 1).is_err());
    assert_eq!(session.state().live_resources, 0);
    let final_state = session.shutdown().expect("validation session shutdown");
    assert_eq!(final_state.bound_resources, 0);
    assert_eq!(final_state.copied_bytes, 0);
    assert_eq!(info.info().unwrap().view_count, 0);
    let mut info = info;
    info.release().expect("validation owner release");
    drop(stream);
    assert!(runtime.shutdown().is_ok());
}

#[allow(clippy::too_many_arguments)]
fn run_model_release_sync_case(
    runtime: &GpuRuntime,
    device: GpuDeviceId,
    stream: &GpuStream,
    model: &Model,
    tensor_name: &str,
    layer: u32,
    n_expert: u32,
    dtype: DType,
    shape: [usize; 2],
    slice_bytes: usize,
    full_bytes: &[u8],
    base_resource_id: u64,
    with_completion: bool,
) {
    let mut context = Context::open(model, &context_options()).expect("GPU model context");
    context
        .gpu_expert_streaming_open(runtime, device)
        .expect("open model GPU expert streaming");
    let mut owners = Vec::new();
    let mut refs = Vec::new();
    for expert in 0..n_expert {
        let owner = runtime
            .allocate_device(device, slice_bytes as u64)
            .expect("allocate external expert slice");
        let view = owner
            .device_view(0, slice_bytes as u64, GpuMemoryAccess::ReadOnly)
            .expect("external expert read-only view");
        let resource_id = base_resource_id + u64::from(expert);
        let observation = context
            .gpu_expert_register_buffer(
                view,
                GpuExpertBufferDescriptor::new(
                    resource_id,
                    1,
                    tensor_name,
                    layer,
                    expert,
                    n_expert,
                    dtype,
                    shape,
                ),
            )
            .expect("register model external expert");
        assert!(observation.direct_pointer_binding_verified);
        assert_eq!(observation.copied_bytes, 0);
        let mut host = runtime
            .allocate_host_pinned(device, slice_bytes as u64)
            .expect("pinned expert host upload");
        let start = expert as usize * slice_bytes;
        upload_bytes(
            runtime,
            stream,
            &host,
            &owner,
            &full_bytes[start..start + slice_bytes],
        );
        host.release().expect("pinned host release");
        refs.push(NativeStreamingResourceRef::new(resource_id, 1));
        owners.push(owner);
    }
    context
        .gpu_expert_bind_group(tensor_name, &refs, 0)
        .expect("bind model expert group");
    let _logits = decode_tokens(&mut context, model.vocab_size().unwrap(), &[1, 2]);
    // Deliberately do not query `gpu_expert_resources`/`gpu_expert_state`
    // between decode and release. Native unregister must not discard the
    // native consumption counters before they are synchronized.
    context
        .gpu_expert_unbind_group(tensor_name, &refs, 0)
        .expect("unbind model expert group");
    let mut completions = Vec::new();
    for reference in &refs {
        if with_completion {
            let (outcome, completion) = context
                .gpu_expert_release_buffer_with_completion(
                    reference.resource_id,
                    reference.resource_generation,
                )
                .expect("release model expert with completion");
            assert!(!outcome.was_bound);
            assert!(
                completion.is_destroyed(),
                "unretained model expert payload should destroy immediately"
            );
            completions.push(completion);
        } else {
            let outcome = context
                .gpu_expert_release_buffer(reference.resource_id, reference.resource_generation)
                .expect("release model expert");
            assert!(!outcome.was_bound);
        }
    }
    let state = context.gpu_expert_state().expect("model expert state");
    assert!(
        state.total_consumptions > 0,
        "native CUDA consumption counts were lost when releasing before an observation query (with_completion={with_completion})"
    );
    assert_eq!(state.live_resources, 0);
    assert_eq!(state.bound_resources, 0);
    assert_eq!(state.copied_bytes, 0);
    for owner in &mut owners {
        assert_eq!(owner.info().unwrap().view_count, 0);
    }
    for mut owner in owners {
        owner.release().expect("release external expert owner");
    }
    drop(completions);
    drop(context);
}

#[test]
#[ignore = "requires R12.3 CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_model_external_experts_release_syncs_native_consumption_counts() {
    let path = support::fixture_path("FORGE_TEST_MODEL_QWEN2MOE", support::TINY_QWEN2MOE);
    let gpu = forge_core::enumerate_devices()
        .into_iter()
        .find(|device| matches!(device.device_type, DeviceType::Gpu | DeviceType::Igpu))
        .expect("CUDA GPU device");
    let gpu_model = load_model(&path, Some(gpu));
    let (runtime, device) = mapped_cuda();
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("R12 transfer stream");
    let tensor = gpu_model
        .expert_tensors()
        .expect("expert tensors")
        .into_iter()
        .find(|tensor| {
            tensor.kind == ExpertTensorKind::Routed
                && tensor.layer == Some(0)
                && tensor.n_expert > 0
        })
        .expect("layer-0 routed expert tensor");
    let layer = tensor.layer.expect("routed tensor layer");
    let dtype = DType::from_ggml(tensor.tensor_type).expect("dtype");
    assert_eq!(dtype, DType::F32);
    let shape = [tensor.ne[0] as usize, tensor.ne[1] as usize];
    let slice_bytes = tensor.slice_bytes as usize;
    let mut full_bytes = vec![0u8; tensor.tensor_bytes as usize];
    gpu_model
        .read_tensor_bytes(&tensor.name, 0, &mut full_bytes)
        .expect("read routed expert tensor");
    run_model_release_sync_case(
        &runtime,
        device,
        &stream,
        &gpu_model,
        &tensor.name,
        layer,
        tensor.n_expert,
        dtype,
        shape,
        slice_bytes,
        &full_bytes,
        300,
        false,
    );
    run_model_release_sync_case(
        &runtime,
        device,
        &stream,
        &gpu_model,
        &tensor.name,
        layer,
        tensor.n_expert,
        dtype,
        shape,
        slice_bytes,
        &full_bytes,
        400,
        true,
    );
    drop(stream);
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime
        .shutdown()
        .expect("runtime shutdown after release-sync proof");
}

#[test]
#[ignore = "requires R12.3 CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_context_drop_without_sync_cleans_model_bindings() {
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
    let vocab = gpu_model.vocab_size().unwrap();
    let (runtime, device) = mapped_cuda();

    let mut normal = Context::open(&gpu_model, &context_options()).expect("normal context");
    let baseline = decode_tokens(&mut normal, vocab, &[1, 2]);
    drop(normal);

    let mut streaming = Context::open(&gpu_model, &context_options()).expect("streaming context");
    streaming
        .gpu_expert_streaming_open(&runtime, device)
        .expect("open GPU expert streaming");
    let routed: Vec<_> = gpu_model
        .expert_tensors()
        .expect("expert tensors")
        .into_iter()
        .filter(|tensor| tensor.kind == ExpertTensorKind::Routed)
        .collect();
    assert_eq!(routed.len(), 6);
    let mut owners = Vec::new();
    for (next_id, tensor) in (700u64..).zip(routed.iter()) {
        let layer = tensor.layer.expect("layer");
        let dtype = DType::from_ggml(tensor.tensor_type).expect("dtype");
        assert_eq!(dtype, DType::F32);
        let shape = [tensor.ne[0] as usize, tensor.ne[1] as usize];
        let slice_bytes = tensor.slice_bytes;
        let owner = runtime
            .allocate_device(device, slice_bytes)
            .expect("allocate expert slice");
        let view = owner
            .device_view(0, slice_bytes, GpuMemoryAccess::ReadOnly)
            .expect("expert view");
        let id = next_id;
        streaming
            .gpu_expert_register_buffer(
                view,
                GpuExpertBufferDescriptor::new(
                    id,
                    1,
                    &tensor.name,
                    layer,
                    0,
                    tensor.n_expert,
                    dtype,
                    shape,
                ),
            )
            .expect("register expert");
        streaming
            .gpu_expert_bind_group(&tensor.name, &[NativeStreamingResourceRef::new(id, 1)], 0)
            .expect("bind expert");
        owners.push(owner);
    }
    assert_eq!(
        streaming
            .streaming_state()
            .expect("native streaming state")
            .bound_expert_resources,
        6
    );

    // Deliberately decode without reading logits or calling synchronize, then
    // drop: teardown must complete native work and clear model bindings before
    // releasing any external payload.
    let mut builder = BatchBuilder::new(vocab);
    builder.push(1, 0, true).expect("push token");
    streaming
        .decode(&builder.build().expect("batch"))
        .expect("decode without synchronize");
    drop(streaming);

    let mut verification = Context::open(&gpu_model, &context_options()).expect("verify context");
    let state = verification
        .streaming_state()
        .expect("native streaming state after drop");
    assert_eq!(
        state.registered_expert_resources, 0,
        "dropped context left native expert resources registered"
    );
    assert_eq!(
        state.bound_expert_resources, 0,
        "dropped context left native expert bindings attached"
    );
    let logits = decode_tokens(&mut verification, vocab, &[1, 2]);
    assert!(
        max_abs_diff(&logits, &baseline) <= 1e-4,
        "verification decode after context drop differs from baseline"
    );
    drop(verification);
    for mut owner in owners {
        assert_eq!(owner.info().unwrap().view_count, 0);
        owner.release().expect("release owner");
    }
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("runtime shutdown");
}

#[test]
#[ignore = "requires R12.3 CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_model_expert_registration_preflight_native_failure_and_retry() {
    let path = support::fixture_path("FORGE_TEST_MODEL_QWEN2MOE", support::TINY_QWEN2MOE);
    let gpu = forge_core::enumerate_devices()
        .into_iter()
        .find(|device| matches!(device.device_type, DeviceType::Gpu | DeviceType::Igpu))
        .expect("CUDA GPU device");
    let gpu_model = load_model(&path, Some(gpu));
    let (runtime, device) = mapped_cuda();
    let mut context = Context::open(&gpu_model, &context_options()).expect("GPU model context");
    context
        .gpu_expert_streaming_open(&runtime, device)
        .expect("open model GPU expert streaming");

    let tensor = gpu_model
        .expert_tensors()
        .expect("expert tensors")
        .into_iter()
        .find(|tensor| {
            tensor.kind == ExpertTensorKind::Routed
                && tensor.layer == Some(0)
                && tensor.n_expert > 1
        })
        .expect("routed expert tensor");
    let layer = tensor.layer.expect("routed layer");
    let dtype = DType::from_ggml(tensor.tensor_type).expect("dtype");
    assert_eq!(dtype, DType::F32);
    let shape = [tensor.ne[0] as usize, tensor.ne[1] as usize];
    let n_expert = tensor.n_expert;
    let slice_bytes = tensor.slice_bytes;
    let owner_bytes = slice_bytes + 1024;
    let owner = runtime
        .allocate_device(device, owner_bytes)
        .expect("external expert owner");
    let view = || {
        owner
            .device_view(0, owner_bytes, GpuMemoryAccess::ReadOnly)
            .expect("external expert view")
    };
    let counts = |context: &Context| {
        (
            context.gpu_expert_state().unwrap().live_resources,
            context
                .streaming_state()
                .unwrap()
                .registered_expert_resources,
        )
    };
    let make_descriptor = |id, generation, tensor_name: &str, n: u32, shape: [usize; 2]| {
        GpuExpertBufferDescriptor::new(id, generation, tensor_name, layer, 0, n, dtype, shape)
    };
    assert_eq!(counts(&context), (0, 0));

    // Baseline successful registration.
    let baseline = make_descriptor(900, 1, &tensor.name, n_expert, shape);
    context
        .gpu_expert_register_buffer(view(), baseline.clone())
        .expect("register baseline model expert");
    assert_eq!(counts(&context), (1, 1));
    assert_eq!(owner.info().unwrap().view_count, 1);

    // Rust-side validation failures happen before native registration.
    let duplicate_live = make_descriptor(900, 2, &tensor.name, n_expert, shape);
    let error = context
        .gpu_expert_register_buffer(view(), duplicate_live)
        .expect_err("duplicate live resource id");
    assert!(matches!(error, GpuError::InvalidArgument(_)), "{error:?}");
    assert_eq!(counts(&context), (1, 1));
    assert_eq!(owner.info().unwrap().view_count, 1);

    let mismatch = make_descriptor(901, 1, &tensor.name, n_expert + 1, shape);
    let error = context
        .gpu_expert_register_buffer(view(), mismatch)
        .expect_err("tensor metadata mismatch");
    assert!(matches!(error, GpuError::InvalidArgument(_)), "{error:?}");
    assert_eq!(counts(&context), (1, 1));
    assert_eq!(owner.info().unwrap().view_count, 1);

    let released = context
        .gpu_expert_release_buffer(900, 1)
        .expect("release baseline model expert");
    assert!(!released.was_bound);
    assert_eq!(counts(&context), (0, 0));
    assert_eq!(owner.info().unwrap().view_count, 0);

    // Released exact generation is rejected in Rust before native; a fresh
    // generation reusing the resource id succeeds.
    let error = context
        .gpu_expert_register_buffer(view(), baseline)
        .expect_err("released exact generation");
    assert!(matches!(error, GpuError::InvalidArgument(_)), "{error:?}");
    assert_eq!(counts(&context), (0, 0));
    assert_eq!(owner.info().unwrap().view_count, 0);

    let fresh = make_descriptor(900, 2, &tensor.name, n_expert, shape);
    let observation = context
        .gpu_expert_register_buffer(view(), fresh)
        .expect("fresh generation registration");
    assert_eq!(observation.resource_generation, 2);
    assert_eq!(counts(&context), (1, 1));
    context
        .gpu_expert_release_buffer(900, 2)
        .expect("release fresh generation");
    assert_eq!(counts(&context), (0, 0));
    assert_eq!(owner.info().unwrap().view_count, 0);

    // Native registration failure must leave Rust specs/slices/history and
    // native stream state untouched, allowing the same id/generation to retry.
    let missing_name = format!("blk.{layer}.ffn_missing_exps.weight");
    let missing = make_descriptor(950, 1, &missing_name, n_expert, shape);
    let error = context
        .gpu_expert_register_buffer(view(), missing)
        .expect_err("native missing tensor must fail");
    assert!(matches!(error, GpuError::NotFound(_)), "{error:?}");
    assert_eq!(counts(&context), (0, 0));
    assert_eq!(owner.info().unwrap().view_count, 0);
    assert!(context
        .streaming_resources(Some(StreamingResourceKind::Expert))
        .unwrap()
        .is_empty());

    // If the failed attempt had left a stale spec for this tensor name, this
    // mismatched-shape retry would fail Rust validation; it must still reach
    // native validation and fail NotFound instead.
    let missing_mismatch =
        make_descriptor(950, 1, &missing_name, n_expert, [shape[0] + 1, shape[1]]);
    let error = context
        .gpu_expert_register_buffer(view(), missing_mismatch)
        .expect_err("missing tensor retry should still reach native validation");
    assert!(matches!(error, GpuError::NotFound(_)), "{error:?}");
    assert_eq!(counts(&context), (0, 0));
    assert_eq!(owner.info().unwrap().view_count, 0);

    let retry = make_descriptor(950, 1, &tensor.name, n_expert, shape);
    context
        .gpu_expert_register_buffer(view(), retry)
        .expect("same id/generation retry after native failure");
    assert_eq!(counts(&context), (1, 1));

    // Deterministic cleanup-path error: wrong generation must be rejected
    // without removing Rust/native state, then correct release succeeds.
    let error = context
        .gpu_expert_release_buffer(950, 2)
        .expect_err("stale generation release must fail");
    assert!(matches!(error, GpuError::StaleGeneration(_)), "{error:?}");
    assert_eq!(counts(&context), (1, 1));
    let released = context
        .gpu_expert_release_buffer(950, 1)
        .expect("retry release after cleanup-path failure");
    assert!(!released.was_bound);
    assert_eq!(counts(&context), (0, 0));
    assert_eq!(owner.info().unwrap().view_count, 0);

    drop(context);
    let mut owner = owner;
    owner.release().expect("release external expert owner");
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("runtime shutdown");
}

#[test]
#[ignore = "requires R12.3 CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_model_expert_lifecycle_owner_release_and_cross_api_guard() {
    let path = support::fixture_path("FORGE_TEST_MODEL_QWEN2MOE", support::TINY_QWEN2MOE);
    let gpu = forge_core::enumerate_devices()
        .into_iter()
        .find(|device| matches!(device.device_type, DeviceType::Gpu | DeviceType::Igpu))
        .expect("CUDA GPU device");
    let gpu_model = load_model(&path, Some(gpu));
    let (runtime, device) = mapped_cuda();

    let mut owner = Context::open(&gpu_model, &context_options()).expect("owner context");
    owner
        .gpu_expert_streaming_open(&runtime, device)
        .expect("open owner model GPU expert streaming");

    // Model-level native expert resources/bindings are model-scoped while the
    // safe store is context-scoped: only one owner context may open it.
    let mut second = Context::open(&gpu_model, &context_options()).expect("second context");
    let error = second
        .gpu_expert_streaming_open(&runtime, device)
        .expect_err("second context must not acquire model-level GPU expert streaming");
    assert!(matches!(error, GpuError::Busy(_)), "{error:?}");
    assert!(
        error.to_string().contains("already owned"),
        "unexpected owner rejection: {error}"
    );
    drop(second);

    let tensor = gpu_model
        .expert_tensors()
        .expect("expert tensors")
        .into_iter()
        .find(|tensor| {
            tensor.kind == ExpertTensorKind::Routed
                && tensor.layer == Some(0)
                && tensor.n_expert > 0
        })
        .expect("routed expert tensor");
    let layer = tensor.layer.expect("routed layer");
    let dtype = DType::from_ggml(tensor.tensor_type).expect("dtype");
    assert_eq!(dtype, DType::F32);
    let shape = [tensor.ne[0] as usize, tensor.ne[1] as usize];
    let slice_bytes = tensor.slice_bytes;
    let owner_buffer = runtime
        .allocate_device(device, slice_bytes)
        .expect("external expert owner");
    let view = owner_buffer
        .device_view(0, slice_bytes, GpuMemoryAccess::ReadOnly)
        .expect("external expert view");
    owner
        .gpu_expert_register_buffer(
            view,
            GpuExpertBufferDescriptor::new(
                2000,
                1,
                &tensor.name,
                layer,
                0,
                tensor.n_expert,
                dtype,
                shape,
            ),
        )
        .expect("register model expert");
    let refs = [NativeStreamingResourceRef::new(2000, 1)];
    owner
        .gpu_expert_bind_group(&tensor.name, &refs, 0)
        .expect("bind model expert");

    // Bound release must fail in Rust preflight before any native unregister.
    let error = owner
        .gpu_expert_release_buffer(2000, 1)
        .expect_err("bound release must be rejected");
    assert!(matches!(error, GpuError::Busy(_)), "{error:?}");
    let state = owner.gpu_expert_state().expect("Rust expert state");
    assert_eq!(state.live_resources, 1);
    assert_eq!(state.bound_resources, 1);
    let native_state = owner.streaming_state().expect("native streaming state");
    assert_eq!(native_state.registered_expert_resources, 1);
    assert_eq!(native_state.bound_expert_resources, 1);
    assert_eq!(owner_buffer.info().unwrap().view_count, 1);

    // CPU host-weight streaming mutations must not bypass the GPU expert
    // store's identity, binding and release-history invariants.
    assert!(matches!(
        owner.streaming_bind_expert_resource(2000, 1, 0),
        Err(StreamingError::Unsupported(_))
    ));
    assert!(matches!(
        owner.streaming_unbind_resource(StreamingResourceKind::Expert, 2000, 1, 0),
        Err(StreamingError::Unsupported(_))
    ));
    assert!(matches!(
        owner.streaming_unregister_resource(StreamingResourceKind::Expert, 2000, 1, 0),
        Err(StreamingError::Unsupported(_))
    ));
    let state = owner
        .gpu_expert_state()
        .expect("state after cross-API rejection");
    assert_eq!(state.live_resources, 1);
    assert_eq!(state.bound_resources, 1);
    let native_state = owner
        .streaming_state()
        .expect("native state after cross-API rejection");
    assert_eq!(native_state.registered_expert_resources, 1);
    assert_eq!(native_state.bound_expert_resources, 1);

    // Stale generation release fails without changing either mirror.
    let error = owner
        .gpu_expert_release_buffer(2000, 2)
        .expect_err("wrong generation release must fail");
    assert!(matches!(error, GpuError::StaleGeneration(_)), "{error:?}");
    assert_eq!(owner.gpu_expert_state().unwrap().live_resources, 1);
    assert_eq!(
        owner.streaming_state().unwrap().registered_expert_resources,
        1
    );

    owner
        .gpu_expert_unbind_group(&tensor.name, &refs, 0)
        .expect("unbind model expert");
    let outcome = owner
        .gpu_expert_release_buffer(2000, 1)
        .expect("release model expert");
    assert!(!outcome.was_bound);
    assert_eq!(owner_buffer.info().unwrap().view_count, 0);
    assert_eq!(owner.gpu_expert_state().unwrap().live_resources, 0);
    assert_eq!(
        owner.streaming_state().unwrap().registered_expert_resources,
        0
    );

    // Clean owner teardown releases the model-level streaming ownership so a
    // later context can open the lifecycle on the same model.
    drop(owner);
    let mut successor = Context::open(&gpu_model, &context_options()).expect("successor context");
    successor
        .gpu_expert_streaming_open(&runtime, device)
        .expect("successor must open after clean owner teardown");
    drop(successor);

    let mut owner_buffer = owner_buffer;
    owner_buffer
        .release()
        .expect("release external expert owner");
    drop(gpu_model);
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime
        .shutdown()
        .expect("runtime shutdown after lifecycle ownership proof");
}

#[test]
#[ignore = "requires R12.3 CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_model_expert_group_atomicity() {
    let path = support::fixture_path("FORGE_TEST_MODEL_QWEN2MOE", support::TINY_QWEN2MOE);
    let gpu = forge_core::enumerate_devices()
        .into_iter()
        .find(|device| matches!(device.device_type, DeviceType::Gpu | DeviceType::Igpu))
        .expect("CUDA GPU device");
    let gpu_model = load_model(&path, Some(gpu));
    let (runtime, device) = mapped_cuda();

    let mut owner = Context::open(&gpu_model, &context_options()).expect("owner context");
    owner
        .gpu_expert_streaming_open(&runtime, device)
        .expect("open owner model GPU expert streaming");
    let tensor = gpu_model
        .expert_tensors()
        .expect("expert tensors")
        .into_iter()
        .find(|tensor| {
            tensor.kind == ExpertTensorKind::Routed
                && tensor.layer == Some(0)
                && tensor.n_expert >= 3
        })
        .expect("routed expert tensor with at least three experts");
    let layer = tensor.layer.expect("routed layer");
    let dtype = DType::from_ggml(tensor.tensor_type).expect("dtype");
    assert_eq!(dtype, DType::F32);
    let shape = [tensor.ne[0] as usize, tensor.ne[1] as usize];
    let slice_bytes = tensor.slice_bytes;
    let mut owners = Vec::new();
    for expert in 0..3u32 {
        let owner_buffer = runtime
            .allocate_device(device, slice_bytes)
            .expect("external expert owner");
        let view = owner_buffer
            .device_view(0, slice_bytes, GpuMemoryAccess::ReadOnly)
            .expect("external expert view");
        let id = 2100 + u64::from(expert);
        owner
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
            .expect("register model expert for atomic group");
        owners.push(owner_buffer);
    }
    let refs: Vec<NativeStreamingResourceRef> = (2100u64..2103u64)
        .map(|id| NativeStreamingResourceRef::new(id, 1))
        .collect();
    let initial_native_generation = owner
        .streaming_state()
        .expect("initial native streaming state")
        .model_binding_generation;
    let initial_rust_generation = owner
        .gpu_expert_state()
        .expect("initial Rust expert state")
        .binding_generation;

    let bind = owner
        .gpu_expert_bind_group(&tensor.name, &[refs[0], refs[1]], 0)
        .expect("atomic bind group [0, 1]");
    assert_eq!(bind.bound_count, 2);
    assert_eq!(bind.replaced_count, 0);
    assert_eq!(bind.removed_count, 0);
    assert_eq!(
        owner
            .gpu_expert_bound_ids(&tensor.name)
            .expect("bound ids after bind"),
        vec![0, 1]
    );
    let after_bind = owner.streaming_state().expect("native state after bind");
    assert_eq!(after_bind.bound_expert_resources, 2);
    assert_eq!(
        after_bind.model_binding_generation,
        initial_native_generation + 1
    );
    assert_eq!(
        owner
            .gpu_expert_state()
            .expect("Rust state after bind")
            .binding_generation,
        initial_rust_generation + 1
    );

    // A stale member rejects the complete replacement before any native or
    // Rust binding/generation mutation.
    let error = owner
        .gpu_expert_bind_group(
            &tensor.name,
            &[refs[2], NativeStreamingResourceRef::new(2101, 2)],
            0,
        )
        .expect_err("stale member must reject complete group replacement");
    assert!(matches!(error, GpuError::StaleGeneration(_)), "{error:?}");
    assert_eq!(
        owner
            .gpu_expert_bound_ids(&tensor.name)
            .expect("bound ids after rejected replacement"),
        vec![0, 1]
    );
    let after_rejected_bind = owner
        .streaming_state()
        .expect("native state after rejected bind");
    assert_eq!(after_rejected_bind.bound_expert_resources, 2);
    assert_eq!(
        after_rejected_bind.model_binding_generation,
        after_bind.model_binding_generation
    );
    assert_eq!(
        owner
            .gpu_expert_state()
            .expect("Rust state after rejected bind")
            .binding_generation,
        initial_rust_generation + 1
    );

    // A stale member rejects the complete unbind; both bound experts stay
    // bound and both binding generations stay unchanged.
    let error = owner
        .gpu_expert_unbind_group(
            &tensor.name,
            &[refs[0], NativeStreamingResourceRef::new(2101, 2)],
            0,
        )
        .expect_err("stale member must reject complete group unbind");
    assert!(matches!(error, GpuError::StaleGeneration(_)), "{error:?}");
    assert_eq!(
        owner
            .gpu_expert_bound_ids(&tensor.name)
            .expect("bound ids after rejected unbind"),
        vec![0, 1]
    );
    let after_rejected_unbind = owner
        .streaming_state()
        .expect("native state after rejected unbind");
    assert_eq!(after_rejected_unbind.bound_expert_resources, 2);
    assert_eq!(
        after_rejected_unbind.model_binding_generation,
        after_bind.model_binding_generation
    );

    // Replacement keeps expert 1, adds expert 2 and removes omitted expert 0
    // in one native transaction and one binding-generation increment.
    let replace = owner
        .gpu_expert_bind_group(&tensor.name, &[refs[1], refs[2]], 0)
        .expect("atomic replace group [1, 2]");
    assert_eq!(replace.bound_count, 2);
    assert_eq!(replace.replaced_count, 0);
    assert_eq!(replace.removed_count, 1);
    assert_eq!(
        owner
            .gpu_expert_bound_ids(&tensor.name)
            .expect("bound ids after replacement"),
        vec![1, 2]
    );
    let after_replace = owner
        .streaming_state()
        .expect("native state after replacement");
    assert_eq!(after_replace.bound_expert_resources, 2);
    assert_eq!(
        after_replace.model_binding_generation,
        after_bind.model_binding_generation + 1
    );
    assert_eq!(
        owner
            .gpu_expert_state()
            .expect("Rust state after replacement")
            .binding_generation,
        initial_rust_generation + 2
    );

    let unbind = owner
        .gpu_expert_unbind_group(&tensor.name, &[refs[1], refs[2]], 0)
        .expect("atomic unbind group [1, 2]");
    assert_eq!(unbind.bound_count, 0);
    assert_eq!(unbind.removed_count, 2);
    assert!(owner
        .gpu_expert_bound_ids(&tensor.name)
        .expect("bound ids after unbind")
        .is_empty());
    let after_unbind = owner.streaming_state().expect("native state after unbind");
    assert_eq!(after_unbind.bound_expert_resources, 0);
    assert_eq!(
        after_unbind.model_binding_generation,
        after_replace.model_binding_generation + 1
    );
    assert_eq!(
        owner
            .gpu_expert_state()
            .expect("Rust state after unbind")
            .binding_generation,
        initial_rust_generation + 3
    );

    for reference in &refs {
        let outcome = owner
            .gpu_expert_release_buffer(reference.resource_id, reference.resource_generation)
            .expect("release model expert after atomic group transaction");
        assert!(!outcome.was_bound);
    }
    drop(owner);
    for mut owner_buffer in owners {
        assert_eq!(owner_buffer.info().unwrap().view_count, 0);
        owner_buffer
            .release()
            .expect("release external expert owner");
    }
    drop(gpu_model);
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime
        .shutdown()
        .expect("runtime shutdown after atomic group proof");
}
