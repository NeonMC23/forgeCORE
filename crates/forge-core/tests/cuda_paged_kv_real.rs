//! Real CUDA external paged-KV validation (R12.4).
//!
//! Requires the CUDA-enabled native build with patch 0011, CUDA runtime libs,
//! a working NVIDIA driver and a physical CUDA GPU. Ignored by default.

mod support;

use forge_core::model::set_log_quiet;
use forge_core::{
    BatchBuilder, Context, ContextOptions, DType, DeviceInfo, DeviceType, FlashAttnType,
    GpuBackend, GpuBuffer, GpuDeviceId, GpuError, GpuGgmlDeviceMappingState,
    GpuGgmlIntegrationStatus, GpuMemoryAccess, GpuPagedKv, GpuPagedKvBlockDescriptor,
    GpuPagedKvLayout, GpuRuntime, GpuStream, GpuStreamKind, GpuTransferRequest, Model,
    ModelLoadMode, ModelOptions, NativeStreamingResourceRef, SplitMode,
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

fn load_model(path: &Path, gpu: Option<DeviceInfo>) -> Model {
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

fn decode_step(context: &mut Context, vocab: u32, token: u32, position: u32) -> Vec<f32> {
    let mut builder = BatchBuilder::new(vocab);
    builder.push(token, position, true).expect("push token");
    context
        .decode(&builder.build().expect("batch"))
        .expect("decode");
    context.logits(0).expect("logits").values().to_vec()
}

fn decode_batch_last(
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
        .expect("decode batch");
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

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(index, _)| index)
        .expect("non-empty logits")
}

fn top_k(values: &[f32], k: usize) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..values.len()).collect();
    indices.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    indices.truncate(k);
    indices
}

fn top_k_overlap(left: &[f32], right: &[f32], k: usize) -> usize {
    let left = top_k(left, k);
    let right = top_k(right, k);
    left.iter().filter(|index| right.contains(index)).count()
}

fn try_decode_batch_last_on_sequence(
    context: &mut Context,
    vocab: u32,
    sequence: u32,
    tokens: &[u32],
    start_position: u32,
) -> forge_core::Result<Vec<f32>> {
    let mut builder = BatchBuilder::new(vocab);
    for (index, &token) in tokens.iter().enumerate() {
        builder.push_on_sequences(
            token,
            start_position + index as u32,
            &[sequence],
            index + 1 == tokens.len(),
        )?;
    }
    context.decode(&builder.build()?)?;
    Ok(context.logits((tokens.len() - 1) as u32)?.values().to_vec())
}

fn decode_batch_last_on_sequence(
    context: &mut Context,
    vocab: u32,
    sequence: u32,
    tokens: &[u32],
    start_position: u32,
) -> Vec<f32> {
    try_decode_batch_last_on_sequence(context, vocab, sequence, tokens, start_position)
        .expect("decode sequence batch")
}

fn upload_zero(runtime: &GpuRuntime, stream: &GpuStream, device: &GpuBuffer, bytes: usize) {
    let mut host = runtime
        .allocate_host_pinned(device.device(), bytes as u64)
        .expect("pinned host");
    host.write_host(0, &vec![0u8; bytes]).expect("zero host");
    let transfer = runtime
        .submit_transfer(
            stream,
            GpuTransferRequest::between(&host, 0, device, 0, bytes as u64),
        )
        .expect("submit zero");
    let report = transfer.wait().expect("wait zero");
    assert!(report.completed);
    host.release().expect("release host");
}

fn run_tiny_model_paged_case(
    model: &Model,
    runtime: &GpuRuntime,
    device: GpuDeviceId,
    dtype: DType,
    tolerance: f32,
) -> String {
    let vocab = model.vocab_size().unwrap();
    let n_layer = model.n_layer().unwrap();
    let n_head = model.n_head().unwrap();
    let n_head_kv = model.n_head_kv().unwrap();
    let head_dim = model.n_embd().unwrap() / n_head;
    let block_tokens = 2u32;
    let layout = GpuPagedKvLayout {
        n_layer,
        n_head,
        n_head_kv,
        head_dim_k: head_dim,
        head_dim_v: head_dim,
        block_tokens,
        dtype_k: dtype,
        dtype_v: dtype,
    };
    let derived = layout.validate().expect("layout");
    let mut opts = ContextOptions::default();
    opts.n_ctx = 64;
    opts.n_batch = 16;
    opts.n_ubatch = 16;
    opts.n_seq_max = 1;
    opts.n_threads = 1;
    opts.n_threads_batch = 1;
    opts.flash_attn = FlashAttnType::Disabled;
    opts.type_k = dtype;
    opts.type_v = dtype;
    opts.paged_kv = true;

    let mut baseline_opts = opts.clone();
    baseline_opts.paged_kv = false;
    let mut baseline = Context::open(model, &baseline_opts).expect("baseline context");
    let tokens = [1u32, 2, 3];
    let baseline_prompt = decode_batch_last(&mut baseline, vocab, &tokens, 0);
    let baseline_fourth = decode_step(&mut baseline, vocab, 4, 3);
    let baseline_fifth = decode_step(&mut baseline, vocab, 5, 4);
    let baseline_sixth = decode_step(&mut baseline, vocab, 6, 5);

    let mut paged = Context::open(model, &opts).expect("paged context");
    paged
        .gpu_paged_kv_open(runtime, device, layout)
        .expect("open gpu paged kv");
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("transfer stream");
    let block_ids = [41u64, 7u64, 99u64];
    let mut owners = Vec::new();
    let mut refs = Vec::new();
    for (index, block_id) in block_ids.iter().enumerate() {
        let owner_k = runtime
            .allocate_device(device, derived.block_bytes_k)
            .expect("alloc k");
        let owner_v = runtime
            .allocate_device(device, derived.block_bytes_v)
            .expect("alloc v");
        upload_zero(runtime, &stream, &owner_k, derived.block_bytes_k as usize);
        upload_zero(runtime, &stream, &owner_v, derived.block_bytes_v as usize);
        let view_k = owner_k
            .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
            .expect("view k");
        let view_v = owner_v
            .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
            .expect("view v");
        let resource_id = 1001 + index as u64;
        let obs = paged
            .gpu_paged_kv_register_block(
                view_k,
                view_v,
                GpuPagedKvBlockDescriptor::new(resource_id, 1, *block_id, 1, false),
            )
            .expect("register block");
        assert!(obs.observation.direct_pointer_binding_verified);
        assert_eq!(obs.observation.copied_bytes, 0);
        assert_eq!(obs.k_bytes, derived.block_bytes_k);
        assert_eq!(obs.v_bytes, derived.block_bytes_v);
        owners.push((owner_k, owner_v, resource_id));
        refs.push((resource_id, 1u64));
    }
    let seq = paged
        .gpu_paged_kv_bind_sequence(0, 1, 0, &block_ids[..2], 0)
        .expect("bind initial sequence");
    assert_eq!(seq.capacity_tokens, 4);

    let paged_prompt = decode_batch_last(&mut paged, vocab, &tokens, 0);
    paged.synchronize();
    let prompt_diff = max_abs_diff(&baseline_prompt, &paged_prompt);
    assert!(
        prompt_diff <= tolerance,
        "{dtype:?} prefill prompt diff {prompt_diff} > {tolerance}"
    );
    let state = paged.gpu_paged_kv_state().expect("paged state");
    assert!(state.native_attention_paged);
    assert_eq!(state.registered_blocks, 3);
    assert_eq!(state.mapped_blocks, 2);
    assert_eq!(state.active_sequences, 1);
    assert!(state.total_token_writes > 0);
    assert!(state.total_block_reads > 0);
    assert!(state.metadata_transfer_bytes > 0);
    let resources = paged.gpu_paged_kv_resources().expect("resources");
    assert!(resources
        .iter()
        .all(|block| block.observation.copied_bytes == 0));
    assert!(resources
        .iter()
        .any(|block| block.sequence_refs > 0 && block.observation.read_count > 0));

    // Token position 3 fills the second physical page; baseline parity must hold.
    let paged_fourth = decode_step(&mut paged, vocab, 4, 3);
    paged.synchronize();
    let diff_fourth = max_abs_diff(&baseline_fourth, &paged_fourth);
    assert!(
        diff_fourth <= tolerance,
        "{dtype:?} fourth token diff {diff_fourth} > {tolerance}"
    );

    // Add a third physical page across the page boundary and decode token 4.
    paged
        .gpu_paged_kv_bind_sequence(0, 2, 1, &block_ids, 4)
        .expect("extend sequence to third page");
    let paged_fifth = decode_step(&mut paged, vocab, 5, 4);
    paged.synchronize();
    let diff_fifth = max_abs_diff(&baseline_fifth, &paged_fifth);
    assert!(
        diff_fifth <= tolerance,
        "{dtype:?} fifth token diff {diff_fifth} > {tolerance}"
    );
    let state = paged.gpu_paged_kv_state().expect("state after append");
    assert_eq!(state.mapped_blocks, 3);
    assert!(state.metadata_transfer_bytes > 0);
    let seq = paged.gpu_paged_kv_sequence(0).expect("sequence info");
    assert_eq!(seq.committed_tokens, 5);
    assert_eq!(seq.capacity_tokens, 6);
    assert_eq!(seq.n_blocks, 3);

    // Overwrite the first external block's K/V payloads in place and confirm the
    // next decode logits change, proving native attention reads external pages.
    let (owner_k, owner_v, _) = &owners[0];
    upload_zero(runtime, &stream, owner_k, derived.block_bytes_k as usize);
    upload_zero(runtime, &stream, owner_v, derived.block_bytes_v as usize);
    paged.synchronize();
    let paged_sixth = decode_step(&mut paged, vocab, 6, 5);
    paged.synchronize();
    let corruption_diff = max_abs_diff(&baseline_sixth, &paged_sixth);
    assert!(
        corruption_diff > 1e-2,
        "{dtype:?} corrupting external block did not change logits: {corruption_diff}"
    );

    paged
        .gpu_paged_kv_unbind_sequence(0, 2)
        .expect("unbind sequence");
    for (resource_id, generation) in refs.iter().rev() {
        let outcome = paged
            .gpu_paged_kv_release_block(*resource_id, *generation)
            .expect("release block");
        assert!(!outcome.was_bound);
    }
    let state = paged.gpu_paged_kv_state().expect("final state");
    assert_eq!(state.registered_blocks, 0);
    assert_eq!(state.active_sequences, 0);
    assert_eq!(state.registry.live_resources, 0);
    assert_eq!(state.registry.bound_resources, 0);
    assert_eq!(state.registry.copied_bytes, 0);
    drop(paged);
    for (owner_k, owner_v, _) in &mut owners {
        assert_eq!(owner_k.info().unwrap().view_count, 0);
        assert_eq!(owner_v.info().unwrap().view_count, 0);
        owner_k.release().expect("release k owner");
        owner_v.release().expect("release v owner");
    }
    drop(stream);
    let stats = runtime.stats().expect("runtime stats");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    format!(
        "model CUDA paged KV OK: dtype={dtype:?} layers={n_layer} heads={n_head}/{n_head_kv} head_dim={head_dim} block_tokens={block_tokens} prompt_diff={prompt_diff:.9} fourth_diff={diff_fourth:.9} fifth_diff={diff_fifth:.9} corruption_diff={corruption_diff:.9} reads={} writes={} metadata_bytes={}",
        state.total_block_reads,
        state.total_token_writes,
        state.metadata_transfer_bytes
    )
}

fn run_tiny_model_cuda_paged(path: &Path) {
    let gpu = forge_core::enumerate_devices()
        .into_iter()
        .find(|device| matches!(device.device_type, DeviceType::Gpu | DeviceType::Igpu))
        .expect("CUDA GPU device");
    let model = load_model(path, Some(gpu));
    assert!(model.effective_gpu_layers().unwrap() > 0);
    for (dtype, tolerance) in [(DType::F32, 1e-4), (DType::F16, 2e-4), (DType::BF16, 5e-3)] {
        let (runtime, device) = mapped_cuda();
        let line = run_tiny_model_paged_case(&model, &runtime, device, dtype, tolerance);
        runtime.shutdown().expect("runtime shutdown");
        println!("{line}");
    }
}

#[test]
#[ignore = "requires R12.4 CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_model_paged_kv_qwen2moe_prefill_decode_append() {
    let path = support::fixture_path("FORGE_TEST_MODEL_QWEN2MOE", support::TINY_QWEN2MOE);
    run_tiny_model_cuda_paged(&path);
}

#[test]
#[ignore = "requires R12.4 CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_model_paged_kv_gptneox_prefill_decode_append() {
    let path = support::fixture_path("FORGE_TEST_MODEL_GPTNEOX", support::TINY_GPTNEOX);
    run_tiny_model_cuda_paged(&path);
}

fn f32_value(layer: u32, pos: u32, h: u32, d: u32, salt: u32) -> f32 {
    let raw = (layer * 97 + pos * 53 + h * 29 + d * 17 + salt * 31) % 101;
    raw as f32 / 50.0 - 1.0
}

#[allow(clippy::too_many_arguments)]
fn cpu_paged_attention_reference(
    layer: u32,
    q: &[f32],
    positions: &[i32],
    seq_ids: &[i32],
    committed: &[(u32, u32)],
    committed_tokens: u32,
    causal: bool,
    scale: f32,
    n_head: u32,
    n_head_kv: u32,
    head_dim_k: u32,
    head_dim_v: u32,
) -> Vec<f32> {
    let n_tokens = positions.len();
    let mut out = vec![0.0f32; (n_head * head_dim_v) as usize * n_tokens];
    let gqa = n_head / n_head_kv;
    for t in 0..n_tokens {
        let seq = seq_ids[t] as u32;
        let pos = positions[t];
        let (k_salt, v_salt) = committed
            .iter()
            .find(|(id, _)| *id == seq)
            .map(|(_, salt)| (*salt, *salt + 7))
            .unwrap_or((0, 7));
        for h in 0..n_head {
            let h_kv = h / gqa;
            let mut scores = Vec::new();
            let mut keys = Vec::new();
            for pk in 0..committed_tokens {
                if causal && (pk as i32) > pos {
                    continue;
                }
                let mut dot = 0.0f32;
                for d in 0..head_dim_k {
                    let qv = q[(d + head_dim_k * (h + n_head * t as u32)) as usize];
                    let kv = f32_value(layer, pk, h_kv, d, k_salt);
                    dot += qv * kv;
                }
                scores.push(dot * scale);
                keys.push(pk);
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = scores.iter().map(|s| (s - max).exp()).sum();
            for d in 0..head_dim_v {
                let mut acc = 0.0f32;
                for (i, &pk) in keys.iter().enumerate() {
                    let w = (scores[i] - max).exp() / sum;
                    acc += w * f32_value(layer, pk, h_kv, d, v_salt);
                }
                out[(h * head_dim_v + d + n_head * head_dim_v * t as u32) as usize] = acc;
            }
        }
    }
    out
}

#[test]
#[ignore = "requires R12.4 CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_external_paged_kv_standalone_attention_append_and_lifecycle() {
    let (runtime, device) = mapped_cuda();
    let layout = GpuPagedKvLayout {
        n_layer: 2,
        n_head: 2,
        n_head_kv: 1,
        head_dim_k: 4,
        head_dim_v: 4,
        block_tokens: 2,
        dtype_k: DType::F32,
        dtype_v: DType::F32,
    };
    let derived = layout.validate().unwrap();
    let mut gpu = GpuPagedKv::open(&runtime, device, layout).expect("open standalone paged KV");
    assert_eq!(gpu.backend_name(), "CUDA0");
    assert!(gpu.cuda_ordinal() >= 0);
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("transfer stream");

    let block_ids = [30u64, 10, 20];
    let mut owners = Vec::new();
    let mut refs = Vec::new();
    for (index, block_id) in block_ids.iter().enumerate() {
        let owner_k = runtime
            .allocate_device(device, derived.block_bytes_k)
            .unwrap();
        let owner_v = runtime
            .allocate_device(device, derived.block_bytes_v)
            .unwrap();
        let view_k = owner_k
            .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
            .unwrap();
        let view_v = owner_v
            .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
            .unwrap();
        let resource_id = 2001 + index as u64;
        let obs = gpu
            .register_block(
                view_k,
                view_v,
                GpuPagedKvBlockDescriptor::new(resource_id, 1, *block_id, 1, false),
            )
            .expect("register standalone block");
        assert!(obs.observation.direct_pointer_binding_verified);
        assert_eq!(
            obs.observation.placement,
            forge_core::NativeStreamingPlacement::ExternalDevice
        );
        assert_eq!(obs.k_bytes, derived.block_bytes_k);
        assert_eq!(obs.v_bytes, derived.block_bytes_v);
        assert_eq!(obs.sequence_refs, 0);
        owners.push((owner_k, owner_v, resource_id));
        refs.push((resource_id, 1u64));
    }

    // Validation errors before mapping.
    let stale = gpu
        .bind_sequence(0, 1, 7, &[30], 0)
        .expect_err("stale expected generation");
    assert!(matches!(stale, forge_core::GpuError::StaleGeneration(_)));
    let missing = gpu
        .bind_sequence(0, 1, 0, &[999], 0)
        .expect_err("missing block");
    assert!(matches!(missing, forge_core::GpuError::NotFound(_)));
    let dup = gpu
        .bind_sequence(0, 1, 0, &[30, 30], 0)
        .expect_err("duplicate block");
    assert!(matches!(dup, forge_core::GpuError::InvalidArgument(_)));
    let overflow = gpu
        .bind_sequence(0, 1, 0, &[30], 3)
        .expect_err("capacity overflow");
    assert!(matches!(overflow, forge_core::GpuError::InvalidArgument(_)));

    let seq = gpu
        .bind_sequence(0, 1, 0, &block_ids, 3)
        .expect("bind sequence prefix");
    assert_eq!(seq.capacity_tokens, 6);
    assert_eq!(seq.committed_tokens, 3);

    let backend = gpu.session().backend().clone();
    // Store positions 0..2 (logical blocks 0 and 1, non-contiguous physical ids).
    let prefix_positions = [0i32, 1, 2];
    for layer in 0..layout.n_layer {
        let mut k = Vec::new();
        let mut v = Vec::new();
        for t in 0..prefix_positions.len() as u32 {
            for h in 0..layout.n_head_kv {
                for d in 0..layout.head_dim_k {
                    k.push(f32_value(layer, t, h, d, 0));
                    v.push(f32_value(layer, t, h, d, 7));
                }
            }
        }
        let k_tensor = forge_core::Tensor::from_f32(
            &backend,
            &[
                layout.head_dim_k as usize,
                layout.n_head_kv as usize,
                prefix_positions.len(),
            ],
            &k,
        )
        .unwrap();
        let v_tensor = forge_core::Tensor::from_f32(
            &backend,
            &[
                layout.head_dim_v as usize,
                layout.n_head_kv as usize,
                prefix_positions.len(),
            ],
            &v,
        )
        .unwrap();
        let op = gpu
            .store_layer(0, layer, &prefix_positions, &k_tensor, &v_tensor)
            .expect("store prefix layer");
        if layer == 0 {
            assert_eq!(
                gpu.block_observation(2001, 1)
                    .unwrap()
                    .observation
                    .write_count,
                0,
                "synchronous paged store accounting must wait for synchronize"
            );
        }
        assert_eq!(op.n_tokens, 3);
        assert_eq!(
            op.metadata_transfer_bytes,
            op.metadata_transfer_bytes.max(1)
        );
        assert_eq!(op.k_payload_copy_bytes, 0);
        assert_eq!(op.v_payload_copy_bytes, 0);
    }
    gpu.synchronize().unwrap();
    assert_eq!(
        gpu.block_observation(2001, 1)
            .unwrap()
            .observation
            .write_count,
        4
    );
    assert_eq!(
        gpu.block_observation(2002, 1)
            .unwrap()
            .observation
            .write_count,
        2
    );

    // Extend the logical table and append positions 3 and 4 across the page boundary.
    gpu.bind_sequence(0, 2, 1, &block_ids, 5)
        .expect("extend sequence");
    let append_positions = [3i32, 4];
    for layer in 0..layout.n_layer {
        let mut k = Vec::new();
        let mut v = Vec::new();
        for t in append_positions {
            for h in 0..layout.n_head_kv {
                for d in 0..layout.head_dim_k {
                    k.push(f32_value(layer, t as u32, h, d, 0));
                    v.push(f32_value(layer, t as u32, h, d, 7));
                }
            }
        }
        let k_tensor = forge_core::Tensor::from_f32(
            &backend,
            &[
                layout.head_dim_k as usize,
                layout.n_head_kv as usize,
                append_positions.len(),
            ],
            &k,
        )
        .unwrap();
        let v_tensor = forge_core::Tensor::from_f32(
            &backend,
            &[
                layout.head_dim_v as usize,
                layout.n_head_kv as usize,
                append_positions.len(),
            ],
            &v,
        )
        .unwrap();
        gpu.store_layer(0, layer, &append_positions, &k_tensor, &v_tensor)
            .expect("append layer");
    }
    gpu.synchronize().unwrap();

    // Attention over the external pages: query tokens at positions 4 and 2,
    // causal masking and GQA (2 query heads, 1 KV head), partial final block.
    let q_positions = [4i32, 2];
    let q_seq_ids = [0i32, 0];
    let scale = 0.5f32;
    for layer in 0..layout.n_layer {
        let mut q_values = Vec::new();
        for t in 0..q_positions.len() as u32 {
            for h in 0..layout.n_head {
                for d in 0..layout.head_dim_k {
                    q_values.push(f32_value(layer, q_positions[t as usize] as u32, h, d, 13));
                }
            }
        }
        let q_tensor = forge_core::Tensor::from_f32(
            &backend,
            &[
                layout.head_dim_k as usize,
                layout.n_head as usize,
                q_positions.len(),
            ],
            &q_values,
        )
        .unwrap();
        let reads_before_attn: u64 = refs
            .iter()
            .map(|&(id, generation)| {
                gpu.block_observation(id, generation)
                    .unwrap()
                    .observation
                    .read_count
            })
            .sum();
        let output = gpu
            .attn_layer(layer, &q_tensor, &q_positions, &q_seq_ids, true, scale)
            .expect("standalone paged attention");
        let reads_before_sync: u64 = refs
            .iter()
            .map(|&(id, generation)| {
                gpu.block_observation(id, generation)
                    .unwrap()
                    .observation
                    .read_count
            })
            .sum();
        assert_eq!(
            reads_before_sync, reads_before_attn,
            "synchronous paged attention accounting must wait for synchronize"
        );
        gpu.synchronize().unwrap();
        let reads_after_sync: u64 = refs
            .iter()
            .map(|&(id, generation)| {
                gpu.block_observation(id, generation)
                    .unwrap()
                    .observation
                    .read_count
            })
            .sum();
        assert!(reads_after_sync > reads_before_attn);
        let got = output.to_vec_f32().unwrap();
        let expected = cpu_paged_attention_reference(
            layer,
            &q_values,
            &q_positions,
            &q_seq_ids,
            &[(0, 0)],
            5,
            true,
            scale,
            layout.n_head,
            layout.n_head_kv,
            layout.head_dim_k,
            layout.head_dim_v,
        );
        let diff = max_abs_diff(&got, &expected);
        assert!(diff <= 1e-4, "layer {layer} paged attention diff {diff}");
    }
    let state = gpu.state().expect("standalone state");
    assert!(state.native_attention_paged);
    assert_eq!(state.registered_blocks, 3);
    assert_eq!(state.mapped_blocks, 3);
    assert_eq!(state.active_sequences, 1);
    assert!(state.total_block_reads > 0);
    assert!(state.total_token_writes > 0);
    assert!(state.metadata_transfer_bytes > 0);
    assert_eq!(state.registry.copied_bytes, 0);

    // Shared mutable block: writing from either sequence requires COW.
    gpu.bind_sequence(1, 1, 0, &[30], 0)
        .expect("bind shared prefix");
    let bad_k = forge_core::Tensor::from_f32(&backend, &[4, 1, 1], &[0.0; 4]).unwrap();
    let bad_v = forge_core::Tensor::from_f32(&backend, &[4, 1, 1], &[0.0; 4]).unwrap();
    let cow = gpu
        .store_layer(0, 0, &[0], &bad_k, &bad_v)
        .expect_err("shared block write must require COW");
    assert!(
        matches!(cow, forge_core::GpuError::Unsupported(_)),
        "got {cow:?}"
    );
    gpu.unbind_sequence(1, 1).expect("unbind shared prefix");
    gpu.store_layer(0, 0, &[0], &bad_k, &bad_v)
        .expect("write after unsharing");

    // Mapped release is busy; unbound release is deferred by operation lease.
    let busy = gpu
        .release_block(refs[0].0, 1)
        .expect_err("mapped release must be busy");
    assert!(matches!(busy, forge_core::GpuError::Busy(_)));
    gpu.unbind_sequence(0, 2).expect("unbind main sequence");
    let lease = gpu
        .acquire_operation_lease(&[forge_core::NativeStreamingResourceRef::new(refs[0].0, 1)])
        .expect("operation lease");
    let outcome = gpu.release_block(refs[0].0, 1).expect("deferred release");
    assert!(outcome.deferred);
    assert!(gpu.block_observation(refs[0].0, 1).is_err());
    drop(lease);
    for reference in &refs[1..] {
        let _ = gpu
            .release_block(reference.0, reference.1)
            .expect("release block");
    }
    let final_state = gpu.shutdown().expect("shutdown standalone");
    assert_eq!(final_state.registered_blocks, 0);
    assert_eq!(final_state.active_sequences, 0);
    assert_eq!(final_state.registry.live_resources, 0);
    assert_eq!(final_state.registry.bound_resources, 0);
    assert_eq!(final_state.registry.copied_bytes, 0);
    for (owner_k, owner_v, _) in &mut owners {
        assert_eq!(owner_k.info().unwrap().view_count, 0);
        assert_eq!(owner_v.info().unwrap().view_count, 0);
        owner_k.release().expect("release owner k");
        owner_v.release().expect("release owner v");
    }
    drop(stream);
    let stats = runtime.stats().expect("runtime stats");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("runtime shutdown");
    println!(
        "standalone CUDA paged KV OK: blocks=3 block_tokens=2 committed=5 heads={}/{} head_dim={} reads={} writes={} metadata_bytes={}",
        layout.n_head,
        layout.n_head_kv,
        layout.head_dim_k,
        state.total_block_reads,
        state.total_token_writes,
        state.metadata_transfer_bytes
    );
}

fn run_standalone_gqa_case(dtype: DType, tolerance: f32) -> f32 {
    let (runtime, device) = mapped_cuda();
    let layout = GpuPagedKvLayout {
        n_layer: 2,
        n_head: 12,
        n_head_kv: 2,
        head_dim_k: 128,
        head_dim_v: 128,
        block_tokens: 2,
        dtype_k: dtype,
        dtype_v: dtype,
    };
    let derived = layout.validate().expect("layout");
    let mut gpu = GpuPagedKv::open(&runtime, device, layout).expect("open standalone paged KV");
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("transfer stream");
    let block_ids = [55u64, 11u64];
    let mut owners = Vec::new();
    let mut refs = Vec::new();
    for (index, block_id) in block_ids.iter().enumerate() {
        let owner_k = runtime
            .allocate_device(device, derived.block_bytes_k)
            .expect("alloc k");
        let owner_v = runtime
            .allocate_device(device, derived.block_bytes_v)
            .expect("alloc v");
        upload_zero(&runtime, &stream, &owner_k, derived.block_bytes_k as usize);
        upload_zero(&runtime, &stream, &owner_v, derived.block_bytes_v as usize);
        let view_k = owner_k
            .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
            .expect("view k");
        let view_v = owner_v
            .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
            .expect("view v");
        let resource_id = 5001 + index as u64;
        let obs = gpu
            .register_block(
                view_k,
                view_v,
                GpuPagedKvBlockDescriptor::new(resource_id, 1, *block_id, 1, false),
            )
            .expect("register GQA block");
        assert!(obs.observation.direct_pointer_binding_verified);
        assert_eq!(obs.observation.copied_bytes, 0);
        owners.push((owner_k, owner_v, resource_id));
        refs.push((resource_id, 1u64));
    }
    gpu.bind_sequence(0, 1, 0, &block_ids, 3)
        .expect("bind GQA sequence");
    let backend = gpu.session().backend().clone();
    let positions = [0i32, 1, 2];
    let scale = 1.0f32 / (128.0f32).sqrt();
    let q_positions = [2i32, 1];
    let q_seq_ids = [0i32, 0];
    let mut max_diff = 0.0f32;
    for layer in 0..layout.n_layer {
        let mut k = Vec::new();
        let mut v = Vec::new();
        for t in 0..positions.len() as u32 {
            for h in 0..layout.n_head_kv {
                for d in 0..layout.head_dim_k {
                    k.push(f32_value(layer, t, h, d, 0));
                    v.push(f32_value(layer, t, h, d, 7));
                }
            }
        }
        let k_tensor = forge_core::Tensor::from_f32(
            &backend,
            &[
                layout.head_dim_k as usize,
                layout.n_head_kv as usize,
                positions.len(),
            ],
            &k,
        )
        .unwrap();
        let v_tensor = forge_core::Tensor::from_f32(
            &backend,
            &[
                layout.head_dim_v as usize,
                layout.n_head_kv as usize,
                positions.len(),
            ],
            &v,
        )
        .unwrap();
        gpu.store_layer(0, layer, &positions, &k_tensor, &v_tensor)
            .expect("store GQA layer");
        gpu.synchronize().unwrap();

        let mut q_values = Vec::new();
        for t in 0..q_positions.len() as u32 {
            for h in 0..layout.n_head {
                for d in 0..layout.head_dim_k {
                    q_values.push(f32_value(layer, q_positions[t as usize] as u32, h, d, 13));
                }
            }
        }
        let q_tensor = forge_core::Tensor::from_f32(
            &backend,
            &[
                layout.head_dim_k as usize,
                layout.n_head as usize,
                q_positions.len(),
            ],
            &q_values,
        )
        .unwrap();
        let output = gpu
            .attn_layer(layer, &q_tensor, &q_positions, &q_seq_ids, true, scale)
            .expect("GQA attention");
        gpu.synchronize().unwrap();
        let got = output.to_vec_f32().unwrap();
        let expected = cpu_paged_attention_reference(
            layer,
            &q_values,
            &q_positions,
            &q_seq_ids,
            &[(0, 0)],
            3,
            true,
            scale,
            layout.n_head,
            layout.n_head_kv,
            layout.head_dim_k,
            layout.head_dim_v,
        );
        let diff = max_abs_diff(&got, &expected);
        assert!(
            diff <= tolerance,
            "GQA {dtype:?} layer {layer} diff {diff} > {tolerance}"
        );
        max_diff = max_diff.max(diff);
    }
    gpu.unbind_sequence(0, 1).expect("unbind GQA sequence");
    for (resource_id, generation) in refs.iter().rev() {
        let outcome = gpu
            .release_block(*resource_id, *generation)
            .expect("release GQA block");
        assert!(!outcome.was_bound);
    }
    drop(gpu);
    for (owner_k, owner_v, _) in &mut owners {
        assert_eq!(owner_k.info().unwrap().view_count, 0);
        assert_eq!(owner_v.info().unwrap().view_count, 0);
        owner_k.release().unwrap();
        owner_v.release().unwrap();
    }
    drop(stream);
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("runtime shutdown");
    max_diff
}

#[test]
#[ignore = "requires R12.4 CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_external_paged_kv_gqa_head_dim_128_dtypes() {
    for (dtype, tolerance) in [(DType::F32, 1e-5), (DType::F16, 2e-3), (DType::BF16, 2e-2)] {
        let diff = run_standalone_gqa_case(dtype, tolerance);
        println!(
            "standalone CUDA paged KV GQA OK: dtype={dtype:?} heads=12/2 head_dim=128 block_tokens=2 max_diff={diff:.9}"
        );
    }
}

#[test]
#[ignore = "requires R12.4 CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_model_paged_kv_multisequence_cow_and_errors() {
    let path = support::fixture_path("FORGE_TEST_MODEL_QWEN2MOE", support::TINY_QWEN2MOE);
    let gpu = forge_core::enumerate_devices()
        .into_iter()
        .find(|device| matches!(device.device_type, DeviceType::Gpu | DeviceType::Igpu))
        .expect("CUDA GPU device");
    let (runtime, device) = mapped_cuda();
    let model = load_model(&path, Some(gpu));
    assert!(model.effective_gpu_layers().unwrap() > 0);
    let vocab = model.vocab_size().unwrap();
    let n_layer = model.n_layer().unwrap();
    let n_head = model.n_head().unwrap();
    let n_head_kv = model.n_head_kv().unwrap();
    let head_dim = model.n_embd().unwrap() / n_head;
    let block_tokens = 2u32;
    let dtype = DType::F32;
    let layout = GpuPagedKvLayout {
        n_layer,
        n_head,
        n_head_kv,
        head_dim_k: head_dim,
        head_dim_v: head_dim,
        block_tokens,
        dtype_k: dtype,
        dtype_v: dtype,
    };
    let derived = layout.validate().expect("layout");
    let mut opts = ContextOptions::default();
    opts.n_ctx = 64;
    opts.n_batch = 16;
    opts.n_ubatch = 16;
    opts.n_seq_max = 3;
    opts.n_threads = 1;
    opts.n_threads_batch = 1;
    opts.flash_attn = FlashAttnType::Disabled;
    opts.type_k = dtype;
    opts.type_v = dtype;
    opts.paged_kv = true;
    let mut baseline_opts = opts.clone();
    baseline_opts.paged_kv = false;
    baseline_opts.n_seq_max = 1;

    let tokens_a = [1u32, 2, 3];
    let tokens_b = [4u32, 5, 6];
    let mut baseline_a = Context::open(&model, &baseline_opts).expect("baseline A");
    let expected_a = decode_batch_last(&mut baseline_a, vocab, &tokens_a, 0);
    let mut baseline_b = Context::open(&model, &baseline_opts).expect("baseline B");
    let expected_b = decode_batch_last(&mut baseline_b, vocab, &tokens_b, 0);
    let mut baseline_single = Context::open(&model, &baseline_opts).expect("baseline single");
    let expected_single = decode_step(&mut baseline_single, vocab, 9, 0);

    let mut paged = Context::open(&model, &opts).expect("paged context");
    paged
        .gpu_paged_kv_open(&runtime, device, layout)
        .expect("open model GPU paged KV");
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("transfer stream");
    let blocks: [(u64, u64, bool); 6] = [
        (41, 1001, false),
        (7, 1002, false),
        (99, 1003, false),
        (13, 1004, false),
        (21, 1005, false),
        (55, 1006, true),
    ];
    let mut owners = Vec::new();
    let mut refs = Vec::new();
    for (block_id, resource_id, immutable) in blocks {
        let owner_k = runtime
            .allocate_device(device, derived.block_bytes_k)
            .expect("alloc k");
        let owner_v = runtime
            .allocate_device(device, derived.block_bytes_v)
            .expect("alloc v");
        upload_zero(&runtime, &stream, &owner_k, derived.block_bytes_k as usize);
        upload_zero(&runtime, &stream, &owner_v, derived.block_bytes_v as usize);
        let view_k = owner_k
            .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
            .expect("view k");
        let view_v = owner_v
            .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
            .expect("view v");
        paged
            .gpu_paged_kv_register_block(
                view_k,
                view_v,
                GpuPagedKvBlockDescriptor::new(resource_id, 1, block_id, 1, immutable),
            )
            .expect("register block");
        owners.push((owner_k, owner_v, resource_id));
        refs.push((resource_id, 1u64));
    }

    let make_views = || {
        let owner_k = runtime
            .allocate_device(device, derived.block_bytes_k)
            .expect("temp alloc k");
        let owner_v = runtime
            .allocate_device(device, derived.block_bytes_v)
            .expect("temp alloc v");
        upload_zero(&runtime, &stream, &owner_k, derived.block_bytes_k as usize);
        upload_zero(&runtime, &stream, &owner_v, derived.block_bytes_v as usize);
        let view_k = owner_k
            .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
            .expect("temp view k");
        let view_v = owner_v
            .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
            .expect("temp view v");
        (owner_k, owner_v, view_k, view_v)
    };
    let native_and_rust_counts = |paged: &Context| {
        (
            paged.gpu_paged_kv_state().unwrap().registered_blocks,
            paged.streaming_state().unwrap().paged_registered_blocks,
        )
    };
    assert_eq!(native_and_rust_counts(&paged), (6, 6));

    // Rust preflight must reject a duplicate live resource id before native
    // mutation; retrying the same block id with a fresh resource id succeeds.
    let (owner_k, owner_v, view_k, view_v) = make_views();
    let duplicate_resource = paged
        .gpu_paged_kv_register_block(
            view_k,
            view_v,
            GpuPagedKvBlockDescriptor::new(1001, 1, 58, 1, false),
        )
        .expect_err("duplicate live resource id");
    assert!(
        matches!(duplicate_resource, GpuError::InvalidArgument(_)),
        "{duplicate_resource:?}"
    );
    assert_eq!(native_and_rust_counts(&paged), (6, 6));
    assert!(matches!(
        paged.gpu_paged_kv_bind_sequence(2, 1, 0, &[58], 0),
        Err(GpuError::NotFound(_))
    ));
    let retry_k = owner_k
        .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
        .expect("retry view k");
    let retry_v = owner_v
        .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
        .expect("retry view v");
    paged
        .gpu_paged_kv_register_block(
            retry_k,
            retry_v,
            GpuPagedKvBlockDescriptor::new(1099, 1, 58, 1, false),
        )
        .expect("retry after preflight rejection");
    assert_eq!(native_and_rust_counts(&paged), (7, 7));
    let released = paged
        .gpu_paged_kv_release_block(1099, 1)
        .expect("release temporary block");
    assert!(!released.was_bound);
    assert_eq!(native_and_rust_counts(&paged), (6, 6));
    owners.push((owner_k, owner_v, 1099));

    // Released (resource_id, generation) history is checked before native
    // registration; a fresh generation is required to reuse the resource id.
    let (owner_k, owner_v, view_k, view_v) = make_views();
    let released_generation = paged
        .gpu_paged_kv_register_block(
            view_k,
            view_v,
            GpuPagedKvBlockDescriptor::new(1099, 1, 59, 1, false),
        )
        .expect_err("released generation reuse");
    assert!(
        matches!(released_generation, GpuError::InvalidArgument(_)),
        "{released_generation:?}"
    );
    assert_eq!(native_and_rust_counts(&paged), (6, 6));
    let fresh_k = owner_k
        .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
        .expect("fresh view k");
    let fresh_v = owner_v
        .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
        .expect("fresh view v");
    paged
        .gpu_paged_kv_register_block(
            fresh_k,
            fresh_v,
            GpuPagedKvBlockDescriptor::new(1099, 2, 59, 1, false),
        )
        .expect("fresh generation registration");
    assert_eq!(native_and_rust_counts(&paged), (7, 7));
    paged
        .gpu_paged_kv_release_block(1099, 2)
        .expect("release fresh generation block");
    assert_eq!(native_and_rust_counts(&paged), (6, 6));
    owners.push((owner_k, owner_v, 1099));

    // Duplicate native block id is also rejected before native mutation.
    let (owner_k, owner_v, view_k, view_v) = make_views();
    let duplicate_block = paged
        .gpu_paged_kv_register_block(
            view_k,
            view_v,
            GpuPagedKvBlockDescriptor::new(1100, 1, 41, 1, false),
        )
        .expect_err("duplicate block id");
    assert!(
        matches!(duplicate_block, GpuError::InvalidArgument(_)),
        "{duplicate_block:?}"
    );
    assert_eq!(native_and_rust_counts(&paged), (6, 6));
    let retry_k = owner_k
        .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
        .expect("block retry view k");
    let retry_v = owner_v
        .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
        .expect("block retry view v");
    paged
        .gpu_paged_kv_register_block(
            retry_k,
            retry_v,
            GpuPagedKvBlockDescriptor::new(1100, 1, 60, 1, false),
        )
        .expect("retry distinct block id");
    assert_eq!(native_and_rust_counts(&paged), (7, 7));
    paged
        .gpu_paged_kv_release_block(1100, 1)
        .expect("release block 60");
    assert_eq!(native_and_rust_counts(&paged), (6, 6));
    owners.push((owner_k, owner_v, 1100));

    // Two independent sequences mapped to different non-contiguous physical blocks.
    paged
        .gpu_paged_kv_bind_sequence(0, 1, 0, &[41, 7], 0)
        .expect("bind seq 0");
    paged
        .gpu_paged_kv_bind_sequence(1, 1, 0, &[99, 13], 0)
        .expect("bind seq 1");
    let got_a = decode_batch_last_on_sequence(&mut paged, vocab, 0, &tokens_a, 0);
    paged.synchronize();
    let got_b = decode_batch_last_on_sequence(&mut paged, vocab, 1, &tokens_b, 0);
    paged.synchronize();
    let diff_a = max_abs_diff(&expected_a, &got_a);
    let diff_b = max_abs_diff(&expected_b, &got_b);
    assert!(diff_a <= 2e-4, "sequence 0 parity diff {diff_a}");
    assert!(diff_b <= 2e-4, "sequence 1 parity diff {diff_b}");

    // One batch mixing both sequences (unequal-length continuation from the
    // already-committed state) must split per sequence and stay isolated.
    let expected_next_a = decode_step(&mut baseline_a, vocab, 7, 3);
    let expected_next_b = decode_step(&mut baseline_b, vocab, 8, 3);
    let mut mixed = BatchBuilder::new(vocab);
    mixed
        .push_on_sequences(7, 3, &[0], true)
        .expect("push seq 0 continuation");
    mixed
        .push_on_sequences(8, 3, &[1], true)
        .expect("push seq 1 continuation");
    paged
        .decode(&mixed.build().expect("mixed batch"))
        .expect("decode mixed multi-sequence batch");
    let got_next_a = paged.logits(0).expect("seq 0 logits").values().to_vec();
    let got_next_b = paged.logits(1).expect("seq 1 logits").values().to_vec();
    paged.synchronize();
    let diff_next_a = max_abs_diff(&expected_next_a, &got_next_a);
    let diff_next_b = max_abs_diff(&expected_next_b, &got_next_b);
    assert!(
        diff_next_a <= 2e-4,
        "mixed batch sequence 0 parity diff {diff_next_a}"
    );
    assert!(
        diff_next_b <= 2e-4,
        "mixed batch sequence 1 parity diff {diff_next_b}"
    );
    let state = paged.gpu_paged_kv_state().expect("state");
    assert_eq!(state.registered_blocks, 6);
    assert_eq!(state.mapped_blocks, 4);
    assert_eq!(state.active_sequences, 2);
    assert!(state.total_block_reads > 0);
    assert!(state.total_token_writes > 0);
    assert_eq!(state.registry.copied_bytes, 0);

    // Binding errors before mapping.
    let stale = paged
        .gpu_paged_kv_bind_sequence(2, 1, 7, &[21], 0)
        .expect_err("stale expected generation");
    assert!(matches!(stale, GpuError::StaleGeneration(_)), "{stale:?}");
    let missing = paged
        .gpu_paged_kv_bind_sequence(2, 1, 0, &[999], 0)
        .expect_err("missing block");
    assert!(matches!(missing, GpuError::NotFound(_)), "{missing:?}");
    let duplicate = paged
        .gpu_paged_kv_bind_sequence(2, 1, 0, &[21, 21], 0)
        .expect_err("duplicate block");
    assert!(
        matches!(duplicate, GpuError::InvalidArgument(_)),
        "{duplicate:?}"
    );
    let overflow = paged
        .gpu_paged_kv_bind_sequence(2, 1, 0, &[21], 3)
        .expect_err("capacity overflow");
    assert!(
        matches!(overflow, GpuError::InvalidArgument(_)),
        "{overflow:?}"
    );

    // A block shared by two sequences requires COW: writing through either
    // sequence must be rejected before the shared payload is mutated.
    paged
        .gpu_paged_kv_bind_sequence(2, 1, 0, &[41], 0)
        .expect("bind shared prefix");
    let shared = try_decode_batch_last_on_sequence(&mut paged, vocab, 2, &[9], 0)
        .expect_err("shared mutable block write must be rejected");
    assert!(!shared.to_string().is_empty());
    paged
        .gpu_paged_kv_unbind_sequence(2, 1)
        .expect("unbind shared sequence");

    // After unsharing, a private mutable block accepts the same decode and
    // matches the single-sequence baseline.
    paged
        .gpu_paged_kv_bind_sequence(2, 2, 0, &[21], 0)
        .expect("bind private block");
    let got_single = decode_batch_last_on_sequence(&mut paged, vocab, 2, &[9], 0);
    paged.synchronize();
    let diff_single = max_abs_diff(&expected_single, &got_single);
    assert!(
        diff_single <= 2e-4,
        "unshared sequence parity diff {diff_single}"
    );
    paged
        .gpu_paged_kv_unbind_sequence(2, 2)
        .expect("unbind private sequence");

    // Immutable blocks reject writes as well.
    paged
        .gpu_paged_kv_bind_sequence(2, 3, 0, &[55], 0)
        .expect("bind immutable block");
    let immutable = try_decode_batch_last_on_sequence(&mut paged, vocab, 2, &[9], 0)
        .expect_err("immutable block write must be rejected");
    assert!(!immutable.to_string().is_empty());
    paged
        .gpu_paged_kv_unbind_sequence(2, 3)
        .expect("unbind immutable sequence");

    // Mapped blocks cannot be released.
    let busy = paged
        .gpu_paged_kv_release_block(1001, 1)
        .expect_err("mapped block release must be busy");
    assert!(matches!(busy, GpuError::Busy(_)), "{busy:?}");
    paged
        .gpu_paged_kv_unbind_sequence(0, 1)
        .expect("unbind seq 0");
    paged
        .gpu_paged_kv_unbind_sequence(1, 1)
        .expect("unbind seq 1");

    // An unbound block release can be deferred by an operation lease.
    let lease = paged
        .gpu_paged_kv_acquire_operation_lease(&[NativeStreamingResourceRef::new(1005, 1)])
        .expect("operation lease");
    let deferred = paged
        .gpu_paged_kv_release_block(1005, 1)
        .expect("deferred release");
    assert!(deferred.deferred);
    assert!(paged.gpu_paged_kv_resource_observation(1005, 1).is_err());
    drop(lease);
    assert!(paged.gpu_paged_kv_resource_observation(1005, 1).is_err());

    for (resource_id, generation) in refs.iter().rev() {
        if *resource_id == 1005 {
            continue;
        }
        let outcome = paged
            .gpu_paged_kv_release_block(*resource_id, *generation)
            .expect("release block");
        assert!(!outcome.was_bound);
    }
    let state = paged.gpu_paged_kv_state().expect("final state");
    assert_eq!(state.registered_blocks, 0);
    assert_eq!(state.mapped_blocks, 0);
    assert_eq!(state.active_sequences, 0);
    assert_eq!(state.registry.live_resources, 0);
    assert_eq!(state.registry.bound_resources, 0);
    assert_eq!(state.registry.copied_bytes, 0);
    drop(paged);
    for (owner_k, owner_v, _) in &mut owners {
        assert_eq!(owner_k.info().unwrap().view_count, 0);
        assert_eq!(owner_v.info().unwrap().view_count, 0);
        owner_k.release().expect("release k owner");
        owner_v.release().expect("release v owner");
    }
    drop(stream);
    let stats = runtime.stats().expect("runtime stats");
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("runtime shutdown");
    println!(
        "model CUDA paged KV multi-sequence/COW OK: seq0_diff={diff_a:.9} seq1_diff={diff_b:.9} mixed0_diff={diff_next_a:.9} mixed1_diff={diff_next_b:.9} single_diff={diff_single:.9}"
    );
}

#[test]
#[ignore = "requires FORGE_PAGED_KV_MODEL=<local standard-attention GGUF> and R12.4 CUDA build"]
fn native_cuda_model_paged_kv_qwen25_real_prefill_decode_append() {
    let value = std::env::var_os("FORGE_PAGED_KV_MODEL")
        .or_else(|| std::env::var_os("FORGE_PAGED_KV_NATIVE_MODEL"))
        .expect("set FORGE_PAGED_KV_MODEL to a local standard-attention GGUF");
    let path = std::path::PathBuf::from(value);
    assert!(path.is_file(), "model not found: {}", path.display());
    let gpu = forge_core::enumerate_devices()
        .into_iter()
        .find(|device| matches!(device.device_type, DeviceType::Gpu | DeviceType::Igpu))
        .expect("CUDA GPU device");
    let (runtime, device) = mapped_cuda();
    let model = load_model(&path, Some(gpu));
    assert!(model.effective_gpu_layers().unwrap() > 0);
    let vocab = model.vocab_size().unwrap();
    let n_layer = model.n_layer().unwrap();
    let n_head = model.n_head().unwrap();
    let n_head_kv = model.n_head_kv().unwrap();
    let head_dim = model.n_embd().unwrap() / n_head;
    let block_tokens = 3u32;
    let dtype = DType::F16;
    let layout = GpuPagedKvLayout {
        n_layer,
        n_head,
        n_head_kv,
        head_dim_k: head_dim,
        head_dim_v: head_dim,
        block_tokens,
        dtype_k: dtype,
        dtype_v: dtype,
    };
    let derived = layout.validate().expect("layout");
    let mut opts = ContextOptions::default();
    opts.n_ctx = 64;
    opts.n_batch = 16;
    opts.n_ubatch = 16;
    opts.n_seq_max = 1;
    opts.n_threads = 4;
    opts.n_threads_batch = 4;
    opts.flash_attn = FlashAttnType::Disabled;
    opts.type_k = dtype;
    opts.type_v = dtype;
    opts.paged_kv = true;
    let mut nonflash_opts = opts.clone();
    nonflash_opts.paged_kv = false;
    let mut flash_opts = nonflash_opts.clone();
    flash_opts.flash_attn = FlashAttnType::Enabled;
    let mut baseline = Context::open(&model, &flash_opts).expect("flash baseline context");
    let mut nonflash_baseline =
        Context::open(&model, &nonflash_opts).expect("non-flash baseline context");
    let tokenizer = forge_core::Tokenizer::open(&model).expect("tokenizer");
    let prompt = tokenizer
        .encode(
            "The capital of France is",
            &forge_core::EncodeOptions::default(),
        )
        .expect("encode prompt");
    assert!(prompt.len() >= 4, "prompt too short: {}", prompt.len());
    let prompt_len = prompt.len() as u32;

    let baseline_prompt = decode_batch_last(&mut baseline, vocab, &prompt, 0);
    let nonflash_prompt = decode_batch_last(&mut nonflash_baseline, vocab, &prompt, 0);
    let baseline_next1 = decode_step(&mut baseline, vocab, 2, prompt_len);
    let nonflash_next1 = decode_step(&mut nonflash_baseline, vocab, 2, prompt_len);
    let baseline_next2 = decode_step(&mut baseline, vocab, 3, prompt_len + 1);
    let nonflash_next2 = decode_step(&mut nonflash_baseline, vocab, 3, prompt_len + 1);
    let baseline_next3 = decode_step(&mut baseline, vocab, 4, prompt_len + 2);
    let nonflash_next3 = decode_step(&mut nonflash_baseline, vocab, 4, prompt_len + 2);
    let baseline_next4 = decode_step(&mut baseline, vocab, 5, prompt_len + 3);

    let mut paged = Context::open(&model, &opts).expect("paged context");
    paged
        .gpu_paged_kv_open(&runtime, device, layout)
        .expect("open gpu paged kv");
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("transfer stream");
    let block_ids = [9001u64, 1207u64, 4409u64];
    let mut owners = Vec::new();
    let mut refs = Vec::new();
    for (index, block_id) in block_ids.iter().enumerate() {
        let owner_k = runtime
            .allocate_device(device, derived.block_bytes_k)
            .expect("alloc k");
        let owner_v = runtime
            .allocate_device(device, derived.block_bytes_v)
            .expect("alloc v");
        upload_zero(&runtime, &stream, &owner_k, derived.block_bytes_k as usize);
        upload_zero(&runtime, &stream, &owner_v, derived.block_bytes_v as usize);
        let view_k = owner_k
            .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
            .expect("view k");
        let view_v = owner_v
            .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
            .expect("view v");
        let resource_id = 3001 + index as u64;
        paged
            .gpu_paged_kv_register_block(
                view_k,
                view_v,
                GpuPagedKvBlockDescriptor::new(resource_id, 1, *block_id, 1, false),
            )
            .expect("register model block");
        owners.push((owner_k, owner_v, resource_id));
        refs.push((resource_id, 1u64));
    }
    let blocks_for_prompt = prompt.len().div_ceil(block_tokens as usize);
    paged
        .gpu_paged_kv_bind_sequence(0, 1, 0, &block_ids[..blocks_for_prompt], 0)
        .expect("bind initial sequence");
    let paged_prompt = decode_batch_last(&mut paged, vocab, &prompt, 0);
    paged.synchronize();
    let prompt_diff = max_abs_diff(&baseline_prompt, &paged_prompt);
    let prompt_spread = max_abs_diff(&nonflash_prompt, &baseline_prompt);
    assert_eq!(argmax(&baseline_prompt), argmax(&paged_prompt));
    assert!(
        prompt_diff <= prompt_spread * 1.5 + 0.25,
        "prompt diff {prompt_diff} exceeds baseline attention spread {prompt_spread}"
    );
    let prompt_overlap = top_k_overlap(&baseline_prompt, &paged_prompt, 10);
    assert!(
        prompt_overlap >= 8,
        "prompt top-10 overlap {prompt_overlap}"
    );

    let paged_next1 = decode_step(&mut paged, vocab, 2, prompt_len);
    paged.synchronize();
    let diff1 = max_abs_diff(&baseline_next1, &paged_next1);
    let spread1 = max_abs_diff(&nonflash_next1, &baseline_next1);
    assert_eq!(argmax(&baseline_next1), argmax(&paged_next1));
    assert!(
        diff1 <= spread1 * 1.5 + 0.25,
        "next1 diff {diff1} exceeds baseline attention spread {spread1}"
    );
    let overlap1 = top_k_overlap(&baseline_next1, &paged_next1, 10);
    assert!(overlap1 >= 8, "next1 top-10 overlap {overlap1}");

    // Extend the logical table across the page boundary for position 6.
    let committed = prompt_len + 1;
    paged
        .gpu_paged_kv_bind_sequence(0, 2, 1, &block_ids, committed)
        .expect("extend sequence across page boundary");
    let paged_next2 = decode_step(&mut paged, vocab, 3, prompt_len + 1);
    paged.synchronize();
    let diff2 = max_abs_diff(&baseline_next2, &paged_next2);
    let spread2 = max_abs_diff(&nonflash_next2, &baseline_next2);
    assert_eq!(argmax(&baseline_next2), argmax(&paged_next2));
    assert!(
        diff2 <= spread2 * 1.5 + 0.25,
        "next2 diff {diff2} exceeds baseline attention spread {spread2}"
    );
    let overlap2 = top_k_overlap(&baseline_next2, &paged_next2, 10);
    assert!(overlap2 >= 8, "next2 top-10 overlap {overlap2}");

    let paged_next3 = decode_step(&mut paged, vocab, 4, prompt_len + 2);
    paged.synchronize();
    let diff3 = max_abs_diff(&baseline_next3, &paged_next3);
    let spread3 = max_abs_diff(&nonflash_next3, &baseline_next3);
    assert_eq!(argmax(&baseline_next3), argmax(&paged_next3));
    assert!(
        diff3 <= spread3 * 1.5 + 0.25,
        "next3 diff {diff3} exceeds baseline attention spread {spread3}"
    );
    let overlap3 = top_k_overlap(&baseline_next3, &paged_next3, 10);
    assert!(overlap3 >= 8, "next3 top-10 overlap {overlap3}");

    // Self-consistency: paged batched prefill must equal paged sequential decode.
    let mut paged_seq = Context::open(&model, &opts).expect("paged sequential context");
    paged_seq
        .gpu_paged_kv_open(&runtime, device, layout)
        .expect("open sequential paged kv");
    let seq_block_ids = [6001u64, 3307u64, 7109u64];
    let mut seq_owners = Vec::new();
    let mut seq_refs = Vec::new();
    for (index, block_id) in seq_block_ids.iter().enumerate() {
        let owner_k = runtime
            .allocate_device(device, derived.block_bytes_k)
            .expect("alloc seq k");
        let owner_v = runtime
            .allocate_device(device, derived.block_bytes_v)
            .expect("alloc seq v");
        upload_zero(&runtime, &stream, &owner_k, derived.block_bytes_k as usize);
        upload_zero(&runtime, &stream, &owner_v, derived.block_bytes_v as usize);
        let view_k = owner_k
            .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
            .expect("seq view k");
        let view_v = owner_v
            .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
            .expect("seq view v");
        let resource_id = 4001 + index as u64;
        paged_seq
            .gpu_paged_kv_register_block(
                view_k,
                view_v,
                GpuPagedKvBlockDescriptor::new(resource_id, 1, *block_id, 1, false),
            )
            .expect("register seq model block");
        seq_owners.push((owner_k, owner_v, resource_id));
        seq_refs.push((resource_id, 1u64));
    }
    // Reverse the logical-to-physical mapping in a second paged context. The
    // same logical K/V pages are read from different physical block addresses,
    // so every logit must match the primary paged context.
    let reversed_block_ids = [seq_block_ids[2], seq_block_ids[1], seq_block_ids[0]];
    paged_seq
        .gpu_paged_kv_bind_sequence(0, 1, 0, &reversed_block_ids[..blocks_for_prompt], 0)
        .expect("bind reversed sequence mapping");
    let remapped_prompt = decode_batch_last(&mut paged_seq, vocab, &prompt, 0);
    paged_seq.synchronize();
    let remap_prompt_diff = max_abs_diff(&paged_prompt, &remapped_prompt);
    assert!(
        remap_prompt_diff <= 1e-5,
        "remapped paged prefill diff {remap_prompt_diff}"
    );
    let remapped_next1 = decode_step(&mut paged_seq, vocab, 2, prompt_len);
    paged_seq.synchronize();
    let remap_next1_diff = max_abs_diff(&paged_next1, &remapped_next1);
    assert!(
        remap_next1_diff <= 1e-5,
        "remapped paged next1 diff {remap_next1_diff}"
    );
    paged_seq
        .gpu_paged_kv_bind_sequence(0, 2, 1, &reversed_block_ids, committed)
        .expect("extend reversed sequence across page boundary");
    let remapped_next2 = decode_step(&mut paged_seq, vocab, 3, prompt_len + 1);
    paged_seq.synchronize();
    let remap_next2_diff = max_abs_diff(&paged_next2, &remapped_next2);
    assert!(
        remap_next2_diff <= 1e-5,
        "remapped paged next2 diff {remap_next2_diff}"
    );
    let remapped_next3 = decode_step(&mut paged_seq, vocab, 4, prompt_len + 2);
    paged_seq.synchronize();
    let remap_next3_diff = max_abs_diff(&paged_next3, &remapped_next3);
    assert!(
        remap_next3_diff <= 1e-5,
        "remapped paged next3 diff {remap_next3_diff}"
    );
    let uncorrupted_next4 = decode_step(&mut paged_seq, vocab, 5, prompt_len + 3);
    paged_seq.synchronize();
    let remap_next4_diff = max_abs_diff(&baseline_next4, &uncorrupted_next4);

    let state = paged.gpu_paged_kv_state().expect("state");
    assert!(state.native_attention_paged);
    assert_eq!(state.registered_blocks, 3);
    assert_eq!(state.mapped_blocks, 3);
    assert!(state.total_token_writes > 0);
    assert!(state.total_block_reads > 0);
    assert!(state.metadata_transfer_bytes > 0);
    assert_eq!(state.registry.copied_bytes, 0);

    // Corrupt the first external block and prove logits change relative to the
    // uncorrupted sequential paged run at the same position.
    let (owner_k, owner_v, _) = &owners[0];
    upload_zero(&runtime, &stream, owner_k, derived.block_bytes_k as usize);
    upload_zero(&runtime, &stream, owner_v, derived.block_bytes_v as usize);
    paged.synchronize();
    let corrupted = decode_step(&mut paged, vocab, 5, prompt_len + 3);
    paged.synchronize();
    let corruption_diff = max_abs_diff(&uncorrupted_next4, &corrupted);
    assert!(corruption_diff > 1e-2, "corruption diff {corruption_diff}");

    paged
        .gpu_paged_kv_unbind_sequence(0, 2)
        .expect("unbind paged sequence");
    paged_seq
        .gpu_paged_kv_unbind_sequence(0, 2)
        .expect("unbind sequential sequence");
    for (resource_id, generation) in refs.iter().rev() {
        let outcome = paged
            .gpu_paged_kv_release_block(*resource_id, *generation)
            .expect("release");
        assert!(!outcome.was_bound);
    }
    for (resource_id, generation) in seq_refs.iter().rev() {
        let outcome = paged_seq
            .gpu_paged_kv_release_block(*resource_id, *generation)
            .expect("release seq");
        assert!(!outcome.was_bound);
    }
    drop(paged);
    drop(paged_seq);
    for (owner_k, owner_v, _) in &mut owners {
        assert_eq!(owner_k.info().unwrap().view_count, 0);
        assert_eq!(owner_v.info().unwrap().view_count, 0);
        owner_k.release().unwrap();
        owner_v.release().unwrap();
    }
    for (owner_k, owner_v, _) in &mut seq_owners {
        assert_eq!(owner_k.info().unwrap().view_count, 0);
        assert_eq!(owner_v.info().unwrap().view_count, 0);
        owner_k.release().unwrap();
        owner_v.release().unwrap();
    }
    drop(stream);
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().expect("runtime shutdown");
    println!(
        "real model CUDA paged KV OK: layers={n_layer} heads={n_head}/{n_head_kv} head_dim={head_dim} prompt_tokens={} block_tokens={block_tokens} prompt_diff={prompt_diff:.9} spread={prompt_spread:.9} overlaps={prompt_overlap}/{overlap1}/{overlap2}/{overlap3} next1_diff={diff1:.9} spread1={spread1:.9} next2_diff={diff2:.9} spread2={spread2:.9} next3_diff={diff3:.9} spread3={spread3:.9} remap_diffs={remap_prompt_diff:.9}/{remap_next1_diff:.9}/{remap_next2_diff:.9}/{remap_next3_diff:.9} remapped_next4_vs_baseline={remap_next4_diff:.9} corruption_diff={corruption_diff:.9} reads={} writes={} metadata_bytes={}",
        prompt.len(),
        state.total_block_reads,
        state.total_token_writes,
        state.metadata_transfer_bytes
    );
}

#[test]
#[ignore = "requires R12.4 CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
fn native_cuda_standalone_sync_store_and_attn_hold_leases_until_sync() {
    let (runtime, device) = mapped_cuda();
    let layout = GpuPagedKvLayout {
        n_layer: 1,
        n_head: 1,
        n_head_kv: 1,
        head_dim_k: 4,
        head_dim_v: 4,
        block_tokens: 2,
        dtype_k: DType::F32,
        dtype_v: DType::F32,
    };
    let derived = layout.validate().unwrap();
    for phase in 0..2 {
        let mut gpu = GpuPagedKv::open(&runtime, device, layout).expect("open standalone paged KV");
        let owner_k = runtime
            .allocate_device(device, derived.block_bytes_k)
            .unwrap();
        let owner_v = runtime
            .allocate_device(device, derived.block_bytes_v)
            .unwrap();
        let view_k = owner_k
            .device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)
            .unwrap();
        let view_v = owner_v
            .device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)
            .unwrap();
        let resource_id = 6001 + phase as u64;
        gpu.register_block(
            view_k,
            view_v,
            GpuPagedKvBlockDescriptor::new(resource_id, 1, 60 + phase as u64, 1, false),
        )
        .expect("register block");
        gpu.bind_sequence(0, 1, 0, &[60 + phase as u64], 2)
            .expect("bind sequence");
        let backend = gpu.session().backend().clone();
        let k = forge_core::Tensor::from_f32(&backend, &[4, 1, 2], &[1.0; 8]).unwrap();
        let v = forge_core::Tensor::from_f32(&backend, &[4, 1, 2], &[2.0; 8]).unwrap();
        if phase == 0 {
            gpu.store_layer(0, 0, &[0, 1], &k, &v)
                .expect("sync store submission");
            drop(k);
            drop(v);
        } else {
            gpu.store_layer(0, 0, &[0, 1], &k, &v)
                .expect("store before attention");
            gpu.synchronize().unwrap();
            let q = forge_core::Tensor::from_f32(&backend, &[4, 1, 1], &[0.5; 4]).unwrap();
            let out = gpu
                .attn_layer(0, &q, &[1], &[0], true, 0.5)
                .expect("sync attention submission");
            drop(q);
            drop(out);
        }
        gpu.unbind_sequence(0, 1).expect("unbind sequence");
        let release = gpu.release_block(resource_id, 1).expect("release block");
        assert!(
            release.deferred,
            "synchronous store/attn must hold block leases until synchronize"
        );
        assert!(
            !release.was_bound,
            "paged KV block release is not a binding unbind"
        );
        gpu.synchronize().unwrap();
        assert_eq!(
            gpu.state().unwrap().registry.destroyed_resources,
            1,
            "deferred payload must be destroyed after synchronize clears leases"
        );
        drop(gpu);
        let mut owner_k = owner_k;
        let mut owner_v = owner_v;
        assert_eq!(owner_k.info().unwrap().view_count, 0);
        assert_eq!(owner_v.info().unwrap().view_count, 0);
        owner_k.release().unwrap();
        owner_v.release().unwrap();
    }
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    runtime.shutdown().unwrap();
}
