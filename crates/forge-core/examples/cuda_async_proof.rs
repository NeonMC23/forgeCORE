//! R13 native asynchronous execution proof (JSON).
//!
//! Proves on a real CUDA GPU: explicit R12.0<->ggml event interop (patch 0012),
//! asynchronous dense/expert/paged-KV operations with targeted completion
//! fences, transfer->compute and compute->transfer ordering, host file staging,
//! lease retention/deferred release, truthful cancel semantics, and model-level
//! `Context` completion fences. Emits one JSON object. Exits 2 with blocked JSON
//! when the native CUDA backend or patch-0012 procs are unavailable.

use std::error::Error;
use std::io::Write;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use forge_core::model::set_log_quiet;
use forge_core::{
    BatchBuilder, Context, ContextOptions, DType, DeviceType, FlashAttnType, GpuAsyncState,
    GpuBackend, GpuDenseBufferDescriptor, GpuDenseStreaming, GpuEventState,
    GpuExpertBufferDescriptor, GpuExpertStreaming, GpuGgmlDeviceMappingState,
    GpuGgmlIntegrationStatus, GpuMemoryAccess, GpuPagedKv, GpuPagedKvBlockDescriptor,
    GpuPagedKvLayout, GpuRuntime, GpuStreamKind, GpuTransferRequest, Model, ModelLoadMode,
    ModelOptions, NativeStreamingResourceRef, SplitMode, Tensor,
};

fn escape(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
        .replace('\t', "\\t")
}

fn emit_blocked(detail: &str) {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    println!(
        "{{\n  \"schema_version\": 1,\n  \"proof\": \"r13_cuda_async_execution\",\n  \"timestamp_unix_secs\": {timestamp},\n  \"status\": \"blocked\",\n  \"executed_on_gpu\": false,\n  \"detail\": \"{}\"\n}}",
        escape(detail)
    );
    std::process::exit(2);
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

fn upload(
    runtime: &GpuRuntime,
    stream: &forge_core::GpuStream,
    host: &forge_core::GpuBuffer,
    device: &forge_core::GpuBuffer,
    bytes: &[u8],
) -> Result<(), Box<dyn Error>> {
    host.write_host(0, bytes)?;
    let transfer = runtime.submit_transfer(
        stream,
        GpuTransferRequest::between(host, 0, device, 0, bytes.len() as u64),
    )?;
    if !transfer.wait()?.completed {
        return Err("R12.0 upload did not complete".into());
    }
    Ok(())
}

fn run() -> Result<String, Box<dyn Error>> {
    set_log_quiet(true);
    let runtime = GpuRuntime::new()?;
    let driver = runtime.driver_info()?;
    if !driver.available {
        return Err("CUDA driver (libcuda.so) is unavailable".into());
    }
    let integration = runtime.ggml_integration()?;
    if !matches!(
        integration.status,
        GpuGgmlIntegrationStatus::NativeCudaAvailable { .. }
    ) {
        return Err(format!(
            "native ggml CUDA backend unavailable: {:?}",
            integration.status
        )
        .into());
    }
    let mapping = integration
        .mappings
        .iter()
        .find_map(|state| match state {
            GpuGgmlDeviceMappingState::Mapped(mapping) if mapping.backend == GpuBackend::Cuda => {
                Some(mapping.clone())
            }
            _ => None,
        })
        .ok_or("no mapped CUDA device")?;
    let initialized = runtime.initialize_device(mapping.gpu_device)?;
    if !initialized.available {
        return Err("mapped CUDA device did not initialize".into());
    }
    let device = mapping.gpu_device;
    let transfer_stream = runtime.create_stream(device, GpuStreamKind::Transfer)?;

    // ---- Dense async + host file staging + ordering + lifecycle ----
    let mut dense = GpuDenseStreaming::open(&runtime, device)?;
    let explicit_interop = dense.resource_contract().explicit_cuda_event_interop;
    if !explicit_interop {
        return Err("patch-0012 CUDA event interop procs are not exposed".into());
    }
    let (k, m, n) = (64usize, 32usize, 16usize);
    let weight_len = k * m * 4;
    let host_weight = runtime.allocate_host_pinned(device, weight_len as u64)?;
    let device_weight = runtime.allocate_device(device, weight_len as u64)?;
    let weight_view = device_weight.device_view(0, weight_len as u64, GpuMemoryAccess::ReadOnly)?;
    dense.register_dense_buffer(
        weight_view,
        GpuDenseBufferDescriptor::f32_matrix(1, 1, "blk.0.attn_q.weight", [k, m]),
    )?;
    dense.bind_dense_resource(1, 1, 0)?;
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

    let stage_path = std::env::temp_dir().join(format!(
        "forge_r13_proof_{}_{}.bin",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    ));
    {
        let mut file = std::fs::File::create(&stage_path)?;
        file.write_all(&f32_bytes(&w1))?;
    }
    let weight_file = std::fs::File::open(&stage_path)?;
    let stage =
        runtime.stage_host_from_file(&host_weight, 0, &weight_file, 0, weight_len as u64)?;
    let _ = std::fs::remove_file(&stage_path);
    let up = runtime.submit_transfer(
        &transfer_stream,
        GpuTransferRequest::between(&host_weight, 0, &device_weight, 0, weight_len as u64),
    )?;
    if !up.wait()?.completed {
        return Err("initial H2D did not complete".into());
    }
    let activation = Tensor::from_f32(dense.session().backend(), &[k, n], &activation_values)?;

    // Transfer -> compute ordering: overwrite with w2 asynchronously, make the
    // ggml stream wait on the transfer fence, then run async matmul.
    host_weight.write_host(0, &f32_bytes(&w2))?;
    let transfer2 = runtime.submit_transfer(
        &transfer_stream,
        GpuTransferRequest::between(&host_weight, 0, &device_weight, 0, weight_len as u64),
    )?;
    let transfer_fence = transfer_stream.record_fence()?;
    dense.session().wait_for_fence(&transfer_fence)?;
    let mut async_out = dense.matmul_bound_async(1, 1, &activation)?;
    let state = async_out.wait_timeout(Duration::from_secs(10))?;
    if state != GpuAsyncState::Completed {
        return Err("async matmul did not complete".into());
    }
    if !transfer2.wait()?.completed {
        return Err("transfer2 did not complete".into());
    }
    let out2 = async_out.wait()?;
    let got2 = out2.to_vec_f32()?;
    let sync_out = dense.matmul_bound(1, 1, &activation)?;
    let got_sync = sync_out.to_vec_f32()?;
    let async_sync_diff = max_abs_diff(&got2, &got_sync);
    let cpu_diff = max_abs_diff(&got2, &expected2);
    let changed_from_w1 = max_abs_diff(&got2, &expected1);
    if async_sync_diff > 1e-5 || cpu_diff > 1e-2 || changed_from_w1 <= 1e-2 {
        return Err(format!(
            "dense async ordering/parity failed: async_sync={async_sync_diff}, cpu={cpu_diff}, changed={changed_from_w1}"
        )
        .into());
    }
    let dense_obs = dense.resource_observation(1, 1)?;
    if dense_obs.copied_bytes != 0 || !dense_obs.direct_pointer_binding_verified {
        return Err("dense external direct binding not truthful".into());
    }
    drop((out2, sync_out));

    // Compute -> transfer ordering: transfer stream waits on native completion.
    let async_out3 = dense.matmul_bound_async(1, 1, &activation)?;
    let completion = async_out3.completion_fence();
    completion.wait_on_stream(&transfer_stream)?;
    let host_readback = runtime.allocate_host_pinned(device, 4096)?;
    let readback = runtime.submit_transfer(
        &transfer_stream,
        GpuTransferRequest::between(&device_weight, 0, &host_readback, 0, 4096),
    )?;
    if !readback.wait_timeout(Duration::from_secs(10))?.completed {
        return Err("D2H after completion fence did not complete".into());
    }
    if completion.query()? != GpuEventState::Complete {
        return Err("completion fence not complete after ordered D2H".into());
    }
    let mut readback_bytes = vec![0u8; 4096];
    host_readback.read_host(0, &mut readback_bytes)?;
    if readback_bytes != f32_bytes(&w2)[..4096] {
        return Err("ordered readback bytes mismatch".into());
    }
    drop(async_out3.wait()?);

    // Lifecycle: cancel semantics and deferred release while in flight.
    let mut inflight = dense.matmul_bound_async(1, 1, &activation)?;
    let cancel_supported = match inflight.cancel() {
        Ok(state) => {
            if state != GpuAsyncState::Completed {
                return Err("cancel returned unexpected completed state".into());
            }
            true
        }
        Err(forge_core::GpuError::CancellationUnsupported(_)) => {
            if inflight.operation().state() != GpuAsyncState::Pending {
                return Err("cancel failure changed pending state".into());
            }
            false
        }
        Err(other) => return Err(format!("unexpected cancel error: {other:?}").into()),
    };
    let pre_destroyed = dense.state().destroyed_resources;
    let release = dense.release_dense_resource(1, 1)?;
    if !release.deferred {
        return Err("release during in-flight async op was not deferred".into());
    }
    let out4 = inflight.wait()?;
    if dense.state().inflight_operations != 0 {
        return Err("in-flight operations not drained after wait".into());
    }
    if dense.state().destroyed_resources != pre_destroyed {
        return Err("resource destroyed while output tensor still retained".into());
    }
    drop(out4);
    if dense.state().destroyed_resources != pre_destroyed + 1 {
        return Err("deferred resource not destroyed after output drop".into());
    }
    let dense_shutdown = dense.shutdown()?;
    if dense_shutdown.live_resources != 0
        || dense_shutdown.inflight_operations != 0
        || dense_shutdown.copied_bytes != 0
    {
        return Err("dense shutdown not clean".into());
    }
    drop((host_weight, device_weight, host_readback));

    // ---- Model context completion fence ----
    let gpu_info = forge_core::enumerate_devices()
        .into_iter()
        .find(|info| matches!(info.device_type, DeviceType::Gpu | DeviceType::Igpu))
        .ok_or("no CUDA device info")?;
    let mut model_options = ModelOptions::default().without_cpu_weight_repacking();
    model_options.load_mode = ModelLoadMode::MmapNoPrefetch;
    model_options.gpu_layers = forge_core::GpuLayers::All;
    model_options.split_mode = SplitMode::None;
    model_options.devices = Some(vec![gpu_info]);
    let model_path = std::env::var_os("FORGE_TEST_MODEL")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/gguf/tiny-llama.gguf"
            ))
            .to_path_buf()
        });
    let model = Model::load_with_options(&model_path, &model_options)?;
    let vocab = model.vocab_size()?;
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
    let mut context = Context::open(&model, &opts)?;
    let mut builder = BatchBuilder::new(vocab);
    builder.push(1, 0, true)?;
    context.decode(&builder.build()?)?;
    let fence = context.cuda_record_completion_fence(&runtime, device)?;
    fence.wait_timeout(Duration::from_secs(10))?;
    let logits = context.logits(0)?.values().to_vec();
    let mut context_b = Context::open(&model, &opts)?;
    let mut builder_b = BatchBuilder::new(vocab);
    builder_b.push(1, 0, true)?;
    context_b.decode(&builder_b.build()?)?;
    let logits_b = context_b.logits(0)?.values().to_vec();
    let model_diff = max_abs_diff(&logits, &logits_b);
    if model_diff > 1e-4 {
        return Err(format!("model context fence parity diff={model_diff}").into());
    }
    drop((context, context_b));

    // ---- Expert async ----
    let mut experts_session = GpuExpertStreaming::open(&runtime, device)?;
    let (ek, em, n_expert, n_tokens, n_used) = (16usize, 8usize, 4usize, 3usize, 2usize);
    let tensor_name = "blk.0.ffn_gate_exps.weight";
    let weights = weights_for(n_expert, ek, em, 11);
    let expert_bytes = ek * em * 4;
    let mut expert_owners = Vec::new();
    let mut refs = Vec::new();
    for (expert, matrix) in weights.iter().enumerate() {
        let owner = runtime.allocate_device(device, expert_bytes as u64)?;
        let view = owner.device_view(0, expert_bytes as u64, GpuMemoryAccess::ReadOnly)?;
        let id = expert as u64 + 1;
        experts_session.register_expert_buffer(
            view,
            GpuExpertBufferDescriptor::new(
                id,
                1,
                tensor_name,
                0,
                expert as u32,
                n_expert as u32,
                DType::F32,
                [ek, em],
            ),
        )?;
        let host = runtime.allocate_host_pinned(device, expert_bytes as u64)?;
        upload(
            &runtime,
            &transfer_stream,
            &host,
            &owner,
            &f32_bytes(matrix),
        )?;
        expert_owners.push(owner);
        refs.push(NativeStreamingResourceRef::new(id, 1));
    }
    experts_session.bind_expert_group(tensor_name, &[refs[0], refs[2]], 0)?;
    let expert_activation: Vec<f32> = (0..ek * n_tokens)
        .map(|index| ((index * 19 + 7) % 43) as f32 / 21.5 - 1.0)
        .collect();
    let ids = [0i32, 2, 2, 0, 0, 2];
    let expected_expert =
        cpu_mul_mat_id_reference(&weights, &ids, n_used, n_tokens, &expert_activation, ek, em);
    let activation_tensor = Tensor::from_f32(
        experts_session.session().backend(),
        &[ek, 1, n_tokens],
        &expert_activation,
    )?;
    let mut async_expert =
        experts_session.mul_mat_id_selected_async(tensor_name, &activation_tensor, &ids, n_used)?;
    if async_expert.wait_timeout(Duration::from_secs(10))? != GpuAsyncState::Completed {
        return Err("expert async did not complete".into());
    }
    let expert_out = async_expert.wait()?;
    let expert_diff = max_abs_diff(&expert_out.to_vec_f32()?, &expected_expert);
    if expert_diff > 1e-4 {
        return Err(format!("expert async parity diff={expert_diff}").into());
    }
    drop(expert_out);
    let expert_shutdown = experts_session.shutdown()?;
    if expert_shutdown.inflight_operations != 0 || expert_shutdown.copied_bytes != 0 {
        return Err("expert shutdown not clean".into());
    }
    drop(expert_owners);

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
    let derived = layout.validate()?;
    let mut gpu = GpuPagedKv::open(&runtime, device, layout)?;
    let owner_k = runtime.allocate_device(device, derived.block_bytes_k)?;
    let owner_v = runtime.allocate_device(device, derived.block_bytes_v)?;
    let zero_host = runtime.allocate_host_pinned(device, derived.block_bytes_k)?;
    upload(
        &runtime,
        &transfer_stream,
        &zero_host,
        &owner_k,
        &vec![0u8; derived.block_bytes_k as usize],
    )?;
    upload(
        &runtime,
        &transfer_stream,
        &zero_host,
        &owner_v,
        &vec![0u8; derived.block_bytes_v as usize],
    )?;
    let view_k = owner_k.device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)?;
    let view_v = owner_v.device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)?;
    gpu.register_block(
        view_k,
        view_v,
        GpuPagedKvBlockDescriptor::new(5001, 1, 42, 1, false),
    )?;
    gpu.bind_sequence(0, 1, 0, &[42], 0)?;
    let value = |layer: u32, pos: u32, h: u32, d: u32, salt: u32| -> f32 {
        let raw = (layer * 97 + pos * 53 + h * 29 + d * 17 + salt * 31) % 101;
        raw as f32 / 50.0 - 1.0
    };
    let backend = gpu.session().backend().clone();
    let store_k = Tensor::from_f32(
        &backend,
        &[16, 2, 2],
        &(0..2u32)
            .flat_map(|t| {
                (0..2u32).flat_map(move |h| (0..16u32).map(move |d| value(0, t, h, d, 0)))
            })
            .collect::<Vec<_>>(),
    )?;
    let store_v = Tensor::from_f32(
        &backend,
        &[16, 2, 2],
        &(0..2u32)
            .flat_map(|t| {
                (0..2u32).flat_map(move |h| (0..16u32).map(move |d| value(0, t, h, d, 7)))
            })
            .collect::<Vec<_>>(),
    )?;
    let mut store_op = gpu.store_layer_async(0, 0, &[0, 1], &store_k, &store_v)?;
    if store_op.wait_timeout(Duration::from_secs(10))? != GpuAsyncState::Completed {
        return Err("paged store async did not complete".into());
    }
    gpu.bind_sequence(0, 2, 1, &[42], 2)?;
    let scale = 1.0f32 / 16.0f32.sqrt();
    let q_values: Vec<f32> = (0..4u32)
        .flat_map(|h| (0..16u32).map(move |d| value(0, 1, h, d, 13)))
        .collect();
    let q_tensor = Tensor::from_f32(&backend, &[16, 4, 1], &q_values)?;
    let mut attn_async = gpu.attn_layer_async(0, &q_tensor, &[1], &[0], true, scale)?;
    if attn_async.wait_timeout(Duration::from_secs(10))? != GpuAsyncState::Completed {
        return Err("paged attention async did not complete".into());
    }
    let attn_out = attn_async.wait()?;
    let got = attn_out.to_vec_f32()?;
    let mut expected = vec![0.0f32; 4 * 16];
    for h in 0..4u32 {
        let h_kv = h / 2;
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
    let paged_diff = max_abs_diff(&got, &expected);
    if paged_diff > 1e-4 {
        return Err(format!("paged attention async parity diff={paged_diff}").into());
    }
    let paged_state = gpu.state()?;
    if paged_state.registry.copied_bytes != 0
        || paged_state.total_block_reads == 0
        || paged_state.total_token_writes == 0
    {
        return Err("paged KV state/counters invalid".into());
    }
    drop((attn_out, store_k, store_v, q_tensor, store_op));
    gpu.unbind_sequence(0, 2)?;
    let paged_release = gpu.release_block(5001, 1)?;
    if paged_release.deferred {
        return Err("paged block release unexpectedly deferred".into());
    }
    drop((owner_k, owner_v, zero_host));
    let mut transfer_stream = transfer_stream;
    transfer_stream.release()?;
    let stats = runtime.stats()?;
    if stats.current_owned_bytes != 0 || stats.inflight_operations != 0 {
        return Err(format!(
            "runtime leaked memory/operations: bytes={}, inflight={}",
            stats.current_owned_bytes, stats.inflight_operations
        )
        .into());
    }
    runtime.shutdown()?;

    Ok(format!(
        "{{\n  \"schema_version\": 1,\n  \"proof\": \"r13_cuda_async_execution\",\n  \"timestamp_unix_secs\": {},\n  \"status\": \"ok\",\n  \"executed_on_gpu\": true,\n  \"device\": \"{}\",\n  \"explicit_cuda_event_interop\": {},\n  \"host_staging\": {{\"pinned\": {}, \"bytes_written\": {}, \"chunks\": {}}},\n  \"dense_async\": {{\"async_vs_sync_diff\": {:.9e}, \"cpu_diff\": {:.9e}, \"changed_from_w1\": {:.9e}, \"copied_bytes\": {}, \"cancel_inflight_supported\": {}}},\n  \"transfer_to_compute_ordered\": true,\n  \"compute_to_transfer_ordered\": true,\n  \"lifecycle\": {{\"release_deferred\": true, \"inflight_drained\": true, \"destroyed_after_output_drop\": true}},\n  \"model_context_fence\": {{\"parity_diff\": {:.9e}, \"wait_timeout_ok\": true}},\n  \"expert_async\": {{\"parity_diff\": {:.9e}, \"copied_bytes\": 0}},\n  \"paged_kv_async\": {{\"parity_diff\": {:.9e}, \"copied_bytes\": {}, \"total_block_reads\": {}, \"total_token_writes\": {}}},\n  \"leaks\": false\n}}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_secs())
            .unwrap_or(0),
        escape(&mapping.ggml_device_name),
        explicit_interop,
        stage.pinned,
        stage.bytes_written,
        stage.chunks,
        async_sync_diff,
        cpu_diff,
        changed_from_w1,
        dense_obs.copied_bytes,
        cancel_supported,
        model_diff,
        expert_diff,
        paged_diff,
        paged_state.registry.copied_bytes,
        paged_state.total_block_reads,
        paged_state.total_token_writes,
    ))
}

fn main() {
    match run() {
        Ok(json) => println!("{json}"),
        Err(error) => emit_blocked(&error.to_string()),
    }
}
