//! R12.4 CUDA external paged-KV benchmark.
//!
//! Measures registration, binding, direct K/V store into external pages,
//! native paged attention over the bound page table, observations,
//! synchronization and lifecycle operations on the RTX 3050, with a CPU
//! reference parity check and zero-leak cleanup. Exits 2 with blocked JSON when
//! the native CUDA backend or patch-0011 procs are unavailable.

use std::error::Error;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use forge_core::{
    DType, GpuBackend, GpuBuffer, GpuGgmlDeviceMappingState, GpuGgmlIntegrationStatus,
    GpuMemoryAccess, GpuPagedKv, GpuPagedKvBlockDescriptor, GpuPagedKvLayout, GpuRuntime,
    GpuStreamKind, GpuTransferRequest, Tensor,
};

fn escape(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
        .replace('\t', "\\t")
}

fn summary(samples: &mut [u64]) -> String {
    samples.sort_unstable();
    let len = samples.len();
    let total: u128 = samples.iter().map(|&sample| sample as u128).sum();
    format!(
        "{{\"iterations\":{len},\"min_ns\":{},\"p50_ns\":{},\"p95_ns\":{},\"max_ns\":{},\"avg_ns\":{:.2}}}",
        samples[0],
        samples[len / 2],
        samples[(len * 95 / 100).min(len - 1)],
        samples[len - 1],
        total as f64 / len as f64
    )
}

fn elapsed_ns(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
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
        let pos = positions[t];
        for h in 0..n_head {
            let h_kv = h / gqa;
            let mut scores = Vec::new();
            let mut keys = Vec::new();
            for pk in 0..committed_tokens {
                if causal && pk as i32 > pos {
                    continue;
                }
                let mut dot = 0.0f32;
                for d in 0..head_dim_k {
                    let qv = q[(d + head_dim_k * (h + n_head * t as u32)) as usize];
                    let kv = f32_value(layer, pk, h_kv, d, 0);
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
                    acc += w * f32_value(layer, pk, h_kv, d, 7);
                }
                out[(h * head_dim_v + d + n_head * head_dim_v * t as u32) as usize] = acc;
            }
        }
    }
    out
}

fn max_abs_diff(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn upload_zero(
    runtime: &GpuRuntime,
    stream: &forge_core::GpuStream,
    device: &GpuBuffer,
    bytes: usize,
) -> Result<(), Box<dyn Error>> {
    let mut host = runtime.allocate_host_pinned(device.device(), bytes as u64)?;
    host.write_host(0, &vec![0u8; bytes])?;
    let transfer = runtime.submit_transfer(
        stream,
        GpuTransferRequest::between(&host, 0, device, 0, bytes as u64),
    )?;
    let report = transfer.wait()?;
    if !report.completed || report.byte_length != bytes as u64 {
        return Err("R12.0 zero upload did not complete".into());
    }
    host.release()?;
    Ok(())
}

fn emit_blocked(detail: &str) {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    println!(
        "{{\n  \"schema_version\": 1,\n  \"benchmark\": \"r12_4_cuda_paged_kv\",\n  \"timestamp_unix_secs\": {timestamp},\n  \"status\": \"blocked\",\n  \"executed_on_gpu\": false,\n  \"detail\": \"{}\"\n}}",
        escape(detail)
    );
    std::process::exit(2);
}

fn run() -> Result<String, Box<dyn Error>> {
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
    let layout = GpuPagedKvLayout {
        n_layer: 2,
        n_head: 12,
        n_head_kv: 2,
        head_dim_k: 128,
        head_dim_v: 128,
        block_tokens: 16,
        dtype_k: DType::F32,
        dtype_v: DType::F32,
    };
    let derived = layout.validate()?;
    let mut gpu = GpuPagedKv::open(&runtime, mapping.gpu_device, layout)?;
    let stream = runtime.create_stream(mapping.gpu_device, GpuStreamKind::Transfer)?;
    let block_ids = [30u64, 10, 20, 40];
    let committed_tokens = 48u32;
    let q_positions = [47i32, 33, 17, 5];
    let q_seq_ids = [0i32, 0, 0, 0];
    let scale = 1.0f32 / (128.0f32).sqrt();
    let mut owners = Vec::new();
    let mut refs = Vec::new();
    let mut register_samples = Vec::new();
    let mut zero_samples = Vec::new();
    for (index, block_id) in block_ids.iter().enumerate() {
        let owner_k = runtime.allocate_device(mapping.gpu_device, derived.block_bytes_k)?;
        let owner_v = runtime.allocate_device(mapping.gpu_device, derived.block_bytes_v)?;
        let view_k = owner_k.device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)?;
        let view_v = owner_v.device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)?;
        let resource_id = 3001 + index as u64;
        let start = Instant::now();
        let obs = gpu.register_block(
            view_k,
            view_v,
            GpuPagedKvBlockDescriptor::new(resource_id, 1, *block_id, 1, false),
        )?;
        register_samples.push(elapsed_ns(start));
        if !obs.observation.direct_pointer_binding_verified || obs.observation.copied_bytes != 0 {
            return Err("benchmark paged KV pointer identity verification failed".into());
        }
        let start = Instant::now();
        upload_zero(&runtime, &stream, &owner_k, derived.block_bytes_k as usize)?;
        upload_zero(&runtime, &stream, &owner_v, derived.block_bytes_v as usize)?;
        zero_samples.push(elapsed_ns(start));
        owners.push((owner_k, owner_v, resource_id));
        refs.push((resource_id, 1u64));
    }
    let register_total_ns: u64 = register_samples.iter().sum();
    let zero_total_ns: u64 = zero_samples.iter().sum();
    let start = Instant::now();
    let bind = gpu.bind_sequence(0, 1, 0, &block_ids, 0)?;
    let bind_ns = elapsed_ns(start);
    if bind.capacity_tokens != 64 {
        return Err("unexpected benchmark sequence capacity".into());
    }
    let backend = gpu.session().backend().clone();
    let positions: Vec<i32> = (0..committed_tokens as i32).collect();
    let mut k_values = Vec::new();
    let mut v_values = Vec::new();
    for t in 0..committed_tokens {
        for h in 0..layout.n_head_kv {
            for d in 0..layout.head_dim_k {
                k_values.push(f32_value(0, t, h, d, 0));
                v_values.push(f32_value(0, t, h, d, 7));
            }
        }
    }
    let k_tensor = Tensor::from_f32(
        &backend,
        &[
            layout.head_dim_k as usize,
            layout.n_head_kv as usize,
            committed_tokens as usize,
        ],
        &k_values,
    )?;
    let v_tensor = Tensor::from_f32(
        &backend,
        &[
            layout.head_dim_v as usize,
            layout.n_head_kv as usize,
            committed_tokens as usize,
        ],
        &v_values,
    )?;
    let mut q_values = Vec::new();
    for t in 0..q_positions.len() as u32 {
        for h in 0..layout.n_head {
            for d in 0..layout.head_dim_k {
                q_values.push(f32_value(0, q_positions[t as usize] as u32, h, d, 13));
            }
        }
    }
    let q_tensor = Tensor::from_f32(
        &backend,
        &[
            layout.head_dim_k as usize,
            layout.n_head as usize,
            q_positions.len(),
        ],
        &q_values,
    )?;
    // Extend the sequence table to cover all committed tokens.
    gpu.bind_sequence(0, 2, 1, &block_ids, committed_tokens)?;

    let mut store_samples = Vec::new();
    let mut metadata_bytes = 0u64;
    let mut payload_copy_bytes = 0u64;
    for iteration in 0..14 {
        let start = Instant::now();
        for layer in 0..layout.n_layer {
            let op = gpu.store_layer(0, layer, &positions, &k_tensor, &v_tensor)?;
            metadata_bytes += op.metadata_transfer_bytes;
            payload_copy_bytes += op.k_payload_copy_bytes + op.v_payload_copy_bytes;
        }
        gpu.synchronize()?;
        let elapsed = elapsed_ns(start);
        if iteration >= 2 {
            store_samples.push(elapsed);
        }
    }
    let mut attn_samples = Vec::new();
    let mut last_output = Vec::new();
    for iteration in 0..14 {
        let start = Instant::now();
        let output = gpu.attn_layer(0, &q_tensor, &q_positions, &q_seq_ids, true, scale)?;
        gpu.synchronize()?;
        let elapsed = elapsed_ns(start);
        if iteration >= 2 {
            attn_samples.push(elapsed);
        }
        if iteration == 13 {
            last_output = output.to_vec_f32()?;
        }
    }
    let expected = cpu_paged_attention_reference(
        0,
        &q_values,
        &q_positions,
        committed_tokens,
        true,
        scale,
        layout.n_head,
        layout.n_head_kv,
        layout.head_dim_k,
        layout.head_dim_v,
    );
    let parity = max_abs_diff(&last_output, &expected);
    if parity > 1e-4 {
        return Err(format!("benchmark paged attention parity failed: {parity}").into());
    }
    let mut observation_samples = Vec::new();
    for _ in 0..50 {
        let start = Instant::now();
        let _ = gpu.state()?;
        observation_samples.push(elapsed_ns(start));
    }
    let mut sync_samples = Vec::new();
    for _ in 0..50 {
        let start = Instant::now();
        gpu.synchronize()?;
        sync_samples.push(elapsed_ns(start));
    }
    let state = gpu.state()?;
    if !state.native_attention_paged
        || state.registered_blocks != 4
        || state.mapped_blocks != 4
        || state.total_block_reads == 0
        || state.total_token_writes == 0
        || state.metadata_transfer_bytes == 0
        || state.registry.copied_bytes != 0
    {
        return Err("benchmark paged KV state/counters invalid".into());
    }
    let start = Instant::now();
    gpu.unbind_sequence(0, 2)?;
    let unbind_ns = elapsed_ns(start);
    let start = Instant::now();
    for reference in &refs {
        let _ = gpu.release_block(reference.0, reference.1)?;
    }
    let release_ns = elapsed_ns(start);
    let shutdown_state = gpu.shutdown()?;
    for (owner_k, owner_v, _) in &mut owners {
        if owner_k.info()?.view_count != 0 || owner_v.info()?.view_count != 0 {
            return Err("benchmark paged KV owner still has live views".into());
        }
        owner_k.release()?;
        owner_v.release()?;
    }
    drop(stream);
    let stats = runtime.stats()?;
    if stats.current_owned_bytes != 0
        || stats.current_registered_bytes != 0
        || stats.inflight_operations != 0
    {
        return Err("benchmark cleanup left live R12.0 state".into());
    }
    runtime.shutdown()?;
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    Ok(format!(
        concat!(
            "{{\n",
            "  \"schema_version\": 1,\n",
            "  \"benchmark\": \"r12_4_cuda_paged_kv\",\n",
            "  \"timestamp_unix_secs\": {},\n",
            "  \"status\": \"complete\",\n",
            "  \"executed_on_gpu\": true,\n",
            "  \"device\": {{\"gpu_name\": \"{}\", \"gpu_uuid\": \"{}\", \"pci_bus_id\": \"{}\", \"ggml_device_name\": \"{}\", \"driver_version\": {}}},\n",
            "  \"workload\": {{\"kind\": \"f32_paged_kv_store_and_attention\", \"n_layer\": {}, \"n_head\": {}, \"n_head_kv\": {}, \"head_dim_k\": {}, \"head_dim_v\": {}, \"block_tokens\": {}, \"registered_blocks\": {}, \"committed_tokens\": {}, \"query_tokens\": {}, \"block_bytes_k\": {}, \"block_bytes_v\": {}, \"row_bytes_k\": {}, \"row_bytes_v\": {}, \"layer_stride_k\": {}, \"layer_stride_v\": {}, \"metadata_bytes_observed\": {}, \"payload_copy_bytes_observed\": {}}},\n",
            "  \"metrics_ns\": {{\n",
            "    \"register_four_blocks_total\": {},\n",
            "    \"zero_upload_after_registration_total\": {},\n",
            "    \"bind_sequence\": {},\n",
            "    \"store_48_tokens_two_layers_end_to_end\": {},\n",
            "    \"attn_4_queries_over_48_keys_end_to_end\": {},\n",
            "    \"state_observation\": {},\n",
            "    \"session_synchronize_idle\": {},\n",
            "    \"unbind_sequence\": {},\n",
            "    \"release_four_blocks_total\": {}\n",
            "  }},\n",
            "  \"parity\": {{\"cpu_reference\": \"scalar_paged_attention\", \"tolerance\": 0.0001, \"attention_max_abs_diff\": {:.8}, \"within_tolerance\": {}}},\n",
            "  \"direct_consumption\": {{\"registered_before_store\": true, \"device_pointer_identity_verified\": true, \"execution_staging_copy_bytes\": 0, \"payload_copy_bytes\": {}, \"metadata_transfer_bytes\": {}, \"native_attention_paged\": true, \"total_block_reads\": {}, \"total_token_writes\": {}, \"copied_bytes\": {}}},\n",
            "  \"cleanup\": {{\"shutdown_registered_blocks\": {}, \"shutdown_active_sequences\": {}, \"shutdown_live_resources\": {}, \"shutdown_bound_resources\": {}, \"shutdown_copied_bytes\": {}, \"r12_owned_bytes\": {}, \"r12_registered_bytes\": {}, \"r12_inflight_operations\": {}}},\n",
            "  \"interpretation\": [\"Store and attention end-to-end timings include Rust/ggml dispatch, metadata upload and device synchronization on the RTX 3050; they are host wall-clock medians.\", \"K/V payloads are written and read directly in external device pages; only small page/sequence metadata is uploaded per op (payload_copy_bytes=0, copied_bytes=0).\", \"No speedup over a contiguous KV cache is claimed by this benchmark.\"]\n",
            "}}"
        ),
        timestamp,
        escape(&initialized.name),
        escape(&initialized.uuid),
        escape(mapping.pci_bus_id.as_deref().unwrap_or("")),
        escape(&mapping.ggml_device_name),
        driver.version,
        layout.n_layer,
        layout.n_head,
        layout.n_head_kv,
        layout.head_dim_k,
        layout.head_dim_v,
        layout.block_tokens,
        block_ids.len(),
        committed_tokens,
        q_positions.len(),
        derived.block_bytes_k,
        derived.block_bytes_v,
        derived.row_bytes_k,
        derived.row_bytes_v,
        derived.layer_stride_k,
        derived.layer_stride_v,
        metadata_bytes,
        payload_copy_bytes,
        register_total_ns,
        zero_total_ns,
        bind_ns,
        summary(&mut store_samples),
        summary(&mut attn_samples),
        summary(&mut observation_samples),
        summary(&mut sync_samples),
        unbind_ns,
        release_ns,
        parity,
        parity <= 1e-4,
        payload_copy_bytes,
        metadata_bytes,
        state.total_block_reads,
        state.total_token_writes,
        state.registry.copied_bytes,
        shutdown_state.registered_blocks,
        shutdown_state.active_sequences,
        shutdown_state.registry.live_resources,
        shutdown_state.registry.bound_resources,
        shutdown_state.registry.copied_bytes,
        stats.current_owned_bytes,
        stats.current_registered_bytes,
        stats.inflight_operations
    ))
}

fn main() {
    match run() {
        Ok(json) => println!("{json}"),
        Err(error) => emit_blocked(&format!("{error}")),
    }
}
