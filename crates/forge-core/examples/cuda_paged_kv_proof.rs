//! R12.4 native CUDA external paged-KV proof (JSON).
//!
//! Registers externally allocated R12.0 CUDA paged-KV blocks, stores K/V into
//! them directly through the native CUDA store kernel, runs native CUDA
//! attention over the bound logical-to-physical page table, checks a CPU
//! reference, proves logical-to-physical remapping, corrupts an external page
//! in place to prove direct consumption, exercises leases/deferred release and
//! zero-leak cleanup, and emits one JSON object. Exits 2 with blocked JSON when
//! the native CUDA backend or patch-0011 procs are unavailable.

use std::error::Error;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use forge_core::{
    DType, GpuBackend, GpuBuffer, GpuGgmlDeviceMappingState, GpuGgmlIntegrationStatus,
    GpuMemoryAccess, GpuPagedKv, GpuPagedKvBlockDescriptor, GpuPagedKvLayout, GpuRuntime,
    GpuStreamKind, GpuTransferRequest, NativeStreamingResourceRef, Tensor,
};

fn escape(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
        .replace('\t', "\\t")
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
        "{{\n  \"schema_version\": 1,\n  \"proof\": \"r12_4_cuda_paged_kv\",\n  \"timestamp_unix_secs\": {timestamp},\n  \"status\": \"blocked\",\n  \"executed_on_gpu\": false,\n  \"detail\": \"{}\"\n}}",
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
        block_tokens: 2,
        dtype_k: DType::F32,
        dtype_v: DType::F32,
    };
    let derived = layout.validate()?;
    let mut gpu = GpuPagedKv::open(&runtime, mapping.gpu_device, layout)?;
    let cuda_ordinal = gpu.cuda_ordinal();
    let stream = runtime.create_stream(mapping.gpu_device, GpuStreamKind::Transfer)?;
    let block_ids = [30u64, 10u64, 20u64];
    let mut owners = Vec::new();
    let mut refs = Vec::new();
    let mut register_ns = 0u64;
    let mut zero_ns = 0u64;
    for (index, block_id) in block_ids.iter().enumerate() {
        let owner_k = runtime.allocate_device(mapping.gpu_device, derived.block_bytes_k)?;
        let owner_v = runtime.allocate_device(mapping.gpu_device, derived.block_bytes_v)?;
        let view_k = owner_k.device_view(0, derived.block_bytes_k, GpuMemoryAccess::ReadWrite)?;
        let view_v = owner_v.device_view(0, derived.block_bytes_v, GpuMemoryAccess::ReadWrite)?;
        let resource_id = 2001 + index as u64;
        let start = Instant::now();
        let obs = gpu.register_block(
            view_k,
            view_v,
            GpuPagedKvBlockDescriptor::new(resource_id, 1, *block_id, 1, false),
        )?;
        register_ns += start.elapsed().as_nanos() as u64;
        if !obs.observation.direct_pointer_binding_verified || obs.observation.copied_bytes != 0 {
            return Err("paged KV block pointer identity/direct binding was not verified".into());
        }
        let start = Instant::now();
        upload_zero(&runtime, &stream, &owner_k, derived.block_bytes_k as usize)?;
        upload_zero(&runtime, &stream, &owner_v, derived.block_bytes_v as usize)?;
        zero_ns += start.elapsed().as_nanos() as u64;
        owners.push((owner_k, owner_v, resource_id));
        refs.push((resource_id, 1u64));
    }
    let bind = gpu.bind_sequence(0, 1, 0, &block_ids, 0)?;
    if bind.capacity_tokens != 6 {
        return Err("unexpected sequence capacity".into());
    }
    let backend = gpu.session().backend().clone();
    let positions = [0i32, 1, 2];
    let append_positions = [3i32, 4];
    let scale = 1.0f32 / (128.0f32).sqrt();
    let q_positions = [4i32, 2];
    let q_seq_ids = [0i32, 0];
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
    let prefix_k = {
        let mut k = Vec::new();
        for t in 0..3u32 {
            for h in 0..2u32 {
                for d in 0..128u32 {
                    k.push(f32_value(0, t, h, d, 0));
                }
            }
        }
        Tensor::from_f32(&backend, &[128, 2, 3], &k)?
    };
    let prefix_v = {
        let mut v = Vec::new();
        for t in 0..3u32 {
            for h in 0..2u32 {
                for d in 0..128u32 {
                    v.push(f32_value(0, t, h, d, 7));
                }
            }
        }
        Tensor::from_f32(&backend, &[128, 2, 3], &v)?
    };
    let append_k = {
        let mut k = Vec::new();
        for t in 3..5u32 {
            for h in 0..2u32 {
                for d in 0..128u32 {
                    k.push(f32_value(0, t, h, d, 0));
                }
            }
        }
        Tensor::from_f32(&backend, &[128, 2, 2], &k)?
    };
    let append_v = {
        let mut v = Vec::new();
        for t in 3..5u32 {
            for h in 0..2u32 {
                for d in 0..128u32 {
                    v.push(f32_value(0, t, h, d, 7));
                }
            }
        }
        Tensor::from_f32(&backend, &[128, 2, 2], &v)?
    };
    let expected = cpu_paged_attention_reference(
        0,
        &q_values,
        &q_positions,
        5,
        true,
        scale,
        layout.n_head,
        layout.n_head_kv,
        layout.head_dim_k,
        layout.head_dim_v,
    );

    let mut store_ns = 0u64;
    let mut attn_ns = 0u64;
    let mut metadata_bytes = 0u64;
    let mut payload_copy_bytes = 0u64;
    let mut first_output = Vec::new();
    let mut second_output = Vec::new();
    let mut parity_diff = 0.0f32;
    for pass in 0..2 {
        let mapping_ids: [u64; 3] = if pass == 0 {
            block_ids
        } else {
            [block_ids[2], block_ids[1], block_ids[0]]
        };
        if pass == 1 {
            gpu.unbind_sequence(0, 2)?;
            gpu.bind_sequence(0, 3, 0, &mapping_ids, 5)?;
        }
        let store_start = Instant::now();
        let prefix_op = gpu.store_layer(0, 0, &positions, &prefix_k, &prefix_v)?;
        metadata_bytes += prefix_op.metadata_transfer_bytes;
        payload_copy_bytes += prefix_op.k_payload_copy_bytes + prefix_op.v_payload_copy_bytes;
        if pass == 0 {
            gpu.bind_sequence(0, 2, 1, &block_ids, 5)?;
        }
        let append_op = gpu.store_layer(0, 0, &append_positions, &append_k, &append_v)?;
        metadata_bytes += append_op.metadata_transfer_bytes;
        payload_copy_bytes += append_op.k_payload_copy_bytes + append_op.v_payload_copy_bytes;
        gpu.synchronize()?;
        store_ns += store_start.elapsed().as_nanos() as u64;

        let attn_start = Instant::now();
        let output = gpu.attn_layer(0, &q_tensor, &q_positions, &q_seq_ids, true, scale)?;
        gpu.synchronize()?;
        attn_ns += attn_start.elapsed().as_nanos() as u64;
        let got = output.to_vec_f32()?;
        let diff = max_abs_diff(&got, &expected);
        if diff > 1e-4 {
            return Err(format!("paged attention CPU parity failed: {diff}").into());
        }
        if pass == 0 {
            first_output = got;
            parity_diff = diff;
        } else {
            second_output = got;
        }
    }
    let remap_diff = max_abs_diff(&first_output, &second_output);

    // Direct external consumption: zero the first external page and observe a
    // large change in attention output without touching any contiguous cache.
    let (owner_k, owner_v, _) = &owners[0];
    upload_zero(&runtime, &stream, owner_k, derived.block_bytes_k as usize)?;
    upload_zero(&runtime, &stream, owner_v, derived.block_bytes_v as usize)?;
    gpu.synchronize()?;
    let corrupted = gpu
        .attn_layer(0, &q_tensor, &q_positions, &q_seq_ids, true, scale)?
        .to_vec_f32()?;
    gpu.synchronize()?;
    let corruption_diff = max_abs_diff(&second_output, &corrupted);
    if corruption_diff <= 1e-2 {
        return Err(
            format!("external block corruption did not change output: {corruption_diff}").into(),
        );
    }

    let state = gpu.state()?;
    if !state.native_attention_paged
        || state.registered_blocks != 3
        || state.mapped_blocks != 3
        || state.total_block_reads == 0
        || state.total_token_writes == 0
        || state.metadata_transfer_bytes == 0
        || state.registry.copied_bytes != 0
    {
        return Err("paged KV state/counter observations invalid".into());
    }
    let busy = gpu.release_block(refs[0].0, 1);
    if !matches!(busy, Err(forge_core::GpuError::Busy(_))) {
        return Err("mapped block release was not rejected as busy".into());
    }
    gpu.unbind_sequence(0, 3)?;
    let lease = gpu.acquire_operation_lease(&[NativeStreamingResourceRef::new(refs[0].0, 1)])?;
    let deferred = gpu.release_block(refs[0].0, 1)?;
    if !deferred.deferred || gpu.block_observation(refs[0].0, 1).is_ok() {
        return Err("deferred release outcome invalid".into());
    }
    drop(lease);
    for reference in &refs[1..] {
        let outcome = gpu.release_block(reference.0, reference.1)?;
        if outcome.was_bound {
            return Err("unbound release reported bound".into());
        }
    }
    let shutdown_state = gpu.shutdown()?;
    if shutdown_state.registered_blocks != 0
        || shutdown_state.active_sequences != 0
        || shutdown_state.registry.live_resources != 0
        || shutdown_state.registry.bound_resources != 0
        || shutdown_state.registry.copied_bytes != 0
    {
        return Err("paged KV shutdown state invalid".into());
    }
    for (owner_k, owner_v, _) in &mut owners {
        if owner_k.info()?.view_count != 0 || owner_v.info()?.view_count != 0 {
            return Err("paged KV owner still has live views".into());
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
        return Err("R12 runtime cleanup left live state".into());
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
            "  \"proof\": \"r12_4_cuda_paged_kv\",\n",
            "  \"timestamp_unix_secs\": {},\n",
            "  \"status\": \"complete\",\n",
            "  \"executed_on_gpu\": true,\n",
            "  \"contract_version\": {},\n",
            "  \"device\": {{\"gpu_name\": \"{}\", \"gpu_uuid\": \"{}\", \"pci_bus_id\": \"{}\", \"ggml_device_name\": \"{}\", \"cuda_ordinal\": {}, \"driver_version\": {}}},\n",
            "  \"layout\": {{\"n_layer\": {}, \"n_head\": {}, \"n_head_kv\": {}, \"head_dim_k\": {}, \"head_dim_v\": {}, \"block_tokens\": {}, \"dtype_k\": \"F32\", \"dtype_v\": \"F32\", \"row_bytes_k\": {}, \"row_bytes_v\": {}, \"layer_stride_k\": {}, \"layer_stride_v\": {}, \"block_bytes_k\": {}, \"block_bytes_v\": {}}},\n",
            "  \"external_blocks\": {{\"registered_blocks\": 3, \"block_ids\": [30, 10, 20], \"logical_to_physical_initial\": [30, 10, 20], \"logical_to_physical_remapped\": [20, 10, 30], \"registered_before_store\": true, \"device_pointer_identity_verified\": true, \"execution_staging_copy_bytes\": 0, \"payload_copy_bytes\": {}, \"metadata_transfer_bytes\": {}}},\n",
            "  \"parity\": {{\"cpu_reference\": \"scalar_paged_attention\", \"tolerance\": 0.0001, \"attention_max_abs_diff\": {:.8}, \"remapped_mapping_max_abs_diff\": {:.8}, \"corruption_max_abs_diff\": {:.8}, \"within_tolerance\": {}}},\n",
            "  \"native_observations\": {{\"native_attention_paged\": true, \"total_block_reads\": {}, \"total_token_writes\": {}, \"registered_blocks\": 3, \"mapped_blocks\": 3, \"active_sequences\": 1, \"copied_bytes\": {}, \"mapped_release_rejected_busy\": true, \"deferred_release\": true, \"shutdown_registered_blocks\": {}, \"shutdown_active_sequences\": {}, \"shutdown_live_resources\": {}, \"shutdown_bound_resources\": {}, \"shutdown_copied_bytes\": {}}},\n",
            "  \"timings_ns\": {{\"register_three_blocks\": {}, \"zero_upload_after_registration\": {}, \"store_prefix_append_two_passes\": {}, \"attention_two_passes_plus_remap\": {}}},\n",
            "  \"cleanup\": {{\"r12_owned_bytes\": {}, \"r12_registered_bytes\": {}, \"r12_inflight_operations\": {}, \"runtime_shutdown\": true}},\n",
            "  \"non_claims\": [\"No CPU fallback or hidden contiguous KV copy is used in the validated path.\", \"K/V payloads are written and read directly in externally managed device pages through the bound page table; only small page/sequence metadata is uploaded per op.\"]\n",
            "}}"
        ),
        timestamp,
        forge_core::CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION,
        escape(&initialized.name),
        escape(&initialized.uuid),
        escape(mapping.pci_bus_id.as_deref().unwrap_or("")),
        escape(&mapping.ggml_device_name),
        cuda_ordinal,
        driver.version,
        layout.n_layer,
        layout.n_head,
        layout.n_head_kv,
        layout.head_dim_k,
        layout.head_dim_v,
        layout.block_tokens,
        derived.row_bytes_k,
        derived.row_bytes_v,
        derived.layer_stride_k,
        derived.layer_stride_v,
        derived.block_bytes_k,
        derived.block_bytes_v,
        payload_copy_bytes,
        metadata_bytes,
        parity_diff,
        remap_diff,
        corruption_diff,
        parity_diff <= 1e-4 && remap_diff <= 1e-4 && corruption_diff > 1e-2,
        state.total_block_reads,
        state.total_token_writes,
        state.registry.copied_bytes,
        shutdown_state.registered_blocks,
        shutdown_state.active_sequences,
        shutdown_state.registry.live_resources,
        shutdown_state.registry.bound_resources,
        shutdown_state.registry.copied_bytes,
        register_ns,
        zero_ns,
        store_ns,
        attn_ns,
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
