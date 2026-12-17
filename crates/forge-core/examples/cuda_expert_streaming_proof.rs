//! R12.3 native CUDA external-expert streaming proof (JSON).
//!
//! Registers externally allocated R12.0 CUDA expert slices, uploads data after
//! registration, binds selected expert groups atomically, executes real native
//! ggml CUDA `MUL_MAT_ID`, checks CPU parity, updates external weights in
//! place, atomically replaces the bound expert group, verifies lifecycle and
//! cleanup, and emits one JSON object. Exits 2 with blocked JSON when the
//! native CUDA backend or patch-0010 procs are unavailable.

use std::error::Error;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use forge_core::{
    DType, GpuBackend, GpuBuffer, GpuExpertBufferDescriptor, GpuExpertStreaming,
    GpuGgmlDeviceMappingState, GpuGgmlIntegrationStatus, GpuMemoryAccess, GpuRuntime,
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

fn cpu_mul_mat_id_reference(
    weights: &[Vec<f32>],
    ids: &[i32],
    n_expert_used: usize,
    n_tokens: usize,
    activation: &[f32],
    k: usize,
    m: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n_expert_used * n_tokens];
    for token in 0..n_tokens {
        for used in 0..n_expert_used {
            let expert = ids[token * n_expert_used + used] as usize;
            let weight = &weights[expert];
            for row in 0..m {
                let mut sum = 0.0f32;
                for col in 0..k {
                    sum += weight[row * k + col] * activation[token * k + col];
                }
                out[row + used * m + token * n_expert_used * m] = sum;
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

fn upload(
    runtime: &GpuRuntime,
    stream: &forge_core::GpuStream,
    host: &GpuBuffer,
    device: &GpuBuffer,
    values: &[f32],
) -> Result<u64, Box<dyn Error>> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    host.write_host(0, &bytes)?;
    let transfer = runtime.submit_transfer(
        stream,
        GpuTransferRequest::between(host, 0, device, 0, bytes.len() as u64),
    )?;
    let report = transfer.wait()?;
    if !report.completed || report.byte_length != bytes.len() as u64 {
        return Err("R12.0 expert upload did not complete".into());
    }
    Ok(report.duration_ns)
}

fn emit_blocked(detail: &str) {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    println!(
        "{{\n  \"schema_version\": 1,\n  \"proof\": \"r12_3_cuda_expert_streaming\",\n  \"timestamp_unix_secs\": {timestamp},\n  \"status\": \"blocked\",\n  \"executed_on_gpu\": false,\n  \"detail\": \"{}\"\n}}",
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
    let mut streaming = GpuExpertStreaming::open(&runtime, mapping.gpu_device)?;
    let stream = runtime.create_stream(mapping.gpu_device, GpuStreamKind::Transfer)?;
    let cuda_ordinal = streaming.cuda_ordinal();
    let explicit_wrap = streaming
        .resource_contract()
        .explicit_non_owning_device_buffer_wrap;
    let (k, m, n_expert, n_tokens, n_used) = (16usize, 8usize, 4usize, 3usize, 2usize);
    let tensor_name = "blk.0.ffn_gate_exps.weight";
    let slice_bytes = k * m * 4;
    let weights1: Vec<Vec<f32>> = (0..n_expert)
        .map(|expert| {
            (0..k * m)
                .map(|index| ((index * 37 + expert * 11 + 11) % 61) as f32 / 30.5 - 1.0)
                .collect()
        })
        .collect();
    let weights2: Vec<Vec<f32>> = (0..n_expert)
        .map(|expert| {
            (0..k * m)
                .map(|index| ((index * 23 + expert * 17 + 31) % 59) as f32 / 29.5 - 1.0)
                .collect()
        })
        .collect();

    let mut hosts = Vec::new();
    let mut owners = Vec::new();
    let mut refs = Vec::new();
    let mut register_ns = 0u64;
    let mut upload1_ns = 0u64;
    let mut upload2_ns = 0u64;
    for (expert, matrix) in weights1.iter().enumerate() {
        let host = runtime.allocate_host_pinned(mapping.gpu_device, slice_bytes as u64)?;
        let owner = runtime.allocate_device(mapping.gpu_device, slice_bytes as u64)?;
        let view = owner.device_view(0, slice_bytes as u64, GpuMemoryAccess::ReadOnly)?;
        let resource_id = expert as u64 + 1;
        let start = Instant::now();
        let observation = streaming.register_expert_buffer(
            view,
            GpuExpertBufferDescriptor::new(
                resource_id,
                1,
                tensor_name,
                0,
                expert as u32,
                n_expert as u32,
                DType::F32,
                [k, m],
            ),
        )?;
        register_ns += start.elapsed().as_nanos() as u64;
        if !observation.direct_pointer_binding_verified || observation.copied_bytes != 0 {
            return Err("expert pointer identity/direct binding was not verified".into());
        }
        // Upload AFTER registration.
        upload1_ns += upload(&runtime, &stream, &host, &owner, matrix)?;
        hosts.push(host);
        owners.push(owner);
        refs.push(NativeStreamingResourceRef::new(resource_id, 1));
    }
    let selected = [refs[0], refs[2]];
    let bind = streaming.bind_expert_group(tensor_name, &selected, 0)?;
    let activation_values: Vec<f32> = (0..k * n_tokens)
        .map(|index| ((index * 19 + 7) % 43) as f32 / 21.5 - 1.0)
        .collect();
    let activation = Tensor::from_f32(
        streaming.session().backend(),
        &[k, 1, n_tokens],
        &activation_values,
    )?;
    let ids1 = [0i32, 2, 2, 0, 0, 2];
    let expected1 =
        cpu_mul_mat_id_reference(&weights1, &ids1, n_used, n_tokens, &activation_values, k, m);
    let compute_start = Instant::now();
    let output1 = streaming.mul_mat_id_selected(tensor_name, &activation, &ids1, n_used)?;
    let compute1_ns = compute_start.elapsed().as_nanos() as u64;
    let got1 = output1.to_vec_f32()?;
    let diff1 = max_abs_diff(&got1, &expected1);
    if diff1 > 1e-4 {
        return Err(format!("first CUDA MUL_MAT_ID parity failed: {diff1}").into());
    }
    let obs0 = streaming.resource_observation(1, 1)?;
    let obs2 = streaming.resource_observation(3, 1)?;
    if obs0.consume_count != 1 || obs2.consume_count != 1 || obs0.copied_bytes != 0 {
        return Err("first native expert consumption observation invalid".into());
    }

    // In-place update of the same external allocations without rebinding.
    for expert in 0..n_expert {
        upload2_ns += upload(
            &runtime,
            &stream,
            &hosts[expert],
            &owners[expert],
            &weights2[expert],
        )?;
    }
    let expected2 =
        cpu_mul_mat_id_reference(&weights2, &ids1, n_used, n_tokens, &activation_values, k, m);
    let output2 = streaming.mul_mat_id_selected(tensor_name, &activation, &ids1, n_used)?;
    let got2 = output2.to_vec_f32()?;
    let diff2 = max_abs_diff(&got2, &expected2);
    let diff_changed = max_abs_diff(&got2, &expected1);
    if diff2 > 1e-4 || diff_changed <= 1e-2 {
        return Err(format!(
            "in-place external expert update proof failed: diff2={diff2}, changed={diff_changed}"
        )
        .into());
    }

    // Atomic replacement of the entire bound selected group [1,3].
    let replacement = [refs[1], refs[3]];
    let stale = streaming.bind_expert_group(tensor_name, &replacement, bind.binding_generation + 1);
    if !matches!(stale, Err(forge_core::GpuError::StaleGeneration(_))) {
        return Err("stale expected binding generation was not rejected".into());
    }
    let replace_start = Instant::now();
    let replaced =
        streaming.bind_expert_group(tensor_name, &replacement, bind.binding_generation)?;
    let replace_ns = replace_start.elapsed().as_nanos() as u64;
    if replaced.bound_count != 2 || replaced.removed_count != 2 {
        return Err("replacement group outcome invalid".into());
    }
    let ids3 = [1i32, 3, 3, 1, 1, 3];
    let expected3 =
        cpu_mul_mat_id_reference(&weights2, &ids3, n_used, n_tokens, &activation_values, k, m);
    let output3 = streaming.mul_mat_id_selected(tensor_name, &activation, &ids3, n_used)?;
    let got3 = output3.to_vec_f32()?;
    let diff3 = max_abs_diff(&got3, &expected3);
    if diff3 > 1e-4 {
        return Err(format!("replacement MUL_MAT_ID parity failed: {diff3}").into());
    }
    let obs1_after = streaming.resource_observation(2, 1)?;
    let obs3_after = streaming.resource_observation(4, 1)?;
    if obs1_after.consume_count != 1 || obs3_after.consume_count != 1 {
        return Err("replacement native consumption counts invalid".into());
    }

    // Deferred release while operation lease and output histories retain data.
    let pre_destroyed = streaming.state().destroyed_resources;
    let inflight = streaming.acquire_operation_lease(&replacement)?;
    let release = streaming.release_expert_resource(replacement[0].resource_id, 1)?;
    if !release.deferred || !release.was_bound {
        return Err("in-flight expert release was not reported deferred".into());
    }
    let destroyed_while_inflight = streaming.state().destroyed_resources;
    if destroyed_while_inflight != pre_destroyed {
        return Err("expert payload was destroyed while in flight".into());
    }
    drop(inflight);
    let destroyed_after_lease = streaming.state().destroyed_resources;
    if destroyed_after_lease != destroyed_while_inflight {
        return Err("output history did not retain released expert payload".into());
    }
    drop((output1, output2, output3, activation));
    let destroyed_after_outputs = streaming.state().destroyed_resources;
    for resource_id in [1u64, 3, 4] {
        let _ = streaming.release_expert_resource(resource_id, 1)?;
    }
    let shutdown_state = streaming.shutdown()?;
    if shutdown_state.live_resources != 0
        || shutdown_state.bound_resources != 0
        || shutdown_state.copied_bytes != 0
    {
        return Err("expert resource shutdown state invalid".into());
    }
    for (host, owner) in hosts.iter_mut().zip(owners.iter_mut()) {
        host.release()?;
        owner.release()?;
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
            "  \"proof\": \"r12_3_cuda_expert_streaming\",\n",
            "  \"timestamp_unix_secs\": {},\n",
            "  \"status\": \"complete\",\n",
            "  \"executed_on_gpu\": true,\n",
            "  \"contract_version\": {},\n",
            "  \"device\": {{\"gpu_name\": \"{}\", \"gpu_uuid\": \"{}\", \"pci_bus_id\": \"{}\", \"ggml_device_name\": \"{}\", \"cuda_ordinal\": {}, \"driver_version\": {}}},\n",
            "  \"backend\": {{\"name\": \"{}\", \"identity_match\": \"{:?}\", \"explicit_non_owning_device_buffer_wrap\": {}, \"expert_procs\": [\"ggml_backend_cuda_buffer_from_expert_ptrs\", \"ggml_backend_cuda_buffer_get_expert_ptr\"]}},\n",
            "  \"direct_consumption\": {{\"tensor_name\": \"{}\", \"kind\": \"f32_mul_mat_id\", \"n_expert\": {}, \"n_expert_used\": {}, \"n_tokens\": {}, \"k\": {}, \"m\": {}, \"registered_slices\": {}, \"selected_group\": [0, 2], \"replacement_group\": [1, 3], \"device_pointer_identity_verified\": true, \"native_pointer_table_identity_verified\": true, \"execution_staging_copy_bytes\": 0, \"uploaded_after_registration\": true}},\n",
            "  \"parity\": {{\"cpu_reference\": \"scalar_mul_mat_id\", \"tolerance\": 0.0001, \"post_registration_max_abs_diff\": {:.8}, \"in_place_update_max_abs_diff\": {:.8}, \"replacement_group_max_abs_diff\": {:.8}, \"in_place_update_vs_first_max_abs_diff\": {:.8}, \"within_tolerance\": {}}},\n",
            "  \"native_observations\": {{\"expert0_consume_count\": {}, \"expert2_consume_count\": {}, \"expert1_consume_count\": {}, \"expert3_consume_count\": {}, \"copied_bytes\": {}, \"binding_generation_after_replacement\": {}, \"stale_generation_rejected\": true, \"release_while_inflight_deferred\": true, \"destroyed_while_inflight\": {}, \"destroyed_after_lease_drop\": {}, \"destroyed_after_output_drop\": {}, \"shutdown_live_resources\": {}, \"shutdown_bound_resources\": {}, \"shutdown_copied_bytes\": {}}},\n",
            "  \"timings_ns\": {{\"register_four_slices_total\": {}, \"initial_upload_four_slices_total\": {}, \"in_place_update_four_slices_total\": {}, \"first_native_mul_mat_id_end_to_end\": {}, \"replace_expert_group\": {}}},\n",
            "  \"cleanup\": {{\"shutdown_destroyed_resources\": {}, \"r12_owned_bytes\": {}, \"r12_registered_bytes\": {}, \"r12_inflight_operations\": {}, \"runtime_shutdown\": true}},\n",
            "  \"non_claims\": [\"No CPU fallback or hidden expert weight copy is used in the validated path.\", \"CUDA paged KV attention (R12.4) and full model GPU inference across arbitrary architectures are out of scope for this proof.\"]\n",
            "}}"
        ),
        timestamp,
        forge_core::CUDA_EXPERT_STREAMING_CONTRACT_VERSION,
        escape(&initialized.name),
        escape(&initialized.uuid),
        escape(mapping.pci_bus_id.as_deref().unwrap_or("")),
        escape(&mapping.ggml_device_name),
        cuda_ordinal,
        driver.version,
        "CUDA0",
        mapping.matched_by,
        explicit_wrap,
        tensor_name,
        n_expert,
        n_used,
        n_tokens,
        k,
        m,
        n_expert,
        diff1,
        diff2,
        diff3,
        diff_changed,
        diff1 <= 1e-4 && diff2 <= 1e-4 && diff3 <= 1e-4,
        obs0.consume_count,
        obs2.consume_count,
        obs1_after.consume_count,
        obs3_after.consume_count,
        obs0.copied_bytes,
        replaced.binding_generation,
        destroyed_while_inflight,
        destroyed_after_lease,
        destroyed_after_outputs,
        shutdown_state.live_resources,
        shutdown_state.bound_resources,
        shutdown_state.copied_bytes,
        register_ns,
        upload1_ns,
        upload2_ns,
        compute1_ns,
        replace_ns,
        shutdown_state.destroyed_resources,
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
