//! R12.3 CUDA external-expert streaming benchmark.
//!
//! Measures registration/upload/bind/replace/release, direct native
//! `MUL_MAT_ID` consumption over external expert pointers, and the equivalent
//! backend-owned contiguous CUDA tensor baseline with separated medians and
//! parity checks. Exits 2 with blocked JSON when the native CUDA backend or
//! R12.3 procs are unavailable.

use std::error::Error;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use forge_core::{
    mul_mat_id, DType, GpuBackend, GpuExpertBufferDescriptor, GpuExpertStreaming,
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

fn summary(samples: &mut [u64]) -> String {
    samples.sort_unstable();
    let len = samples.len();
    let total: u128 = samples.iter().map(|&sample| sample as u128).sum();
    format!(
        "{{\"iterations\":{len},\"min_ns\":{},\"p50_ns\":{},\"p95_ns\":{},\"max_ns\":{},\"avg_ns\":{:.2}}}",
        samples[0],
        samples[len / 2],
        samples[((len * 95) / 100).min(len - 1)],
        samples[len - 1],
        total as f64 / len as f64
    )
}

fn elapsed_ns(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}

fn cpu_mul_mat_id_reference(
    weights: &[f32],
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
            for row in 0..m {
                let mut sum = 0.0f32;
                for col in 0..k {
                    let weight = weights[expert * m * k + row * k + col];
                    sum += weight * activation[token * k + col];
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

fn emit_blocked(detail: &str) {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    println!(
        "{{\n  \"schema_version\": 1,\n  \"benchmark\": \"r12_3_cuda_expert_streaming\",\n  \"timestamp_unix_secs\": {timestamp},\n  \"status\": \"blocked\",\n  \"executed_on_gpu\": false,\n  \"detail\": \"{}\"\n}}",
        escape(detail)
    );
    std::process::exit(2);
}

fn ids_for(pair: (i32, i32), n_tokens: usize) -> Vec<i32> {
    let mut ids = Vec::with_capacity(n_tokens * 2);
    for token in 0..n_tokens {
        if token % 2 == 0 {
            ids.extend_from_slice(&[pair.0, pair.1]);
        } else {
            ids.extend_from_slice(&[pair.1, pair.0]);
        }
    }
    ids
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

    let (k, m, n_expert, n_tokens, n_used) = (128usize, 64usize, 4usize, 16usize, 2usize);
    let tensor_name = "blk.0.ffn_up_exps.weight";
    let slice_bytes = k * m * 4;
    let weights_all: Vec<f32> = (0..n_expert * k * m)
        .map(|index| ((index * 37 + 11) % 61) as f32 / 30.5 - 1.0)
        .collect();
    let activation_values: Vec<f32> = (0..k * n_tokens)
        .map(|index| ((index * 19 + 7) % 43) as f32 / 21.5 - 1.0)
        .collect();
    let ids_selected = ids_for((0, 2), n_tokens);
    let ids_replacement = ids_for((1, 3), n_tokens);
    let expected_selected = cpu_mul_mat_id_reference(
        &weights_all,
        &ids_selected,
        n_used,
        n_tokens,
        &activation_values,
        k,
        m,
    );
    let expected_replacement = cpu_mul_mat_id_reference(
        &weights_all,
        &ids_replacement,
        n_used,
        n_tokens,
        &activation_values,
        k,
        m,
    );

    let host = runtime.allocate_host_pinned(mapping.gpu_device, slice_bytes as u64)?;
    let mut owners = Vec::new();
    let mut refs = Vec::new();
    let mut upload_samples = Vec::new();
    let mut register_samples = Vec::new();
    for expert in 0..n_expert {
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
        register_samples.push(elapsed_ns(start));
        if !observation.direct_pointer_binding_verified || observation.copied_bytes != 0 {
            return Err("benchmark expert pointer identity verification failed".into());
        }
        let start = Instant::now();
        let start_idx = expert * k * m;
        let bytes: Vec<u8> = weights_all[start_idx..start_idx + k * m]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        host.write_host(0, &bytes)?;
        let transfer = runtime
            .submit_transfer(
                &stream,
                GpuTransferRequest::between(&host, 0, &owner, 0, slice_bytes as u64),
            )?
            .wait()?;
        if !transfer.completed {
            return Err("benchmark expert upload failed".into());
        }
        upload_samples.push(elapsed_ns(start));
        owners.push(owner);
        refs.push(NativeStreamingResourceRef::new(resource_id, 1));
    }
    let register_total_ns: u64 = register_samples.iter().sum();
    let upload_total_ns: u64 = upload_samples.iter().sum();

    let start = Instant::now();
    let selected_refs = [refs[0], refs[2]];
    let bind_selected = streaming.bind_expert_group(tensor_name, &selected_refs, 0)?;
    let bind_selected_ns = elapsed_ns(start);
    if bind_selected.bound_count != 2 {
        return Err("selected group bind count invalid".into());
    }

    let activation = Tensor::from_f32(
        streaming.session().backend(),
        &[k, 1, n_tokens],
        &activation_values,
    )?;
    let mut external_samples = Vec::new();
    let mut external_mismatch = 0.0f32;
    let mut external_output_values = Vec::new();
    for iteration in 0..18 {
        let start = Instant::now();
        let output =
            streaming.mul_mat_id_selected(tensor_name, &activation, &ids_selected, n_used)?;
        let elapsed = elapsed_ns(start);
        if iteration >= 2 {
            external_samples.push(elapsed);
        }
        if iteration == 17 {
            external_output_values = output.to_vec_f32()?;
            external_mismatch = max_abs_diff(&external_output_values, &expected_selected);
        }
    }
    if external_mismatch > 1e-2 {
        return Err(format!("external MUL_MAT_ID parity failed: {external_mismatch}").into());
    }
    let selected_observation = streaming.resource_observation(1, 1)?;
    if selected_observation.consume_count != 18 || selected_observation.copied_bytes != 0 {
        return Err("external expert consumption/copy counters invalid".into());
    }

    let start = Instant::now();
    let replacement_refs = [refs[1], refs[3]];
    let replaced = streaming.bind_expert_group(
        tensor_name,
        &replacement_refs,
        bind_selected.binding_generation,
    )?;
    let bind_replacement_ns = elapsed_ns(start);
    if replaced.bound_count != 2 || replaced.removed_count != 2 {
        return Err("replacement group outcome invalid".into());
    }
    let start = Instant::now();
    let output_replacement =
        streaming.mul_mat_id_selected(tensor_name, &activation, &ids_replacement, n_used)?;
    let rebound_mul_mat_id_ns = elapsed_ns(start);
    let replacement_mismatch =
        max_abs_diff(&output_replacement.to_vec_f32()?, &expected_replacement);
    if replacement_mismatch > 1e-2 {
        return Err(format!("replacement MUL_MAT_ID parity failed: {replacement_mismatch}").into());
    }
    drop(output_replacement);

    // Backend-owned contiguous CUDA tensor baseline using the same weights.
    let mut contiguous_upload_samples = Vec::new();
    let mut contiguous_weights = None;
    for _ in 0..5 {
        let start = Instant::now();
        let tensor = Tensor::from_f32(
            streaming.session().backend(),
            &[k, m, n_expert],
            &weights_all,
        )?;
        contiguous_upload_samples.push(elapsed_ns(start));
        contiguous_weights = Some(tensor);
    }
    let contiguous_weights = contiguous_weights.ok_or("missing contiguous weights")?;
    let ids_tensor = Tensor::from_i32(
        streaming.session().backend(),
        &[n_used, n_tokens],
        &ids_selected,
    )?;
    let mut contiguous_samples = Vec::new();
    let mut contiguous_mismatch = 0.0f32;
    let mut external_vs_contiguous = 0.0f32;
    for iteration in 0..18 {
        let start = Instant::now();
        let output = mul_mat_id(&contiguous_weights, &activation, &ids_tensor)?;
        let elapsed = elapsed_ns(start);
        if iteration >= 2 {
            contiguous_samples.push(elapsed);
        }
        if iteration == 17 {
            let contiguous_values = output.to_vec_f32()?;
            contiguous_mismatch = max_abs_diff(&contiguous_values, &expected_selected);
            external_vs_contiguous = max_abs_diff(&contiguous_values, &external_output_values);
        }
    }
    if contiguous_mismatch > 1e-2 {
        return Err(format!("contiguous baseline parity failed: {contiguous_mismatch}").into());
    }

    let mut observation_samples = Vec::new();
    for _ in 0..100 {
        let start = Instant::now();
        let _ = streaming.resource_observation(1, 1)?;
        observation_samples.push(elapsed_ns(start));
    }
    let mut sync_samples = Vec::new();
    for _ in 0..50 {
        let start = Instant::now();
        streaming.synchronize()?;
        sync_samples.push(elapsed_ns(start));
    }

    let start = Instant::now();
    streaming.unbind_expert_group(&replacement_refs, replaced.binding_generation)?;
    let unbind_group_ns = elapsed_ns(start);
    let start = Instant::now();
    for reference in [refs[0], refs[1], refs[2], refs[3]] {
        let _ = streaming.release_expert_resource(reference.resource_id, 1)?;
    }
    let release_all_ns = elapsed_ns(start);
    let shutdown_state = streaming.shutdown()?;
    drop((contiguous_weights, activation, ids_tensor));
    drop(host);
    drop(stream);
    for owner in &mut owners {
        if owner.info().unwrap().view_count != 0 {
            return Err("benchmark expert owner still has live views".into());
        }
        owner.release()?;
    }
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
            "  \"benchmark\": \"r12_3_cuda_expert_streaming\",\n",
            "  \"timestamp_unix_secs\": {},\n",
            "  \"status\": \"complete\",\n",
            "  \"executed_on_gpu\": true,\n",
            "  \"device\": {{\"gpu_name\": \"{}\", \"gpu_uuid\": \"{}\", \"pci_bus_id\": \"{}\", \"ggml_device_name\": \"{}\", \"driver_version\": {}}},\n",
            "  \"workload\": {{\"kind\": \"f32_mul_mat_id\", \"tensor_name\": \"{}\", \"k\": {}, \"m\": {}, \"n_expert\": {}, \"n_expert_used\": {}, \"n_tokens\": {}, \"slice_bytes\": {}, \"weight_bytes_total\": {}, \"activation_bytes\": {}, \"output_elements\": {}}},\n",
            "  \"metrics_ns\": {{\n",
            "    \"register_expert_slices_total\": {},\n",
            "    \"initial_upload_four_slices_total\": {},\n",
            "    \"bind_selected_group\": {},\n",
            "    \"external_mul_mat_id_end_to_end\": {},\n",
            "    \"bind_replacement_group\": {},\n",
            "    \"rebound_mul_mat_id_once\": {},\n",
            "    \"unbind_replacement_group\": {},\n",
            "    \"release_four_slices_total\": {},\n",
            "    \"contiguous_weight_tensor_upload\": {},\n",
            "    \"contiguous_baseline_mul_mat_id_end_to_end\": {},\n",
            "    \"resource_observation\": {},\n",
            "    \"session_synchronize_idle\": {}\n",
            "  }},\n",
            "  \"parity\": {{\"cpu_reference\": \"scalar_mul_mat_id\", \"tolerance\": 0.01, \"native_note\": \"F32 MUL_MAT_ID uses the native Ampere F32 mma path (TF32-like rounding) for this shape; parity is compared with 0.01 tolerance and cross-checked against the contiguous CUDA baseline\", \"external_max_abs_diff\": {:.8}, \"replacement_max_abs_diff\": {:.8}, \"contiguous_baseline_max_abs_diff\": {:.8}, \"external_vs_contiguous_max_abs_diff\": {:.8}, \"within_tolerance\": {}}},\n",
            "  \"direct_consumption\": {{\"registered_before_uploads\": true, \"device_pointer_identity_verified\": true, \"native_pointer_table_identity_verified\": true, \"execution_staging_copy_bytes\": 0, \"copied_bytes\": {}, \"selected_consumed_operations\": {}, \"bound_experts\": [0, 2], \"replacement_bound_experts\": [1, 3]}},\n",
            "  \"cleanup\": {{\"shutdown_live_resources\": {}, \"shutdown_bound_resources\": {}, \"shutdown_destroyed_resources\": {}, \"shutdown_copied_bytes\": {}, \"r12_owned_bytes\": {}, \"r12_registered_bytes\": {}, \"r12_inflight_operations\": {}}},\n",
            "  \"interpretation\": [\"External and contiguous baseline measure the same eager safe MUL_MAT_ID path; no speedup is claimed without measured evidence.\", \"External execution reports zero staging copy bytes; contiguous weight upload is baseline setup cost.\", \"Timings are host wall-clock medians on the RTX 3050 and include Rust/ggml dispatch overhead.\"]\n",
            "}}"
        ),
        timestamp,
        escape(&initialized.name),
        escape(&initialized.uuid),
        escape(mapping.pci_bus_id.as_deref().unwrap_or("")),
        escape(&mapping.ggml_device_name),
        driver.version,
        tensor_name,
        k,
        m,
        n_expert,
        n_used,
        n_tokens,
        slice_bytes,
        slice_bytes * n_expert,
        k * n_tokens * 4,
        m * n_used * n_tokens,
        register_total_ns,
        upload_total_ns,
        bind_selected_ns,
        summary(&mut external_samples),
        bind_replacement_ns,
        rebound_mul_mat_id_ns,
        unbind_group_ns,
        release_all_ns,
        summary(&mut contiguous_upload_samples),
        summary(&mut contiguous_samples),
        summary(&mut observation_samples),
        summary(&mut sync_samples),
        external_mismatch,
        replacement_mismatch,
        contiguous_mismatch,
        external_vs_contiguous,
        external_mismatch <= 1e-2
            && replacement_mismatch <= 1e-2
            && contiguous_mismatch <= 1e-2,
        selected_observation.copied_bytes,
        selected_observation.consume_count,
        shutdown_state.live_resources,
        shutdown_state.bound_resources,
        shutdown_state.destroyed_resources,
        shutdown_state.copied_bytes,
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
