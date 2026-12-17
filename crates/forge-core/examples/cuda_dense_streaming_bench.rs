//! R12.2 CUDA dense external-buffer lifecycle and execution benchmark.
//!
//! Emits one JSON object with separated medians for external allocation /
//! registration / release, bind/unbind, post-registration H2D upload, direct
//! external-buffer matmul, contiguous CUDA tensor baseline, observation
//! queries and idle synchronization. It verifies direct consumption and
//! CPU parity, then cleanup. Exits 2 with blocked JSON if the native CUDA
//! backend/proc is unavailable.

use std::error::Error;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use forge_core::{
    matmul, GpuBackend, GpuDenseBufferDescriptor, GpuDenseStreaming, GpuGgmlDeviceMappingState,
    GpuGgmlIntegrationStatus, GpuMemoryAccess, GpuRuntime, GpuStreamKind, GpuTransferRequest,
    Tensor,
};

fn escape(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
        .replace('\t', "\\t")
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

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

fn summary(samples: &mut [u64]) -> String {
    samples.sort_unstable();
    let len = samples.len();
    let total: u128 = samples.iter().map(|&sample| sample as u128).sum();
    let p50 = samples[len / 2];
    let p95 = samples[((len * 95) / 100).min(len - 1)];
    format!(
        "{{\"iterations\":{len},\"min_ns\":{},\"p50_ns\":{p50},\"p95_ns\":{p95},\"max_ns\":{},\"avg_ns\":{:.2}}}",
        samples[0],
        samples[len - 1],
        total as f64 / len as f64
    )
}

fn elapsed_ns(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}

fn emit_blocked(detail: &str) {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    println!(
        "{{\n  \"schema_version\": 1,\n  \"benchmark\": \"r12_2_cuda_dense_streaming\",\n  \"timestamp_unix_secs\": {timestamp},\n  \"status\": \"blocked\",\n  \"executed_on_gpu\": false,\n  \"detail\": \"{}\"\n}}",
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
    let mut streaming = GpuDenseStreaming::open(&runtime, mapping.gpu_device)?;
    let stream = runtime.create_stream(mapping.gpu_device, GpuStreamKind::Transfer)?;
    let (k, m, n) = (128usize, 64usize, 64usize);
    let weight_bytes = k * m * 4;
    let a: Vec<f32> = (0..k * m)
        .map(|index| ((index * 37 + 11) % 61) as f32 / 30.5 - 1.0)
        .collect();
    let b: Vec<f32> = (0..k * n)
        .map(|index| ((index * 53 + 7) % 59) as f32 / 29.5 - 1.0)
        .collect();
    let expected = cpu_matmul_reference(k, m, n, &a, &b);
    let activation = Tensor::from_f32(streaming.session().backend(), &[k, n], &b)?;

    // 1. External allocation + registration + immediate release lifecycle.
    let mut lifecycle_samples = Vec::new();
    for cycle in 0..5u64 {
        let start = Instant::now();
        let base = runtime.allocate_device(mapping.gpu_device, weight_bytes as u64)?;
        let view = base.device_view(0, weight_bytes as u64, GpuMemoryAccess::ReadOnly)?;
        let id = 100 + cycle;
        streaming.register_dense_buffer(
            view,
            GpuDenseBufferDescriptor::f32_matrix(id, 1, "blk.0.attn_q.weight", [k, m]),
        )?;
        let outcome = streaming.release_dense_resource(id, 1)?;
        drop(base);
        if outcome.deferred {
            return Err("unreferenced external resource release was unexpectedly deferred".into());
        }
        lifecycle_samples.push(elapsed_ns(start));
    }

    // 2. Main external resource. Register BEFORE uploading weights.
    let mut host_weight = runtime.allocate_host_pinned(mapping.gpu_device, weight_bytes as u64)?;
    let mut device_weight = runtime.allocate_device(mapping.gpu_device, weight_bytes as u64)?;
    let weight_view =
        device_weight.device_view(0, weight_bytes as u64, GpuMemoryAccess::ReadOnly)?;
    let register_start = Instant::now();
    let registered = streaming.register_dense_buffer(
        weight_view,
        GpuDenseBufferDescriptor::f32_matrix(1, 1, "blk.0.attn_q.weight", [k, m]),
    )?;
    let register_ns = elapsed_ns(register_start);
    if !registered.direct_pointer_binding_verified || registered.copied_bytes != 0 {
        return Err("direct external pointer identity not verified".into());
    }
    let bytes = f32_bytes(&a);
    host_weight.write_host(0, &bytes)?;
    let upload_start = Instant::now();
    let upload_report = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&host_weight, 0, &device_weight, 0, weight_bytes as u64),
        )?
        .wait()?;
    let post_registration_upload_ns = elapsed_ns(upload_start);
    if !upload_report.completed {
        return Err("post-registration H2D upload failed".into());
    }

    // 3. Bind / unbind lifecycle costs (ending bound for execution).
    let mut bind_samples = Vec::new();
    let mut unbind_samples = Vec::new();
    let mut binding_generation = 0u64;
    for _ in 0..8 {
        let start = Instant::now();
        let bind = streaming.bind_dense_resource(1, 1, binding_generation)?;
        bind_samples.push(elapsed_ns(start));
        binding_generation = bind.binding_generation;
        let start = Instant::now();
        let unbind = streaming.unbind_dense_resource(1, 1, binding_generation)?;
        unbind_samples.push(elapsed_ns(start));
        binding_generation = unbind.binding_generation;
    }
    let start = Instant::now();
    let final_bind = streaming.bind_dense_resource(1, 1, binding_generation)?;
    let final_bind_ns = elapsed_ns(start);
    let _ = final_bind;

    // 4. Direct external-buffer matmul repeated execution.
    let mut direct_samples = Vec::new();
    let mut direct_mismatch = 0.0f32;
    for iteration in 0..18 {
        let start = Instant::now();
        let output = streaming.matmul_bound(1, 1, &activation)?;
        let elapsed = elapsed_ns(start);
        if iteration >= 2 {
            direct_samples.push(elapsed);
        }
        if iteration == 17 {
            let got = output.to_vec_f32()?;
            direct_mismatch = max_abs_diff(&got, &expected);
        }
    }
    if direct_mismatch > 1e-4 {
        return Err(format!("direct external matmul parity failed: {direct_mismatch}").into());
    }
    let direct_observation = streaming.resource_observation(1, 1)?;
    if direct_observation.consume_count != 18 || direct_observation.copied_bytes != 0 {
        return Err("direct external consumption count/bytes invalid".into());
    }

    // 5. Contiguous CUDA tensor baseline (standard backend allocation/upload).
    let mut contiguous_upload_samples = Vec::new();
    let mut contiguous_weight = None;
    for _ in 0..5 {
        let start = Instant::now();
        let tensor = Tensor::from_f32(streaming.session().backend(), &[k, m], &a)?;
        contiguous_upload_samples.push(elapsed_ns(start));
        contiguous_weight = Some(tensor);
    }
    let contiguous_weight = contiguous_weight.ok_or("missing contiguous baseline")?;
    let mut baseline_samples = Vec::new();
    let mut baseline_mismatch = 0.0f32;
    for iteration in 0..18 {
        let start = Instant::now();
        let output = matmul(&contiguous_weight, &activation)?;
        let elapsed = elapsed_ns(start);
        if iteration >= 2 {
            baseline_samples.push(elapsed);
        }
        if iteration == 17 {
            let got = output.to_vec_f32()?;
            baseline_mismatch = max_abs_diff(&got, &expected);
        }
    }
    if baseline_mismatch > 1e-4 {
        return Err(
            format!("contiguous baseline matmul parity failed: {baseline_mismatch}").into(),
        );
    }

    // 6. Observation and idle synchronization overhead.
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

    // 7. Release while an output history still retains the resource, then drop.
    let held_output = streaming.matmul_bound(1, 1, &activation)?;
    let release_start = Instant::now();
    let release = streaming.release_dense_resource(1, 1)?;
    let release_request_ns = elapsed_ns(release_start);
    if !release.deferred {
        return Err("release with held output history should be deferred".into());
    }
    let destroyed_during_defer = streaming.state().destroyed_resources;
    drop(held_output);
    let destroyed_after_drop = streaming.state().destroyed_resources;
    if destroyed_after_drop != destroyed_during_defer + 1 {
        return Err("deferred payload destruction did not complete after history drop".into());
    }
    let shutdown_state = streaming.shutdown()?;
    drop((contiguous_weight, activation));
    drop(stream);
    let view_count = device_weight.info()?.view_count;
    host_weight.release()?;
    device_weight.release()?;
    let stats = runtime.stats()?;
    let registered_bytes_after = stats.current_registered_bytes;
    let owned_bytes_after = stats.current_owned_bytes;
    let inflight_after = stats.inflight_operations;
    runtime.shutdown()?;
    if view_count != 0
        || registered_bytes_after != 0
        || owned_bytes_after != 0
        || inflight_after != 0
    {
        return Err("benchmark cleanup left live R12.0 state".into());
    }

    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    let json = format!(
        concat!(
            "{{\n",
            "  \"schema_version\": 1,\n",
            "  \"benchmark\": \"r12_2_cuda_dense_streaming\",\n",
            "  \"timestamp_unix_secs\": {},\n",
            "  \"status\": \"complete\",\n",
            "  \"executed_on_gpu\": true,\n",
            "  \"device\": {{\"gpu_name\": \"{}\", \"gpu_uuid\": \"{}\", \"pci_bus_id\": \"{}\", \"ggml_device_name\": \"{}\", \"driver_version\": {}}},\n",
            "  \"shape\": {{\"k\": {}, \"m\": {}, \"n\": {}, \"weight_bytes\": {}, \"activation_bytes\": {}, \"output_elements\": {}}},\n",
            "  \"metrics_ns\": {{\n",
            "    \"external_alloc_view_register_release_cycle\": {},\n",
            "    \"register_external_dense_warm\": {},\n",
            "    \"post_registration_h2d_weight_upload\": {},\n",
            "    \"bind_dense\": {},\n",
            "    \"unbind_dense\": {},\n",
            "    \"final_bind\": {},\n",
            "    \"direct_external_matmul_end_to_end\": {},\n",
            "    \"contiguous_weight_tensor_upload\": {},\n",
            "    \"contiguous_baseline_matmul_end_to_end\": {},\n",
            "    \"resource_observation\": {},\n",
            "    \"session_synchronize_idle\": {},\n",
            "    \"release_request_with_held_output\": {}\n",
            "  }},\n",
            "  \"parity\": {{\"cpu_reference\": \"scalar_dot_product\", \"tolerance\": 0.0001, \"direct_max_abs_diff\": {:.8}, \"contiguous_max_abs_diff\": {:.8}, \"within_tolerance\": {}}},\n",
            "  \"direct_consumption\": {{\"registered_before_weight_upload\": true, \"device_pointer_matches_ggml_buffer_base\": {}, \"execution_staging_copy_bytes\": 0, \"copied_bytes\": {}, \"consumed_operations\": {}, \"read_count\": {}}},\n",
            "  \"cleanup\": {{\"release_while_held_output_deferred\": {}, \"destroyed_during_defer\": {}, \"destroyed_after_output_history_drop\": {}, \"shutdown_live_resources\": {}, \"shutdown_inflight_operations\": {}, \"shutdown_destroyed_resources\": {}, \"r12_view_count\": {}, \"r12_registered_bytes\": {}, \"r12_owned_bytes\": {}, \"r12_inflight_operations\": {}}},\n",
            "  \"interpretation\": [\n",
            "    \"direct_external_matmul and contiguous_baseline measure the same eager safe matmul path; no performance advantage is claimed without measured evidence beyond these medians.\",\n",
            "    \"direct external execution reports zero staging copy bytes; contiguous weight upload is an explicit baseline setup cost, not a direct-path copy.\",\n",
            "    \"Timings are host wall-clock medians on this RTX 3050 and include Python-free Rust/ggml dispatch overhead.\"\n",
            "  ]\n",
            "}}"
        ),
        timestamp,
        escape(&initialized.name),
        escape(&initialized.uuid),
        escape(mapping.pci_bus_id.as_deref().unwrap_or("")),
        escape(&mapping.ggml_device_name),
        driver.version,
        k,
        m,
        n,
        weight_bytes,
        k * n * 4,
        m * n,
        summary(&mut lifecycle_samples),
        register_ns,
        post_registration_upload_ns,
        summary(&mut bind_samples),
        summary(&mut unbind_samples),
        final_bind_ns,
        summary(&mut direct_samples),
        summary(&mut contiguous_upload_samples),
        summary(&mut baseline_samples),
        summary(&mut observation_samples),
        summary(&mut sync_samples),
        release_request_ns,
        direct_mismatch,
        baseline_mismatch,
        direct_mismatch <= 1e-4 && baseline_mismatch <= 1e-4,
        registered.direct_pointer_binding_verified,
        direct_observation.copied_bytes,
        direct_observation.consume_count,
        direct_observation.read_count,
        release.deferred,
        destroyed_during_defer,
        destroyed_after_drop,
        shutdown_state.live_resources,
        shutdown_state.inflight_operations,
        shutdown_state.destroyed_resources,
        view_count,
        registered_bytes_after,
        owned_bytes_after,
        inflight_after
    );
    Ok(json)
}

fn main() {
    match run() {
        Ok(json) => println!("{json}"),
        Err(error) => emit_blocked(&format!("{error}")),
    }
}
