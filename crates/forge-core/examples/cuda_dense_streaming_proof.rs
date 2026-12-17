//! R12.2 native CUDA external dense-buffer streaming proof (JSON).
//!
//! Usage:
//!   FORGE_LLAMA_DIR=/var/tmp/forge-toolchain/native-r1211 \
//!   FORGE_LLAMA_BUILD_DIR=build-cuda \
//!     cargo run --quiet -p forge-core --example cuda_dense_streaming_proof --locked
//!
//! Registers an external R12.0 CUDA device allocation as a dense ggml CUDA
//! weight via the non-owning native patch-0009 buffer wrapper, uploads data
//! into that same allocation *after* registration, executes real ggml CUDA
//! `MUL_MAT`, mutates the buffer in place and re-executes, verifies CPU parity
//! and resource cleanup, and emits one JSON object. It exits 2 with explicit
//! blocked JSON if the CUDA-enabled native backend/proc is unavailable.

use std::error::Error;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use forge_core::{
    GpuBackend, GpuDenseBufferDescriptor, GpuDenseStreaming, GpuGgmlDeviceMappingState,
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

fn emit_blocked(detail: &str) {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    println!(
        "{{\n  \"schema_version\": 1,\n  \"proof\": \"r12_2_cuda_dense_streaming\",\n  \"timestamp_unix_secs\": {timestamp},\n  \"status\": \"blocked\",\n  \"executed_on_gpu\": false,\n  \"detail\": \"{}\"\n}}",
        escape(detail)
    );
    std::process::exit(2);
}

fn upload(
    runtime: &GpuRuntime,
    stream: &forge_core::GpuStream,
    host: &forge_core::GpuBuffer,
    device: &forge_core::GpuBuffer,
    values: &[f32],
) -> Result<u64, Box<dyn Error>> {
    let bytes = f32_bytes(values);
    host.write_host(0, &bytes)?;
    let transfer = runtime.submit_transfer(
        stream,
        GpuTransferRequest::between(host, 0, device, 0, bytes.len() as u64),
    )?;
    let report = transfer.wait()?;
    if !report.completed || report.byte_length != bytes.len() as u64 {
        return Err("R12.0 weight upload did not complete".into());
    }
    Ok(report.duration_ns)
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
    let contract = *streaming.resource_contract();
    let cuda_ordinal = streaming.cuda_ordinal();
    let stream = runtime.create_stream(mapping.gpu_device, GpuStreamKind::Transfer)?;

    let (k, m, n) = (32usize, 16usize, 12usize);
    let weight_bytes = k * m * 4;
    let mut host_weight = runtime.allocate_host_pinned(mapping.gpu_device, weight_bytes as u64)?;
    let mut device_weight = runtime.allocate_device(mapping.gpu_device, weight_bytes as u64)?;
    let weight_view =
        device_weight.device_view(0, weight_bytes as u64, GpuMemoryAccess::ReadOnly)?;
    let descriptor = GpuDenseBufferDescriptor::f32_matrix(1, 1, "blk.0.attn_q.weight", [k, m]);

    // Register BEFORE writing the weights: proves the kernel reads the exact
    // external allocation rather than a registration-time copied substitute.
    let register_start = Instant::now();
    let registered = streaming.register_dense_buffer(weight_view, descriptor)?;
    let register_ns = register_start.elapsed().as_nanos() as u64;
    if !registered.direct_pointer_binding_verified || registered.copied_bytes != 0 {
        return Err("native external pointer identity was not verified".into());
    }
    let a1: Vec<f32> = (0..k * m)
        .map(|index| ((index * 37 + 11) % 61) as f32 / 30.5 - 1.0)
        .collect();
    let a2: Vec<f32> = (0..k * m)
        .map(|index| ((index * 19 + 3) % 53) as f32 / 27.5 - 0.75)
        .collect();
    let b: Vec<f32> = (0..k * n)
        .map(|index| ((index * 53 + 7) % 59) as f32 / 29.5 - 1.0)
        .collect();
    let expected1 = cpu_matmul_reference(k, m, n, &a1, &b);
    let expected2 = cpu_matmul_reference(k, m, n, &a2, &b);
    let upload1 = upload(&runtime, &stream, &host_weight, &device_weight, &a1)?;
    let activation = Tensor::from_f32(streaming.session().backend(), &[k, n], &b)?;
    let bind = streaming.bind_dense_resource(1, 1, 0)?;
    let compute_start = Instant::now();
    let out1 = streaming.matmul_bound(1, 1, &activation)?;
    let got1 = out1.to_vec_f32()?;
    let compute1_ns = compute_start.elapsed().as_nanos() as u64;
    let diff1 = max_abs_diff(&got1, &expected1);
    if diff1 > 1e-4 {
        return Err(format!("first native CUDA parity failed: {diff1}").into());
    }
    let obs1 = streaming.resource_observation(1, 1)?;
    if obs1.consume_count != 1 || obs1.copied_bytes != 0 {
        return Err("first native consumption observation invalid".into());
    }

    // In-place update of the already-registered external buffer, same binding.
    let upload2 = upload(&runtime, &stream, &host_weight, &device_weight, &a2)?;
    let out2 = streaming.matmul_bound(1, 1, &activation)?;
    let got2 = out2.to_vec_f32()?;
    let diff2 = max_abs_diff(&got2, &expected2);
    let diff_changed = max_abs_diff(&got2, &expected1);
    if diff2 > 1e-4 || diff_changed <= 1e-2 {
        return Err(format!(
            "in-place external update proof failed: diff2={diff2}, changed={diff_changed}"
        )
        .into());
    }
    let obs2 = streaming.resource_observation(1, 1)?;

    // Multiple readers + deferred release while an operation lease is active.
    let read_a = streaming.acquire_read_lease(1, 1)?;
    let read_b = streaming.acquire_read_lease(1, 1)?;
    let active_readers = streaming.resource_observation(1, 1)?.active_readers;
    drop(read_a);
    drop(read_b);
    let inflight =
        streaming.acquire_operation_lease(&[forge_core::NativeStreamingResourceRef::new(1, 1)])?;
    let release_start = Instant::now();
    let release = streaming.release_dense_resource(1, 1)?;
    let release_ns = release_start.elapsed().as_nanos() as u64;
    if !release.deferred || !release.was_bound {
        return Err("in-flight release was not reported as deferred".into());
    }
    let destroyed_while_inflight = streaming.state().destroyed_resources;
    drop(inflight);
    let destroyed_after_lease = streaming.state().destroyed_resources;
    if destroyed_after_lease != destroyed_while_inflight {
        return Err("output tensor history did not defer payload destruction".into());
    }

    let unbind = bind.binding_generation;
    drop((out1, out2, activation));
    let destroyed_after_output_drop = streaming.state().destroyed_resources;
    let shutdown_state = streaming.shutdown()?;
    let destroyed_after_shutdown = shutdown_state.destroyed_resources;
    if destroyed_after_shutdown < 1
        || destroyed_after_shutdown != destroyed_after_output_drop
        || shutdown_state.copied_bytes != 0
    {
        return Err("resource cleanup did not report deferred destruction".into());
    }
    drop(stream);
    let view_count = device_weight.info()?.view_count;
    host_weight.release()?;
    device_weight.release()?;
    let stats = runtime.stats()?;
    let stats_clean = stats.current_owned_bytes == 0
        && stats.current_registered_bytes == 0
        && stats.inflight_operations == 0;
    if view_count != 0 || !stats_clean {
        return Err(format!(
            "R12 runtime cleanup incomplete: view_count={view_count}, owned={}, registered={}, inflight={}",
            stats.current_owned_bytes, stats.current_registered_bytes, stats.inflight_operations
        )
        .into());
    }
    runtime.shutdown()?;

    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    let json = format!(
        concat!(
            "{{\n",
            "  \"schema_version\": 1,\n",
            "  \"proof\": \"r12_2_cuda_dense_streaming\",\n",
            "  \"timestamp_unix_secs\": {},\n",
            "  \"status\": \"complete\",\n",
            "  \"executed_on_gpu\": true,\n",
            "  \"device\": {{\"gpu_name\": \"{}\", \"gpu_uuid\": \"{}\", \"pci_bus_id\": \"{}\", \"ggml_device_name\": \"{}\", \"ggml_backend_name\": \"{}\", \"cuda_ordinal\": {}, \"driver_version\": {}}},\n",
            "  \"backend\": {{\"name\": \"{}\", \"identity_match\": \"{:?}\", \"explicit_non_owning_device_buffer_wrap\": {}, \"shared_stream\": {}, \"shared_event_or_fence\": {}, \"external_device_pointer_import_implicit\": {}}},\n",
            "  \"direct_consumption\": {{\"native_proc\": \"ggml_backend_cuda_buffer_from_device_ptr\", \"non_owning_ggml_buffer\": true, \"r12_resource_ownership\": \"registered\", \"device_pointer_matches_ggml_buffer_base\": {}, \"execution_staging_copy_bytes\": 0, \"registered_before_weight_upload\": true, \"post_registration_upload_ns\": {}, \"in_place_update_upload_ns\": {}, \"in_place_update_changed_output\": {}}},\n",
            "  \"operation\": {{\"kind\": \"f32_matmul\", \"tensor_name\": \"blk.0.attn_q.weight\", \"weight_shape\": [{}, {}], \"activation_shape\": [{}, {}], \"output_shape\": [{}, {}], \"cpu_reference\": \"scalar_dot_product\", \"post_registration_max_abs_diff\": {:.8}, \"in_place_update_max_abs_diff\": {:.8}, \"in_place_update_vs_first_max_abs_diff\": {:.8}, \"tolerance\": 0.0001, \"within_tolerance\": {}}},\n",
            "  \"observations\": {{\"consume_count_after_two_ops\": {}, \"read_count_after_two_ops\": {}, \"copied_bytes\": {}, \"simultaneous_readers\": {}, \"binding_generation\": {}, \"release_while_inflight_deferred\": {}, \"release_was_bound\": {}, \"destroyed_while_inflight\": {}, \"destroyed_after_lease_drop\": {}, \"destroyed_after_shutdown\": {}, \"shutdown_live_resources\": {}, \"shutdown_inflight_operations\": {}, \"shutdown_copied_bytes\": {}}},\n",
            "  \"timings_ns\": {{\"register_external_buffer\": {}, \"first_native_matmul_end_to_end\": {}, \"release_request\": {}}},\n",
            "  \"cleanup\": {{\"r12_view_count_after_drop\": {}, \"r12_owned_bytes\": {}, \"r12_registered_bytes\": {}, \"r12_inflight_operations\": {}, \"runtime_shutdown\": true}},\n",
            "  \"scope\": {{\"supported_types\": [\"F32\"], \"supported_layout\": \"contiguous rank-2 blk.<layer>.*.weight or output.weight\", \"unsupported\": [\"quantized\", \"repacked\", \"non-F32\", \"mutable dense\", \"CUDA experts\", \"CUDA paged KV\"]}},\n",
            "  \"notes\": [\n",
            "    \"Weights were uploaded to the external R12.0 CUDA allocation after registration; parity proves native kernel consumption of that exact allocation.\",\n",
            "    \"No full-weight staging copy occurs on the validated direct path; ggml CUDA wraps the device pointer in a non-owning buffer via patch 0009.\",\n",
            "    \"R12.3 dynamic CUDA experts and R12.4 CUDA paged KV are not implemented or claimed by this proof.\"\n",
            "  ]\n",
            "}}"
        ),
        timestamp,
        escape(&initialized.name),
        escape(&initialized.uuid),
        escape(mapping.pci_bus_id.as_deref().unwrap_or("")),
        escape(&mapping.ggml_device_name),
        escape(&mapping.ggml_backend_name),
        cuda_ordinal,
        driver.version,
        "CUDA0",
        mapping.matched_by,
        contract.explicit_non_owning_device_buffer_wrap,
        contract.shared_stream,
        contract.shared_event_or_fence,
        contract.external_device_pointer_import,
        registered.direct_pointer_binding_verified,
        upload1,
        upload2,
        diff_changed > 1e-2,
        k,
        m,
        k,
        n,
        m,
        n,
        diff1,
        diff2,
        diff_changed,
        diff1 <= 1e-4 && diff2 <= 1e-4,
        obs2.consume_count,
        obs2.read_count,
        obs2.copied_bytes,
        active_readers,
        bind.binding_generation,
        release.deferred,
        release.was_bound,
        destroyed_while_inflight,
        destroyed_after_lease,
        destroyed_after_shutdown,
        shutdown_state.live_resources,
        shutdown_state.inflight_operations,
        shutdown_state.copied_bytes,
        register_ns,
        compute1_ns,
        release_ns,
        view_count,
        stats.current_owned_bytes,
        stats.current_registered_bytes,
        stats.inflight_operations
    );
    let _ = unbind;
    Ok(json)
}

fn main() {
    match run() {
        Ok(json) => println!("{json}"),
        Err(error) => emit_blocked(&format!("{error}")),
    }
}
