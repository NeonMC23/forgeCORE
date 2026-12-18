//! R13 native asynchronous execution benchmark (JSON).
//!
//! Measures real paths on a CUDA GPU: synchronous vs asynchronous dense
//! matmul latency, targeted completion-fence overhead, host file staging
//! throughput, and a measured transfer/compute concurrency timeline. Numbers
//! are observations from this run only; no speedup is claimed. Exits 2 with
//! blocked JSON when the native CUDA backend or patch-0012 procs are absent.

use std::io::Write;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use forge_core::{
    GpuAsyncState, GpuBackend, GpuDenseBufferDescriptor, GpuDenseStreaming,
    GpuGgmlDeviceMappingState, GpuGgmlIntegrationStatus, GpuMemoryAccess, GpuRuntime,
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

fn emit_blocked(detail: &str) {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    println!(
        "{{\n  \"schema_version\": 1,\n  \"benchmark\": \"r13_cuda_async_execution\",\n  \"timestamp_unix_secs\": {timestamp},\n  \"status\": \"blocked\",\n  \"executed_on_gpu\": false,\n  \"detail\": \"{}\"\n}}",
        escape(detail)
    );
    std::process::exit(2);
}

fn percentile(sorted: &[u64], fraction: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let index = ((sorted.len() - 1) as f64 * fraction).round() as usize;
    sorted[index.min(sorted.len() - 1)]
}

fn summarize(values: &mut [u64]) -> (u64, u64, u64) {
    values.sort_unstable();
    (
        percentile(values, 0.50),
        percentile(values, 0.95),
        *values.last().unwrap_or(&0),
    )
}

fn run() -> Result<String, Box<dyn std::error::Error>> {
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
    let mut dense = GpuDenseStreaming::open(&runtime, device)?;
    if !dense.resource_contract().explicit_cuda_event_interop {
        return Err("patch-0012 CUDA event interop procs are not exposed".into());
    }
    let transfer_stream = runtime.create_stream(device, GpuStreamKind::Transfer)?;

    // ---- Dense matmul: sync vs async targeted-wait latency ----
    let (k, m, n) = (512usize, 512usize, 512usize);
    let weight_len = k * m * 4;
    let host_weight = runtime.allocate_host_pinned(device, weight_len as u64)?;
    let device_weight = runtime.allocate_device(device, weight_len as u64)?;
    let weight_values: Vec<f32> = (0..k * m)
        .map(|index| ((index * 37 + 11) % 61) as f32 / 30.5 - 1.0)
        .collect();
    let weight_bytes: Vec<u8> = weight_values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    host_weight.write_host(0, &weight_bytes)?;
    let up = runtime.submit_transfer(
        &transfer_stream,
        GpuTransferRequest::between(&host_weight, 0, &device_weight, 0, weight_len as u64),
    )?;
    if !up.wait()?.completed {
        return Err("initial weight upload did not complete".into());
    }
    let weight_view = device_weight.device_view(0, weight_len as u64, GpuMemoryAccess::ReadOnly)?;
    dense.register_dense_buffer(
        weight_view,
        GpuDenseBufferDescriptor::f32_matrix(1, 1, "blk.0.attn_q.weight", [k, m]),
    )?;
    dense.bind_dense_resource(1, 1, 0)?;
    let activation_values: Vec<f32> = (0..k * n)
        .map(|index| ((index * 53 + 7) % 59) as f32 / 29.5 - 1.0)
        .collect();
    let activation = Tensor::from_f32(dense.session().backend(), &[k, n], &activation_values)?;

    // Warmup.
    let warm = dense.matmul_bound(1, 1, &activation)?;
    drop(warm);
    let mut sync_ns = Vec::with_capacity(20);
    let mut async_ns = Vec::with_capacity(20);
    for _ in 0..20 {
        let start = Instant::now();
        let out = dense.matmul_bound(1, 1, &activation)?;
        sync_ns.push(start.elapsed().as_nanos() as u64);
        drop(out);
        let start = Instant::now();
        let mut op = dense.matmul_bound_async(1, 1, &activation)?;
        if op.wait_timeout(Duration::from_secs(10))? != GpuAsyncState::Completed {
            return Err("async matmul did not complete".into());
        }
        async_ns.push(start.elapsed().as_nanos() as u64);
        drop(op.wait()?);
    }
    let (sync_p50, sync_p95, _sync_max) = summarize(&mut sync_ns);
    let (async_p50, async_p95, _async_max) = summarize(&mut async_ns);

    // Targeted completion-fence overhead on an idle native stream.
    let mut fence_ns = Vec::with_capacity(50);
    for _ in 0..50 {
        let start = Instant::now();
        let fence = dense.session().record_completion_fence()?;
        fence.wait_timeout(Duration::from_secs(5))?;
        fence_ns.push(start.elapsed().as_nanos() as u64);
    }
    let (fence_p50, fence_p95, _fence_max) = summarize(&mut fence_ns);

    // Host file staging throughput (16 MiB file -> pinned host buffer).
    let stage_len = 16 * 1024 * 1024usize;
    let stage_host = runtime.allocate_host_pinned(device, stage_len as u64)?;
    let stage_path = std::env::temp_dir().join(format!(
        "forge_r13_bench_{}_{}.bin",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    ));
    {
        let mut file = std::fs::File::create(&stage_path)?;
        let block = vec![0x5au8; 1024 * 1024];
        for _ in 0..16 {
            file.write_all(&block)?;
        }
    }
    let stage_file = std::fs::File::open(&stage_path)?;
    let stage_start = Instant::now();
    let stage = runtime.stage_host_from_file(&stage_host, 0, &stage_file, 0, stage_len as u64)?;
    let stage_ns = stage_start.elapsed().as_nanos() as u64;
    let _ = std::fs::remove_file(&stage_path);
    drop(stage_host);

    // Transfer/compute concurrency: compute uses the ggml stream, transfer
    // uses the R12.0 transfer stream, both on the same device/context.
    let (ck, cm, cn) = (512usize, 512usize, 512usize);
    let cweight_len = ck * cm * 4;
    let cweight_host = runtime.allocate_host_pinned(device, cweight_len as u64)?;
    let cweight_dev = runtime.allocate_device(device, cweight_len as u64)?;
    let cweight_values: Vec<f32> = (0..ck * cm)
        .map(|index| ((index * 19 + 3) % 53) as f32 / 27.5 - 0.75)
        .collect();
    let cweight_bytes: Vec<u8> = cweight_values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    cweight_host.write_host(0, &cweight_bytes)?;
    let up = runtime.submit_transfer(
        &transfer_stream,
        GpuTransferRequest::between(&cweight_host, 0, &cweight_dev, 0, cweight_len as u64),
    )?;
    if !up.wait()?.completed {
        return Err("compute weight upload did not complete".into());
    }
    let cweight_view = cweight_dev.device_view(0, cweight_len as u64, GpuMemoryAccess::ReadOnly)?;
    dense.register_dense_buffer(
        cweight_view,
        GpuDenseBufferDescriptor::f32_matrix(2, 1, "blk.0.attn_k.weight", [ck, cm]),
    )?;
    dense.bind_dense_resource(2, 1, dense.state().binding_generation)?;
    let cactivation_values: Vec<f32> = (0..ck * cn)
        .map(|index| ((index * 29 + 13) % 47) as f32 / 23.5 - 0.5)
        .collect();
    let cactivation = Tensor::from_f32(dense.session().backend(), &[ck, cn], &cactivation_values)?;

    let transfer_len = 32 * 1024 * 1024usize;
    let transfer_host = runtime.allocate_host_pinned(device, transfer_len as u64)?;
    let transfer_dev = runtime.allocate_device(device, transfer_len as u64)?;
    transfer_host.write_host(0, &vec![0x3cu8; transfer_len])?;

    // Warmup both paths.
    let _ = dense.matmul_bound(2, 1, &cactivation)?;
    let warm_transfer = runtime.submit_transfer(
        &transfer_stream,
        GpuTransferRequest::between(&transfer_host, 0, &transfer_dev, 0, transfer_len as u64),
    )?;
    if !warm_transfer.wait()?.completed {
        return Err("warmup transfer failed".into());
    }

    let mut compute_only_ns = Vec::with_capacity(5);
    let mut transfer_only_ns = Vec::with_capacity(5);
    let mut sequential_ns = Vec::with_capacity(5);
    let mut concurrent_ns = Vec::with_capacity(5);
    let mut timeline_compute_ms = Vec::with_capacity(5);
    let mut timeline_transfer_ms = Vec::with_capacity(5);
    for _ in 0..5 {
        // Compute only.
        let start = Instant::now();
        let mut op = dense.matmul_bound_async(2, 1, &cactivation)?;
        if op.wait_timeout(Duration::from_secs(20))? != GpuAsyncState::Completed {
            return Err("compute-only did not complete".into());
        }
        compute_only_ns.push(start.elapsed().as_nanos() as u64);
        drop(op.wait()?);

        // Transfer only.
        let start = Instant::now();
        let transfer = runtime.submit_transfer(
            &transfer_stream,
            GpuTransferRequest::between(&transfer_host, 0, &transfer_dev, 0, transfer_len as u64),
        )?;
        if !transfer.wait()?.completed {
            return Err("transfer-only failed".into());
        }
        transfer_only_ns.push(start.elapsed().as_nanos() as u64);

        // Sequential: transfer completes before compute is submitted.
        let start = Instant::now();
        let transfer = runtime.submit_transfer(
            &transfer_stream,
            GpuTransferRequest::between(&transfer_host, 0, &transfer_dev, 0, transfer_len as u64),
        )?;
        if !transfer.wait()?.completed {
            return Err("sequential transfer failed".into());
        }
        let mut op = dense.matmul_bound_async(2, 1, &cactivation)?;
        if op.wait_timeout(Duration::from_secs(20))? != GpuAsyncState::Completed {
            return Err("sequential compute did not complete".into());
        }
        sequential_ns.push(start.elapsed().as_nanos() as u64);
        drop(op.wait()?);

        // Concurrent: submit native compute and R12.0 transfer, then wait both.
        let start_fence = transfer_stream.record_fence()?;
        let start = Instant::now();
        let mut op = dense.matmul_bound_async(2, 1, &cactivation)?;
        let transfer = runtime.submit_transfer(
            &transfer_stream,
            GpuTransferRequest::between(&transfer_host, 0, &transfer_dev, 0, transfer_len as u64),
        )?;
        let transfer_fence = transfer_stream.record_fence()?;
        if op.wait_timeout(Duration::from_secs(20))? != GpuAsyncState::Completed {
            return Err("concurrent compute did not complete".into());
        }
        if !transfer.wait()?.completed {
            return Err("concurrent transfer failed".into());
        }
        concurrent_ns.push(start.elapsed().as_nanos() as u64);
        let compute_end = op.completion_fence().elapsed_ms_since(&start_fence)?;
        let transfer_end = transfer_fence.elapsed_ms_since(&start_fence)?;
        timeline_compute_ms.push((compute_end * 1_000_000.0) as u64);
        timeline_transfer_ms.push((transfer_end * 1_000_000.0) as u64);
        drop(op.wait()?);
    }
    let (compute_p50, _, _) = summarize(&mut compute_only_ns);
    let (transfer_p50, _, _) = summarize(&mut transfer_only_ns);
    let (sequential_p50, _, _) = summarize(&mut sequential_ns);
    let (concurrent_p50, _, _) = summarize(&mut concurrent_ns);
    let (timeline_compute_p50_ns, _, _) = summarize(&mut timeline_compute_ms);
    let (timeline_transfer_p50_ns, _, _) = summarize(&mut timeline_transfer_ms);
    let observed_overlap = concurrent_p50 < sequential_p50;
    let overlap_ratio = if concurrent_p50 == 0 {
        0.0
    } else {
        sequential_p50 as f64 / concurrent_p50 as f64
    };

    drop((
        cactivation,
        cweight_dev,
        cweight_host,
        transfer_dev,
        transfer_host,
        device_weight,
        host_weight,
    ));
    let shutdown = dense.shutdown()?;
    if shutdown.live_resources != 0 || shutdown.inflight_operations != 0 {
        return Err("dense session shutdown not clean".into());
    }
    let mut transfer_stream = transfer_stream;
    transfer_stream.release()?;
    let stats = runtime.stats()?;
    if stats.current_owned_bytes != 0 || stats.inflight_operations != 0 {
        return Err("runtime leaked memory/operations".into());
    }
    runtime.shutdown()?;

    Ok(format!(
        "{{\n  \"schema_version\": 1,\n  \"benchmark\": \"r13_cuda_async_execution\",\n  \"timestamp_unix_secs\": {},\n  \"status\": \"ok\",\n  \"executed_on_gpu\": true,\n  \"device\": \"{}\",\n  \"dense_matmul_512x512x512\": {{\"sync_p50_ns\": {}, \"sync_p95_ns\": {}, \"async_targeted_wait_p50_ns\": {}, \"async_targeted_wait_p95_ns\": {}}},\n  \"completion_fence_idle\": {{\"p50_ns\": {}, \"p95_ns\": {}}},\n  \"host_file_staging_16mib\": {{\"bytes\": {}, \"chunks\": {}, \"duration_ns\": {}, \"throughput_mib_s\": {:.2}}},\n  \"transfer_compute_concurrency\": {{\n    \"compute_only_p50_ns\": {},\n    \"transfer_32mib_only_p50_ns\": {},\n    \"sequential_p50_ns\": {},\n    \"concurrent_p50_ns\": {},\n    \"event_timeline_compute_end_p50_ns\": {},\n    \"event_timeline_transfer_end_p50_ns\": {},\n    \"observed_overlap_this_run\": {},\n    \"sequential_over_concurrent_ratio_this_run\": {:.4},\n    \"note\": \"measured on one run only; not a general speedup claim\"\n  }},\n  \"leaks\": false\n}}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_secs())
            .unwrap_or(0),
        escape(&mapping.ggml_device_name),
        sync_p50,
        sync_p95,
        async_p50,
        async_p95,
        fence_p50,
        fence_p95,
        stage.bytes_written,
        stage.chunks,
        stage_ns,
        (stage.bytes_written as f64 / (1024.0 * 1024.0)) / (stage_ns as f64 / 1_000_000_000.0),
        compute_p50,
        transfer_p50,
        sequential_p50,
        concurrent_p50,
        timeline_compute_p50_ns,
        timeline_transfer_p50_ns,
        observed_overlap,
        overlap_ratio,
    ))
}

fn main() {
    match run() {
        Ok(json) => println!("{json}"),
        Err(error) => emit_blocked(&error.to_string()),
    }
}
