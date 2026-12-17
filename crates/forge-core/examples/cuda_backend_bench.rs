//! R12.1.1 reproducible benchmark for the native CUDA Runtime / ggml CUDA
//! backend integration.
//!
//! Usage:
//!   FORGE_LLAMA_DIR=... FORGE_LLAMA_BUILD_DIR=build-cuda \
//!     cargo run --quiet -p forge-core --example cuda_backend_bench --locked
//!
//! Requires a CUDA-enabled native build, matching CUDA runtime libraries and a
//! physical CUDA GPU. Emits one JSON object with separated timing groups
//! (backend open/session sync, R12.0 allocation/transfers, ggml upload /
//! matmul / download, explicit sync), CPU/GPU parity, and cleanup counters.
//! When the native backend is unavailable it emits an explicit blocked JSON
//! object and exits 2.

use std::error::Error;
use std::fmt::Write as _;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use forge_core::{
    matmul, DType, DeviceType, GpuBackend, GpuGgmlDeviceMappingState, GpuRuntime, GpuStreamKind,
    GpuTransferRequest, Tensor,
};

#[derive(Clone, Copy)]
struct Metric {
    iterations: usize,
    total_ns: u64,
    avg_ns: f64,
    min_ns: u64,
    max_ns: u64,
    p50_ns: u64,
    p95_ns: u64,
}

impl Metric {
    fn summarize(mut samples: Vec<u64>) -> Self {
        assert!(!samples.is_empty());
        samples.sort_unstable();
        let len = samples.len();
        let total_ns: u64 = samples.iter().sum();
        Self {
            iterations: len,
            total_ns,
            avg_ns: total_ns as f64 / len as f64,
            min_ns: samples[0],
            max_ns: samples[len - 1],
            p50_ns: samples[len / 2],
            p95_ns: samples[((len * 95) / 100).min(len - 1)],
        }
    }

    fn json(self) -> String {
        format!(
            "{{\"iterations\":{},\"total_ns\":{},\"avg_ns\":{:.2},\"min_ns\":{},\"max_ns\":{},\"p50_ns\":{},\"p95_ns\":{}}}",
            self.iterations, self.total_ns, self.avg_ns, self.min_ns, self.max_ns, self.p50_ns,
            self.p95_ns
        )
    }
}

fn escape(value: &str) -> String {
    let mut output = String::with_capacity(value.len() + 8);
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            other if other.is_control() => {
                let _ = write!(output, "\\u{:04x}", other as u32);
            }
            other => output.push(other),
        }
    }
    output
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

fn elapsed_ns(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}

fn emit_blocked(detail: &str) {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    println!(
        "{{\n  \"schema_version\": 1,\n  \"benchmark\": \"r12_1_1_cuda_backend\",\n  \"timestamp_unix_secs\": {timestamp},\n  \"status\": \"blocked\",\n  \"executed_on_gpu\": false,\n  \"detail\": \"{}\"\n}}",
        escape(detail)
    );
}

fn run(
    runtime: &GpuRuntime,
    mapping: &forge_core::GpuGgmlDeviceMapping,
) -> Result<String, Box<dyn Error>> {
    let initialized = runtime.initialize_device(mapping.gpu_device)?;

    // Backend open / drop cycles (includes native ggml CUDA backend init).
    let mut backend_open_samples = Vec::new();
    let mut backend_open_sync_samples = Vec::new();
    {
        let warmup = runtime.open_ggml_backend(mapping.gpu_device)?;
        let _ = warmup.synchronize()?;
    }
    for _ in 0..5 {
        let start = Instant::now();
        let session = runtime.open_ggml_backend(mapping.gpu_device)?;
        backend_open_samples.push(elapsed_ns(start));
        let start = Instant::now();
        let _ = session.synchronize()?;
        backend_open_sync_samples.push(elapsed_ns(start));
    }

    // R12.0 driver allocation/release cycles.
    let mut r12_alloc_samples = Vec::new();
    let mut r12_release_samples = Vec::new();
    for _ in 0..16 {
        let start = Instant::now();
        let mut pinned = runtime.allocate_host_pinned(mapping.gpu_device, 4 * 1024 * 1024)?;
        let mut device = runtime.allocate_device(mapping.gpu_device, 4 * 1024 * 1024)?;
        r12_alloc_samples.push(elapsed_ns(start));
        let start = Instant::now();
        pinned.release()?;
        device.release()?;
        r12_release_samples.push(elapsed_ns(start));
    }

    // R12.0 pinned H2D / D2H transfer benchmark.
    let transfer_bytes = 16 * 1024 * 1024usize;
    let transfer_data: Vec<u8> = (0..transfer_bytes)
        .map(|index| (index as u8).wrapping_mul(31).wrapping_add(7))
        .collect();
    let mut h2d_durations = Vec::new();
    let mut h2d_waits = Vec::new();
    let mut d2h_durations = Vec::new();
    let mut d2h_waits = Vec::new();
    {
        let stream = runtime.create_stream(mapping.gpu_device, GpuStreamKind::Transfer)?;
        let mut host_in =
            runtime.allocate_host_pinned(mapping.gpu_device, transfer_bytes as u64)?;
        let mut host_out =
            runtime.allocate_host_pinned(mapping.gpu_device, transfer_bytes as u64)?;
        let mut device = runtime.allocate_device(mapping.gpu_device, transfer_bytes as u64)?;
        host_in.write_host(0, &transfer_data)?;
        for _ in 0..2 {
            runtime
                .submit_transfer(
                    &stream,
                    GpuTransferRequest::between(&host_in, 0, &device, 0, transfer_bytes as u64),
                )?
                .wait()?;
            runtime
                .submit_transfer(
                    &stream,
                    GpuTransferRequest::between(&device, 0, &host_out, 0, transfer_bytes as u64),
                )?
                .wait()?;
        }
        for _ in 0..9 {
            let upload = runtime.submit_transfer(
                &stream,
                GpuTransferRequest::between(&host_in, 0, &device, 0, transfer_bytes as u64),
            )?;
            let report = upload.wait()?;
            h2d_durations.push(report.duration_ns);
            h2d_waits.push(report.wait_ns);
            let download = runtime.submit_transfer(
                &stream,
                GpuTransferRequest::between(&device, 0, &host_out, 0, transfer_bytes as u64),
            )?;
            let report = download.wait()?;
            d2h_durations.push(report.duration_ns);
            d2h_waits.push(report.wait_ns);
        }
        let mut verify = vec![0u8; transfer_bytes];
        host_out.read_host(0, &mut verify)?;
        if verify != transfer_data {
            return Err("R12.0 transfer verification failed".into());
        }
        host_in.release()?;
        host_out.release()?;
        device.release()?;
    }

    // ggml CUDA session: idle sync and repeated upload/matmul/download.
    let session = runtime.open_ggml_backend(mapping.gpu_device)?;
    let backend_name = session.backend_name().to_string();
    let backend_device_type = session.backend_device_type();
    let buffer_type_name = session.backend().default_buffer_type().name();
    if !matches!(backend_device_type, DeviceType::Gpu | DeviceType::Igpu)
        || !backend_name.to_ascii_uppercase().starts_with("CUDA")
        || !buffer_type_name.to_ascii_uppercase().starts_with("CUDA")
    {
        return Err("opened ggml backend is not a CUDA GPU backend".into());
    }
    let mut idle_sync_samples = Vec::new();
    for _ in 0..100 {
        let start = Instant::now();
        let _ = session.synchronize()?;
        idle_sync_samples.push(elapsed_ns(start));
    }

    let (k, m, n) = (128usize, 64usize, 64usize);
    let a: Vec<f32> = (0..k * m)
        .map(|index| ((index * 37 + 11) % 61) as f32 / 30.5 - 1.0)
        .collect();
    let b: Vec<f32> = (0..k * n)
        .map(|index| ((index * 53 + 7) % 59) as f32 / 29.5 - 1.0)
        .collect();
    let expected = cpu_matmul_reference(k, m, n, &a, &b);
    let a_bytes: Vec<u8> = a.iter().flat_map(|value| value.to_ne_bytes()).collect();
    let b_bytes: Vec<u8> = b.iter().flat_map(|value| value.to_ne_bytes()).collect();
    let mut host_a = runtime.allocate_host_pinned(mapping.gpu_device, a_bytes.len() as u64)?;
    let mut host_b = runtime.allocate_host_pinned(mapping.gpu_device, b_bytes.len() as u64)?;
    let mut host_c = runtime.allocate_host_pinned(mapping.gpu_device, (m * n * 4) as u64)?;
    host_a.write_host(0, &a_bytes)?;
    host_b.write_host(0, &b_bytes)?;
    let tensor_a = Tensor::empty(session.backend(), DType::F32, &[k, m])?;
    let tensor_b = Tensor::empty(session.backend(), DType::F32, &[k, n])?;
    let mut upload_samples = Vec::new();
    let mut compute_samples = Vec::new();
    let mut download_samples = Vec::new();
    let mut sync_after_compute_samples = Vec::new();
    let mut max_abs_diff = 0.0f32;
    for iteration in 0..18 {
        let start = Instant::now();
        session.upload_tensor_from_host_buffer(&tensor_a, &host_a, 0)?;
        session.upload_tensor_from_host_buffer(&tensor_b, &host_b, 0)?;
        let upload_ns = elapsed_ns(start);
        let start = Instant::now();
        let product = matmul(&tensor_a, &tensor_b)?;
        let compute_ns = elapsed_ns(start);
        let start = Instant::now();
        session.download_tensor_to_host_buffer(&product, &host_c, 0)?;
        let download_ns = elapsed_ns(start);
        let start = Instant::now();
        let _ = session.synchronize()?;
        let sync_ns = elapsed_ns(start);
        let mut output_bytes = vec![0u8; m * n * 4];
        host_c.read_host(0, &mut output_bytes)?;
        let got: Vec<f32> = output_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_ne_bytes(*chunk))
            .collect();
        let diff = got
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        if iteration >= 2 {
            upload_samples.push(upload_ns);
            compute_samples.push(compute_ns);
            download_samples.push(download_ns);
            sync_after_compute_samples.push(sync_ns);
            max_abs_diff = max_abs_diff.max(diff);
        }
        drop(product);
    }
    if max_abs_diff > 1e-4 {
        return Err(format!("CUDA matmul parity failed: max_abs_diff={max_abs_diff}").into());
    }
    let before_release = runtime.stats()?;
    host_a.release()?;
    host_b.release()?;
    host_c.release()?;
    drop(session);
    let after_release = runtime.stats()?;
    if after_release.current_owned_bytes != 0 || after_release.inflight_operations != 0 {
        return Err("runtime resources were not fully released".into());
    }
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    let json = format!(
        concat!(
            "{{\n",
            "  \"schema_version\": 1,\n",
            "  \"benchmark\": \"r12_1_1_cuda_backend\",\n",
            "  \"timestamp_unix_secs\": {},\n",
            "  \"status\": \"complete\",\n",
            "  \"executed_on_gpu\": true,\n",
            "  \"selected_device\": {{\"device_index\": {}, \"gpu_name\": \"{}\", \"gpu_uuid\": \"{}\", \"pci_bus_id\": \"{}\", \"ggml_device_name\": \"{}\", \"ggml_backend_name\": \"{}\", \"ggml_device_type\": \"{:?}\", \"identity_match\": \"{:?}\"}},\n",
            "  \"backend\": {{\"name\": \"{}\", \"device_type\": \"{:?}\", \"default_buffer_type_name\": \"{}\"}},\n",
            "  \"matrix\": {{\"kind\": \"f32_matmul\", \"k\": {}, \"m\": {}, \"n\": {}, \"output_elements\": {}, \"iterations\": 16}},\n",
            "  \"parity\": {{\"max_abs_diff\": {:.8}, \"tolerance\": 0.0001, \"within_tolerance\": true}},\n",
            "  \"metrics_ns\": {{\n",
            "    \"backend_open\": {},\n",
            "    \"backend_session_sync\": {},\n",
            "    \"r12_alloc_pair\": {},\n",
            "    \"r12_release_pair\": {},\n",
            "    \"r12_h2d_duration\": {},\n",
            "    \"r12_h2d_wait\": {},\n",
            "    \"r12_d2h_duration\": {},\n",
            "    \"r12_d2h_wait\": {},\n",
            "    \"ggml_upload_tensors\": {},\n",
            "    \"ggml_matmul_end_to_end\": {},\n",
            "    \"ggml_download_tensor\": {},\n",
            "    \"ggml_sync_after_compute\": {},\n",
            "    \"ggml_sync_idle\": {}\n",
            "  }},\n",
            "  \"transfer_bytes\": {},\n",
            "  \"cleanup\": {{\"before_release_owned_bytes\": {}, \"before_release_inflight_operations\": {}, \"after_release_owned_bytes\": {}, \"after_release_inflight_operations\": {}, \"after_release_active_leases\": {}, \"verified\": true}},\n",
            "  \"notes\": [\n",
            "    \"Computation ran through the native ggml CUDA backend (CUDA0) using R12.0 pinned host buffers and the safe owner-API copy bridge.\",\n",
            "    \"ggml_matmul_end_to_end is host wall time for the existing safe Tensor matmul call (includes ggml graph dispatch and backend synchronization inside the op); upload/download/sync are measured separately.\",\n",
            "    \"R12.0 and ggml CUDA own independent streams/buffers; no shared-stream, external-device-pointer import or deterministic overlap claim is made.\"\n",
            "  ]\n",
            "}}"
        ),
        timestamp,
        initialized.id.index(),
        escape(&initialized.name),
        escape(&initialized.uuid),
        escape(mapping.pci_bus_id.as_deref().unwrap_or("")),
        escape(&mapping.ggml_device_name),
        escape(&mapping.ggml_backend_name),
        mapping.ggml_device_type,
        mapping.matched_by,
        escape(&backend_name),
        backend_device_type,
        escape(&buffer_type_name),
        k,
        m,
        n,
        m * n,
        max_abs_diff,
        Metric::summarize(backend_open_samples).json(),
        Metric::summarize(backend_open_sync_samples).json(),
        Metric::summarize(r12_alloc_samples).json(),
        Metric::summarize(r12_release_samples).json(),
        Metric::summarize(h2d_durations).json(),
        Metric::summarize(h2d_waits).json(),
        Metric::summarize(d2h_durations).json(),
        Metric::summarize(d2h_waits).json(),
        Metric::summarize(upload_samples).json(),
        Metric::summarize(compute_samples).json(),
        Metric::summarize(download_samples).json(),
        Metric::summarize(sync_after_compute_samples).json(),
        Metric::summarize(idle_sync_samples).json(),
        transfer_bytes,
        before_release.current_owned_bytes,
        before_release.inflight_operations,
        after_release.current_owned_bytes,
        after_release.inflight_operations,
        after_release.active_leases
    );
    Ok(json)
}

fn main() -> Result<(), Box<dyn Error>> {
    let runtime = GpuRuntime::new()?;
    let integration = runtime.ggml_integration()?;
    let mapping = integration.mappings.iter().find_map(|state| match state {
        GpuGgmlDeviceMappingState::Mapped(mapping) if mapping.backend == GpuBackend::Cuda => {
            Some(mapping.clone())
        }
        _ => None,
    });
    let Some(mapping) = mapping else {
        let detail = format!(
            "native ggml CUDA backend is unavailable: {:?}",
            integration.status
        );
        emit_blocked(&detail);
        std::process::exit(2);
    };
    match run(&runtime, &mapping) {
        Ok(json) => {
            println!("{json}");
            Ok(())
        }
        Err(error) => {
            println!(
                "{{\n  \"schema_version\": 1,\n  \"benchmark\": \"r12_1_1_cuda_backend\",\n  \"status\": \"failed\",\n  \"executed_on_gpu\": false,\n  \"detail\": \"{}\"\n}}",
                escape(&error.to_string())
            );
            std::process::exit(1);
        }
    }
}
