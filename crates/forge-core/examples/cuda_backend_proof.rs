//! R12.1 native CUDA/ggml backend execution proof JSON probe.
//!
//! Usage:
//!   cargo run --quiet -p forge-core --example cuda_backend_proof --locked
//!
//! On a CUDA-enabled native build with matching CUDA runtime libraries and a
//! physical GPU this runs a deterministic F32 matmul through the mapped ggml
//! CUDA backend, compares it with a scalar CPU reference, and verifies an
//! R12.0 pinned/device roundtrip on the same physical device. The output is one
//! JSON object. When prerequisites are missing it emits a structured `blocked`
//! object and exits with code 2; it never claims GPU execution without running
//! the native backend.

use std::error::Error;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use forge_core::{
    matmul, DType, DeviceType, GpuBackend, GpuGgmlDeviceMappingState, GpuGgmlIntegrationStatus,
    GpuRuntime, GpuStreamKind, GpuTransferRequest, Tensor,
};

fn pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|index| seed.wrapping_add((index as u8).wrapping_mul(31)))
        .collect()
}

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

fn artifact_path() -> PathBuf {
    if let Ok(explicit) = std::env::var("FORGE_GGML_CUDA_ARTIFACT") {
        return PathBuf::from(explicit);
    }
    let llama_dir = std::env::var("FORGE_LLAMA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let sibling = PathBuf::from("../native");
            if sibling.exists() {
                sibling
            } else {
                PathBuf::from("/var/tmp/forge-native")
            }
        });
    llama_dir
        .join("build-cuda")
        .join("bin")
        .join("libggml-cuda.so")
}

fn status_label(status: &GpuGgmlIntegrationStatus) -> (&'static str, String) {
    match status {
        GpuGgmlIntegrationStatus::NativeCudaAvailable { mapped_devices } => (
            "native_cuda_available",
            format!("{mapped_devices} mapped CUDA device(s)"),
        ),
        GpuGgmlIntegrationStatus::DriverRuntimeOnly { reason } => {
            ("driver_runtime_only", reason.clone())
        }
        GpuGgmlIntegrationStatus::NoCudaDeviceAvailable { reason } => {
            ("no_cuda_device_available", reason.clone())
        }
        GpuGgmlIntegrationStatus::DeviceMappingMismatch { reason } => {
            ("device_mapping_mismatch", reason.clone())
        }
    }
}

fn emit_blocked(runtime: &GpuRuntime, reason: &str, artifact: &Path) -> Result<(), Box<dyn Error>> {
    let driver = runtime.driver_info()?;
    let devices = runtime.devices()?;
    let integration = runtime.ggml_integration()?;
    let artifact_present = artifact.exists();
    eprintln!("cuda_backend_proof: blocked: {reason}");
    println!("{{");
    println!("  \"schema_version\": 1,");
    println!("  \"proof\": \"r12_1_native_cuda_backend\",");
    println!(
        "  \"timestamp_unix_secs\": {},",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_secs())
            .unwrap_or(0)
    );
    println!("  \"status\": \"blocked\",");
    println!("  \"executed_on_gpu\": false,");
    println!("  \"blocker\": \"{}\",", escape(reason));
    println!(
        "  \"runtime\": {{\"driver_available\": {}, \"driver_version\": {}, \"cuda_device_count\": {}, \"devices\": [{}]}},",
        driver.available,
        driver.version,
        devices.iter().filter(|device| device.backend == GpuBackend::Cuda).count(),
        devices
            .iter()
            .map(|device| format!(
                "{{\"device_index\":{},\"backend\":\"{:?}\",\"name\":\"{}\",\"initialized\":{},\"available\":{}}}",
                device.id.index(),
                device.backend,
                escape(&device.name),
                device.initialized,
                device.available
            ))
            .collect::<Vec<_>>()
            .join(",")
    );
    let (status, detail) = status_label(&integration.status);
    println!(
        "  \"ggml_integration\": {{\"status\": \"{}\", \"detail\": \"{}\", \"ggml_device_count\": {}, \"ggml_cuda_device_count\": {}, \"runtime_cuda_device_count\": {}}},",
        status,
        escape(&detail),
        integration.ggml_device_count,
        integration.ggml_cuda_device_count,
        integration.runtime_cuda_device_count
    );
    let unmapped: Vec<String> = integration
        .mappings
        .iter()
        .filter_map(|state| match state {
            GpuGgmlDeviceMappingState::Unmapped {
                ordinal, reason, ..
            } => Some(format!("ordinal {ordinal}: {reason}")),
            GpuGgmlDeviceMappingState::Mapped(_) => None,
        })
        .collect();
    println!(
        "  \"unmapped\": [{}],",
        unmapped
            .iter()
            .map(|item| format!("\"{}\"", escape(item)))
            .collect::<Vec<_>>()
            .join(",")
    );
    println!(
        "  \"artifact\": {{\"path\": \"{}\", \"present\": {}, \"load_verified_by_this_example\": false}},",
        escape(&artifact.display().to_string()),
        artifact_present
    );
    println!("  \"notes\": [");
    println!("    \"This JSON is an explicit blocked result. No native ggml CUDA backend execution was attempted or claimed.\",");
    println!("    \"Use scripts/setup-native-cuda.sh --inspect/--verify-artifact/--verify-load for separated build/load diagnostics.\",");
    println!("    \"R12.0 driver-runtime validation is separate (docs/R12_0_GPU_ARCHITECTURE.md); it does not imply ggml backend execution.\"");
    println!("  ]");
    println!("}}");
    Ok(())
}

struct ProofOutcome {
    json: String,
}

fn run_proof(
    runtime: &GpuRuntime,
    mapping: &forge_core::GpuGgmlDeviceMapping,
    artifact: &Path,
) -> Result<ProofOutcome, Box<dyn Error>> {
    let initialized = runtime.initialize_device(mapping.gpu_device)?;
    let contract = runtime.ggml_integration()?.resource_contract;

    let stream = runtime.create_stream(mapping.gpu_device, GpuStreamKind::Transfer)?;
    let bytes = 64 * 1024usize;
    let data = pattern(bytes, 29);
    let alloc_start = Instant::now();
    let mut host_in = runtime.allocate_host_pinned(mapping.gpu_device, bytes as u64)?;
    let mut host_out = runtime.allocate_host_pinned(mapping.gpu_device, bytes as u64)?;
    let mut device_buf = runtime.allocate_device(mapping.gpu_device, bytes as u64)?;
    let r12_alloc_ns = alloc_start.elapsed().as_nanos() as u64;
    host_in.write_host(0, &data)?;
    let upload = runtime.submit_transfer(
        &stream,
        GpuTransferRequest::between(&host_in, 0, &device_buf, 0, bytes as u64),
    )?;
    let upload_report = upload.wait()?;
    let download = runtime.submit_transfer(
        &stream,
        GpuTransferRequest::between(&device_buf, 0, &host_out, 0, bytes as u64),
    )?;
    let download_report = download.wait()?;
    let mut copied = vec![0u8; bytes];
    host_out.read_host(0, &mut copied)?;
    let r12_verified = copied == data;
    let r12_clean_after_ops = device_buf.info()?.active_readers == 0
        && device_buf.info()?.active_writers == 0
        && device_buf.info()?.pending_operations == 0
        && host_in.info()?.pending_operations == 0;
    let r12_active_ops_after = runtime.stats()?.inflight_operations;
    let release_start = Instant::now();
    for buffer in [&mut host_in, &mut host_out, &mut device_buf] {
        buffer.release()?;
    }
    let r12_release_ns = release_start.elapsed().as_nanos() as u64;
    drop(stream);
    let r12_owned_bytes_after_release = runtime.stats()?.current_owned_bytes;

    let open_start = Instant::now();
    let session = runtime.open_ggml_backend(mapping.gpu_device)?;
    let backend_open_ns = open_start.elapsed().as_nanos() as u64;
    let backend_name = session.backend_name().to_string();
    let backend_device_type = session.backend_device_type();
    let default_buffer_type_name = session.backend().default_buffer_type().name();
    let buffer_type_is_cuda = default_buffer_type_name
        .to_ascii_uppercase()
        .starts_with("CUDA");
    let (k, m, n) = (16usize, 4usize, 8usize);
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
    let ta = Tensor::empty(session.backend(), DType::F32, &[k, m])?;
    let tb = Tensor::empty(session.backend(), DType::F32, &[k, n])?;
    let compute_start = Instant::now();
    let upload_a_bytes = session.upload_tensor_from_host_buffer(&ta, &host_a, 0)?;
    let upload_b_bytes = session.upload_tensor_from_host_buffer(&tb, &host_b, 0)?;
    let product = matmul(&ta, &tb)?;
    let download_bytes = session.download_tensor_to_host_buffer(&product, &host_c, 0)?;
    let compute_ns = compute_start.elapsed().as_nanos() as u64;
    let sync_start = Instant::now();
    let sync_wait_ns = session.synchronize()?.wait_ns;
    let sync_wall_ns = sync_start.elapsed().as_nanos() as u64;
    let mut c_bytes = vec![0u8; m * n * 4];
    host_c.read_host(0, &mut c_bytes)?;
    let got: Vec<f32> = c_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_ne_bytes(*chunk))
        .collect();
    assert_eq!(product.shape(), &[m, n]);
    let max_abs_diff = got
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let within_tolerance = max_abs_diff <= 1e-4;
    let output_len = got.len();
    let host_readback_verified = got.len() == expected.len() && within_tolerance;
    drop((ta, tb, product));
    host_a.release()?;
    host_b.release()?;
    host_c.release()?;
    let backend_is_cuda = backend_name.to_ascii_uppercase().starts_with("CUDA")
        && matches!(backend_device_type, DeviceType::Gpu | DeviceType::Igpu);
    if !backend_is_cuda || !buffer_type_is_cuda {
        return Err(format!(
            "opened backend {backend_name:?} ({backend_device_type:?}, buffer type {default_buffer_type_name:?}) is not a CUDA GPU backend"
        )
        .into());
    }
    if !r12_verified {
        return Err("R12.0 pinned/device roundtrip data verification failed".into());
    }
    if !r12_clean_after_ops || r12_active_ops_after != 0 {
        return Err("R12.0 runtime operations did not drain cleanly".into());
    }
    if r12_owned_bytes_after_release != 0 {
        return Err(format!(
            "R12.0 resources not fully released: current_owned_bytes={r12_owned_bytes_after_release}"
        )
        .into());
    }
    if !within_tolerance {
        return Err(format!(
            "native ggml CUDA matmul differs from CPU reference: max_abs_diff={max_abs_diff}"
        )
        .into());
    }
    drop(session);
    let runtime_stats = runtime.stats()?;
    if runtime_stats.current_owned_bytes != 0 || runtime_stats.inflight_operations != 0 {
        return Err("R12.0 runtime still reports live resources after proof".into());
    }

    let json = format!(
        concat!(
            "{{\n",
            "  \"schema_version\": 1,\n",
            "  \"proof\": \"r12_1_native_cuda_backend\",\n",
            "  \"timestamp_unix_secs\": {},\n",
            "  \"status\": \"complete\",\n",
            "  \"executed_on_gpu\": {},\n",
            "  \"selected_device\": {{\"device_index\": {}, \"gpu_name\": \"{}\", \"gpu_uuid\": \"{}\", \"pci_bus_id\": \"{}\", \"ggml_device_name\": \"{}\", \"ggml_backend_name\": \"{}\", \"ggml_device_type\": \"{:?}\", \"identity_match\": \"{:?}\"}},\n",
            "  \"backend_verification\": {{\"backend_name\": \"{}\", \"backend_device_type\": \"{:?}\", \"default_buffer_type_name\": \"{}\", \"is_cuda_gpu_backend\": {}, \"resource_contract\": {{\"external_device_pointer_import\": {}, \"external_host_pointer_import\": {}, \"shared_stream\": {}, \"shared_event_or_fence\": {}, \"cross_runtime_buffer_sharing\": {}, \"copy_between_owners_required\": {}}}}},\n",
            "  \"r12_0_driver_roundtrip\": {{\"bytes\": {}, \"h2d_verified\": {}, \"h2d_async\": {}, \"h2d_duration_ns\": {}, \"d2h_verified\": {}, \"d2h_async\": {}, \"d2h_duration_ns\": {}, \"data_verified\": {}, \"ops_drained\": {}, \"inflight_after\": {}, \"owned_bytes_after_release\": {}}},\n",
            "  \"cross_runtime_bridge\": {{\"upload_a_bytes\": {}, \"upload_b_bytes\": {}, \"download_bytes\": {}, \"host_buffer_readback_verified\": {}}},\n",
            "  \"operation\": {{\"kind\": \"f32_matmul\", \"a_shape\": [{}, {}], \"b_shape\": [{}, {}], \"output_shape\": [{}, {}], \"output_elements\": {}, \"cpu_reference\": \"scalar_dot_product\", \"max_abs_diff\": {:.8}, \"tolerance\": 0.0001, \"within_tolerance\": {}}},\n",
            "  \"timings_ns\": {{\"backend_open\": {}, \"r12_alloc_release\": [{}, {}], \"ggml_upload_matmul_download\": {}, \"ggml_synchronize_wait\": {}, \"ggml_synchronize_wall\": {}}},\n",
            "  \"verification\": {{\"native_ggml_cuda_compute\": {}, \"cpu_reference_parity\": {}, \"r12_runtime_cleanup\": {}, \"runtime_inflight_operations\": {}, \"runtime_owned_bytes\": {}}},\n",
            "  \"artifact\": {{\"path\": \"{}\", \"present\": {}}},\n",
            "  \"notes\": [\n",
            "    \"Computation ran through ggml backend opened by native Backend::open_device on the mapped CUDA device; requires CUDA-enabled build and runtime libraries.\",\n",
            "    \"R12.0 runtime and ggml backend own independent streams/buffers; the proof copies host data through each owner API and does not claim shared streams or external device-pointer import.\"\n",
            "  ]\n",
            "}}"
        ),
        SystemTime::now().duration_since(UNIX_EPOCH).map(|duration| duration.as_secs()).unwrap_or(0),
        r12_verified && within_tolerance && backend_is_cuda,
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
        escape(&default_buffer_type_name),
        backend_is_cuda,
        contract.external_device_pointer_import,
        contract.external_host_pointer_import,
        contract.shared_stream,
        contract.shared_event_or_fence,
        contract.cross_runtime_buffer_sharing,
        contract.copy_between_owners_required,
        bytes,
        upload_report.completed,
        upload_report.asynchronous,
        upload_report.duration_ns,
        download_report.completed,
        download_report.asynchronous,
        download_report.duration_ns,
        r12_verified,
        r12_clean_after_ops,
        r12_active_ops_after,
        r12_owned_bytes_after_release,
        upload_a_bytes,
        upload_b_bytes,
        download_bytes,
        host_readback_verified,
        k,
        m,
        k,
        n,
        m,
        n,
        output_len,
        max_abs_diff,
        within_tolerance,
        backend_open_ns,
        r12_alloc_ns,
        r12_release_ns,
        compute_ns,
        sync_wait_ns,
        sync_wall_ns,
        backend_is_cuda,
        within_tolerance,
        r12_owned_bytes_after_release == 0,
        runtime_stats.inflight_operations,
        runtime_stats.current_owned_bytes,
        escape(&artifact.display().to_string()),
        artifact.exists()
    );
    Ok(ProofOutcome { json })
}

fn main() -> Result<(), Box<dyn Error>> {
    let runtime = GpuRuntime::new()?;
    let artifact = artifact_path();
    let integration = match runtime.ggml_integration() {
        Ok(integration) => integration,
        Err(error) => {
            let reason = format!("ggml integration snapshot failed: {error}");
            emit_blocked(&runtime, &reason, &artifact)?;
            std::process::exit(2);
        }
    };
    let mapping = integration.mappings.iter().find_map(|state| match state {
        GpuGgmlDeviceMappingState::Mapped(mapping) if mapping.backend == GpuBackend::Cuda => {
            Some(mapping.clone())
        }
        _ => None,
    });
    let Some(mapping) = mapping else {
        let (label, detail) = status_label(&integration.status);
        let reason = format!(
            "native ggml CUDA backend is not mapped/available: status={label} ({detail}); implementation={}",
            if integration.ggml_cuda_device_count == 0 {
                "ggml backend registry exposes no CUDA device (CPU-only native build or CUDA backend not loaded)"
            } else {
                "CUDA device identity mapping mismatch"
            }
        );
        emit_blocked(&runtime, &reason, &artifact)?;
        std::process::exit(2);
    };
    match run_proof(&runtime, &mapping, &artifact) {
        Ok(outcome) => {
            println!("{}", outcome.json);
            Ok(())
        }
        Err(error) => {
            let failed = format!(
                "{{\n  \"schema_version\": 1,\n  \"proof\": \"r12_1_native_cuda_backend\",\n  \"status\": \"failed\",\n  \"executed_on_gpu\": false,\n  \"error\": \"{}\"\n}}",
                escape(&error.to_string())
            );
            println!("{failed}");
            std::process::exit(1);
        }
    }
}
