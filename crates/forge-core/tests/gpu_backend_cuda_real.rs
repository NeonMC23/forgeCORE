//! Real native ggml CUDA backend execution proof (R12.1).
//!
//! Requires a CUDA-enabled native build (`FORGE_LLAMA_BUILD_DIR=build-cuda`)
//! with matching CUDA runtime libraries (`libcudart`/`libcublas`/
//! `libcublasLt`), the CUDA toolkit at build time, a working NVIDIA driver and
//! a physical CUDA GPU. Ignored by default so CPU-only CI remains green.
//!
//! Run explicitly:
//!   FORGE_LLAMA_DIR=... FORGE_LLAMA_BUILD_DIR=build-cuda \
//!     cargo test -p forge-core --test gpu_backend_cuda_real --locked -- \
//!     --ignored --nocapture --test-threads=1

use std::time::Instant;

use forge_core::{
    matmul, DType, DeviceType, GpuBackend, GpuError, GpuGgmlDeviceMappingState,
    GpuGgmlIntegrationStatus, GpuRuntime, GpuStreamKind, GpuTransferDirection, GpuTransferRequest,
    Tensor,
};

fn pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|index| seed.wrapping_add((index as u8).wrapping_mul(31)))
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

#[test]
#[ignore = "requires CUDA-enabled native build (ggml CUDA backend + toolkit runtime) and a CUDA GPU"]
fn native_cuda_ggml_backend_execution_proof() {
    let runtime = GpuRuntime::new().expect("R12.0 GPU runtime");
    let driver = runtime.driver_info().unwrap();
    assert!(driver.available, "CUDA driver (libcuda.so) is required");
    let integration = runtime
        .ggml_integration()
        .expect("backend integration snapshot");
    assert!(
        matches!(
            integration.status,
            GpuGgmlIntegrationStatus::NativeCudaAvailable { .. }
        ),
        "native ggml CUDA backend is not available: {:?} (runtime_cuda={}, ggml_cuda={})",
        integration.status,
        integration.runtime_cuda_device_count,
        integration.ggml_cuda_device_count
    );
    let mapping = integration
        .mappings
        .iter()
        .find_map(|state| match state {
            GpuGgmlDeviceMappingState::Mapped(mapping) if mapping.backend == GpuBackend::Cuda => {
                Some(mapping.clone())
            }
            _ => None,
        })
        .expect("mapped CUDA device");
    assert_eq!(
        mapping.ggml_backend_name.to_ascii_uppercase(),
        "CUDA",
        "mapped device must come from the ggml CUDA backend"
    );
    assert!(mapping.pci_bus_id.is_some());
    assert!(mapping.ggml_memory_total > 0);
    let contract = integration.resource_contract;
    assert!(!contract.external_device_pointer_import);
    assert!(!contract.shared_stream);
    assert!(!contract.shared_event_or_fence);
    assert!(contract.copy_between_owners_required);

    let initialized = runtime
        .initialize_device(mapping.gpu_device)
        .expect("initialize R12.0 CUDA device");
    assert!(initialized.initialized);
    assert_eq!(initialized.backend, GpuBackend::Cuda);

    // 1. R12.0 runtime data path on the same physical device.
    let stream = runtime
        .create_stream(mapping.gpu_device, GpuStreamKind::Transfer)
        .expect("R12 stream");
    let bytes = 64 * 1024usize;
    let data = pattern(bytes, 29);
    let mut host_in = runtime
        .allocate_host_pinned(mapping.gpu_device, bytes as u64)
        .expect("R12 pinned input");
    let mut host_out = runtime
        .allocate_host_pinned(mapping.gpu_device, bytes as u64)
        .expect("R12 pinned output");
    let mut device_buf = runtime
        .allocate_device(mapping.gpu_device, bytes as u64)
        .expect("R12 device buffer");
    host_in.write_host(0, &data).unwrap();
    let upload = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&host_in, 0, &device_buf, 0, bytes as u64),
        )
        .expect("R12 H2D submit");
    assert_eq!(
        upload.initial_report().direction,
        GpuTransferDirection::HostToDevice
    );
    let upload_report = upload.wait().expect("R12 H2D wait");
    assert!(upload_report.completed);
    assert!(upload_report.asynchronous);
    assert!(upload_report.pinned_host);
    let download = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&device_buf, 0, &host_out, 0, bytes as u64),
        )
        .expect("R12 D2H submit");
    let download_report = download.wait().expect("R12 D2H wait");
    assert!(download_report.completed);
    assert_eq!(
        download_report.direction,
        GpuTransferDirection::DeviceToHost
    );
    let mut copied = vec![0u8; bytes];
    host_out.read_host(0, &mut copied).unwrap();
    assert_eq!(copied, data, "R12.0 device roundtrip must preserve bytes");
    assert_eq!(host_in.info().unwrap().pending_operations, 0);
    assert_eq!(device_buf.info().unwrap().active_readers, 0);
    assert_eq!(device_buf.info().unwrap().active_writers, 0);
    for buffer in [&mut host_in, &mut host_out, &mut device_buf] {
        buffer.release().expect("R12 buffer release");
    }
    drop(stream);
    assert_eq!(runtime.stats().unwrap().current_owned_bytes, 0);

    // 2. Native ggml CUDA backend compute proof with CPU reference.
    let session = runtime
        .open_ggml_backend(mapping.gpu_device)
        .expect("open mapped ggml CUDA backend");
    assert_eq!(session.mapping().gpu_device, mapping.gpu_device);
    assert_eq!(session.backend_device_type(), mapping.ggml_device_type);
    assert!(
        matches!(
            session.backend_device_type(),
            DeviceType::Gpu | DeviceType::Igpu
        ),
        "expected GPU backend, got {:?}",
        session.backend_device_type()
    );
    assert!(
        session
            .backend_name()
            .to_ascii_uppercase()
            .starts_with("CUDA"),
        "expected CUDA backend name, got {}",
        session.backend_name()
    );
    let buffer_type_name = session.backend().default_buffer_type().name();
    assert!(
        buffer_type_name.to_ascii_uppercase().starts_with("CUDA"),
        "expected CUDA buffer type, got {buffer_type_name}"
    );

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
    let mut host_a = runtime
        .allocate_host_pinned(mapping.gpu_device, a_bytes.len() as u64)
        .expect("R12 pinned A");
    let mut host_b = runtime
        .allocate_host_pinned(mapping.gpu_device, b_bytes.len() as u64)
        .expect("R12 pinned B");
    let mut host_c = runtime
        .allocate_host_pinned(mapping.gpu_device, (m * n * 4) as u64)
        .expect("R12 pinned C");
    host_a.write_host(0, &a_bytes).unwrap();
    host_b.write_host(0, &b_bytes).unwrap();
    let ta = Tensor::empty(session.backend(), DType::F32, &[k, m]).expect("ggml CUDA tensor A");
    let tb = Tensor::empty(session.backend(), DType::F32, &[k, n]).expect("ggml CUDA tensor B");
    let start = Instant::now();
    assert_eq!(
        session
            .upload_tensor_from_host_buffer(&ta, &host_a, 0)
            .expect("bridge upload A"),
        a_bytes.len() as u64
    );
    assert_eq!(
        session
            .upload_tensor_from_host_buffer(&tb, &host_b, 0)
            .expect("bridge upload B"),
        b_bytes.len() as u64
    );
    let product = matmul(&ta, &tb).expect("ggml CUDA matmul");
    assert_eq!(
        session
            .download_tensor_to_host_buffer(&product, &host_c, 0)
            .expect("bridge download C"),
        (m * n * 4) as u64
    );
    let compute_ns = start.elapsed().as_nanos() as u64;
    let sync = session.synchronize().expect("ggml CUDA synchronize");
    let mut c_bytes = vec![0u8; m * n * 4];
    host_c.read_host(0, &mut c_bytes).unwrap();
    let got: Vec<f32> = c_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_ne_bytes(*chunk))
        .collect();
    assert_eq!(product.shape(), &[m, n]);
    assert_eq!(got.len(), expected.len());
    let max_abs_diff = got
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_abs_diff <= 1e-4,
        "native CUDA matmul differs from CPU reference: max_abs_diff={max_abs_diff}"
    );
    drop((ta, tb, product));
    for iteration in 0..3 {
        let repeat_a = Tensor::empty(session.backend(), DType::F32, &[k, m]).unwrap();
        let repeat_b = Tensor::empty(session.backend(), DType::F32, &[k, n]).unwrap();
        session
            .upload_tensor_from_host_buffer(&repeat_a, &host_a, 0)
            .unwrap();
        session
            .upload_tensor_from_host_buffer(&repeat_b, &host_b, 0)
            .unwrap();
        let repeat_product = matmul(&repeat_a, &repeat_b).expect("repeat CUDA matmul");
        session
            .download_tensor_to_host_buffer(&repeat_product, &host_c, 0)
            .unwrap();
        let _ = session.synchronize().unwrap();
        let mut repeat_bytes = vec![0u8; m * n * 4];
        host_c.read_host(0, &mut repeat_bytes).unwrap();
        let repeat_got: Vec<f32> = repeat_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_ne_bytes(*chunk))
            .collect();
        let repeat_diff = repeat_got
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            repeat_diff <= 1e-4,
            "repeat {iteration} CUDA matmul differs: {repeat_diff}"
        );
        drop((repeat_a, repeat_b, repeat_product));
    }
    host_a.release().unwrap();
    host_b.release().unwrap();
    host_c.release().unwrap();
    drop(session);
    assert_eq!(runtime.stats().unwrap().current_owned_bytes, 0);
    let second_session = runtime.open_ggml_backend(mapping.gpu_device).unwrap();
    let _ = second_session.synchronize().unwrap();
    drop(second_session);
    runtime.shutdown().unwrap();
    assert!(runtime.is_shutdown());
    assert!(matches!(runtime.stats(), Err(GpuError::Shutdown)));
    println!(
        "native CUDA proof OK: gpu={} pci={:?} backend={} buffer_type={} mapping={:?} shape=[{},{}]x[{},{}] max_abs_diff={} compute_ns={} sync_wait_ns={}",
        initialized.name,
        mapping.pci_bus_id,
        session_backend_label(&mapping.ggml_device_name),
        buffer_type_name,
        mapping.matched_by,
        k,
        m,
        k,
        n,
        max_abs_diff,
        compute_ns,
        sync.wait_ns
    );
}

fn session_backend_label(mapping_name: &str) -> &str {
    mapping_name
}
