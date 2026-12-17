//! CPU-safe integration tests for the R12.1 R12.0 GPU runtime ↔ ggml backend
//! boundary. Real CUDA backend execution is covered by the ignored
//! `gpu_backend_cuda_real` test and `cuda_backend_proof` example; this suite
//! verifies truthful mapping, explicit non-import limits, CPU ggml backend
//! session lifecycle and shutdown behavior on every CPU-only CI runner.

use forge_core::{
    add, DType, DeviceType, GpuBackend, GpuDeviceId, GpuError, GpuGgmlContextModel,
    GpuGgmlDeviceMappingState, GpuGgmlIdentityMatch, GpuGgmlIntegrationStatus, GpuRuntime, Tensor,
};

fn cpu_device(runtime: &GpuRuntime) -> GpuDeviceId {
    runtime
        .devices()
        .unwrap()
        .into_iter()
        .find(|device| device.backend == GpuBackend::Cpu)
        .expect("CPU virtual device")
        .id
}

#[test]
fn integration_maps_cpu_and_reports_explicit_resource_limits() {
    let runtime = GpuRuntime::new().unwrap();
    let runtime_devices = runtime.devices().unwrap();
    let integration = runtime.ggml_integration().unwrap();
    assert_eq!(integration.mappings.len(), runtime_devices.len());
    assert_eq!(
        integration.runtime_cuda_device_count,
        runtime_devices
            .iter()
            .filter(|d| d.backend == GpuBackend::Cuda)
            .count()
    );
    assert!(integration.ggml_device_count >= 1);
    assert!(integration
        .ggml_backend_names
        .iter()
        .any(|name| !name.is_empty()));

    let cpu = runtime_devices
        .iter()
        .find(|device| device.backend == GpuBackend::Cpu)
        .unwrap();
    assert_eq!(runtime.device_pci_bus_id(cpu.id).unwrap(), None);
    let cpu_mapping = integration
        .mappings
        .iter()
        .find(|state| state.gpu_device() == cpu.id)
        .unwrap();
    match cpu_mapping {
        GpuGgmlDeviceMappingState::Mapped(mapping) => {
            assert_eq!(mapping.backend, GpuBackend::Cpu);
            assert_eq!(mapping.gpu_device, cpu.id);
            assert_eq!(mapping.matched_by, GpuGgmlIdentityMatch::CpuHost);
            assert_eq!(mapping.ggml_device_type, DeviceType::Cpu);
            assert_eq!(mapping.context_model, GpuGgmlContextModel::CpuHostMemory);
            assert!(
                mapping.ggml_backend_name.is_empty()
                    || mapping.ggml_backend_name.eq_ignore_ascii_case("CPU")
            );
        }
        GpuGgmlDeviceMappingState::Unmapped { reason, .. } => {
            panic!("CPU virtual device must map to the CPU ggml backend: {reason}")
        }
    }

    let contract = integration.resource_contract;
    assert!(contract.forgecore_owned_device_buffers);
    assert!(contract.ggml_owned_device_buffers);
    assert!(contract.forgecore_external_host_registration);
    assert!(!contract.external_device_pointer_import);
    assert!(!contract.external_host_pointer_import);
    assert!(!contract.shared_stream);
    assert!(!contract.shared_event_or_fence);
    assert!(!contract.cross_runtime_buffer_sharing);
    assert!(contract.copy_between_owners_required);

    if integration.runtime_cuda_device_count > 0 {
        for runtime_device in runtime_devices
            .iter()
            .filter(|device| device.backend == GpuBackend::Cuda)
        {
            let pci = runtime.device_pci_bus_id(runtime_device.id).unwrap();
            assert!(pci.is_none() || pci.as_deref().is_some_and(|value| value.contains(':')));
            let mapping = integration
                .mappings
                .iter()
                .find(|state| state.gpu_device() == runtime_device.id)
                .unwrap();
            match (&integration.status, mapping) {
                (
                    GpuGgmlIntegrationStatus::NativeCudaAvailable { mapped_devices },
                    GpuGgmlDeviceMappingState::Mapped(mapping),
                ) => {
                    assert!(*mapped_devices >= 1);
                    assert_eq!(mapping.backend, GpuBackend::Cuda);
                    assert!(mapping.ggml_backend_name.eq_ignore_ascii_case("CUDA"));
                    assert_eq!(
                        mapping.context_model,
                        GpuGgmlContextModel::CudaPrimaryContextPerDevice
                    );
                    assert!(matches!(
                        mapping.matched_by,
                        GpuGgmlIdentityMatch::PciBusId | GpuGgmlIdentityMatch::OrdinalNameFallback
                    ));
                }
                (
                    status,
                    GpuGgmlDeviceMappingState::Unmapped {
                        pci_bus_id, reason, ..
                    },
                ) => {
                    assert!(!reason.is_empty());
                    assert_eq!(pci_bus_id.is_some(), pci.is_some());
                    if let Some(value) = pci_bus_id {
                        assert!(value.contains(':'));
                        assert_eq!(value, &value.to_ascii_lowercase());
                    }
                    assert!(matches!(
                        status,
                        GpuGgmlIntegrationStatus::DriverRuntimeOnly { .. }
                            | GpuGgmlIntegrationStatus::DeviceMappingMismatch { .. }
                            | GpuGgmlIntegrationStatus::NoCudaDeviceAvailable { .. }
                    ));
                    if matches!(status, GpuGgmlIntegrationStatus::DriverRuntimeOnly { .. }) {
                        assert!(reason.contains("no CUDA GPU device"));
                    }
                    if let GpuGgmlIntegrationStatus::DeviceMappingMismatch {
                        reason: status_reason,
                    } = status
                    {
                        assert!(!status_reason.is_empty());
                    }
                    let error = runtime.open_ggml_backend(runtime_device.id).unwrap_err();
                    assert!(matches!(error, GpuError::Unsupported(message) if !message.is_empty()));
                }
                (status, mapping) => {
                    panic!("inconsistent integration status {status:?} mapping {mapping:?}")
                }
            }
        }
        assert!(!matches!(
            integration.status,
            GpuGgmlIntegrationStatus::NativeCudaAvailable { .. }
        ) || integration
            .mappings
            .iter()
            .any(|state| matches!(state, GpuGgmlDeviceMappingState::Mapped(m) if m.backend == GpuBackend::Cuda)));
    } else {
        assert!(matches!(
            integration.status,
            GpuGgmlIntegrationStatus::NoCudaDeviceAvailable { .. }
        ));
        assert!(!contract.ggml_host_buffer_type_available);
    }

    if integration.ggml_cuda_device_count > 0 {
        assert!(
            !matches!(
                integration.status,
                GpuGgmlIntegrationStatus::NoCudaDeviceAvailable { .. }
            ) || integration.runtime_cuda_device_count == 0
        );
    }
}

#[test]
fn mapped_cpu_ggml_session_runs_and_synchronizes() {
    let runtime = GpuRuntime::new().unwrap();
    let cpu = cpu_device(&runtime);
    let integration = runtime.ggml_integration().unwrap();
    let mapping = match integration
        .mappings
        .iter()
        .find(|state| state.gpu_device() == cpu)
        .unwrap()
    {
        GpuGgmlDeviceMappingState::Mapped(mapping) => mapping.clone(),
        GpuGgmlDeviceMappingState::Unmapped { reason, .. } => {
            panic!("CPU mapping missing: {reason}")
        }
    };
    let session = runtime.open_ggml_backend(cpu).unwrap();
    assert_eq!(session.mapping(), &mapping);
    assert_eq!(session.backend_device_type(), DeviceType::Cpu);
    assert!(!session.backend_name().is_empty());
    assert_eq!(session.backend().device_type(), DeviceType::Cpu);
    assert!(!session.resource_contract().external_device_pointer_import);

    let data_a = [1.0f32, -2.0, 3.5, 8.0];
    let data_b = [0.5f32, 4.0, -1.5, 2.0];
    let expected: Vec<f32> = data_a
        .iter()
        .zip(data_b.iter())
        .map(|(a, b)| a + b)
        .collect();
    let bytes_a: Vec<u8> = data_a
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    let bytes_b: Vec<u8> = data_b
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    let mut host_a = runtime.allocate_host_pageable(cpu, 16).unwrap();
    let mut host_b = runtime.allocate_host_pageable(cpu, 16).unwrap();
    let mut host_out = runtime.allocate_host_pageable(cpu, 16).unwrap();
    host_a.write_host(0, &bytes_a).unwrap();
    host_b.write_host(0, &bytes_b).unwrap();
    let a = Tensor::empty(session.backend(), DType::F32, &[4]).unwrap();
    let b = Tensor::empty(session.backend(), DType::F32, &[4]).unwrap();
    assert_eq!(
        session
            .upload_tensor_from_host_buffer(&a, &host_a, 0)
            .unwrap(),
        16
    );
    assert_eq!(
        session
            .upload_tensor_from_host_buffer(&b, &host_b, 0)
            .unwrap(),
        16
    );
    let sum = add(&a, &b).unwrap();
    assert_eq!(
        session
            .download_tensor_to_host_buffer(&sum, &host_out, 0)
            .unwrap(),
        16
    );
    let mut output_bytes = [0u8; 16];
    host_out.read_host(0, &mut output_bytes).unwrap();
    let got: Vec<f32> = output_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_ne_bytes(*chunk))
        .collect();
    assert_eq!(got, expected);
    let synchronization = session.synchronize().unwrap();
    let _ = synchronization.wait_ns;
    assert_eq!(sum.to_vec_f32().unwrap(), expected);
    drop((a, b, sum));
    host_a.release().unwrap();
    host_b.release().unwrap();
    host_out.release().unwrap();
    drop(session);

    // Repeated sessions and shutdown ordering remain deterministic.
    for _ in 0..4 {
        let session = runtime.open_ggml_backend(cpu).unwrap();
        let _ = session.synchronize().unwrap();
    }
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);

    let runtime2 = GpuRuntime::new().unwrap();
    let cpu2 = cpu_device(&runtime2);
    let session = runtime2.open_ggml_backend(cpu2).unwrap();
    runtime2.shutdown().unwrap();
    assert!(matches!(session.synchronize(), Err(GpuError::Shutdown)));
    drop(session);
}

#[test]
fn unknown_device_and_shutdown_paths_are_typed() {
    let runtime = GpuRuntime::new().unwrap();
    let error = runtime
        .open_ggml_backend(GpuDeviceId::new(999))
        .unwrap_err();
    assert!(matches!(error, GpuError::InvalidArgument(_)));

    let runtime2 = GpuRuntime::new().unwrap();
    let cpu2 = cpu_device(&runtime2);
    runtime2.shutdown().unwrap();
    assert!(matches!(
        runtime2.ggml_integration(),
        Err(GpuError::Shutdown)
    ));
    assert!(matches!(
        runtime2.open_ggml_backend(cpu2),
        Err(GpuError::Shutdown)
    ));
}
