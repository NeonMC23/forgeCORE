//! Real CUDA driver validation for the provider-neutral GPU foundation.
//!
//! These tests require `libcuda.so` and a working CUDA GPU. They are ignored
//! by default so CPU-only CI remains green; run them explicitly with
//! `cargo test -p forge-core --test gpu_foundation_cuda -- --ignored`.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ptr::slice_from_raw_parts;
use std::slice;

use forge_core::streaming::StreamingResourceKind;
use forge_core::{
    GpuBackend, GpuBindingState, GpuCapability, GpuDeviceId, GpuDeviceInfo, GpuDeviceState,
    GpuError, GpuEventState, GpuLeaseMode, GpuMemoryAccess, GpuMemoryOwnership, GpuMemoryPlacement,
    GpuResourceKind, GpuRuntime, GpuStreamKind, GpuStreamState, GpuTransferDirection,
    GpuTransferRequest,
};

fn cuda_runtime() -> (GpuRuntime, GpuDeviceId, GpuDeviceInfo) {
    let runtime = GpuRuntime::new().expect("runtime creation");
    let driver = runtime.driver_info().unwrap();
    assert!(
        driver.available,
        "CUDA driver (libcuda.so) is required for this ignored test: {:?}",
        driver
    );
    assert!(driver.version > 0, "driver version must be reported");
    let devices = runtime.devices().unwrap();
    let cuda = devices
        .into_iter()
        .find(|device| device.backend == GpuBackend::Cuda && device.available)
        .expect("at least one CUDA device must be discovered");
    let initialized = runtime.initialize_device(cuda.id).unwrap();
    (runtime, initialized.id, initialized)
}

fn pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|index| seed.wrapping_add((index as u8).wrapping_mul(31)))
        .collect()
}

struct AlignedHost {
    ptr: *mut u8,
    layout: Layout,
}

impl AlignedHost {
    fn new(size: usize, align: usize) -> Self {
        let layout = Layout::from_size_align(size, align).unwrap();
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null());
        Self { ptr, layout }
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { &*slice_from_raw_parts(self.ptr, self.layout.size()) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

impl Drop for AlignedHost {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

#[test]
#[ignore = "requires CUDA driver (libcuda.so) and a CUDA GPU"]
fn cuda_discovery_initialization_and_capabilities() {
    let runtime = GpuRuntime::new().unwrap();
    let driver = runtime.driver_info().unwrap();
    assert!(driver.available, "libcuda must be available for this test");
    assert!(driver.version > 0);
    let devices = runtime.devices().unwrap();
    assert!(devices
        .iter()
        .any(|device| device.backend == GpuBackend::Cpu));
    let discovered = devices
        .iter()
        .find(|device| device.backend == GpuBackend::Cuda)
        .expect("CUDA device discovered")
        .clone();
    assert!(discovered.available);
    assert!(discovered.healthy);
    assert!(!discovered.initialized);
    assert_eq!(discovered.state, GpuDeviceState::Discovered);
    assert!(discovered.total_bytes > 0);
    let pci = runtime
        .device_pci_bus_id(discovered.id)
        .unwrap()
        .expect("CUDA PCI bus id");
    assert!(
        pci.contains(':'),
        "PCI bus id must have domain:bus.device: {pci}"
    );
    assert_eq!(pci, pci.to_ascii_lowercase());
    assert_eq!(discovered.driver_version, driver.version);
    assert!(!discovered.name.is_empty());
    assert!(!discovered.uuid.is_empty());
    for capability in [
        GpuCapability::HostPageable,
        GpuCapability::HostPinned,
        GpuCapability::DeviceMemory,
        GpuCapability::AsyncTransfers,
        GpuCapability::DeviceToDevice,
        GpuCapability::Streams,
        GpuCapability::Events,
        GpuCapability::HostRegistration,
        GpuCapability::DeviceRegistration,
        GpuCapability::HostToHost,
    ] {
        assert!(
            discovered.capabilities.contains(capability),
            "missing capability {capability:?}"
        );
    }

    let peer = runtime
        .can_access_peer(discovered.id, discovered.id)
        .unwrap();
    let _ = peer;

    let initialized = runtime.initialize_device(discovered.id).unwrap();
    assert!(initialized.initialized);
    assert!(initialized.available);
    assert!(initialized.healthy);
    assert_eq!(initialized.state, GpuDeviceState::Available);
    assert!(initialized.free_bytes > 0);
    assert!(initialized.total_bytes >= initialized.free_bytes);
    assert!(initialized.compute_major > 0);
    let again = runtime.initialize_device(discovered.id).unwrap();
    assert!(again.initialized);
    assert_eq!(again.id, discovered.id);

    let memory = runtime.device_memory(discovered.id).unwrap();
    assert!(memory.total_bytes > 0);
    assert!(memory.free_bytes > 0);
    assert!(memory.free_bytes <= memory.total_bytes);

    let default_stream = runtime.default_stream(discovered.id).unwrap();
    assert!(default_stream.is_default());
    let info = default_stream.info().unwrap();
    assert!(info.is_default);
    assert_eq!(info.kind, GpuStreamKind::Default);
    assert_eq!(info.state, GpuStreamState::Live);
    assert_eq!(info.device, discovered.id);

    for kind in [
        GpuStreamKind::Default,
        GpuStreamKind::Compute,
        GpuStreamKind::Transfer,
    ] {
        let stream = runtime.create_stream(discovered.id, kind).unwrap();
        assert!(!stream.is_default());
        assert_eq!(stream.info().unwrap().kind, kind);
    }

    let observation = runtime.observe().unwrap();
    assert_eq!(observation.contract_version, 1);
    assert!(observation.driver_available);
    assert_eq!(observation.driver_version, driver.version);
    assert!(observation.devices.len() >= 2);
    assert!(observation
        .streams
        .iter()
        .any(|stream| stream.is_default && stream.device == discovered.id));
}

#[test]
#[ignore = "requires CUDA driver (libcuda.so) and a CUDA GPU"]
fn cuda_pinned_async_device_transfers_and_pageable_sync() {
    let (runtime, device, _) = cuda_runtime();
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .unwrap();
    let bytes = 1024 * 1024usize;
    let data = pattern(bytes, 17);

    let host_in = runtime.allocate_host_pinned(device, bytes as u64).unwrap();
    let host_out = runtime.allocate_host_pinned(device, bytes as u64).unwrap();
    let device_a = runtime.allocate_device(device, bytes as u64).unwrap();
    let device_b = runtime.allocate_device(device, bytes as u64).unwrap();
    let pinned_info = host_in.info().unwrap();
    assert_eq!(pinned_info.placement, GpuMemoryPlacement::HostPinned);
    assert_eq!(pinned_info.ownership, GpuMemoryOwnership::Owned);
    assert!(pinned_info.host_accessible);
    assert!(!pinned_info.device_accessible);
    let device_info = device_a.info().unwrap();
    assert_eq!(device_info.placement, GpuMemoryPlacement::DeviceLocal);
    assert!(!device_info.host_accessible);
    assert!(device_info.device_accessible);

    host_in.write_host(0, &data).unwrap();
    let h2d = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&host_in, 0, &device_a, 0, bytes as u64),
        )
        .unwrap();
    let initial = h2d.initial_report();
    assert_eq!(initial.direction, GpuTransferDirection::HostToDevice);
    assert!(initial.asynchronous);
    assert!(initial.pinned_host);
    assert!(!initial.completed);
    let report = h2d.wait().unwrap();
    assert!(report.completed);
    assert_eq!(report.byte_length, bytes as u64);
    assert_eq!(report.direction, GpuTransferDirection::HostToDevice);
    assert!(report.asynchronous);
    assert!(report.pinned_host);
    assert!(
        report.duration_ns > 0,
        "GPU event elapsed time should be measured"
    );
    assert!(report.bandwidth_gbps().is_some());
    let host_in_info = host_in.info().unwrap();
    assert_eq!(host_in_info.active_readers, 0);
    assert_eq!(device_a.info().unwrap().active_writers, 0);
    assert_eq!(device_a.info().unwrap().pending_operations, 0);

    let d2d = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&device_a, 0, &device_b, 0, bytes as u64),
        )
        .unwrap();
    assert_eq!(
        d2d.initial_report().direction,
        GpuTransferDirection::DeviceToDevice
    );
    assert!(d2d.initial_report().asynchronous);
    assert!(!d2d.initial_report().pinned_host);
    let d2d_report = d2d.wait().unwrap();
    assert!(d2d_report.completed);
    assert_eq!(d2d_report.direction, GpuTransferDirection::DeviceToDevice);

    let d2h = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&device_b, 0, &host_out, 0, bytes as u64),
        )
        .unwrap();
    assert_eq!(
        d2h.initial_report().direction,
        GpuTransferDirection::DeviceToHost
    );
    let d2h_report = d2h.wait().unwrap();
    assert!(d2h_report.completed);
    assert!(d2h_report.asynchronous);
    assert!(d2h_report.pinned_host);
    let mut copied = vec![0u8; bytes];
    host_out.read_host(0, &mut copied).unwrap();
    assert_eq!(copied, data);

    // Pageable host transfers are synchronous while preserving stream order.
    let page_in = runtime
        .allocate(
            device,
            GpuMemoryPlacement::HostPageable,
            bytes as u64,
            64,
            GpuMemoryAccess::ReadWrite,
        )
        .unwrap();
    page_in.write_host(0, &data).unwrap();
    let page_h2d = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&page_in, 0, &device_a, 0, bytes as u64),
        )
        .unwrap();
    let page_initial = page_h2d.initial_report();
    assert!(!page_initial.asynchronous);
    assert!(page_initial.completed);
    assert!(!page_initial.pinned_host);
    let page_h2d_report = page_h2d.wait().unwrap();
    assert!(page_h2d_report.completed);
    assert_eq!(
        page_h2d_report.direction,
        GpuTransferDirection::HostToDevice
    );
    assert!(!page_h2d_report.asynchronous);

    let page_out = runtime
        .allocate_host_pageable(device, bytes as u64)
        .unwrap();
    let page_d2h = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&device_a, 0, &page_out, 0, bytes as u64),
        )
        .unwrap();
    let page_d2h_report = page_d2h.wait().unwrap();
    assert!(page_d2h_report.completed);
    assert_eq!(
        page_d2h_report.direction,
        GpuTransferDirection::DeviceToHost
    );
    assert!(!page_d2h_report.asynchronous);
    assert!(!page_d2h_report.pinned_host);
    let mut page_copied = vec![0u8; bytes];
    page_out.read_host(0, &mut page_copied).unwrap();
    assert_eq!(page_copied, data);

    let page_other = runtime
        .allocate_host_pageable(device, bytes as u64)
        .unwrap();
    let h2h = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&page_out, 0, &page_other, 0, bytes as u64),
        )
        .unwrap();
    let h2h_report = h2h.wait().unwrap();
    assert!(h2h_report.completed);
    assert_eq!(h2h_report.direction, GpuTransferDirection::HostToHost);
    assert!(!h2h_report.asynchronous);
    let mut h2h_copied = vec![0u8; bytes];
    page_other.read_host(0, &mut h2h_copied).unwrap();
    assert_eq!(h2h_copied, data);

    let stats = runtime.stats().unwrap();
    assert!(stats.h2d_requests >= 2);
    assert!(stats.d2h_requests >= 2);
    assert!(stats.d2d_requests >= 1);
    assert!(stats.h2h_requests >= 1);
    assert!(stats.async_transfer_requests >= 3);
    assert!(stats.sync_transfer_requests >= 3);
    assert!(stats.transfer_completed >= 6);
    assert_eq!(stats.inflight_operations, 0);
    assert_eq!(stats.active_leases, 0);

    let mut handles = vec![
        host_in, host_out, device_a, device_b, page_in, page_out, page_other,
    ];
    for handle in &mut handles {
        handle.release().unwrap();
    }
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_device_bytes, 0);
    assert_eq!(stats.current_pinned_bytes, 0);
    assert_eq!(stats.current_pageable_bytes, 0);
}

#[test]
#[ignore = "requires CUDA driver (libcuda.so) and a CUDA GPU"]
fn cuda_external_registration_device_views_and_release_rules() {
    let (runtime, device, _) = cuda_runtime();
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .unwrap();
    let bytes = 64 * 1024usize;
    let align = 4096usize;
    let data = pattern(bytes, 23);

    let mut aligned_in = AlignedHost::new(bytes, align);
    aligned_in.as_mut_slice().copy_from_slice(&data);
    let mut registered = runtime
        .register_host(device, aligned_in.as_mut_slice())
        .unwrap();
    let registered_info = registered.info().unwrap();
    assert_eq!(registered_info.placement, GpuMemoryPlacement::HostPinned);
    assert_eq!(
        registered_info.ownership,
        GpuMemoryOwnership::ExternalRegistered
    );
    assert!(registered_info.registered_host);
    assert!(registered_info.host_accessible);
    assert_eq!(registered_info.byte_length, bytes as u64);
    let device_buf = runtime.allocate_device(device, bytes as u64).unwrap();
    let h2d = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(registered.buffer(), 0, &device_buf, 0, bytes as u64),
        )
        .unwrap();
    assert!(h2d.initial_report().asynchronous);
    assert!(h2d.initial_report().pinned_host);
    assert!(h2d.wait().unwrap().completed);

    let mut aligned_out = AlignedHost::new(bytes, align);
    let mut registered_out = runtime
        .register_host(device, aligned_out.as_mut_slice())
        .unwrap();
    let d2h = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&device_buf, 0, registered_out.buffer(), 0, bytes as u64),
        )
        .unwrap();
    assert!(d2h.wait().unwrap().completed);
    registered_out.release().unwrap();
    drop(registered_out);
    assert_eq!(aligned_out.as_slice(), data.as_slice());

    registered.release().unwrap();
    drop(registered);
    assert_eq!(aligned_in.as_slice(), data.as_slice());

    // Read-only external registration rejects host writes and can be a copy source.
    let mut read_only_host = AlignedHost::new(bytes, align);
    read_only_host.as_mut_slice().copy_from_slice(&data);
    let mut read_only_registration = runtime
        .register_host_read_only(device, read_only_host.as_slice())
        .unwrap();
    let read_only_info = read_only_registration.info().unwrap();
    assert_eq!(read_only_info.access, GpuMemoryAccess::ReadOnly);
    assert_eq!(
        read_only_info.ownership,
        GpuMemoryOwnership::ExternalRegistered
    );
    assert!(matches!(
        read_only_registration.write_host(0, &[1]),
        Err(GpuError::InvalidArgument(_))
    ));
    let device_copy = runtime.allocate_device(device, bytes as u64).unwrap();
    let ro_upload = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(
                read_only_registration.buffer(),
                0,
                &device_copy,
                0,
                bytes as u64,
            ),
        )
        .unwrap();
    assert!(ro_upload.wait().unwrap().completed);
    let pinned_check = runtime.allocate_host_pinned(device, bytes as u64).unwrap();
    let check = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&device_copy, 0, &pinned_check, 0, bytes as u64),
        )
        .unwrap();
    assert!(check.wait().unwrap().completed);
    let mut check_bytes = vec![0u8; bytes];
    pinned_check.read_host(0, &mut check_bytes).unwrap();
    assert_eq!(check_bytes, data);
    read_only_registration.release().unwrap();
    drop(read_only_registration);

    // Device views are opaque runtime-minted regions over a detached device allocation.
    let base_bytes = 4096usize;
    let mut base = runtime.allocate_device(device, base_bytes as u64).unwrap();
    let base_data = pattern(base_bytes, 41);
    let upload_host = runtime
        .allocate_host_pinned(device, base_bytes as u64)
        .unwrap();
    upload_host.write_host(0, &base_data).unwrap();
    let upload = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&upload_host, 0, &base, 0, base_bytes as u64),
        )
        .unwrap();
    assert!(upload.wait().unwrap().completed);

    let mut view = base
        .device_view(512, 1024, GpuMemoryAccess::ReadWrite)
        .unwrap();
    let view_info = view.info().unwrap();
    assert_eq!(view_info.placement, GpuMemoryPlacement::DeviceLocal);
    assert_eq!(view_info.ownership, GpuMemoryOwnership::ExternalRegistered);
    assert_eq!(view_info.byte_length, 1024);
    assert!(!view_info.host_accessible);
    assert!(view_info.device_accessible);
    assert_eq!(view_info.underlying_resource_id, Some(base.id()));
    assert_eq!(view_info.underlying_generation, base.generation());
    assert_eq!(base.info().unwrap().view_count, 1);

    let read_only_view = base
        .device_view(2048, 512, GpuMemoryAccess::ReadOnly)
        .unwrap();
    assert_eq!(
        read_only_view.info().unwrap().access,
        GpuMemoryAccess::ReadOnly
    );

    let view_copy = runtime.allocate_device(device, 1024).unwrap();
    let view_transfer = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&view, 0, &view_copy, 0, 1024),
        )
        .unwrap();
    assert!(view_transfer.wait().unwrap().completed);
    let pinned_view = runtime.allocate_host_pinned(device, 1024).unwrap();
    let view_down = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&view_copy, 0, &pinned_view, 0, 1024),
        )
        .unwrap();
    assert!(view_down.wait().unwrap().completed);
    let mut view_bytes = vec![0u8; 1024];
    pinned_view.read_host(0, &mut view_bytes).unwrap();
    assert_eq!(view_bytes, base_data[512..1536]);

    let offset_view_read = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&view, 128, &pinned_view, 0, 256),
        )
        .unwrap();
    assert!(offset_view_read.wait().unwrap().completed);
    let mut offset_bytes = vec![0u8; 256];
    pinned_view.read_host(0, &mut offset_bytes).unwrap();
    assert_eq!(offset_bytes, base_data[640..896]);

    let ro_copy = runtime.allocate_device(device, 512).unwrap();
    let ro_source = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&read_only_view, 0, &ro_copy, 0, 512),
        )
        .unwrap();
    assert!(ro_source.wait().unwrap().completed);
    let ro_down = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&ro_copy, 0, &pinned_view, 0, 512),
        )
        .unwrap();
    assert!(ro_down.wait().unwrap().completed);
    let mut ro_bytes = vec![0u8; 512];
    pinned_view.read_host(0, &mut ro_bytes).unwrap();
    assert_eq!(ro_bytes, base_data[2048..2560]);

    // Read-only views cannot be transfer destinations.
    assert!(matches!(
        runtime.submit_transfer(
            &stream,
            GpuTransferRequest::between(&ro_copy, 0, &read_only_view, 0, 128)
        ),
        Err(GpuError::InvalidArgument(_))
    ));
    // Views of views, out-of-bounds views and access broadening are rejected.
    assert!(matches!(
        view.device_view(0, 128, GpuMemoryAccess::ReadOnly),
        Err(GpuError::InvalidArgument(_))
    ));
    assert!(matches!(
        base.device_view(base_bytes as u64 - 16, 32, GpuMemoryAccess::ReadOnly),
        Err(GpuError::InvalidArgument(_))
    ));
    assert!(matches!(
        base.device_view(0, 0, GpuMemoryAccess::ReadOnly),
        Err(GpuError::InvalidArgument(_))
    ));
    let read_only_base = runtime
        .allocate(
            device,
            GpuMemoryPlacement::DeviceLocal,
            256,
            256,
            GpuMemoryAccess::ReadOnly,
        )
        .unwrap();
    assert!(matches!(
        read_only_base.device_view(0, 128, GpuMemoryAccess::ReadWrite),
        Err(GpuError::InvalidArgument(_))
    ));
    let read_only_base_view = read_only_base
        .device_view(0, 128, GpuMemoryAccess::ReadOnly)
        .unwrap();

    // Base release is Busy while views exist.
    assert!(matches!(base.release(), Err(GpuError::Busy(_))));
    view.release().unwrap();
    assert_eq!(base.info().unwrap().view_count, 1);
    drop(read_only_view);
    assert_eq!(base.info().unwrap().view_count, 0);
    base.release().unwrap();
    let mut handles = vec![
        device_buf,
        device_copy,
        pinned_check,
        upload_host,
        view_copy,
        pinned_view,
        ro_copy,
        read_only_base_view,
        read_only_base,
    ];
    for handle in &mut handles {
        handle.release().unwrap();
    }
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_device_bytes, 0);
    assert_eq!(stats.current_pinned_bytes, 0);
    assert_eq!(stats.current_registered_bytes, 0);
}

#[test]
#[ignore = "requires CUDA driver (libcuda.so) and a CUDA GPU"]
fn cuda_leases_bindings_busy_and_deferred_drop() {
    let (runtime, device, _) = cuda_runtime();
    let bytes = 4096usize;
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .unwrap();
    let mut buffer = runtime.allocate_device(device, bytes as u64).unwrap();
    let mut write_lease = buffer.lease_write().unwrap();
    assert_eq!(write_lease.mode(), GpuLeaseMode::ExclusiveWrite);
    assert!(matches!(buffer.lease_read(), Err(GpuError::Busy(_))));
    assert!(matches!(buffer.lease_write(), Err(GpuError::Busy(_))));
    assert!(matches!(buffer.release(), Err(GpuError::Busy(_))));
    let info = buffer.info().unwrap();
    assert_eq!(info.active_writers, 1);
    assert!(!info.release_eligible);

    let mut source_host = runtime.allocate_host_pinned(device, bytes as u64).unwrap();
    source_host.write_host(0, &pattern(bytes, 3)).unwrap();
    assert!(matches!(
        runtime.submit_transfer(
            &stream,
            GpuTransferRequest::between(&source_host, 0, &buffer, 0, bytes as u64)
        ),
        Err(GpuError::Busy(_))
    ));

    let mut binding = runtime
        .bind_streaming_resource(&buffer, StreamingResourceKind::Expert)
        .unwrap();
    assert_eq!(binding.kind(), GpuResourceKind::Expert);
    let binding_info = binding.info().unwrap();
    assert_eq!(binding_info.state, GpuBindingState::Active);
    assert_eq!(binding_info.active_leases, 0);
    assert!(matches!(binding.lease_read(), Err(GpuError::Busy(_))));
    write_lease.release().unwrap();
    assert!(matches!(
        write_lease.release(),
        Err(GpuError::AlreadyReleased(_))
    ));

    let binding_lease = binding.lease_write().unwrap();
    assert_eq!(binding.info().unwrap().active_leases, 1);
    assert!(matches!(binding.release(), Err(GpuError::Busy(_))));
    assert!(buffer.info().unwrap().active_writers >= 1);
    binding.drop_deferred().unwrap();
    let observation = runtime.observe().unwrap();
    let observed_binding = observation
        .bindings
        .iter()
        .find(|entry| entry.binding_id == binding.id())
        .expect("binding remains deferred while lease active");
    assert_eq!(observed_binding.state, GpuBindingState::Dropping);
    assert!(observed_binding.release_deferred);
    assert_eq!(observed_binding.active_leases, 1);
    drop(binding_lease);
    let observation = runtime.observe().unwrap();
    assert!(observation
        .bindings
        .iter()
        .all(|entry| entry.binding_id != binding.id()));
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.active_bindings, 0);
    assert_eq!(stats.active_leases, 0);
    buffer.release().unwrap();

    // Deferred buffer release keeps memory alive until the active lease drains.
    let mut deferred = runtime.allocate_device(device, bytes as u64).unwrap();
    let lease = deferred.lease_read().unwrap();
    debug_assert_eq!(lease.resource_id(), deferred.id());
    deferred.drop_deferred().unwrap();
    assert!(matches!(deferred.info(), Err(GpuError::AlreadyReleased(_))));
    let deferred_id = deferred.id();
    let observation = runtime.observe().unwrap();
    let observed_resource = observation
        .resources
        .iter()
        .find(|entry| entry.resource_id == deferred_id)
        .expect("deferred resource remains while lease active");
    assert!(observed_resource.release_deferred);
    assert!(observed_resource.active_readers >= 1);
    drop(lease);
    let _ = runtime.observe().unwrap();
    let observation = runtime.observe().unwrap();
    assert!(observation
        .resources
        .iter()
        .all(|entry| entry.resource_id != deferred_id));

    // Binding categories beyond dense/expert/paged-KV remain separated.
    for (kind, expected) in [
        (StreamingResourceKind::Dense, GpuResourceKind::Dense),
        (StreamingResourceKind::PagedKv, GpuResourceKind::PagedKv),
    ] {
        let bound = runtime.bind_streaming_resource(&source_host, kind).unwrap();
        assert_eq!(bound.info().unwrap().kind, expected);
        drop(bound);
    }
    source_host.release().unwrap();
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.active_bindings, 0);
    assert_eq!(stats.active_leases, 0);
}

#[test]
#[ignore = "requires CUDA driver (libcuda.so) and a CUDA GPU"]
fn cuda_streams_events_fences_and_cross_stream_ordering() {
    let (runtime, device, _) = cuda_runtime();
    let bytes = 2 * 1024 * 1024usize;
    let data = pattern(bytes, 53);
    let host_in = runtime.allocate_host_pinned(device, bytes as u64).unwrap();
    let host_out = runtime.allocate_host_pinned(device, bytes as u64).unwrap();
    let device_buf = runtime.allocate_device(device, bytes as u64).unwrap();
    host_in.write_host(0, &data).unwrap();

    let stream_a = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .unwrap();
    let stream_b = runtime
        .create_stream(device, GpuStreamKind::Compute)
        .unwrap();
    let start_fence = stream_a.record_fence().unwrap();
    assert_eq!(start_fence.device(), device);
    assert!(matches!(
        start_fence.query().unwrap(),
        GpuEventState::Pending | GpuEventState::Complete
    ));
    let h2d = runtime
        .submit_transfer(
            &stream_a,
            GpuTransferRequest::between(&host_in, 0, &device_buf, 0, bytes as u64),
        )
        .unwrap();
    let fence = stream_a.record_fence().unwrap();
    let _ = &h2d;

    // Stream B waits on stream A's fence before reading the device buffer.
    fence.wait_on_stream(&stream_b).unwrap();
    let d2h = runtime
        .submit_transfer(
            &stream_b,
            GpuTransferRequest::between(&device_buf, 0, &host_out, 0, bytes as u64),
        )
        .unwrap();
    let d2h_report = d2h.wait().unwrap();
    assert!(d2h_report.completed);
    let mut copied = vec![0u8; bytes];
    host_out.read_host(0, &mut copied).unwrap();
    assert_eq!(copied, data);
    let _ = fence.wait().unwrap();
    assert_eq!(fence.query().unwrap(), GpuEventState::Complete);
    let elapsed = fence.elapsed_ms_since(&start_fence).unwrap();
    assert!(elapsed >= 0.0);
    let fence_info = fence.info().unwrap();
    assert!(fence_info.recorded && fence_info.completed);

    let _sync = stream_a.synchronize().unwrap();
    let event = runtime.create_event(device).unwrap();
    assert_eq!(event.query().unwrap(), GpuEventState::NeverRecorded);
    event.record(&stream_a).unwrap();
    event.wait_on_stream(&stream_b).unwrap();
    let _wait_ns = event.synchronize().unwrap();
    assert_eq!(event.query().unwrap(), GpuEventState::Complete);
    let event_info = event.info().unwrap();
    assert!(event_info.recorded && event_info.completed);
    assert_eq!(event_info.device, device);
    let second = stream_a.record_event().unwrap();
    second.synchronize().unwrap();
    let elapsed_between_events = event.elapsed_ms(&second).unwrap();
    assert!(elapsed_between_events >= 0.0);
    let mut user_a = stream_a;
    let mut user_b = stream_b;
    let info = user_a.info().unwrap();
    assert_eq!(info.kind, GpuStreamKind::Transfer);
    assert_eq!(info.state, GpuStreamState::Live);
    user_a.release().unwrap();
    assert!(matches!(
        user_a.release(),
        Err(GpuError::AlreadyReleased(_))
    ));
    user_b.release().unwrap();

    // Releasing a stream with pending operations drains safely.
    let stream_pending = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .unwrap();
    let pending_transfer = runtime
        .submit_transfer(
            &stream_pending,
            GpuTransferRequest::between(&host_in, 0, &device_buf, 0, bytes as u64),
        )
        .unwrap();
    let mut stream_pending = stream_pending;
    stream_pending.release().unwrap();
    let pending_report = pending_transfer.wait().unwrap();
    assert!(pending_report.completed);

    let default_stream = runtime.default_stream(device).unwrap();
    let mut default_event = default_stream.record_event().unwrap();
    assert!(matches!(
        default_event.query().unwrap(),
        GpuEventState::Pending | GpuEventState::Complete
    ));
    default_event.synchronize().unwrap();
    assert_eq!(default_event.query().unwrap(), GpuEventState::Complete);
    default_event.destroy().unwrap();
    assert!(matches!(
        default_event.destroy(),
        Err(GpuError::AlreadyReleased(_))
    ));
    let mut default_stream_mut = default_stream;
    assert!(matches!(
        default_stream_mut.release(),
        Err(GpuError::InvalidState(_))
    ));

    drop(event);
    let mut handles = vec![host_in, host_out, device_buf];
    for handle in &mut handles {
        handle.release().unwrap();
    }
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    assert_eq!(stats.active_leases, 0);
    assert!(stats.streams_created >= stats.streams_destroyed);
}

#[test]
#[ignore = "requires CUDA driver (libcuda.so) and a CUDA GPU"]
fn cuda_cancellation_oom_churn_and_shutdown_with_pending_work() {
    let (runtime, device, _) = cuda_runtime();
    let stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .unwrap();
    let bytes = 32 * 1024 * 1024usize;
    let data = pattern(bytes, 71);
    let host_in = runtime.allocate_host_pinned(device, bytes as u64).unwrap();
    let host_out = runtime.allocate_host_pinned(device, bytes as u64).unwrap();
    let device_buf = runtime.allocate_device(device, bytes as u64).unwrap();
    host_in.write_host(0, &data).unwrap();

    let transfer = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&host_in, 0, &device_buf, 0, bytes as u64),
        )
        .unwrap();
    match transfer.cancel() {
        Ok(report) => {
            assert!(report.completed);
        }
        Err(GpuError::CancellationUnsupported(message)) => {
            assert!(!message.is_empty());
            // Cancellation is explicit and non-destructive: the operation is
            // still pending and completes normally.
            let report = transfer.wait().unwrap();
            assert!(report.completed);
        }
        Err(other) => panic!("unexpected cancel result: {other:?}"),
    }
    let report = transfer.wait().unwrap();
    assert!(report.completed);
    assert_eq!(report.byte_length, bytes as u64);
    assert_eq!(report.direction, GpuTransferDirection::HostToDevice);
    assert!(report.asynchronous);
    assert!(report.pinned_host);

    let d2h = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&device_buf, 0, &host_out, 0, bytes as u64),
        )
        .unwrap();
    assert!(d2h.wait().unwrap().completed);
    let mut copied = vec![0u8; bytes];
    host_out.read_host(0, &mut copied).unwrap();
    assert_eq!(copied, data);

    // Typed out-of-memory failure for an impossibly large device allocation.
    let huge = 1u64 << 50;
    let failure = runtime.allocate(
        device,
        GpuMemoryPlacement::DeviceLocal,
        huge,
        DEFAULT_ALIGNMENT_FOR_TEST,
        GpuMemoryAccess::ReadWrite,
    );
    assert!(
        matches!(failure, Err(GpuError::OutOfMemory(_))),
        "huge device allocation should fail typed OOM: {failure:?}"
    );
    let stats = runtime.stats().unwrap();
    assert!(stats.allocation_failures >= 1);

    // Repeated allocate / transfer / release cycles must return all counters
    // to zero without leaking device or pinned memory.
    let mut big_handles = vec![host_in, host_out, device_buf];
    for handle in &mut big_handles {
        handle.release().unwrap();
    }
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_device_bytes, 0);
    assert_eq!(stats.current_pinned_bytes, 0);
    assert_eq!(stats.current_pageable_bytes, 0);
    let baseline = runtime.stats().unwrap();
    let cycle_bytes = 64 * 1024usize;
    for iteration in 0..16u8 {
        let source = runtime
            .allocate_host_pinned(device, cycle_bytes as u64)
            .unwrap();
        let destination = runtime
            .allocate_host_pinned(device, cycle_bytes as u64)
            .unwrap();
        let device_cycle = runtime.allocate_device(device, cycle_bytes as u64).unwrap();
        let cycle_data = pattern(cycle_bytes, iteration);
        source.write_host(0, &cycle_data).unwrap();
        let up = runtime
            .submit_transfer(
                &stream,
                GpuTransferRequest::between(&source, 0, &device_cycle, 0, cycle_bytes as u64),
            )
            .unwrap();
        assert!(up.wait().unwrap().completed);
        let down = runtime
            .submit_transfer(
                &stream,
                GpuTransferRequest::between(&device_cycle, 0, &destination, 0, cycle_bytes as u64),
            )
            .unwrap();
        assert!(down.wait().unwrap().completed);
        let mut out = vec![0u8; cycle_bytes];
        destination.read_host(0, &mut out).unwrap();
        assert_eq!(out, cycle_data);
        drop(source);
        drop(destination);
        drop(device_cycle);
    }
    let stats = runtime.stats().unwrap();
    assert!(stats.allocation_successes >= baseline.allocation_successes + 3 * 16);
    assert!(stats.releases >= baseline.releases + 3 * 16);
    assert!(stats.high_water_owned_bytes >= cycle_bytes as u64);
    assert_eq!(stats.current_device_bytes, 0);
    assert_eq!(stats.current_pinned_bytes, 0);
    assert_eq!(stats.current_pageable_bytes, 0);
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.inflight_operations, 0);
    assert_eq!(stats.active_leases, 0);

    drop(stream);

    // Shutting down a runtime with pending work drains safely and invalidates
    // all outstanding handles without use-after-free.
    let runtime2 = GpuRuntime::new().unwrap();
    let devices = runtime2.devices().unwrap();
    let cuda2 = devices
        .into_iter()
        .find(|device| device.backend == GpuBackend::Cuda && device.available)
        .expect("second CUDA device");
    runtime2.initialize_device(cuda2.id).unwrap();
    let stream2 = runtime2
        .create_stream(cuda2.id, GpuStreamKind::Transfer)
        .unwrap();
    let pending_source = runtime2
        .allocate_host_pinned(cuda2.id, bytes as u64)
        .unwrap();
    let pending_dest = runtime2.allocate_device(cuda2.id, bytes as u64).unwrap();
    pending_source.write_host(0, &data).unwrap();
    let pending_transfer = runtime2
        .submit_transfer(
            &stream2,
            GpuTransferRequest::between(&pending_source, 0, &pending_dest, 0, bytes as u64),
        )
        .unwrap();
    assert!(!pending_transfer.initial_report().completed);
    runtime2.shutdown().unwrap();
    assert!(runtime2.is_shutdown());
    runtime2.shutdown().unwrap();
    assert!(matches!(pending_source.info(), Err(GpuError::Shutdown)));
    assert!(matches!(pending_dest.info(), Err(GpuError::Shutdown)));
    assert!(matches!(stream2.synchronize(), Err(GpuError::Shutdown)));
    assert!(matches!(pending_transfer.wait(), Err(GpuError::Shutdown)));
    assert!(matches!(runtime2.stats(), Err(GpuError::Shutdown)));
    drop(pending_source);
    drop(pending_dest);
    drop(stream2);
    drop(pending_transfer);
}

const DEFAULT_ALIGNMENT_FOR_TEST: u64 = 256;

#[test]
#[ignore = "requires CUDA driver (libcuda.so) and a CUDA GPU"]
fn cuda_same_stream_reuse_unordered_conflict_and_fence_handoff() {
    let (runtime, device, _) = cuda_runtime();
    let bytes = 16 * 1024 * 1024usize;
    let data = pattern(bytes, 97);
    let source = runtime.allocate_host_pinned(device, bytes as u64).unwrap();
    let destination = runtime.allocate_host_pinned(device, bytes as u64).unwrap();
    let device_buf = runtime.allocate_device(device, bytes as u64).unwrap();
    source.write_host(0, &data).unwrap();
    let stream_a = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .unwrap();
    let stream_b = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .unwrap();

    // Same-stream submissions are ordered even while the prior operation is
    // still in flight; resource reuse must not be rejected as a conflict.
    let upload = runtime
        .submit_transfer(
            &stream_a,
            GpuTransferRequest::between(&source, 0, &device_buf, 0, bytes as u64),
        )
        .unwrap();
    assert!(!upload.initial_report().completed);
    let download = runtime
        .submit_transfer(
            &stream_a,
            GpuTransferRequest::between(&device_buf, 0, &destination, 0, bytes as u64),
        )
        .unwrap();
    assert!(download.wait().unwrap().completed);
    assert!(upload.wait().unwrap().completed);
    let mut copied = vec![0u8; bytes];
    destination.read_host(0, &mut copied).unwrap();
    assert!(copied == data);

    // An unordered stream cannot read a buffer while another stream has an
    // in-flight writer; a waited fence establishes the handoff.
    let upload_again = runtime
        .submit_transfer(
            &stream_a,
            GpuTransferRequest::between(&source, 0, &device_buf, 0, bytes as u64),
        )
        .unwrap();
    let unordered = runtime.submit_transfer(
        &stream_b,
        GpuTransferRequest::between(&device_buf, 0, &destination, 0, bytes as u64),
    );
    match unordered {
        Err(GpuError::Busy(_)) => {
            let fence = stream_a.record_fence().unwrap();
            fence.wait_on_stream(&stream_b).unwrap();
            let ordered = runtime
                .submit_transfer(
                    &stream_b,
                    GpuTransferRequest::between(&device_buf, 0, &destination, 0, bytes as u64),
                )
                .unwrap();
            assert!(ordered.wait().unwrap().completed);
            assert!(upload_again.wait().unwrap().completed);
        }
        Ok(transfer) => {
            // If a very fast device completed the upload before the probe, the
            // probe legitimately succeeds; drain and still exercise fence handoff.
            assert!(transfer.wait().unwrap().completed);
            assert!(upload_again.wait().unwrap().completed);
            let upload_third = runtime
                .submit_transfer(
                    &stream_a,
                    GpuTransferRequest::between(&source, 0, &device_buf, 0, bytes as u64),
                )
                .unwrap();
            let fence = stream_a.record_fence().unwrap();
            fence.wait_on_stream(&stream_b).unwrap();
            let ordered = runtime
                .submit_transfer(
                    &stream_b,
                    GpuTransferRequest::between(&device_buf, 0, &destination, 0, bytes as u64),
                )
                .unwrap();
            assert!(ordered.wait().unwrap().completed);
            assert!(upload_third.wait().unwrap().completed);
        }
        Err(other) => panic!("unexpected cross-stream conflict result: {other:?}"),
    }
    let mut final_copy = vec![0u8; bytes];
    destination.read_host(0, &mut final_copy).unwrap();
    assert!(final_copy == data);
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.inflight_operations, 0);
    assert_eq!(stats.active_leases, 0);
}
