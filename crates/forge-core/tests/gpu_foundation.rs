use std::time::Duration;

use forge_core::streaming::StreamingResourceKind;
use forge_core::{
    GpuBackend, GpuBindingState, GpuCancellableSubmission, GpuCancellationOutcome,
    GpuCancellationRequest, GpuCapability, GpuDeviceId, GpuDeviceKind, GpuError, GpuEventState,
    GpuLeaseMode, GpuMemoryAccess, GpuMemoryOwnership, GpuMemoryPlacement, GpuResourceKind,
    GpuRuntime, GpuStreamKind, GpuStreamState, GpuTransferEndpoint, GpuTransferRequest,
    GPU_RUNTIME_CONTRACT_VERSION,
};

fn cpu_runtime() -> (GpuRuntime, GpuDeviceId) {
    let runtime = GpuRuntime::new().expect("CPU virtual device runtime creation must work");
    let devices = runtime.devices().expect("device enumeration");
    let cpu = devices
        .iter()
        .find(|device| device.backend == GpuBackend::Cpu)
        .expect("runtime must expose a CPU host device");
    assert_eq!(cpu.kind, GpuDeviceKind::Cpu);
    (runtime, cpu.id)
}

fn pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|index| seed.wrapping_add((index as u8).wrapping_mul(31)))
        .collect()
}

#[test]
fn cpu_runtime_discovers_host_device_and_default_stream() {
    assert_eq!(GpuRuntime::contract_version(), GPU_RUNTIME_CONTRACT_VERSION);
    let runtime = GpuRuntime::new().unwrap();
    let devices = runtime.devices().unwrap();
    let cpu = devices
        .iter()
        .find(|device| device.backend == GpuBackend::Cpu)
        .expect("CPU device");
    assert_eq!(cpu.id, GpuDeviceId::new(cpu.id.index()));
    assert!(cpu.initialized);
    assert!(cpu.available);
    assert!(cpu.healthy);
    assert!(cpu.total_bytes > 0);
    assert!(cpu.free_bytes > 0);
    assert!(cpu.capabilities.contains(GpuCapability::HostPageable));
    assert!(cpu.capabilities.contains(GpuCapability::HostToHost));
    assert!(!cpu.capabilities.contains(GpuCapability::HostPinned));
    assert!(!cpu.capabilities.contains(GpuCapability::DeviceMemory));
    assert!(!cpu.capabilities.contains(GpuCapability::Streams));
    assert_eq!(cpu.backend_name, "cpu");
    assert!(!cpu.name.is_empty());

    assert_eq!(runtime.device_pci_bus_id(cpu.id).unwrap(), None);
    let driver = runtime.driver_info().unwrap();
    if driver.available {
        assert!(driver.version > 0);
    } else {
        assert_eq!(driver.version, 0);
    }

    let memory = runtime.device_memory(cpu.id).unwrap();
    assert!(memory.total_bytes > 0);
    assert!(memory.free_bytes > 0);
    assert!(memory.free_bytes <= memory.total_bytes);

    let initialized = runtime.initialize_device(cpu.id).unwrap();
    assert!(initialized.initialized);
    assert!(initialized.available);

    let stream = runtime.default_stream(cpu.id).unwrap();
    assert!(stream.is_default());
    assert_eq!(stream.kind(), GpuStreamKind::Default);
    assert_eq!(stream.device(), cpu.id);
    let info = stream.info().unwrap();
    assert_eq!(info.device, cpu.id);
    assert!(info.is_default);
    assert_eq!(info.kind, GpuStreamKind::Default);
    assert_eq!(info.state, GpuStreamState::Live);
    assert_eq!(info.pending_operations, 0);
    assert_eq!(stream.synchronize().unwrap().completed_operations, 0);

    let mut user = runtime
        .create_stream(cpu.id, GpuStreamKind::Compute)
        .unwrap();
    assert!(!user.is_default());
    assert_eq!(user.info().unwrap().kind, GpuStreamKind::Compute);
    user.release().unwrap();
    assert!(matches!(user.release(), Err(GpuError::AlreadyReleased(_))));

    let mut default_stream = stream;
    assert!(matches!(
        default_stream.release(),
        Err(GpuError::InvalidState(_))
    ));

    let observation = runtime.observe().unwrap();
    assert_eq!(observation.contract_version, GPU_RUNTIME_CONTRACT_VERSION);
    assert_eq!(observation.devices.len(), devices.len());
    assert!(observation
        .streams
        .iter()
        .any(|stream_info| stream_info.is_default && stream_info.device == cpu.id));
    assert!(observation
        .streams
        .iter()
        .all(|stream_info| !(stream_info.kind == GpuStreamKind::Compute
            && stream_info.device == cpu.id)));
}

#[test]
fn cpu_pageable_alloc_host_io_and_h2h_transfer() {
    let (runtime, cpu) = cpu_runtime();
    let bytes = 4096usize;
    let source = runtime
        .allocate(
            cpu,
            GpuMemoryPlacement::HostPageable,
            bytes as u64,
            64,
            GpuMemoryAccess::ReadWrite,
        )
        .unwrap();
    let destination = runtime
        .allocate(
            cpu,
            GpuMemoryPlacement::HostPageable,
            bytes as u64,
            64,
            GpuMemoryAccess::ReadWrite,
        )
        .unwrap();
    let info = source.info().unwrap();
    assert_eq!(info.placement, GpuMemoryPlacement::HostPageable);
    assert_eq!(info.ownership, GpuMemoryOwnership::Owned);
    assert_eq!(info.device, cpu);
    assert_eq!(info.byte_length, bytes as u64);
    assert_eq!(info.alignment, 64);
    assert!(info.host_accessible);
    assert!(!info.device_accessible);
    assert!(!info.registered_host);
    assert!(info.release_eligible);
    assert_eq!(info.active_readers, 0);
    assert_eq!(info.active_writers, 0);
    assert_eq!(info.pending_operations, 0);

    let source_bytes = pattern(bytes, 7);
    let mut readback = vec![0u8; bytes];
    destination.write_host(0, &source_bytes).unwrap();
    destination.read_host(0, &mut readback).unwrap();
    assert_eq!(readback, source_bytes);
    let tail = source_bytes[(bytes - 8)..].to_vec();
    destination.write_host((bytes - 8) as u64, &tail).unwrap();
    let mut read_tail = [0u8; 8];
    destination
        .read_host((bytes - 8) as u64, &mut read_tail)
        .unwrap();
    assert_eq!(read_tail, tail.as_slice());

    assert!(matches!(
        destination.write_host(bytes as u64, &[1]),
        Err(GpuError::InvalidArgument(_))
    ));
    assert!(matches!(
        destination.read_host(bytes as u64, &mut [0u8; 1]),
        Err(GpuError::InvalidArgument(_))
    ));
    assert!(matches!(
        destination.write_host(0, &[]),
        Err(GpuError::InvalidArgument(_))
    ));

    let read_only = runtime
        .allocate(
            cpu,
            GpuMemoryPlacement::HostPageable,
            32,
            64,
            GpuMemoryAccess::ReadOnly,
        )
        .unwrap();
    assert!(matches!(
        read_only.write_host(0, &[1]),
        Err(GpuError::InvalidArgument(_))
    ));

    let stream = runtime.default_stream(cpu).unwrap();
    let request = GpuTransferRequest::between(&destination, 0, &source, 0, bytes as u64);
    let transfer = runtime.submit_transfer(&stream, request).unwrap();
    let initial = transfer.initial_report().clone();
    assert_eq!(
        initial.direction,
        forge_core::GpuTransferDirection::HostToHost
    );
    assert!(!initial.asynchronous);
    assert!(initial.completed);
    assert_eq!(initial.byte_length, bytes as u64);
    assert_eq!(initial.source_resource_id, destination.id());
    assert_eq!(initial.destination_resource_id, source.id());
    assert_eq!(
        transfer.direction(),
        forge_core::GpuTransferDirection::HostToHost
    );
    assert!(transfer.operation_id() > 0);

    let queried = transfer
        .query()
        .unwrap()
        .expect("synchronous transfer complete");
    assert_eq!(queried.operation_id, transfer.operation_id());
    assert!(queried.completed);
    let waited = transfer.wait().unwrap();
    assert!(waited.completed);
    let cancelled = transfer.cancel().unwrap();
    assert!(cancelled.completed);
    assert_eq!(source.id(), initial.destination_resource_id);

    let mut copied = vec![0u8; bytes];
    source.read_host(0, &mut copied).unwrap();
    assert_eq!(copied, source_bytes);

    assert!(matches!(
        runtime.submit_transfer(
            &stream,
            GpuTransferRequest::between(&source, 0, &source, 0, 8)
        ),
        Err(GpuError::InvalidArgument(_))
    ));
    assert!(matches!(
        runtime.submit_transfer(
            &stream,
            GpuTransferRequest::between(&source, 0, &destination, 0, 0)
        ),
        Err(GpuError::InvalidArgument(_))
    ));
    assert!(matches!(
        runtime.submit_transfer(
            &stream,
            GpuTransferRequest::between(&source, 0, &destination, (bytes - 4) as u64, 8)
        ),
        Err(GpuError::InvalidArgument(_))
    ));

    let stats = runtime.stats().unwrap();
    assert!(stats.h2h_requests >= 1);
    assert!(stats.h2h_bytes >= bytes as u64);
    assert!(stats.transfer_completed >= 1);
    assert!(stats.sync_transfer_requests >= 1);
    assert!(stats.host_write_bytes >= bytes as u64);
    assert!(stats.host_read_bytes >= bytes as u64);
    assert_eq!(stats.inflight_operations, 0);

    let mut source = source;
    let mut destination = destination;
    let mut read_only = read_only;
    source.release().unwrap();
    destination.release().unwrap();
    read_only.release().unwrap();
    assert!(matches!(
        source.release(),
        Err(GpuError::AlreadyReleased(_))
    ));
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);
    assert_eq!(stats.current_pageable_bytes, 0);
    assert!(stats.releases >= 3);
    assert_eq!(runtime.observe().unwrap().resources.len(), 0);
}

#[test]
fn cpu_leases_bindings_observations_and_deferred_drop() {
    let (runtime, cpu) = cpu_runtime();
    let mut buffer = runtime.allocate_host_pageable(cpu, 1024).unwrap();

    let mut lease = buffer.lease_read().unwrap();
    assert_eq!(lease.mode(), GpuLeaseMode::SharedRead);
    assert_eq!(lease.resource_id(), buffer.id());
    let shared = buffer.lease_read().unwrap();
    assert!(matches!(buffer.lease_write(), Err(GpuError::Busy(_))));
    assert!(matches!(buffer.release(), Err(GpuError::Busy(_))));
    let info = buffer.info().unwrap();
    assert_eq!(info.active_readers, 2);
    assert!(!info.release_eligible);
    drop(shared);
    lease.release().unwrap();
    assert!(matches!(lease.release(), Err(GpuError::AlreadyReleased(_))));
    let info = buffer.info().unwrap();
    assert_eq!(info.active_readers, 0);
    assert!(info.release_eligible);

    let mut write_lease = buffer.lease_write().unwrap();
    assert_eq!(write_lease.mode(), GpuLeaseMode::ExclusiveWrite);
    assert_eq!(buffer.info().unwrap().active_writers, 1);
    assert!(matches!(buffer.lease_read(), Err(GpuError::Busy(_))));
    write_lease.release().unwrap();

    let mut binding = runtime
        .bind_streaming_resource(&buffer, StreamingResourceKind::Dense)
        .unwrap();
    assert_eq!(binding.kind(), GpuResourceKind::Dense);
    assert_eq!(binding.resource_id(), buffer.id());
    assert_eq!(binding.device(), cpu);
    let binding_info = binding.info().unwrap();
    assert_eq!(binding_info.state, GpuBindingState::Active);
    assert_eq!(binding_info.active_leases, 0);
    assert!(!binding_info.release_deferred);
    let binding_lease = binding.lease_read().unwrap();
    assert_eq!(binding.info().unwrap().active_leases, 1);
    assert!(matches!(binding.lease_write(), Err(GpuError::Busy(_))));
    assert!(matches!(binding.release(), Err(GpuError::Busy(_))));
    assert!(matches!(buffer.release(), Err(GpuError::Busy(_))));
    binding.drop_deferred().unwrap();
    assert!(matches!(
        binding.release(),
        Err(GpuError::AlreadyReleased(_))
    ));
    let observation = runtime.observe().unwrap();
    let observed = observation
        .bindings
        .iter()
        .find(|entry| entry.binding_id == binding.id())
        .expect("binding remains deferred while lease active");
    assert_eq!(observed.state, GpuBindingState::Dropping);
    assert!(observed.release_deferred);
    assert_eq!(observed.active_leases, 1);
    drop(binding_lease);
    let observation = runtime.observe().unwrap();
    assert!(observation
        .bindings
        .iter()
        .all(|entry| entry.binding_id != binding.id()));
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.active_bindings, 0);
    assert_eq!(stats.active_leases, 0);

    for (kind, expected) in [
        (StreamingResourceKind::Expert, GpuResourceKind::Expert),
        (StreamingResourceKind::PagedKv, GpuResourceKind::PagedKv),
    ] {
        let binding = buffer.bind_streaming(kind).unwrap();
        assert_eq!(binding.info().unwrap().kind, expected);
        drop(binding);
    }
    let staging = buffer.bind_resource(GpuResourceKind::Staging).unwrap();
    assert_eq!(staging.info().unwrap().kind, GpuResourceKind::Staging);
    drop(staging);

    let lease = buffer.lease_read().unwrap();
    buffer.drop_deferred().unwrap();
    assert!(matches!(buffer.info(), Err(GpuError::AlreadyReleased(_))));
    let observation = runtime.observe().unwrap();
    let observed = observation
        .resources
        .iter()
        .find(|entry| entry.resource_id == buffer.id())
        .expect("deferred resource remains while lease active");
    assert!(observed.release_deferred);
    assert!(observed.active_readers >= 1);
    drop(lease);
    let observation = runtime.observe().unwrap();
    assert!(observation
        .resources
        .iter()
        .all(|entry| entry.resource_id != buffer.id()));
    let stats = runtime.stats().unwrap();
    assert_eq!(stats.current_owned_bytes, 0);

    let mut buffer = runtime.allocate_host_pageable(cpu, 64).unwrap();
    let _lease = buffer.lease_read().unwrap();
    assert!(matches!(buffer.release(), Err(GpuError::Busy(_))));
}

#[test]
fn cpu_placement_errors_cross_runtime_and_shutdown() {
    let (runtime, cpu) = cpu_runtime();
    assert!(matches!(
        runtime.allocate(
            cpu,
            GpuMemoryPlacement::HostPinned,
            64,
            64,
            GpuMemoryAccess::ReadWrite
        ),
        Err(GpuError::Unsupported(_))
    ));
    assert!(matches!(
        runtime.allocate(
            cpu,
            GpuMemoryPlacement::DeviceLocal,
            64,
            64,
            GpuMemoryAccess::ReadWrite
        ),
        Err(GpuError::Unsupported(_))
    ));
    assert!(matches!(
        runtime.allocate(
            cpu,
            GpuMemoryPlacement::PeerDevice,
            64,
            64,
            GpuMemoryAccess::ReadWrite
        ),
        Err(GpuError::Unsupported(_))
    ));
    assert!(matches!(
        runtime.allocate(
            cpu,
            GpuMemoryPlacement::HostPageable,
            0,
            64,
            GpuMemoryAccess::ReadWrite
        ),
        Err(GpuError::InvalidArgument(_))
    ));
    assert!(matches!(
        runtime.allocate(
            cpu,
            GpuMemoryPlacement::HostPageable,
            64,
            48,
            GpuMemoryAccess::ReadWrite
        ),
        Err(GpuError::InvalidArgument(_))
    ));
    assert!(matches!(
        runtime.allocate(
            GpuDeviceId::new(999),
            GpuMemoryPlacement::HostPageable,
            64,
            64,
            GpuMemoryAccess::ReadWrite
        ),
        Err(GpuError::InvalidArgument(_))
    ));
    assert!(matches!(
        runtime.register_host(cpu, &mut [0u8; 64]),
        Err(GpuError::Unsupported(_))
    ));
    assert!(matches!(
        runtime.register_host_read_only(cpu, &[0u8; 64]),
        Err(GpuError::Unsupported(_))
    ));
    assert!(matches!(
        runtime.register_host_read_only(cpu, &[]),
        Err(GpuError::InvalidArgument(_))
    ));
    assert!(matches!(
        runtime.can_access_peer(cpu, cpu),
        Err(GpuError::Unsupported(_))
    ));
    assert!(matches!(
        runtime.create_stream(GpuDeviceId::new(77), GpuStreamKind::Compute),
        Err(GpuError::InvalidArgument(_))
    ));

    let buffer = runtime.allocate_host_pageable(cpu, 128).unwrap();
    assert!(matches!(
        buffer.device_view(0, 64, GpuMemoryAccess::ReadOnly),
        Err(GpuError::Unsupported(_))
    ));

    let other = GpuRuntime::new().unwrap();
    let other_cpu = other
        .devices()
        .unwrap()
        .into_iter()
        .find(|device| device.backend == GpuBackend::Cpu)
        .unwrap()
        .id;
    let other_buffer = other.allocate_host_pageable(other_cpu, 128).unwrap();
    let stream = runtime.default_stream(cpu).unwrap();
    let request = GpuTransferRequest::between(&buffer, 0, &other_buffer, 0, 64);
    assert!(matches!(
        runtime.submit_transfer(&stream, request),
        Err(GpuError::InvalidArgument(_))
    ));
    let endpoint = GpuTransferEndpoint::buffer(&buffer, 0);
    assert!(matches!(
        endpoint,
        GpuTransferEndpoint::Buffer { offset: 0, .. }
    ));

    let stream_handle = stream;
    runtime.shutdown().unwrap();
    assert!(runtime.is_shutdown());
    runtime.shutdown().unwrap();
    assert!(matches!(runtime.stats(), Err(GpuError::Shutdown)));
    assert!(matches!(runtime.devices(), Err(GpuError::Shutdown)));
    assert!(matches!(buffer.info(), Err(GpuError::Shutdown)));
    assert!(matches!(
        stream_handle.synchronize(),
        Err(GpuError::Shutdown)
    ));
    drop(buffer);
    drop(stream_handle);

    let runtime2 = GpuRuntime::new().unwrap();
    let cpu2 = runtime2
        .devices()
        .unwrap()
        .into_iter()
        .find(|device| device.backend == GpuBackend::Cpu)
        .unwrap()
        .id;
    let buffer2 = runtime2.allocate_host_pageable(cpu2, 32).unwrap();
    drop(runtime2);
    assert!(matches!(buffer2.info(), Err(GpuError::Shutdown)));
    drop(buffer2);

    let runtime3 = GpuRuntime::new().unwrap();
    let cpu3 = runtime3
        .devices()
        .unwrap()
        .into_iter()
        .find(|device| device.backend == GpuBackend::Cpu)
        .unwrap()
        .id;
    let event = runtime3.create_event(cpu3).unwrap();
    assert_eq!(event.query().unwrap(), GpuEventState::NeverRecorded);
    let default_stream = runtime3.default_stream(cpu3).unwrap();
    event.record(&default_stream).unwrap();
    assert_eq!(event.query().unwrap(), GpuEventState::Complete);
    let info = event.info().unwrap();
    assert!(info.recorded && info.completed);
    let end = default_stream.record_event().unwrap();
    assert!(event.elapsed_ms(&end).unwrap() >= 0.0);
    let fence = default_stream.record_fence().unwrap();
    let _ = fence.wait().unwrap();
    assert_eq!(fence.query().unwrap(), GpuEventState::Complete);
    let mut event = event;
    event.destroy().unwrap();
    assert!(matches!(event.destroy(), Err(GpuError::AlreadyReleased(_))));
}

#[test]
fn oversized_event_and_transfer_wait_timeouts_return_invalid_argument() {
    let (runtime, cpu) = cpu_runtime();
    let stream = runtime.default_stream(cpu).unwrap();
    let event = runtime.create_event(cpu).unwrap();
    event.record(&stream).unwrap();
    assert_eq!(event.query().unwrap(), GpuEventState::Complete);
    assert!(matches!(
        event.wait_timeout(Duration::MAX),
        Err(GpuError::InvalidArgument(_))
    ));

    let source = runtime.allocate_host_pageable(cpu, 128).unwrap();
    let destination = runtime.allocate_host_pageable(cpu, 128).unwrap();
    source.write_host(0, &[0x44u8; 128]).unwrap();
    let transfer = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&source, 0, &destination, 0, 128),
        )
        .unwrap();
    assert!(matches!(
        transfer.wait_timeout(Duration::MAX),
        Err(GpuError::InvalidArgument(_))
    ));
    assert!(
        transfer
            .wait_timeout(Duration::from_secs(1))
            .expect("bounded transfer wait")
            .completed
    );

    drop(transfer);
    drop(event);
    let mut source = source;
    let mut destination = destination;
    source.release().unwrap();
    destination.release().unwrap();
    runtime.shutdown().unwrap();
}

#[test]
fn gpu_transfer_pre_submission_cancellation_and_abandon_contracts() {
    let (runtime, cpu) = cpu_runtime();
    let stream = runtime.default_stream(cpu).unwrap();
    let source = runtime.allocate_host_pageable(cpu, 128).unwrap();
    let destination = runtime.allocate_host_pageable(cpu, 128).unwrap();
    source.write_host(0, &[0x7au8; 128]).unwrap();
    let before = runtime.stats().unwrap().transfer_requests;

    // Cancellation that wins before provider submission creates no native op.
    let pre_cancel = GpuCancellationRequest::new();
    assert_eq!(
        pre_cancel.request_cancel(),
        GpuCancellationOutcome::CancelledBeforeSubmission
    );
    assert!(pre_cancel.is_cancelled());
    let cancelled = runtime
        .submit_transfer_cancellable(
            &stream,
            GpuTransferRequest::between(&source, 0, &destination, 0, 128),
            &pre_cancel,
        )
        .expect("cancelled pre-submission result");
    assert!(matches!(
        cancelled,
        GpuCancellableSubmission::Cancelled(GpuCancellationOutcome::CancelledBeforeSubmission)
    ));
    assert_eq!(runtime.stats().unwrap().transfer_requests, before);
    assert!(source.info().unwrap().release_eligible);
    assert!(destination.info().unwrap().release_eligible);

    // A committed token rejects later cancellation as non-interruptible and
    // cannot be reused for another submission.
    let token = GpuCancellationRequest::new();
    let submitted = runtime
        .submit_transfer_cancellable(
            &stream,
            GpuTransferRequest::between(&source, 0, &destination, 0, 128),
            &token,
        )
        .expect("submitted transfer");
    let mut transfer = match submitted {
        GpuCancellableSubmission::Submitted(transfer) => transfer,
        GpuCancellableSubmission::Cancelled(outcome) => {
            panic!("unexpected pre-submission cancellation: {outcome:?}")
        }
    };
    assert_eq!(
        token.request_cancel(),
        GpuCancellationOutcome::CancellationRequestedNotInterruptible
    );
    assert!(matches!(
        runtime.submit_transfer_cancellable(
            &stream,
            GpuTransferRequest::between(&source, 0, &destination, 0, 128),
            &token,
        ),
        Err(GpuError::InvalidState(_))
    ));
    assert_eq!(
        transfer.request_cancel().unwrap(),
        GpuCancellationOutcome::CompletedBeforeCancellation
    );
    assert!(transfer.wait().unwrap().completed);
    assert_eq!(
        transfer.abandon().unwrap(),
        GpuCancellationOutcome::CompletedBeforeCancellation
    );

    let mut source = source;
    let mut destination = destination;
    source.release().unwrap();
    destination.release().unwrap();
    runtime.shutdown().unwrap();
}
