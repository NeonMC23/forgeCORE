//! FC-ASYNC-01 hardware validation for the asynchronous expert-transfer job
//! contract. Ignored by default; requires the CUDA-enabled native build, CUDA
//! runtime libraries, a working driver and a physical CUDA GPU.
//!
//!   FORGE_LLAMA_DIR=/var/tmp/forge-n22/native \
//!   FORGE_LLAMA_BUILD_DIR=build-cuda \
//!   cargo test -p forge-core --test cuda_expert_transfer_real --locked -- \
//!     --ignored --nocapture --test-threads=1

use std::sync::Barrier;
use std::time::Duration;

use forge_core::{
    GpuBackend, GpuCancellableSubmission, GpuCancellationOutcome, GpuCancellationRequest,
    GpuDeviceId, GpuError, GpuExpertTransferJobId, GpuExpertTransferState,
    GpuGgmlDeviceMappingState, GpuGgmlIntegrationStatus, GpuMemoryAccess, GpuRuntime,
    GpuStreamKind, GpuTransferRequest, GPU_EXPERT_TRANSFER_CONTRACT_VERSION,
    MAX_EXPERT_TRANSFER_HISTORY,
};

fn mapped_cuda() -> (GpuRuntime, GpuDeviceId) {
    let runtime = GpuRuntime::new().expect("R12.0 GPU runtime");
    let integration = runtime.ggml_integration().expect("ggml integration");
    assert!(
        matches!(
            integration.status,
            GpuGgmlIntegrationStatus::NativeCudaAvailable { .. }
        ),
        "native ggml CUDA backend unavailable: {:?}",
        integration.status
    );
    let mapping = integration
        .mappings
        .iter()
        .find_map(|state| match state {
            GpuGgmlDeviceMappingState::Mapped(mapping) if mapping.backend == GpuBackend::Cuda => {
                Some(mapping)
            }
            _ => None,
        })
        .expect("mapped CUDA device");
    let initialized = runtime
        .initialize_device(mapping.gpu_device)
        .expect("initialize CUDA device");
    assert!(initialized.available);
    (runtime, mapping.gpu_device)
}

fn pattern(length: usize, seed: u8) -> Vec<u8> {
    (0..length)
        .map(|index| seed.wrapping_add((index as u8).wrapping_mul(29)))
        .collect()
}

#[test]
#[ignore = "requires CUDA driver (libcuda.so) and a CUDA GPU"]
fn expert_transfer_h2d_lifecycle_accounting_ordering_and_validation() {
    assert_eq!(GPU_EXPERT_TRANSFER_CONTRACT_VERSION, 1);
    let (runtime, device) = mapped_cuda();
    let bytes = 256 * 1024usize;
    let data = pattern(bytes, 17);
    let source = runtime
        .allocate_host_pinned(device, bytes as u64)
        .expect("pinned source");
    let destination = runtime
        .allocate_device(device, bytes as u64)
        .expect("device destination");
    source.write_host(0, &data).expect("write source");

    // Pre-submission validation: borrowed external host registrations are
    // excluded from asynchronous jobs and leave no accounting residue.
    let before_stats = runtime.expert_transfer_stats().expect("stats");
    let mut borrowed = vec![0u8; 128];
    let external = runtime
        .register_host(device, &mut borrowed)
        .expect("register borrowed host");
    let error = runtime
        .submit_expert_transfer(external.buffer(), 0, &destination, 0, 128)
        .expect_err("borrowed host must be rejected");
    assert!(
        matches!(error, GpuError::Unsupported(_)),
        "unexpected borrowed-host error: {error:?}"
    );
    assert!(matches!(
        runtime.submit_expert_transfer(&source, 0, &destination, 0, 0),
        Err(GpuError::InvalidArgument(_))
    ));
    assert!(matches!(
        runtime.submit_expert_transfer(&source, bytes as u64 - 16, &destination, 0, 32),
        Err(GpuError::InvalidArgument(_))
    ));
    let host_destination = runtime
        .allocate_host_pinned(device, 128)
        .expect("host destination");
    assert!(matches!(
        runtime.submit_expert_transfer(&source, 0, &host_destination, 0, 128),
        Err(GpuError::Unsupported(_))
    ));
    let mut existing_view = destination
        .device_view(0, 128, GpuMemoryAccess::ReadOnly)
        .expect("existing destination view");
    assert!(matches!(
        runtime.submit_expert_transfer(&source, 0, &destination, 0, 128),
        Err(GpuError::Unsupported(_))
    ));
    existing_view
        .release()
        .expect("release existing destination view");
    let after_validation = runtime.expert_transfer_stats().expect("stats");
    assert_eq!(after_validation.submitted_jobs, before_stats.submitted_jobs);
    assert_eq!(
        after_validation.submitted_bytes,
        before_stats.submitted_bytes
    );
    drop(external);
    let mut host_destination = host_destination;
    host_destination
        .release()
        .expect("release host destination");

    let before_accounting = runtime.transfer_accounting().expect("accounting");
    let capabilities = runtime.expert_transfer_capabilities();
    assert!(capabilities.host_to_device);
    assert!(!capabilities.in_flight_cancellation);
    assert!(!capabilities.borrowed_host_source);
    assert_eq!(
        capabilities.bounded_history_capacity,
        MAX_EXPERT_TRANSFER_HISTORY
    );

    let mut job = runtime
        .submit_expert_transfer(&source, 0, &destination, 0, bytes as u64)
        .expect("submit expert transfer job");
    let identity = job.job_id();
    assert_eq!(identity.runtime_epoch, runtime.runtime_epoch());
    assert_eq!(identity.job_generation, 1);
    assert_eq!(job.state(), GpuExpertTransferState::Pending);
    assert_eq!(job.snapshot().contract_version, 1);
    assert_eq!(job.snapshot().submitted_bytes, bytes as u64);
    assert_eq!(job.snapshot().completed_bytes, 0);
    assert_eq!(job.snapshot().failed_bytes, 0);
    assert_eq!(job.snapshot().inflight_bytes, bytes as u64);
    assert!(job.snapshot().source_retained);
    assert!(job.snapshot().destination_retained);
    assert!(!job.snapshot().retentions_released);
    assert!(job.snapshot().native_operation_id > 0);
    assert!(job.snapshot().stream_id > 0);
    assert!(job.snapshot().completion_event_id > 0);
    assert!(job.snapshot().submitted_ns > 1_000_000_000_000_000_000);
    assert!(job.completion_fence().is_some());

    // Submission is not completion: native accounting promotes bytes only
    // when completion is actually observed.
    let after_submit = runtime.transfer_accounting().expect("accounting");
    assert_eq!(
        after_submit.submitted_bytes - before_accounting.submitted_bytes,
        bytes as u64
    );
    assert_eq!(
        after_submit.completed_bytes, before_accounting.completed_bytes,
        "submission must not promote completed bytes"
    );
    assert_eq!(
        after_submit.failed_bytes, before_accounting.failed_bytes,
        "submission must not promote failed bytes"
    );
    let stats = runtime.expert_transfer_stats().expect("stats");
    assert_eq!(stats.submitted_jobs, before_stats.submitted_jobs + 1);
    assert_eq!(stats.inflight_jobs, 1);
    assert_eq!(stats.unresolved_jobs, 1);
    assert_eq!(stats.completed_bytes, before_stats.completed_bytes);

    // Explicit retention: mutation, strict release, binding/publication and a
    // duplicate target job are all refused while the job is pending.
    assert!(matches!(
        source.write_host(0, &data[..16]),
        Err(GpuError::Busy(_))
    ));
    let mut source_probe = source;
    let mut destination_probe = destination;
    assert!(matches!(
        destination_probe.lease_read(),
        Err(GpuError::Busy(_))
    ));
    assert!(matches!(
        destination_probe.device_view(0, 128, GpuMemoryAccess::ReadOnly),
        Err(GpuError::Busy(_))
    ));
    assert!(matches!(source_probe.release(), Err(GpuError::Busy(_))));
    assert!(matches!(
        destination_probe.release(),
        Err(GpuError::Busy(_))
    ));
    assert!(matches!(
        runtime.bind_streaming_resource(
            &destination_probe,
            forge_core::StreamingResourceKind::Expert
        ),
        Err(GpuError::Busy(_))
    ));
    assert!(matches!(
        runtime.submit_expert_transfer(&source_probe, 0, &destination_probe, 0, 128),
        Err(GpuError::Busy(_))
    ));

    // Cancellation is polled: either the fast copy is still pending and the
    // request is honestly rejected without mutation, or it completed before
    // the request and is reported as completed with retentions released.
    match job.cancel() {
        Err(GpuError::CancellationUnsupported(_)) => {
            assert_eq!(job.state(), GpuExpertTransferState::Pending);
            assert!(job.snapshot().source_retained);
            assert!(job.snapshot().destination_retained);
            // Runtime shutdown refuses while the job remains unresolved.
            assert!(matches!(runtime.shutdown(), Err(GpuError::Busy(_))));
        }
        Ok(GpuExpertTransferState::Completed) => {
            assert_eq!(job.state(), GpuExpertTransferState::Completed);
            assert!(!job.snapshot().source_retained);
            assert!(!job.snapshot().destination_retained);
            assert!(job.snapshot().retentions_released);
        }
        other => panic!("unexpected cancellation result: {other:?}"),
    }

    // Targeted completion proof.
    let state = job
        .wait_timeout(Duration::from_secs(10))
        .expect("expert transfer wait_timeout");
    assert_eq!(state, GpuExpertTransferState::Completed);
    let snapshot = job.snapshot().clone();
    assert_eq!(snapshot.state, GpuExpertTransferState::Completed);
    assert_eq!(snapshot.completed_bytes, bytes as u64);
    assert_eq!(snapshot.failed_bytes, 0);
    assert_eq!(snapshot.inflight_bytes, 0);
    assert!(!snapshot.source_retained);
    assert!(!snapshot.destination_retained);
    assert!(snapshot.retentions_released);
    assert!(snapshot.failure.is_none());
    assert!(snapshot.terminal_ns.expect("terminal timestamp") >= snapshot.submitted_ns);

    // Repeated terminal observation is idempotent and never double-accounts.
    assert_eq!(job.query().unwrap(), GpuExpertTransferState::Completed);
    assert_eq!(job.wait().unwrap(), GpuExpertTransferState::Completed);
    assert_eq!(job.cancel().unwrap(), GpuExpertTransferState::Completed);
    let stats_after = runtime.expert_transfer_stats().expect("stats after");
    assert_eq!(stats_after.completed_jobs, 1);
    assert_eq!(stats_after.completed_bytes, bytes as u64);
    assert_eq!(stats_after.failed_bytes, 0);
    assert_eq!(stats_after.inflight_jobs, 0);
    assert_eq!(stats_after.unresolved_jobs, 0);
    assert_eq!(stats_after.history_entries, 1);
    let record = runtime
        .expert_transfer_record(identity)
        .expect("record lookup")
        .expect("terminal record");
    assert_eq!(record.job_id, identity);
    assert_eq!(record.completed_bytes, bytes as u64);
    let stale = GpuExpertTransferJobId {
        job_generation: identity.job_generation + 1,
        ..identity
    };
    assert!(matches!(
        runtime.expert_transfer_record(stale),
        Err(GpuError::StaleGeneration(_))
    ));
    let foreign = GpuExpertTransferJobId {
        runtime_epoch: identity.runtime_epoch + 1,
        ..identity
    };
    assert!(matches!(
        runtime.expert_transfer_record(foreign),
        Err(GpuError::InvalidArgument(_))
    ));
    let accounting = runtime.transfer_accounting().expect("accounting after");
    assert_eq!(
        accounting.completed_bytes - before_accounting.completed_bytes,
        bytes as u64
    );
    assert_eq!(accounting.failed_bytes, before_accounting.failed_bytes);
    assert_eq!(accounting.unknown_bytes, before_accounting.unknown_bytes);

    // Ordering: a separate stream waits on the provider completion fence
    // before reading the destination back through an independent D2H copy.
    let read_stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("read stream");
    job.completion_fence()
        .expect("completed fence retained")
        .wait_on_stream(&read_stream)
        .expect("read stream waits on job completion fence");
    let readback = runtime
        .allocate_host_pinned(device, bytes as u64)
        .expect("pinned readback");
    let d2h = runtime
        .submit_transfer(
            &read_stream,
            GpuTransferRequest::between(&destination_probe, 0, &readback, 0, bytes as u64),
        )
        .expect("D2H after job fence");
    assert!(d2h.wait().expect("D2H wait").completed);
    let mut copied = vec![0u8; bytes];
    readback.read_host(0, &mut copied).expect("read D2H");
    assert_eq!(copied, data);

    // Source/destination remain caller-owned after completion and can be
    // released strictly; a completed job does not publish/bind implicitly.
    source_probe.release().expect("release source after job");
    destination_probe
        .release()
        .expect("release destination after job");
    let mut readback = readback;
    readback.release().expect("release readback");
    let mut read_stream = read_stream;
    read_stream.release().expect("release read stream");
    drop(job);
    runtime.shutdown().expect("runtime shutdown after drain");
}

#[test]
#[ignore = "requires CUDA driver (libcuda.so) and a CUDA GPU"]
fn expert_transfer_deferred_release_pending_drop_and_history_bound() {
    let (runtime, device) = mapped_cuda();
    let bytes = 64 * 1024usize;
    let data = pattern(bytes, 41);

    // Deferred release: dropping caller source/destination handles while a job
    // is pending must not free backing memory; the job's retained handles keep
    // it alive until completion proof releases them.
    {
        let source = runtime
            .allocate_host_pinned(device, bytes as u64)
            .expect("pinned source");
        let destination = runtime
            .allocate_device(device, bytes as u64)
            .expect("device destination");
        source.write_host(0, &data).expect("write source");
        let mut job = runtime
            .submit_expert_transfer(&source, 0, &destination, 0, bytes as u64)
            .expect("submit job");
        drop(source);
        drop(destination);
        assert_eq!(runtime.expert_transfer_stats().unwrap().unresolved_jobs, 1);
        assert!(runtime.stats().unwrap().current_owned_bytes > 0);
        assert_eq!(
            job.wait_timeout(Duration::from_secs(10))
                .expect("job completion after caller drop"),
            GpuExpertTransferState::Completed
        );
        let after = runtime.stats().expect("stats after completion");
        assert_eq!(after.current_device_bytes, 0);
        assert_eq!(after.current_pinned_bytes, 0);
        assert_eq!(after.current_owned_bytes, 0);
    }

    // Pending Drop waits for terminal proof and releases retentions cleanly.
    let source = runtime
        .allocate_host_pinned(device, bytes as u64)
        .expect("pinned source 2");
    let destination = runtime
        .allocate_device(device, bytes as u64)
        .expect("device destination 2");
    source.write_host(0, &data).expect("write source 2");
    let job = runtime
        .submit_expert_transfer(&source, 0, &destination, 0, bytes as u64)
        .expect("submit drop-pending job");
    drop(job);
    let after_drop = runtime.expert_transfer_stats().expect("stats");
    assert_eq!(after_drop.inflight_jobs, 0);
    assert_eq!(after_drop.unresolved_jobs, 0);
    assert_eq!(after_drop.completed_jobs, 2);
    assert_eq!(after_drop.completed_bytes, (2 * bytes) as u64);
    let mut source = source;
    let mut destination = destination;
    source.release().expect("release source 2");
    destination.release().expect("release destination 2");

    // Bounded terminal history: old metadata is evicted while a live job
    // handle retains its own terminal snapshot and exact accounting.
    let source = runtime
        .allocate_host_pinned(device, 4096)
        .expect("pinned history source");
    let destination = runtime
        .allocate_device(device, 4096)
        .expect("history destination");
    source
        .write_host(0, &[0x33u8; 4096])
        .expect("write history");
    let before = runtime
        .expert_transfer_stats()
        .expect("stats before history");
    let mut ids = Vec::new();
    for _ in 0..(MAX_EXPERT_TRANSFER_HISTORY + 3) {
        let mut job = runtime
            .submit_expert_transfer(&source, 0, &destination, 0, 4096)
            .expect("history job");
        ids.push(job.job_id());
        assert_eq!(
            job.wait_timeout(Duration::from_secs(10))
                .expect("history job wait"),
            GpuExpertTransferState::Completed
        );
    }
    let after = runtime
        .expert_transfer_stats()
        .expect("stats after history");
    let total_after = before.history_entries + MAX_EXPERT_TRANSFER_HISTORY + 3;
    let newly_evicted = total_after - MAX_EXPERT_TRANSFER_HISTORY;
    let first_retained = newly_evicted - before.history_entries;
    assert_eq!(after.history_entries, MAX_EXPERT_TRANSFER_HISTORY);
    assert_eq!(
        after.history_evictions,
        before.history_evictions + newly_evicted as u64
    );
    assert_eq!(
        after.completed_jobs,
        before.completed_jobs + (MAX_EXPERT_TRANSFER_HISTORY + 3) as u64
    );
    assert_eq!(
        after.completed_bytes,
        before.completed_bytes + ((MAX_EXPERT_TRANSFER_HISTORY + 3) * 4096) as u64
    );
    let history = runtime.expert_transfer_history().expect("history");
    assert_eq!(history.len(), MAX_EXPERT_TRANSFER_HISTORY);
    assert!(first_retained > 0 && first_retained < ids.len());
    assert_eq!(history.first().unwrap().job_id, ids[first_retained]);
    assert_eq!(history.last().unwrap().job_id, *ids.last().unwrap());
    assert!(runtime.expert_transfer_record(ids[0]).unwrap().is_none());
    assert!(runtime
        .expert_transfer_record(ids[first_retained - 1])
        .unwrap()
        .is_none());
    assert!(runtime
        .expert_transfer_record(*ids.last().unwrap())
        .unwrap()
        .is_some());
    let mut source = source;
    let mut destination = destination;
    source.release().expect("release history source");
    destination.release().expect("release history destination");
    runtime.shutdown().expect("shutdown clean");
}

#[test]
#[ignore = "requires CUDA driver (libcuda.so) and a CUDA GPU"]
fn expert_transfer_multiple_jobs_retain_distinct_resources_and_complete() {
    let (runtime, device) = mapped_cuda();
    let bytes_a = 128 * 1024usize;
    let bytes_b = 96 * 1024usize;
    let data_a = pattern(bytes_a, 7);
    let data_b = pattern(bytes_b, 53);
    let mut source_a = runtime
        .allocate_host_pinned(device, bytes_a as u64)
        .expect("pinned source a");
    let mut destination_a = runtime
        .allocate_device(device, bytes_a as u64)
        .expect("device destination a");
    let mut source_b = runtime
        .allocate_host_pinned(device, bytes_b as u64)
        .expect("pinned source b");
    let mut destination_b = runtime
        .allocate_device(device, bytes_b as u64)
        .expect("device destination b");
    source_a.write_host(0, &data_a).expect("write source a");
    source_b.write_host(0, &data_b).expect("write source b");

    let before_stats = runtime.expert_transfer_stats().expect("stats before");
    let before_accounting = runtime.transfer_accounting().expect("accounting before");
    let mut job_a = runtime
        .submit_expert_transfer(&source_a, 0, &destination_a, 0, bytes_a as u64)
        .expect("submit job a");
    let mut job_b = runtime
        .submit_expert_transfer(&source_b, 0, &destination_b, 0, bytes_b as u64)
        .expect("submit job b");
    assert_eq!(job_a.state(), GpuExpertTransferState::Pending);
    assert_eq!(job_b.state(), GpuExpertTransferState::Pending);
    assert!(job_a.job_id().job_id < job_b.job_id().job_id);
    assert_eq!(job_a.job_id().job_generation, 1);
    assert_eq!(job_b.job_id().job_generation, 1);
    assert_ne!(job_a.job_id().job_id, job_b.job_id().job_id);
    assert_ne!(
        job_a.snapshot().source_resource_id,
        job_b.snapshot().source_resource_id
    );
    assert_ne!(
        job_a.snapshot().destination_resource_id,
        job_b.snapshot().destination_resource_id
    );
    assert_ne!(
        job_a.snapshot().native_operation_id,
        job_b.snapshot().native_operation_id
    );
    assert_ne!(job_a.snapshot().stream_id, job_b.snapshot().stream_id);
    assert_ne!(
        job_a.snapshot().completion_event_id,
        job_b.snapshot().completion_event_id
    );
    assert_eq!(job_a.snapshot().submitted_bytes, bytes_a as u64);
    assert_eq!(job_b.snapshot().submitted_bytes, bytes_b as u64);
    assert!(job_a.snapshot().source_retained && job_a.snapshot().destination_retained);
    assert!(job_b.snapshot().source_retained && job_b.snapshot().destination_retained);

    // Pending endpoints remain retained against conflicting reuse/duplicate jobs.
    assert!(matches!(
        runtime.submit_expert_transfer(&source_a, 0, &destination_a, 0, 128),
        Err(GpuError::Busy(_))
    ));
    assert!(matches!(
        runtime.submit_expert_transfer(&source_a, 0, &destination_b, 0, 128),
        Err(GpuError::Busy(_))
    ));
    let stats = runtime.expert_transfer_stats().expect("stats after submit");
    assert_eq!(stats.submitted_jobs, before_stats.submitted_jobs + 2);
    assert_eq!(
        stats.submitted_bytes,
        before_stats.submitted_bytes + bytes_a as u64 + bytes_b as u64
    );
    assert_eq!(stats.inflight_jobs, before_stats.inflight_jobs + 2);
    assert_eq!(stats.unresolved_jobs, before_stats.unresolved_jobs + 2);
    assert_eq!(stats.completed_jobs, before_stats.completed_jobs);
    assert_eq!(stats.failed_jobs, before_stats.failed_jobs);
    let accounting = runtime
        .transfer_accounting()
        .expect("accounting after submit");
    assert_eq!(
        accounting.submitted_operations - before_accounting.submitted_operations,
        2
    );
    assert_eq!(
        accounting.submitted_bytes - before_accounting.submitted_bytes,
        bytes_a as u64 + bytes_b as u64
    );
    // A later submission polls prior native operations, so the first fast H2D
    // copy may already be promoted to completed before this snapshot. Both
    // submitted operations must still be accounted exactly once.
    let completed_delta = accounting
        .completed_operations
        .saturating_sub(before_accounting.completed_operations);
    let inflight_delta = accounting
        .inflight_operations
        .saturating_sub(before_accounting.inflight_operations);
    assert_eq!(completed_delta + inflight_delta, 2);
    assert!(completed_delta <= 2);
    assert_eq!(
        accounting.failed_operations,
        before_accounting.failed_operations
    );
    assert_eq!(accounting.unknown_bytes, before_accounting.unknown_bytes);
    assert!(matches!(runtime.shutdown(), Err(GpuError::Busy(_))));

    // Complete the second job first; the first job remains unresolved until observed.
    assert_eq!(
        job_b
            .wait_timeout(Duration::from_secs(10))
            .expect("job b wait"),
        GpuExpertTransferState::Completed
    );
    let stats = runtime.expert_transfer_stats().expect("stats one complete");
    assert_eq!(stats.completed_jobs, before_stats.completed_jobs + 1);
    assert_eq!(
        stats.completed_bytes,
        before_stats.completed_bytes + bytes_b as u64
    );
    assert_eq!(stats.unresolved_jobs, before_stats.unresolved_jobs + 1);
    assert!(runtime
        .expert_transfer_record(job_b.job_id())
        .expect("record b")
        .is_some());
    assert!(runtime
        .expert_transfer_record(job_a.job_id())
        .expect("record a pending")
        .is_none());
    assert!(matches!(runtime.shutdown(), Err(GpuError::Busy(_))));

    assert_eq!(
        job_a
            .wait_timeout(Duration::from_secs(10))
            .expect("job a wait"),
        GpuExpertTransferState::Completed
    );
    assert_eq!(job_a.query().unwrap(), GpuExpertTransferState::Completed);
    assert_eq!(job_b.query().unwrap(), GpuExpertTransferState::Completed);
    let stats = runtime
        .expert_transfer_stats()
        .expect("stats both complete");
    assert_eq!(stats.completed_jobs, before_stats.completed_jobs + 2);
    assert_eq!(
        stats.completed_bytes,
        before_stats.completed_bytes + bytes_a as u64 + bytes_b as u64
    );
    assert_eq!(stats.inflight_jobs, before_stats.inflight_jobs);
    assert_eq!(stats.unresolved_jobs, before_stats.unresolved_jobs);
    assert_eq!(stats.failed_jobs, before_stats.failed_jobs);
    assert_eq!(stats.history_entries, before_stats.history_entries + 2);
    let accounting = runtime
        .transfer_accounting()
        .expect("accounting after complete");
    assert_eq!(
        accounting.completed_operations - before_accounting.completed_operations,
        2
    );
    assert_eq!(
        accounting.completed_bytes - before_accounting.completed_bytes,
        bytes_a as u64 + bytes_b as u64
    );
    assert_eq!(
        accounting.inflight_operations,
        before_accounting.inflight_operations
    );

    // Verify each destination through its own completion fence + D2H copy.
    for (job, destination, expected, size) in [
        (&job_a, &destination_a, &data_a, bytes_a),
        (&job_b, &destination_b, &data_b, bytes_b),
    ] {
        let read_stream = runtime
            .create_stream(device, GpuStreamKind::Transfer)
            .expect("read stream");
        job.completion_fence()
            .expect("completed fence retained")
            .wait_on_stream(&read_stream)
            .expect("read stream waits on job fence");
        let mut readback = runtime
            .allocate_host_pinned(device, size as u64)
            .expect("pinned readback");
        let d2h = runtime
            .submit_transfer(
                &read_stream,
                GpuTransferRequest::between(destination, 0, &readback, 0, size as u64),
            )
            .expect("D2H after job fence");
        assert!(d2h.wait().expect("D2H wait").completed);
        let mut copied = vec![0u8; size];
        readback.read_host(0, &mut copied).expect("read D2H");
        assert_eq!(&copied, expected);
        readback.release().expect("release readback");
        let mut read_stream = read_stream;
        read_stream.release().expect("release read stream");
    }

    source_a.release().expect("release source a");
    destination_a.release().expect("release destination a");
    source_b.release().expect("release source b");
    destination_b.release().expect("release destination b");
    drop(job_a);
    drop(job_b);
    runtime
        .shutdown()
        .expect("shutdown after both jobs complete");
}

#[test]
#[ignore = "requires CUDA driver (libcuda.so) and a CUDA GPU"]
fn expert_transfer_endpoint_reservations_are_exclusive_across_threads_and_generic_ops() {
    let (runtime, device) = mapped_cuda();
    let bytes = 64 * 1024usize;
    let data = pattern(bytes, 97);
    let source = runtime
        .allocate_host_pinned(device, bytes as u64)
        .expect("pinned source");
    let destination_a = runtime
        .allocate_device(device, bytes as u64)
        .expect("device destination a");
    let destination_b = runtime
        .allocate_device(device, bytes as u64)
        .expect("device destination b");
    source.write_host(0, &data).expect("write source");
    let mut generic_stream = runtime
        .create_stream(device, GpuStreamKind::Transfer)
        .expect("generic stream");

    // A pending job's exclusive endpoint reservation blocks ordinary generic
    // transfers, explicit leases and binding/publication on both endpoints.
    let mut job = runtime
        .submit_expert_transfer(&source, 0, &destination_a, 0, bytes as u64)
        .expect("reserved expert transfer job");
    assert!(matches!(
        runtime.submit_transfer(
            &generic_stream,
            GpuTransferRequest::between(&source, 0, &destination_b, 0, bytes as u64)
        ),
        Err(GpuError::Busy(_))
    ));
    assert!(matches!(
        runtime.bind_streaming_resource(&source, forge_core::StreamingResourceKind::Expert),
        Err(GpuError::Busy(_))
    ));
    assert!(matches!(source.lease_read(), Err(GpuError::Busy(_))));
    assert!(matches!(destination_a.lease_read(), Err(GpuError::Busy(_))));
    assert_eq!(
        job.wait_timeout(Duration::from_secs(10))
            .expect("reserved job completion"),
        GpuExpertTransferState::Completed
    );
    drop(job);

    // The same generic transfer is accepted once completion released the job
    // reservations.
    let transfer = runtime
        .submit_transfer(
            &generic_stream,
            GpuTransferRequest::between(&source, 0, &destination_b, 0, bytes as u64),
        )
        .expect("generic transfer after job completion");
    assert!(transfer.wait().expect("generic transfer wait").completed);
    drop(transfer);

    // Two threads racing to submit jobs that share a source reserve it
    // atomically: one wins and the other is rejected Busy while the winner
    // still holds its job pending at the second barrier.
    let start = Barrier::new(2);
    let attempted = Barrier::new(2);
    let (first, second) = std::thread::scope(|scope| {
        let one = scope.spawn(|| {
            start.wait();
            let result =
                runtime.submit_expert_transfer(&source, 0, &destination_a, 0, bytes as u64);
            attempted.wait();
            result.and_then(|mut job| job.wait_timeout(Duration::from_secs(10)))
        });
        let two = scope.spawn(|| {
            start.wait();
            let result =
                runtime.submit_expert_transfer(&source, 0, &destination_b, 0, bytes as u64);
            attempted.wait();
            result.and_then(|mut job| job.wait_timeout(Duration::from_secs(10)))
        });
        (
            one.join().expect("first submission thread"),
            two.join().expect("second submission thread"),
        )
    });
    let completed = [&first, &second]
        .iter()
        .filter(|result| matches!(result, Ok(GpuExpertTransferState::Completed)))
        .count();
    let busy = [&first, &second]
        .iter()
        .filter(|result| matches!(result, Err(GpuError::Busy(_))))
        .count();
    assert_eq!(completed, 1, "first={first:?}, second={second:?}");
    assert_eq!(busy, 1, "first={first:?}, second={second:?}");

    generic_stream.release().expect("release generic stream");
    let mut source = source;
    let mut destination_a = destination_a;
    let mut destination_b = destination_b;
    source.release().expect("release source");
    destination_a.release().expect("release destination a");
    destination_b.release().expect("release destination b");
    runtime
        .shutdown()
        .expect("shutdown after reservations drain");
}

#[test]
#[ignore = "requires CUDA driver (libcuda.so) and a CUDA GPU"]
fn expert_transfer_cancellable_cancel_and_abandon_contracts() {
    let (runtime, device) = mapped_cuda();
    let bytes = 256 * 1024usize;
    let data = pattern(bytes, 31);
    let source = runtime
        .allocate_host_pinned(device, bytes as u64)
        .expect("pinned source");
    let destination = runtime
        .allocate_device(device, bytes as u64)
        .expect("device destination");
    source.write_host(0, &data).expect("write source");
    let before_stats = runtime.expert_transfer_stats().expect("stats");
    let before_transport = runtime.stats().expect("transport stats");

    // Pre-submission cancellation after temporary reservation/stream setup
    // releases every temporary provider resource with no job/accounting residue.
    let pre_cancel = GpuCancellationRequest::new();
    assert_eq!(
        pre_cancel.request_cancel(),
        GpuCancellationOutcome::CancelledBeforeSubmission
    );
    let cancelled = runtime
        .submit_expert_transfer_cancellable(&source, 0, &destination, 0, bytes as u64, &pre_cancel)
        .expect("pre-submission expert cancellation");
    assert!(matches!(
        cancelled,
        GpuCancellableSubmission::Cancelled(GpuCancellationOutcome::CancelledResourcesReleased)
    ));
    assert!(source.info().unwrap().release_eligible);
    assert!(destination.info().unwrap().release_eligible);
    let after_stats = runtime.expert_transfer_stats().expect("stats after cancel");
    assert_eq!(after_stats.submitted_jobs, before_stats.submitted_jobs);
    assert_eq!(after_stats.unresolved_jobs, 0);
    assert_eq!(after_stats.inflight_jobs, before_stats.inflight_jobs);
    let after_transport = runtime.stats().expect("transport after cancel");
    assert_eq!(
        after_transport.streams_created - before_transport.streams_created,
        after_transport.streams_destroyed - before_transport.streams_destroyed,
        "temporary provider stream must be released on pre-submission cancellation"
    );

    // Token commit prevents cancellation after submission; completion observed
    // through the fence before the handle is queried must still be reported as
    // CompletedBeforeCancellation.
    let token = GpuCancellationRequest::new();
    let submitted = runtime
        .submit_expert_transfer_cancellable(&source, 0, &destination, 0, bytes as u64, &token)
        .expect("submitted expert transfer");
    let mut job = match submitted {
        GpuCancellableSubmission::Submitted(job) => job,
        GpuCancellableSubmission::Cancelled(outcome) => {
            panic!("unexpected cancellable submit outcome: {outcome:?}")
        }
    };
    assert_eq!(
        token.request_cancel(),
        GpuCancellationOutcome::CancellationRequestedNotInterruptible
    );
    job.completion_fence()
        .expect("pending completion fence")
        .wait()
        .expect("wait provider completion fence directly");
    // Intentionally not job.query(): request_cancel itself must poll and
    // classify completion before classifying cancellation.
    assert_eq!(
        job.request_cancel().unwrap(),
        GpuCancellationOutcome::CompletedBeforeCancellation
    );
    assert_eq!(job.state(), GpuExpertTransferState::Completed);
    assert_eq!(job.cancel().unwrap(), GpuExpertTransferState::Completed);
    drop(job);
    assert!(source.info().unwrap().release_eligible);
    assert!(destination.info().unwrap().release_eligible);
    drop(source);
    drop(destination);

    // Pending abandonment returns immediately; native endpoint reservations
    // stay retained until the provider worker proves completion.
    let large_bytes = 64 * 1024 * 1024usize;
    let mut large_source = runtime
        .allocate_host_pinned(device, large_bytes as u64)
        .expect("large pinned source");
    let mut large_destination = runtime
        .allocate_device(device, large_bytes as u64)
        .expect("large device destination");
    let large_data = vec![0x3cu8; large_bytes];
    large_source
        .write_host(0, &large_data)
        .expect("write large source");
    let before_abandon_stats = runtime
        .expert_transfer_stats()
        .expect("stats before abandon");
    let job = runtime
        .submit_expert_transfer(&large_source, 0, &large_destination, 0, large_bytes as u64)
        .expect("large expert transfer job");
    let outcome = job.abandon().expect("abandon pending expert transfer");
    assert_eq!(
        outcome,
        GpuCancellationOutcome::AbandonedPendingCompletion,
        "64 MiB H2D should still be pending at immediate abandon"
    );
    assert!(matches!(large_source.release(), Err(GpuError::Busy(_))));
    assert!(matches!(
        large_destination.release(),
        Err(GpuError::Busy(_))
    ));
    assert!(matches!(runtime.shutdown(), Err(GpuError::Busy(_))));
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        let stats = runtime
            .expert_transfer_stats()
            .expect("stats after abandon");
        if stats.completed_jobs == before_abandon_stats.completed_jobs + 1
            && stats.unresolved_jobs == 0
        {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "abandoned expert transfer did not complete: {stats:?}"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    large_source.release().expect("release large source");
    large_destination
        .release()
        .expect("release large destination");
    runtime
        .shutdown()
        .expect("shutdown after abandoned job completion");
}
