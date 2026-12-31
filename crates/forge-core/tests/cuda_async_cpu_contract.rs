//! CPU-safe contract checks for R13 native asynchronous execution foundation.
//!
//! Covers host file staging, wait-timeout APIs, explicit CUDA event interop
//! capability reporting and truthful unsupported errors on CPU contexts. Real
//! CUDA ordering/completion is covered by the ignored `cuda_async_real` test.

mod support;

use std::io::Write;
use std::time::Duration;

use forge_core::model::set_log_quiet;
use forge_core::{
    Context, ContextOptions, GpuBackend, GpuError, GpuEventState, GpuMemoryAccess,
    GpuMemoryPlacement, GpuRuntime, GpuStreamKind, GpuTransferRequest, Model, Tensor,
    GPU_ASYNC_EXECUTION_CONTRACT_VERSION,
};

fn cpu_runtime() -> (GpuRuntime, forge_core::GpuDeviceId) {
    let runtime = GpuRuntime::new().expect("GPU runtime");
    let cpu = runtime
        .devices()
        .expect("devices")
        .into_iter()
        .find(|device| device.backend == GpuBackend::Cpu)
        .expect("CPU virtual device")
        .id;
    (runtime, cpu)
}

fn temp_file(name: &str) -> std::path::PathBuf {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "forge_r13_{name}_{}_{stamp}.bin",
        std::process::id()
    ))
}

#[test]
fn host_staging_reads_file_chunks_and_preserves_accounting() {
    assert_eq!(GPU_ASYNC_EXECUTION_CONTRACT_VERSION, 1);
    let (runtime, cpu) = cpu_runtime();
    let path = temp_file("stage");
    let file_len = 2 * 1024 * 1024 + 517usize;
    let pattern: Vec<u8> = (0..file_len)
        .map(|index| (index as u8).wrapping_mul(37).wrapping_add(11))
        .collect();
    {
        let mut file = std::fs::File::create(&path).expect("create staging file");
        file.write_all(&pattern).expect("write staging file");
        file.sync_all().expect("sync staging file");
    }
    let file = std::fs::File::open(&path).expect("open staging file");

    let file_offset = 19u64;
    let length = 2 * 1024 * 1024 + 100u64;
    let buffer_offset = 64u64;
    let mut host = runtime
        .allocate(
            cpu,
            GpuMemoryPlacement::HostPageable,
            length + buffer_offset,
            64,
            GpuMemoryAccess::ReadWrite,
        )
        .expect("pageable host buffer");
    let before = runtime.stats().expect("stats").host_write_bytes;
    let report = runtime
        .stage_host_from_file(&host, buffer_offset, &file, file_offset, length)
        .expect("stage host from file");
    assert_eq!(report.buffer_id, host.info().unwrap().resource_id);
    assert_eq!(report.generation, host.info().unwrap().generation);
    assert_eq!(report.buffer_offset, buffer_offset);
    assert_eq!(report.file_offset, file_offset);
    assert_eq!(report.byte_length, length);
    assert_eq!(report.bytes_written, length);
    assert_eq!(
        report.chunks, 3,
        "2 MiB + 100 bytes spans three 1 MiB chunks"
    );
    assert!(!report.pinned);
    let after = runtime.stats().expect("stats").host_write_bytes;
    assert_eq!(after - before, length);

    let mut staged = vec![0u8; length as usize];
    host.read_host(buffer_offset, &mut staged)
        .expect("read staged bytes");
    assert_eq!(
        staged,
        &pattern[file_offset as usize..(file_offset + length) as usize]
    );

    // Zero length and out-of-bounds ranges are rejected before I/O.
    assert!(matches!(
        runtime.stage_host_from_file(&host, buffer_offset, &file, file_offset, 0),
        Err(GpuError::InvalidArgument(_))
    ));
    assert!(matches!(
        runtime.stage_host_from_file(&host, buffer_offset, &file, file_offset, length + 1),
        Err(GpuError::InvalidArgument(_))
    ));

    // Truncated file spanning two chunks: the completed first chunk remains
    // staged, then the read returns an explicit I/O error.
    let eof_path = temp_file("eof");
    let short_pattern: Vec<u8> = (0..(1024 * 1024 + 2))
        .map(|index| (index as u8).wrapping_mul(13).wrapping_add(5))
        .collect();
    std::fs::write(&eof_path, &short_pattern).expect("write short file");
    let short = std::fs::File::open(&eof_path).expect("open short file");
    let eof_buffer = runtime
        .allocate(
            cpu,
            GpuMemoryPlacement::HostPageable,
            (1024 * 1024 + 8) as u64,
            64,
            GpuMemoryAccess::ReadWrite,
        )
        .expect("EOF staging buffer");
    let error = runtime
        .stage_host_from_file(&eof_buffer, 0, &short, 0, (1024 * 1024 + 8) as u64)
        .expect_err("short file must fail");
    assert!(matches!(error, GpuError::Io(_)), "{error:?}");
    let mut partial = vec![0u8; 1024 * 1024 + 8];
    eof_buffer
        .read_host(0, &mut partial)
        .expect("partial staged bytes");
    assert_eq!(&partial[..1024 * 1024], &short_pattern[..1024 * 1024]);
    assert_eq!(&partial[1024 * 1024..], &[0u8; 8]);

    // Buffers from a different runtime are rejected.
    let (other_runtime, other_cpu) = cpu_runtime();
    let other = other_runtime
        .allocate(
            other_cpu,
            GpuMemoryPlacement::HostPageable,
            64,
            64,
            GpuMemoryAccess::ReadWrite,
        )
        .expect("other runtime buffer");
    assert!(matches!(
        runtime.stage_host_from_file(&other, 0, &file, 0, 16),
        Err(GpuError::InvalidArgument(_))
    ));

    host.release().expect("release host");
    let _ = std::fs::remove_file(path);
    let _ = std::fs::remove_file(eof_path);
}

#[test]
fn event_fence_and_transfer_wait_timeout_contracts() {
    let (runtime, cpu) = cpu_runtime();
    let default_stream = runtime.default_stream(cpu).expect("default stream");

    let unrecorded = runtime.create_event(cpu).expect("create event");
    assert_eq!(unrecorded.query().unwrap(), GpuEventState::NeverRecorded);
    assert!(matches!(
        unrecorded.wait_timeout(Duration::from_millis(1)),
        Err(GpuError::InvalidState(_))
    ));
    unrecorded
        .record(&default_stream)
        .expect("record event on default stream");
    unrecorded
        .wait_timeout(Duration::from_secs(2))
        .expect("recorded CPU event completes");

    let fence = default_stream.record_fence().expect("record fence");
    fence
        .wait_timeout(Duration::from_secs(2))
        .expect("fence wait_timeout");

    let user_stream = runtime
        .create_stream(cpu, GpuStreamKind::Transfer)
        .expect("user stream");
    let user_fence = user_stream.record_fence().expect("user fence");
    user_fence
        .wait_timeout(Duration::from_secs(2))
        .expect("user fence wait_timeout");

    let source = runtime
        .allocate(
            cpu,
            GpuMemoryPlacement::HostPageable,
            128,
            64,
            GpuMemoryAccess::ReadWrite,
        )
        .expect("source buffer");
    let destination = runtime
        .allocate(
            cpu,
            GpuMemoryPlacement::HostPageable,
            128,
            64,
            GpuMemoryAccess::ReadWrite,
        )
        .expect("destination buffer");
    source.write_host(0, &[9u8; 128]).expect("write source");
    let transfer = runtime
        .submit_transfer(
            &user_stream,
            GpuTransferRequest::between(&source, 0, &destination, 0, 128),
        )
        .expect("submit transfer");
    let report = transfer
        .wait_timeout(Duration::from_secs(2))
        .expect("transfer wait_timeout");
    assert!(report.completed);
    assert_eq!(report.byte_length, 128);
    let mut copied = vec![0u8; 128];
    destination.read_host(0, &mut copied).unwrap();
    assert_eq!(copied, vec![9u8; 128]);
    // Completed transfer cancel returns its report without error.
    let cancelled = transfer.cancel().expect("completed transfer cancel");
    assert!(cancelled.completed);

    // Non-CUDA sessions truthfully report no explicit event interop and reject
    // CUDA-only fence recording.
    let session = runtime.open_ggml_backend(cpu).expect("CPU ggml session");
    assert!(!session.resource_contract().explicit_cuda_event_interop);
    assert!(matches!(
        session.record_completion_fence(),
        Err(GpuError::Unsupported(_))
    ));
    assert!(matches!(
        session.record_cuda_event(&unrecorded),
        Err(GpuError::Unsupported(_))
    ));
    assert!(matches!(
        session.wait_for_cuda_event(&unrecorded),
        Err(GpuError::Unsupported(_))
    ));
    assert!(matches!(
        session.wait_for_fence(&fence),
        Err(GpuError::Unsupported(_))
    ));

    let mut user_stream = user_stream;
    user_stream.release().expect("release user stream");
    let mut source = source;
    source.release().expect("release source");
    let mut destination = destination;
    destination.release().expect("release destination");
    runtime.shutdown().expect("runtime shutdown");
}

#[test]
fn transfer_accounting_promotes_bytes_only_after_completion_proof() {
    let (runtime, cpu) = cpu_runtime();
    let source = runtime
        .allocate(
            cpu,
            GpuMemoryPlacement::HostPageable,
            256,
            64,
            GpuMemoryAccess::ReadWrite,
        )
        .expect("source");
    let destination = runtime
        .allocate(
            cpu,
            GpuMemoryPlacement::HostPageable,
            256,
            64,
            GpuMemoryAccess::ReadWrite,
        )
        .expect("destination");
    source.write_host(0, &[0x5au8; 256]).expect("write source");
    let stream = runtime.default_stream(cpu).expect("default stream");
    let before = runtime.transfer_accounting().expect("accounting before");
    // Rejected validation leaves completion accounting untouched.
    assert!(matches!(
        runtime.submit_transfer(
            &stream,
            GpuTransferRequest::between(&source, 0, &destination, 0, 0),
        ),
        Err(GpuError::InvalidArgument(_))
    ));
    assert_eq!(runtime.transfer_accounting().unwrap(), before);
    let transfer = runtime
        .submit_transfer(
            &stream,
            GpuTransferRequest::between(&source, 0, &destination, 0, 256),
        )
        .expect("H2H transfer");
    assert!(transfer.wait().expect("wait").completed);
    let after = runtime.transfer_accounting().expect("accounting after");
    assert_eq!(after.submitted_operations, before.submitted_operations + 1);
    assert_eq!(after.submitted_bytes, before.submitted_bytes + 256);
    assert_eq!(after.completed_operations, before.completed_operations + 1);
    assert_eq!(after.completed_bytes, before.completed_bytes + 256);
    assert_eq!(after.failed_operations, before.failed_operations);
    assert_eq!(after.failed_bytes, before.failed_bytes);
    assert_eq!(after.unknown_bytes, before.unknown_bytes);
    assert_eq!(after.inflight_operations, before.inflight_operations);
    let mut copied = [0u8; 256];
    destination
        .read_host(0, &mut copied)
        .expect("read destination");
    assert_eq!(copied, [0x5au8; 256]);
}

#[test]
fn cpu_context_rejects_cuda_event_interop_truthfully() {
    // This must hold on both CPU-only and CUDA-enabled native builds: a
    // CPU-loaded context can still have a CUDA scheduler compute entry in the
    // native memory breakdown, but it is not a CUDA context for event interop.
    set_log_quiet(true);
    let (runtime, cpu) = cpu_runtime();
    let path = support::fixture_path("FORGE_TEST_MODEL", support::TINY_LLAMA);
    let model = Model::load(&path).expect("load tiny CPU model");
    let mut options = ContextOptions::default();
    options.n_ctx = 64;
    options.n_threads = 1;
    options.n_batch = 16;
    options.n_ubatch = 16;
    options.n_seq_max = 1;
    let context = Context::open(&model, &options).expect("open CPU context");

    let event = runtime.create_event(cpu).expect("create event");
    assert!(matches!(
        context.cuda_record_event(&event),
        Err(GpuError::Unsupported(_))
    ));
    assert!(matches!(
        context.cuda_wait_for_event(&event),
        Err(GpuError::Unsupported(_))
    ));
    assert!(matches!(
        context.cuda_record_completion_fence(&runtime, cpu),
        Err(GpuError::Unsupported(_))
    ));
    let default_stream = runtime.default_stream(cpu).expect("default stream");
    let fence = default_stream.record_fence().expect("record fence");
    assert!(matches!(
        context.cuda_wait_for_fence(&fence),
        Err(GpuError::Unsupported(_))
    ));

    // Tensor handle cloning is internal-only; verify the public tensor API
    // remains unaffected by R13 by executing one ordinary elementwise op.
    let backend = forge_core::Backend::open_cpu().expect("CPU backend");
    let a = Tensor::from_f32(&backend, &[4], &[1.0, 2.0, 3.0, 4.0]).expect("tensor");
    let b = forge_core::add(&a, &a).expect("add");
    assert_eq!(b.to_vec_f32().expect("to_vec"), vec![2.0, 4.0, 6.0, 8.0]);
}
