//! R15 native operation safety contract.
//!
//! This module defines bounded failure records, health observations and the
//! process-wide terminal GPU safety latch. The latch is an admission gate and
//! diagnostic state only; it never owns resources. Native resources and leases
//! remain owned by their existing R12.0 staging runtime or
//! `NativeStreamingRegistry` owners.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use forge_staging::gpu_driver as raw;

use super::{c_char_array_string, GpuDeviceId, GpuError};

/// Version of the R15 native operation safety contract.
pub const GPU_SAFETY_CONTRACT_VERSION: u32 = 1;

/// Maximum UTF-8 byte length of a bounded failure message.
pub const GPU_FAILURE_MESSAGE_MAX_BYTES: usize = 256;

/// Classification of a native safety failure.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum GpuFailureCause {
    EventNotRecorded,
    CudaDriver { code: i32 },
    DeviceUnavailable,
    ContextUnavailable,
    NativeStatus { status: i32 },
    Unknown,
}

/// Native boundary that produced a failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GpuFailureSource {
    StagingRuntime,
    CudaDriver,
    GgmlBackend,
    ContextGraph,
    Unknown,
}

/// Bounded diagnostic record for one safety failure.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct GpuFailure {
    pub contract_version: u32,
    pub cause: GpuFailureCause,
    pub source: GpuFailureSource,
    /// Human-readable detail, bounded to `GPU_FAILURE_MESSAGE_MAX_BYTES`.
    pub message: String,
    pub observed_at_ns: u64,
    pub fault_epoch: u64,
}

/// Health of a safety scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GpuScopeHealth {
    Healthy,
    Quarantined,
    Shutdown,
}

/// Recovery required after a failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GpuRecoveryRequirement {
    None,
    ProcessRestart,
}

/// Monotonic saturating safety counters for one scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct GpuFailureCounters {
    pub failures_observed: u64,
    pub operations_retained: u64,
    pub resources_quarantined: u64,
}

/// Safety state of one asynchronous operation handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GpuOperationSafetyState {
    InFlight,
    Completed,
    FailedRetained,
    /// The operation failed, but every affected output was proven restored to
    /// its exact pre-operation bytes and no native retention/quarantine is
    /// required. Added by the transactional paged-KV byte contract.
    FailedRolledBack,
}

/// Bounded safety observation for one asynchronous operation.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct GpuOperationObservation {
    pub contract_version: u32,
    pub state: GpuOperationSafetyState,
    pub failure: Option<GpuFailure>,
    pub affected_resources: u32,
    pub retained_operation_leases: u32,
    pub retained_read_leases: u32,
    pub retained_write_leases: u32,
    pub retained_tensors: u32,
    pub retained_transfer_operations: u32,
    pub recovery: GpuRecoveryRequirement,
}

/// Safety observation for one resource id/generation.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct GpuResourceSafetyObservation {
    pub contract_version: u32,
    pub resource_id: u64,
    pub resource_generation: u64,
    pub quarantined: bool,
    pub fault_epoch: u64,
    pub failure: Option<GpuFailure>,
}

/// Safety observation for one runtime device.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct GpuDeviceSafetyObservation {
    pub contract_version: u32,
    pub device: GpuDeviceId,
    pub health: GpuScopeHealth,
    pub recovery: GpuRecoveryRequirement,
    pub fault_epoch: u64,
    pub failure: Option<GpuFailure>,
    pub active_operations: u32,
    pub quarantined_operations: u32,
    pub quarantined_resources: u32,
    pub can_accept_work: bool,
    pub can_shutdown: bool,
    pub counters: GpuFailureCounters,
}

/// Aggregate safety observation for one runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct GpuRuntimeSafetyObservation {
    pub contract_version: u32,
    pub health: GpuScopeHealth,
    pub recovery: GpuRecoveryRequirement,
    pub fault_epoch: u64,
    pub failure: Option<GpuFailure>,
    pub devices_total: u32,
    pub devices_healthy: u32,
    pub devices_quarantined: u32,
    pub active_operations: u32,
    pub quarantined_operations: u32,
    pub quarantined_resources: u32,
    pub active_sessions: u32,
    pub external_streaming_guards: u32,
    pub can_accept_work: bool,
    pub can_shutdown: bool,
    pub counters: GpuFailureCounters,
}

/// Safety observation for one ggml backend session.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct GpuGgmlSessionSafetyObservation {
    pub contract_version: u32,
    pub device: GpuDeviceId,
    pub health: GpuScopeHealth,
    pub recovery: GpuRecoveryRequirement,
    pub fault_epoch: u64,
    pub failure: Option<GpuFailure>,
    pub active_operations: u32,
    pub quarantined_operations: u32,
    pub can_accept_work: bool,
    pub can_synchronize: bool,
    pub can_drop_cleanly: bool,
    pub counters: GpuFailureCounters,
}

/// Safety observation for one native streaming store/session.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct GpuStreamingSafetyObservation {
    pub contract_version: u32,
    pub health: GpuScopeHealth,
    pub recovery: GpuRecoveryRequirement,
    pub fault_epoch: u64,
    pub failure: Option<GpuFailure>,
    pub live_resources: u32,
    pub quarantined_resources: u32,
    pub retained_operations: u32,
    pub can_accept_work: bool,
    pub can_shutdown: bool,
    pub counters: GpuFailureCounters,
}

/// Safety observation for one native context.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct GpuContextSafetyObservation {
    pub contract_version: u32,
    pub context_id: u64,
    pub health: GpuScopeHealth,
    pub recovery: GpuRecoveryRequirement,
    pub fault_epoch: u64,
    pub failure: Option<GpuFailure>,
    pub quarantined_gpu_scopes: u32,
    pub can_decode: bool,
    pub can_destroy_cleanly: bool,
    pub counters: GpuFailureCounters,
}

/// Safety observation for one model instance.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct GpuModelSafetyObservation {
    pub contract_version: u32,
    pub instance_id: u64,
    pub health: GpuScopeHealth,
    pub recovery: GpuRecoveryRequirement,
    pub fault_epoch: u64,
    pub failure: Option<GpuFailure>,
    pub quarantined_contexts: u32,
    pub can_open_context: bool,
    pub can_mutate_mappings: bool,
    pub can_destroy_cleanly: bool,
    pub counters: GpuFailureCounters,
}

/// Process-wide terminal GPU safety observation.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct GpuProcessSafetyObservation {
    pub contract_version: u32,
    pub restart_required: bool,
    pub fault_epoch: u64,
    pub failure: Option<GpuFailure>,
    pub counters: GpuFailureCounters,
}

/// Truncate a message to at most [`GPU_FAILURE_MESSAGE_MAX_BYTES`] bytes on
/// a valid UTF-8 character boundary.
pub(crate) fn bounded_message(message: &str) -> String {
    if message.len() <= GPU_FAILURE_MESSAGE_MAX_BYTES {
        return message.to_string();
    }
    let mut end = GPU_FAILURE_MESSAGE_MAX_BYTES;
    while end > 0 && !message.is_char_boundary(end) {
        end -= 1;
    }
    message[..end].to_string()
}

fn now_unix_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0)
}

static NEXT_FAULT_EPOCH: AtomicU64 = AtomicU64::new(1);
static PROCESS_LATCHED: AtomicBool = AtomicBool::new(false);
static PROCESS_FAILURES: AtomicU64 = AtomicU64::new(0);
static PROCESS_RETAINED_OPERATIONS: AtomicU64 = AtomicU64::new(0);
static PROCESS_QUARANTINED_RESOURCES: AtomicU64 = AtomicU64::new(0);
static PROCESS_LAST_FAILURE: Mutex<Option<GpuFailure>> = Mutex::new(None);

fn next_epoch() -> u64 {
    NEXT_FAULT_EPOCH.fetch_add(1, Ordering::AcqRel)
}

fn saturating_add(counter: &AtomicU64, amount: u64) {
    let mut current = counter.load(Ordering::Acquire);
    loop {
        let next = current.saturating_add(amount);
        match counter.compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => break,
            Err(observed) => current = observed,
        }
    }
}

/// Build one bounded failure record with a fresh monotonic fault epoch.
pub(crate) fn new_failure(
    cause: GpuFailureCause,
    source: GpuFailureSource,
    message: &str,
) -> GpuFailure {
    GpuFailure {
        contract_version: GPU_SAFETY_CONTRACT_VERSION,
        cause,
        source,
        message: bounded_message(message),
        observed_at_ns: now_unix_ns(),
        fault_epoch: next_epoch(),
    }
}

/// Classify a Rust GPU error without losing its source and bounded message.
pub(crate) fn failure_from_error(
    error: &GpuError,
    source: GpuFailureSource,
    cuda_code: Option<i32>,
) -> GpuFailure {
    let cause = match error {
        GpuError::Cuda(_) => match cuda_code {
            Some(code) => GpuFailureCause::CudaDriver { code },
            None => GpuFailureCause::NativeStatus {
                status: error.status_code(),
            },
        },
        GpuError::DeviceUnavailable(_) => GpuFailureCause::DeviceUnavailable,
        GpuError::DeviceNotInitialized(_) => GpuFailureCause::ContextUnavailable,
        GpuError::InvalidState(message)
            if message.contains("event was not recorded")
                || message.contains("event has not been recorded") =>
        {
            GpuFailureCause::EventNotRecorded
        }
        _ => GpuFailureCause::Unknown,
    };
    new_failure(cause, source, &error.to_string())
}

/// Latch the terminal process-wide GPU safety state. The latch has no reset.
/// A repeated call after the latch is already set is a no-op so counters and
/// the first failure record are never double-counted.
pub(crate) fn latch_process(
    failure: &GpuFailure,
    retained_operations: u64,
    resources: u64,
) -> bool {
    if PROCESS_LATCHED.swap(true, Ordering::AcqRel) {
        return false;
    }
    saturating_add(&PROCESS_FAILURES, 1);
    saturating_add(&PROCESS_RETAINED_OPERATIONS, retained_operations);
    saturating_add(&PROCESS_QUARANTINED_RESOURCES, resources);
    let mut last = PROCESS_LAST_FAILURE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if last.is_none() {
        *last = Some(failure.clone());
    }
    true
}

pub(crate) fn process_restart_required() -> bool {
    PROCESS_LATCHED.load(Ordering::Acquire)
}

/// Bounded process-wide safety snapshot. Read-only and never blocks on CUDA.
pub fn process_safety_observation() -> GpuProcessSafetyObservation {
    let last = PROCESS_LAST_FAILURE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone();
    let restart_required = process_restart_required();
    let epoch = last
        .as_ref()
        .map(|failure| failure.fault_epoch)
        .unwrap_or(0);
    GpuProcessSafetyObservation {
        contract_version: GPU_SAFETY_CONTRACT_VERSION,
        restart_required,
        fault_epoch: epoch,
        failure: last,
        counters: GpuFailureCounters {
            failures_observed: PROCESS_FAILURES.load(Ordering::Acquire),
            operations_retained: PROCESS_RETAINED_OPERATIONS.load(Ordering::Acquire),
            resources_quarantined: PROCESS_QUARANTINED_RESOURCES.load(Ordering::Acquire),
        },
    }
}

pub(crate) fn failure_from_raw(info: &raw::FgpuFailureInfo) -> Option<GpuFailure> {
    if info.fault_epoch == 0 && info.message[0] == 0 {
        return None;
    }
    let cause = match info.cause {
        raw::FGPU_FAILURE_EVENT_NOT_RECORDED => GpuFailureCause::EventNotRecorded,
        raw::FGPU_FAILURE_CUDA_DRIVER => GpuFailureCause::CudaDriver { code: info.status },
        raw::FGPU_FAILURE_DEVICE_UNAVAILABLE => GpuFailureCause::DeviceUnavailable,
        raw::FGPU_FAILURE_CONTEXT_UNAVAILABLE => GpuFailureCause::ContextUnavailable,
        raw::FGPU_FAILURE_NATIVE_STATUS => GpuFailureCause::NativeStatus {
            status: info.status,
        },
        _ => GpuFailureCause::Unknown,
    };
    let source = match info.source {
        raw::FGPU_FAILURE_SOURCE_STAGING_RUNTIME => GpuFailureSource::StagingRuntime,
        raw::FGPU_FAILURE_SOURCE_CUDA_DRIVER => GpuFailureSource::CudaDriver,
        raw::FGPU_FAILURE_SOURCE_GGML_BACKEND => GpuFailureSource::GgmlBackend,
        raw::FGPU_FAILURE_SOURCE_CONTEXT_GRAPH => GpuFailureSource::ContextGraph,
        _ => GpuFailureSource::Unknown,
    };
    Some(GpuFailure {
        contract_version: GPU_SAFETY_CONTRACT_VERSION,
        cause,
        source,
        message: bounded_message(&c_char_array_string(&info.message)),
        observed_at_ns: info.observed_ns,
        fault_epoch: info.fault_epoch,
    })
}

pub(crate) fn health_from_raw(health: u32) -> GpuScopeHealth {
    match health {
        raw::FGPU_SCOPE_QUARANTINED => GpuScopeHealth::Quarantined,
        raw::FGPU_SCOPE_SHUTDOWN => GpuScopeHealth::Shutdown,
        _ => GpuScopeHealth::Healthy,
    }
}

pub(crate) fn recovery_for_health(health: GpuScopeHealth) -> GpuRecoveryRequirement {
    match health {
        GpuScopeHealth::Quarantined => GpuRecoveryRequirement::ProcessRestart,
        _ if process_restart_required() => GpuRecoveryRequirement::ProcessRestart,
        _ => GpuRecoveryRequirement::None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_message_respects_byte_limit_and_utf8_boundaries() {
        let ascii = "x".repeat(GPU_FAILURE_MESSAGE_MAX_BYTES + 20);
        assert_eq!(bounded_message(&ascii).len(), GPU_FAILURE_MESSAGE_MAX_BYTES);

        let mut text = "a".repeat(GPU_FAILURE_MESSAGE_MAX_BYTES - 1);
        text.push('é'); // two-byte character that would cross the limit
        let bounded = bounded_message(&text);
        assert!(bounded.len() <= GPU_FAILURE_MESSAGE_MAX_BYTES);
        assert!(bounded.is_char_boundary(bounded.len()));
        assert!(std::str::from_utf8(bounded.as_bytes()).is_ok());
    }

    #[test]
    fn process_latch_preserves_cpu_context_and_blocks_gpu_model_load() {
        if std::env::var_os("FORGE_R15_CPU_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test exe");
            let status = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "gpu::safety::tests::process_latch_preserves_cpu_context_and_blocks_gpu_model_load",
                    "--nocapture",
                ])
                .env("FORGE_R15_CPU_CHILD", "1")
                .status()
                .expect("spawn child");
            assert!(
                status.success(),
                "child CPU-preservation test failed: {status}"
            );
            return;
        }
        let failure = new_failure(
            GpuFailureCause::CudaDriver { code: 700 },
            GpuFailureSource::CudaDriver,
            "child GPU fault",
        );
        assert!(latch_process(&failure, 1, 1));
        let fixture = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/gguf/tiny-llama.gguf");
        let model =
            super::super::super::Model::load(&fixture).expect("CPU model load after GPU latch");
        assert_eq!(
            model.safety_observation().health,
            GpuScopeHealth::Healthy,
            "CPU-only model must remain usable after a GPU-only quarantine"
        );
        let mut context = super::super::super::Context::open(
            &model,
            &super::super::super::ContextOptions::default(),
        )
        .expect("CPU context open after GPU latch");
        let mut batch = super::super::super::BatchBuilder::new(32);
        batch.push(1, 0, true).expect("batch push");
        let batch = batch.build().expect("batch build");
        context.decode(&batch).expect("CPU decode after GPU latch");
        let gpu_options = super::super::super::ModelOptions {
            gpu_layers: super::super::super::GpuLayers::Count(1),
            ..Default::default()
        };
        let error = super::super::super::Model::load_with_options(&fixture, &gpu_options)
            .expect_err("GPU model load must be refused after process latch");
        assert!(error.to_string().starts_with("context error: "), "{error}");

        // C4: public Backend/Graph/Plan execution stays usable for CPU, while
        // GPU backend opening/execution is refused by the process latch.
        use super::super::super::{add, enumerate_devices, Backend, DeviceType, Graph, Tensor};
        let cpu_info = enumerate_devices()
            .into_iter()
            .find(|device| device.device_type == DeviceType::Cpu)
            .expect("CPU device");
        let backend = Backend::open_device(&cpu_info).expect("CPU backend after GPU latch");
        let left = Tensor::from_f32(&backend, &[2], &[1.0, 2.0]).expect("CPU tensor");
        let right = Tensor::from_f32(&backend, &[2], &[2.0, 3.0]).expect("CPU tensor");
        let sum = add(&left, &right).expect("CPU eager op after GPU latch");
        assert_eq!(sum.to_vec_f32().expect("CPU download"), vec![3.0, 5.0]);
        let mut graph = Graph::with_capacity(16).expect("CPU graph");
        graph.add_output(&sum).expect("graph output");
        graph
            .compute(&backend)
            .expect("CPU graph compute after GPU latch");
        let plan = graph.plan(&backend).expect("CPU plan");
        plan.compute().expect("CPU plan compute after GPU latch");

        let mut fake_gpu = cpu_info.clone();
        fake_gpu.device_type = DeviceType::Gpu;
        fake_gpu.name = "FAKE_GPU".to_string();
        let error = Backend::open_device(&fake_gpu)
            .expect_err("GPU backend open must be refused after process latch");
        assert!(error.to_string().contains("quarantined"), "{error}");
        assert!(
            super::super::super::backend::ensure_device_execution_allowed(DeviceType::Gpu).is_err()
        );
        assert!(
            super::super::super::backend::ensure_device_execution_allowed(DeviceType::Cpu).is_ok()
        );
    }

    #[test]
    fn failure_epochs_are_monotonic_without_latching_process() {
        let first = new_failure(GpuFailureCause::Unknown, GpuFailureSource::Unknown, "first");
        let second = new_failure(
            GpuFailureCause::Unknown,
            GpuFailureSource::Unknown,
            "second",
        );
        assert!(second.fault_epoch > first.fault_epoch);
        assert_eq!(first.contract_version, GPU_SAFETY_CONTRACT_VERSION);
        assert!(!process_restart_required());
    }

    #[test]
    fn process_latch_is_terminal_in_child_process() {
        if std::env::var_os("FORGE_R15_LATCH_CHILD").is_some() {
            assert!(!process_restart_required());
            let failure = new_failure(
                GpuFailureCause::EventNotRecorded,
                GpuFailureSource::GgmlBackend,
                "child latch",
            );
            assert!(latch_process(&failure, 2, 3));
            assert!(process_restart_required());
            let observation = process_safety_observation();
            assert!(observation.restart_required);
            assert_eq!(observation.fault_epoch, failure.fault_epoch);
            assert_eq!(observation.failure.as_ref(), Some(&failure));
            assert_eq!(observation.counters.failures_observed, 1);
            assert_eq!(observation.counters.operations_retained, 2);
            assert_eq!(observation.counters.resources_quarantined, 3);
            // Repeated latches must not double-count.
            assert!(!latch_process(&failure, 2, 3));
            assert_eq!(process_safety_observation().counters.failures_observed, 1);
            // New GPU runtimes are refused after the process latch.
            assert!(matches!(
                super::super::GpuRuntime::new(),
                Err(GpuError::DeviceUnavailable(_))
            ));
            return;
        }
        let exe = std::env::current_exe().expect("test exe");
        let status = std::process::Command::new(exe)
            .args([
                "--exact",
                "gpu::safety::tests::process_latch_is_terminal_in_child_process",
                "--nocapture",
            ])
            .env("FORGE_R15_LATCH_CHILD", "1")
            .status()
            .expect("spawn child");
        assert!(status.success(), "child latch test failed: {status}");
        assert!(!process_restart_required());
    }

    #[test]
    fn native_quarantine_retains_resources_and_blocks_shutdown() {
        use super::super::{GpuBackend, GpuMemoryAccess, GpuMemoryPlacement, GpuRuntime};
        let runtime = GpuRuntime::new().expect("runtime");
        let cpu = runtime
            .devices()
            .expect("devices")
            .into_iter()
            .find(|device| device.backend == GpuBackend::Cpu)
            .expect("cpu")
            .id;
        let mut buffer = runtime
            .allocate(
                cpu,
                GpuMemoryPlacement::HostPageable,
                64,
                64,
                GpuMemoryAccess::ReadWrite,
            )
            .expect("buffer");
        let code =
            unsafe { raw::fgpu_test_force_device_quarantine(runtime.inner.handle, cpu.index()) };
        assert_eq!(code, raw::FGPU_OK);
        assert_eq!(
            runtime.device_safety(cpu).unwrap().health,
            GpuScopeHealth::Quarantined
        );
        assert!(buffer.safety().unwrap().quarantined);
        assert!(matches!(buffer.release(), Err(GpuError::Busy(_))));
        assert!(matches!(runtime.shutdown(), Err(GpuError::Busy(_))));
        assert!(matches!(
            runtime.initialize_device(cpu),
            Err(GpuError::DeviceUnavailable(_))
        ));
        let safety = runtime.safety_observation().unwrap();
        assert_eq!(safety.health, GpuScopeHealth::Quarantined);
        assert_eq!(safety.quarantined_resources, 1);
        assert!(!safety.can_shutdown);
        // The runtime is intentionally left in the native map when it drops;
        // no destructor frees the quarantined resource.
        drop(buffer);
        drop(runtime);
        assert!(!process_restart_required());
    }

    #[test]
    fn event_destroy_native_failure_latches_process_in_child() {
        if std::env::var_os("FORGE_R15_EVENT_DESTROY_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test exe");
            let status = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "gpu::safety::tests::event_destroy_native_failure_latches_process_in_child",
                    "--nocapture",
                ])
                .env("FORGE_R15_EVENT_DESTROY_CHILD", "1")
                .status()
                .expect("spawn child");
            assert!(
                status.success(),
                "child event-destroy latch test failed: {status}"
            );
            return;
        }
        use super::super::{GpuBackend, GpuRuntime};
        let runtime = GpuRuntime::new().expect("runtime");
        let cpu = runtime
            .devices()
            .expect("devices")
            .into_iter()
            .find(|device| device.backend == GpuBackend::Cpu)
            .expect("cpu")
            .id;
        let mut event = runtime.create_event(cpu).expect("event");
        let code =
            unsafe { raw::fgpu_test_force_device_quarantine(runtime.inner.handle, cpu.index()) };
        assert_eq!(code, raw::FGPU_OK);
        assert!(!process_restart_required());
        let error = event
            .destroy()
            .expect_err("quarantined event destruction must fail");
        assert!(
            matches!(error, GpuError::DeviceUnavailable(_)),
            "unexpected error: {error:?}"
        );
        let process = process_safety_observation();
        assert!(process.restart_required);
        assert!(process.failure.is_some());
        assert_eq!(
            process.failure.as_ref().map(|f| f.fault_epoch),
            Some(
                runtime
                    .safety_observation()
                    .expect("runtime safety")
                    .fault_epoch
            )
        );
        assert_eq!(process.counters.failures_observed, 1);
    }

    #[test]
    fn poll_quarantine_transition_latches_process_in_child() {
        if std::env::var_os("FORGE_R15_POLL_LATCH_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test exe");
            let status = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "gpu::safety::tests::poll_quarantine_transition_latches_process_in_child",
                    "--nocapture",
                ])
                .env("FORGE_R15_POLL_LATCH_CHILD", "1")
                .status()
                .expect("spawn child");
            assert!(status.success(), "child poll-latch test failed: {status}");
            return;
        }
        use super::super::{GpuBackend, GpuRuntime};
        let runtime = GpuRuntime::new().expect("runtime");
        let cpu = runtime
            .devices()
            .expect("devices")
            .into_iter()
            .find(|device| device.backend == GpuBackend::Cpu)
            .expect("cpu")
            .id;
        let code =
            unsafe { raw::fgpu_test_force_device_quarantine(runtime.inner.handle, cpu.index()) };
        assert_eq!(code, raw::FGPU_OK);
        assert!(!process_restart_required());
        // A wrapper that observed a healthy runtime before its native call and
        // finds it quarantined afterwards must latch the process even when the
        // native call itself returns success (poll-driven quarantine).
        assert!(runtime.inner.latch_observed_native_quarantine(0));
        assert!(process_restart_required());
        assert_eq!(process_safety_observation().counters.failures_observed, 1);
    }

    #[test]
    #[ignore = "requires CUDA-enabled native build, CUDA runtime libs and a physical GPU"]
    fn cuda_failed_operation_timestamp_is_wall_clock_not_submit_time_in_child() {
        if std::env::var_os("FORGE_R15_CUDA_OP_TIMESTAMP_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test exe");
            let status = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "gpu::safety::tests::cuda_failed_operation_timestamp_is_wall_clock_not_submit_time_in_child",
                    "--ignored",
                    "--nocapture",
                ])
                .env("FORGE_R15_CUDA_OP_TIMESTAMP_CHILD", "1")
                .status()
                .expect("spawn child");
            assert!(
                status.success(),
                "child CUDA timestamp test failed: {status}"
            );
            return;
        }
        use super::super::{
            GpuBackend, GpuMemoryAccess, GpuMemoryPlacement, GpuRuntime, GpuStreamKind,
            GpuTransferEndpoint, GpuTransferRequest,
        };
        let runtime = GpuRuntime::new().expect("runtime");
        let cuda = runtime
            .devices()
            .expect("devices")
            .into_iter()
            .find(|device| device.backend == GpuBackend::Cuda)
            .expect("CUDA device")
            .id;
        let cuda = runtime.initialize_device(cuda).expect("initialize CUDA").id;
        let source = runtime
            .allocate(
                cuda,
                GpuMemoryPlacement::DeviceLocal,
                64,
                64,
                GpuMemoryAccess::ReadWrite,
            )
            .expect("source allocation");
        let destination = runtime
            .allocate(
                cuda,
                GpuMemoryPlacement::DeviceLocal,
                64,
                64,
                GpuMemoryAccess::ReadWrite,
            )
            .expect("destination allocation");
        let stream = runtime
            .create_stream(cuda, GpuStreamKind::Transfer)
            .expect("transfer stream");
        let transfer = runtime
            .submit_transfer(
                &stream,
                GpuTransferRequest::new(
                    GpuTransferEndpoint::buffer(&source, 0),
                    GpuTransferEndpoint::buffer(&destination, 0),
                    64,
                ),
            )
            .expect("async D2D transfer");
        let submit_ns = transfer.initial_report().submit_ns;
        let code =
            unsafe { raw::fgpu_test_force_device_quarantine(runtime.inner.handle, cuda.index()) };
        assert_eq!(code, raw::FGPU_OK);
        let error = transfer
            .query()
            .expect_err("quarantined operation query must fail");
        assert!(matches!(error, GpuError::Cuda(_)), "{error:?}");
        // The failed operation's diagnostic must not carry a stale raw CUDA
        // error code when the failure cause is not a CUDA driver error.
        assert_eq!(unsafe { raw::fgpu_last_cuda_result() }, 0);
        let observation = transfer.safety().expect("operation safety");
        assert_eq!(observation.state, GpuOperationSafetyState::FailedRetained);
        let failure = observation.failure.expect("failure record");
        assert_ne!(failure.observed_at_ns, submit_ns);
        assert!(
            failure.observed_at_ns > 1_000_000_000_000_000_000,
            "operation failure timestamp must be wall-clock Unix nanoseconds"
        );
        assert!(process_safety_observation().restart_required);
    }
}
