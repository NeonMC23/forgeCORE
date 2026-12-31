//! FC-ASYNC-01 provider-owned asynchronous expert-transfer job primitive.
//!
//! This module is an additive, versioned contract above the R12.0 GPU runtime
//! transfer/stream/event primitives. It accepts only an owned, runtime-minted
//! `HostPinned` source and an owned `DeviceLocal` destination on the same
//! runtime/device, retains both exact handles and generations for the full
//! asynchronous interval, submits on a provider-owned transfer stream,
//! records a provider-owned completion fence, and exposes targeted completion
//! observation with idempotent terminal snapshots.
//!
//! Submission is never completion. Timeout returns `NotReady` and leaves the
//! job pending and retained. Pending cancellation returns
//! `CancellationUnsupported` and changes nothing. Any post-submission failure
//! is `FailedRetained`: all ownership is retained, the process safety latch is
//! armed, and no destructor frees potentially referenced GPU memory.
//!
//! The initial contract scope is H2D only (owned pinned host -> owned device
//! buffer). Borrowed [`super::GpuExternalHostBuffer`] registrations, device
//! views, D2H/D2D/H2H jobs and caller-supplied raw streams are excluded. No
//! scheduler, prefetch policy, publication/binding or overlap claim is made.

use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::Ordering;
use std::sync::MutexGuard;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use forge_staging::gpu_driver as raw;

use crate::gpu::cancellation::{
    GpuCancellableSubmission, GpuCancellationCommit, GpuCancellationOutcome, GpuCancellationRequest,
};
use crate::gpu::safety::{
    self, GpuFailure, GpuFailureSource, GpuOperationObservation, GpuOperationSafetyState,
    GpuRecoveryRequirement,
};
use crate::gpu::{
    GpuBackend, GpuBuffer, GpuDeviceId, GpuError, GpuMemoryAccess, GpuMemoryOwnership,
    GpuMemoryPlacement, GpuResourceFence, GpuResourceId, GpuRuntime, GpuStream, GpuStreamKind,
    GpuTransfer, GpuTransferDirection, GpuTransferReport, GpuTransferRequest, RuntimeInner,
};

/// Version of the additive FC-ASYNC-01 asynchronous expert-transfer contract.
pub const GPU_EXPERT_TRANSFER_CONTRACT_VERSION: u32 = 1;

/// Version of the additive provider observation contract for expert-transfer
/// lifetime/phase accounting and retained-failure recovery (FC-N3.5-01).
pub const GPU_EXPERT_TRANSFER_OBSERVATION_CONTRACT_VERSION: u32 = 1;

/// Maximum number of terminal transfer-job metadata records retained by a
/// runtime. Retained records are metadata only and never own resources.
pub const MAX_EXPERT_TRANSFER_HISTORY: usize = 64;

fn now_unix_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0)
}

fn saturating_add(value: &mut u64, amount: u64) {
    *value = value.saturating_add(amount);
}

/// Provider-bound identity of one transfer job.
///
/// `runtime_epoch` distinguishes runtime incarnations in the same process;
/// `(job_id, job_generation)` identifies the job within that runtime and lets
/// history lookup reject stale/ab-used identity observations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GpuExpertTransferJobId {
    pub runtime_epoch: u64,
    pub job_id: u64,
    pub job_generation: u64,
}

/// Terminal/pending state of an expert-transfer job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuExpertTransferState {
    /// Submission accepted; completion is not proven and resources are retained.
    Pending,
    /// Completion proof obtained from the native transfer report and the
    /// provider completion fence. Completion-associated retentions are released
    /// exactly once.
    Completed,
    /// Post-submission failure/uncertainty. All ownership remains retained and
    /// the process safety latch requires a restart.
    FailedRetained,
}

/// Capability declaration of the FC-ASYNC-01 job class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GpuExpertTransferCapabilities {
    pub contract_version: u32,
    pub host_to_device: bool,
    pub device_to_host: bool,
    pub device_to_device: bool,
    pub host_to_host: bool,
    pub in_flight_cancellation: bool,
    pub provider_owned_stream: bool,
    pub provider_owned_completion_fence: bool,
    pub borrowed_host_source: bool,
    pub bounded_history_capacity: usize,
}

/// Immutable snapshot of one job's identity, state and accounting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuExpertTransferSnapshot {
    pub contract_version: u32,
    pub job_id: GpuExpertTransferJobId,
    pub state: GpuExpertTransferState,
    pub device: GpuDeviceId,
    pub source_resource_id: GpuResourceId,
    pub source_generation: u64,
    pub source_offset: u64,
    pub destination_resource_id: GpuResourceId,
    pub destination_generation: u64,
    pub destination_offset: u64,
    pub byte_length: u64,
    pub direction: GpuTransferDirection,
    pub stream_id: u64,
    pub native_operation_id: u64,
    pub completion_event_id: u64,
    /// Wall-clock submission timestamp in nanoseconds since the Unix epoch.
    pub submitted_ns: u64,
    /// Wall-clock terminal-observation timestamp in nanoseconds since Unix epoch.
    pub terminal_ns: Option<u64>,
    pub wait_ns: u64,
    pub duration_ns: u64,
    /// Bytes accepted for asynchronous transfer.
    pub submitted_bytes: u64,
    /// Bytes proven complete. Always `0` until completion proof, then the full
    /// requested length; a CUDA copy has no partial byte-progress contract.
    pub completed_bytes: u64,
    /// Bytes belonging to a failed-retained job (full length, never partial).
    pub failed_bytes: u64,
    /// Bytes whose completion was not proven as either completed or failed.
    /// Currently `0` for live handles; retained in the contract for explicit
    /// unknown-outcome accounting.
    pub unknown_bytes: u64,
    /// Submitted bytes still in flight while state is pending.
    pub inflight_bytes: u64,
    pub source_retained: bool,
    pub destination_retained: bool,
    pub retentions_released: bool,
    pub failure: Option<GpuFailure>,
}

/// Bounded per-runtime job accounting and history counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GpuExpertTransferStats {
    pub contract_version: u32,
    pub submitted_jobs: u64,
    pub submitted_bytes: u64,
    pub completed_jobs: u64,
    pub completed_bytes: u64,
    pub failed_jobs: u64,
    pub failed_bytes: u64,
    pub unknown_bytes: u64,
    pub inflight_jobs: u64,
    /// Pending plus failed-retained jobs whose retentions remain unresolved.
    pub unresolved_jobs: u64,
    /// Failed jobs retained until process restart.
    pub retained_failed_jobs: u64,
    pub history_capacity: usize,
    pub history_entries: usize,
    pub history_evictions: u64,
}

/// Lifetime accounting and retained-failure observation for one runtime's
/// expert-transfer jobs.
///
/// Unlike [`GpuExpertTransferStats`], which is preserved unchanged for
/// compatibility, this observation distinguishes lifetime provider-reported
/// wait/duration totals from the sum over the bounded history window. Lifetime
/// totals include terminal jobs whose history entry was later evicted and are
/// monotonically accumulated (saturating) for the lifetime of this runtime
/// epoch; they are never reset by history eviction or runtime observation.
/// `history_*_total` values are computed from the current bounded history only
/// and therefore decrease when entries are evicted.
///
/// `provider_wait_ns` and `provider_duration_ns` are the native provider
/// report values already carried by each terminal snapshot (`wait_ns` and
/// `duration_ns`); they are not wall-clock timestamps. `queue_ns`, `copy_ns`
/// and `completion_wait_ns` splits that the native provider cannot isolate are
/// exposed as explicit `None` on [`GpuExpertTransferPhaseObservation`], never
/// inferred.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct GpuExpertTransferLifetimeObservation {
    pub contract_version: u32,
    pub runtime_epoch: u64,
    pub submitted_jobs: u64,
    pub submitted_bytes: u64,
    pub completed_jobs: u64,
    pub completed_bytes: u64,
    pub failed_jobs: u64,
    pub failed_bytes: u64,
    pub unknown_bytes: u64,
    pub inflight_jobs: u64,
    pub unresolved_jobs: u64,
    /// Failed jobs whose ownership is retained until process restart.
    pub retained_failed_jobs: u64,
    /// Recovery required for retained failed jobs (`ProcessRestart` when any
    /// retained failure exists, otherwise `None`).
    pub retained_failure_recovery: GpuRecoveryRequirement,
    /// Always false under the current fail-closed contract: retained failed
    /// jobs cannot be cleared or recovered without restarting the process.
    pub retained_failure_cleanup_supported: bool,
    /// Sum of provider-reported wait times over all terminal jobs in this
    /// runtime epoch, including entries evicted from bounded history.
    pub lifetime_wait_ns_total: u64,
    /// Sum of provider-reported operation durations over all terminal jobs in
    /// this runtime epoch, including entries evicted from bounded history.
    pub lifetime_duration_ns_total: u64,
    pub history_capacity: usize,
    pub history_entries: usize,
    pub history_evictions: u64,
    /// Sum of wait times over currently retained bounded-history entries only.
    pub history_wait_ns_total: u64,
    /// Sum of durations over currently retained bounded-history entries only.
    pub history_duration_ns_total: u64,
}

/// Per-job provider phase observation.
///
/// The native expert-transfer backend reports a wait duration (`wait_ns`) and
/// an operation duration (`duration_ns`), but does not expose separate queue
/// time or an independent completion-wait split. Those unavailable phases are
/// explicit `None`; `copy_ns` is populated from the provider operation duration
/// and `completion_wait_ns` from the provider wait duration only after completion
/// is proven. A pending or failed-retained job exposes `None` for completion
/// phases and retains its raw current snapshot values via
/// [`GpuExpertTransferJob::snapshot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct GpuExpertTransferPhaseObservation {
    pub contract_version: u32,
    pub job_id: GpuExpertTransferJobId,
    pub state: GpuExpertTransferState,
    /// Always `None`: native provider does not expose a queue-entry interval.
    pub queue_ns: Option<u64>,
    /// Provider operation elapsed interval for a completed job; `None` otherwise.
    pub copy_ns: Option<u64>,
    /// Provider completion-wait interval for a completed job; `None` otherwise.
    pub completion_wait_ns: Option<u64>,
    /// Raw provider wait value stored on the terminal snapshot.
    pub provider_wait_ns: u64,
    /// Raw provider duration value stored on the terminal snapshot.
    pub provider_duration_ns: u64,
}

/// Internal runtime state shared by the job handles, history and shutdown gate.
pub(crate) struct ExpertTransferRuntimeState {
    history: VecDeque<GpuExpertTransferSnapshot>,
    submitted_jobs: u64,
    submitted_bytes: u64,
    completed_jobs: u64,
    completed_bytes: u64,
    failed_jobs: u64,
    failed_bytes: u64,
    unknown_bytes: u64,
    inflight_jobs: u64,
    retained_failed_jobs: u64,
    history_evictions: u64,
    lifetime_wait_ns_total: u64,
    lifetime_duration_ns_total: u64,
}

impl ExpertTransferRuntimeState {
    pub(crate) fn new() -> Self {
        Self {
            history: VecDeque::with_capacity(MAX_EXPERT_TRANSFER_HISTORY),
            submitted_jobs: 0,
            submitted_bytes: 0,
            completed_jobs: 0,
            completed_bytes: 0,
            failed_jobs: 0,
            failed_bytes: 0,
            unknown_bytes: 0,
            inflight_jobs: 0,
            retained_failed_jobs: 0,
            history_evictions: 0,
            lifetime_wait_ns_total: 0,
            lifetime_duration_ns_total: 0,
        }
    }

    fn push_history(&mut self, snapshot: GpuExpertTransferSnapshot) {
        if self.history.len() >= MAX_EXPERT_TRANSFER_HISTORY {
            self.history.pop_front();
            saturating_add(&mut self.history_evictions, 1);
        }
        self.history.push_back(snapshot);
    }
}

fn lock_job_state(inner: &RuntimeInner) -> MutexGuard<'_, ExpertTransferRuntimeState> {
    inner
        .expert_transfer_state
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

impl RuntimeInner {
    fn begin_expert_transfer_submission(&self) -> Result<(), GpuError> {
        self.with_handle(|_| (raw::FGPU_OK, ()))?;
        self.unresolved_transfer_jobs.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    fn decrement_unresolved_transfer_jobs(&self) -> bool {
        let mut current = self.unresolved_transfer_jobs.load(Ordering::Acquire);
        loop {
            if current == 0 {
                return false;
            }
            match self.unresolved_transfer_jobs.compare_exchange_weak(
                current,
                current - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(observed) => current = observed,
            }
        }
    }

    fn abort_expert_transfer_submission(&self) {
        let _ = self.decrement_unresolved_transfer_jobs();
    }

    fn allocate_expert_transfer_identity(&self) -> Result<GpuExpertTransferJobId, GpuError> {
        self.with_handle(|_| (raw::FGPU_OK, ()))?;
        let mut current = self.next_transfer_job_id.load(Ordering::Acquire);
        let job_id = loop {
            if current == 0 || current == u64::MAX {
                return Err(GpuError::Busy(
                    "expert transfer job identity space exhausted".to_string(),
                ));
            }
            match self.next_transfer_job_id.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break current,
                Err(observed) => current = observed,
            }
        };
        Ok(GpuExpertTransferJobId {
            runtime_epoch: self.runtime_epoch(),
            job_id,
            job_generation: 1,
        })
    }

    fn record_expert_transfer_submitted(&self, bytes: u64) {
        let mut state = lock_job_state(self);
        saturating_add(&mut state.submitted_jobs, 1);
        saturating_add(&mut state.submitted_bytes, bytes);
        saturating_add(&mut state.inflight_jobs, 1);
    }

    fn complete_expert_transfer(&self, snapshot: GpuExpertTransferSnapshot) {
        let mut state = lock_job_state(self);
        if state.inflight_jobs > 0 {
            state.inflight_jobs -= 1;
        }
        saturating_add(&mut state.completed_jobs, 1);
        saturating_add(&mut state.completed_bytes, snapshot.completed_bytes);
        saturating_add(&mut state.lifetime_wait_ns_total, snapshot.wait_ns);
        saturating_add(&mut state.lifetime_duration_ns_total, snapshot.duration_ns);
        state.push_history(snapshot);
        let _ = self.decrement_unresolved_transfer_jobs();
    }

    fn fail_expert_transfer(&self, snapshot: GpuExpertTransferSnapshot) {
        let mut state = lock_job_state(self);
        if state.inflight_jobs > 0 {
            state.inflight_jobs -= 1;
        }
        saturating_add(&mut state.failed_jobs, 1);
        saturating_add(&mut state.failed_bytes, snapshot.failed_bytes);
        saturating_add(&mut state.unknown_bytes, snapshot.unknown_bytes);
        saturating_add(&mut state.retained_failed_jobs, 1);
        saturating_add(&mut state.lifetime_wait_ns_total, snapshot.wait_ns);
        saturating_add(&mut state.lifetime_duration_ns_total, snapshot.duration_ns);
        state.push_history(snapshot);
        // Deliberately do not decrement unresolved_transfer_jobs: a failed
        // job retains ownership and blocks shutdown until process restart.
    }
}

/// Provider-owned asynchronous expert transfer job handle.
///
/// The handle owns retained source/destination handles, the native transfer
/// operation, the provider-owned stream and completion fence until completion
/// is proven. A pending drop waits for terminal proof; a failed drop leaks all
/// ownership fail-closed and leaves the runtime shutdown gate closed.
pub struct GpuExpertTransferJob {
    inner: std::sync::Arc<RuntimeInner>,
    identity: GpuExpertTransferJobId,
    device: GpuDeviceId,
    source: Option<GpuBuffer>,
    destination: Option<GpuBuffer>,
    backend: Option<TransferBackend>,
    state: GpuExpertTransferState,
    snapshot: GpuExpertTransferSnapshot,
    terminal_error: Option<GpuError>,
    guard_active: bool,
}

impl fmt::Debug for GpuExpertTransferJob {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GpuExpertTransferJob")
            .field("job_id", &self.identity)
            .field("device", &self.device)
            .field("state", &self.state)
            .field("source_retained", &self.source.is_some())
            .field("destination_retained", &self.destination.is_some())
            .field("snapshot", &self.snapshot)
            .finish()
    }
}

struct NativeTransferResources {
    transfer: Option<GpuTransfer>,
    stream: Option<GpuStream>,
    fence: Option<GpuResourceFence>,
}

#[cfg(test)]
struct SyntheticTransfer {
    state: SyntheticTransferState,
    auto_complete_on_wait: bool,
    poll_completion_gate: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    duration_ns: u64,
}

#[cfg(test)]
enum SyntheticTransferState {
    Pending,
    Completed,
    Failed(GpuError),
}

enum TransferBackend {
    Native(NativeTransferResources),
    #[cfg(test)]
    Synthetic(SyntheticTransfer),
}

enum DriverPoll {
    Pending,
    Completed { wait_ns: u64, duration_ns: u64 },
}

fn failure_from_job_error(error: &GpuError) -> GpuFailure {
    let code = unsafe { raw::fgpu_last_cuda_result() };
    let cuda_code = (code != 0).then_some(code);
    safety::failure_from_error(error, GpuFailureSource::StagingRuntime, cuda_code)
}

struct SnapshotResources<'a> {
    source_info: &'a crate::gpu::GpuBufferInfo,
    source_offset: u64,
    destination_info: &'a crate::gpu::GpuBufferInfo,
    destination_offset: u64,
    byte_length: u64,
}

struct SnapshotNative {
    stream_id: u64,
    native_operation_id: u64,
    completion_event_id: u64,
    submitted_ns: u64,
}

impl GpuExpertTransferJob {
    fn build_snapshot(
        identity: GpuExpertTransferJobId,
        device: GpuDeviceId,
        resources: SnapshotResources<'_>,
        native: SnapshotNative,
    ) -> GpuExpertTransferSnapshot {
        let SnapshotResources {
            source_info,
            source_offset,
            destination_info,
            destination_offset,
            byte_length,
        } = resources;
        let SnapshotNative {
            stream_id,
            native_operation_id,
            completion_event_id,
            submitted_ns,
        } = native;
        GpuExpertTransferSnapshot {
            contract_version: GPU_EXPERT_TRANSFER_CONTRACT_VERSION,
            job_id: identity,
            state: GpuExpertTransferState::Pending,
            device,
            source_resource_id: source_info.resource_id,
            source_generation: source_info.generation,
            source_offset,
            destination_resource_id: destination_info.resource_id,
            destination_generation: destination_info.generation,
            destination_offset,
            byte_length,
            direction: GpuTransferDirection::HostToDevice,
            stream_id,
            native_operation_id,
            completion_event_id,
            submitted_ns,
            terminal_ns: None,
            wait_ns: 0,
            duration_ns: 0,
            submitted_bytes: byte_length,
            completed_bytes: 0,
            failed_bytes: 0,
            unknown_bytes: 0,
            inflight_bytes: byte_length,
            source_retained: true,
            destination_retained: true,
            retentions_released: false,
            failure: None,
        }
    }

    fn build_failed_submission_snapshot(
        identity: GpuExpertTransferJobId,
        device: GpuDeviceId,
        resources: SnapshotResources<'_>,
        native: SnapshotNative,
        error: &GpuError,
    ) -> GpuExpertTransferSnapshot {
        let mut snapshot = Self::build_snapshot(identity, device, resources, native);
        snapshot.state = GpuExpertTransferState::FailedRetained;
        snapshot.terminal_ns = Some(now_unix_ns());
        snapshot.failed_bytes = snapshot.byte_length;
        snapshot.inflight_bytes = 0;
        snapshot.source_retained = true;
        snapshot.destination_retained = true;
        snapshot.retentions_released = false;
        snapshot.failure = Some(failure_from_job_error(error));
        snapshot
    }

    /// Contract version implemented by this job.
    pub fn contract_version(&self) -> u32 {
        GPU_EXPERT_TRANSFER_CONTRACT_VERSION
    }

    /// Provider-bound job identity (runtime epoch + job id/generation).
    pub fn job_id(&self) -> GpuExpertTransferJobId {
        self.identity
    }

    /// Capability declaration for this job class.
    pub fn capabilities(&self) -> GpuExpertTransferCapabilities {
        expert_transfer_capabilities()
    }

    /// Cached completion state without polling.
    pub fn state(&self) -> GpuExpertTransferState {
        self.state
    }

    /// Current immutable snapshot; terminal snapshots are stable and repeated
    /// observation never double-releases resources or counters.
    pub fn snapshot(&self) -> &GpuExpertTransferSnapshot {
        &self.snapshot
    }

    /// Additive provider phase observation for this job. Unavailable phase
    /// splits are explicit `None`; see [`GpuExpertTransferPhaseObservation`].
    pub fn phase_observation(&self) -> GpuExpertTransferPhaseObservation {
        let completed = self.state == GpuExpertTransferState::Completed;
        GpuExpertTransferPhaseObservation {
            contract_version: GPU_EXPERT_TRANSFER_OBSERVATION_CONTRACT_VERSION,
            job_id: self.identity,
            state: self.state,
            queue_ns: None,
            copy_ns: completed.then_some(self.snapshot.duration_ns),
            completion_wait_ns: completed.then_some(self.snapshot.wait_ns),
            provider_wait_ns: self.snapshot.wait_ns,
            provider_duration_ns: self.snapshot.duration_ns,
        }
    }

    /// Bounded failure record for a failed-retained job.
    pub fn failure(&self) -> Option<&GpuFailure> {
        self.snapshot.failure.as_ref()
    }

    /// Provider-owned completion fence for ordering compute/other streams after
    /// this transfer without global synchronization. Available while the job is
    /// pending or proven completed; unavailable once failed-retained.
    pub fn completion_fence(&self) -> Option<&GpuResourceFence> {
        if self.state == GpuExpertTransferState::FailedRetained {
            return None;
        }
        match self.backend.as_ref()? {
            TransferBackend::Native(resources) => resources.fence.as_ref(),
            #[cfg(test)]
            TransferBackend::Synthetic(_) => None,
        }
    }

    /// Bounded safety observation for this job.
    pub fn safety(&self) -> GpuOperationObservation {
        let state = match self.state {
            GpuExpertTransferState::Pending => GpuOperationSafetyState::InFlight,
            GpuExpertTransferState::Completed => GpuOperationSafetyState::Completed,
            GpuExpertTransferState::FailedRetained => GpuOperationSafetyState::FailedRetained,
        };
        GpuOperationObservation {
            contract_version: safety::GPU_SAFETY_CONTRACT_VERSION,
            state,
            failure: self.snapshot.failure.clone(),
            affected_resources: 2,
            retained_operation_leases: u32::from(self.snapshot.source_retained),
            retained_read_leases: u32::from(self.snapshot.source_retained),
            retained_write_leases: u32::from(self.snapshot.destination_retained),
            retained_tensors: 0,
            retained_transfer_operations: u32::from(match self.backend.as_ref() {
                Some(TransferBackend::Native(resources)) => resources.transfer.is_some(),
                #[cfg(test)]
                Some(TransferBackend::Synthetic(_)) => {
                    self.state != GpuExpertTransferState::Completed
                }
                None => false,
            }),
            recovery: if self.state == GpuExpertTransferState::FailedRetained {
                GpuRecoveryRequirement::ProcessRestart
            } else {
                GpuRecoveryRequirement::None
            },
        }
    }

    fn validate_report_against(
        snapshot: &GpuExpertTransferSnapshot,
        report: &GpuTransferReport,
    ) -> Result<(), GpuError> {
        if report.completed
            && report.source_resource_id == snapshot.source_resource_id
            && report.source_generation == snapshot.source_generation
            && report.destination_resource_id == snapshot.destination_resource_id
            && report.destination_generation == snapshot.destination_generation
            && report.byte_length == snapshot.byte_length
            && report.direction == GpuTransferDirection::HostToDevice
            && report.operation_id == snapshot.native_operation_id
        {
            return Ok(());
        }
        Err(GpuError::Internal(format!(
            "native transfer completion report did not prove the exact expert transfer job {}",
            snapshot.job_id.job_id
        )))
    }

    fn poll_driver(&mut self) -> Result<DriverPoll, GpuError> {
        let snapshot = self.snapshot.clone();
        let backend = self
            .backend
            .as_mut()
            .ok_or_else(|| GpuError::InvalidState("job backend is not retained".to_string()))?;
        match backend {
            TransferBackend::Native(resources) => {
                let transfer = resources.transfer.as_ref().ok_or_else(|| {
                    GpuError::InvalidState("native transfer operation is not retained".to_string())
                })?;
                let Some(report) = transfer.query()? else {
                    return Ok(DriverPoll::Pending);
                };
                Self::validate_report_against(&snapshot, &report)?;
                let fence = resources.fence.as_ref().ok_or_else(|| {
                    GpuError::InvalidState("native completion fence is not retained".to_string())
                })?;
                match fence.query()? {
                    crate::gpu::GpuEventState::Complete => Ok(DriverPoll::Completed {
                        wait_ns: report.wait_ns,
                        duration_ns: report.duration_ns,
                    }),
                    crate::gpu::GpuEventState::Pending => Ok(DriverPoll::Pending),
                    crate::gpu::GpuEventState::NeverRecorded => Err(GpuError::InvalidState(
                        "async expert transfer completion event was not recorded".to_string(),
                    )),
                }
            }
            #[cfg(test)]
            TransferBackend::Synthetic(synthetic) => {
                if matches!(synthetic.state, SyntheticTransferState::Pending) {
                    if let Some(gate) = &synthetic.poll_completion_gate {
                        if gate.load(Ordering::Acquire) {
                            synthetic.state = SyntheticTransferState::Completed;
                        }
                    }
                }
                match &synthetic.state {
                    SyntheticTransferState::Pending => Ok(DriverPoll::Pending),
                    SyntheticTransferState::Completed => Ok(DriverPoll::Completed {
                        wait_ns: 0,
                        duration_ns: synthetic.duration_ns,
                    }),
                    SyntheticTransferState::Failed(error) => Err(error.clone()),
                }
            }
        }
    }

    fn wait_driver(&mut self) -> Result<DriverPoll, GpuError> {
        let snapshot = self.snapshot.clone();
        let backend = self
            .backend
            .as_mut()
            .ok_or_else(|| GpuError::InvalidState("job backend is not retained".to_string()))?;
        match backend {
            TransferBackend::Native(resources) => {
                let transfer = resources.transfer.as_ref().ok_or_else(|| {
                    GpuError::InvalidState("native transfer operation is not retained".to_string())
                })?;
                let report = transfer.wait()?;
                Self::validate_report_against(&snapshot, &report)?;
                let fence = resources.fence.as_ref().ok_or_else(|| {
                    GpuError::InvalidState("native completion fence is not retained".to_string())
                })?;
                let fence_wait_ns = fence.wait()?;
                Ok(DriverPoll::Completed {
                    wait_ns: report.wait_ns.saturating_add(fence_wait_ns),
                    duration_ns: report.duration_ns,
                })
            }
            #[cfg(test)]
            TransferBackend::Synthetic(synthetic) => {
                if matches!(synthetic.state, SyntheticTransferState::Pending)
                    && synthetic.auto_complete_on_wait
                {
                    synthetic.state = SyntheticTransferState::Completed;
                }
                match &synthetic.state {
                    SyntheticTransferState::Pending => Ok(DriverPoll::Pending),
                    SyntheticTransferState::Completed => Ok(DriverPoll::Completed {
                        wait_ns: 0,
                        duration_ns: synthetic.duration_ns,
                    }),
                    SyntheticTransferState::Failed(error) => Err(error.clone()),
                }
            }
        }
    }

    fn mark_completed(
        &mut self,
        wait_ns: u64,
        duration_ns: u64,
    ) -> Result<GpuExpertTransferState, GpuError> {
        // Release the provider-owned stream only after completion proof. With
        // no pending operation left on the stream, release is a metadata
        // destruction and does not synchronize the device or backend.
        if let Some(TransferBackend::Native(resources)) = self.backend.as_mut() {
            if let Some(mut stream) = resources.stream.take() {
                if let Err(error) = stream.release() {
                    resources.stream = Some(stream);
                    return Err(error);
                }
                drop(stream);
            }
            // Dropping the completed GpuTransfer releases/prunes its native
            // operation metadata exactly once.
            let _ = resources.transfer.take();
        }
        // Completion-associated retentions release exactly once. The caller's
        // own handles (if still held) remain independent.
        let _ = self.source.take();
        let _ = self.destination.take();
        let terminal_ns = now_unix_ns();
        self.state = GpuExpertTransferState::Completed;
        self.terminal_error = None;
        self.snapshot.state = GpuExpertTransferState::Completed;
        self.snapshot.terminal_ns = Some(terminal_ns);
        self.snapshot.wait_ns = wait_ns;
        self.snapshot.duration_ns = duration_ns;
        self.snapshot.completed_bytes = self.snapshot.byte_length;
        self.snapshot.failed_bytes = 0;
        self.snapshot.unknown_bytes = 0;
        self.snapshot.inflight_bytes = 0;
        self.snapshot.source_retained = false;
        self.snapshot.destination_retained = false;
        self.snapshot.retentions_released = true;
        self.snapshot.failure = None;
        if self.guard_active {
            self.guard_active = false;
            self.inner.complete_expert_transfer(self.snapshot.clone());
        }
        Ok(GpuExpertTransferState::Completed)
    }

    fn mark_failed(&mut self, error: &GpuError) -> Result<GpuExpertTransferState, GpuError> {
        if self.state == GpuExpertTransferState::FailedRetained {
            return Err(self.terminal_error.clone().unwrap_or_else(|| error.clone()));
        }
        if self.state == GpuExpertTransferState::Completed {
            return Ok(GpuExpertTransferState::Completed);
        }
        let failure = failure_from_job_error(error);
        safety::latch_process(&failure, 1, 2);
        self.state = GpuExpertTransferState::FailedRetained;
        self.terminal_error = Some(error.clone());
        self.snapshot.state = GpuExpertTransferState::FailedRetained;
        self.snapshot.terminal_ns = Some(now_unix_ns());
        self.snapshot.completed_bytes = 0;
        // A CUDA async copy exposes no partial byte completion. Terminal
        // failure retains the full requested byte count as failed/unknown and
        // never exposes destination bytes as valid.
        self.snapshot.failed_bytes = self.snapshot.byte_length;
        self.snapshot.unknown_bytes = 0;
        self.snapshot.inflight_bytes = 0;
        self.snapshot.source_retained = self.source.is_some();
        self.snapshot.destination_retained = self.destination.is_some();
        self.snapshot.retentions_released = false;
        self.snapshot.failure = Some(failure);
        // Keep guard_active true so RuntimeInner::shutdown keeps refusing.
        self.inner.fail_expert_transfer(self.snapshot.clone());
        Err(error.clone())
    }

    fn terminal_result(&self) -> Result<GpuExpertTransferState, GpuError> {
        match self.state {
            GpuExpertTransferState::Pending => Ok(GpuExpertTransferState::Pending),
            GpuExpertTransferState::Completed => Ok(GpuExpertTransferState::Completed),
            GpuExpertTransferState::FailedRetained => {
                Err(self.terminal_error.clone().unwrap_or_else(|| {
                    GpuError::InvalidState("expert transfer job failed".to_string())
                }))
            }
        }
    }

    /// Poll completion without blocking. Completion transitions once and
    /// releases completion-associated retentions exactly once; timeout is not
    /// involved here. A failed job returns its stable terminal typed error.
    pub fn query(&mut self) -> Result<GpuExpertTransferState, GpuError> {
        if self.state != GpuExpertTransferState::Pending {
            return self.terminal_result();
        }
        match self.poll_driver() {
            Ok(DriverPoll::Pending) => Ok(GpuExpertTransferState::Pending),
            Ok(DriverPoll::Completed {
                wait_ns,
                duration_ns,
            }) => match self.mark_completed(wait_ns, duration_ns) {
                Ok(state) => Ok(state),
                Err(error) => self.mark_failed(&error),
            },
            Err(error) => self.mark_failed(&error),
        }
    }

    /// Block until completion proof or terminal failure. Repeated calls after
    /// completion return `Completed` idempotently.
    pub fn wait(&mut self) -> Result<GpuExpertTransferState, GpuError> {
        if self.state != GpuExpertTransferState::Pending {
            return self.terminal_result();
        }
        match self.wait_driver() {
            Ok(DriverPoll::Pending) => {
                // A blocking native wait must eventually return completion or
                // failure; a synthetic pending wait without auto-completion is
                // treated as not-ready without changing state.
                Err(GpuError::NotReady(
                    "async expert transfer wait did not produce completion proof".to_string(),
                ))
            }
            Ok(DriverPoll::Completed {
                wait_ns,
                duration_ns,
            }) => match self.mark_completed(wait_ns, duration_ns) {
                Ok(state) => Ok(state),
                Err(error) => self.mark_failed(&error),
            },
            Err(error) => self.mark_failed(&error),
        }
    }

    /// Poll completion until proven or until `timeout` elapses. Timeout returns
    /// `NotReady` and leaves the job pending and retained.
    pub fn wait_timeout(&mut self, timeout: Duration) -> Result<GpuExpertTransferState, GpuError> {
        if self.state != GpuExpertTransferState::Pending {
            return self.terminal_result();
        }
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            return Err(GpuError::InvalidArgument(
                "expert transfer wait timeout is too large".to_string(),
            ));
        };
        loop {
            match self.query()? {
                GpuExpertTransferState::Pending => {}
                state => return Ok(state),
            }
            if Instant::now() >= deadline {
                return Err(GpuError::NotReady(
                    "async expert transfer wait timed out".to_string(),
                ));
            }
            std::thread::sleep(Duration::from_micros(50));
        }
    }

    /// Request cancellation with an explicit outcome.
    ///
    /// Completion/failure is polled before classifying the request so a job
    /// that already finished is reported as `CompletedBeforeCancellation`, not
    /// as non-interruptible. A genuinely pending CUDA copy cannot be
    /// interrupted safely and remains pending/retained.
    pub fn request_cancel(&mut self) -> Result<GpuCancellationOutcome, GpuError> {
        match self.query() {
            Ok(GpuExpertTransferState::Completed) => {
                Ok(GpuCancellationOutcome::CompletedBeforeCancellation)
            }
            Ok(GpuExpertTransferState::Pending) => {
                Ok(GpuCancellationOutcome::CancellationRequestedNotInterruptible)
            }
            Ok(GpuExpertTransferState::FailedRetained) => {
                Ok(GpuCancellationOutcome::FailedRetained)
            }
            Err(error) => {
                if self.state == GpuExpertTransferState::FailedRetained {
                    Ok(GpuCancellationOutcome::FailedRetained)
                } else {
                    Err(error)
                }
            }
        }
    }

    /// Request cancellation using the legacy state/error result shape.
    ///
    /// In-flight CUDA copy cancellation remains explicitly unsupported; a
    /// completed job returns `Completed` even if it had not been polled yet;
    /// failed jobs return their stable terminal error.
    pub fn cancel(&mut self) -> Result<GpuExpertTransferState, GpuError> {
        match self.request_cancel()? {
            GpuCancellationOutcome::CompletedBeforeCancellation => {
                Ok(GpuExpertTransferState::Completed)
            }
            GpuCancellationOutcome::CancellationRequestedNotInterruptible => {
                Err(GpuError::CancellationUnsupported(
                    "in-flight CUDA expert transfer cancellation is not supported".to_string(),
                ))
            }
            GpuCancellationOutcome::FailedRetained => self.terminal_result(),
            _ => Err(GpuError::Internal(
                "unexpected expert-transfer cancellation outcome".to_string(),
            )),
        }
    }

    /// Explicitly abandon caller waiting/ownership without claiming cancellation.
    ///
    /// If completion/failure is already observable, returns that terminal
    /// outcome. If pending, moves job ownership to a provider-owned background
    /// observer and returns `AbandonedPendingCompletion` immediately. Native
    /// endpoint reservations, handles and stream/fence ownership stay retained
    /// until completion/failure is proven; failure keeps fail-closed retention
    /// and blocks runtime shutdown as before.
    pub fn abandon(mut self) -> Result<GpuCancellationOutcome, GpuError> {
        match self.query() {
            Ok(GpuExpertTransferState::Completed) => {
                Ok(GpuCancellationOutcome::CompletedBeforeCancellation)
            }
            Ok(GpuExpertTransferState::Pending) => {
                let worker = std::thread::Builder::new()
                    .name("forge-expert-transfer-abandon".to_string())
                    .spawn(move || loop {
                        match self.query() {
                            Ok(GpuExpertTransferState::Pending) => {
                                std::thread::sleep(Duration::from_micros(100));
                            }
                            _ => break,
                        }
                    });
                match worker {
                    Ok(_) => Ok(GpuCancellationOutcome::AbandonedPendingCompletion),
                    Err(error) => Err(GpuError::Internal(format!(
                        "failed to spawn expert-transfer abandonment worker: {error}"
                    ))),
                }
            }
            Ok(GpuExpertTransferState::FailedRetained) => {
                Ok(GpuCancellationOutcome::FailedRetained)
            }
            Err(error) => {
                if self.state == GpuExpertTransferState::FailedRetained {
                    Ok(GpuCancellationOutcome::FailedRetained)
                } else {
                    Err(error)
                }
            }
        }
    }

    #[cfg(test)]
    fn synthetic_mark_completed(&mut self) {
        if let Some(TransferBackend::Synthetic(synthetic)) = self.backend.as_mut() {
            synthetic.state = SyntheticTransferState::Completed;
        }
    }

    #[cfg(test)]
    fn synthetic_mark_failed(&mut self, error: GpuError) {
        if let Some(TransferBackend::Synthetic(synthetic)) = self.backend.as_mut() {
            synthetic.state = SyntheticTransferState::Failed(error);
        }
    }

    #[cfg(test)]
    fn synthetic_set_poll_completion_gate(
        &mut self,
        gate: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) {
        if let Some(TransferBackend::Synthetic(synthetic)) = self.backend.as_mut() {
            synthetic.poll_completion_gate = Some(gate);
        }
    }
}

impl Drop for GpuExpertTransferJob {
    fn drop(&mut self) {
        if self.state == GpuExpertTransferState::Pending {
            let _ = self.wait();
        }
        if self.state == GpuExpertTransferState::Completed {
            // Retentions were already released once; dropping the remaining
            // backend fence/synthetic marker is safe.
            return;
        }
        // Failed-retained (or a pending job whose wait could not prove
        // completion): never run destructors for retained ownership.
        if let Some(backend) = self.backend.take() {
            std::mem::forget(backend);
        }
        if let Some(source) = self.source.take() {
            std::mem::forget(source);
        }
        if let Some(destination) = self.destination.take() {
            std::mem::forget(destination);
        }
        // guard_active stays true / unresolved job counter stays non-zero.
    }
}

impl Drop for TransferBackend {
    fn drop(&mut self) {
        // Let enum fields run their normal destructors on the safe paths
        // (completed fence drop, synthetic marker drop). NativeTransferResources
        // fields are Options so the fail-closed path can forget the whole enum.
    }
}

fn expert_transfer_capabilities() -> GpuExpertTransferCapabilities {
    GpuExpertTransferCapabilities {
        contract_version: GPU_EXPERT_TRANSFER_CONTRACT_VERSION,
        host_to_device: true,
        device_to_host: false,
        device_to_device: false,
        host_to_host: false,
        in_flight_cancellation: false,
        provider_owned_stream: true,
        provider_owned_completion_fence: true,
        borrowed_host_source: false,
        bounded_history_capacity: MAX_EXPERT_TRANSFER_HISTORY,
    }
}

impl GpuRuntime {
    /// FC-ASYNC-01 capability declaration for the asynchronous expert-transfer
    /// job class.
    pub fn expert_transfer_capabilities(&self) -> GpuExpertTransferCapabilities {
        expert_transfer_capabilities()
    }

    /// Submit one provider-owned asynchronous pinned-host -> device expert
    /// transfer job. All validation occurs before any native retention or GPU
    /// work. Returned handles are always `Pending`, even if the copy finishes
    /// immediately; completion requires targeted proof.
    pub fn submit_expert_transfer(
        &self,
        source: &GpuBuffer,
        source_offset: u64,
        destination: &GpuBuffer,
        destination_offset: u64,
        byte_length: u64,
    ) -> Result<GpuExpertTransferJob, GpuError> {
        match self.submit_expert_transfer_inner(
            source,
            source_offset,
            destination,
            destination_offset,
            byte_length,
            None,
        )? {
            GpuCancellableSubmission::Submitted(job) => Ok(job),
            GpuCancellableSubmission::Cancelled(_) => Err(GpuError::Internal(
                "non-cancellable expert transfer submission returned cancellation".to_string(),
            )),
        }
    }

    /// Submit one expert-transfer job with a pre-submission cancellation token.
    ///
    /// All validation/device checks run first. If cancellation wins before the
    /// native submission commit point, temporary endpoint reservations and the
    /// provider stream are released and `Cancelled(CancelledResourcesReleased)`
    /// is returned with no job accounting, native operation or unresolved job.
    pub fn submit_expert_transfer_cancellable(
        &self,
        source: &GpuBuffer,
        source_offset: u64,
        destination: &GpuBuffer,
        destination_offset: u64,
        byte_length: u64,
        cancellation: &GpuCancellationRequest,
    ) -> Result<GpuCancellableSubmission<GpuExpertTransferJob>, GpuError> {
        self.submit_expert_transfer_inner(
            source,
            source_offset,
            destination,
            destination_offset,
            byte_length,
            Some(cancellation),
        )
    }

    fn submit_expert_transfer_inner(
        &self,
        source: &GpuBuffer,
        source_offset: u64,
        destination: &GpuBuffer,
        destination_offset: u64,
        byte_length: u64,
        cancellation: Option<&GpuCancellationRequest>,
    ) -> Result<GpuCancellableSubmission<GpuExpertTransferJob>, GpuError> {
        if !std::sync::Arc::ptr_eq(&self.inner, &source.inner)
            || !std::sync::Arc::ptr_eq(&self.inner, &destination.inner)
        {
            return Err(GpuError::InvalidArgument(
                "expert transfer buffers belong to a different GPU runtime".to_string(),
            ));
        }
        source.ensure_active()?;
        destination.ensure_active()?;
        if byte_length == 0 {
            return Err(GpuError::InvalidArgument(
                "expert transfer byte length must be non-zero".to_string(),
            ));
        }
        if source_offset > u64::MAX - byte_length || destination_offset > u64::MAX - byte_length {
            return Err(GpuError::InvalidArgument(
                "expert transfer byte range overflows".to_string(),
            ));
        }
        let source_info = source.info()?;
        let destination_info = destination.info()?;
        if source_info.resource_id == destination_info.resource_id {
            return Err(GpuError::InvalidArgument(
                "expert transfer source and destination must differ".to_string(),
            ));
        }
        if source.device() != destination.device() {
            return Err(GpuError::InvalidArgument(format!(
                "expert transfer source device {} does not match destination device {}",
                source.device().index(),
                destination.device().index()
            )));
        }
        if source_offset > source_info.byte_length
            || byte_length > source_info.byte_length - source_offset
        {
            return Err(GpuError::InvalidArgument(
                "expert transfer source range is out of bounds".to_string(),
            ));
        }
        if destination_offset > destination_info.byte_length
            || byte_length > destination_info.byte_length - destination_offset
        {
            return Err(GpuError::InvalidArgument(
                "expert transfer destination range is out of bounds".to_string(),
            ));
        }
        if source_info.placement != GpuMemoryPlacement::HostPinned
            || source_info.ownership != GpuMemoryOwnership::Owned
            || source_info.registered_host
            || source_info.underlying_resource_id.is_some()
            || source_info.view_count != 0
        {
            return Err(GpuError::Unsupported(
                "expert transfer source must be an owned runtime-minted HostPinned buffer; \
                 borrowed/external host registrations and pageable sources are excluded"
                    .to_string(),
            ));
        }
        if destination_info.placement != GpuMemoryPlacement::DeviceLocal
            || destination_info.ownership != GpuMemoryOwnership::Owned
            || destination_info.underlying_resource_id.is_some()
            || destination_info.view_count != 0
        {
            return Err(GpuError::Unsupported(
                "expert transfer destination must be an owned runtime-minted DeviceLocal buffer; \
                 device views and external registrations are excluded"
                    .to_string(),
            ));
        }
        if destination_info.access != GpuMemoryAccess::ReadWrite {
            return Err(GpuError::InvalidArgument(
                "expert transfer destination must be writable".to_string(),
            ));
        }
        if !source_info.release_eligible || !destination_info.release_eligible {
            return Err(GpuError::Busy(
                "expert transfer source or destination has conflicting active operations, leases or bindings"
                    .to_string(),
            ));
        }
        let device_info = self.device_info(source.device())?;
        if device_info.backend != GpuBackend::Cuda {
            return Err(GpuError::Unsupported(
                "expert transfer jobs require a CUDA device".to_string(),
            ));
        }
        if !device_info.initialized {
            return Err(GpuError::DeviceNotInitialized(
                "expert transfer device has not been initialized".to_string(),
            ));
        }
        if !device_info.available || !device_info.healthy {
            return Err(GpuError::DeviceUnavailable(
                "expert transfer device is unavailable".to_string(),
            ));
        }

        self.inner.begin_expert_transfer_submission()?;
        let identity = match self.inner.allocate_expert_transfer_identity() {
            Ok(identity) => identity,
            Err(error) => {
                self.inner.abort_expert_transfer_submission();
                return Err(error);
            }
        };
        let source_retained = match source.retain_for_job() {
            Ok(buffer) => buffer,
            Err(error) => {
                self.inner.abort_expert_transfer_submission();
                return Err(error);
            }
        };
        let destination_retained = match destination.retain_for_job() {
            Ok(buffer) => buffer,
            Err(error) => {
                self.inner.abort_expert_transfer_submission();
                drop(source_retained);
                return Err(error);
            }
        };
        let stream = match self.create_stream(source.device(), GpuStreamKind::Transfer) {
            Ok(stream) => stream,
            Err(error) => {
                self.inner.abort_expert_transfer_submission();
                drop(source_retained);
                drop(destination_retained);
                return Err(error);
            }
        };
        if let Some(cancellation) = cancellation {
            match cancellation.try_commit() {
                GpuCancellationCommit::Committed => {}
                GpuCancellationCommit::CancelledBeforeSubmission => {
                    self.inner.abort_expert_transfer_submission();
                    drop(source_retained);
                    drop(destination_retained);
                    drop(stream);
                    return Ok(GpuCancellableSubmission::Cancelled(
                        GpuCancellationOutcome::CancelledResourcesReleased,
                    ));
                }
                GpuCancellationCommit::AlreadyCommitted => {
                    self.inner.abort_expert_transfer_submission();
                    drop(source_retained);
                    drop(destination_retained);
                    drop(stream);
                    return Err(GpuError::InvalidState(
                        "cancellation request is already attached to another submission"
                            .to_string(),
                    ));
                }
            }
        }
        let submitted_wall_ns = now_unix_ns();
        let resource_snapshot = || SnapshotResources {
            source_info: &source_info,
            source_offset,
            destination_info: &destination_info,
            destination_offset,
            byte_length,
        };
        let transfer = match self.submit_transfer_reserved(
            &stream,
            GpuTransferRequest::between(
                &source_retained,
                source_offset,
                &destination_retained,
                destination_offset,
                byte_length,
            ),
        ) {
            Ok(transfer) => transfer,
            Err(error) => {
                if RuntimeInner::is_uncertain_error(&error) || safety::process_restart_required() {
                    // Native submission may already own queued work/quarantine;
                    // never run destructors on potentially referenced resources.
                    let failure = failure_from_job_error(&error);
                    safety::latch_process(&failure, 1, 2);
                    let snapshot = GpuExpertTransferJob::build_failed_submission_snapshot(
                        identity,
                        source.device(),
                        resource_snapshot(),
                        SnapshotNative {
                            stream_id: stream.id(),
                            native_operation_id: 0,
                            completion_event_id: 0,
                            submitted_ns: submitted_wall_ns,
                        },
                        &error,
                    );
                    self.inner.record_expert_transfer_submitted(byte_length);
                    self.inner.fail_expert_transfer(snapshot);
                    std::mem::forget(source_retained);
                    std::mem::forget(destination_retained);
                    std::mem::forget(stream);
                } else {
                    self.inner.abort_expert_transfer_submission();
                    drop(source_retained);
                    drop(destination_retained);
                    drop(stream);
                }
                return Err(error);
            }
        };
        let operation_id = transfer.operation_id();
        let initial_report = transfer.initial_report().clone();
        #[cfg(test)]
        let injected_fence_failure = self
            .inner
            .fail_expert_transfer_fence_once
            .swap(false, Ordering::AcqRel);
        #[cfg(not(test))]
        let injected_fence_failure = false;
        let fence_result = if injected_fence_failure {
            Err(GpuError::Internal(
                "injected async expert-transfer completion fence failure".to_string(),
            ))
        } else {
            stream.record_fence()
        };
        let fence = match fence_result {
            Ok(fence) => fence,
            Err(error) => {
                // Transfer accepted by native but completion can no longer be
                // proven. Fail closed with process latch, retained failure
                // accounting/history and leaked ownership.
                let failure = failure_from_job_error(&error);
                safety::latch_process(&failure, 1, 2);
                let snapshot = GpuExpertTransferJob::build_failed_submission_snapshot(
                    identity,
                    source.device(),
                    resource_snapshot(),
                    SnapshotNative {
                        stream_id: initial_report.stream_id,
                        native_operation_id: operation_id,
                        completion_event_id: 0,
                        submitted_ns: submitted_wall_ns,
                    },
                    &error,
                );
                self.inner.record_expert_transfer_submitted(byte_length);
                self.inner.fail_expert_transfer(snapshot);
                std::mem::forget(source_retained);
                std::mem::forget(destination_retained);
                std::mem::forget(stream);
                std::mem::forget(transfer);
                return Err(error);
            }
        };
        let stream_id = initial_report.stream_id;
        let event_id = fence.event_id();
        let snapshot = GpuExpertTransferJob::build_snapshot(
            identity,
            source.device(),
            resource_snapshot(),
            SnapshotNative {
                stream_id,
                native_operation_id: operation_id,
                completion_event_id: event_id,
                submitted_ns: submitted_wall_ns,
            },
        );
        self.inner.record_expert_transfer_submitted(byte_length);
        Ok(GpuCancellableSubmission::Submitted(GpuExpertTransferJob {
            inner: std::sync::Arc::clone(&self.inner),
            identity,
            device: source.device(),
            source: Some(source_retained),
            destination: Some(destination_retained),
            backend: Some(TransferBackend::Native(NativeTransferResources {
                transfer: Some(transfer),
                stream: Some(stream),
                fence: Some(fence),
            })),
            state: GpuExpertTransferState::Pending,
            snapshot,
            terminal_error: None,
            guard_active: true,
        }))
    }

    /// Bounded completion-time accounting and history counters for this
    /// runtime's expert-transfer jobs.
    pub fn expert_transfer_stats(&self) -> Result<GpuExpertTransferStats, GpuError> {
        // Read-only metadata observation remains available after a safety latch.
        self.inner.with_observation_raw(|_| (raw::FGPU_OK, ()))?;
        let state = lock_job_state(&self.inner);
        Ok(GpuExpertTransferStats {
            contract_version: GPU_EXPERT_TRANSFER_CONTRACT_VERSION,
            submitted_jobs: state.submitted_jobs,
            submitted_bytes: state.submitted_bytes,
            completed_jobs: state.completed_jobs,
            completed_bytes: state.completed_bytes,
            failed_jobs: state.failed_jobs,
            failed_bytes: state.failed_bytes,
            unknown_bytes: state.unknown_bytes,
            inflight_jobs: state.inflight_jobs,
            unresolved_jobs: self.inner.unresolved_transfer_jobs.load(Ordering::Acquire) as u64,
            retained_failed_jobs: state.retained_failed_jobs,
            history_capacity: MAX_EXPERT_TRANSFER_HISTORY,
            history_entries: state.history.len(),
            history_evictions: state.history_evictions,
        })
    }

    /// Additive lifetime/phase/retained-failure observation for expert
    /// transfers. Read-only and remains available after a safety latch.
    pub fn expert_transfer_lifetime_observation(
        &self,
    ) -> Result<GpuExpertTransferLifetimeObservation, GpuError> {
        self.inner.with_observation_raw(|_| (raw::FGPU_OK, ()))?;
        let state = lock_job_state(&self.inner);
        let history_wait_ns_total = state
            .history
            .iter()
            .fold(0u64, |acc, snapshot| acc.saturating_add(snapshot.wait_ns));
        let history_duration_ns_total = state.history.iter().fold(0u64, |acc, snapshot| {
            acc.saturating_add(snapshot.duration_ns)
        });
        let retained_failed_jobs = state.retained_failed_jobs;
        Ok(GpuExpertTransferLifetimeObservation {
            contract_version: GPU_EXPERT_TRANSFER_OBSERVATION_CONTRACT_VERSION,
            runtime_epoch: self.inner.runtime_epoch(),
            submitted_jobs: state.submitted_jobs,
            submitted_bytes: state.submitted_bytes,
            completed_jobs: state.completed_jobs,
            completed_bytes: state.completed_bytes,
            failed_jobs: state.failed_jobs,
            failed_bytes: state.failed_bytes,
            unknown_bytes: state.unknown_bytes,
            inflight_jobs: state.inflight_jobs,
            unresolved_jobs: self.inner.unresolved_transfer_jobs.load(Ordering::Acquire) as u64,
            retained_failed_jobs,
            retained_failure_recovery: if retained_failed_jobs > 0 {
                GpuRecoveryRequirement::ProcessRestart
            } else {
                GpuRecoveryRequirement::None
            },
            retained_failure_cleanup_supported: false,
            lifetime_wait_ns_total: state.lifetime_wait_ns_total,
            lifetime_duration_ns_total: state.lifetime_duration_ns_total,
            history_capacity: MAX_EXPERT_TRANSFER_HISTORY,
            history_entries: state.history.len(),
            history_evictions: state.history_evictions,
            history_wait_ns_total,
            history_duration_ns_total,
        })
    }

    /// Bounded terminal job history, oldest first. Entries are metadata-only
    /// snapshots and never retain resources.
    pub fn expert_transfer_history(&self) -> Result<Vec<GpuExpertTransferSnapshot>, GpuError> {
        self.inner.with_observation_raw(|_| (raw::FGPU_OK, ()))?;
        let state = lock_job_state(&self.inner);
        Ok(state.history.iter().cloned().collect())
    }

    /// Look up a bounded terminal job record by provider identity. A foreign
    /// runtime epoch is rejected, a mismatched job generation is rejected as
    /// stale, and a not-yet-terminal or history-evicted id returns `None`.
    pub fn expert_transfer_record(
        &self,
        identity: GpuExpertTransferJobId,
    ) -> Result<Option<GpuExpertTransferSnapshot>, GpuError> {
        self.inner.with_observation_raw(|_| (raw::FGPU_OK, ()))?;
        if identity.runtime_epoch != self.inner.runtime_epoch() {
            return Err(GpuError::InvalidArgument(format!(
                "expert transfer job belongs to runtime epoch {}, not {}",
                identity.runtime_epoch,
                self.inner.runtime_epoch()
            )));
        }
        let state = lock_job_state(&self.inner);
        for snapshot in &state.history {
            if snapshot.job_id.job_id == identity.job_id {
                if snapshot.job_id.job_generation != identity.job_generation {
                    return Err(GpuError::StaleGeneration(format!(
                        "expert transfer job {} generation {} is stale (current {})",
                        identity.job_id, identity.job_generation, snapshot.job_id.job_generation
                    )));
                }
                return Ok(Some(snapshot.clone()));
            }
        }
        Ok(None)
    }

    #[cfg(test)]
    fn submit_synthetic_expert_transfer(
        &self,
        source: &GpuBuffer,
        destination: &GpuBuffer,
        byte_length: u64,
        auto_complete_on_wait: bool,
    ) -> Result<GpuExpertTransferJob, GpuError> {
        let source_info = source.info()?;
        let destination_info = destination.info()?;
        self.inner.begin_expert_transfer_submission()?;
        let source_retained = match source.retain_for_job() {
            Ok(buffer) => buffer,
            Err(error) => {
                self.inner.abort_expert_transfer_submission();
                return Err(error);
            }
        };
        let destination_retained = match destination.retain_for_job() {
            Ok(buffer) => buffer,
            Err(error) => {
                self.inner.abort_expert_transfer_submission();
                drop(source_retained);
                return Err(error);
            }
        };
        let identity = match self.inner.allocate_expert_transfer_identity() {
            Ok(identity) => identity,
            Err(error) => {
                self.inner.abort_expert_transfer_submission();
                drop(source_retained);
                drop(destination_retained);
                return Err(error);
            }
        };
        let snapshot = GpuExpertTransferJob::build_snapshot(
            identity,
            source.device(),
            SnapshotResources {
                source_info: &source_info,
                source_offset: 0,
                destination_info: &destination_info,
                destination_offset: 0,
                byte_length,
            },
            SnapshotNative {
                stream_id: 0,
                native_operation_id: 0,
                completion_event_id: 0,
                submitted_ns: now_unix_ns(),
            },
        );
        self.inner.record_expert_transfer_submitted(byte_length);
        Ok(GpuExpertTransferJob {
            inner: std::sync::Arc::clone(&self.inner),
            identity,
            device: source.device(),
            source: Some(source_retained),
            destination: Some(destination_retained),
            backend: Some(TransferBackend::Synthetic(SyntheticTransfer {
                state: SyntheticTransferState::Pending,
                auto_complete_on_wait,
                poll_completion_gate: None,
                duration_ns: 42,
            })),
            state: GpuExpertTransferState::Pending,
            snapshot,
            terminal_error: None,
            guard_active: true,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::safety::process_safety_observation;
    use crate::gpu::{GpuBackend, GpuMemoryAccess, GpuMemoryPlacement};

    fn cpu_runtime() -> (GpuRuntime, GpuDeviceId) {
        let runtime = GpuRuntime::new().expect("runtime");
        let cpu = runtime
            .devices()
            .expect("devices")
            .into_iter()
            .find(|device| device.backend == GpuBackend::Cpu)
            .expect("cpu")
            .id;
        (runtime, cpu)
    }

    fn cpu_pageable(runtime: &GpuRuntime, cpu: GpuDeviceId, bytes: u64) -> GpuBuffer {
        runtime
            .allocate(
                cpu,
                GpuMemoryPlacement::HostPageable,
                bytes,
                64,
                GpuMemoryAccess::ReadWrite,
            )
            .expect("pageable buffer")
    }

    #[test]
    fn retained_job_handle_marks_buffer_not_release_eligible() {
        let (runtime, cpu) = cpu_runtime();
        let mut source = cpu_pageable(&runtime, cpu, 128);
        assert!(source.info().expect("initial info").release_eligible);
        let retained = source.retain_for_job().expect("retain for job");
        let retained_info = source.info().expect("retained info");
        assert!(!retained_info.release_eligible);
        assert!(matches!(source.release(), Err(GpuError::Busy(_))));
        drop(retained);
        let released_info = source.info().expect("released info");
        assert!(released_info.release_eligible);
    }

    #[test]
    fn job_reservation_is_exclusive_and_blocks_mutation_binding_leases_and_generic_transfer() {
        let (runtime, cpu) = cpu_runtime();
        let mut source = cpu_pageable(&runtime, cpu, 256);
        let mut destination = cpu_pageable(&runtime, cpu, 256);
        source.write_host(0, &[0x5au8; 256]).expect("seed source");
        destination
            .write_host(0, &[0u8; 256])
            .expect("seed destination");

        let retained_source = source.retain_for_job().expect("reserve source");
        let retained_destination = destination.retain_for_job().expect("reserve destination");

        // Reservation is exclusive and atomically rejects a second owner even
        // before any native transfer operation is submitted.
        assert!(matches!(source.retain_for_job(), Err(GpuError::Busy(_))));
        assert!(matches!(
            destination.retain_for_job(),
            Err(GpuError::Busy(_))
        ));
        assert!(!source.info().unwrap().release_eligible);
        assert!(!destination.info().unwrap().release_eligible);

        // Host mutation, explicit leases, binding/publication and strict
        // release all refuse a job-reserved endpoint.
        assert!(matches!(
            source.write_host(0, &[0xa5u8; 16]),
            Err(GpuError::Busy(_))
        ));
        assert!(matches!(
            source.read_host(0, &mut [0u8; 16]),
            Err(GpuError::Busy(_))
        ));
        assert!(matches!(source.lease_read(), Err(GpuError::Busy(_))));
        assert!(matches!(source.lease_write(), Err(GpuError::Busy(_))));
        assert!(matches!(
            runtime
                .bind_streaming_resource(&source, crate::streaming::StreamingResourceKind::Expert),
            Err(GpuError::Busy(_))
        ));
        assert!(matches!(
            runtime.bind_streaming_resource(
                &destination,
                crate::streaming::StreamingResourceKind::Expert
            ),
            Err(GpuError::Busy(_))
        ));
        assert!(matches!(source.release(), Err(GpuError::Busy(_))));
        assert!(matches!(destination.release(), Err(GpuError::Busy(_))));

        let mut stream = runtime
            .create_stream(cpu, crate::gpu::GpuStreamKind::Transfer)
            .expect("CPU stream");
        let request = || crate::gpu::GpuTransferRequest::between(&source, 0, &destination, 0, 128);
        assert!(matches!(
            runtime.submit_transfer(&stream, request()),
            Err(GpuError::Busy(_))
        ));

        // Releasing only the source reservation keeps the destination
        // reserved and leaves generic submission refused.
        drop(retained_source);
        assert!(source.info().unwrap().release_eligible);
        assert!(!destination.info().unwrap().release_eligible);
        assert!(matches!(
            runtime.submit_transfer(&stream, request()),
            Err(GpuError::Busy(_))
        ));

        // With both reservations released, ordinary H2H transfer and host
        // mutation work again.
        drop(retained_destination);
        assert!(destination.info().unwrap().release_eligible);
        let transfer = runtime
            .submit_transfer(&stream, request())
            .expect("generic transfer after reservation release");
        assert!(transfer.wait().expect("transfer wait").completed);
        drop(transfer);
        source
            .write_host(0, &[0x11u8; 16])
            .expect("post-release write");
        let transfer = runtime
            .submit_transfer(&stream, request())
            .expect("second generic transfer after reservation release");
        assert!(transfer.wait().expect("transfer wait").completed);
        drop(transfer);
        let mut readback = [0u8; 16];
        destination
            .read_host(0, &mut readback)
            .expect("post-release read");
        assert_eq!(readback, [0x11u8; 16]);

        stream.release().expect("release stream");
        source.release().expect("release source");
        destination.release().expect("release destination");
        runtime.shutdown().expect("shutdown");
    }

    #[test]
    fn capabilities_and_public_validation_have_no_side_effects() {
        let (runtime, cpu) = cpu_runtime();
        let capabilities = runtime.expert_transfer_capabilities();
        assert_eq!(capabilities.contract_version, 1);
        assert!(capabilities.host_to_device);
        assert!(!capabilities.device_to_host);
        assert!(!capabilities.device_to_device);
        assert!(!capabilities.host_to_host);
        assert!(!capabilities.in_flight_cancellation);
        assert!(!capabilities.borrowed_host_source);
        assert_eq!(
            capabilities.bounded_history_capacity,
            MAX_EXPERT_TRANSFER_HISTORY
        );

        let source = cpu_pageable(&runtime, cpu, 128);
        let destination = cpu_pageable(&runtime, cpu, 128);
        let before = runtime.expert_transfer_stats().expect("stats");
        assert!(matches!(
            runtime.submit_expert_transfer(&source, 0, &destination, 0, 0),
            Err(GpuError::InvalidArgument(_))
        ));
        assert!(matches!(
            runtime.submit_expert_transfer(&source, 128, &destination, 0, 0),
            Err(GpuError::InvalidArgument(_))
        ));
        assert!(matches!(
            runtime.submit_expert_transfer(&source, 0, &source, 0, 64),
            Err(GpuError::InvalidArgument(_))
        ));
        assert!(matches!(
            runtime.submit_expert_transfer(&source, 120, &destination, 0, 16),
            Err(GpuError::InvalidArgument(_))
        ));
        assert!(matches!(
            runtime.submit_expert_transfer(&source, 0, &destination, 0, 64),
            Err(GpuError::Unsupported(_))
        ));
        let other = GpuRuntime::new().expect("other runtime");
        let other_cpu = other
            .devices()
            .expect("devices")
            .into_iter()
            .find(|device| device.backend == GpuBackend::Cpu)
            .expect("other cpu")
            .id;
        let foreign = cpu_pageable(&other, other_cpu, 128);
        assert!(matches!(
            runtime.submit_expert_transfer(&source, 0, &foreign, 0, 64),
            Err(GpuError::InvalidArgument(_))
        ));
        let after = runtime.expert_transfer_stats().expect("stats");
        assert_eq!(after.submitted_jobs, before.submitted_jobs);
        assert_eq!(after.unresolved_jobs, 0);
        assert_eq!(after.submitted_bytes, before.submitted_bytes);
        assert!(runtime.expert_transfer_history().unwrap().is_empty());
    }

    #[test]
    fn synthetic_lifecycle_timeout_cancel_retention_and_shutdown_guard() {
        let (runtime, cpu) = cpu_runtime();
        let mut source = cpu_pageable(&runtime, cpu, 256);
        let mut destination = cpu_pageable(&runtime, cpu, 256);
        let mut job = runtime
            .submit_synthetic_expert_transfer(&source, &destination, 128, true)
            .expect("synthetic job");
        let identity = job.job_id();
        assert_eq!(identity.runtime_epoch, runtime.runtime_epoch());
        assert_eq!(identity.job_generation, 1);
        assert_eq!(job.state(), GpuExpertTransferState::Pending);
        assert!(job.snapshot().submitted_ns > 1_000_000_000_000_000_000);
        assert_eq!(job.snapshot().submitted_bytes, 128);
        assert_eq!(job.snapshot().completed_bytes, 0);
        assert_eq!(job.snapshot().inflight_bytes, 128);
        assert!(job.snapshot().source_retained);
        assert!(job.snapshot().destination_retained);
        assert!(!job.snapshot().retentions_released);
        assert_eq!(job.query().unwrap(), GpuExpertTransferState::Pending);
        assert!(matches!(
            job.wait_timeout(Duration::from_millis(2)),
            Err(GpuError::NotReady(_))
        ));
        assert!(matches!(
            job.wait_timeout(Duration::MAX),
            Err(GpuError::InvalidArgument(_))
        ));
        assert_eq!(job.state(), GpuExpertTransferState::Pending);
        assert!(matches!(
            job.cancel(),
            Err(GpuError::CancellationUnsupported(_))
        ));
        assert_eq!(job.state(), GpuExpertTransferState::Pending);
        // Retained handles cannot be strictly released while the job holds them.
        assert!(matches!(source.release(), Err(GpuError::Busy(_))));
        assert!(matches!(destination.release(), Err(GpuError::Busy(_))));
        let stats = runtime.expert_transfer_stats().unwrap();
        assert_eq!(stats.submitted_jobs, 1);
        assert_eq!(stats.submitted_bytes, 128);
        assert_eq!(stats.inflight_jobs, 1);
        assert_eq!(stats.unresolved_jobs, 1);
        assert_eq!(stats.completed_bytes, 0);
        assert!(
            !runtime
                .safety_observation()
                .expect("runtime safety")
                .can_shutdown
        );
        assert!(matches!(runtime.shutdown(), Err(GpuError::Busy(_))));
        assert!(runtime.expert_transfer_record(identity).unwrap().is_none());

        job.synthetic_mark_completed();
        assert_eq!(job.query().unwrap(), GpuExpertTransferState::Completed);
        assert_eq!(job.snapshot().completed_bytes, 128);
        assert_eq!(job.snapshot().failed_bytes, 0);
        assert!(
            job.snapshot().terminal_ns.expect("terminal timestamp") >= job.snapshot().submitted_ns
        );
        assert_eq!(job.snapshot().inflight_bytes, 0);
        assert!(!job.snapshot().source_retained);
        assert!(!job.snapshot().destination_retained);
        assert!(job.snapshot().retentions_released);
        assert_eq!(job.wait().unwrap(), GpuExpertTransferState::Completed);
        assert_eq!(job.cancel().unwrap(), GpuExpertTransferState::Completed);
        assert_eq!(
            job.wait_timeout(Duration::from_millis(1)).unwrap(),
            GpuExpertTransferState::Completed
        );
        let stats = runtime.expert_transfer_stats().unwrap();
        assert_eq!(stats.completed_jobs, 1);
        assert_eq!(stats.completed_bytes, 128);
        assert_eq!(stats.failed_bytes, 0);
        assert_eq!(stats.inflight_jobs, 0);
        assert_eq!(stats.unresolved_jobs, 0);
        assert_eq!(stats.history_entries, 1);
        assert!(
            runtime
                .safety_observation()
                .expect("runtime safety")
                .can_shutdown
        );
        let record = runtime
            .expert_transfer_record(identity)
            .unwrap()
            .expect("terminal record");
        assert_eq!(record.state, GpuExpertTransferState::Completed);
        assert_eq!(record.completed_bytes, 128);
        assert!(runtime
            .expert_transfer_record(GpuExpertTransferJobId {
                runtime_epoch: identity.runtime_epoch,
                job_id: identity.job_id,
                job_generation: 9,
            })
            .is_err());
        // Completed retentions released once; caller handles remain independently releasable.
        source.release().expect("source release after completion");
        destination
            .release()
            .expect("destination release after completion");
        // The completed job handle still exists; it holds no unresolved job.
        runtime.shutdown().expect("shutdown after completion");
        drop(job);
    }

    #[test]
    fn synthetic_pending_drop_waits_and_completes_cleanly() {
        let (runtime, cpu) = cpu_runtime();
        let source = cpu_pageable(&runtime, cpu, 64);
        let destination = cpu_pageable(&runtime, cpu, 64);
        let job = runtime
            .submit_synthetic_expert_transfer(&source, &destination, 64, true)
            .expect("synthetic job");
        assert_eq!(runtime.expert_transfer_stats().unwrap().unresolved_jobs, 1);
        drop(job);
        let stats = runtime.expert_transfer_stats().unwrap();
        assert_eq!(stats.completed_jobs, 1);
        assert_eq!(stats.completed_bytes, 64);
        assert_eq!(stats.unresolved_jobs, 0);
        assert_eq!(stats.inflight_jobs, 0);
        runtime
            .shutdown()
            .expect("shutdown after pending drop drained");
    }

    #[test]
    fn synthetic_history_is_bounded_and_identity_checked() {
        let (runtime, cpu) = cpu_runtime();
        let source = cpu_pageable(&runtime, cpu, 32);
        let destination = cpu_pageable(&runtime, cpu, 32);
        let mut ids = Vec::new();
        for _ in 0..(MAX_EXPERT_TRANSFER_HISTORY + 5) {
            let mut job = runtime
                .submit_synthetic_expert_transfer(&source, &destination, 32, true)
                .expect("synthetic job");
            ids.push(job.job_id());
            job.synthetic_mark_completed();
            assert_eq!(job.query().unwrap(), GpuExpertTransferState::Completed);
        }
        let stats = runtime.expert_transfer_stats().unwrap();
        assert_eq!(stats.history_entries, MAX_EXPERT_TRANSFER_HISTORY);
        assert_eq!(stats.history_evictions, 5);
        assert_eq!(
            stats.completed_jobs,
            (MAX_EXPERT_TRANSFER_HISTORY + 5) as u64
        );
        assert_eq!(
            stats.completed_bytes,
            ((MAX_EXPERT_TRANSFER_HISTORY + 5) * 32) as u64
        );
        let history = runtime.expert_transfer_history().unwrap();
        assert_eq!(history.len(), MAX_EXPERT_TRANSFER_HISTORY);
        assert_eq!(history.first().unwrap().job_id, ids[5]);
        assert_eq!(history.last().unwrap().job_id, *ids.last().unwrap());
        assert!(runtime.expert_transfer_record(ids[0]).unwrap().is_none());
        let evicted_stale = GpuExpertTransferJobId {
            job_generation: 99,
            ..ids[0]
        };
        assert!(runtime
            .expert_transfer_record(evicted_stale)
            .unwrap()
            .is_none());
        assert!(runtime
            .expert_transfer_record(*ids.last().unwrap())
            .unwrap()
            .is_some());
        assert!(ids.windows(2).all(|pair| pair[0].job_id < pair[1].job_id));
        let latest = *ids.last().unwrap();
        let stale = GpuExpertTransferJobId {
            job_generation: latest.job_generation + 1,
            ..latest
        };
        assert!(matches!(
            runtime.expert_transfer_record(stale),
            Err(GpuError::StaleGeneration(_))
        ));
        let foreign = GpuExpertTransferJobId {
            runtime_epoch: latest.runtime_epoch + 1,
            ..latest
        };
        assert!(matches!(
            runtime.expert_transfer_record(foreign),
            Err(GpuError::InvalidArgument(_))
        ));
        let other = GpuRuntime::new().expect("other runtime");
        assert_ne!(
            other.runtime_epoch(),
            runtime.runtime_epoch(),
            "runtime epochs must be unique"
        );
    }

    #[test]
    fn synthetic_lifetime_observation_distinguishes_lifetime_history_and_phase_splits() {
        let (runtime, cpu) = cpu_runtime();
        let mut source = cpu_pageable(&runtime, cpu, 32);
        let mut destination = cpu_pageable(&runtime, cpu, 32);
        let mut first = runtime
            .submit_synthetic_expert_transfer(&source, &destination, 32, true)
            .expect("synthetic job");
        let pending = first.phase_observation();
        assert_eq!(
            pending.contract_version,
            GPU_EXPERT_TRANSFER_OBSERVATION_CONTRACT_VERSION
        );
        assert_eq!(pending.state, GpuExpertTransferState::Pending);
        assert!(pending.queue_ns.is_none());
        assert!(pending.copy_ns.is_none());
        assert!(pending.completion_wait_ns.is_none());
        assert_eq!(pending.provider_wait_ns, 0);
        assert_eq!(pending.provider_duration_ns, 0);
        first.synthetic_mark_completed();
        assert_eq!(
            first.query().expect("complete first"),
            GpuExpertTransferState::Completed
        );
        let completed = first.phase_observation();
        assert_eq!(completed.state, GpuExpertTransferState::Completed);
        assert!(completed.queue_ns.is_none());
        assert_eq!(completed.copy_ns, Some(42));
        assert_eq!(completed.completion_wait_ns, Some(0));
        assert_eq!(completed.provider_duration_ns, 42);

        for _ in 0..(MAX_EXPERT_TRANSFER_HISTORY + 2) {
            let mut job = runtime
                .submit_synthetic_expert_transfer(&source, &destination, 32, true)
                .expect("synthetic job");
            job.synthetic_mark_completed();
            assert_eq!(
                job.query().expect("complete"),
                GpuExpertTransferState::Completed
            );
        }
        let observation = runtime
            .expert_transfer_lifetime_observation()
            .expect("lifetime observation");
        assert_eq!(
            observation.contract_version,
            GPU_EXPERT_TRANSFER_OBSERVATION_CONTRACT_VERSION
        );
        assert_eq!(observation.runtime_epoch, runtime.runtime_epoch());
        assert_eq!(
            observation.completed_jobs,
            (MAX_EXPERT_TRANSFER_HISTORY + 3) as u64
        );
        assert_eq!(
            observation.lifetime_duration_ns_total,
            ((MAX_EXPERT_TRANSFER_HISTORY + 3) * 42) as u64
        );
        assert_eq!(
            observation.history_duration_ns_total,
            (MAX_EXPERT_TRANSFER_HISTORY * 42) as u64
        );
        assert_eq!(observation.lifetime_wait_ns_total, 0);
        assert_eq!(observation.history_wait_ns_total, 0);
        assert_eq!(observation.retained_failed_jobs, 0);
        assert_eq!(
            observation.retained_failure_recovery,
            crate::gpu::safety::GpuRecoveryRequirement::None
        );
        assert!(!observation.retained_failure_cleanup_supported);
        source.release().expect("release source");
        destination.release().expect("release destination");
        runtime.shutdown().expect("shutdown");
        drop(first);
    }

    #[test]
    fn synthetic_failure_retains_and_latches_process_in_child() {
        if std::env::var_os("FORGE_ASYNC_FAILURE_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test exe");
            let status = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "gpu::expert_transfer::tests::synthetic_failure_retains_and_latches_process_in_child",
                    "--nocapture",
                ])
                .env("FORGE_ASYNC_FAILURE_CHILD", "1")
                .status()
                .expect("spawn child");
            assert!(status.success(), "child failure test failed: {status}");
            assert!(!process_safety_observation().restart_required);
            return;
        }
        let (runtime, cpu) = cpu_runtime();
        let mut source = cpu_pageable(&runtime, cpu, 128);
        let mut destination = cpu_pageable(&runtime, cpu, 128);
        let mut job = runtime
            .submit_synthetic_expert_transfer(&source, &destination, 128, false)
            .expect("synthetic job");
        let identity = job.job_id();
        job.synthetic_mark_failed(GpuError::Cuda("injected transfer failure".to_string()));
        assert!(matches!(job.query(), Err(GpuError::Cuda(_))));
        assert_eq!(job.state(), GpuExpertTransferState::FailedRetained);
        assert_eq!(job.snapshot().failed_bytes, 128);
        assert_eq!(job.snapshot().completed_bytes, 0);
        assert!(job.snapshot().source_retained);
        assert!(job.snapshot().destination_retained);
        assert!(!job.snapshot().retentions_released);
        assert!(job.completion_fence().is_none());
        assert!(job.failure().is_some());
        assert!(matches!(job.query(), Err(GpuError::Cuda(_))));
        assert!(matches!(job.wait(), Err(GpuError::Cuda(_))));
        assert_eq!(
            job.request_cancel().unwrap(),
            GpuCancellationOutcome::FailedRetained
        );
        assert!(matches!(job.cancel(), Err(GpuError::Cuda(_))));
        let stats = runtime.expert_transfer_stats().unwrap();
        assert_eq!(stats.failed_jobs, 1);
        assert_eq!(stats.failed_bytes, 128);
        assert_eq!(stats.completed_bytes, 0);
        assert_eq!(stats.inflight_jobs, 0);
        assert_eq!(stats.unresolved_jobs, 1);
        assert_eq!(stats.retained_failed_jobs, 1);
        assert_eq!(stats.history_entries, 1);
        let lifetime = runtime
            .expert_transfer_lifetime_observation()
            .expect("lifetime observation");
        assert_eq!(lifetime.failed_jobs, 1);
        assert_eq!(lifetime.failed_bytes, 128);
        assert_eq!(lifetime.retained_failed_jobs, 1);
        assert_eq!(
            lifetime.retained_failure_recovery,
            crate::gpu::safety::GpuRecoveryRequirement::ProcessRestart
        );
        assert!(!lifetime.retained_failure_cleanup_supported);
        let record = runtime.expert_transfer_record(identity).unwrap().unwrap();
        assert_eq!(record.state, GpuExpertTransferState::FailedRetained);
        assert_eq!(record.failed_bytes, 128);
        assert!(process_safety_observation().restart_required);
        assert!(matches!(runtime.shutdown(), Err(GpuError::Busy(_))));
        assert!(matches!(source.release(), Err(GpuError::Busy(_))));
        assert!(matches!(destination.release(), Err(GpuError::Busy(_))));
        // Dropping the failed handle must leak all retained ownership; the
        // shutdown gate remains closed and counters are unchanged.
        drop(job);
        assert!(matches!(runtime.shutdown(), Err(GpuError::Busy(_))));
        let after = runtime.expert_transfer_stats().unwrap();
        assert_eq!(after.failed_jobs, 1);
        assert_eq!(after.failed_bytes, 128);
        assert_eq!(after.unresolved_jobs, 1);
        // Dropping the caller's own handles only drops their reference counts;
        // the leaked failed job still owns one retained handle per resource.
        drop(source);
        drop(destination);
        assert!(matches!(runtime.shutdown(), Err(GpuError::Busy(_))));
    }

    #[test]
    #[ignore = "requires CUDA driver (libcuda.so) and a CUDA GPU"]
    fn cuda_expert_transfer_native_operation_history_is_pruned() {
        let runtime = GpuRuntime::new().expect("runtime");
        let cuda = runtime
            .devices()
            .expect("devices")
            .into_iter()
            .find(|device| device.backend == GpuBackend::Cuda && device.available)
            .expect("CUDA device")
            .id;
        runtime.initialize_device(cuda).expect("initialize CUDA");
        let source = runtime
            .allocate_host_pinned(cuda, 4096)
            .expect("pinned source");
        let destination = runtime
            .allocate_device(cuda, 4096)
            .expect("device destination");
        source.write_host(0, &[0x7bu8; 4096]).expect("write source");
        let operation_count = || {
            let mut count = 0u32;
            let code =
                unsafe { raw::fgpu_runtime_operation_count(runtime.inner.handle, &mut count) };
            assert_eq!(code, raw::FGPU_OK);
            count
        };
        assert_eq!(operation_count(), 0);
        for _ in 0..(MAX_EXPERT_TRANSFER_HISTORY + 4) {
            let mut job = runtime
                .submit_expert_transfer(&source, 0, &destination, 0, 4096)
                .expect("submit job");
            assert_eq!(operation_count(), 1, "pending native operation is tracked");
            assert_eq!(
                job.wait_timeout(Duration::from_secs(10)).expect("job wait"),
                GpuExpertTransferState::Completed
            );
            assert_eq!(
                operation_count(),
                0,
                "completed operation metadata must be pruned immediately"
            );
        }
        let stats = runtime.expert_transfer_stats().expect("stats");
        assert_eq!(stats.history_entries, MAX_EXPERT_TRANSFER_HISTORY);
        assert_eq!(stats.history_evictions, 4);
        let mut source = source;
        let mut destination = destination;
        source.release().expect("release source");
        destination.release().expect("release destination");
        runtime.shutdown().expect("shutdown");
    }

    #[test]
    #[ignore = "requires CUDA driver (libcuda.so) and a CUDA GPU"]
    fn cuda_expert_transfer_failure_injection_retains_and_blocks_shutdown_in_child() {
        if std::env::var_os("FORGE_ASYNC_CUDA_FAILURE_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test exe");
            let status = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "gpu::expert_transfer::tests::cuda_expert_transfer_failure_injection_retains_and_blocks_shutdown_in_child",
                    "--ignored",
                    "--nocapture",
                ])
                .env("FORGE_ASYNC_CUDA_FAILURE_CHILD", "1")
                .status()
                .expect("spawn child");
            assert!(status.success(), "child CUDA failure test failed: {status}");
            assert!(!process_safety_observation().restart_required);
            return;
        }
        let runtime = GpuRuntime::new().expect("runtime");
        let cuda = runtime
            .devices()
            .expect("devices")
            .into_iter()
            .find(|device| device.backend == GpuBackend::Cuda && device.available)
            .expect("CUDA device")
            .id;
        runtime.initialize_device(cuda).expect("initialize CUDA");
        let source = runtime
            .allocate_host_pinned(cuda, 64 * 1024)
            .expect("pinned source");
        let destination = runtime
            .allocate_device(cuda, 64 * 1024)
            .expect("device destination");
        source
            .write_host(0, &[0x5au8; 64 * 1024])
            .expect("write source");
        let mut job = runtime
            .submit_expert_transfer(&source, 0, &destination, 0, 64 * 1024)
            .expect("submit job");
        let code =
            unsafe { raw::fgpu_test_force_device_quarantine(runtime.inner.handle, cuda.index()) };
        assert_eq!(code, raw::FGPU_OK);
        let error = job.query().expect_err("quarantined job query must fail");
        assert!(
            matches!(error, GpuError::Cuda(_) | GpuError::DeviceUnavailable(_)),
            "{error:?}"
        );
        assert_eq!(job.state(), GpuExpertTransferState::FailedRetained);
        assert_eq!(job.snapshot().failed_bytes, 64 * 1024);
        assert_eq!(job.snapshot().completed_bytes, 0);
        assert!(job.snapshot().source_retained);
        assert!(job.snapshot().destination_retained);
        assert!(job.failure().is_some());
        assert!(matches!(runtime.shutdown(), Err(GpuError::Busy(_))));
        let accounting = runtime
            .transfer_accounting()
            .expect("accounting after failure");
        assert_eq!(accounting.failed_bytes, 64 * 1024);
        assert_eq!(accounting.completed_bytes, 0);
        assert_eq!(accounting.unknown_bytes, 0);
        assert_eq!(accounting.quarantined_operations, 1);
        assert!(process_safety_observation().restart_required);
        drop(job);
        assert!(matches!(runtime.shutdown(), Err(GpuError::Busy(_))));
        // Intentionally leak destination/runtime state in child.
        drop(destination);
        std::mem::forget(source);
        std::mem::forget(runtime);
    }
    #[test]
    fn synthetic_multiple_jobs_progress_independently() {
        let (runtime, cpu) = cpu_runtime();
        let mut source_a = cpu_pageable(&runtime, cpu, 128);
        let mut destination_a = cpu_pageable(&runtime, cpu, 128);
        let mut source_b = cpu_pageable(&runtime, cpu, 64);
        let mut destination_b = cpu_pageable(&runtime, cpu, 64);
        let mut job_a = runtime
            .submit_synthetic_expert_transfer(&source_a, &destination_a, 128, true)
            .expect("job a");
        let mut job_b = runtime
            .submit_synthetic_expert_transfer(&source_b, &destination_b, 64, true)
            .expect("job b");
        assert!(job_a.job_id().job_id < job_b.job_id().job_id);
        assert_ne!(job_a.job_id().job_id, job_b.job_id().job_id);
        assert_eq!(job_a.state(), GpuExpertTransferState::Pending);
        assert_eq!(job_b.state(), GpuExpertTransferState::Pending);
        let stats = runtime.expert_transfer_stats().unwrap();
        assert_eq!(stats.submitted_jobs, 2);
        assert_eq!(stats.submitted_bytes, 192);
        assert_eq!(stats.inflight_jobs, 2);
        assert_eq!(stats.unresolved_jobs, 2);
        assert_eq!(stats.history_entries, 0);
        assert!(matches!(runtime.shutdown(), Err(GpuError::Busy(_))));

        // Complete the second job first: each job progresses independently.
        job_b.synthetic_mark_completed();
        assert_eq!(job_b.query().unwrap(), GpuExpertTransferState::Completed);
        let stats = runtime.expert_transfer_stats().unwrap();
        assert_eq!(stats.completed_jobs, 1);
        assert_eq!(stats.completed_bytes, 64);
        assert_eq!(stats.inflight_jobs, 1);
        assert_eq!(stats.unresolved_jobs, 1);
        assert_eq!(stats.history_entries, 1);
        assert!(runtime
            .expert_transfer_record(job_b.job_id())
            .unwrap()
            .is_some());
        assert!(runtime
            .expert_transfer_record(job_a.job_id())
            .unwrap()
            .is_none());
        assert!(matches!(runtime.shutdown(), Err(GpuError::Busy(_))));

        job_a.synthetic_mark_completed();
        assert_eq!(job_a.query().unwrap(), GpuExpertTransferState::Completed);
        // Repeated observations of either terminal handle do not double-account.
        assert_eq!(job_a.wait().unwrap(), GpuExpertTransferState::Completed);
        assert_eq!(job_b.wait().unwrap(), GpuExpertTransferState::Completed);
        let stats = runtime.expert_transfer_stats().unwrap();
        assert_eq!(stats.completed_jobs, 2);
        assert_eq!(stats.completed_bytes, 192);
        assert_eq!(stats.inflight_jobs, 0);
        assert_eq!(stats.unresolved_jobs, 0);
        assert_eq!(stats.history_entries, 2);
        let history = runtime.expert_transfer_history().unwrap();
        assert_eq!(history.len(), 2);
        assert_eq!(history[0].job_id, job_b.job_id());
        assert_eq!(history[1].job_id, job_a.job_id());
        assert_eq!(history[0].completed_bytes, 64);
        assert_eq!(history[1].completed_bytes, 128);
        drop(job_a);
        drop(job_b);
        source_a.release().expect("release source a");
        destination_a.release().expect("release destination a");
        source_b.release().expect("release source b");
        destination_b.release().expect("release destination b");
        runtime.shutdown().expect("shutdown after both complete");
    }

    #[test]
    fn synthetic_multiple_jobs_partial_failure_retains_failed_and_completes_sibling_in_child() {
        if std::env::var_os("FORGE_ASYNC_MULTI_FAILURE_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test exe");
            let status = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "gpu::expert_transfer::tests::synthetic_multiple_jobs_partial_failure_retains_failed_and_completes_sibling_in_child",
                    "--nocapture",
                ])
                .env("FORGE_ASYNC_MULTI_FAILURE_CHILD", "1")
                .status()
                .expect("spawn child");
            assert!(
                status.success(),
                "child multi-job failure test failed: {status}"
            );
            assert!(!process_safety_observation().restart_required);
            return;
        }
        let (runtime, cpu) = cpu_runtime();
        let mut source_a = cpu_pageable(&runtime, cpu, 128);
        let mut destination_a = cpu_pageable(&runtime, cpu, 128);
        let mut source_b = cpu_pageable(&runtime, cpu, 64);
        let mut destination_b = cpu_pageable(&runtime, cpu, 64);
        let mut job_a = runtime
            .submit_synthetic_expert_transfer(&source_a, &destination_a, 128, false)
            .expect("job a");
        let mut job_b = runtime
            .submit_synthetic_expert_transfer(&source_b, &destination_b, 64, false)
            .expect("job b");
        let identity_a = job_a.job_id();
        let identity_b = job_b.job_id();
        job_a.synthetic_mark_failed(GpuError::Cuda("injected multi-job failure".to_string()));
        assert!(matches!(job_a.query(), Err(GpuError::Cuda(_))));
        assert_eq!(job_a.state(), GpuExpertTransferState::FailedRetained);
        job_b.synthetic_mark_completed();
        assert_eq!(job_b.query().unwrap(), GpuExpertTransferState::Completed);
        assert_eq!(job_b.snapshot().completed_bytes, 64);
        assert!(!job_b.snapshot().source_retained);
        assert!(!job_b.snapshot().destination_retained);

        let stats = runtime.expert_transfer_stats().unwrap();
        assert_eq!(stats.submitted_jobs, 2);
        assert_eq!(stats.submitted_bytes, 192);
        assert_eq!(stats.completed_jobs, 1);
        assert_eq!(stats.completed_bytes, 64);
        assert_eq!(stats.failed_jobs, 1);
        assert_eq!(stats.failed_bytes, 128);
        assert_eq!(stats.inflight_jobs, 0);
        // The failed-retained job remains unresolved even though its sibling completed.
        assert_eq!(stats.unresolved_jobs, 1);
        assert_eq!(stats.retained_failed_jobs, 1);
        assert_eq!(stats.history_entries, 2);
        let history = runtime.expert_transfer_history().unwrap();
        assert_eq!(history.len(), 2);
        assert_eq!(history[0].job_id, identity_a);
        assert_eq!(history[0].state, GpuExpertTransferState::FailedRetained);
        assert_eq!(history[0].failed_bytes, 128);
        assert_eq!(history[1].job_id, identity_b);
        assert_eq!(history[1].state, GpuExpertTransferState::Completed);
        assert_eq!(history[1].completed_bytes, 64);
        assert!(process_safety_observation().restart_required);
        assert!(matches!(runtime.shutdown(), Err(GpuError::Busy(_))));

        // The completed sibling's job retentions were released exactly once,
        // but the process latch refuses all strict buffer releases until restart;
        // the failed job additionally retains both of its endpoints.
        assert!(!job_b.snapshot().source_retained);
        assert!(!job_b.snapshot().destination_retained);
        assert!(job_b.snapshot().retentions_released);
        assert!(matches!(source_b.release(), Err(GpuError::Busy(_))));
        assert!(matches!(destination_b.release(), Err(GpuError::Busy(_))));
        assert!(matches!(source_a.release(), Err(GpuError::Busy(_))));
        assert!(matches!(destination_a.release(), Err(GpuError::Busy(_))));
        assert!(job_a.snapshot().source_retained);
        assert!(job_a.snapshot().destination_retained);
        drop(job_a);
        drop(job_b);
        std::mem::forget(source_a);
        std::mem::forget(destination_a);
        std::mem::forget(source_b);
        std::mem::forget(destination_b);
        assert!(matches!(runtime.shutdown(), Err(GpuError::Busy(_))));
        let after = runtime.expert_transfer_stats().unwrap();
        assert_eq!(after.failed_jobs, 1);
        assert_eq!(after.completed_jobs, 1);
        assert_eq!(after.unresolved_jobs, 1);
    }

    #[test]
    #[ignore = "requires CUDA driver (libcuda.so) and a CUDA GPU"]
    fn cuda_expert_transfer_post_submit_fence_failure_records_retained_failure_in_child() {
        if std::env::var_os("FORGE_ASYNC_FENCE_FAILURE_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test exe");
            let status = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "gpu::expert_transfer::tests::cuda_expert_transfer_post_submit_fence_failure_records_retained_failure_in_child",
                    "--ignored",
                    "--nocapture",
                ])
                .env("FORGE_ASYNC_FENCE_FAILURE_CHILD", "1")
                .status()
                .expect("spawn child");
            assert!(
                status.success(),
                "child fence failure test failed: {status}"
            );
            assert!(!process_safety_observation().restart_required);
            return;
        }
        let runtime = GpuRuntime::new().expect("runtime");
        let cuda = runtime
            .devices()
            .expect("devices")
            .into_iter()
            .find(|device| device.backend == GpuBackend::Cuda && device.available)
            .expect("CUDA device")
            .id;
        runtime.initialize_device(cuda).expect("initialize CUDA");
        let bytes = 64 * 1024usize;
        let mut source = runtime
            .allocate_host_pinned(cuda, bytes as u64)
            .expect("pinned source");
        let mut destination = runtime
            .allocate_device(cuda, bytes as u64)
            .expect("device destination");
        source
            .write_host(0, &[0x7eu8; 64 * 1024])
            .expect("write source");
        runtime
            .inner
            .fail_expert_transfer_fence_once
            .store(true, Ordering::Release);
        let error = runtime
            .submit_expert_transfer(&source, 0, &destination, 0, bytes as u64)
            .expect_err("injected post-submit fence failure must return an error");
        assert!(matches!(error, GpuError::Internal(_)), "{error:?}");
        let stats = runtime
            .expert_transfer_stats()
            .expect("stats after failure");
        assert_eq!(stats.submitted_jobs, 1);
        assert_eq!(stats.submitted_bytes, bytes as u64);
        assert_eq!(stats.completed_jobs, 0);
        assert_eq!(stats.failed_jobs, 1);
        assert_eq!(stats.failed_bytes, bytes as u64);
        assert_eq!(stats.inflight_jobs, 0);
        assert_eq!(stats.unresolved_jobs, 1);
        assert_eq!(stats.retained_failed_jobs, 1);
        assert_eq!(stats.history_entries, 1);
        let history = runtime.expert_transfer_history().expect("history");
        assert_eq!(history.len(), 1);
        let record = &history[0];
        assert_eq!(record.state, GpuExpertTransferState::FailedRetained);
        assert_eq!(record.failed_bytes, bytes as u64);
        assert_eq!(record.completed_bytes, 0);
        assert!(record.source_retained);
        assert!(record.destination_retained);
        assert!(!record.retentions_released);
        assert!(record.stream_id > 0);
        assert!(record.native_operation_id > 0);
        assert_eq!(record.completion_event_id, 0);
        assert!(record.failure.is_some());
        assert!(process_safety_observation().restart_required);
        assert!(matches!(runtime.shutdown(), Err(GpuError::Busy(_))));
        assert!(matches!(source.release(), Err(GpuError::Busy(_))));
        assert!(matches!(destination.release(), Err(GpuError::Busy(_))));
        // Child exits after intentionally retaining unresolved ownership.
        std::mem::forget(source);
        std::mem::forget(destination);
        std::mem::forget(runtime);
    }

    #[test]
    fn expert_transfer_job_is_send_for_provider_abandonment_worker() {
        fn assert_send<T: Send>() {}
        assert_send::<GpuExpertTransferJob>();
    }

    #[test]
    fn synthetic_cancel_polls_completion_and_pending_request_is_non_interruptible() {
        let (runtime, cpu) = cpu_runtime();
        let mut source = cpu_pageable(&runtime, cpu, 128);
        let mut destination = cpu_pageable(&runtime, cpu, 128);
        let mut job = runtime
            .submit_synthetic_expert_transfer(&source, &destination, 128, false)
            .expect("synthetic job");
        assert!(matches!(
            job.wait_timeout(Duration::from_millis(1)),
            Err(GpuError::NotReady(_))
        ));
        assert_eq!(job.state(), GpuExpertTransferState::Pending);
        assert_eq!(
            job.request_cancel().unwrap(),
            GpuCancellationOutcome::CancellationRequestedNotInterruptible
        );
        assert_eq!(
            job.request_cancel().unwrap(),
            GpuCancellationOutcome::CancellationRequestedNotInterruptible
        );
        assert_eq!(job.state(), GpuExpertTransferState::Pending);
        assert_eq!(runtime.expert_transfer_stats().unwrap().unresolved_jobs, 1);
        assert!(matches!(
            job.cancel(),
            Err(GpuError::CancellationUnsupported(_))
        ));

        // Mark the backend complete without polling the job: request_cancel
        // must observe completion rather than misreport non-interruptibility.
        job.synthetic_mark_completed();
        assert_eq!(
            job.request_cancel().unwrap(),
            GpuCancellationOutcome::CompletedBeforeCancellation
        );
        assert_eq!(job.state(), GpuExpertTransferState::Completed);
        assert_eq!(job.cancel().unwrap(), GpuExpertTransferState::Completed);
        let stats = runtime.expert_transfer_stats().unwrap();
        assert_eq!(stats.completed_jobs, 1);
        assert_eq!(stats.completed_bytes, 128);
        assert_eq!(stats.unresolved_jobs, 0);
        drop(job);
        source.release().expect("release source");
        destination.release().expect("release destination");
        runtime.shutdown().expect("shutdown");
    }

    #[test]
    fn synthetic_abandon_completed_returns_completed_before_cancellation() {
        let (runtime, cpu) = cpu_runtime();
        let mut source = cpu_pageable(&runtime, cpu, 64);
        let mut destination = cpu_pageable(&runtime, cpu, 64);
        let mut job = runtime
            .submit_synthetic_expert_transfer(&source, &destination, 64, false)
            .expect("synthetic job");
        job.synthetic_mark_completed();
        assert_eq!(
            job.abandon().unwrap(),
            GpuCancellationOutcome::CompletedBeforeCancellation
        );
        let stats = runtime.expert_transfer_stats().unwrap();
        assert_eq!(stats.completed_jobs, 1);
        assert_eq!(stats.completed_bytes, 64);
        assert_eq!(stats.unresolved_jobs, 0);
        source.release().expect("release source");
        destination.release().expect("release destination");
        runtime.shutdown().expect("shutdown");
    }

    #[test]
    fn synthetic_abandon_pending_retains_until_provider_worker_completes() {
        let (runtime, cpu) = cpu_runtime();
        let mut source = cpu_pageable(&runtime, cpu, 96);
        let mut destination = cpu_pageable(&runtime, cpu, 96);
        let mut job = runtime
            .submit_synthetic_expert_transfer(&source, &destination, 96, false)
            .expect("synthetic job");
        let identity = job.job_id();
        let gate = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        job.synthetic_set_poll_completion_gate(std::sync::Arc::clone(&gate));
        assert_eq!(
            job.abandon().unwrap(),
            GpuCancellationOutcome::AbandonedPendingCompletion
        );

        // The provider worker still retains endpoint reservations and keeps
        // shutdown blocked until completion is proven.
        std::thread::sleep(Duration::from_millis(2));
        let pending_stats = runtime.expert_transfer_stats().unwrap();
        assert_eq!(pending_stats.completed_jobs, 0);
        assert_eq!(pending_stats.unresolved_jobs, 1);
        assert!(matches!(source.release(), Err(GpuError::Busy(_))));
        assert!(matches!(destination.release(), Err(GpuError::Busy(_))));
        assert!(matches!(runtime.shutdown(), Err(GpuError::Busy(_))));

        gate.store(true, Ordering::Release);
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let stats = runtime.expert_transfer_stats().unwrap();
            if stats.completed_jobs == 1 && stats.unresolved_jobs == 0 {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "abandoned job did not complete: {stats:?}"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        let record = runtime
            .expert_transfer_record(identity)
            .unwrap()
            .expect("isolated terminal snapshot after abandoned display");
        assert_eq!(record.state, GpuExpertTransferState::Completed);
        assert_eq!(record.completed_bytes, 96);
        assert!(record.retentions_released);
        source.release().expect("release source after worker");
        destination
            .release()
            .expect("release destination after worker");
        runtime
            .shutdown()
            .expect("shutdown after abandoned completion");
    }
}
