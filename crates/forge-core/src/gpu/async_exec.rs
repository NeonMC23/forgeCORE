//! R13 native asynchronous execution foundation.
//!
//! This module provides a completion handle for native CUDA operations whose
//! kernels run asynchronously on the ggml CUDA backend stream. An operation
//! owns a completion fence recorded on that stream, keeps the resource leases
//! and input/output tensors alive until completion is observed, and exposes
//! targeted `query`/`wait`/`wait_timeout` without forcing a global backend
//! synchronization. Dropping an in-flight operation waits on its own
//! completion fence before releasing retentions.
//!
//! In-flight cancellation is not supported by CUDA streams; `cancel` returns
//! `GpuError::CancellationUnsupported` while the operation is pending and
//! leaves it unchanged. Validation failures before submission do not create
//! an operation and leave resources reusable.
//!
//! `GpuAsyncOperation` and `GpuAsyncTensor` own non-`Send` tensors/leases and
//! must be drained on their owner thread. To stop waiting without blocking,
//! transfer them to a [`GpuOwnerRetirementQueue`](crate::GpuOwnerRetirementQueue)
//! created on that thread and call `drain()` there after native work completes.
//! Drop without explicit retirement keeps its blocking/fail-closed behavior.

use std::collections::BTreeSet;
use std::fmt;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use forge_staging::gpu_driver as raw;

use crate::gpu::backend::GpuGgmlSession;
use crate::gpu::cancellation::GpuCancellationOutcome;
use crate::gpu::retirement::GpuRetirementAssociation;
use crate::gpu::safety::{
    self, GpuFailure, GpuFailureCause, GpuFailureSource, GpuOperationObservation,
    GpuOperationSafetyState, GpuRecoveryRequirement,
};
use crate::gpu::{GpuDeviceId, GpuError, GpuEventState, GpuResourceFence};
use crate::native_streaming::{
    NativeStreamingLease, NativeStreamingLeaseMode, NativeStreamingOperationLease,
};
use crate::tensor::Tensor;

/// Version of the R13 native asynchronous execution contract.
pub const GPU_ASYNC_EXECUTION_CONTRACT_VERSION: u32 = 1;

/// Completion state of an asynchronous native operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuAsyncState {
    Pending,
    Completed,
    Failed,
}

fn now_unix_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0)
}

fn failure_from_native_error(error: &GpuError) -> GpuFailure {
    let code = unsafe { raw::fgpu_last_cuda_result() };
    let cuda_code = (code != 0).then_some(code);
    safety::failure_from_error(error, GpuFailureSource::GgmlBackend, cuda_code)
}

/// Handle for one submitted asynchronous native operation.
///
/// The handle owns its completion fence, operation/read/write leases and
/// retained tensors. A completed operation releases them once. A failed
/// operation retains them in a terminal quarantine and never releases them
/// until process exit.
pub struct GpuAsyncOperation {
    fence: Option<GpuResourceFence>,
    operation_leases: Option<Vec<NativeStreamingOperationLease>>,
    leases: Option<Vec<NativeStreamingLease>>,
    retained: Option<Vec<Tensor>>,
    state: GpuAsyncState,
    failure: Option<GpuFailure>,
    submitted_ns: u64,
    completion_consumption: bool,
    retirement: Option<GpuRetirementAssociation>,
}

impl fmt::Debug for GpuAsyncOperation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GpuAsyncOperation")
            .field(
                "event_id",
                &self.fence.as_ref().map(|fence| fence.event_id()),
            )
            .field("device", &self.fence.as_ref().map(|fence| fence.device()))
            .field("state", &self.state)
            .field("submitted_ns", &self.submitted_ns)
            .field(
                "operation_leases",
                &self.operation_leases.as_ref().map_or(0, Vec::len),
            )
            .field("leases", &self.leases.as_ref().map_or(0, Vec::len))
            .field(
                "retained_tensors",
                &self.retained.as_ref().map_or(0, Vec::len),
            )
            .field("completion_consumption", &self.completion_consumption)
            .finish()
    }
}

impl GpuAsyncOperation {
    pub(crate) fn new(
        fence: GpuResourceFence,
        operation_leases: Vec<NativeStreamingOperationLease>,
        leases: Vec<NativeStreamingLease>,
        retained: Vec<Tensor>,
    ) -> Self {
        Self {
            fence: Some(fence),
            operation_leases: Some(operation_leases),
            leases: Some(leases),
            retained: Some(retained),
            state: GpuAsyncState::Pending,
            failure: None,
            submitted_ns: now_unix_ns(),
            completion_consumption: false,
            retirement: None,
        }
    }

    /// Attach the owning GPU session's retirement association so retirement
    /// queues can update that session's shutdown gate.
    pub(crate) fn with_retirement_association(
        mut self,
        association: Option<GpuRetirementAssociation>,
    ) -> Self {
        self.retirement = association;
        self
    }

    pub(crate) fn retirement_association(&self) -> Option<&GpuRetirementAssociation> {
        self.retirement.as_ref()
    }

    /// Defer consumption accounting for the operation's resource leases until
    /// the completion fence is proven complete. Failed operations never
    /// increment consumption counters.
    pub(crate) fn with_completion_consumption(mut self) -> Self {
        self.completion_consumption = true;
        self
    }

    /// Completion fence recorded on the native backend stream. It can be used
    /// with `GpuResourceFence::wait_on_stream` to order an R12.0 stream after
    /// this native operation.
    pub fn completion_fence(&self) -> &GpuResourceFence {
        self.fence
            .as_ref()
            .expect("async completion fence is retained while handle is live")
    }

    /// CUDA device of the completion event.
    pub fn device(&self) -> GpuDeviceId {
        self.completion_fence().device()
    }

    /// Wall-clock submission timestamp in nanoseconds since the Unix epoch.
    pub fn submitted_ns(&self) -> u64 {
        self.submitted_ns
    }

    /// Cached completion state without polling.
    pub fn state(&self) -> GpuAsyncState {
        self.state
    }

    fn affected_resource_count(&self) -> u32 {
        let mut ids = BTreeSet::new();
        if let Some(leases) = &self.operation_leases {
            for lease in leases {
                for reference in lease.resources() {
                    ids.insert(reference.resource_id);
                }
            }
        }
        if let Some(leases) = &self.leases {
            for lease in leases {
                ids.insert(lease.resource_id());
            }
        }
        ids.len().min(u32::MAX as usize) as u32
    }

    /// Bounded safety observation for this operation. Read-only.
    pub fn safety(&self) -> GpuOperationObservation {
        let operation_leases = self.operation_leases.as_ref().map_or(0, Vec::len);
        let mut read_leases = 0u32;
        let mut write_leases = 0u32;
        if let Some(leases) = &self.leases {
            for lease in leases {
                match lease.mode() {
                    NativeStreamingLeaseMode::SharedRead => read_leases += 1,
                    NativeStreamingLeaseMode::ExclusiveWrite => write_leases += 1,
                }
            }
        }
        let state = match self.state {
            GpuAsyncState::Pending => GpuOperationSafetyState::InFlight,
            GpuAsyncState::Completed => GpuOperationSafetyState::Completed,
            GpuAsyncState::Failed => GpuOperationSafetyState::FailedRetained,
        };
        GpuOperationObservation {
            contract_version: safety::GPU_SAFETY_CONTRACT_VERSION,
            state,
            failure: self.failure.clone(),
            affected_resources: self.affected_resource_count(),
            retained_operation_leases: operation_leases.min(u32::MAX as usize) as u32,
            retained_read_leases: read_leases,
            retained_write_leases: write_leases,
            retained_tensors: self
                .retained
                .as_ref()
                .map_or(0, Vec::len)
                .min(u32::MAX as usize) as u32,
            retained_transfer_operations: 0,
            recovery: if matches!(state, GpuOperationSafetyState::FailedRetained) {
                GpuRecoveryRequirement::ProcessRestart
            } else {
                GpuRecoveryRequirement::None
            },
        }
    }

    fn release_retentions(&mut self) {
        let _ = self.operation_leases.take();
        let _ = self.leases.take();
        let _ = self.retained.take();
    }

    fn mark_failed_with(&mut self, failure: GpuFailure) {
        if self.state == GpuAsyncState::Failed {
            return;
        }
        self.state = GpuAsyncState::Failed;
        self.completion_consumption = false;
        self.failure = Some(failure.clone());
        if let Some(operation_leases) = &self.operation_leases {
            for lease in operation_leases {
                lease.quarantine(failure.clone());
            }
        }
        let retained_operations = self
            .operation_leases
            .as_ref()
            .map_or(1, |leases| leases.len().max(1) as u64);
        let resources = self.affected_resource_count() as u64;
        safety::latch_process(&failure, retained_operations, resources);
        // Deliberately do not clear leases or retained tensors.
    }

    fn mark_failed_from_error(&mut self, error: &GpuError) {
        let failure = failure_from_native_error(error);
        self.mark_failed_with(failure);
    }

    fn mark_completed(&mut self) {
        if self.completion_consumption {
            if let Some(leases) = &self.operation_leases {
                for lease in leases {
                    lease.record_completed_consumption();
                }
            }
            self.completion_consumption = false;
        }
        self.state = GpuAsyncState::Completed;
        self.release_retentions();
    }

    /// Non-blocking completion poll. On completion, releases operation leases,
    /// read/write leases and retained tensors so deferred resource destruction
    /// can proceed. On failure, retains all ownership and enters terminal
    /// process quarantine.
    pub fn query(&mut self) -> Result<GpuAsyncState, GpuError> {
        if self.state != GpuAsyncState::Pending {
            return Ok(self.state);
        }
        let fence = self
            .fence
            .as_ref()
            .expect("pending async operation retains completion fence");
        match fence.query() {
            Ok(GpuEventState::Complete) => {
                self.mark_completed();
                Ok(GpuAsyncState::Completed)
            }
            Ok(GpuEventState::Pending) => Ok(GpuAsyncState::Pending),
            Ok(GpuEventState::NeverRecorded) => {
                let failure = safety::new_failure(
                    GpuFailureCause::EventNotRecorded,
                    GpuFailureSource::GgmlBackend,
                    "async completion event was not recorded",
                );
                self.mark_failed_with(failure);
                Err(GpuError::InvalidState(
                    "async completion event was not recorded".to_string(),
                ))
            }
            Err(error) => {
                self.mark_failed_from_error(&error);
                Err(error)
            }
        }
    }

    /// Block on the operation's own completion event (targeted wait, not a
    /// global backend/device synchronization).
    pub fn wait(&mut self) -> Result<GpuAsyncState, GpuError> {
        if self.state != GpuAsyncState::Pending {
            return Ok(self.state);
        }
        let fence = self
            .fence
            .as_ref()
            .expect("pending async operation retains completion fence");
        match fence.wait() {
            Ok(_) => {
                self.mark_completed();
                Ok(GpuAsyncState::Completed)
            }
            Err(error) => {
                self.mark_failed_from_error(&error);
                Err(error)
            }
        }
    }

    /// Poll until completion or `timeout`. On timeout returns
    /// `GpuError::NotReady` and leaves the operation pending.
    pub fn wait_timeout(&mut self, timeout: Duration) -> Result<GpuAsyncState, GpuError> {
        if self.state != GpuAsyncState::Pending {
            return Ok(self.state);
        }
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            return Err(GpuError::InvalidArgument(
                "async operation wait timeout is too large".to_string(),
            ));
        };
        loop {
            let fence = self
                .fence
                .as_ref()
                .expect("pending async operation retains completion fence");
            match fence.query() {
                Ok(GpuEventState::Complete) => {
                    self.mark_completed();
                    return Ok(GpuAsyncState::Completed);
                }
                Ok(GpuEventState::Pending) => {}
                Ok(GpuEventState::NeverRecorded) => {
                    let failure = safety::new_failure(
                        GpuFailureCause::EventNotRecorded,
                        GpuFailureSource::GgmlBackend,
                        "async completion event was not recorded",
                    );
                    self.mark_failed_with(failure);
                    return Err(GpuError::InvalidState(
                        "async completion event was not recorded".to_string(),
                    ));
                }
                Err(error) => {
                    self.mark_failed_from_error(&error);
                    return Err(error);
                }
            }
            if Instant::now() >= deadline {
                return Err(GpuError::NotReady(
                    "async operation wait timed out".to_string(),
                ));
            }
            std::thread::sleep(Duration::from_micros(50));
        }
    }

    /// Request cancellation with an explicit additive outcome.
    ///
    /// Completion/failure is polled first. In-flight CUDA work cannot be
    /// interrupted; a pending operation remains pending/retained. Completed
    /// operations report completion before the request, failed operations
    /// report fail-closed retention, and repeated requests are idempotent.
    pub fn request_cancel(&mut self) -> Result<GpuCancellationOutcome, GpuError> {
        match self.state {
            GpuAsyncState::Completed => {
                return Ok(GpuCancellationOutcome::CompletedBeforeCancellation)
            }
            GpuAsyncState::Failed => return Ok(GpuCancellationOutcome::FailedRetained),
            GpuAsyncState::Pending => {}
        }
        match self.query() {
            Ok(GpuAsyncState::Pending) => {
                Ok(GpuCancellationOutcome::CancellationRequestedNotInterruptible)
            }
            Ok(GpuAsyncState::Completed) => Ok(GpuCancellationOutcome::CompletedBeforeCancellation),
            Ok(GpuAsyncState::Failed) => Ok(GpuCancellationOutcome::FailedRetained),
            Err(error) => {
                if self.state == GpuAsyncState::Failed {
                    Ok(GpuCancellationOutcome::FailedRetained)
                } else {
                    Err(error)
                }
            }
        }
    }

    /// Cancel this operation when safe. In-flight CUDA operations cannot be
    /// cancelled; returns `CancellationUnsupported` and leaves the operation
    /// pending. An already completed/failed operation returns its state.
    pub fn cancel(&mut self) -> Result<GpuAsyncState, GpuError> {
        match self.state {
            GpuAsyncState::Completed => Ok(GpuAsyncState::Completed),
            GpuAsyncState::Failed => Ok(GpuAsyncState::Failed),
            GpuAsyncState::Pending => match self.request_cancel()? {
                GpuCancellationOutcome::CancellationRequestedNotInterruptible => {
                    Err(GpuError::CancellationUnsupported(
                        "in-flight native operation cancellation is not supported".to_string(),
                    ))
                }
                GpuCancellationOutcome::CompletedBeforeCancellation => Ok(GpuAsyncState::Completed),
                GpuCancellationOutcome::FailedRetained => Err(GpuError::DeviceUnavailable(
                    "async operation failed; completion/resources are retained".to_string(),
                )),
                _ => Err(GpuError::Internal(
                    "unexpected async cancellation outcome".to_string(),
                )),
            },
        }
    }
}

impl Drop for GpuAsyncOperation {
    fn drop(&mut self) {
        if self.state == GpuAsyncState::Pending {
            let _ = self.wait();
        }
        if self.state == GpuAsyncState::Completed {
            self.release_retentions();
            return;
        }
        // Failed/quarantined: never run destructors for retained leases,
        // tensors or the completion fence. Ownership remains allocated until
        // process exit.
        if let Some(fence) = self.fence.take() {
            std::mem::forget(fence);
        }
        if let Some(leases) = self.operation_leases.take() {
            std::mem::forget(leases);
        }
        if let Some(leases) = self.leases.take() {
            std::mem::forget(leases);
        }
        if let Some(retained) = self.retained.take() {
            std::mem::forget(retained);
        }
    }
}

/// Asynchronous native tensor result paired with its completion handle.
///
/// The output tensor and all inputs/leases stay alive until completion is
/// observed. `wait` consumes the handle and returns the output tensor only on
/// a proven completion. A failed operation never returns its output.
pub struct GpuAsyncTensor {
    output: Option<Tensor>,
    operation: Option<GpuAsyncOperation>,
}

impl fmt::Debug for GpuAsyncTensor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GpuAsyncTensor")
            .field("has_output", &self.output.is_some())
            .field("operation", &self.operation)
            .finish()
    }
}

impl GpuAsyncTensor {
    pub(crate) fn new(output: Tensor, operation: GpuAsyncOperation) -> Self {
        Self {
            output: Some(output),
            operation: Some(operation),
        }
    }

    /// Output tensor. Valid for reading after completion is observed.
    pub fn output(&self) -> &Tensor {
        self.output
            .as_ref()
            .expect("async tensor output is present while handle is alive")
    }

    /// Borrow the completion operation.
    pub fn operation(&self) -> &GpuAsyncOperation {
        self.operation
            .as_ref()
            .expect("async tensor operation is present while handle is alive")
    }

    /// Mutably borrow the completion operation.
    pub fn operation_mut(&mut self) -> &mut GpuAsyncOperation {
        self.operation
            .as_mut()
            .expect("async tensor operation is present while handle is alive")
    }

    /// Completion fence recorded after this operation.
    pub fn completion_fence(&self) -> &GpuResourceFence {
        self.operation().completion_fence()
    }

    /// Bounded safety observation for the underlying operation.
    pub fn safety(&self) -> GpuOperationObservation {
        self.operation().safety()
    }

    pub fn query(&mut self) -> Result<GpuAsyncState, GpuError> {
        self.operation_mut().query()
    }

    pub fn wait_timeout(&mut self, timeout: Duration) -> Result<GpuAsyncState, GpuError> {
        self.operation_mut().wait_timeout(timeout)
    }

    pub fn request_cancel(&mut self) -> Result<GpuCancellationOutcome, GpuError> {
        self.operation_mut().request_cancel()
    }

    pub fn cancel(&mut self) -> Result<GpuAsyncState, GpuError> {
        self.operation_mut().cancel()
    }

    /// Wait for completion and return the output tensor only when completion
    /// is proven. If the operation is failed, the output remains quarantined
    /// and an error is returned.
    pub fn wait(mut self) -> Result<Tensor, GpuError> {
        let mut operation = self
            .operation
            .take()
            .expect("async tensor operation is present while handle is alive");
        match operation.wait() {
            Ok(GpuAsyncState::Completed) => {
                let output = self
                    .output
                    .take()
                    .expect("async tensor output is present while handle is alive");
                drop(operation);
                Ok(output)
            }
            Err(error) => {
                if let Some(output) = self.output.take() {
                    std::mem::forget(output);
                }
                std::mem::forget(operation);
                Err(error)
            }
            Ok(_) => {
                if let Some(output) = self.output.take() {
                    std::mem::forget(output);
                }
                std::mem::forget(operation);
                Err(GpuError::InvalidState(
                    "async operation failed; output is quarantined".to_string(),
                ))
            }
        }
    }
}

impl Drop for GpuAsyncTensor {
    fn drop(&mut self) {
        if let Some(mut operation) = self.operation.take() {
            let completed = matches!(operation.wait(), Ok(GpuAsyncState::Completed));
            if completed {
                // Normal Drop of operation and output runs here.
                drop(operation);
            } else {
                if let Some(output) = self.output.take() {
                    std::mem::forget(output);
                }
                std::mem::forget(operation);
            }
        }
    }
}

/// Record a completion fence on the native backend stream after an async
/// operation was queued.
///
/// If the fence cannot be established, completion is uncertain: record the
/// post-submission failure and latch process quarantine. Callers must retain
/// their queued output tensors and leases until process exit instead of
/// dropping them. The admission-gated public `synchronize` path is deliberately
/// not used here as a fallback because invoking a native backend drain after a
/// quarantine is forbidden by the safety contract.
pub(crate) fn record_completion_or_drain(
    session: &GpuGgmlSession,
) -> Result<GpuResourceFence, GpuError> {
    match session.record_completion_fence_raw() {
        Ok(fence) => Ok(fence),
        Err(error) => {
            session.note_post_submission_error(&error);
            Err(error)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::safety::{process_safety_observation, GpuScopeHealth};
    use crate::gpu::{GpuBackend, GpuRuntime};
    use crate::native_streaming::{
        NativeBindingEvidence, NativeStreamingOwnership, NativeStreamingPlacement,
        NativeStreamingRegistry, NativeStreamingReleaseState, NativeStreamingResourceDescriptor,
        NativeStreamingResourceRef,
    };
    use crate::streaming::StreamingResourceKind;

    #[test]
    fn completed_async_operation_cancel_reports_completion_before_cancellation() {
        let runtime = GpuRuntime::new().expect("runtime");
        let cpu = runtime
            .devices()
            .expect("devices")
            .into_iter()
            .find(|device| device.backend == GpuBackend::Cpu)
            .expect("cpu")
            .id;
        let stream = runtime.default_stream(cpu).expect("default stream");
        let event = runtime.create_event(cpu).expect("event");
        event.record(&stream).expect("record event");
        let fence = GpuResourceFence::from_event(event);
        let mut operation = GpuAsyncOperation::new(fence, Vec::new(), Vec::new(), Vec::new());
        assert_eq!(
            operation.request_cancel().unwrap(),
            GpuCancellationOutcome::CompletedBeforeCancellation
        );
        assert_eq!(operation.state(), GpuAsyncState::Completed);
        assert_eq!(
            operation.cancel().expect("legacy cancel completed"),
            GpuAsyncState::Completed
        );
    }

    #[test]
    fn oversized_async_operation_wait_timeout_is_rejected_before_polling() {
        let runtime = GpuRuntime::new().expect("runtime");
        let cpu = runtime
            .devices()
            .expect("devices")
            .into_iter()
            .find(|device| device.backend == GpuBackend::Cpu)
            .expect("cpu")
            .id;
        let stream = runtime.default_stream(cpu).expect("default stream");
        let event = runtime.create_event(cpu).expect("event");
        event.record(&stream).expect("record event");
        let fence = GpuResourceFence::from_event(event);
        let mut operation = GpuAsyncOperation::new(fence, Vec::new(), Vec::new(), Vec::new());
        assert_eq!(operation.state(), GpuAsyncState::Pending);
        assert!(matches!(
            operation.wait_timeout(Duration::MAX),
            Err(GpuError::InvalidArgument(_))
        ));
        assert_eq!(operation.state(), GpuAsyncState::Pending);
        assert_eq!(
            operation.wait().expect("recorded CPU fence completes"),
            GpuAsyncState::Completed
        );
    }

    #[test]
    fn failed_async_operation_retains_resources_in_child_process() {
        if std::env::var_os("FORGE_R15_ASYNC_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test exe");
            let status = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "gpu::async_exec::tests::failed_async_operation_retains_resources_in_child_process",
                    "--nocapture",
                ])
                .env("FORGE_R15_ASYNC_CHILD", "1")
                .status()
                .expect("spawn child");
            assert!(
                status.success(),
                "child async quarantine test failed: {status}"
            );
            return;
        }

        let runtime = GpuRuntime::new().expect("runtime");
        let cpu = runtime
            .devices()
            .expect("devices")
            .into_iter()
            .find(|device| device.backend == GpuBackend::Cpu)
            .expect("cpu")
            .id;
        let event = runtime.create_event(cpu).expect("event");
        let fence = GpuResourceFence::from_event(event);
        let registry = NativeStreamingRegistry::new();
        let descriptor = NativeStreamingResourceDescriptor {
            kind: StreamingResourceKind::Dense,
            resource_id: 11,
            resource_generation: 1,
            tensor_name: Some("blk.0.w".to_string()),
            expert: None,
            layer: Some(0),
            byte_size: 64,
            alignment: 64,
            placement: NativeStreamingPlacement::ExternalDevice,
            ownership: NativeStreamingOwnership::RuntimeOwned,
            immutable: false,
            device: Some(cpu),
        };
        registry
            .register(descriptor, Box::new(()), NativeBindingEvidence::default())
            .expect("register");
        let operation_lease = registry
            .begin_operation(&[NativeStreamingResourceRef::new(11, 1)])
            .expect("operation lease");
        operation_lease
            .accumulate_completion_io(11, 1, 2, 4)
            .expect("weighted completion I/O");
        let read_lease = registry
            .acquire_lease(11, 1, NativeStreamingLeaseMode::SharedRead)
            .expect("read lease");
        let mut operation =
            GpuAsyncOperation::new(fence, vec![operation_lease], vec![read_lease], Vec::new())
                .with_completion_consumption();
        assert_eq!(operation.state(), GpuAsyncState::Pending);
        assert!(operation.query().is_err());
        assert_eq!(operation.state(), GpuAsyncState::Failed);
        assert_eq!(
            registry.observation(11, 1).unwrap().consume_count,
            0,
            "failed completion must not record consumption"
        );
        assert_eq!(registry.state().total_consumptions, 0);
        assert_eq!(
            operation.request_cancel().unwrap(),
            GpuCancellationOutcome::FailedRetained
        );
        let safety = operation.safety();
        assert_eq!(safety.state, GpuOperationSafetyState::FailedRetained);
        assert_eq!(safety.retained_operation_leases, 1);
        assert_eq!(safety.retained_read_leases, 1);
        assert_eq!(operation.operation_leases.as_ref().map_or(0, Vec::len), 1);
        assert_eq!(operation.leases.as_ref().map_or(0, Vec::len), 1);
        assert_eq!(
            registry.safety_observation().health,
            GpuScopeHealth::Quarantined
        );
        let resource = registry.observation(11, 1).expect("resource observation");
        assert_eq!(resource.active_readers, 1);
        assert_eq!(resource.inflight_operations, 1);
        let (outcome, completion) = registry.release_with_completion(11, 1).expect("release");
        assert!(outcome.deferred);
        assert_eq!(
            completion.query().state,
            NativeStreamingReleaseState::ReleaseRequested
        );
        drop(operation);
        // Dropping the failed operation must not decrement leases or destroy
        // the resource.
        assert_eq!(
            completion.query().state,
            NativeStreamingReleaseState::ReleaseRequested
        );
        assert!(process_safety_observation().restart_required);
    }

    #[test]
    fn completion_fence_failure_latches_and_quarantines_session_in_child() {
        if std::env::var_os("FORGE_R15_COMPLETION_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test exe");
            let status = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "gpu::async_exec::tests::completion_fence_failure_latches_and_quarantines_session_in_child",
                    "--nocapture",
                ])
                .env("FORGE_R15_COMPLETION_CHILD", "1")
                .status()
                .expect("spawn child");
            assert!(
                status.success(),
                "child completion-failure test failed: {status}"
            );
            return;
        }
        let runtime = GpuRuntime::new().expect("runtime");
        let cpu = runtime
            .devices()
            .expect("devices")
            .into_iter()
            .find(|device| device.backend == GpuBackend::Cpu)
            .expect("cpu")
            .id;
        let session = runtime.open_ggml_backend(cpu).expect("CPU ggml session");
        assert_eq!(session.safety_observation().health, GpuScopeHealth::Healthy);
        let error = record_completion_or_drain(&session)
            .expect_err("CPU session has no CUDA event interop procs");
        assert!(
            error.to_string().contains("not a CUDA ggml device")
                || error.to_string().contains("CUDA"),
            "{error}"
        );
        let safety = session.safety_observation();
        assert_eq!(safety.health, GpuScopeHealth::Quarantined);
        assert!(!safety.can_accept_work);
        assert!(safety.failure.is_some());
        assert_eq!(
            safety.failure.as_ref().map(|failure| failure.source),
            Some(crate::gpu::safety::GpuFailureSource::GgmlBackend)
        );
        let process = process_safety_observation();
        assert!(process.restart_required);
        assert_eq!(process.counters.failures_observed, 1);
        assert_eq!(process.counters.operations_retained, 1);
    }

    #[test]
    fn completion_consumption_is_recorded_once_after_proven_completion() {
        let runtime = GpuRuntime::new().expect("runtime");
        let cpu = runtime
            .devices()
            .expect("devices")
            .into_iter()
            .find(|device| device.backend == GpuBackend::Cpu)
            .expect("cpu")
            .id;
        let stream = runtime.default_stream(cpu).expect("default stream");
        let registry = NativeStreamingRegistry::new();
        let descriptor = |resource_id| NativeStreamingResourceDescriptor {
            kind: StreamingResourceKind::Dense,
            resource_id,
            resource_generation: 1,
            tensor_name: Some("blk.0.w".to_string()),
            expert: None,
            layer: Some(0),
            byte_size: 64,
            alignment: 64,
            placement: NativeStreamingPlacement::ExternalDevice,
            ownership: NativeStreamingOwnership::RuntimeOwned,
            immutable: false,
            device: Some(cpu),
        };
        registry
            .register(
                descriptor(12),
                Box::new(()),
                NativeBindingEvidence::default(),
            )
            .expect("register");
        let operation_lease = registry
            .begin_operation(&[NativeStreamingResourceRef::new(12, 1)])
            .expect("operation lease");
        let read_lease = registry
            .acquire_lease(12, 1, NativeStreamingLeaseMode::SharedRead)
            .expect("read lease");
        let fence = stream.record_fence().expect("CPU completion fence");
        let mut operation =
            GpuAsyncOperation::new(fence, vec![operation_lease], vec![read_lease], Vec::new())
                .with_completion_consumption();
        assert_eq!(operation.state(), GpuAsyncState::Pending);
        assert_eq!(
            registry.observation(12, 1).unwrap().consume_count,
            0,
            "enqueue must not record consumption before completion"
        );
        assert_eq!(registry.state().total_consumptions, 0);
        assert_eq!(operation.wait().expect("wait"), GpuAsyncState::Completed);
        let observation = registry.observation(12, 1).unwrap();
        assert_eq!(observation.consume_count, 1);
        assert_eq!(observation.read_count, 1);
        assert_eq!(registry.state().total_consumptions, 1);
        assert_eq!(
            operation.wait().expect("repeated wait"),
            GpuAsyncState::Completed
        );
        assert_eq!(registry.observation(12, 1).unwrap().consume_count, 1);
        let release_first = registry.release(12, 1).expect("release completed resource");
        assert!(!release_first.deferred);

        // Completion accounting also works when release is requested while the
        // operation is in flight and the resource leaves the active registry.
        registry
            .register(
                descriptor(13),
                Box::new(()),
                NativeBindingEvidence::default(),
            )
            .expect("register second");
        let operation_lease = registry
            .begin_operation(&[NativeStreamingResourceRef::new(13, 1)])
            .expect("second operation lease");
        let read_lease = registry
            .acquire_lease(13, 1, NativeStreamingLeaseMode::SharedRead)
            .expect("second read lease");
        let (outcome, completion) = registry
            .release_with_completion(13, 1)
            .expect("in-flight release");
        assert!(outcome.deferred);
        assert_eq!(
            completion.query().state,
            NativeStreamingReleaseState::ReleaseRequested
        );
        let fence = stream.record_fence().expect("second completion fence");
        let mut operation =
            GpuAsyncOperation::new(fence, vec![operation_lease], vec![read_lease], Vec::new())
                .with_completion_consumption();
        assert_eq!(registry.state().total_consumptions, 1);
        assert_eq!(
            operation.wait().expect("second wait"),
            GpuAsyncState::Completed
        );
        assert!(completion.is_destroyed());
        assert_eq!(registry.state().total_consumptions, 2);

        // Registry shutdown while an asynchronous operation is pending must
        // not destroy the retained payload or lose completion accounting.
        registry
            .register(
                descriptor(14),
                Box::new(()),
                NativeBindingEvidence::default(),
            )
            .expect("register shutdown probe");
        let operation_lease = registry
            .begin_operation(&[NativeStreamingResourceRef::new(14, 1)])
            .expect("shutdown probe operation lease");
        let read_lease = registry
            .acquire_lease(14, 1, NativeStreamingLeaseMode::SharedRead)
            .expect("shutdown probe read lease");
        let (outcome, completion) = registry
            .release_with_completion(14, 1)
            .expect("shutdown probe release");
        assert!(outcome.deferred);
        assert_eq!(registry.request_shutdown(), 0);
        assert!(registry.state().shutdown);
        assert!(!completion.is_destroyed());
        let fence = stream.record_fence().expect("third completion fence");
        let mut operation =
            GpuAsyncOperation::new(fence, vec![operation_lease], vec![read_lease], Vec::new())
                .with_completion_consumption();
        assert_eq!(
            operation.wait().expect("wait after registry shutdown"),
            GpuAsyncState::Completed
        );
        assert_eq!(registry.state().total_consumptions, 3);
        assert!(completion.is_destroyed());
        assert_eq!(registry.state().live_resources, 0);
    }

    #[test]
    fn weighted_completion_io_is_promoted_once_after_proven_completion() {
        let runtime = GpuRuntime::new().expect("runtime");
        let cpu = runtime
            .devices()
            .expect("devices")
            .into_iter()
            .find(|device| device.backend == GpuBackend::Cpu)
            .expect("cpu")
            .id;
        let stream = runtime.default_stream(cpu).expect("default stream");
        let registry = NativeStreamingRegistry::new();
        let descriptor = |resource_id| NativeStreamingResourceDescriptor {
            kind: StreamingResourceKind::PagedKv,
            resource_id,
            resource_generation: 1,
            tensor_name: Some(format!("block-{resource_id}")),
            expert: None,
            layer: None,
            byte_size: 64,
            alignment: 64,
            placement: NativeStreamingPlacement::ExternalDevice,
            ownership: NativeStreamingOwnership::RuntimeOwned,
            immutable: false,
            device: Some(cpu),
        };
        for resource_id in [21, 22] {
            registry
                .register(
                    descriptor(resource_id),
                    Box::new(()),
                    NativeBindingEvidence::default(),
                )
                .expect("register");
        }
        let operation_lease = registry
            .begin_operation(&[
                NativeStreamingResourceRef::new(21, 1),
                NativeStreamingResourceRef::new(22, 1),
            ])
            .expect("operation lease");
        operation_lease
            .accumulate_completion_io(21, 1, 8, 0)
            .expect("weighted reads");
        operation_lease
            .accumulate_completion_io(22, 1, 0, 3)
            .expect("weighted writes");
        assert!(operation_lease
            .accumulate_completion_io(99, 1, 1, 1)
            .is_err());
        let read_lease = registry
            .acquire_lease(21, 1, NativeStreamingLeaseMode::SharedRead)
            .expect("read lease");
        let write_lease = registry
            .acquire_lease(22, 1, NativeStreamingLeaseMode::ExclusiveWrite)
            .expect("write lease");
        let fence = stream.record_fence().expect("completion fence");
        let mut operation = GpuAsyncOperation::new(
            fence,
            vec![operation_lease],
            vec![read_lease, write_lease],
            Vec::new(),
        )
        .with_completion_consumption();
        assert_eq!(registry.observation(21, 1).unwrap().consume_count, 0);
        assert_eq!(registry.observation(21, 1).unwrap().write_count, 0);
        assert_eq!(registry.observation(22, 1).unwrap().write_count, 0);
        assert_eq!(registry.state().total_consumptions, 0);
        assert_eq!(
            operation.wait().expect("completion"),
            GpuAsyncState::Completed
        );
        let observation_21 = registry.observation(21, 1).unwrap();
        assert_eq!(observation_21.consume_count, 8);
        assert_eq!(observation_21.read_count, 8);
        assert_eq!(observation_21.write_count, 0);
        let observation_22 = registry.observation(22, 1).unwrap();
        assert_eq!(observation_22.consume_count, 0);
        assert_eq!(observation_22.read_count, 0);
        assert_eq!(observation_22.write_count, 3);
        assert_eq!(registry.state().total_consumptions, 8);
        // Repeated terminal observation must not double-apply custom weights.
        assert_eq!(operation.wait().expect("repeat"), GpuAsyncState::Completed);
        assert_eq!(registry.observation(21, 1).unwrap().consume_count, 8);
        assert_eq!(registry.observation(22, 1).unwrap().write_count, 3);
        assert_eq!(registry.state().total_consumptions, 8);
    }
}
