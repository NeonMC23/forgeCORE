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

use std::fmt;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::gpu::backend::GpuGgmlSession;
use crate::gpu::{GpuDeviceId, GpuError, GpuEventState, GpuResourceFence};
use crate::native_streaming::{NativeStreamingLease, NativeStreamingOperationLease};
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

/// Handle for one submitted asynchronous native operation.
///
/// The completion fence is recorded on the native backend stream after the
/// operation is queued. Resource leases and retained tensors are released when
/// completion is observed (or when the handle drops after waiting).
pub struct GpuAsyncOperation {
    fence: GpuResourceFence,
    operation_leases: Vec<NativeStreamingOperationLease>,
    leases: Vec<NativeStreamingLease>,
    retained: Vec<Tensor>,
    state: GpuAsyncState,
    submitted_ns: u64,
}

impl fmt::Debug for GpuAsyncOperation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GpuAsyncOperation")
            .field("event_id", &self.fence.event_id())
            .field("device", &self.fence.device())
            .field("state", &self.state)
            .field("submitted_ns", &self.submitted_ns)
            .field("operation_leases", &self.operation_leases.len())
            .field("leases", &self.leases.len())
            .field("retained_tensors", &self.retained.len())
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
            fence,
            operation_leases,
            leases,
            retained,
            state: GpuAsyncState::Pending,
            submitted_ns: now_unix_ns(),
        }
    }

    /// Completion fence recorded on the native backend stream. It can be used
    /// with `GpuResourceFence::wait_on_stream` to order an R12.0 stream after
    /// this native operation.
    pub fn completion_fence(&self) -> &GpuResourceFence {
        &self.fence
    }

    /// CUDA device of the completion event.
    pub fn device(&self) -> GpuDeviceId {
        self.fence.device()
    }

    /// Wall-clock submission timestamp in nanoseconds since the Unix epoch.
    pub fn submitted_ns(&self) -> u64 {
        self.submitted_ns
    }

    /// Cached completion state without polling.
    pub fn state(&self) -> GpuAsyncState {
        self.state
    }

    fn release_retentions(&mut self) {
        self.leases.clear();
        self.operation_leases.clear();
        self.retained.clear();
    }

    fn mark_failed(&mut self) {
        self.state = GpuAsyncState::Failed;
        self.release_retentions();
    }

    fn mark_completed(&mut self) {
        self.state = GpuAsyncState::Completed;
        self.release_retentions();
    }

    /// Non-blocking completion poll. On completion, releases operation leases,
    /// read/write leases and retained tensors so deferred resource destruction
    /// can proceed.
    pub fn query(&mut self) -> Result<GpuAsyncState, GpuError> {
        if self.state != GpuAsyncState::Pending {
            return Ok(self.state);
        }
        match self.fence.query() {
            Ok(GpuEventState::Complete) => {
                self.mark_completed();
                Ok(GpuAsyncState::Completed)
            }
            Ok(GpuEventState::Pending) => Ok(GpuAsyncState::Pending),
            Ok(GpuEventState::NeverRecorded) => {
                self.mark_failed();
                Err(GpuError::InvalidState(
                    "async completion event was not recorded".to_string(),
                ))
            }
            Err(error) => {
                self.mark_failed();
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
        match self.fence.wait() {
            Ok(_) => {
                self.mark_completed();
                Ok(GpuAsyncState::Completed)
            }
            Err(error) => {
                self.mark_failed();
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
        let deadline = Instant::now() + timeout;
        loop {
            match self.fence.query() {
                Ok(GpuEventState::Complete) => {
                    self.mark_completed();
                    return Ok(GpuAsyncState::Completed);
                }
                Ok(GpuEventState::Pending) => {}
                Ok(GpuEventState::NeverRecorded) => {
                    self.mark_failed();
                    return Err(GpuError::InvalidState(
                        "async completion event was not recorded".to_string(),
                    ));
                }
                Err(error) => {
                    self.mark_failed();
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

    /// Cancel this operation when safe. In-flight CUDA operations cannot be
    /// cancelled; returns `CancellationUnsupported` and leaves the operation
    /// pending. An already completed/failed operation returns its state.
    pub fn cancel(&mut self) -> Result<GpuAsyncState, GpuError> {
        let state = self.query()?;
        match state {
            GpuAsyncState::Pending => Err(GpuError::CancellationUnsupported(
                "in-flight native operation cancellation is not supported".to_string(),
            )),
            other => Ok(other),
        }
    }
}

impl Drop for GpuAsyncOperation {
    fn drop(&mut self) {
        if self.state == GpuAsyncState::Pending {
            let _ = self.wait();
        }
        self.release_retentions();
    }
}

/// Asynchronous native tensor result paired with its completion handle.
///
/// The output tensor and all inputs/leases stay alive until the operation
/// completes. `wait` consumes the handle and returns the output tensor;
/// dropping an in-flight handle waits on the completion fence before dropping
/// the output.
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

    pub fn query(&mut self) -> Result<GpuAsyncState, GpuError> {
        self.operation_mut().query()
    }

    pub fn wait_timeout(&mut self, timeout: Duration) -> Result<GpuAsyncState, GpuError> {
        self.operation_mut().wait_timeout(timeout)
    }

    pub fn cancel(&mut self) -> Result<GpuAsyncState, GpuError> {
        self.operation_mut().cancel()
    }

    /// Wait for completion and return the output tensor.
    pub fn wait(mut self) -> Result<Tensor, GpuError> {
        let mut operation = self
            .operation
            .take()
            .expect("async tensor operation is present while handle is alive");
        operation.wait()?;
        Ok(self
            .output
            .take()
            .expect("async tensor output is present while handle is alive"))
    }
}

impl Drop for GpuAsyncTensor {
    fn drop(&mut self) {
        if let Some(operation) = &mut self.operation {
            let _ = operation.wait();
        }
    }
}

/// Record a completion fence on the native backend stream after an async
/// operation was queued. If event interop fails, synchronize the backend so
/// already-queued work is drained before the caller drops its tensors/leases.
pub(crate) fn record_completion_or_drain(
    session: &GpuGgmlSession,
) -> Result<GpuResourceFence, GpuError> {
    match session.record_completion_fence() {
        Ok(fence) => Ok(fence),
        Err(error) => {
            let _ = session.synchronize();
            Err(error)
        }
    }
}
