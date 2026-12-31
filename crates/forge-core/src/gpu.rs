//! Provider-neutral GPU/device execution foundation.
//!
//! This module is the safe Rust surface over the native dynamic-driver runtime
//! in `forge-staging`. It provides device discovery and initialization,
//! explicit memory placement (pageable host, pinned host, device local),
//! external host registration, runtime-minted device views, ordered streams,
//! events/fences, asynchronous transfers with leases, typed streaming
//! bindings, deferred lifetimes and truthful observations.
//!
//! Handles in this module never expose raw CUDA pointers or driver handles.
//! They are runtime-minted identifiers carrying generation checks. Resource
//! and stream handles share runtime ownership so dropping a handle is safe;
//! dropping a buffer defers native release until active readers, writers,
//! leases, bindings and operations drain. This foundation does not implement
//! dense/expert/paged-KV CUDA kernels; it supplies the device execution layer
//! those future backends can build on.

use std::fmt;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::os::raw::c_char;
#[cfg(test)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use forge_staging::gpu_driver as raw;

use crate::gpu::cancellation::{
    GpuCancellableSubmission, GpuCancellationCommit, GpuCancellationOutcome, GpuCancellationRequest,
};
use crate::streaming::StreamingResourceKind;

pub mod async_exec;
pub mod backend;
pub mod cancellation;
pub mod expert;
pub mod expert_demand;
pub mod expert_transfer;
pub mod paged_kv;
pub mod safety;
pub(crate) mod scratch;
pub mod streaming;

/// Version of the provider-neutral GPU runtime contract.
pub const GPU_RUNTIME_CONTRACT_VERSION: u32 = 1;

static NEXT_RUNTIME_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Default alignment used by convenience allocation helpers.
pub const DEFAULT_GPU_BUFFER_ALIGNMENT: u64 = 256;

/// Typed errors from the GPU runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuError {
    InvalidArgument(String),
    NotFound(String),
    StaleGeneration(String),
    Unsupported(String),
    DeviceUnavailable(String),
    DeviceNotInitialized(String),
    OutOfMemory(String),
    Busy(String),
    NotHostAccessible(String),
    NotDeviceAccessible(String),
    Misaligned(String),
    SizeMismatch(String),
    Cuda(String),
    Internal(String),
    NotReady(String),
    CancellationUnsupported(String),
    AlreadyReleased(String),
    InvalidState(String),
    Io(String),
    Shutdown,
}

impl GpuError {
    /// Native status code associated with this error, if any.
    pub fn status_code(&self) -> i32 {
        match self {
            Self::InvalidArgument(_) => raw::FGPU_INVALID_ARGUMENT,
            Self::NotFound(_) => raw::FGPU_NOT_FOUND,
            Self::StaleGeneration(_) => raw::FGPU_STALE_GENERATION,
            Self::Unsupported(_) => raw::FGPU_UNSUPPORTED,
            Self::DeviceUnavailable(_) => raw::FGPU_DEVICE_UNAVAILABLE,
            Self::DeviceNotInitialized(_) => raw::FGPU_DEVICE_NOT_INITIALIZED,
            Self::OutOfMemory(_) => raw::FGPU_OUT_OF_MEMORY,
            Self::Busy(_) => raw::FGPU_BUSY,
            Self::NotHostAccessible(_) => raw::FGPU_NOT_HOST_ACCESSIBLE,
            Self::NotDeviceAccessible(_) => raw::FGPU_NOT_DEVICE_ACCESSIBLE,
            Self::Misaligned(_) => raw::FGPU_MISALIGNED,
            Self::SizeMismatch(_) => raw::FGPU_SIZE_MISMATCH,
            Self::Cuda(_) => raw::FGPU_CUDA_ERROR,
            Self::Internal(_) => raw::FGPU_INTERNAL,
            Self::NotReady(_) => raw::FGPU_NOT_READY,
            Self::CancellationUnsupported(_) => raw::FGPU_CANCELLATION_UNSUPPORTED,
            Self::AlreadyReleased(_) => raw::FGPU_ALREADY_RELEASED,
            Self::InvalidState(_) => raw::FGPU_INVALID_STATE,
            Self::Io(_) => raw::FGPU_INTERNAL,
            Self::Shutdown => raw::FGPU_INVALID_STATE,
        }
    }

    fn message(&self) -> Option<&str> {
        match self {
            Self::InvalidArgument(m)
            | Self::NotFound(m)
            | Self::StaleGeneration(m)
            | Self::Unsupported(m)
            | Self::DeviceUnavailable(m)
            | Self::DeviceNotInitialized(m)
            | Self::OutOfMemory(m)
            | Self::Busy(m)
            | Self::NotHostAccessible(m)
            | Self::NotDeviceAccessible(m)
            | Self::Misaligned(m)
            | Self::SizeMismatch(m)
            | Self::Cuda(m)
            | Self::Internal(m)
            | Self::NotReady(m)
            | Self::CancellationUnsupported(m)
            | Self::AlreadyReleased(m)
            | Self::InvalidState(m)
            | Self::Io(m) => Some(m),
            Self::Shutdown => None,
        }
    }
}

impl fmt::Display for GpuError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.message() {
            Some(message) if !message.is_empty() => {
                write!(formatter, "{}: {}", self.kind_name(), message)
            }
            Some(_) => formatter.write_str(self.kind_name()),
            None => formatter.write_str("GPU runtime has been shut down"),
        }
    }
}

impl GpuError {
    fn kind_name(&self) -> &'static str {
        match self {
            Self::InvalidArgument(_) => "invalid argument",
            Self::NotFound(_) => "not found",
            Self::StaleGeneration(_) => "stale generation",
            Self::Unsupported(_) => "unsupported",
            Self::DeviceUnavailable(_) => "device unavailable",
            Self::DeviceNotInitialized(_) => "device not initialized",
            Self::OutOfMemory(_) => "out of memory",
            Self::Busy(_) => "busy",
            Self::NotHostAccessible(_) => "not host accessible",
            Self::NotDeviceAccessible(_) => "not device accessible",
            Self::Misaligned(_) => "misaligned",
            Self::SizeMismatch(_) => "size mismatch",
            Self::Cuda(_) => "CUDA error",
            Self::Internal(_) => "internal error",
            Self::NotReady(_) => "not ready",
            Self::CancellationUnsupported(_) => "cancellation unsupported",
            Self::AlreadyReleased(_) => "already released",
            Self::InvalidState(_) => "invalid state",
            Self::Io(_) => "I/O error",
            Self::Shutdown => "shutdown",
        }
    }
}

impl std::error::Error for GpuError {}

fn c_char_array_string(bytes: &[c_char]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let raw_bytes: Vec<u8> = bytes[..end].iter().map(|&c| c as u8).collect();
    String::from_utf8_lossy(&raw_bytes).into_owned()
}

fn last_error_message() -> String {
    let mut buffer = [0 as c_char; 1024];
    // SAFETY: buffer is valid writable memory for its full length; the native
    // function copies a null-terminated message without retaining the pointer.
    unsafe {
        raw::fgpu_last_error(buffer.as_mut_ptr(), buffer.len() as u64);
    }
    c_char_array_string(&buffer)
}

fn error_from_code(code: i32) -> GpuError {
    let message = last_error_message();
    match code {
        raw::FGPU_INVALID_ARGUMENT => GpuError::InvalidArgument(message),
        raw::FGPU_NOT_FOUND => GpuError::NotFound(message),
        raw::FGPU_STALE_GENERATION => GpuError::StaleGeneration(message),
        raw::FGPU_UNSUPPORTED => GpuError::Unsupported(message),
        raw::FGPU_DEVICE_UNAVAILABLE => GpuError::DeviceUnavailable(message),
        raw::FGPU_DEVICE_NOT_INITIALIZED => GpuError::DeviceNotInitialized(message),
        raw::FGPU_OUT_OF_MEMORY => GpuError::OutOfMemory(message),
        raw::FGPU_BUSY => GpuError::Busy(message),
        raw::FGPU_NOT_HOST_ACCESSIBLE => GpuError::NotHostAccessible(message),
        raw::FGPU_NOT_DEVICE_ACCESSIBLE => GpuError::NotDeviceAccessible(message),
        raw::FGPU_MISALIGNED => GpuError::Misaligned(message),
        raw::FGPU_SIZE_MISMATCH => GpuError::SizeMismatch(message),
        raw::FGPU_CUDA_ERROR => GpuError::Cuda(message),
        raw::FGPU_INTERNAL => GpuError::Internal(message),
        raw::FGPU_NOT_READY => GpuError::NotReady(message),
        raw::FGPU_CANCELLATION_UNSUPPORTED => GpuError::CancellationUnsupported(message),
        raw::FGPU_ALREADY_RELEASED => GpuError::AlreadyReleased(message),
        raw::FGPU_INVALID_STATE => GpuError::InvalidState(message),
        raw::FGPU_PENDING => GpuError::Internal(format!("unexpected pending status: {message}")),
        other => GpuError::Internal(format!("unknown native status {other}: {message}")),
    }
}

fn check_code(code: i32) -> Result<(), GpuError> {
    if code == raw::FGPU_OK {
        Ok(())
    } else {
        Err(error_from_code(code))
    }
}

fn unknown_enum(kind: &str, value: u32) -> GpuError {
    GpuError::Internal(format!(
        "unknown {kind} value {value} returned by native runtime"
    ))
}

/// Runtime owner shared by all handles. The `alive` lock serializes calls
/// against shutdown/destruction and prevents use-after-destroy.
pub(crate) struct RuntimeInner {
    handle: u64,
    alive: RwLock<bool>,
    external_streaming_guards: AtomicUsize,
    active_sessions: AtomicUsize,
    runtime_epoch: u64,
    unresolved_transfer_jobs: AtomicUsize,
    next_transfer_job_id: AtomicU64,
    expert_transfer_state: Mutex<expert_transfer::ExpertTransferRuntimeState>,
    #[cfg(test)]
    fail_expert_transfer_fence_once: AtomicBool,
}

impl RuntimeInner {
    pub(crate) fn runtime_epoch(&self) -> u64 {
        self.runtime_epoch
    }

    pub(crate) fn with_handle_raw<T>(
        &self,
        call: impl FnOnce(u64) -> (i32, T),
    ) -> Result<(i32, T), GpuError> {
        let guard = self
            .alive
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !*guard {
            return Err(GpuError::Shutdown);
        }
        if safety::process_restart_required() {
            return Err(GpuError::DeviceUnavailable(
                "process GPU safety state is quarantined; restart the process".to_string(),
            ));
        }
        let handle = self.handle;
        let result = call(handle);
        drop(guard);
        Ok(result)
    }

    fn with_observation_raw<T>(
        &self,
        call: impl FnOnce(u64) -> (i32, T),
    ) -> Result<(i32, T), GpuError> {
        let guard = self
            .alive
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !*guard {
            return Err(GpuError::Shutdown);
        }
        let handle = self.handle;
        let result = call(handle);
        drop(guard);
        Ok(result)
    }

    fn with_handle<T>(&self, call: impl FnOnce(u64) -> (i32, T)) -> Result<T, GpuError> {
        let (code, value) = self.with_handle_raw(call)?;
        check_code(code)?;
        Ok(value)
    }

    fn ensure_open(&self) -> Result<(), GpuError> {
        self.with_handle(|_| (raw::FGPU_OK, ()))
    }

    pub(crate) fn is_shutdown(&self) -> bool {
        let guard = self
            .alive
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        !*guard
    }

    fn native_quarantine_snapshot(&self) -> Option<(u64, safety::GpuFailure, u64, u64)> {
        let guard = self
            .alive
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !*guard {
            return None;
        }
        let handle = self.handle;
        let mut info = raw::FgpuRuntimeSafetyInfo::default();
        // SAFETY: out pointer is valid writable memory; this read-only query
        // never submits GPU work and is safe after quarantine.
        let code = unsafe { raw::fgpu_runtime_safety_get(handle, &mut info) };
        drop(guard);
        if code != raw::FGPU_OK {
            return None;
        }
        let failure = safety::failure_from_raw(&info.failure);
        let quarantined = info.health == raw::FGPU_SCOPE_QUARANTINED
            || failure.is_some()
            || info.fault_epoch != 0;
        if !quarantined {
            return None;
        }
        let failure = failure.unwrap_or_else(|| {
            safety::new_failure(
                safety::GpuFailureCause::Unknown,
                safety::GpuFailureSource::StagingRuntime,
                "native staging runtime is quarantined",
            )
        });
        let epoch = info.fault_epoch.max(failure.fault_epoch);
        Some((
            epoch,
            failure,
            info.operations_retained,
            info.resources_quarantined,
        ))
    }

    fn native_quarantine_epoch(&self) -> u64 {
        self.native_quarantine_snapshot()
            .map(|(epoch, _, _, _)| epoch)
            .unwrap_or(0)
    }

    /// Latch the process safety state if the native runtime became quarantined
    /// during a call that started from a healthy (or previously observed)
    /// native state. This covers poll-driven quarantine where the native
    /// wrapper itself can still return a successful status.
    fn latch_observed_native_quarantine(&self, previous_epoch: u64) -> bool {
        if safety::process_restart_required() {
            return false;
        }
        let Some((epoch, failure, operations, resources)) = self.native_quarantine_snapshot()
        else {
            return false;
        };
        if epoch != 0 && epoch <= previous_epoch {
            return false;
        }
        safety::latch_process(&failure, operations, resources)
    }

    fn note_quarantine_transition(&self, previous_epoch: u64) -> bool {
        self.latch_observed_native_quarantine(previous_epoch)
    }

    fn note_uncertain_result<T>(
        &self,
        result: Result<T, GpuError>,
        source: safety::GpuFailureSource,
        retained_operations: u64,
        resources: u64,
    ) -> Result<T, GpuError> {
        if let Err(error) = &result {
            self.note_uncertain_error(error, source, retained_operations, resources);
        }
        result
    }

    fn is_uncertain_error(error: &GpuError) -> bool {
        match error {
            GpuError::Cuda(_)
            | GpuError::DeviceUnavailable(_)
            | GpuError::DeviceNotInitialized(_) => true,
            GpuError::Internal(message) => {
                message.contains("event synchronized but operation did not complete")
            }
            _ => false,
        }
    }

    /// Record a native error that may leave GPU completion uncertain. Only
    /// uncertain native failures latch the process; validation, timeout,
    /// cancellation refusal and ordinary usage errors do not reach this path.
    fn note_uncertain_error(
        &self,
        error: &GpuError,
        source: safety::GpuFailureSource,
        retained_operations: u64,
        resources: u64,
    ) -> bool {
        if !Self::is_uncertain_error(error) {
            return false;
        }
        // A refusal caused by the already-terminal process latch is not a new
        // native failure and must not fabricate a second diagnostic record.
        if safety::process_restart_required() {
            return false;
        }
        if let Some((_, failure, operations, native_resources)) = self.native_quarantine_snapshot()
        {
            return safety::latch_process(
                &failure,
                operations.max(retained_operations),
                native_resources.max(resources),
            );
        }
        let code = unsafe { raw::fgpu_last_cuda_result() };
        let cuda_code = (code != 0).then_some(code);
        let failure = safety::failure_from_error(error, source, cuda_code);
        safety::latch_process(&failure, retained_operations, resources)
    }

    fn shutdown(&self) -> Result<(), GpuError> {
        let previous_epoch = self.native_quarantine_epoch();
        let mut alive = self
            .alive
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !*alive {
            return Ok(());
        }
        if safety::process_restart_required() {
            return Err(GpuError::Busy(
                "process GPU safety state is quarantined; restart the process instead of destroying the runtime"
                    .to_string(),
            ));
        }
        if self.external_streaming_guards.load(Ordering::Acquire) > 0 {
            return Err(GpuError::Busy(
                "runtime has live external native streaming resources; release them before shutdown"
                    .to_string(),
            ));
        }
        if self.unresolved_transfer_jobs.load(Ordering::Acquire) > 0 {
            return Err(GpuError::Busy(
                "runtime has unresolved async expert transfer jobs; drain them before shutdown"
                    .to_string(),
            ));
        }
        let handle = self.handle;
        // SAFETY: the write lock excludes every other use of this runtime
        // handle; native destroy checks its own non-destructive safety
        // preconditions before freeing anything.
        let code = unsafe { raw::fgpu_runtime_destroy(handle) };
        let result = if code == raw::FGPU_OK || code == raw::FGPU_NOT_FOUND {
            *alive = false;
            Ok(())
        } else {
            // Native phase 2 erases the runtime even if a destructive CUDA
            // call reported an error, so probe once more: NOT_FOUND proves the
            // native handle is gone and prevents later callers from using a
            // half-destroyed native runtime. Preserve the original diagnostic.
            let first_error = error_from_code(code);
            let second = unsafe { raw::fgpu_runtime_destroy(handle) };
            if second == raw::FGPU_NOT_FOUND {
                *alive = false;
            }
            Err(first_error)
        };
        drop(alive);
        self.note_quarantine_transition(previous_epoch);
        self.note_uncertain_result(result, safety::GpuFailureSource::StagingRuntime, 0, 0)
    }
}

impl Drop for RuntimeInner {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

/// Backend/provider label reported for a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuBackend {
    Cpu,
    Cuda,
}

impl GpuBackend {
    fn from_raw(value: u32) -> Result<Self, GpuError> {
        match value {
            raw::FGPU_BACKEND_CPU => Ok(Self::Cpu),
            raw::FGPU_BACKEND_CUDA => Ok(Self::Cuda),
            other => Err(unknown_enum("backend", other)),
        }
    }
}

/// Device category independent of concrete provider handles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuDeviceKind {
    Cpu,
    Gpu,
    IntegratedGpu,
    Accelerator,
}

impl GpuDeviceKind {
    fn from_raw(value: u32) -> Result<Self, GpuError> {
        match value {
            raw::FGPU_DEVICE_CPU => Ok(Self::Cpu),
            raw::FGPU_DEVICE_GPU => Ok(Self::Gpu),
            raw::FGPU_DEVICE_IGPU => Ok(Self::IntegratedGpu),
            raw::FGPU_DEVICE_ACCELERATOR => Ok(Self::Accelerator),
            other => Err(unknown_enum("device kind", other)),
        }
    }
}

/// Lifecycle state of a discovered device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuDeviceState {
    Discovered,
    Initialized,
    Available,
    Unavailable,
    Faulted,
}

impl GpuDeviceState {
    fn from_raw(value: u32) -> Result<Self, GpuError> {
        match value {
            raw::FGPU_DEVICE_STATE_DISCOVERED => Ok(Self::Discovered),
            raw::FGPU_DEVICE_STATE_INITIALIZED => Ok(Self::Initialized),
            raw::FGPU_DEVICE_STATE_AVAILABLE => Ok(Self::Available),
            raw::FGPU_DEVICE_STATE_UNAVAILABLE => Ok(Self::Unavailable),
            raw::FGPU_DEVICE_STATE_FAULTED => Ok(Self::Faulted),
            other => Err(unknown_enum("device state", other)),
        }
    }
}

/// Runtime-minted device identifier, valid for the runtime that produced it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GpuDeviceId(u32);

impl GpuDeviceId {
    /// Construct an index-based device identifier. The runtime validates the
    /// index on every call.
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// Dense per-runtime device index.
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// Runtime-minted buffer identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GpuResourceId(u64);

impl GpuResourceId {
    /// Raw runtime-minted identifier for observations and reports.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// A capability supported by a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuCapability {
    HostPageable,
    HostPinned,
    DeviceMemory,
    AsyncTransfers,
    DeviceToDevice,
    Streams,
    Events,
    HostRegistration,
    DeviceRegistration,
    PeerToPeer,
    UnifiedMemory,
    HostToHost,
}

impl GpuCapability {
    const fn bit(self) -> u64 {
        match self {
            Self::HostPageable => raw::FGPU_CAP_HOST_PAGEABLE,
            Self::HostPinned => raw::FGPU_CAP_HOST_PINNED,
            Self::DeviceMemory => raw::FGPU_CAP_DEVICE_MEMORY,
            Self::AsyncTransfers => raw::FGPU_CAP_ASYNC_TRANSFERS,
            Self::DeviceToDevice => raw::FGPU_CAP_DEVICE_TO_DEVICE,
            Self::Streams => raw::FGPU_CAP_STREAMS,
            Self::Events => raw::FGPU_CAP_EVENTS,
            Self::HostRegistration => raw::FGPU_CAP_HOST_REGISTRATION,
            Self::DeviceRegistration => raw::FGPU_CAP_DEVICE_REGISTRATION,
            Self::PeerToPeer => raw::FGPU_CAP_PEER_TO_PEER,
            Self::UnifiedMemory => raw::FGPU_CAP_UNIFIED_MEMORY,
            Self::HostToHost => raw::FGPU_CAP_HOST_TO_HOST,
        }
    }
}

/// Capability bit set reported for a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct GpuDeviceCapabilities(u64);

impl GpuDeviceCapabilities {
    /// Raw capability bitmask.
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// Whether the capability is advertised.
    pub const fn contains(self, capability: GpuCapability) -> bool {
        self.0 & capability.bit() != 0
    }
}

/// Informational description of a discovered device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuDeviceInfo {
    pub id: GpuDeviceId,
    pub backend: GpuBackend,
    pub ordinal: u32,
    pub kind: GpuDeviceKind,
    pub state: GpuDeviceState,
    pub initialized: bool,
    pub available: bool,
    pub healthy: bool,
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub capabilities: GpuDeviceCapabilities,
    pub compute_major: u32,
    pub compute_minor: u32,
    pub driver_version: i32,
    pub backend_name: String,
    pub name: String,
    pub description: String,
    pub uuid: String,
    pub last_error: String,
}

impl GpuDeviceInfo {
    fn from_raw(value: raw::FgpuDeviceInfo) -> Result<Self, GpuError> {
        Ok(Self {
            id: GpuDeviceId(value.device_index),
            backend: GpuBackend::from_raw(value.backend)?,
            ordinal: value.ordinal,
            kind: GpuDeviceKind::from_raw(value.kind)?,
            state: GpuDeviceState::from_raw(value.state)?,
            initialized: value.initialized != 0,
            available: value.available != 0,
            healthy: value.healthy != 0,
            total_bytes: value.total_bytes,
            free_bytes: value.free_bytes,
            capabilities: GpuDeviceCapabilities(value.capabilities),
            compute_major: value.compute_major,
            compute_minor: value.compute_minor,
            driver_version: value.driver_version,
            backend_name: c_char_array_string(&value.backend_name),
            name: c_char_array_string(&value.name),
            description: c_char_array_string(&value.description),
            uuid: c_char_array_string(&value.uuid),
            last_error: c_char_array_string(&value.last_error),
        })
    }
}

/// Discovered driver availability and version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuDriverInfo {
    pub available: bool,
    pub version: i32,
}

/// Device memory totals observed from the runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuMemoryInfo {
    pub free_bytes: u64,
    pub total_bytes: u64,
}

/// Placement requested for a buffer allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuMemoryPlacement {
    HostPageable,
    HostPinned,
    DeviceLocal,
    PeerDevice,
}

impl GpuMemoryPlacement {
    fn to_raw(self) -> u32 {
        match self {
            Self::HostPageable => raw::FGPU_MEMORY_HOST_PAGEABLE,
            Self::HostPinned => raw::FGPU_MEMORY_HOST_PINNED,
            Self::DeviceLocal => raw::FGPU_MEMORY_DEVICE_LOCAL,
            Self::PeerDevice => raw::FGPU_MEMORY_PEER_DEVICE,
        }
    }

    fn from_raw(value: u32) -> Result<Self, GpuError> {
        match value {
            raw::FGPU_MEMORY_HOST_PAGEABLE => Ok(Self::HostPageable),
            raw::FGPU_MEMORY_HOST_PINNED => Ok(Self::HostPinned),
            raw::FGPU_MEMORY_DEVICE_LOCAL => Ok(Self::DeviceLocal),
            raw::FGPU_MEMORY_PEER_DEVICE => Ok(Self::PeerDevice),
            other => Err(unknown_enum("memory placement", other)),
        }
    }
}

/// Access mode for a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuMemoryAccess {
    ReadOnly,
    ReadWrite,
}

impl GpuMemoryAccess {
    fn to_raw(self) -> u32 {
        match self {
            Self::ReadOnly => raw::FGPU_ACCESS_READ_ONLY,
            Self::ReadWrite => raw::FGPU_ACCESS_READ_WRITE,
        }
    }

    fn from_raw(value: u32) -> Result<Self, GpuError> {
        match value {
            raw::FGPU_ACCESS_READ_ONLY => Ok(Self::ReadOnly),
            raw::FGPU_ACCESS_READ_WRITE => Ok(Self::ReadWrite),
            other => Err(unknown_enum("memory access", other)),
        }
    }
}

/// Ownership classification of a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuMemoryOwnership {
    Owned,
    ExternalRegistered,
}

impl GpuMemoryOwnership {
    fn from_raw(value: u32) -> Result<Self, GpuError> {
        match value {
            raw::FGPU_OWNED => Ok(Self::Owned),
            raw::FGPU_EXTERNAL_REGISTERED => Ok(Self::ExternalRegistered),
            other => Err(unknown_enum("memory ownership", other)),
        }
    }
}

/// Device stream category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuStreamKind {
    Default,
    Compute,
    Transfer,
}

impl GpuStreamKind {
    fn to_raw(self) -> u32 {
        match self {
            Self::Default => raw::FGPU_STREAM_DEFAULT,
            Self::Compute => raw::FGPU_STREAM_COMPUTE,
            Self::Transfer => raw::FGPU_STREAM_TRANSFER,
        }
    }

    fn from_raw(value: u32) -> Result<Self, GpuError> {
        match value {
            raw::FGPU_STREAM_DEFAULT => Ok(Self::Default),
            raw::FGPU_STREAM_COMPUTE => Ok(Self::Compute),
            raw::FGPU_STREAM_TRANSFER => Ok(Self::Transfer),
            other => Err(unknown_enum("stream kind", other)),
        }
    }
}

/// Lifecycle state of a stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuStreamState {
    Live,
    Releasing,
    Released,
}

impl GpuStreamState {
    fn from_raw(value: u32) -> Result<Self, GpuError> {
        match value {
            raw::FGPU_STREAM_LIVE => Ok(Self::Live),
            raw::FGPU_STREAM_RELEASING => Ok(Self::Releasing),
            raw::FGPU_STREAM_RELEASED => Ok(Self::Released),
            other => Err(unknown_enum("stream state", other)),
        }
    }
}

/// Transfer direction derived from buffer placements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuTransferDirection {
    HostToDevice,
    DeviceToHost,
    DeviceToDevice,
    HostToHost,
}

impl GpuTransferDirection {
    fn from_raw(value: u32) -> Result<Self, GpuError> {
        match value {
            raw::FGPU_DIRECTION_H2D => Ok(Self::HostToDevice),
            raw::FGPU_DIRECTION_D2H => Ok(Self::DeviceToHost),
            raw::FGPU_DIRECTION_D2D => Ok(Self::DeviceToDevice),
            raw::FGPU_DIRECTION_H2H => Ok(Self::HostToHost),
            other => Err(unknown_enum("transfer direction", other)),
        }
    }
}

/// Lease acquisition mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuLeaseMode {
    SharedRead,
    ExclusiveWrite,
}

impl GpuLeaseMode {
    fn to_raw(self) -> u32 {
        match self {
            Self::SharedRead => raw::FGPU_LEASE_SHARED_READ,
            Self::ExclusiveWrite => raw::FGPU_LEASE_EXCLUSIVE_WRITE,
        }
    }
}

/// Event completion state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuEventState {
    NeverRecorded,
    Pending,
    Complete,
}

impl GpuEventState {
    fn from_raw(value: u32) -> Result<Self, GpuError> {
        match value {
            raw::FGPU_EVENT_NEVER_RECORDED => Ok(Self::NeverRecorded),
            raw::FGPU_EVENT_PENDING => Ok(Self::Pending),
            raw::FGPU_EVENT_COMPLETE => Ok(Self::Complete),
            other => Err(unknown_enum("event state", other)),
        }
    }
}

/// Streaming resource categories supported by the shared binding table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuResourceKind {
    Dense,
    Expert,
    PagedKv,
    Staging,
}

impl GpuResourceKind {
    fn to_raw(self) -> u32 {
        match self {
            Self::Dense => raw::FGPU_RESOURCE_DENSE,
            Self::Expert => raw::FGPU_RESOURCE_EXPERT,
            Self::PagedKv => raw::FGPU_RESOURCE_PAGED_KV,
            Self::Staging => raw::FGPU_RESOURCE_STAGING,
        }
    }

    fn from_raw(value: u32) -> Result<Self, GpuError> {
        match value {
            raw::FGPU_RESOURCE_DENSE => Ok(Self::Dense),
            raw::FGPU_RESOURCE_EXPERT => Ok(Self::Expert),
            raw::FGPU_RESOURCE_PAGED_KV => Ok(Self::PagedKv),
            raw::FGPU_RESOURCE_STAGING => Ok(Self::Staging),
            other => Err(unknown_enum("resource kind", other)),
        }
    }
}

impl From<StreamingResourceKind> for GpuResourceKind {
    fn from(value: StreamingResourceKind) -> Self {
        match value {
            StreamingResourceKind::Dense => Self::Dense,
            StreamingResourceKind::Expert => Self::Expert,
            StreamingResourceKind::PagedKv => Self::PagedKv,
        }
    }
}

/// Binding lifecycle state observed from the runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuBindingState {
    Active,
    Dropping,
}

/// Snapshot of one buffer's runtime bookkeeping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuBufferInfo {
    pub resource_id: GpuResourceId,
    pub generation: u64,
    pub device: GpuDeviceId,
    pub placement: GpuMemoryPlacement,
    pub access: GpuMemoryAccess,
    pub ownership: GpuMemoryOwnership,
    pub byte_length: u64,
    pub alignment: u64,
    pub host_accessible: bool,
    pub device_accessible: bool,
    pub registered_host: bool,
    pub release_deferred: bool,
    pub active_readers: u32,
    pub active_writers: u32,
    pub pending_operations: u32,
    pub release_eligible: bool,
    pub view_count: u32,
    pub underlying_resource_id: Option<GpuResourceId>,
    pub underlying_generation: u64,
    pub backend_allocation_id: u64,
    pub backend_allocation_generation: u64,
}

impl GpuBufferInfo {
    fn from_raw(value: raw::FgpuBufferInfo) -> Result<Self, GpuError> {
        Ok(Self {
            resource_id: GpuResourceId(value.resource_id),
            generation: value.generation,
            device: GpuDeviceId(value.device_index),
            placement: GpuMemoryPlacement::from_raw(value.memory_kind)?,
            access: GpuMemoryAccess::from_raw(value.access)?,
            ownership: GpuMemoryOwnership::from_raw(value.ownership)?,
            byte_length: value.byte_length,
            alignment: value.alignment,
            host_accessible: value.host_accessible != 0,
            device_accessible: value.device_accessible != 0,
            registered_host: value.registered_host != 0,
            release_deferred: value.release_deferred != 0,
            active_readers: value.active_readers,
            active_writers: value.active_writers,
            pending_operations: value.pending_operations,
            release_eligible: value.release_eligible != 0,
            view_count: value.view_count,
            underlying_resource_id: (value.underlying_resource_id != 0)
                .then_some(GpuResourceId(value.underlying_resource_id)),
            underlying_generation: value.underlying_generation,
            backend_allocation_id: value.backend_allocation_id,
            backend_allocation_generation: value.backend_allocation_generation,
        })
    }
}

/// Snapshot of one stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuStreamInfo {
    pub stream_id: u64,
    pub generation: u64,
    pub device: GpuDeviceId,
    pub kind: GpuStreamKind,
    pub is_default: bool,
    pub state: GpuStreamState,
    pub pending_operations: u32,
}

impl GpuStreamInfo {
    fn from_raw(value: raw::FgpuStreamInfo) -> Result<Self, GpuError> {
        Ok(Self {
            stream_id: value.stream_id,
            generation: value.generation,
            device: GpuDeviceId(value.device_index),
            kind: GpuStreamKind::from_raw(value.kind)?,
            is_default: value.is_default != 0,
            state: GpuStreamState::from_raw(value.state)?,
            pending_operations: value.pending_operations,
        })
    }
}

/// Snapshot of one event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuEventInfo {
    pub event_id: u64,
    pub device: GpuDeviceId,
    pub recorded: bool,
    pub completed: bool,
}

impl GpuEventInfo {
    fn from_raw(value: raw::FgpuEventInfo) -> Self {
        Self {
            event_id: value.event_id,
            device: GpuDeviceId(value.device_index),
            recorded: value.recorded != 0,
            completed: value.completed != 0,
        }
    }
}

/// Snapshot of one streaming binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuBindingInfo {
    pub binding_id: u64,
    pub binding_generation: u64,
    pub resource_id: GpuResourceId,
    pub resource_generation: u64,
    pub kind: GpuResourceKind,
    pub device: GpuDeviceId,
    pub active_leases: u32,
    pub pending_operations: u32,
    pub state: GpuBindingState,
    pub release_deferred: bool,
}

impl GpuBindingInfo {
    fn from_raw(value: raw::FgpuBindingInfo) -> Result<Self, GpuError> {
        Ok(Self {
            binding_id: value.binding_id,
            binding_generation: value.binding_generation,
            resource_id: GpuResourceId(value.resource_id),
            resource_generation: value.resource_generation,
            kind: GpuResourceKind::from_raw(value.kind)?,
            device: GpuDeviceId(value.device_index),
            active_leases: value.active_leases,
            pending_operations: value.pending_operations,
            state: match value.state {
                1 => GpuBindingState::Active,
                2 => GpuBindingState::Dropping,
                other => return Err(unknown_enum("binding state", other)),
            },
            release_deferred: value.release_deferred != 0,
        })
    }
}

/// Result of synchronizing a stream or event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuSyncReport {
    pub completed_operations: u64,
    pub wait_ns: u64,
}

/// Result of staging bytes from a file (SSD/host storage) into an R12.0 host
/// buffer (pageable or pinned). The transfer is host-side; use
/// `submit_transfer` afterwards for asynchronous H2D into device memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuHostStageReport {
    pub buffer_id: GpuResourceId,
    pub generation: u64,
    pub buffer_offset: u64,
    pub file_offset: u64,
    pub byte_length: u64,
    pub bytes_written: u64,
    pub chunks: u64,
    pub pinned: bool,
    pub duration_ns: u64,
}

/// Completed or in-flight transfer report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuTransferReport {
    pub operation_id: u64,
    pub source_resource_id: GpuResourceId,
    pub source_generation: u64,
    pub destination_resource_id: GpuResourceId,
    pub destination_generation: u64,
    pub byte_length: u64,
    pub stream_id: u64,
    pub direction: GpuTransferDirection,
    pub asynchronous: bool,
    pub pinned_host: bool,
    pub completed: bool,
    pub submit_ns: u64,
    pub wait_ns: u64,
    pub duration_ns: u64,
}

impl GpuTransferReport {
    fn from_raw(value: raw::FgpuTransferReport) -> Result<Self, GpuError> {
        Ok(Self {
            operation_id: value.operation_id,
            source_resource_id: GpuResourceId(value.source_resource_id),
            source_generation: value.source_generation,
            destination_resource_id: GpuResourceId(value.destination_resource_id),
            destination_generation: value.destination_generation,
            byte_length: value.byte_length,
            stream_id: value.stream_id,
            direction: GpuTransferDirection::from_raw(value.direction)?,
            asynchronous: value.asynchronous != 0,
            pinned_host: value.pinned_host != 0,
            completed: value.completed != 0,
            submit_ns: value.submit_ns,
            wait_ns: value.wait_ns,
            duration_ns: value.duration_ns,
        })
    }

    /// Observed effective bandwidth in GB/s (bytes / nanoseconds).
    pub fn bandwidth_gbps(&self) -> Option<f64> {
        if self.byte_length == 0 || self.duration_ns == 0 {
            None
        } else {
            Some(self.byte_length as f64 / (self.duration_ns as f64 / 1e9) / 1e9)
        }
    }
}

/// Completion-time transfer accounting. Submission counters in
/// [`GpuRuntimeStats`] remain request counters; these bytes move to completed or
/// failed only after native completion/failure proof. A single CUDA copy
/// reports either full completion or full failed/unknown bytes (never partial).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GpuTransferAccounting {
    pub submitted_operations: u64,
    pub submitted_bytes: u64,
    pub completed_operations: u64,
    pub completed_bytes: u64,
    pub failed_operations: u64,
    pub failed_bytes: u64,
    pub unknown_bytes: u64,
    pub inflight_operations: u64,
    pub quarantined_operations: u64,
}

impl From<raw::FgpuTransferAccounting> for GpuTransferAccounting {
    fn from(value: raw::FgpuTransferAccounting) -> Self {
        Self {
            submitted_operations: value.submitted_operations,
            submitted_bytes: value.submitted_bytes,
            completed_operations: value.completed_operations,
            completed_bytes: value.completed_bytes,
            failed_operations: value.failed_operations,
            failed_bytes: value.failed_bytes,
            unknown_bytes: value.unknown_bytes,
            inflight_operations: value.inflight_operations,
            quarantined_operations: value.quarantined_operations,
        }
    }
}

/// Cumulative runtime statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GpuRuntimeStats {
    pub allocation_requests: u64,
    pub allocation_successes: u64,
    pub allocation_failures: u64,
    pub releases: u64,
    pub current_owned_bytes: u64,
    pub high_water_owned_bytes: u64,
    pub current_registered_bytes: u64,
    pub high_water_registered_bytes: u64,
    pub current_device_bytes: u64,
    pub current_pinned_bytes: u64,
    pub current_pageable_bytes: u64,
    pub registration_requests: u64,
    pub registration_successes: u64,
    pub registration_failures: u64,
    pub transfer_requests: u64,
    pub transfer_completed: u64,
    pub transfer_failed: u64,
    pub transfer_bytes: u64,
    pub h2d_requests: u64,
    pub h2d_bytes: u64,
    pub d2h_requests: u64,
    pub d2h_bytes: u64,
    pub d2d_requests: u64,
    pub d2d_bytes: u64,
    pub h2h_requests: u64,
    pub h2h_bytes: u64,
    pub async_transfer_requests: u64,
    pub sync_transfer_requests: u64,
    pub lease_acquires: u64,
    pub lease_releases: u64,
    pub active_leases: u64,
    pub bindings_created: u64,
    pub bindings_released: u64,
    pub active_bindings: u64,
    pub streams_created: u64,
    pub streams_destroyed: u64,
    pub events_created: u64,
    pub events_destroyed: u64,
    pub inflight_operations: u64,
    pub host_write_bytes: u64,
    pub host_read_bytes: u64,
    pub driver_version: i32,
    pub driver_available: bool,
}

impl From<raw::FgpuRuntimeStats> for GpuRuntimeStats {
    fn from(value: raw::FgpuRuntimeStats) -> Self {
        Self {
            allocation_requests: value.allocation_requests,
            allocation_successes: value.allocation_successes,
            allocation_failures: value.allocation_failures,
            releases: value.releases,
            current_owned_bytes: value.current_owned_bytes,
            high_water_owned_bytes: value.high_water_owned_bytes,
            current_registered_bytes: value.current_registered_bytes,
            high_water_registered_bytes: value.high_water_registered_bytes,
            current_device_bytes: value.current_device_bytes,
            current_pinned_bytes: value.current_pinned_bytes,
            current_pageable_bytes: value.current_pageable_bytes,
            registration_requests: value.registration_requests,
            registration_successes: value.registration_successes,
            registration_failures: value.registration_failures,
            transfer_requests: value.transfer_requests,
            transfer_completed: value.transfer_completed,
            transfer_failed: value.transfer_failed,
            transfer_bytes: value.transfer_bytes,
            h2d_requests: value.h2d_requests,
            h2d_bytes: value.h2d_bytes,
            d2h_requests: value.d2h_requests,
            d2h_bytes: value.d2h_bytes,
            d2d_requests: value.d2d_requests,
            d2d_bytes: value.d2d_bytes,
            h2h_requests: value.h2h_requests,
            h2h_bytes: value.h2h_bytes,
            async_transfer_requests: value.async_transfer_requests,
            sync_transfer_requests: value.sync_transfer_requests,
            lease_acquires: value.lease_acquires,
            lease_releases: value.lease_releases,
            active_leases: value.active_leases,
            bindings_created: value.bindings_created,
            bindings_released: value.bindings_released,
            active_bindings: value.active_bindings,
            streams_created: value.streams_created,
            streams_destroyed: value.streams_destroyed,
            events_created: value.events_created,
            events_destroyed: value.events_destroyed,
            inflight_operations: value.inflight_operations,
            host_write_bytes: value.host_write_bytes,
            host_read_bytes: value.host_read_bytes,
            driver_version: value.driver_version,
            driver_available: value.driver_available != 0,
        }
    }
}

/// Point-in-time observation of all runtime-managed objects and counters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuObservation {
    pub contract_version: u32,
    pub driver_available: bool,
    pub driver_version: i32,
    pub devices: Vec<GpuDeviceInfo>,
    pub resources: Vec<GpuBufferInfo>,
    pub streams: Vec<GpuStreamInfo>,
    pub bindings: Vec<GpuBindingInfo>,
    pub stats: GpuRuntimeStats,
}

/// Provider-neutral GPU runtime.
pub struct GpuRuntime {
    inner: Arc<RuntimeInner>,
    /// Only the original public runtime handle shuts down the shared native
    /// runtime on drop. Internal views created with `from_inner` borrow the
    /// lifetime of the owner (for example a model-level expert store) and must
    /// never shut the runtime down when a temporary view is dropped.
    owns_shutdown: bool,
}

impl GpuRuntime {
    /// Create a runtime and discover available devices.
    pub fn new() -> Result<Self, GpuError> {
        if safety::process_restart_required() {
            return Err(GpuError::DeviceUnavailable(
                "process GPU safety state is quarantined; restart the process".to_string(),
            ));
        }
        let mut handle = 0u64;
        // SAFETY: out pointer is valid for one u64 and no handles are retained
        // by this call.
        let code = unsafe { raw::fgpu_runtime_create(&mut handle) };
        check_code(code)?;
        Ok(Self {
            inner: Arc::new(RuntimeInner {
                handle,
                alive: RwLock::new(true),
                external_streaming_guards: AtomicUsize::new(0),
                active_sessions: AtomicUsize::new(0),
                runtime_epoch: NEXT_RUNTIME_EPOCH.fetch_add(1, Ordering::Relaxed),
                unresolved_transfer_jobs: AtomicUsize::new(0),
                next_transfer_job_id: AtomicU64::new(1),
                expert_transfer_state: Mutex::new(
                    expert_transfer::ExpertTransferRuntimeState::new(),
                ),
                #[cfg(test)]
                fail_expert_transfer_fence_once: AtomicBool::new(false),
            }),
            owns_shutdown: true,
        })
    }

    pub(crate) fn from_inner(inner: Arc<RuntimeInner>) -> Self {
        Self {
            inner,
            owns_shutdown: false,
        }
    }

    pub(crate) fn owner_inner(&self) -> Arc<RuntimeInner> {
        Arc::clone(&self.inner)
    }

    /// Provider runtime incarnation epoch. Unique per live `GpuRuntime` in the
    /// process and included in asynchronous expert-transfer job identities.
    pub fn runtime_epoch(&self) -> u64 {
        self.inner.runtime_epoch()
    }

    /// Native runtime contract version.
    pub fn contract_version() -> u32 {
        // SAFETY: pure version query without runtime state.
        unsafe { raw::fgpu_runtime_contract_version() }
    }

    /// Bounded safety observation for one runtime device. Read-only; never
    /// submits CUDA work and remains available after a safety quarantine.
    pub fn device_safety(
        &self,
        device: GpuDeviceId,
    ) -> Result<safety::GpuDeviceSafetyObservation, GpuError> {
        let (code, info) = self.inner.with_observation_raw(|handle| {
            let mut info = raw::FgpuDeviceSafetyInfo::default();
            // SAFETY: out pointer is valid writable memory.
            let code = unsafe { raw::fgpu_device_safety_get(handle, device.index(), &mut info) };
            (code, info)
        })?;
        check_code(code)?;
        let process = safety::process_safety_observation();
        let mut health = safety::health_from_raw(info.health);
        if process.restart_required && health == safety::GpuScopeHealth::Healthy {
            health = safety::GpuScopeHealth::Quarantined;
        }
        let mut failure = safety::failure_from_raw(&info.failure);
        if failure.is_none() && process.restart_required {
            failure = process.failure.clone();
        }
        let fault_epoch = if process.restart_required {
            info.fault_epoch.max(process.fault_epoch)
        } else {
            info.fault_epoch
        };
        Ok(safety::GpuDeviceSafetyObservation {
            contract_version: safety::GPU_SAFETY_CONTRACT_VERSION,
            device,
            health,
            recovery: safety::recovery_for_health(health),
            fault_epoch,
            failure,
            active_operations: info.active_operations,
            quarantined_operations: info.quarantined_operations,
            quarantined_resources: info.quarantined_resources,
            can_accept_work: info.can_accept_work != 0
                && health == safety::GpuScopeHealth::Healthy
                && !process.restart_required,
            can_shutdown: info.can_shutdown != 0
                && health == safety::GpuScopeHealth::Healthy
                && !process.restart_required,
            counters: safety::GpuFailureCounters {
                failures_observed: info.failures_observed,
                operations_retained: info.operations_retained,
                resources_quarantined: info.resources_quarantined,
            },
        })
    }

    /// Bounded aggregate safety observation for this runtime. Read-only and
    /// available while a safety quarantine is active.
    pub fn safety_observation(&self) -> Result<safety::GpuRuntimeSafetyObservation, GpuError> {
        let (code, info) = self.inner.with_observation_raw(|handle| {
            let mut info = raw::FgpuRuntimeSafetyInfo::default();
            // SAFETY: out pointer is valid writable memory.
            let code = unsafe { raw::fgpu_runtime_safety_get(handle, &mut info) };
            (code, info)
        })?;
        check_code(code)?;
        let (count_code, device_count) = self.inner.with_observation_raw(|handle| {
            let mut count = 0u32;
            // SAFETY: out pointer is valid.
            let code = unsafe { raw::fgpu_runtime_device_count(handle, &mut count) };
            (code, count)
        })?;
        check_code(count_code)?;
        let mut devices_healthy = 0u32;
        let mut devices_quarantined = 0u32;
        for index in 0..device_count {
            let (dcode, dinfo) = self.inner.with_observation_raw(|handle| {
                let mut info = raw::FgpuDeviceSafetyInfo::default();
                // SAFETY: out pointer is valid writable memory.
                let code = unsafe { raw::fgpu_device_safety_get(handle, index, &mut info) };
                (code, info)
            })?;
            check_code(dcode)?;
            match safety::health_from_raw(dinfo.health) {
                safety::GpuScopeHealth::Healthy => devices_healthy += 1,
                safety::GpuScopeHealth::Quarantined => devices_quarantined += 1,
                safety::GpuScopeHealth::Shutdown => {}
            }
        }
        let process = safety::process_safety_observation();
        let mut health = safety::health_from_raw(info.health);
        if process.restart_required && health == safety::GpuScopeHealth::Healthy {
            health = safety::GpuScopeHealth::Quarantined;
        }
        let mut failure = safety::failure_from_raw(&info.failure);
        if failure.is_none() && process.restart_required {
            failure = process.failure.clone();
        }
        let active_sessions = self.inner.active_sessions.load(Ordering::Acquire) as u32;
        let external_guards = self.inner.external_streaming_guards.load(Ordering::Acquire) as u32;
        let unresolved_transfers =
            self.inner.unresolved_transfer_jobs.load(Ordering::Acquire) as u32;
        Ok(safety::GpuRuntimeSafetyObservation {
            contract_version: safety::GPU_SAFETY_CONTRACT_VERSION,
            health,
            recovery: safety::recovery_for_health(health),
            fault_epoch: if process.restart_required {
                info.fault_epoch.max(process.fault_epoch)
            } else {
                info.fault_epoch
            },
            failure,
            devices_total: device_count,
            devices_healthy,
            devices_quarantined,
            active_operations: info.active_operations,
            quarantined_operations: info.quarantined_operations,
            quarantined_resources: info.quarantined_resources,
            active_sessions,
            external_streaming_guards: external_guards,
            can_accept_work: info.can_accept_work != 0
                && health == safety::GpuScopeHealth::Healthy
                && !process.restart_required,
            can_shutdown: info.can_shutdown != 0
                && health == safety::GpuScopeHealth::Healthy
                && external_guards == 0
                && unresolved_transfers == 0
                && !process.restart_required,
            counters: safety::GpuFailureCounters {
                failures_observed: info.failures_observed,
                operations_retained: info.operations_retained,
                resources_quarantined: info.resources_quarantined,
            },
        })
    }

    /// Shut down the runtime eagerly. All outstanding operations are drained
    /// safely; handles created by this runtime subsequently report shutdown.
    /// Idempotent.
    pub fn shutdown(&self) -> Result<(), GpuError> {
        self.inner.shutdown()
    }

    /// Whether this runtime has been shut down.
    pub fn is_shutdown(&self) -> bool {
        self.inner.is_shutdown()
    }

    /// Driver availability and version reported by the runtime.
    pub fn driver_info(&self) -> Result<GpuDriverInfo, GpuError> {
        let (available, version) = self.inner.with_handle(|handle| {
            let mut available: i32 = 0;
            let mut version: i32 = 0;
            // SAFETY: both out pointers are valid and live for the call.
            let code =
                unsafe { raw::fgpu_runtime_driver_info(handle, &mut available, &mut version) };
            (code, (available != 0, version))
        })?;
        Ok(GpuDriverInfo { available, version })
    }

    /// Enumerate all discovered devices (CPU host device first when present).
    pub fn devices(&self) -> Result<Vec<GpuDeviceInfo>, GpuError> {
        let count = self.inner.with_handle(|handle| {
            let mut count = 0u32;
            // SAFETY: out pointer is valid for the duration of the call.
            let code = unsafe { raw::fgpu_runtime_device_count(handle, &mut count) };
            (code, count)
        })?;
        let mut devices = Vec::with_capacity(count as usize);
        for index in 0..count {
            devices.push(self.device_info(GpuDeviceId(index))?);
        }
        Ok(devices)
    }

    /// Information for one discovered device.
    pub fn device_info(&self, device: GpuDeviceId) -> Result<GpuDeviceInfo, GpuError> {
        let info = self.inner.with_handle(|handle| {
            let mut info = raw::FgpuDeviceInfo::default();
            // SAFETY: info is valid writable memory; index is validated by the
            // native runtime.
            let code = unsafe { raw::fgpu_runtime_device_info(handle, device.index(), &mut info) };
            (code, info)
        })?;
        GpuDeviceInfo::from_raw(info)
    }

    /// PCI bus identifier for a CUDA device (for example `0000:01:00.0`),
    /// or `None` for the virtual CPU host device.
    ///
    /// This is a runtime-minted device fact, not a CUDA handle; it is the
    /// basis for explicit R12.1 backend device identity mapping with ggml's
    /// lower-case PCI `device_id`.
    pub fn device_pci_bus_id(&self, device: GpuDeviceId) -> Result<Option<String>, GpuError> {
        let raw = self.inner.with_handle(|handle| {
            let mut buffer = [0 as c_char; 64];
            // SAFETY: buffer is valid writable memory for its full length and
            // the native function copies a null-terminated string.
            let code = unsafe {
                raw::fgpu_device_pci_bus_id(
                    handle,
                    device.index(),
                    buffer.as_mut_ptr(),
                    buffer.len() as u64,
                )
            };
            (code, buffer)
        })?;
        let text = c_char_array_string(&raw);
        if text.is_empty() {
            Ok(None)
        } else {
            Ok(Some(text))
        }
    }

    /// Initialize a device's execution context and default stream.
    pub fn initialize_device(&self, device: GpuDeviceId) -> Result<GpuDeviceInfo, GpuError> {
        let info = self.inner.with_handle(|handle| {
            let mut info = raw::FgpuDeviceInfo::default();
            // SAFETY: info is valid writable memory.
            let code =
                unsafe { raw::fgpu_runtime_initialize_device(handle, device.index(), &mut info) };
            (code, info)
        })?;
        GpuDeviceInfo::from_raw(info)
    }

    /// Query current memory availability for an initialized device.
    pub fn device_memory(&self, device: GpuDeviceId) -> Result<GpuMemoryInfo, GpuError> {
        let (free_bytes, total_bytes) = self.inner.with_handle(|handle| {
            let mut free_bytes = 0u64;
            let mut total_bytes = 0u64;
            // SAFETY: both out pointers are valid for the call.
            let code = unsafe {
                raw::fgpu_runtime_device_memory(
                    handle,
                    device.index(),
                    &mut free_bytes,
                    &mut total_bytes,
                )
            };
            (code, (free_bytes, total_bytes))
        })?;
        Ok(GpuMemoryInfo {
            free_bytes,
            total_bytes,
        })
    }

    /// Query whether device `a` can directly access peer device `b`.
    pub fn can_access_peer(&self, a: GpuDeviceId, b: GpuDeviceId) -> Result<bool, GpuError> {
        let can = self.inner.with_handle(|handle| {
            let mut can = 0u32;
            // SAFETY: out pointer is valid for the call.
            let code = unsafe {
                raw::fgpu_runtime_can_access_peer(handle, a.index(), b.index(), &mut can)
            };
            (code, can != 0)
        })?;
        Ok(can)
    }

    /// Cumulative runtime counters (legacy transfer request/bytes fields are
    /// submission accounting; use [`Self::transfer_accounting`] for
    /// completion-time byte facts).
    pub fn stats(&self) -> Result<GpuRuntimeStats, GpuError> {
        let stats = self.inner.with_handle(|handle| {
            let mut stats = raw::FgpuRuntimeStats::default();
            // SAFETY: stats is valid writable memory for the call.
            let code = unsafe { raw::fgpu_runtime_get_stats(handle, &mut stats) };
            (code, stats)
        })?;
        Ok(stats.into())
    }

    /// Completion-time transfer accounting promoted only on native proof.
    /// Read-only and remains available after a safety latch for diagnostics.
    pub fn transfer_accounting(&self) -> Result<GpuTransferAccounting, GpuError> {
        let (code, accounting) = self.inner.with_observation_raw(|handle| {
            let mut accounting = raw::FgpuTransferAccounting::default();
            // SAFETY: accounting is valid writable memory for the call.
            let code =
                unsafe { raw::fgpu_runtime_get_transfer_accounting(handle, &mut accounting) };
            (code, accounting)
        })?;
        check_code(code)?;
        Ok(accounting.into())
    }

    /// Take a consistent observation snapshot of devices, resources, streams,
    /// bindings and cumulative counters. Observation uses only public
    /// enumeration queries and does not allocate or transfer memory.
    pub fn observe(&self) -> Result<GpuObservation, GpuError> {
        let driver = self.driver_info()?;
        let devices = self.devices()?;
        let stats = self.stats()?;

        let resource_count = self.inner.with_handle(|handle| {
            let mut count = 0u32;
            // SAFETY: out pointer is valid.
            let code = unsafe { raw::fgpu_runtime_resource_count(handle, &mut count) };
            (code, count)
        })?;
        let mut resources = Vec::with_capacity(resource_count as usize);
        for index in 0..resource_count {
            let entry = self.inner.with_handle(|handle| {
                let mut id = 0u64;
                let mut generation = 0u64;
                // SAFETY: both out pointers are valid.
                let code = unsafe {
                    raw::fgpu_runtime_resource_at(handle, index, &mut id, &mut generation)
                };
                (code, (id, generation))
            });
            let (id, generation) = match entry {
                Ok(value) => value,
                Err(GpuError::NotFound(_)) | Err(GpuError::StaleGeneration(_)) => continue,
                Err(error) => return Err(error),
            };
            let info = self.inner.with_handle(|handle| {
                let mut info = raw::FgpuBufferInfo::default();
                // SAFETY: info is valid writable memory.
                let code = unsafe { raw::fgpu_buffer_get_info(handle, id, generation, &mut info) };
                (code, info)
            });
            match info.and_then(GpuBufferInfo::from_raw) {
                Ok(value) => resources.push(value),
                Err(GpuError::NotFound(_)) | Err(GpuError::StaleGeneration(_)) => continue,
                Err(error) => return Err(error),
            }
        }

        let stream_count = self.inner.with_handle(|handle| {
            let mut count = 0u32;
            // SAFETY: out pointer is valid.
            let code = unsafe { raw::fgpu_runtime_stream_count(handle, &mut count) };
            (code, count)
        })?;
        let mut streams = Vec::with_capacity(stream_count as usize);
        for index in 0..stream_count {
            let stream_id = self.inner.with_handle(|handle| {
                let mut stream_id = 0u64;
                // SAFETY: out pointer is valid.
                let code = unsafe { raw::fgpu_runtime_stream_at(handle, index, &mut stream_id) };
                (code, stream_id)
            });
            let stream_id = match stream_id {
                Ok(value) => value,
                Err(GpuError::NotFound(_)) => continue,
                Err(error) => return Err(error),
            };
            let info = self.inner.with_handle(|handle| {
                let mut info = raw::FgpuStreamInfo::default();
                // SAFETY: out pointer is valid.
                let code = unsafe { raw::fgpu_stream_get_info(handle, stream_id, &mut info) };
                (code, info)
            });
            match info.and_then(GpuStreamInfo::from_raw) {
                Ok(value) => streams.push(value),
                Err(GpuError::NotFound(_)) => continue,
                Err(error) => return Err(error),
            }
        }

        let binding_count = self.inner.with_handle(|handle| {
            let mut count = 0u32;
            // SAFETY: out pointer is valid.
            let code = unsafe { raw::fgpu_runtime_binding_count(handle, &mut count) };
            (code, count)
        })?;
        let mut bindings = Vec::with_capacity(binding_count as usize);
        for index in 0..binding_count {
            let entry = self.inner.with_handle(|handle| {
                let mut id = 0u64;
                let mut generation = 0u64;
                // SAFETY: both out pointers are valid.
                let code = unsafe {
                    raw::fgpu_runtime_binding_at(handle, index, &mut id, &mut generation)
                };
                (code, (id, generation))
            });
            let (id, generation) = match entry {
                Ok(value) => value,
                Err(GpuError::NotFound(_)) => continue,
                Err(error) => return Err(error),
            };
            let info = self.inner.with_handle(|handle| {
                let mut info = raw::FgpuBindingInfo::default();
                // SAFETY: out pointer is valid.
                let code = unsafe { raw::fgpu_binding_get_info(handle, id, generation, &mut info) };
                (code, info)
            });
            match info.and_then(GpuBindingInfo::from_raw) {
                Ok(value) => bindings.push(value),
                Err(GpuError::NotFound(_)) | Err(GpuError::StaleGeneration(_)) => continue,
                Err(error) => return Err(error),
            }
        }

        Ok(GpuObservation {
            contract_version: GPU_RUNTIME_CONTRACT_VERSION,
            driver_available: driver.available,
            driver_version: driver.version,
            devices,
            resources,
            streams,
            bindings,
            stats,
        })
    }

    /// Allocate a buffer with explicit placement, size, alignment and access.
    pub fn allocate(
        &self,
        device: GpuDeviceId,
        placement: GpuMemoryPlacement,
        bytes: u64,
        alignment: u64,
        access: GpuMemoryAccess,
    ) -> Result<GpuBuffer, GpuError> {
        let (id, generation) = self.inner.with_handle(|handle| {
            let mut id = 0u64;
            let mut generation = 0u64;
            // SAFETY: out pointers are valid; native validates placement and
            // size and returns runtime-minted identifiers.
            let code = unsafe {
                raw::fgpu_buffer_allocate(
                    handle,
                    device.index(),
                    placement.to_raw(),
                    bytes,
                    alignment,
                    access.to_raw(),
                    &mut id,
                    &mut generation,
                )
            };
            (code, (id, generation))
        })?;
        Ok(GpuBuffer::new(
            Arc::clone(&self.inner),
            id,
            generation,
            device,
        ))
    }

    /// Allocate a pageable host buffer with default alignment.
    pub fn allocate_host_pageable(
        &self,
        device: GpuDeviceId,
        bytes: u64,
    ) -> Result<GpuBuffer, GpuError> {
        self.allocate(
            device,
            GpuMemoryPlacement::HostPageable,
            bytes,
            DEFAULT_GPU_BUFFER_ALIGNMENT,
            GpuMemoryAccess::ReadWrite,
        )
    }

    /// Allocate a pinned host buffer with default alignment.
    pub fn allocate_host_pinned(
        &self,
        device: GpuDeviceId,
        bytes: u64,
    ) -> Result<GpuBuffer, GpuError> {
        self.allocate(
            device,
            GpuMemoryPlacement::HostPinned,
            bytes,
            DEFAULT_GPU_BUFFER_ALIGNMENT,
            GpuMemoryAccess::ReadWrite,
        )
    }

    /// Allocate device-local memory with default alignment.
    pub fn allocate_device(&self, device: GpuDeviceId, bytes: u64) -> Result<GpuBuffer, GpuError> {
        self.allocate(
            device,
            GpuMemoryPlacement::DeviceLocal,
            bytes,
            DEFAULT_GPU_BUFFER_ALIGNMENT,
            GpuMemoryAccess::ReadWrite,
        )
    }

    /// Register an existing mutable host slice as pinned/registered memory
    /// without copying. The returned guard borrows the slice for its lifetime.
    pub fn register_host<'a>(
        &self,
        device: GpuDeviceId,
        host: &'a mut [u8],
    ) -> Result<GpuExternalHostBuffer<'a>, GpuError> {
        if host.is_empty() {
            return Err(GpuError::InvalidArgument(
                "registered host slice must not be empty".to_string(),
            ));
        }
        let ptr = host.as_mut_ptr();
        let bytes = host.len() as u64;
        let buffer = self.register_host_raw(
            device,
            ptr.cast_const().cast(),
            bytes,
            raw::FGPU_ACCESS_READ_WRITE,
        )?;
        Ok(GpuExternalHostBuffer {
            buffer,
            _marker: PhantomData,
        })
    }

    /// Register an existing read-only host slice as pinned/registered memory
    /// without copying. The returned guard borrows the slice for its lifetime.
    pub fn register_host_read_only<'a>(
        &self,
        device: GpuDeviceId,
        host: &'a [u8],
    ) -> Result<GpuExternalHostBuffer<'a>, GpuError> {
        if host.is_empty() {
            return Err(GpuError::InvalidArgument(
                "registered host slice must not be empty".to_string(),
            ));
        }
        let buffer = self.register_host_raw(
            device,
            host.as_ptr().cast(),
            host.len() as u64,
            raw::FGPU_ACCESS_READ_ONLY,
        )?;
        Ok(GpuExternalHostBuffer {
            buffer,
            _marker: PhantomData,
        })
    }

    fn register_host_raw(
        &self,
        device: GpuDeviceId,
        ptr: *const std::ffi::c_void,
        bytes: u64,
        access: u32,
    ) -> Result<GpuBuffer, GpuError> {
        let (id, generation) = self.inner.with_handle(|handle| {
            let mut id = 0u64;
            let mut generation = 0u64;
            // SAFETY: pointer and length describe the caller-borrowed slice;
            // the native registration retains only the address until release.
            let code = unsafe {
                raw::fgpu_buffer_register_host(
                    handle,
                    device.index(),
                    ptr,
                    bytes,
                    access,
                    &mut id,
                    &mut generation,
                )
            };
            (code, (id, generation))
        })?;
        Ok(GpuBuffer::new(
            Arc::clone(&self.inner),
            id,
            generation,
            device,
        ))
    }

    /// Return the default stream for an initialized device.
    pub fn default_stream(&self, device: GpuDeviceId) -> Result<GpuStream, GpuError> {
        let stream_id = self.inner.with_handle(|handle| {
            let mut stream_id = 0u64;
            // SAFETY: out pointer is valid.
            let code =
                unsafe { raw::fgpu_runtime_default_stream(handle, device.index(), &mut stream_id) };
            (code, stream_id)
        })?;
        Ok(GpuStream {
            inner: Arc::clone(&self.inner),
            id: stream_id,
            device,
            kind: GpuStreamKind::Default,
            is_default: true,
            active: true,
        })
    }

    /// Create an ordered user stream on an initialized device.
    pub fn create_stream(
        &self,
        device: GpuDeviceId,
        kind: GpuStreamKind,
    ) -> Result<GpuStream, GpuError> {
        let stream_id = self.inner.with_handle(|handle| {
            let mut stream_id = 0u64;
            // SAFETY: out pointer is valid.
            let code = unsafe {
                raw::fgpu_stream_create(handle, device.index(), kind.to_raw(), &mut stream_id)
            };
            (code, stream_id)
        })?;
        Ok(GpuStream {
            inner: Arc::clone(&self.inner),
            id: stream_id,
            device,
            kind,
            is_default: false,
            active: true,
        })
    }

    /// Create an event object bound to an initialized device.
    pub fn create_event(&self, device: GpuDeviceId) -> Result<GpuEvent, GpuError> {
        GpuEvent::create_for_inner(Arc::clone(&self.inner), device)
    }

    /// Bind a runtime buffer to a streaming resource category through the
    /// shared lease/binding/observation infrastructure.
    pub fn bind_streaming_resource(
        &self,
        buffer: &GpuBuffer,
        kind: StreamingResourceKind,
    ) -> Result<GpuStreamingBinding, GpuError> {
        self.bind_resource(buffer, GpuResourceKind::from(kind))
    }

    /// Bind a runtime buffer to an explicit resource category.
    pub fn bind_resource(
        &self,
        buffer: &GpuBuffer,
        kind: GpuResourceKind,
    ) -> Result<GpuStreamingBinding, GpuError> {
        if !Arc::ptr_eq(&self.inner, &buffer.inner) {
            return Err(GpuError::InvalidArgument(
                "buffer belongs to a different GPU runtime".to_string(),
            ));
        }
        buffer.bind_resource(kind)
    }

    /// Submit a transfer between runtime buffers on `stream`.
    pub fn submit_transfer(
        &self,
        stream: &GpuStream,
        request: GpuTransferRequest<'_>,
    ) -> Result<GpuTransfer, GpuError> {
        match self.submit_transfer_inner(stream, request, false, None)? {
            GpuCancellableSubmission::Submitted(transfer) => Ok(transfer),
            GpuCancellableSubmission::Cancelled(_) => Err(GpuError::Internal(
                "non-cancellable transfer submission returned cancellation".to_string(),
            )),
        }
    }

    /// Submit a transfer with a pre-submission cancellation token.
    ///
    /// Validation and endpoint checks run first. If cancellation wins before
    /// the provider submission commit point, no native operation is created and
    /// the result is `Cancelled(CancelledBeforeSubmission)`. Once committed,
    /// later cancellation requests return
    /// `CancellationRequestedNotInterruptible` and the transfer continues.
    pub fn submit_transfer_cancellable(
        &self,
        stream: &GpuStream,
        request: GpuTransferRequest<'_>,
        cancellation: &GpuCancellationRequest,
    ) -> Result<GpuCancellableSubmission<GpuTransfer>, GpuError> {
        self.submit_transfer_inner(stream, request, false, Some(cancellation))
    }

    /// Submit the transfer belonging to an exclusively retained expert-transfer
    /// job. This crate-private path is the only one allowed to use endpoints
    /// reserved by a pending job.
    pub(crate) fn submit_transfer_reserved(
        &self,
        stream: &GpuStream,
        request: GpuTransferRequest<'_>,
    ) -> Result<GpuTransfer, GpuError> {
        match self.submit_transfer_inner(stream, request, true, None)? {
            GpuCancellableSubmission::Submitted(transfer) => Ok(transfer),
            GpuCancellableSubmission::Cancelled(_) => Err(GpuError::Internal(
                "reserved transfer submission returned cancellation".to_string(),
            )),
        }
    }

    fn submit_transfer_inner(
        &self,
        stream: &GpuStream,
        request: GpuTransferRequest<'_>,
        reserved_endpoints: bool,
        cancellation: Option<&GpuCancellationRequest>,
    ) -> Result<GpuCancellableSubmission<GpuTransfer>, GpuError> {
        if !Arc::ptr_eq(&self.inner, &stream.inner) {
            return Err(GpuError::InvalidArgument(
                "stream belongs to a different GPU runtime".to_string(),
            ));
        }
        if !stream.active {
            return Err(GpuError::AlreadyReleased(
                "stream handle has been released".to_string(),
            ));
        }
        let GpuTransferEndpoint::Buffer {
            buffer: source,
            offset: source_offset,
        } = request.source;
        let GpuTransferEndpoint::Buffer {
            buffer: destination,
            offset: destination_offset,
        } = request.destination;
        if !Arc::ptr_eq(&self.inner, &source.inner) || !Arc::ptr_eq(&self.inner, &destination.inner)
        {
            return Err(GpuError::InvalidArgument(
                "transfer buffer belongs to a different GPU runtime".to_string(),
            ));
        }
        if !source.active || !destination.active {
            return Err(GpuError::AlreadyReleased(
                "transfer buffer has been released".to_string(),
            ));
        }
        if let Some(cancellation) = cancellation {
            match cancellation.try_commit() {
                GpuCancellationCommit::Committed => {}
                GpuCancellationCommit::CancelledBeforeSubmission => {
                    return Ok(GpuCancellableSubmission::Cancelled(
                        GpuCancellationOutcome::CancelledBeforeSubmission,
                    ));
                }
                GpuCancellationCommit::AlreadyCommitted => {
                    return Err(GpuError::InvalidState(
                        "cancellation request is already attached to another submission"
                            .to_string(),
                    ));
                }
            }
        }
        let previous_epoch = self.inner.native_quarantine_epoch();
        let submit = if reserved_endpoints {
            raw::fgpu_transfer_submit_reserved
        } else {
            raw::fgpu_transfer_submit
        };
        let result = self.inner.with_handle(|handle| {
            let mut operation_id = 0u64;
            let mut completed = 0u32;
            let mut report = raw::FgpuTransferReport::default();
            // SAFETY: all output pointers are valid; native validates ranges,
            // placements, access modes, endpoint reservation and stream ordering.
            let code = unsafe {
                submit(
                    handle,
                    source.id,
                    source.generation,
                    source_offset,
                    destination.id,
                    destination.generation,
                    destination_offset,
                    request.byte_length,
                    stream.id,
                    &mut operation_id,
                    &mut completed,
                    &mut report,
                )
            };
            (code, (operation_id, completed, report))
        });
        self.inner.note_quarantine_transition(previous_epoch);
        let (operation_id, completed, report) = match result {
            Ok(value) => value,
            Err(error) => {
                self.inner.note_uncertain_error(
                    &error,
                    safety::GpuFailureSource::StagingRuntime,
                    1,
                    2,
                );
                return Err(error);
            }
        };
        let report = GpuTransferReport::from_raw(report)?;
        let _ = completed;
        Ok(GpuCancellableSubmission::Submitted(GpuTransfer {
            inner: Arc::clone(&self.inner),
            operation_id,
            device: stream.device(),
            initial_report: report,
        }))
    }
}

impl GpuRuntime {
    /// Stage bytes from a file into a runtime host buffer (pageable or pinned).
    ///
    /// This models the SSD/host-storage to RAM step of a multi-tier load. It
    /// reads in bounded chunks with positional reads (no file-offset mutation)
    /// and writes through the runtime host-buffer API, so `host_write_bytes`
    /// accounting remains truthful. An I/O error (including unexpected EOF)
    /// returns `GpuError::Io`; chunks already written before the error remain in
    /// the buffer and are documented as a partial stage.
    pub fn stage_host_from_file(
        &self,
        buffer: &GpuBuffer,
        buffer_offset: u64,
        file: &std::fs::File,
        file_offset: u64,
        byte_length: u64,
    ) -> Result<GpuHostStageReport, GpuError> {
        if !Arc::ptr_eq(&self.inner, &buffer.inner) {
            return Err(GpuError::InvalidArgument(
                "host staging buffer belongs to a different GPU runtime".to_string(),
            ));
        }
        buffer.ensure_active()?;
        if byte_length == 0 {
            return Err(GpuError::InvalidArgument(
                "host staging byte length must be nonzero".to_string(),
            ));
        }
        let info = buffer.info()?;
        if !info.host_accessible {
            return Err(GpuError::NotHostAccessible(
                "host staging requires a pageable or pinned host buffer".to_string(),
            ));
        }
        if buffer_offset > info.byte_length || byte_length > info.byte_length - buffer_offset {
            return Err(GpuError::InvalidArgument(
                "host staging range is out of bounds".to_string(),
            ));
        }
        let pinned = info.placement == GpuMemoryPlacement::HostPinned;
        let started = Instant::now();
        let chunk_size = 1024 * 1024usize;
        let mut chunk = vec![0u8; chunk_size];
        let mut written = 0u64;
        let mut chunks = 0u64;
        while written < byte_length {
            let want = std::cmp::min(chunk_size as u64, byte_length - written) as usize;
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileExt;
                let mut filled = 0usize;
                while filled < want {
                    let count = file
                        .read_at(
                            &mut chunk[filled..want],
                            file_offset + written + filled as u64,
                        )
                        .map_err(|error| {
                            GpuError::Io(format!("stage_host_from_file read failed: {error}"))
                        })?;
                    if count == 0 {
                        return Err(GpuError::Io(format!(
                            "stage_host_from_file unexpected EOF at byte {}",
                            written + filled as u64
                        )));
                    }
                    filled += count;
                }
            }
            #[cfg(not(unix))]
            {
                let _ = want;
                return Err(GpuError::Unsupported(
                    "stage_host_from_file requires a Unix file descriptor".to_string(),
                ));
            }
            buffer.write_host(buffer_offset + written, &chunk[..want])?;
            written += want as u64;
            chunks += 1;
        }
        Ok(GpuHostStageReport {
            buffer_id: info.resource_id,
            generation: info.generation,
            buffer_offset,
            file_offset,
            byte_length,
            bytes_written: written,
            chunks,
            pinned,
            duration_ns: started.elapsed().as_nanos() as u64,
        })
    }
}

impl Drop for GpuRuntime {
    fn drop(&mut self) {
        if self.owns_shutdown {
            let _ = self.inner.shutdown();
        }
    }
}

/// Keeps an R12.0 runtime alive and prevents explicit shutdown while an
/// external native engine (for example an external CUDA weight tensor) still
/// holds a raw view of one of its device allocations.
pub(crate) struct RuntimeStreamingKeepalive {
    inner: Arc<RuntimeInner>,
}

impl Drop for RuntimeStreamingKeepalive {
    fn drop(&mut self) {
        self.inner
            .external_streaming_guards
            .fetch_sub(1, Ordering::AcqRel);
    }
}

/// A runtime-minted buffer handle. Dropping the handle requests deferred
/// release; native memory is freed once active access drains.
pub struct GpuBuffer {
    inner: Arc<RuntimeInner>,
    id: u64,
    generation: u64,
    device: GpuDeviceId,
    active: bool,
    retained_for_job: bool,
}

impl fmt::Debug for GpuBuffer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GpuBuffer")
            .field("id", &self.id)
            .field("generation", &self.generation)
            .field("device", &self.device)
            .field("active", &self.active)
            .finish()
    }
}

impl GpuBuffer {
    fn new(inner: Arc<RuntimeInner>, id: u64, generation: u64, device: GpuDeviceId) -> Self {
        Self {
            inner,
            id,
            generation,
            device,
            active: true,
            retained_for_job: false,
        }
    }

    /// Runtime-minted resource identifier.
    pub fn id(&self) -> GpuResourceId {
        GpuResourceId(self.id)
    }

    /// Runtime-minted generation for stale-handle checks.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Device on which this buffer was allocated or registered.
    pub fn device(&self) -> GpuDeviceId {
        self.device
    }

    pub(crate) fn ensure_active(&self) -> Result<(), GpuError> {
        if self.active {
            Ok(())
        } else {
            Err(GpuError::AlreadyReleased(
                "buffer handle has been released".to_string(),
            ))
        }
    }

    /// Create an explicitly retained handle for provider-owned async work.
    /// Dropping the original handle only decrements the native reference count;
    /// native release/drop stays deferred until the retained owner drops too.
    pub(crate) fn retain_for_job(&self) -> Result<Self, GpuError> {
        self.ensure_active()?;
        self.inner.with_handle(|handle| {
            // SAFETY: native validates exact id/generation and increments the
            // handle reference count without allocating GPU work.
            let code = unsafe { raw::fgpu_buffer_retain(handle, self.id, self.generation) };
            (code, ())
        })?;
        let mut retained = Self::new(
            Arc::clone(&self.inner),
            self.id,
            self.generation,
            self.device,
        );
        retained.retained_for_job = true;
        Ok(retained)
    }

    fn native_deferred_release(&self) -> Result<(), GpuError> {
        let retained = self.retained_for_job;
        self.inner.with_handle(|handle| {
            // SAFETY: deferred release never frees memory with live users;
            // job-retained handles clear the exclusive reservation atomically
            // with their handle reference.
            let code = unsafe {
                if retained {
                    raw::fgpu_buffer_release_retained(handle, self.id, self.generation)
                } else {
                    raw::fgpu_buffer_drop(handle, self.id, self.generation)
                }
            };
            (code, ())
        })
    }

    /// Runtime bookkeeping snapshot for this buffer.
    pub fn info(&self) -> Result<GpuBufferInfo, GpuError> {
        self.ensure_active()?;
        let info = self.inner.with_handle(|handle| {
            let mut info = raw::FgpuBufferInfo::default();
            // SAFETY: info is valid writable memory.
            let code =
                unsafe { raw::fgpu_buffer_get_info(handle, self.id, self.generation, &mut info) };
            (code, info)
        })?;
        GpuBufferInfo::from_raw(info)
    }

    /// Copy bytes into this host-accessible buffer.
    pub fn write_host(&self, offset: u64, data: &[u8]) -> Result<(), GpuError> {
        self.ensure_active()?;
        if data.is_empty() {
            return Err(GpuError::InvalidArgument(
                "host write must be non-empty".to_string(),
            ));
        }
        self.inner.with_handle(|handle| {
            // SAFETY: data pointer/length are valid for the duration of the
            // call; native validates bounds and buffer state.
            let code = unsafe {
                raw::fgpu_buffer_write_host(
                    handle,
                    self.id,
                    self.generation,
                    offset,
                    data.as_ptr().cast(),
                    data.len() as u64,
                )
            };
            (code, ())
        })
    }

    /// Copy bytes out of this host-accessible buffer.
    pub fn read_host(&self, offset: u64, out: &mut [u8]) -> Result<(), GpuError> {
        self.ensure_active()?;
        if out.is_empty() {
            return Err(GpuError::InvalidArgument(
                "host read must be non-empty".to_string(),
            ));
        }
        self.inner.with_handle(|handle| {
            // SAFETY: out pointer/length are valid for the duration of the
            // call; native validates bounds and buffer state.
            let code = unsafe {
                raw::fgpu_buffer_read_host(
                    handle,
                    self.id,
                    self.generation,
                    offset,
                    out.as_mut_ptr().cast(),
                    out.len() as u64,
                )
            };
            (code, ())
        })
    }

    /// Acquire an explicit shared-read lease on this buffer.
    pub fn lease_read(&self) -> Result<GpuResourceLease, GpuError> {
        self.lease(GpuLeaseMode::SharedRead)
    }

    /// Acquire an explicit exclusive-write lease on this buffer.
    pub fn lease_write(&self) -> Result<GpuResourceLease, GpuError> {
        self.lease(GpuLeaseMode::ExclusiveWrite)
    }

    /// Internal native engine helper: retain the R12.0 runtime owner identity.
    pub(crate) fn runtime_owner(&self) -> Arc<RuntimeInner> {
        Arc::clone(&self.inner)
    }

    /// Internal native engine helper: compare a previously retained runtime
    /// owner identity with this buffer's runtime owner.
    pub(crate) fn belongs_to_runtime(&self, owner: &Arc<RuntimeInner>) -> bool {
        Arc::ptr_eq(&self.inner, owner)
    }

    /// Internal native engine helper: take a keepalive guard that blocks
    /// explicit runtime shutdown while an external resource retains native
    /// access to this allocation/view.
    pub(crate) fn runtime_streaming_keepalive(
        &self,
    ) -> Result<RuntimeStreamingKeepalive, GpuError> {
        self.ensure_active()?;
        let guard = self
            .inner
            .alive
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !*guard {
            return Err(GpuError::Shutdown);
        }
        if safety::process_restart_required() {
            return Err(GpuError::DeviceUnavailable(
                "process GPU safety state is quarantined; restart the process".to_string(),
            ));
        }
        self.inner
            .external_streaming_guards
            .fetch_add(1, Ordering::AcqRel);
        drop(guard);
        Ok(RuntimeStreamingKeepalive {
            inner: Arc::clone(&self.inner),
        })
    }

    /// Internal native engine helper: retrieve the non-owning CUDA device
    /// pointer and byte length for a device-local allocation or device view.
    /// This never escapes the safe Rust boundary.
    pub(crate) fn native_device_pointer(
        &self,
    ) -> Result<(*mut std::ffi::c_void, u64, u32), GpuError> {
        self.ensure_active()?;
        let (ptr, bytes, device, generation) = self.inner.with_handle(|handle| {
            let mut ptr = 0u64;
            let mut bytes = 0u64;
            let mut device = 0u32;
            // SAFETY: all outputs are valid writable memory; native validates
            // runtime/resource/generation and device-local placement.
            let code = unsafe {
                raw::fgpu_buffer_device_ptr(
                    handle,
                    self.id,
                    self.generation,
                    &mut ptr,
                    &mut bytes,
                    &mut device,
                )
            };
            (code, (ptr, bytes, device, self.generation))
        })?;
        if generation != self.generation {
            return Err(GpuError::StaleGeneration(
                "buffer generation changed".to_string(),
            ));
        }
        Ok((ptr as usize as *mut std::ffi::c_void, bytes, device))
    }

    fn lease(&self, mode: GpuLeaseMode) -> Result<GpuResourceLease, GpuError> {
        self.ensure_active()?;
        let lease_id = self.inner.with_handle(|handle| {
            let mut lease_id = 0u64;
            // SAFETY: out pointer is valid; generation validation happens
            // natively.
            let code = unsafe {
                raw::fgpu_lease_acquire(
                    handle,
                    self.id,
                    self.generation,
                    mode.to_raw(),
                    &mut lease_id,
                )
            };
            (code, lease_id)
        })?;
        Ok(GpuResourceLease {
            inner: Arc::clone(&self.inner),
            lease_id,
            resource_id: GpuResourceId(self.id),
            mode,
            active: true,
        })
    }

    /// Mint an external device region view over a device-local allocation.
    pub fn device_view(
        &self,
        offset: u64,
        bytes: u64,
        access: GpuMemoryAccess,
    ) -> Result<GpuBuffer, GpuError> {
        self.ensure_active()?;
        let (id, generation) = self.inner.with_handle(|handle| {
            let mut id = 0u64;
            let mut generation = 0u64;
            // SAFETY: output pointers are valid; native validates owner type,
            // bounds and access broadening.
            let code = unsafe {
                raw::fgpu_buffer_register_device_view(
                    handle,
                    self.id,
                    self.generation,
                    offset,
                    bytes,
                    access.to_raw(),
                    &mut id,
                    &mut generation,
                )
            };
            (code, (id, generation))
        })?;
        Ok(GpuBuffer::new(
            Arc::clone(&self.inner),
            id,
            generation,
            self.device,
        ))
    }

    /// Bind this buffer to a streaming resource category.
    pub fn bind_streaming(
        &self,
        kind: StreamingResourceKind,
    ) -> Result<GpuStreamingBinding, GpuError> {
        self.bind_resource(GpuResourceKind::from(kind))
    }

    /// Bind this buffer to an explicit resource category.
    pub fn bind_resource(&self, kind: GpuResourceKind) -> Result<GpuStreamingBinding, GpuError> {
        self.ensure_active()?;
        let (binding_id, generation) = self.inner.with_handle(|handle| {
            let mut binding_id = 0u64;
            let mut generation = 0u64;
            // SAFETY: output pointers are valid; native validates resource
            // liveness, category and device matching.
            let code = unsafe {
                raw::fgpu_binding_create(
                    handle,
                    self.id,
                    self.generation,
                    kind.to_raw(),
                    self.device.index(),
                    &mut binding_id,
                    &mut generation,
                )
            };
            (code, (binding_id, generation))
        })?;
        Ok(GpuStreamingBinding {
            inner: Arc::clone(&self.inner),
            binding_id,
            generation,
            resource_id: GpuResourceId(self.id),
            resource_generation: self.generation,
            kind,
            device: self.device,
            active: true,
        })
    }

    /// Bounded safety observation for this exact resource id/generation.
    pub fn safety(&self) -> Result<safety::GpuResourceSafetyObservation, GpuError> {
        self.ensure_active()?;
        let (code, info) = self.inner.with_observation_raw(|handle| {
            let mut info = raw::FgpuResourceSafetyInfo::default();
            // SAFETY: out pointer is valid writable memory.
            let code = unsafe {
                raw::fgpu_resource_safety_get(handle, self.id, self.generation, &mut info)
            };
            (code, info)
        })?;
        check_code(code)?;
        Ok(safety::GpuResourceSafetyObservation {
            contract_version: safety::GPU_SAFETY_CONTRACT_VERSION,
            resource_id: info.resource_id,
            resource_generation: info.generation,
            quarantined: info.quarantined != 0,
            fault_epoch: info.fault_epoch,
            failure: safety::failure_from_raw(&info.failure),
        })
    }

    /// Strictly release the buffer. Fails with [`GpuError::Busy`] if leases,
    /// bindings, views or operations are still active; the handle stays usable
    /// for retry. On success the handle becomes inert.
    pub fn release(&mut self) -> Result<(), GpuError> {
        self.ensure_active()?;
        if safety::process_restart_required() {
            return Err(GpuError::Busy(
                "buffer is quarantined by failed native work; process restart required".to_string(),
            ));
        }
        let result = self.inner.with_handle(|handle| {
            // SAFETY: handles and generation are checked natively.
            let code = unsafe { raw::fgpu_buffer_release(handle, self.id, self.generation) };
            (code, ())
        });
        match result {
            Ok(()) => {
                self.active = false;
                Ok(())
            }
            Err(GpuError::Shutdown) => {
                self.active = false;
                Err(GpuError::Shutdown)
            }
            Err(error) => Err(error),
        }
    }

    /// Request deferred release. The handle becomes inert immediately while
    /// native lifetime drains safely in the background.
    pub fn drop_deferred(&mut self) -> Result<(), GpuError> {
        if !self.active {
            return Ok(());
        }
        let result = self.native_deferred_release();
        self.active = false;
        result
    }
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let _ = self.native_deferred_release();
        }
    }
}

/// Guard for an externally owned host slice registered directly with the GPU
/// runtime. Dereferences to the underlying [`GpuBuffer`] and borrows the host
/// slice for its entire lifetime.
pub struct GpuExternalHostBuffer<'a> {
    buffer: GpuBuffer,
    _marker: PhantomData<&'a [u8]>,
}

impl<'a> GpuExternalHostBuffer<'a> {
    /// Underlying runtime buffer handle.
    pub fn buffer(&self) -> &GpuBuffer {
        &self.buffer
    }

    /// Mutable underlying runtime buffer handle.
    pub fn buffer_mut(&mut self) -> &mut GpuBuffer {
        &mut self.buffer
    }

    /// Strictly release the registration; fails Busy while leases or
    /// operations are active.
    pub fn release(&mut self) -> Result<(), GpuError> {
        self.buffer.release()
    }
}

impl Deref for GpuExternalHostBuffer<'_> {
    type Target = GpuBuffer;

    fn deref(&self) -> &Self::Target {
        &self.buffer
    }
}

impl DerefMut for GpuExternalHostBuffer<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.buffer
    }
}

impl fmt::Debug for GpuExternalHostBuffer<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GpuExternalHostBuffer")
            .field("buffer", &self.buffer)
            .finish()
    }
}

/// A runtime-minted stream handle. Dropping a user stream safely synchronizes
/// pending work and releases the native stream.
pub struct GpuStream {
    inner: Arc<RuntimeInner>,
    id: u64,
    device: GpuDeviceId,
    kind: GpuStreamKind,
    is_default: bool,
    active: bool,
}

impl fmt::Debug for GpuStream {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GpuStream")
            .field("id", &self.id)
            .field("device", &self.device)
            .field("kind", &self.kind)
            .field("is_default", &self.is_default)
            .field("active", &self.active)
            .finish()
    }
}

impl GpuStream {
    /// Runtime-minted stream identifier.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Device owning the stream.
    pub fn device(&self) -> GpuDeviceId {
        self.device
    }

    /// Stream category.
    pub fn kind(&self) -> GpuStreamKind {
        self.kind
    }

    /// Whether this is the device's default stream.
    pub fn is_default(&self) -> bool {
        self.is_default
    }

    fn ensure_active(&self) -> Result<(), GpuError> {
        if self.active {
            Ok(())
        } else {
            Err(GpuError::AlreadyReleased(
                "stream handle has been released".to_string(),
            ))
        }
    }

    /// Runtime stream snapshot.
    pub fn info(&self) -> Result<GpuStreamInfo, GpuError> {
        self.ensure_active()?;
        let info = self.inner.with_handle(|handle| {
            let mut info = raw::FgpuStreamInfo::default();
            // SAFETY: info is valid writable memory.
            let code = unsafe { raw::fgpu_stream_get_info(handle, self.id, &mut info) };
            (code, info)
        })?;
        GpuStreamInfo::from_raw(info)
    }

    /// Synchronize the stream, completing queued operations in order.
    pub fn synchronize(&self) -> Result<GpuSyncReport, GpuError> {
        self.ensure_active()?;
        let previous_epoch = self.inner.native_quarantine_epoch();
        let result = self.inner.with_handle(|handle| {
            let mut completed = 0u64;
            let mut wait_ns = 0u64;
            // SAFETY: both out pointers are valid for the call.
            let code = unsafe {
                raw::fgpu_stream_synchronize(handle, self.id, &mut completed, &mut wait_ns)
            };
            (code, (completed, wait_ns))
        });
        self.inner.note_quarantine_transition(previous_epoch);
        let (completed_operations, wait_ns) = match result {
            Ok(value) => value,
            Err(error) => {
                self.inner.note_uncertain_error(
                    &error,
                    safety::GpuFailureSource::StagingRuntime,
                    0,
                    1,
                );
                return Err(error);
            }
        };
        Ok(GpuSyncReport {
            completed_operations,
            wait_ns,
        })
    }

    /// Create an event on this stream's device and record it on this stream.
    pub fn record_event(&self) -> Result<GpuEvent, GpuError> {
        self.ensure_active()?;
        let previous_epoch = self.inner.native_quarantine_epoch();
        let event_id_result = self.inner.with_handle(|handle| {
            let mut event_id = 0u64;
            // SAFETY: out pointer is valid.
            let code =
                unsafe { raw::fgpu_event_create(handle, self.device.index(), &mut event_id) };
            (code, event_id)
        });
        self.inner.note_quarantine_transition(previous_epoch);
        let event_id = match event_id_result {
            Ok(event_id) => event_id,
            Err(error) => {
                self.inner.note_uncertain_error(
                    &error,
                    safety::GpuFailureSource::StagingRuntime,
                    0,
                    1,
                );
                return Err(error);
            }
        };
        let event = GpuEvent {
            inner: Arc::clone(&self.inner),
            id: event_id,
            device: self.device,
            active: true,
        };
        match event.record(self) {
            Ok(()) => Ok(event),
            Err(error) => {
                drop(event);
                Err(error)
            }
        }
    }

    /// Record a fence on this stream.
    pub fn record_fence(&self) -> Result<GpuResourceFence, GpuError> {
        Ok(GpuResourceFence {
            event: self.record_event()?,
        })
    }

    /// Strictly release a user stream. The default stream cannot be released
    /// explicitly (it lives with the runtime).
    pub fn release(&mut self) -> Result<(), GpuError> {
        self.ensure_active()?;
        if self.is_default {
            return Err(GpuError::InvalidState(
                "default stream cannot be released explicitly".to_string(),
            ));
        }
        let previous_epoch = self.inner.native_quarantine_epoch();
        let result = self.inner.with_handle(|handle| {
            // SAFETY: native release safely synchronizes pending stream work.
            let code = unsafe { raw::fgpu_stream_release(handle, self.id) };
            (code, ())
        });
        self.inner.note_quarantine_transition(previous_epoch);
        match result {
            Ok(()) => {
                self.active = false;
                Ok(())
            }
            Err(GpuError::Shutdown) => {
                self.active = false;
                Err(GpuError::Shutdown)
            }
            Err(error) => {
                self.inner.note_uncertain_error(
                    &error,
                    safety::GpuFailureSource::StagingRuntime,
                    0,
                    1,
                );
                Err(error)
            }
        }
    }
}

impl Drop for GpuStream {
    fn drop(&mut self) {
        if self.active && !self.is_default {
            self.active = false;
            let previous_epoch = self.inner.native_quarantine_epoch();
            let result = self.inner.with_handle(|handle| {
                // SAFETY: native release drains pending work before destroying.
                let code = unsafe { raw::fgpu_stream_release(handle, self.id) };
                (code, ())
            });
            self.inner.note_quarantine_transition(previous_epoch);
            if let Err(error) = result {
                self.inner.note_uncertain_error(
                    &error,
                    safety::GpuFailureSource::StagingRuntime,
                    0,
                    1,
                );
            }
        } else {
            self.active = false;
        }
    }
}

/// A runtime-minted CUDA-driver-agnostic event handle.
pub struct GpuEvent {
    inner: Arc<RuntimeInner>,
    id: u64,
    device: GpuDeviceId,
    active: bool,
}

impl fmt::Debug for GpuEvent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GpuEvent")
            .field("id", &self.id)
            .field("device", &self.device)
            .field("active", &self.active)
            .finish()
    }
}

impl GpuEvent {
    pub(crate) fn create_for_inner(
        inner: Arc<RuntimeInner>,
        device: GpuDeviceId,
    ) -> Result<Self, GpuError> {
        let previous_epoch = inner.native_quarantine_epoch();
        let event_id_result = inner.with_handle(|handle| {
            let mut event_id = 0u64;
            // SAFETY: out pointer is valid.
            let code = unsafe { raw::fgpu_event_create(handle, device.index(), &mut event_id) };
            (code, event_id)
        });
        inner.note_quarantine_transition(previous_epoch);
        let event_id = match event_id_result {
            Ok(event_id) => event_id,
            Err(error) => {
                inner.note_uncertain_error(&error, safety::GpuFailureSource::StagingRuntime, 0, 1);
                return Err(error);
            }
        };
        Ok(Self {
            inner,
            id: event_id,
            device,
            active: true,
        })
    }

    pub(crate) fn native_handle(&self) -> Result<u64, GpuError> {
        self.ensure_active()?;
        let handle = self.inner.with_handle(|handle| {
            let mut event_handle = 0u64;
            // SAFETY: out pointer is valid; native validates event state/device.
            let code = unsafe { raw::fgpu_event_handle(handle, self.id, &mut event_handle) };
            (code, event_handle)
        })?;
        Ok(handle)
    }

    pub(crate) fn belongs_to(&self, inner: &Arc<RuntimeInner>) -> bool {
        Arc::ptr_eq(&self.inner, inner)
    }

    pub(crate) fn runtime_owner(&self) -> Arc<RuntimeInner> {
        Arc::clone(&self.inner)
    }

    pub(crate) fn runtime_epoch(&self) -> u64 {
        self.inner.runtime_epoch()
    }

    /// Mark this event as recorded on an external CUDA stream (ggml backend
    /// stream or llama context stream) after the native record proc succeeded.
    pub(crate) fn mark_recorded_externally(&self) -> Result<(), GpuError> {
        self.ensure_active()?;
        let previous_epoch = self.inner.native_quarantine_epoch();
        let result = self.inner.with_handle(|handle| {
            // SAFETY: native validates event state and CUDA handle presence.
            let code = unsafe { raw::fgpu_event_mark_externally_recorded(handle, self.id) };
            (code, ())
        });
        self.inner.note_quarantine_transition(previous_epoch);
        self.inner
            .note_uncertain_result(result, safety::GpuFailureSource::StagingRuntime, 0, 1)
    }

    /// Runtime-minted event identifier.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Device owning the event.
    pub fn device(&self) -> GpuDeviceId {
        self.device
    }

    pub(crate) fn ensure_active(&self) -> Result<(), GpuError> {
        if self.active {
            Ok(())
        } else {
            Err(GpuError::AlreadyReleased(
                "event handle has been released".to_string(),
            ))
        }
    }

    /// Record this event on a stream belonging to the same runtime.
    pub fn record(&self, stream: &GpuStream) -> Result<(), GpuError> {
        self.ensure_active()?;
        if !Arc::ptr_eq(&self.inner, &stream.inner) {
            return Err(GpuError::InvalidArgument(
                "event and stream belong to different GPU runtimes".to_string(),
            ));
        }
        stream.ensure_active()?;
        let previous_epoch = self.inner.native_quarantine_epoch();
        let result = self.inner.with_handle(|handle| {
            // SAFETY: native validates device matching and stream liveness.
            let code = unsafe { raw::fgpu_event_record(handle, self.id, stream.id) };
            (code, ())
        });
        self.inner.note_quarantine_transition(previous_epoch);
        self.inner
            .note_uncertain_result(result, safety::GpuFailureSource::StagingRuntime, 0, 1)
    }

    /// Make `stream` wait for this event to complete.
    pub fn wait_on_stream(&self, stream: &GpuStream) -> Result<(), GpuError> {
        self.ensure_active()?;
        if !Arc::ptr_eq(&self.inner, &stream.inner) {
            return Err(GpuError::InvalidArgument(
                "event and stream belong to different GPU runtimes".to_string(),
            ));
        }
        stream.ensure_active()?;
        let previous_epoch = self.inner.native_quarantine_epoch();
        let result = self.inner.with_handle(|handle| {
            // SAFETY: native validates recorded state and device matching.
            let code = unsafe { raw::fgpu_event_stream_wait(handle, self.id, stream.id) };
            (code, ())
        });
        self.inner.note_quarantine_transition(previous_epoch);
        self.inner
            .note_uncertain_result(result, safety::GpuFailureSource::StagingRuntime, 0, 1)
    }

    /// Poll event completion without blocking.
    pub fn query(&self) -> Result<GpuEventState, GpuError> {
        self.ensure_active()?;
        let previous_epoch = self.inner.native_quarantine_epoch();
        let result = self.inner.with_handle_raw(|handle| {
            let mut state = 0u32;
            // SAFETY: out pointer is valid.
            let code = unsafe { raw::fgpu_event_query(handle, self.id, &mut state) };
            (code, state)
        });
        self.inner.note_quarantine_transition(previous_epoch);
        let (code, state) = match result {
            Ok(value) => value,
            Err(error) => {
                self.inner.note_uncertain_error(
                    &error,
                    safety::GpuFailureSource::StagingRuntime,
                    0,
                    1,
                );
                return Err(error);
            }
        };
        if code != raw::FGPU_OK {
            let error = error_from_code(code);
            self.inner
                .note_uncertain_error(&error, safety::GpuFailureSource::StagingRuntime, 0, 1);
            return Err(error);
        }
        GpuEventState::from_raw(state)
    }

    /// Block until this event completes. Returns time waited in nanoseconds.
    pub fn synchronize(&self) -> Result<u64, GpuError> {
        self.ensure_active()?;
        let previous_epoch = self.inner.native_quarantine_epoch();
        let result = self.inner.with_handle(|handle| {
            let mut wait_ns = 0u64;
            // SAFETY: out pointer is valid.
            let code = unsafe { raw::fgpu_event_synchronize(handle, self.id, &mut wait_ns) };
            (code, wait_ns)
        });
        self.inner.note_quarantine_transition(previous_epoch);
        match result {
            Ok(wait_ns) => Ok(wait_ns),
            Err(error) => {
                self.inner.note_uncertain_error(
                    &error,
                    safety::GpuFailureSource::StagingRuntime,
                    0,
                    1,
                );
                Err(error)
            }
        }
    }

    /// Poll until this event completes or `timeout` elapses. Returns
    /// `GpuError::NotReady` on timeout while leaving the event pending.
    pub fn wait_timeout(&self, timeout: Duration) -> Result<(), GpuError> {
        self.ensure_active()?;
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            return Err(GpuError::InvalidArgument(
                "event wait timeout is too large".to_string(),
            ));
        };
        loop {
            match self.query()? {
                GpuEventState::Complete => return Ok(()),
                GpuEventState::NeverRecorded => {
                    return Err(GpuError::InvalidState(
                        "event has not been recorded".to_string(),
                    ))
                }
                GpuEventState::Pending => {}
            }
            if Instant::now() >= deadline {
                return Err(GpuError::NotReady("event wait timed out".to_string()));
            }
            std::thread::sleep(Duration::from_micros(50));
        }
    }

    /// Measured elapsed milliseconds between this (earlier) event and `end`.
    pub fn elapsed_ms(&self, end: &GpuEvent) -> Result<f64, GpuError> {
        self.ensure_active()?;
        if !Arc::ptr_eq(&self.inner, &end.inner) {
            return Err(GpuError::InvalidArgument(
                "events belong to different GPU runtimes".to_string(),
            ));
        }
        end.ensure_active()?;
        let previous_epoch = self.inner.native_quarantine_epoch();
        let result = self.inner.with_handle(|handle| {
            let mut ms = 0.0f64;
            // SAFETY: out pointer is valid; native validates completion.
            let code = unsafe { raw::fgpu_event_elapsed_ms(handle, self.id, end.id, &mut ms) };
            (code, ms)
        });
        self.inner.note_quarantine_transition(previous_epoch);
        self.inner
            .note_uncertain_result(result, safety::GpuFailureSource::StagingRuntime, 0, 2)
    }

    /// Runtime event snapshot.
    pub fn info(&self) -> Result<GpuEventInfo, GpuError> {
        self.ensure_active()?;
        let previous_epoch = self.inner.native_quarantine_epoch();
        let result = self.inner.with_handle(|handle| {
            let mut info = raw::FgpuEventInfo::default();
            // SAFETY: info is valid writable memory.
            let code = unsafe { raw::fgpu_event_get_info(handle, self.id, &mut info) };
            (code, info)
        });
        self.inner.note_quarantine_transition(previous_epoch);
        let info = match result {
            Ok(info) => info,
            Err(error) => {
                self.inner.note_uncertain_error(
                    &error,
                    safety::GpuFailureSource::StagingRuntime,
                    0,
                    1,
                );
                return Err(error);
            }
        };
        Ok(GpuEventInfo::from_raw(info))
    }

    /// Strictly destroy this event. A recorded event is synchronized first if
    /// needed by the native layer.
    pub fn destroy(&mut self) -> Result<(), GpuError> {
        self.ensure_active()?;
        let previous_epoch = self.inner.native_quarantine_epoch();
        let result = self.inner.with_handle(|handle| {
            // SAFETY: native destroy handles recorded state safely.
            let code = unsafe { raw::fgpu_event_destroy(handle, self.id) };
            (code, ())
        });
        self.inner.note_quarantine_transition(previous_epoch);
        match result {
            Ok(()) => {
                self.active = false;
                Ok(())
            }
            Err(GpuError::Shutdown) => {
                self.active = false;
                Err(GpuError::Shutdown)
            }
            Err(error) => {
                self.inner.note_uncertain_error(
                    &error,
                    safety::GpuFailureSource::StagingRuntime,
                    0,
                    1,
                );
                Err(error)
            }
        }
    }
}

impl Drop for GpuEvent {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let previous_epoch = self.inner.native_quarantine_epoch();
            let result = self.inner.with_handle(|handle| {
                // SAFETY: native event destroy synchronizes if needed.
                let code = unsafe { raw::fgpu_event_destroy(handle, self.id) };
                (code, ())
            });
            self.inner.note_quarantine_transition(previous_epoch);
            if let Err(error) = result {
                self.inner.note_uncertain_error(
                    &error,
                    safety::GpuFailureSource::StagingRuntime,
                    0,
                    1,
                );
            }
        }
    }
}

/// Recorded event used as a resource-order fence.
pub struct GpuResourceFence {
    event: GpuEvent,
}

impl fmt::Debug for GpuResourceFence {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GpuResourceFence")
            .field("event", &self.event)
            .finish()
    }
}

impl GpuResourceFence {
    pub(crate) fn from_event(event: GpuEvent) -> Self {
        Self { event }
    }

    pub(crate) fn event(&self) -> &GpuEvent {
        &self.event
    }

    /// Event identifier backing this fence.
    pub fn event_id(&self) -> u64 {
        self.event.id()
    }

    /// Device owning this fence.
    pub fn device(&self) -> GpuDeviceId {
        self.event.device()
    }

    /// Make another stream wait for this fence.
    pub fn wait_on_stream(&self, stream: &GpuStream) -> Result<(), GpuError> {
        self.event.wait_on_stream(stream)
    }

    /// Poll fence completion without blocking.
    pub fn query(&self) -> Result<GpuEventState, GpuError> {
        self.event.query()
    }

    /// Block until the fence completes; returns wait time in nanoseconds.
    pub fn wait(&self) -> Result<u64, GpuError> {
        self.event.synchronize()
    }

    /// Poll until the fence completes or `timeout` elapses.
    pub fn wait_timeout(&self, timeout: Duration) -> Result<(), GpuError> {
        self.event.wait_timeout(timeout)
    }

    /// Measured elapsed milliseconds between an earlier fence and this fence.
    pub fn elapsed_ms_since(&self, earlier: &GpuResourceFence) -> Result<f64, GpuError> {
        earlier.event.elapsed_ms(&self.event)
    }

    /// Runtime event snapshot backing this fence.
    pub fn info(&self) -> Result<GpuEventInfo, GpuError> {
        self.event.info()
    }
}

/// A submitted transfer operation handle.
pub struct GpuTransfer {
    inner: Arc<RuntimeInner>,
    operation_id: u64,
    device: GpuDeviceId,
    initial_report: GpuTransferReport,
}

impl fmt::Debug for GpuTransfer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GpuTransfer")
            .field("operation_id", &self.operation_id)
            .field("initial_report", &self.initial_report)
            .finish()
    }
}

impl GpuTransfer {
    /// Runtime-minted operation identifier.
    pub fn operation_id(&self) -> u64 {
        self.operation_id
    }

    /// Report captured when the transfer was submitted.
    pub fn initial_report(&self) -> &GpuTransferReport {
        &self.initial_report
    }

    /// Direction of the submitted transfer.
    pub fn direction(&self) -> GpuTransferDirection {
        self.initial_report.direction
    }

    /// Bounded safety observation for this transfer operation.
    pub fn safety(&self) -> Result<safety::GpuOperationObservation, GpuError> {
        let (code, info) = self.inner.with_observation_raw(|handle| {
            let mut info = raw::FgpuOperationSafetyInfo::default();
            // SAFETY: out pointer is valid writable memory.
            let code =
                unsafe { raw::fgpu_operation_safety_get(handle, self.operation_id, &mut info) };
            (code, info)
        })?;
        check_code(code)?;
        let failure = safety::failure_from_raw(&info.failure);
        let state = match info.state {
            0 => safety::GpuOperationSafetyState::InFlight,
            1 => safety::GpuOperationSafetyState::Completed,
            _ => safety::GpuOperationSafetyState::FailedRetained,
        };
        Ok(safety::GpuOperationObservation {
            contract_version: safety::GPU_SAFETY_CONTRACT_VERSION,
            state,
            failure,
            affected_resources: 2,
            retained_operation_leases: 0,
            retained_read_leases: 0,
            retained_write_leases: 0,
            retained_tensors: 0,
            retained_transfer_operations: 1,
            recovery: if matches!(state, safety::GpuOperationSafetyState::FailedRetained) {
                safety::GpuRecoveryRequirement::ProcessRestart
            } else {
                safety::GpuRecoveryRequirement::None
            },
        })
    }

    /// Non-blocking query. Returns `None` while the transfer is still pending.
    pub fn query(&self) -> Result<Option<GpuTransferReport>, GpuError> {
        let previous_epoch = self.inner.native_quarantine_epoch();
        let result = self.inner.with_handle_raw(|handle| {
            let mut report = raw::FgpuTransferReport::default();
            // SAFETY: report is valid writable memory.
            let code = unsafe { raw::fgpu_transfer_query(handle, self.operation_id, &mut report) };
            (code, report)
        });
        self.inner.note_quarantine_transition(previous_epoch);
        let (code, report) = match result {
            Ok(value) => value,
            Err(error) => {
                self.inner.note_uncertain_error(
                    &error,
                    safety::GpuFailureSource::StagingRuntime,
                    1,
                    2,
                );
                return Err(error);
            }
        };
        if code == raw::FGPU_PENDING {
            return Ok(None);
        }
        if code != raw::FGPU_OK {
            let error = error_from_code(code);
            self.inner
                .note_uncertain_error(&error, safety::GpuFailureSource::StagingRuntime, 1, 2);
            return Err(error);
        }
        let _ = self.device;
        Ok(Some(GpuTransferReport::from_raw(report)?))
    }

    /// Block until the transfer completes and return its report.
    pub fn wait(&self) -> Result<GpuTransferReport, GpuError> {
        let previous_epoch = self.inner.native_quarantine_epoch();
        let result = self.inner.with_handle(|handle| {
            let mut report = raw::FgpuTransferReport::default();
            // SAFETY: report is valid writable memory; native waits for the
            // operation and fills truthful timing fields.
            let code = unsafe { raw::fgpu_transfer_wait(handle, self.operation_id, &mut report) };
            (code, report)
        });
        self.inner.note_quarantine_transition(previous_epoch);
        match result {
            Ok(report) => GpuTransferReport::from_raw(report),
            Err(error) => {
                self.inner.note_uncertain_error(
                    &error,
                    safety::GpuFailureSource::StagingRuntime,
                    1,
                    2,
                );
                Err(error)
            }
        }
    }

    /// Poll until the transfer completes or `timeout` elapses. Returns
    /// `GpuError::NotReady` on timeout while leaving the operation pending.
    pub fn wait_timeout(&self, timeout: Duration) -> Result<GpuTransferReport, GpuError> {
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            return Err(GpuError::InvalidArgument(
                "transfer wait timeout is too large".to_string(),
            ));
        };
        loop {
            if let Some(report) = self.query()? {
                return Ok(report);
            }
            if Instant::now() >= deadline {
                return Err(GpuError::NotReady("transfer wait timed out".to_string()));
            }
            std::thread::sleep(Duration::from_micros(50));
        }
    }

    /// Request cancellation and return the explicit cancellation outcome.
    ///
    /// Completion/failure is polled first so an operation that already
    /// completed is reported as `CompletedBeforeCancellation` rather than
    /// non-interruptible. Pending CUDA transfers cannot be interrupted and
    /// remain pending/retained; repeated requests return the same outcome.
    pub fn request_cancel(&mut self) -> Result<GpuCancellationOutcome, GpuError> {
        match self.cancel() {
            Ok(_) => Ok(GpuCancellationOutcome::CompletedBeforeCancellation),
            Err(GpuError::CancellationUnsupported(_)) => {
                Ok(GpuCancellationOutcome::CancellationRequestedNotInterruptible)
            }
            Err(error) => match self.safety() {
                Ok(observation)
                    if observation.state == safety::GpuOperationSafetyState::FailedRetained =>
                {
                    Ok(GpuCancellationOutcome::FailedRetained)
                }
                _ => Err(error),
            },
        }
    }

    /// Abandon caller waiting/ownership without claiming cancellation.
    ///
    /// If completion/failure is already observable, returns the corresponding
    /// terminal outcome and releases this handle. If still pending, transfers
    /// handle ownership to a provider-owned background observer and returns
    /// immediately with `AbandonedPendingCompletion`; native endpoint
    /// references and memory remain retained until completion/failure is
    /// proven, and a fail-closed quarantine is retained on failure.
    pub fn abandon(self) -> Result<GpuCancellationOutcome, GpuError> {
        match self.query() {
            Ok(Some(_)) => Ok(GpuCancellationOutcome::CompletedBeforeCancellation),
            Ok(None) => {
                let worker = std::thread::Builder::new()
                    .name("forge-transfer-abandon".to_string())
                    .spawn(move || loop {
                        match self.query() {
                            Ok(None) => std::thread::sleep(Duration::from_micros(100)),
                            _ => break,
                        }
                    });
                match worker {
                    Ok(_) => Ok(GpuCancellationOutcome::AbandonedPendingCompletion),
                    Err(error) => Err(GpuError::Internal(format!(
                        "failed to spawn transfer abandonment worker: {error}"
                    ))),
                }
            }
            Err(error) => match self.safety() {
                Ok(observation)
                    if observation.state == safety::GpuOperationSafetyState::FailedRetained =>
                {
                    Ok(GpuCancellationOutcome::FailedRetained)
                }
                _ => Err(error),
            },
        }
    }

    /// Request cancellation. In-flight cancellation is explicitly unsupported
    /// and leaves the operation unchanged; completed operations return their
    /// report.
    pub fn cancel(&self) -> Result<GpuTransferReport, GpuError> {
        let previous_epoch = self.inner.native_quarantine_epoch();
        let result = self.inner.with_handle(|handle| {
            let mut report = raw::FgpuTransferReport::default();
            // SAFETY: report is valid writable memory.
            let code = unsafe { raw::fgpu_transfer_cancel(handle, self.operation_id, &mut report) };
            (code, report)
        });
        self.inner.note_quarantine_transition(previous_epoch);
        match result {
            Ok(report) => GpuTransferReport::from_raw(report),
            Err(error) => {
                self.inner.note_uncertain_error(
                    &error,
                    safety::GpuFailureSource::StagingRuntime,
                    1,
                    2,
                );
                Err(error)
            }
        }
    }
}

impl Drop for GpuTransfer {
    fn drop(&mut self) {
        let _ = self.inner.with_handle(|handle| {
            // SAFETY: native validates the operation id; terminal operations
            // are pruned while pending/failed records stay tracked as needed.
            let code = unsafe { raw::fgpu_transfer_release(handle, self.operation_id) };
            (code, ())
        });
    }
}

/// Runtime resource lease. Dropping the lease releases it safely.
pub struct GpuResourceLease {
    inner: Arc<RuntimeInner>,
    lease_id: u64,
    resource_id: GpuResourceId,
    mode: GpuLeaseMode,
    active: bool,
}

impl fmt::Debug for GpuResourceLease {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GpuResourceLease")
            .field("lease_id", &self.lease_id)
            .field("resource_id", &self.resource_id)
            .field("mode", &self.mode)
            .field("active", &self.active)
            .finish()
    }
}

impl GpuResourceLease {
    /// Runtime-minted lease identifier.
    pub fn id(&self) -> u64 {
        self.lease_id
    }

    /// Resource protected by this lease.
    pub fn resource_id(&self) -> GpuResourceId {
        self.resource_id
    }

    /// Lease mode.
    pub fn mode(&self) -> GpuLeaseMode {
        self.mode
    }

    /// Strictly release the lease; the handle becomes inert on success.
    pub fn release(&mut self) -> Result<(), GpuError> {
        if !self.active {
            return Err(GpuError::AlreadyReleased(
                "lease has already been released".to_string(),
            ));
        }
        let result = self.inner.with_handle(|handle| {
            // SAFETY: native lease release validates the minted lease id.
            let code = unsafe { raw::fgpu_lease_release(handle, self.lease_id) };
            (code, ())
        });
        match result {
            Ok(()) => {
                self.active = false;
                Ok(())
            }
            Err(GpuError::Shutdown) => {
                self.active = false;
                Err(GpuError::Shutdown)
            }
            Err(error) => Err(error),
        }
    }
}

impl Drop for GpuResourceLease {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let _ = self.inner.with_handle(|handle| {
                // SAFETY: releasing a minted lease is safe; shutdown skips.
                let code = unsafe { raw::fgpu_lease_release(handle, self.lease_id) };
                (code, ())
            });
        }
    }
}

/// Streaming binding over a runtime buffer using the shared lease and
/// observation infrastructure.
pub struct GpuStreamingBinding {
    inner: Arc<RuntimeInner>,
    binding_id: u64,
    generation: u64,
    resource_id: GpuResourceId,
    resource_generation: u64,
    kind: GpuResourceKind,
    device: GpuDeviceId,
    active: bool,
}

impl fmt::Debug for GpuStreamingBinding {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GpuStreamingBinding")
            .field("binding_id", &self.binding_id)
            .field("generation", &self.generation)
            .field("resource_id", &self.resource_id)
            .field("kind", &self.kind)
            .field("device", &self.device)
            .field("active", &self.active)
            .finish()
    }
}

impl GpuStreamingBinding {
    fn ensure_active(&self) -> Result<(), GpuError> {
        if self.active {
            Ok(())
        } else {
            Err(GpuError::AlreadyReleased(
                "streaming binding has been released".to_string(),
            ))
        }
    }

    /// Runtime-minted binding identifier.
    pub fn id(&self) -> u64 {
        self.binding_id
    }

    /// Binding generation minted at creation.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Bound resource identifier.
    pub fn resource_id(&self) -> GpuResourceId {
        self.resource_id
    }

    /// Bound resource generation.
    pub fn resource_generation(&self) -> u64 {
        self.resource_generation
    }

    /// Bound resource category.
    pub fn kind(&self) -> GpuResourceKind {
        self.kind
    }

    /// Device owning the bound resource.
    pub fn device(&self) -> GpuDeviceId {
        self.device
    }

    /// Acquire a shared-read lease through this binding.
    pub fn lease_read(&self) -> Result<GpuResourceLease, GpuError> {
        self.lease(GpuLeaseMode::SharedRead)
    }

    /// Acquire an exclusive-write lease through this binding.
    pub fn lease_write(&self) -> Result<GpuResourceLease, GpuError> {
        self.lease(GpuLeaseMode::ExclusiveWrite)
    }

    fn lease(&self, mode: GpuLeaseMode) -> Result<GpuResourceLease, GpuError> {
        self.ensure_active()?;
        let lease_id = self.inner.with_handle(|handle| {
            let mut lease_id = 0u64;
            // SAFETY: out pointer is valid; native validates binding
            // generation and resource availability.
            let code = unsafe {
                raw::fgpu_binding_lease_acquire(
                    handle,
                    self.binding_id,
                    self.generation,
                    mode.to_raw(),
                    &mut lease_id,
                )
            };
            (code, lease_id)
        })?;
        Ok(GpuResourceLease {
            inner: Arc::clone(&self.inner),
            lease_id,
            resource_id: self.resource_id,
            mode,
            active: true,
        })
    }

    /// Snapshot of native binding bookkeeping.
    pub fn info(&self) -> Result<GpuBindingInfo, GpuError> {
        self.ensure_active()?;
        let info = self.inner.with_handle(|handle| {
            let mut info = raw::FgpuBindingInfo::default();
            // SAFETY: info is valid writable memory.
            let code = unsafe {
                raw::fgpu_binding_get_info(handle, self.binding_id, self.generation, &mut info)
            };
            (code, info)
        })?;
        GpuBindingInfo::from_raw(info)
    }

    /// Strictly release the binding; fails Busy while binding leases exist.
    pub fn release(&mut self) -> Result<(), GpuError> {
        self.ensure_active()?;
        let result = self.inner.with_handle(|handle| {
            // SAFETY: native release validates generation and lease activity.
            let code =
                unsafe { raw::fgpu_binding_release(handle, self.binding_id, self.generation) };
            (code, ())
        });
        match result {
            Ok(()) => {
                self.active = false;
                Ok(())
            }
            Err(GpuError::Shutdown) => {
                self.active = false;
                Err(GpuError::Shutdown)
            }
            Err(error) => Err(error),
        }
    }

    /// Request deferred binding release; active leases drain first.
    pub fn drop_deferred(&mut self) -> Result<(), GpuError> {
        if !self.active {
            return Ok(());
        }
        let result = self.inner.with_handle(|handle| {
            // SAFETY: native deferred drop validates generation.
            let code = unsafe { raw::fgpu_binding_drop(handle, self.binding_id, self.generation) };
            (code, ())
        });
        self.active = false;
        result
    }
}

impl Drop for GpuStreamingBinding {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let _ = self.inner.with_handle(|handle| {
                // SAFETY: deferred drop is safe with active leases.
                let code =
                    unsafe { raw::fgpu_binding_drop(handle, self.binding_id, self.generation) };
                (code, ())
            });
        }
    }
}

/// Endpoint of a transfer request. Only runtime-minted buffer handles are
/// accepted, preventing raw-pointer or cross-runtime resource injection.
#[derive(Clone, Copy)]
pub enum GpuTransferEndpoint<'a> {
    Buffer { buffer: &'a GpuBuffer, offset: u64 },
}

impl<'a> GpuTransferEndpoint<'a> {
    /// Buffer endpoint at a byte offset.
    pub const fn buffer(buffer: &'a GpuBuffer, offset: u64) -> Self {
        Self::Buffer { buffer, offset }
    }
}

impl fmt::Debug for GpuTransferEndpoint<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Buffer { buffer, offset } => formatter
                .debug_struct("GpuTransferEndpoint")
                .field("buffer", buffer)
                .field("offset", offset)
                .finish(),
        }
    }
}

/// Description of one buffer-to-buffer transfer.
#[derive(Clone, Copy, Debug)]
pub struct GpuTransferRequest<'a> {
    pub source: GpuTransferEndpoint<'a>,
    pub destination: GpuTransferEndpoint<'a>,
    pub byte_length: u64,
}

impl<'a> GpuTransferRequest<'a> {
    /// Construct a transfer request from explicit endpoints.
    pub const fn new(
        source: GpuTransferEndpoint<'a>,
        destination: GpuTransferEndpoint<'a>,
        byte_length: u64,
    ) -> Self {
        Self {
            source,
            destination,
            byte_length,
        }
    }

    /// Construct a request between two buffers using byte offsets.
    pub const fn between(
        source: &'a GpuBuffer,
        source_offset: u64,
        destination: &'a GpuBuffer,
        destination_offset: u64,
        byte_length: u64,
    ) -> Self {
        Self {
            source: GpuTransferEndpoint::buffer(source, source_offset),
            destination: GpuTransferEndpoint::buffer(destination, destination_offset),
            byte_length,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_keepalive_rejects_shutdown_runtime() {
        let runtime = GpuRuntime::new().expect("GPU runtime");
        let cpu = runtime
            .devices()
            .expect("devices")
            .into_iter()
            .find(|device| device.backend == GpuBackend::Cpu)
            .expect("CPU device")
            .id;
        let buffer = runtime
            .allocate(
                cpu,
                GpuMemoryPlacement::HostPageable,
                16,
                16,
                GpuMemoryAccess::ReadWrite,
            )
            .expect("CPU host buffer");
        runtime.shutdown().expect("runtime shutdown");
        assert!(matches!(
            buffer.runtime_streaming_keepalive(),
            Err(GpuError::Shutdown)
        ));
    }
}
