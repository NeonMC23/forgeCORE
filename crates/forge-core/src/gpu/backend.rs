//! R12.1 ggml/CUDA backend integration.
//!
//! This module connects the provider-neutral R12.0 GPU runtime to the actual
//! ggml/llama.cpp backend registry without inventing shared handles. It maps
//! R12.0 CUDA devices to `ggml` CUDA devices by device identity (PCI bus id,
//! with an explicit ordinal/name fallback only when the backend reports no
//! PCI id), exposes the ownership/import capabilities of the pinned backend,
//! and opens an owned ggml backend session for a mapped device.
//!
//! Important pinned-backend limitation: the ggml CUDA device interface sets
//! `buffer_from_host_ptr = false` and has no API to import/wrap an external
//! CUDA device pointer or to adopt an external stream/event. The integration
//! therefore reports those cross-runtime capabilities as `false` instead of
//! pretending that R12.0 allocations are consumable by ggml CUDA kernels.
//! Both sides own their buffers and streams independently; host/device copies
//! through each owner's API are required until a future native patch adds an
//! explicit import contract.

use std::cell::RefCell;
use std::ffi::{c_void, CString};
use std::mem::ManuallyDrop;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use forge_staging::gpu_driver as raw;

use crate::backend::Backend;
use crate::device::{self, DeviceInfo, DeviceType};
use crate::dtype::DType;
use crate::gpu::safety::{
    self, GpuFailure, GpuFailureCounters, GpuFailureSource, GpuGgmlSessionSafetyObservation,
    GpuScopeHealth,
};
use crate::gpu::{
    GpuBackend, GpuBuffer, GpuDeviceId, GpuError, GpuEvent, GpuResourceFence, GpuRuntime,
    RuntimeInner,
};
use crate::tensor::Tensor;

/// Device identity rule used to pair a R12.0 device with a ggml registry device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuGgmlIdentityMatch {
    /// Both sides reported the same normalized PCI bus id.
    PciBusId,
    /// The backend exposed no PCI id and matched by `CUDA<ordinal>` name.
    OrdinalNameFallback,
    /// The virtual CPU host device matched the ggml CPU registry device.
    CpuHost,
}

/// ggml device capability bits copied from the native device properties.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GpuGgmlBackendCaps {
    pub async_compute: bool,
    pub host_buffer: bool,
    pub buffer_from_host_ptr: bool,
    pub events: bool,
    pub mmap_support: bool,
}

/// Context/ownership model between R12.0 driver resources and ggml resources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuGgmlContextModel {
    /// CUDA Driver API and CUDA Runtime API address the same per-device primary
    /// context, while each runtime independently owns its streams, events,
    /// buffers and completion state. No handle or buffer is shared implicitly.
    CudaPrimaryContextPerDevice,
    /// Host-only CPU device has no CUDA context; both runtimes use process host
    /// memory with independently owned allocations.
    CpuHostMemory,
}

/// Explicit resource-interoperability facts of the current integration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuGgmlResourceContract {
    /// R12.0 owns its device buffers through driver API allocations.
    pub forgecore_owned_device_buffers: bool,
    /// ggml CUDA owns its device buffers through its backend allocator.
    pub ggml_owned_device_buffers: bool,
    /// R12.0 can register an external host slice without copying.
    pub forgecore_external_host_registration: bool,
    /// The ggml CUDA device exposes a dedicated host buffer type.
    pub ggml_host_buffer_type_available: bool,
    /// Whether the original R12.1 path could hand an R12.0 device allocation
    /// directly to ggml without an explicit wrapper. Kept `false` for the
    /// generic path; R12.2 adds the explicit non-owning wrapper below.
    pub external_device_pointer_import: bool,
    /// Whether the native CUDA backend exposes the R12.2 non-owning
    /// `ggml_backend_cuda_buffer_from_device_ptr` registration proc (no copy).
    pub explicit_non_owning_device_buffer_wrap: bool,
    /// Whether an external host pointer can be wrapped by ggml's CUDA backend.
    pub external_host_pointer_import: bool,
    /// Whether R12.0 and ggml share a stream object.
    pub shared_stream: bool,
    /// Whether R12.0 events/fences and ggml events are interchangeable.
    pub shared_event_or_fence: bool,
    /// Whether the native CUDA backend exposes explicit event record/wait
    /// procs so R12.0 events can order the ggml compute stream (R13 patch
    /// 0012). Streams remain independent; ordering is explicit, not shared.
    pub explicit_cuda_event_interop: bool,
    /// Whether a buffer allocated by one owner is usable by the other without
    /// an explicit copy through owner APIs.
    pub cross_runtime_buffer_sharing: bool,
    /// Whether data movement between owner domains requires an explicit copy.
    pub copy_between_owners_required: bool,
}

impl GpuGgmlResourceContract {
    fn for_devices(ggml_devices: &[GgmlDeviceView]) -> Self {
        let cuda_host_buffer = ggml_devices
            .iter()
            .filter(|device| is_cuda_backend(device) && is_gpu_type(device.info.device_type))
            .any(|device| device.info.caps.host_buffer);
        let cuda_gpu_present = ggml_devices
            .iter()
            .any(|device| is_cuda_backend(device) && is_gpu_type(device.info.device_type));
        let cuda_host_pointer_import = ggml_devices
            .iter()
            .filter(|device| is_cuda_backend(device) && is_gpu_type(device.info.device_type))
            .any(|device| device.info.caps.buffer_from_host_ptr);
        Self {
            forgecore_owned_device_buffers: true,
            ggml_owned_device_buffers: true,
            forgecore_external_host_registration: true,
            ggml_host_buffer_type_available: cuda_host_buffer,
            // The base pinned ggml CUDA device interface still reports
            // `buffer_from_host_ptr = false`; R12.2's patch 0009 adds an
            // explicit non-owning device-buffer wrap proc (not implicit
            // host-pointer/stream/event adoption).
            external_device_pointer_import: false,
            explicit_non_owning_device_buffer_wrap: cuda_gpu_present,
            external_host_pointer_import: cuda_host_pointer_import,
            shared_stream: false,
            shared_event_or_fence: false,
            explicit_cuda_event_interop: cuda_gpu_present,
            cross_runtime_buffer_sharing: false,
            copy_between_owners_required: true,
        }
    }
}

/// Mapped R12.0 device and ggml registry device identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuGgmlDeviceMapping {
    /// R12.0 runtime-minted device id.
    pub gpu_device: GpuDeviceId,
    /// R12.0 backend label.
    pub backend: GpuBackend,
    /// R12.0 device ordinal within its backend.
    pub gpu_ordinal: u32,
    /// R12.0 device UUID text (empty for the CPU host device).
    pub gpu_uuid: String,
    /// Canonical lower-case PCI bus id when available (`0000:01:00.0`).
    pub pci_bus_id: Option<String>,
    /// Index in the ggml registry.
    pub ggml_device_index: usize,
    /// ggml registration name (`"CPU"`, `"CUDA"`, ...).
    pub ggml_backend_name: String,
    /// ggml device name (`"CUDA0"`, `"CPU"`, ...).
    pub ggml_device_name: String,
    /// ggml device description.
    pub ggml_description: String,
    /// ggml-reported device id (PCI bus id for CUDA when available).
    pub ggml_device_id: Option<String>,
    /// ggml device type.
    pub ggml_device_type: DeviceType,
    /// ggml-reported free memory in bytes at observation time.
    pub ggml_memory_free: u64,
    /// ggml-reported total memory in bytes.
    pub ggml_memory_total: u64,
    /// ggml native capability flags.
    pub caps: GpuGgmlBackendCaps,
    /// Identity rule that paired the two devices.
    pub matched_by: GpuGgmlIdentityMatch,
    /// Context/ownership model for this mapped device pair.
    pub context_model: GpuGgmlContextModel,
}

/// Result of trying to map one R12.0 device to the ggml registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuGgmlDeviceMappingState {
    Mapped(GpuGgmlDeviceMapping),
    Unmapped {
        gpu_device: GpuDeviceId,
        backend: GpuBackend,
        ordinal: u32,
        runtime_name: String,
        pci_bus_id: Option<String>,
        reason: String,
    },
}

impl GpuGgmlDeviceMappingState {
    pub fn gpu_device(&self) -> GpuDeviceId {
        match self {
            Self::Mapped(mapping) => mapping.gpu_device,
            Self::Unmapped {
                gpu_device,
                backend: _,
                ordinal: _,
                runtime_name: _,
                pci_bus_id: _,
                reason: _,
            } => *gpu_device,
        }
    }

    pub fn mapping(&self) -> Option<&GpuGgmlDeviceMapping> {
        match self {
            Self::Mapped(mapping) => Some(mapping),
            Self::Unmapped { .. } => None,
        }
    }
}

/// Overall state of R12.0 / ggml CUDA backend integration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuGgmlIntegrationStatus {
    /// At least one R12.0 CUDA device maps to a ggml CUDA device.
    NativeCudaAvailable { mapped_devices: usize },
    /// R12.0 sees CUDA driver hardware, but the loaded ggml registry exposes no
    /// CUDA GPU device (CPU-only native build or CUDA backend not loaded).
    DriverRuntimeOnly { reason: String },
    /// R12.0 sees no CUDA device at all.
    NoCudaDeviceAvailable { reason: String },
    /// Both sides expose CUDA devices, but no identity match was found.
    DeviceMappingMismatch { reason: String },
}

/// Snapshot of R12.0 / ggml backend discovery and interoperability facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuGgmlIntegration {
    pub status: GpuGgmlIntegrationStatus,
    pub mappings: Vec<GpuGgmlDeviceMappingState>,
    pub ggml_backend_names: Vec<String>,
    pub ggml_device_count: usize,
    pub ggml_cuda_device_count: usize,
    pub runtime_cuda_device_count: usize,
    pub resource_contract: GpuGgmlResourceContract,
}

/// Explicit synchronized completion observation for a ggml backend session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuGgmlSynchronization {
    pub wait_ns: u64,
}

/// Owned ggml backend session paired with its R12.0 device mapping.
///
/// The session holds the ggml backend (`Backend`) and an `Arc` of the R12.0
/// runtime state. Dropping the session synchronizes the ggml backend before
/// releasing it. ggml buffers/tensors retain their own backend `Rc` through
/// [`Tensor`], so tensor lifetime is independent of the session
/// wrapper.
struct SessionSafety {
    failure: Option<GpuFailure>,
    failures: u64,
    operations_retained: u64,
    resources_quarantined: u64,
}

pub struct GpuGgmlSession {
    inner: Arc<RuntimeInner>,
    backend: ManuallyDrop<Backend>,
    mapping: GpuGgmlDeviceMapping,
    resource_contract: GpuGgmlResourceContract,
    safety: RefCell<SessionSafety>,
}

impl std::fmt::Debug for GpuGgmlSession {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GpuGgmlSession")
            .field("mapping", &self.mapping)
            .field("backend_name", &self.backend.name())
            .field("resource_contract", &self.resource_contract)
            .finish()
    }
}

const CUDA_RECORD_EVENT_PROC: &str = "ggml_backend_cuda_record_event";
const CUDA_WAIT_EVENT_PROC: &str = "ggml_backend_cuda_stream_wait_event";

type CudaEventProc = unsafe extern "C" fn(forge_sys::ggml_backend_t, u64) -> i32;

struct CudaEventProcs {
    record: CudaEventProc,
    wait: CudaEventProc,
}

fn resolve_cuda_event_procs(mapping: &GpuGgmlDeviceMapping) -> Result<CudaEventProcs, GpuError> {
    if mapping.backend != GpuBackend::Cuda
        || !mapping.ggml_backend_name.eq_ignore_ascii_case("CUDA")
        || !mapping.ggml_device_name.starts_with("CUDA")
    {
        return Err(GpuError::Unsupported(format!(
            "mapped device {:?} (backend {:?}) is not a CUDA ggml device",
            mapping.ggml_device_name, mapping.ggml_backend_name
        )));
    }
    let device_handle = unsafe { forge_sys::ggml_backend_dev_get(mapping.ggml_device_index) };
    if device_handle.is_null() {
        return Err(GpuError::Unsupported(
            "mapped ggml device handle is unavailable".to_string(),
        ));
    }
    let reg = unsafe { forge_sys::ggml_backend_dev_backend_reg(device_handle) };
    if reg.is_null() {
        return Err(GpuError::Unsupported(
            "mapped ggml CUDA backend registry is unavailable".to_string(),
        ));
    }
    let record_name = CString::new(CUDA_RECORD_EVENT_PROC)
        .map_err(|_| GpuError::Internal("invalid record-event proc name".to_string()))?;
    let wait_name = CString::new(CUDA_WAIT_EVENT_PROC)
        .map_err(|_| GpuError::Internal("invalid wait-event proc name".to_string()))?;
    let record = unsafe { forge_sys::ggml_backend_reg_get_proc_address(reg, record_name.as_ptr()) };
    let wait = unsafe { forge_sys::ggml_backend_reg_get_proc_address(reg, wait_name.as_ptr()) };
    if record.is_null() || wait.is_null() {
        return Err(GpuError::Unsupported(format!(
            "native CUDA backend does not expose R13 event interop procs ({CUDA_RECORD_EVENT_PROC}, {CUDA_WAIT_EVENT_PROC}); rebuild with native patch 0012"
        )));
    }
    // SAFETY: signatures match patch 0012's exported procs.
    let record = unsafe { std::mem::transmute::<*mut c_void, CudaEventProc>(record) };
    let wait = unsafe { std::mem::transmute::<*mut c_void, CudaEventProc>(wait) };
    Ok(CudaEventProcs { record, wait })
}

fn map_cuda_event_status(operation: &str, code: i32) -> Result<(), GpuError> {
    match code {
        0 => Ok(()),
        -1 => Err(GpuError::InvalidArgument(format!(
            "{operation} rejected backend or event arguments"
        ))),
        -2 => Err(GpuError::Unsupported(format!(
            "{operation} is unsupported by the native CUDA backend"
        ))),
        other => Err(GpuError::Cuda(format!(
            "{operation} failed with native CUDA interop status {other}"
        ))),
    }
}

impl GpuGgmlSession {
    /// R12.0/ggml device identity mapping backing this session.
    pub fn mapping(&self) -> &GpuGgmlDeviceMapping {
        &self.mapping
    }

    /// Explicit ownership/interoperability contract for this session.
    pub fn resource_contract(&self) -> &GpuGgmlResourceContract {
        &self.resource_contract
    }

    /// Borrow the opened native ggml backend.
    pub fn backend(&self) -> &Backend {
        &self.backend
    }

    /// ggml backend display name (for example `"CUDA0"` or `"CPU"`).
    pub fn backend_name(&self) -> &str {
        self.backend.name()
    }

    /// ggml device type actually opened (never inferred from R12.0 alone).
    pub fn backend_device_type(&self) -> DeviceType {
        self.backend.device_type()
    }

    fn session_health(&self) -> (GpuScopeHealth, Option<GpuFailure>, GpuFailureCounters) {
        let state = self.safety.borrow();
        let quarantined = safety::process_restart_required() || state.failure.is_some();
        let failure = state.failure.clone().or_else(|| {
            if safety::process_restart_required() {
                safety::process_safety_observation().failure
            } else {
                None
            }
        });
        (
            if quarantined {
                GpuScopeHealth::Quarantined
            } else {
                GpuScopeHealth::Healthy
            },
            failure,
            GpuFailureCounters {
                failures_observed: state.failures,
                operations_retained: state.operations_retained,
                resources_quarantined: state.resources_quarantined,
            },
        )
    }

    fn record_failure(&self, failure: GpuFailure, retained_operations: u64, resources: u64) {
        {
            let mut state = self.safety.borrow_mut();
            if state.failure.is_none() {
                state.failure = Some(failure.clone());
                state.failures = state.failures.saturating_add(1);
                state.operations_retained = state
                    .operations_retained
                    .saturating_add(retained_operations);
                state.resources_quarantined = state.resources_quarantined.saturating_add(resources);
            }
        }
        safety::latch_process(&failure, retained_operations, resources);
    }

    fn record_uncertain_failure(
        &self,
        error: &GpuError,
        source: GpuFailureSource,
        retained_operations: u64,
        resources: u64,
    ) {
        if safety::process_restart_required() {
            return;
        }
        if !matches!(
            error,
            GpuError::Cuda(_) | GpuError::DeviceUnavailable(_) | GpuError::DeviceNotInitialized(_)
        ) {
            return;
        }
        let code = unsafe { raw::fgpu_last_cuda_result() };
        let cuda_code = (code != 0).then_some(code);
        let failure = safety::failure_from_error(error, source, cuda_code);
        self.record_failure(failure, retained_operations, resources);
    }

    /// A native operation was already submitted to the backend stream. Any
    /// failure to establish its completion fence leaves completion uncertain
    /// even if the error category would be an ordinary validation error before
    /// submission, so record it and enter the terminal quarantine.
    pub(crate) fn note_post_submission_error(&self, error: &GpuError) {
        if safety::process_restart_required() {
            return;
        }
        let code = unsafe { raw::fgpu_last_cuda_result() };
        let cuda_code = (code != 0).then_some(code);
        let failure = safety::failure_from_error(error, GpuFailureSource::GgmlBackend, cuda_code);
        self.record_failure(failure, 1, 1);
    }

    /// Bounded safety observation for this ggml session.
    pub fn safety_observation(&self) -> GpuGgmlSessionSafetyObservation {
        let (health, failure, counters) = self.session_health();
        GpuGgmlSessionSafetyObservation {
            contract_version: safety::GPU_SAFETY_CONTRACT_VERSION,
            device: self.mapping.gpu_device,
            health,
            recovery: safety::recovery_for_health(health),
            fault_epoch: failure
                .as_ref()
                .map(|failure| failure.fault_epoch)
                .unwrap_or(0),
            failure,
            active_operations: 0,
            quarantined_operations: counters.operations_retained.min(u32::MAX as u64) as u32,
            can_accept_work: health == GpuScopeHealth::Healthy,
            can_synchronize: health == GpuScopeHealth::Healthy,
            can_drop_cleanly: health == GpuScopeHealth::Healthy,
            counters,
        }
    }

    fn ensure_can_submit(&self) -> Result<(), GpuError> {
        self.ensure_runtime_open()?;
        if self.session_health().0 != GpuScopeHealth::Healthy {
            return Err(GpuError::DeviceUnavailable(
                "ggml session is quarantined; process restart required".to_string(),
            ));
        }
        Ok(())
    }

    fn ensure_runtime_open(&self) -> Result<(), GpuError> {
        self.inner.ensure_open()
    }

    fn check_tensor(&self, tensor: &Tensor, operation: &str) -> Result<(), GpuError> {
        if !Rc::ptr_eq(tensor.backend_inner(), self.backend.inner()) {
            return Err(GpuError::InvalidArgument(format!(
                "{operation}: tensor belongs to a different ggml backend than this session"
            )));
        }
        if tensor.dtype() != DType::F32 {
            return Err(GpuError::Unsupported(format!(
                "{operation}: only F32 tensors are bridged by this helper, got {}",
                tensor.dtype().name()
            )));
        }
        Ok(())
    }

    /// Safely copy F32 tensor bytes from a host-accessible R12.0 buffer into a
    /// ggml tensor of this session. Data moves through owner APIs only (no raw
    /// pointer or cross-runtime buffer import); the source buffer must be active
    /// and on the mapped device. Returns the copied byte count.
    pub fn upload_tensor_from_host_buffer(
        &self,
        tensor: &Tensor,
        source: &GpuBuffer,
        source_offset: u64,
    ) -> Result<u64, GpuError> {
        self.ensure_runtime_open()?;
        self.check_tensor(tensor, "upload_tensor_from_host_buffer")?;
        if source.device() != self.mapping.gpu_device {
            return Err(GpuError::InvalidArgument(format!(
                "upload_tensor_from_host_buffer: R12.0 buffer device {} does not match mapped device {}",
                source.device().index(),
                self.mapping.gpu_device.index()
            )));
        }
        let nbytes = tensor.nbytes();
        let mut bytes = vec![0u8; nbytes];
        source.read_host(source_offset, &mut bytes)?;
        tensor.upload_bytes(&bytes).map_err(|error| {
            GpuError::Internal(format!("ggml backend tensor upload failed: {error}"))
        })?;
        Ok(nbytes as u64)
    }

    /// Safely copy F32 tensor bytes from a ggml tensor of this session into a
    /// host-accessible R12.0 buffer on the mapped device. Data moves through
    /// owner APIs only; returns the copied byte count.
    pub fn download_tensor_to_host_buffer(
        &self,
        tensor: &Tensor,
        destination: &GpuBuffer,
        destination_offset: u64,
    ) -> Result<u64, GpuError> {
        self.ensure_runtime_open()?;
        self.check_tensor(tensor, "download_tensor_to_host_buffer")?;
        if destination.device() != self.mapping.gpu_device {
            return Err(GpuError::InvalidArgument(format!(
                "download_tensor_to_host_buffer: R12.0 buffer device {} does not match mapped device {}",
                destination.device().index(),
                self.mapping.gpu_device.index()
            )));
        }
        let bytes = tensor.to_bytes().map_err(|error| {
            GpuError::Internal(format!("ggml backend tensor download failed: {error}"))
        })?;
        destination.write_host(destination_offset, &bytes)?;
        Ok(bytes.len() as u64)
    }

    /// Synchronize all queued ggml backend work and report the measured host
    /// wait. Requires the associated R12.0 runtime not to be shut down.
    pub fn synchronize(&self) -> Result<GpuGgmlSynchronization, GpuError> {
        self.ensure_can_submit()?;
        let start = Instant::now();
        self.backend.synchronize();
        let wait_ns = start.elapsed().as_nanos() as u64;
        Ok(GpuGgmlSynchronization { wait_ns })
    }

    /// Record an R12.0 event on the ggml CUDA backend compute stream. This
    /// captures completion of previously queued native work without a global
    /// synchronization. The event must belong to this session's runtime and
    /// mapped CUDA device.
    pub fn record_cuda_event(&self, event: &GpuEvent) -> Result<(), GpuError> {
        self.ensure_can_submit()?;
        let procs = resolve_cuda_event_procs(&self.mapping)?;
        if event.device() != self.mapping.gpu_device {
            return Err(GpuError::InvalidArgument(format!(
                "event device {} does not match session device {}",
                event.device().index(),
                self.mapping.gpu_device.index()
            )));
        }
        if !event.belongs_to(&self.inner) {
            return Err(GpuError::InvalidArgument(
                "event belongs to a different R12.0 GPU runtime".to_string(),
            ));
        }
        let handle = event.native_handle()?;
        let code = unsafe { (procs.record)(self.backend.raw(), handle) };
        if let Err(error) = map_cuda_event_status("record_cuda_event", code) {
            self.record_uncertain_failure(&error, GpuFailureSource::GgmlBackend, 0, 1);
            return Err(error);
        }
        event.mark_recorded_externally()
    }

    /// Make the ggml CUDA backend compute stream wait for an R12.0 event.
    /// Subsequent native compute is ordered after the event without a global
    /// synchronization.
    pub fn wait_for_cuda_event(&self, event: &GpuEvent) -> Result<(), GpuError> {
        self.ensure_can_submit()?;
        let procs = resolve_cuda_event_procs(&self.mapping)?;
        if event.device() != self.mapping.gpu_device {
            return Err(GpuError::InvalidArgument(format!(
                "event device {} does not match session device {}",
                event.device().index(),
                self.mapping.gpu_device.index()
            )));
        }
        if !event.belongs_to(&self.inner) {
            return Err(GpuError::InvalidArgument(
                "event belongs to a different R12.0 GPU runtime".to_string(),
            ));
        }
        let handle = event.native_handle()?;
        let code = unsafe { (procs.wait)(self.backend.raw(), handle) };
        if let Err(error) = map_cuda_event_status("wait_for_cuda_event", code) {
            self.record_uncertain_failure(&error, GpuFailureSource::GgmlBackend, 0, 1);
            return Err(error);
        }
        Ok(())
    }

    /// Create an R12.0 event on the session's mapped CUDA device and record it
    /// on the ggml backend stream after all currently queued native work.
    pub(crate) fn record_completion_fence_raw(&self) -> Result<GpuResourceFence, GpuError> {
        self.ensure_can_submit()?;
        let procs = resolve_cuda_event_procs(&self.mapping)?;
        let event = GpuEvent::create_for_inner(Arc::clone(&self.inner), self.mapping.gpu_device)?;
        let handle = event.native_handle()?;
        let code = unsafe { (procs.record)(self.backend.raw(), handle) };
        map_cuda_event_status("record_completion_fence", code)?;
        event.mark_recorded_externally()?;
        Ok(GpuResourceFence::from_event(event))
    }

    pub fn record_completion_fence(&self) -> Result<GpuResourceFence, GpuError> {
        match self.record_completion_fence_raw() {
            Ok(fence) => Ok(fence),
            Err(error) => {
                self.record_uncertain_failure(&error, GpuFailureSource::GgmlBackend, 0, 1);
                Err(error)
            }
        }
    }

    /// Make the ggml CUDA backend compute stream wait for a completion fence
    /// (for example a fence recorded on an R12.0 transfer stream).
    pub fn wait_for_fence(&self, fence: &GpuResourceFence) -> Result<(), GpuError> {
        self.wait_for_cuda_event(fence.event())
    }

    pub(crate) fn runtime(&self) -> GpuRuntime {
        GpuRuntime::from_inner(Arc::clone(&self.inner))
    }

    pub(crate) fn ensure_session_open(&self) -> Result<(), GpuError> {
        self.ensure_can_submit()
    }

    pub(crate) fn shares_runtime(&self, buffer: &GpuBuffer) -> bool {
        Arc::ptr_eq(&self.inner, &buffer.inner)
    }
}

impl Drop for GpuGgmlSession {
    fn drop(&mut self) {
        if self.session_health().0 != GpuScopeHealth::Healthy {
            // Quarantined session: never synchronize, free the backend, or
            // decrement the runtime session/ownership guard. Leave the native
            // backend and its retained tensors allocated until process exit.
            return;
        }
        // Drain queued ggml work before the backend context is freed. `Backend`
        // itself also keeps its device alive through the ggml registry.
        self.backend.synchronize();
        // SAFETY: healthy session, single owner of this ManuallyDrop wrapper;
        // dropped exactly once on this clean path.
        unsafe { ManuallyDrop::drop(&mut self.backend) };
        self.inner
            .active_sessions
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

struct GgmlDeviceView {
    info: DeviceInfo,
    backend_name: String,
}

fn is_gpu_type(device_type: DeviceType) -> bool {
    matches!(device_type, DeviceType::Gpu | DeviceType::Igpu)
}

fn is_cuda_backend(device: &GgmlDeviceView) -> bool {
    device.backend_name.eq_ignore_ascii_case("CUDA")
}

/// Canonicalize a PCI bus id to lower-case four-hex-digit domain form.
pub(crate) fn normalize_pci_bus_id(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_lowercase();
    let parts: Vec<&str> = trimmed.split(':').collect();
    if parts.len() == 3 {
        if let Ok(domain) = u32::from_str_radix(parts[0], 16) {
            return format!("{domain:04x}:{}:{}", parts[1], parts[2]);
        }
    }
    trimmed
}

fn ggml_devices() -> Vec<GgmlDeviceView> {
    device::enumerate_devices()
        .into_iter()
        .map(|info| {
            let index = info.index;
            let backend_name = device::backend_name(index).unwrap_or_default();
            GgmlDeviceView { info, backend_name }
        })
        .collect()
}

fn mapping_caps(info: &DeviceInfo) -> GpuGgmlBackendCaps {
    GpuGgmlBackendCaps {
        async_compute: info.caps.async_compute,
        host_buffer: info.caps.host_buffer,
        buffer_from_host_ptr: info.caps.buffer_from_host_ptr,
        events: info.caps.events,
        mmap_support: info.caps.mmap,
    }
}

fn mapped_from(
    gpu_device: GpuDeviceId,
    backend: GpuBackend,
    gpu_ordinal: u32,
    gpu_uuid: &str,
    pci_bus_id: Option<String>,
    ggml: &GgmlDeviceView,
    matched_by: GpuGgmlIdentityMatch,
) -> GpuGgmlDeviceMapping {
    GpuGgmlDeviceMapping {
        gpu_device,
        backend,
        gpu_ordinal,
        gpu_uuid: gpu_uuid.to_string(),
        pci_bus_id,
        ggml_device_index: ggml.info.index,
        ggml_backend_name: ggml.backend_name.clone(),
        ggml_device_name: ggml.info.name.clone(),
        ggml_description: ggml.info.description.clone(),
        ggml_device_id: ggml.info.device_id.clone(),
        ggml_device_type: ggml.info.device_type,
        ggml_memory_free: ggml.info.memory_free as u64,
        ggml_memory_total: ggml.info.memory_total as u64,
        caps: mapping_caps(&ggml.info),
        matched_by,
        context_model: match backend {
            GpuBackend::Cuda => GpuGgmlContextModel::CudaPrimaryContextPerDevice,
            GpuBackend::Cpu => GpuGgmlContextModel::CpuHostMemory,
        },
    }
}

fn map_device(
    runtime: &GpuRuntime,
    info: &crate::GpuDeviceInfo,
    ggml_devices: &[GgmlDeviceView],
    used: &mut [bool],
) -> Result<GpuGgmlDeviceMappingState, GpuError> {
    let runtime_name = info.name.clone();
    match info.backend {
        GpuBackend::Cpu => {
            if let Some((index, ggml)) =
                ggml_devices.iter().enumerate().find(|(index, candidate)| {
                    !used[*index]
                        && candidate.info.device_type == DeviceType::Cpu
                        && (candidate.backend_name.is_empty()
                            || candidate.backend_name.eq_ignore_ascii_case("CPU"))
                })
            {
                used[index] = true;
                Ok(GpuGgmlDeviceMappingState::Mapped(mapped_from(
                    info.id,
                    GpuBackend::Cpu,
                    info.ordinal,
                    &info.uuid,
                    None,
                    ggml,
                    GpuGgmlIdentityMatch::CpuHost,
                )))
            } else {
                Ok(GpuGgmlDeviceMappingState::Unmapped {
                    gpu_device: info.id,
                    backend: GpuBackend::Cpu,
                    ordinal: info.ordinal,
                    runtime_name,
                    pci_bus_id: None,
                    reason: "ggml backend registry exposes no CPU device".to_string(),
                })
            }
        }
        GpuBackend::Cuda => {
            let pci = runtime
                .device_pci_bus_id(info.id)?
                .map(|value| normalize_pci_bus_id(&value));
            let cuda_candidates: Vec<_> = ggml_devices
                .iter()
                .enumerate()
                .filter(|(index, candidate)| {
                    !used[*index]
                        && is_cuda_backend(candidate)
                        && is_gpu_type(candidate.info.device_type)
                })
                .collect();
            if let Some(ggml_pci) = &pci {
                let by_pci = cuda_candidates.iter().find(|(_, candidate)| {
                    candidate
                        .info
                        .device_id
                        .as_deref()
                        .map(normalize_pci_bus_id)
                        .is_some_and(|candidate_pci| {
                            !candidate_pci.is_empty() && candidate_pci == *ggml_pci
                        })
                });
                if let Some((index, ggml)) = by_pci {
                    used[*index] = true;
                    return Ok(GpuGgmlDeviceMappingState::Mapped(mapped_from(
                        info.id,
                        GpuBackend::Cuda,
                        info.ordinal,
                        &info.uuid,
                        Some(ggml_pci.clone()),
                        ggml,
                        GpuGgmlIdentityMatch::PciBusId,
                    )));
                }
            }
            let expected_name = format!("CUDA{}", info.ordinal);
            let by_name = cuda_candidates.iter().find(|(_, candidate)| {
                candidate.info.device_id.is_none() && candidate.info.name == expected_name
            });
            if let Some((index, ggml)) = by_name {
                used[*index] = true;
                return Ok(GpuGgmlDeviceMappingState::Mapped(mapped_from(
                    info.id,
                    GpuBackend::Cuda,
                    info.ordinal,
                    &info.uuid,
                    pci.clone(),
                    ggml,
                    GpuGgmlIdentityMatch::OrdinalNameFallback,
                )));
            }
            let reason = if cuda_candidates.is_empty() {
                "ggml backend registry exposes no CUDA GPU device (CPU-only native build or CUDA backend not loaded)".to_string()
            } else {
                let available: Vec<String> = cuda_candidates
                    .iter()
                    .map(|(_, candidate)| {
                        format!(
                            "{} [backend={} pci={}]",
                            candidate.info.name,
                            candidate.backend_name,
                            candidate.info.device_id.as_deref().unwrap_or("unknown")
                        )
                    })
                    .collect();
                format!(
                    "no ggml CUDA device matches CUDA ordinal {} / PCI {}; registry CUDA devices: {}",
                    info.ordinal,
                    pci.as_deref().unwrap_or("unknown"),
                    available.join(", ")
                )
            };
            Ok(GpuGgmlDeviceMappingState::Unmapped {
                gpu_device: info.id,
                backend: GpuBackend::Cuda,
                ordinal: info.ordinal,
                runtime_name,
                pci_bus_id: pci,
                reason,
            })
        }
    }
}

impl GpuRuntime {
    /// Snapshot the current R12.0 runtime ↔ ggml backend integration state:
    /// explicit device identity mappings, backend registration facts, explicit
    /// resource interoperability limits and overall native CUDA availability.
    pub fn ggml_integration(&self) -> Result<GpuGgmlIntegration, GpuError> {
        self.inner.ensure_open()?;
        let runtime_devices = self.devices()?;
        let ggml_devices = ggml_devices();
        let mut used = vec![false; ggml_devices.len()];
        let mut mappings = Vec::with_capacity(runtime_devices.len());
        for device in &runtime_devices {
            mappings.push(map_device(self, device, &ggml_devices, &mut used)?);
        }
        let runtime_cuda_device_count = runtime_devices
            .iter()
            .filter(|device| device.backend == GpuBackend::Cuda)
            .count();
        let ggml_cuda_device_count = ggml_devices
            .iter()
            .filter(|device| is_cuda_backend(device) && is_gpu_type(device.info.device_type))
            .count();
        let mapped_cuda_devices = mappings
            .iter()
            .filter(|state| {
                matches!(
                    state,
                    GpuGgmlDeviceMappingState::Mapped(mapping)
                        if mapping.backend == GpuBackend::Cuda
                )
            })
            .count();
        let status = if mapped_cuda_devices > 0 {
            GpuGgmlIntegrationStatus::NativeCudaAvailable {
                mapped_devices: mapped_cuda_devices,
            }
        } else if runtime_cuda_device_count > 0 && ggml_cuda_device_count > 0 {
            GpuGgmlIntegrationStatus::DeviceMappingMismatch {
                reason: format!(
                    "{runtime_cuda_device_count} R12.0 CUDA device(s) and {ggml_cuda_device_count} ggml CUDA device(s) were discovered but no identity match succeeded"
                ),
            }
        } else if runtime_cuda_device_count > 0 {
            let backends: Vec<String> = device::registered_backends()
                .into_iter()
                .map(|entry| format!("{} ({})", entry.name, entry.device_count))
                .collect();
            GpuGgmlIntegrationStatus::DriverRuntimeOnly {
                reason: format!(
                    "R12.0 CUDA driver runtime discovered {runtime_cuda_device_count} device(s), but ggml backend registry has no CUDA GPU device; loaded backends: {}",
                    backends.join(", ")
                ),
            }
        } else if ggml_cuda_device_count > 0 {
            GpuGgmlIntegrationStatus::NoCudaDeviceAvailable {
                reason: format!(
                    "R12.0 driver runtime discovered no CUDA device while ggml registry exposes {ggml_cuda_device_count} CUDA device(s)"
                ),
            }
        } else {
            GpuGgmlIntegrationStatus::NoCudaDeviceAvailable {
                reason: "no CUDA device is available through the R12.0 driver runtime or the ggml backend registry".to_string(),
            }
        };
        Ok(GpuGgmlIntegration {
            status,
            mappings,
            ggml_backend_names: ggml_devices
                .iter()
                .map(|device| device.backend_name.clone())
                .collect(),
            ggml_device_count: ggml_devices.len(),
            ggml_cuda_device_count,
            runtime_cuda_device_count,
            resource_contract: GpuGgmlResourceContract::for_devices(&ggml_devices),
        })
    }

    /// Open the native ggml backend for a mapped R12.0 device.
    ///
    /// Returns `Unsupported` with the exact mapping reason when the ggml
    /// backend registry has no matching CUDA device, `DeviceUnavailable` when
    /// the native backend initializer fails, and `Shutdown` if the runtime is
    /// closed. The returned session owns its ggml backend and synchronizes it
    /// on explicit `synchronize()` and on drop.
    pub fn open_ggml_backend(&self, device: GpuDeviceId) -> Result<GpuGgmlSession, GpuError> {
        let integration = self.ggml_integration()?;
        let mapping = integration
            .mappings
            .iter()
            .find(|state| state.gpu_device() == device)
            .ok_or_else(|| {
                GpuError::InvalidArgument(format!(
                    "device {} is not present in the runtime",
                    device.index()
                ))
            })?;
        let mapping = match mapping {
            GpuGgmlDeviceMappingState::Mapped(mapping) => mapping.clone(),
            GpuGgmlDeviceMappingState::Unmapped { reason, .. } => {
                return Err(GpuError::Unsupported(reason.clone()))
            }
        };
        let device_info = device::snapshot(mapping.ggml_device_index)
            .map_err(|error| GpuError::DeviceUnavailable(error.to_string()))?;
        let backend = Backend::open_device(&device_info).map_err(|error| {
            GpuError::DeviceUnavailable(format!("ggml backend init failed: {error}"))
        })?;
        self.inner.ensure_open()?;
        let mut resource_contract = integration.resource_contract;
        if !(mapping.backend == GpuBackend::Cuda
            && mapping.ggml_backend_name.eq_ignore_ascii_case("CUDA"))
        {
            resource_contract.explicit_cuda_event_interop = false;
        }
        let session = GpuGgmlSession {
            inner: Arc::clone(&self.inner),
            backend: ManuallyDrop::new(backend),
            mapping,
            resource_contract,
            safety: RefCell::new(SessionSafety {
                failure: None,
                failures: 0,
                operations_retained: 0,
                resources_quarantined: 0,
            }),
        };
        self.inner
            .active_sessions
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Ok(session)
    }
}
