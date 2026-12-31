//! R12.2 CUDA dense-weight streaming with external device buffers.
//!
//! `GpuDenseStreaming` opens the mapped native ggml CUDA backend and wraps an
//! externally supplied R12.0 CUDA device-local buffer (or device view) in a
//! non-owning ggml CUDA buffer through native patch 0009. Native `MUL_MAT`
//! kernels consume the exact external device pointer directly; no full-weight
//! staging copy is made. Resource identity, generation, binding, shared-read
//! leases, in-flight operation tokens, replacement and deferred release use the
//! shared [`crate::native_streaming`] substrate.
//!
//! Supported dense layout is deliberately narrow and truthful: contiguous
//! rank-2 F32 tensors named `blk.<layer>.*.weight` or `output.weight`. Quantized
//! and repacked layouts, non-F32 types, higher-rank tensors, mutable dense
//! weights, CPU fallback and other architectures are rejected explicitly.
//! R12.3 dynamic CUDA experts and R12.4 CUDA paged KV remain future work.

use std::mem::ManuallyDrop;

use crate::dtype::DType;
use crate::gpu::async_exec::{record_completion_or_drain, GpuAsyncOperation, GpuAsyncTensor};
use crate::gpu::backend::{
    GpuGgmlDeviceMapping, GpuGgmlResourceContract, GpuGgmlSession, GpuGgmlSynchronization,
};
use crate::gpu::retirement::{GpuSessionRetirement, GpuSessionRetirementObservation};
use crate::gpu::safety::{
    self, GpuRecoveryRequirement, GpuResourceSafetyObservation, GpuScopeHealth,
    GpuStreamingSafetyObservation,
};
use crate::gpu::{
    GpuBuffer, GpuDeviceId, GpuError, GpuMemoryOwnership, GpuMemoryPlacement, GpuRuntime,
    RuntimeStreamingKeepalive,
};
use crate::native_streaming::{
    NativeBindingEvidence, NativeStreamingLease, NativeStreamingLeaseMode,
    NativeStreamingObservation, NativeStreamingOperationLease, NativeStreamingOwnership,
    NativeStreamingPlacement, NativeStreamingRegistry, NativeStreamingReleaseCompletion,
    NativeStreamingReleaseOutcome, NativeStreamingResourceDescriptor, NativeStreamingResourceRef,
    NativeStreamingState,
};
use crate::runtime::{matmul, matmul_async};
use crate::streaming::{StreamingBindOutcome, StreamingError, StreamingResourceKind};
use crate::tensor::Tensor;
use std::collections::BTreeMap;
use std::ffi::{c_void, CString};
use std::os::raw::c_int;
use std::rc::Rc;

const GGML_CUDA_EXTERNAL_BUFFER_PROC: &str = "ggml_backend_cuda_buffer_from_device_ptr";
const GGML_BACKEND_BUFFER_USAGE_WEIGHTS: c_int = 1;
const GGML_CUDA_BUFFER_ALIGNMENT: usize = 128;

type CreateExternalBufferFn = unsafe extern "C" fn(
    device: c_int,
    dev_ptr: *mut c_void,
    size: usize,
) -> *mut forge_sys::ggml_backend_buffer;

/// Descriptor for one external CUDA dense weight buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuDenseBufferDescriptor {
    pub resource_id: u64,
    pub resource_generation: u64,
    pub tensor_name: String,
    pub dtype: DType,
    /// ggml `ne` order: `[K, M]` for a rank-2 matrix.
    pub shape: Vec<usize>,
    /// Byte offset into the supplied R12.0 buffer/view; must be aligned.
    pub byte_offset: u64,
    pub immutable: bool,
}

impl GpuDenseBufferDescriptor {
    /// Convenience constructor for a contiguous F32 weight matrix at offset 0.
    pub fn f32_matrix(
        resource_id: u64,
        resource_generation: u64,
        tensor_name: impl Into<String>,
        shape: [usize; 2],
    ) -> Self {
        Self {
            resource_id,
            resource_generation,
            tensor_name: tensor_name.into(),
            dtype: DType::F32,
            shape: shape.to_vec(),
            byte_offset: 0,
            immutable: true,
        }
    }
}

struct DenseResourcePayload {
    _buffer: GpuBuffer,
    _keepalive: RuntimeStreamingKeepalive,
}

fn map_streaming_error(error: StreamingError) -> GpuError {
    match error {
        StreamingError::InvalidArgument(message) => GpuError::InvalidArgument(message),
        StreamingError::Unsupported(message) => GpuError::Unsupported(message),
        StreamingError::Busy => GpuError::Busy(
            "streaming resource is busy or the registry is shutting down".to_string(),
        ),
        StreamingError::StaleGeneration => {
            GpuError::StaleGeneration("streaming resource generation is stale".to_string())
        }
        StreamingError::Duplicate(message) => GpuError::InvalidArgument(message),
        StreamingError::NotFound(message) => GpuError::NotFound(message),
        StreamingError::SizeMismatch(message) => GpuError::SizeMismatch(message),
        StreamingError::UnsupportedLayout(message) => {
            GpuError::Unsupported(format!("unsupported dense weight layout: {message}"))
        }
        StreamingError::Allocation(message) => GpuError::OutOfMemory(message),
        StreamingError::NotBound(message) => {
            GpuError::InvalidState(format!("streaming resource is not bound: {message}"))
        }
        StreamingError::Conflict(message) => GpuError::Busy(message),
        StreamingError::Native { operation, status } => {
            GpuError::Internal(format!("{operation} failed with native status {status}"))
        }
    }
}

fn map_matmul_error(error: crate::error::Error) -> GpuError {
    GpuError::Internal(error.to_string())
}

fn supported_dense_tensor_name(name: &str) -> bool {
    if name == "output.weight" {
        return true;
    }
    let Some(rest) = name.strip_prefix("blk.") else {
        return false;
    };
    let Some((layer, tail)) = rest.split_once('.') else {
        return false;
    };
    !layer.is_empty()
        && layer.bytes().all(|byte| byte.is_ascii_digit())
        && tail.len() > ".weight".len()
        && tail.ends_with(".weight")
}

fn dense_nbytes(descriptor: &GpuDenseBufferDescriptor) -> Result<u64, GpuError> {
    if !descriptor.immutable {
        return Err(GpuError::Unsupported(
            "dense weight resources are immutable; mutable dense weights are not supported"
                .to_string(),
        ));
    }
    if descriptor.dtype != DType::F32 {
        return Err(GpuError::Unsupported(format!(
            "CUDA dense external buffer supports contiguous F32 tensors only; got {}",
            descriptor.dtype.name()
        )));
    }
    if descriptor.shape.len() != 2 {
        return Err(GpuError::Unsupported(format!(
            "CUDA dense external buffer supports rank-2 matrices only; got shape {:?}",
            descriptor.shape
        )));
    }
    if descriptor.shape.contains(&0) {
        return Err(GpuError::InvalidArgument(
            "dense matrix extents must be nonzero".to_string(),
        ));
    }
    if !supported_dense_tensor_name(&descriptor.tensor_name) {
        return Err(GpuError::Unsupported(format!(
            "dense tensor name {:?} is outside the supported blk.<layer>.*.weight / output.weight classes",
            descriptor.tensor_name
        )));
    }
    let elements = descriptor.shape[0]
        .checked_mul(descriptor.shape[1])
        .ok_or_else(|| {
            GpuError::InvalidArgument("dense matrix element count overflow".to_string())
        })?;
    let bytes = elements
        .checked_mul(4)
        .ok_or_else(|| GpuError::InvalidArgument("dense matrix byte size overflow".to_string()))?;
    u64::try_from(bytes)
        .map_err(|_| GpuError::InvalidArgument("dense matrix byte size exceeds u64".to_string()))
}

/// Owned CUDA dense streaming session backed by the shared native streaming
/// resource registry. It is `!Send + !Sync` because it retains ggml handles;
/// use it on the thread that opened the backend.
pub struct GpuDenseStreaming {
    session: GpuGgmlSession,
    registry: Rc<NativeStreamingRegistry>,
    tensors: ManuallyDrop<BTreeMap<(u64, u64), Tensor>>,
    create_external_buffer: CreateExternalBufferFn,
    cuda_ordinal: c_int,
    retirement: GpuSessionRetirement,
    shutdown_complete: bool,
}

impl std::fmt::Debug for GpuDenseStreaming {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GpuDenseStreaming")
            .field("mapping", self.session.mapping())
            .field("backend_name", &self.session.backend_name())
            .field("registered_tensors", &self.tensors.len())
            .field("state", &self.registry.state())
            .finish()
    }
}

impl GpuDenseStreaming {
    /// Open the native ggml CUDA backend on a mapped R12.0 device and bind the
    /// R12.2 external-device-buffer proc. Fails explicitly when the native
    /// backend is absent or does not expose the non-owning wrap capability.
    pub fn open(runtime: &GpuRuntime, device: GpuDeviceId) -> Result<Self, GpuError> {
        let session = runtime.open_ggml_backend(device)?;
        if !matches!(
            session.backend_device_type(),
            crate::device::DeviceType::Gpu | crate::device::DeviceType::Igpu
        ) || !session
            .backend_name()
            .to_ascii_uppercase()
            .starts_with("CUDA")
        {
            return Err(GpuError::Unsupported(format!(
                "device {} is not backed by a native CUDA ggml backend (backend {:?}, type {:?})",
                device.index(),
                session.backend_name(),
                session.backend_device_type()
            )));
        }
        let default_buffer_type_name = session.backend().default_buffer_type().name();
        if !default_buffer_type_name
            .to_ascii_uppercase()
            .starts_with("CUDA")
        {
            return Err(GpuError::Unsupported(format!(
                "default ggml buffer type {default_buffer_type_name:?} is not a CUDA buffer type"
            )));
        }
        let cuda_ordinal = session
            .mapping()
            .ggml_device_name
            .strip_prefix("CUDA")
            .and_then(|digits| digits.parse::<c_int>().ok())
            .ok_or_else(|| {
                GpuError::Unsupported(format!(
                    "cannot derive CUDA device ordinal from ggml device name {:?}",
                    session.mapping().ggml_device_name
                ))
            })?;
        let device_handle =
            unsafe { forge_sys::ggml_backend_dev_get(session.mapping().ggml_device_index) };
        if device_handle.is_null() {
            return Err(GpuError::Unsupported(
                "mapped ggml device handle is unavailable".to_string(),
            ));
        }
        let reg = unsafe { forge_sys::ggml_backend_dev_backend_reg(device_handle) };
        let proc_name = CString::new(GGML_CUDA_EXTERNAL_BUFFER_PROC)
            .map_err(|_| GpuError::Internal("invalid native proc name".to_string()))?;
        let proc =
            unsafe { forge_sys::ggml_backend_reg_get_proc_address(reg, proc_name.as_ptr().cast()) };
        if proc.is_null() {
            return Err(GpuError::Unsupported(format!(
                "native CUDA backend does not expose {GGML_CUDA_EXTERNAL_BUFFER_PROC}; rebuild with R12.2 native patch 0009"
            )));
        }
        // SAFETY: native proc is defined only with the exact C signature
        // `ggml_backend_buffer_t (int, void *, size_t)` in patch 0009.
        let create_external_buffer =
            unsafe { std::mem::transmute::<*mut c_void, CreateExternalBufferFn>(proc) };
        Ok(Self {
            session,
            registry: Rc::new(NativeStreamingRegistry::new()),
            tensors: ManuallyDrop::new(BTreeMap::new()),
            create_external_buffer,
            cuda_ordinal,
            retirement: GpuSessionRetirement::new(),
            shutdown_complete: false,
        })
    }

    /// R12.0↔ggml mapping backing this session.
    pub fn mapping(&self) -> &GpuGgmlDeviceMapping {
        self.session.mapping()
    }

    /// Current explicit R12.0/ggml ownership capabilities.
    pub fn resource_contract(&self) -> &GpuGgmlResourceContract {
        self.session.resource_contract()
    }

    /// Native ggml backend display name (`CUDA0`, etc.).
    pub fn backend_name(&self) -> &str {
        self.session.backend_name()
    }

    /// Underlying mapped ggml session for tensor creation and bridge helpers.
    pub fn session(&self) -> &GpuGgmlSession {
        &self.session
    }

    pub fn cuda_ordinal(&self) -> i32 {
        self.cuda_ordinal
    }

    /// Synchronize queued native ggml CUDA work.
    pub fn synchronize(&self) -> Result<GpuGgmlSynchronization, GpuError> {
        self.session.synchronize()
    }

    /// Register an external R12.0 CUDA device buffer/view as a dense weight
    /// resource. The buffer is moved into the session-owned resource payload;
    /// its device pointer is wrapped non-owning by native patch 0009, so the
    /// ggml CUDA kernel consumes that exact allocation with no weight copy.
    ///
    /// The buffer must be device-local on the mapped device, have enough bytes
    /// for the declared rank-2 F32 matrix at `byte_offset`, and the effective
    /// pointer must be 128-byte aligned. Registration creates the ggml tensor
    /// and records whether the native buffer base equals the R12.0 device
    /// pointer (`direct_pointer_binding_verified`).
    pub fn register_dense_buffer(
        &mut self,
        buffer: GpuBuffer,
        descriptor: GpuDenseBufferDescriptor,
    ) -> Result<NativeStreamingObservation, GpuError> {
        self.session.ensure_session_open()?;
        if !self.session.shares_runtime(&buffer) {
            return Err(GpuError::InvalidArgument(
                "dense buffer belongs to a different R12.0 GPU runtime".to_string(),
            ));
        }
        let nbytes = dense_nbytes(&descriptor)?;
        let info = buffer.info()?;
        if info.device != self.session.mapping().gpu_device {
            return Err(GpuError::InvalidArgument(format!(
                "dense buffer device {} does not match mapped session device {}",
                info.device.index(),
                self.session.mapping().gpu_device.index()
            )));
        }
        if info.placement != GpuMemoryPlacement::DeviceLocal {
            return Err(GpuError::Unsupported(format!(
                "dense external resource requires CUDA device-local memory; got {:?}",
                info.placement
            )));
        }
        let end = descriptor
            .byte_offset
            .checked_add(nbytes)
            .ok_or_else(|| GpuError::InvalidArgument("dense byte range overflow".to_string()))?;
        if end > info.byte_length {
            return Err(GpuError::SizeMismatch(format!(
                "dense descriptor needs bytes [{}..{}) but buffer length is {}",
                descriptor.byte_offset, end, info.byte_length
            )));
        }
        if info.byte_length < nbytes {
            return Err(GpuError::SizeMismatch(format!(
                "dense buffer has {} bytes, tensor needs {nbytes}",
                info.byte_length
            )));
        }
        let keepalive = buffer.runtime_streaming_keepalive()?;
        let (base_ptr, _buffer_len, device_index) = buffer.native_device_pointer()?;
        if device_index != self.session.mapping().gpu_device.index() {
            return Err(GpuError::InvalidArgument(format!(
                "dense buffer native device {} does not match mapped R12.0 device {}",
                device_index,
                self.session.mapping().gpu_device.index()
            )));
        }
        let offset = usize::try_from(descriptor.byte_offset).map_err(|_| {
            GpuError::InvalidArgument("dense byte offset exceeds usize range".to_string())
        })?;
        let adjusted = base_ptr.cast::<u8>().wrapping_add(offset).cast::<c_void>();
        if !(adjusted as usize).is_multiple_of(GGML_CUDA_BUFFER_ALIGNMENT) {
            return Err(GpuError::Misaligned(format!(
                "external CUDA pointer offset {offset} must be {GGML_CUDA_BUFFER_ALIGNMENT}-byte aligned"
            )));
        }
        let native_size = usize::try_from(nbytes).map_err(|_| {
            GpuError::InvalidArgument("dense byte size exceeds usize range".to_string())
        })?;
        let raw_buffer =
            unsafe { (self.create_external_buffer)(self.cuda_ordinal, adjusted, native_size) };
        if raw_buffer.is_null() {
            return Err(GpuError::Internal(format!(
                "native CUDA backend rejected external device buffer (ordinal {}, {} bytes)",
                self.cuda_ordinal, nbytes
            )));
        }
        let native_base = unsafe { forge_sys::ggml_backend_buffer_get_base(raw_buffer) };
        let pointer_match = native_base == adjusted;
        unsafe {
            forge_sys::ggml_backend_buffer_set_usage(raw_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        let ownership = match info.ownership {
            GpuMemoryOwnership::Owned => NativeStreamingOwnership::RuntimeOwned,
            GpuMemoryOwnership::ExternalRegistered => NativeStreamingOwnership::Registered,
        };
        let resource_descriptor = NativeStreamingResourceDescriptor {
            kind: StreamingResourceKind::Dense,
            resource_id: descriptor.resource_id,
            resource_generation: descriptor.resource_generation,
            tensor_name: Some(descriptor.tensor_name.clone()),
            expert: None,
            layer: None,
            byte_size: nbytes,
            alignment: info.alignment.max(GGML_CUDA_BUFFER_ALIGNMENT as u64),
            placement: NativeStreamingPlacement::ExternalDevice,
            ownership,
            immutable: true,
            device: Some(info.device),
        };
        let evidence = NativeBindingEvidence {
            direct_pointer_binding_verified: pointer_match,
            bound_backend_name: Some(self.session.backend_name().to_string()),
        };
        let core = match self.registry.register(
            resource_descriptor,
            Box::new(DenseResourcePayload {
                _buffer: buffer,
                _keepalive: keepalive,
            }),
            evidence,
        ) {
            Ok(core) => core,
            Err(error) => {
                // SAFETY: registration failed before the tensor took ownership
                // of the unbound external buffer wrapper.
                unsafe { forge_sys::ggml_backend_buffer_free(raw_buffer) };
                return Err(map_streaming_error(error));
            }
        };
        let tensor = match Tensor::from_external_device_buffer(
            self.session.backend(),
            descriptor.dtype,
            &descriptor.shape,
            raw_buffer,
            core.retention(),
        ) {
            Ok(tensor) => tensor,
            Err(error) => {
                let _ = self
                    .registry
                    .release(descriptor.resource_id, descriptor.resource_generation);
                drop(core);
                return Err(map_matmul_error(error));
            }
        };
        if let Err(error) = tensor.set_name(&descriptor.tensor_name) {
            drop(tensor);
            let _ = self
                .registry
                .release(descriptor.resource_id, descriptor.resource_generation);
            drop(core);
            return Err(map_matmul_error(error));
        }
        self.tensors.insert(
            (descriptor.resource_id, descriptor.resource_generation),
            tensor,
        );
        self.registry
            .observation(descriptor.resource_id, descriptor.resource_generation)
            .map_err(map_streaming_error)
    }

    /// Bind a registered dense resource, enforcing binding-generation checks
    /// and replacing any previous binding for the same tensor name.
    pub fn bind_dense_resource(
        &self,
        resource_id: u64,
        resource_generation: u64,
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, GpuError> {
        self.session.ensure_session_open()?;
        self.registry
            .bind(
                resource_id,
                resource_generation,
                expected_binding_generation,
            )
            .map_err(map_streaming_error)
    }

    /// Unbind a dense resource. Existing operation leases keep the resource
    /// alive, so unbinding is safe even while work is in flight.
    pub fn unbind_dense_resource(
        &self,
        resource_id: u64,
        resource_generation: u64,
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, GpuError> {
        self.session.ensure_session_open()?;
        self.registry
            .unbind(
                resource_id,
                resource_generation,
                expected_binding_generation,
            )
            .map_err(map_streaming_error)
    }

    /// Acquire a shared-read lease on a dense resource.
    pub fn acquire_read_lease(
        &self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<NativeStreamingLease, GpuError> {
        self.session.ensure_session_open()?;
        self.registry
            .acquire_lease(
                resource_id,
                resource_generation,
                NativeStreamingLeaseMode::SharedRead,
            )
            .map_err(map_streaming_error)
    }

    /// Acquire an in-flight native operation token covering one or more
    /// resources. The token keeps released resources alive until dropped.
    pub fn acquire_operation_lease(
        &self,
        resources: &[NativeStreamingResourceRef],
    ) -> Result<NativeStreamingOperationLease, GpuError> {
        self.session.ensure_session_open()?;
        self.registry
            .begin_operation(resources)
            .map_err(map_streaming_error)
    }

    /// Execute a real native ggml CUDA F32 matmul with a bound external dense
    /// weight resource. The activation must be on this session's backend.
    /// Native consumption counters increment only after the kernel succeeds.
    pub fn matmul_bound(
        &self,
        resource_id: u64,
        resource_generation: u64,
        activation: &Tensor,
    ) -> Result<Tensor, GpuError> {
        self.session.ensure_session_open()?;
        let observation = self
            .registry
            .observation(resource_id, resource_generation)
            .map_err(map_streaming_error)?;
        if !observation.bound {
            return Err(GpuError::InvalidState(format!(
                "dense resource {resource_id} is not bound"
            )));
        }
        let tensor = self
            .tensors
            .get(&(resource_id, resource_generation))
            .ok_or_else(|| {
                GpuError::NotFound(format!(
                    "dense resource {resource_id} generation {resource_generation}"
                ))
            })?;
        let operation = self
            .registry
            .begin_operation(&[NativeStreamingResourceRef::new(
                resource_id,
                resource_generation,
            )])
            .map_err(map_streaming_error)?;
        let _read_lease = self
            .registry
            .acquire_lease(
                resource_id,
                resource_generation,
                NativeStreamingLeaseMode::SharedRead,
            )
            .map_err(map_streaming_error)?;
        let output = matmul(tensor, activation).map_err(map_matmul_error)?;
        self.registry
            .record_consumption(resource_id, resource_generation, true, false)
            .map_err(map_streaming_error)?;
        drop(_read_lease);
        drop(operation);
        Ok(output)
    }

    /// Queue a real native ggml CUDA F32 matmul asynchronously using a bound
    /// external dense weight resource. The returned handle owns the output
    /// tensor, the operation/read leases and retained inputs until its
    /// completion fence is observed; `query`/`wait`/`wait_timeout` are
    /// targeted and do not synchronize the whole backend.
    pub fn matmul_bound_async(
        &self,
        resource_id: u64,
        resource_generation: u64,
        activation: &Tensor,
    ) -> Result<GpuAsyncTensor, GpuError> {
        self.session.ensure_session_open()?;
        let observation = self
            .registry
            .observation(resource_id, resource_generation)
            .map_err(map_streaming_error)?;
        if !observation.bound {
            return Err(GpuError::InvalidState(format!(
                "dense resource {resource_id} is not bound"
            )));
        }
        let tensor = self
            .tensors
            .get(&(resource_id, resource_generation))
            .ok_or_else(|| {
                GpuError::NotFound(format!(
                    "dense resource {resource_id} generation {resource_generation}"
                ))
            })?;
        let operation_lease = self
            .registry
            .begin_operation(&[NativeStreamingResourceRef::new(
                resource_id,
                resource_generation,
            )])
            .map_err(map_streaming_error)?;
        let read_lease = self
            .registry
            .acquire_lease(
                resource_id,
                resource_generation,
                NativeStreamingLeaseMode::SharedRead,
            )
            .map_err(map_streaming_error)?;
        let output = match matmul_async(tensor, activation) {
            Ok(output) => output,
            Err(error) => {
                drop(read_lease);
                drop(operation_lease);
                return Err(map_matmul_error(error));
            }
        };
        let fence = match record_completion_or_drain(&self.session) {
            Ok(fence) => fence,
            Err(error) => {
                // Native kernel work is already queued and completion could
                // not be fenced. Retain output/leases until process exit; the
                // helper above recorded and latched the safety failure.
                std::mem::forget(output);
                std::mem::forget(read_lease);
                std::mem::forget(operation_lease);
                return Err(error);
            }
        };
        let retained = vec![activation.clone_handle(), output.clone_handle()];
        // Consumption is promoted only when the completion fence proves the
        // kernel finished; failed/timeout operations never increment counters.
        let operation =
            GpuAsyncOperation::new(fence, vec![operation_lease], vec![read_lease], retained)
                .with_completion_consumption()
                .with_retirement_association(Some(self.retirement.association()));
        Ok(GpuAsyncTensor::new(output, operation))
    }

    /// Release a dense resource. Removal from the active registry happens
    /// immediately; the actual payload/device-buffer drop is deferred while
    /// an operation lease or output tensor history still retains it.
    pub fn release_dense_resource(
        &mut self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<NativeStreamingReleaseOutcome, GpuError> {
        self.session.ensure_session_open()?;
        self.registry
            .check_live(resource_id, resource_generation)
            .map_err(map_streaming_error)?;
        let removed = self.tensors.remove(&(resource_id, resource_generation));
        drop(removed);
        self.registry
            .release(resource_id, resource_generation)
            .map_err(map_streaming_error)
    }

    /// Request release and retain an exact-generation completion handle.
    /// Repeated requests for the same id/generation return the recorded
    /// outcome deterministically without affecting newer allocations.
    pub fn release_dense_resource_with_completion(
        &mut self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<
        (
            NativeStreamingReleaseOutcome,
            NativeStreamingReleaseCompletion,
        ),
        GpuError,
    > {
        self.session.ensure_session_open()?;
        if self
            .registry
            .released_outcome(resource_id, resource_generation)
            .is_some()
        {
            let completion = self
                .registry
                .release_completion(resource_id, resource_generation)
                .map_err(map_streaming_error)?;
            let outcome = self
                .registry
                .released_outcome(resource_id, resource_generation)
                .ok_or_else(|| GpuError::Internal("released outcome disappeared".to_string()))?;
            return Ok((outcome, completion));
        }
        self.registry
            .check_live(resource_id, resource_generation)
            .map_err(map_streaming_error)?;
        let removed = self.tensors.remove(&(resource_id, resource_generation));
        drop(removed);
        self.registry
            .release_with_completion(resource_id, resource_generation)
            .map_err(map_streaming_error)
    }

    /// Obtain the completion handle for an active or already released exact
    /// `(resource_id, resource_generation)`.
    pub fn release_completion(
        &self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<NativeStreamingReleaseCompletion, GpuError> {
        self.session.ensure_session_open()?;
        self.registry
            .release_completion(resource_id, resource_generation)
            .map_err(map_streaming_error)
    }

    /// Snapshot one live dense/shared resource.
    pub fn resource_observation(
        &self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<NativeStreamingObservation, GpuError> {
        self.registry
            .observation(resource_id, resource_generation)
            .map_err(map_streaming_error)
    }

    /// Enumerate live streaming resources in this session.
    pub fn resources(&self) -> Vec<NativeStreamingObservation> {
        self.registry.observations()
    }

    /// Aggregate native streaming resource counters.
    pub fn state(&self) -> NativeStreamingState {
        self.registry.state()
    }

    /// Bounded safety observation for this dense streaming session.
    pub fn safety_observation(&self) -> GpuStreamingSafetyObservation {
        let mut observation = self.registry.safety_observation();
        let session = self.session.safety_observation();
        let process = safety::process_safety_observation();
        if session.health != GpuScopeHealth::Healthy || process.restart_required {
            observation.health = GpuScopeHealth::Quarantined;
            observation.recovery = GpuRecoveryRequirement::ProcessRestart;
            if observation.failure.is_none() {
                observation.failure = session.failure.clone().or(process.failure);
            }
            observation.can_accept_work = false;
            observation.can_shutdown = false;
            observation.retained_operations = observation
                .retained_operations
                .saturating_add(session.quarantined_operations);
        }
        observation.can_shutdown =
            observation.can_shutdown && self.retirement.observation_unchecked().is_clear();
        observation
    }

    /// Safety observation for one dense resource id/generation.
    pub fn resource_safety(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<GpuResourceSafetyObservation, GpuError> {
        self.registry
            .resource_safety(resource_id, generation)
            .map_err(map_streaming_error)
    }

    /// Retirement state of handles created by this session and retired
    /// through any owner-thread retirement queue. Fails on a foreign thread.
    pub fn retirement_observation(&self) -> Result<GpuSessionRetirementObservation, GpuError> {
        self.retirement.observation()
    }

    /// Try to shut down the dense session in place without consuming it.
    ///
    /// Returns `Busy` while associated handles remain pending retirement in an
    /// owner-thread queue, and `DeviceUnavailable` after associated retired
    /// work was retained fail-closed. On those errors the session is left
    /// intact so the owner can drain and retry. On success the session enters
    /// its shut-down state and the final registry observation is returned.
    pub fn try_shutdown(&mut self) -> Result<NativeStreamingState, GpuError> {
        self.retirement.ensure_owner_thread()?;
        if self.shutdown_complete {
            return Err(GpuError::InvalidState(
                "dense streaming session is already shut down".to_string(),
            ));
        }
        self.retirement.check_shutdown_gate()?;
        if self.safety_observation().health != GpuScopeHealth::Healthy {
            return Err(GpuError::Busy(
                "dense streaming session is quarantined; process restart required".to_string(),
            ));
        }
        self.session.ensure_session_open()?;
        self.session.synchronize()?;
        let _ = self.registry.request_shutdown();
        self.tensors.clear();
        self.shutdown_complete = true;
        Ok(self.registry.state())
    }

    /// Synchronize the backend, request release of every live resource, clear
    /// session tensor references and return the final registry state. External
    /// leases/tensor histories can still defer destruction; their count is
    /// visible in the returned state's `deferred_releases` / `live_resources`.
    /// Fails with `Busy` while associated retired handles remain pending
    /// owner-thread draining; use [`Self::try_shutdown`] for a retryable
    /// in-place attempt.
    pub fn shutdown(mut self) -> Result<NativeStreamingState, GpuError> {
        self.try_shutdown()
    }
}

impl Drop for GpuDenseStreaming {
    fn drop(&mut self) {
        if self.shutdown_complete {
            return;
        }
        if self.safety_observation().health != GpuScopeHealth::Healthy {
            // Leave tensors and session/registry ownership allocated until
            // process exit. Field destructors are guarded: session/registry
            // detect quarantine, and `tensors` is ManuallyDrop.
            return;
        }
        let _ = self.session.synchronize();
        let _ = self.registry.request_shutdown();
        self.tensors.clear();
    }
}
