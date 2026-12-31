//! R12.3 CUDA dynamic external expert streaming.
//!
//! `GpuExpertStreaming` extends the shared `native_streaming` resource
//! substrate to routed MoE expert slices. Each slice is separately registered
//! from an R12.0 CUDA device allocation/view, selected experts are atomically
//! bound as a tensor-scoped group, and native ggml CUDA `MUL_MAT_ID` consumes
//! the externally registered pointers directly through patch 0010. No expert
//! staging copy or CPU fallback is used on the validated path.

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
    GpuBuffer, GpuBufferInfo, GpuDeviceId, GpuError, GpuMemoryAccess, GpuMemoryOwnership,
    GpuMemoryPlacement, GpuRuntime, GpuTransferRequest,
};
use crate::native_streaming::{
    NativeBindingEvidence, NativeStreamingLease, NativeStreamingLeaseMode,
    NativeStreamingObservation, NativeStreamingOperationLease, NativeStreamingOwnership,
    NativeStreamingPlacement, NativeStreamingRegistry, NativeStreamingReleaseCompletion,
    NativeStreamingReleaseOutcome, NativeStreamingResourceDescriptor, NativeStreamingResourceRef,
    NativeStreamingRetention, NativeStreamingState, PreparedExpertBindGroup,
    PreparedExpertUnbindGroup,
};
use crate::streaming::{StreamingBindOutcome, StreamingError, StreamingResourceKind};
use crate::tensor::Tensor;
use std::collections::BTreeMap;
use std::ffi::{c_void, CString};
use std::os::raw::{c_int, c_longlong};

/// Version of the CUDA external-expert streaming contract.
pub const CUDA_EXPERT_STREAMING_CONTRACT_VERSION: u32 = 1;

/// Version of the callback-scoped CUDA expert demand contract.
pub const CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION: u32 = 1;

/// Version of the native model-level expert group atomicity contract.
///
/// Model-level group bind/replace/unbind is issued as one native transaction
/// (`llama_context_stream_bind_expert_group` /
/// `llama_context_stream_unbind_expert_group`): native validates the complete
/// tensor group under one context execution gate and model binding mutex,
/// stages map/table state and commits all-or-nothing. Rust stages its binding
/// plan without mutation, invokes the native transaction, then commits the
/// prevalidated plan; any native failure leaves both sides untouched, and an
/// unprovable post-native Rust commit or outcome mismatch quarantines the
/// registry fail-closed.
pub const NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION: u32 = 1;

/// Result of one callback-scoped synchronous host-to-device expert upload.
///
/// `byte_length` is the explicit uploaded slice size and `host_staging_bytes`
/// is the internal pinned staging allocation (identical to `byte_length` in
/// this first version). Native execution copy accounting remains separate and
/// zero (`copied_bytes = 0`) for direct external-expert consumption.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuExpertUploadReport {
    pub contract_version: u32,
    pub device: GpuDeviceId,
    pub offset: u64,
    pub byte_length: u64,
    pub host_staging_bytes: u64,
    pub stream_wait_ns: u64,
}

const PROC_CREATE_EXPERT_BUFFER: &str = "ggml_backend_cuda_buffer_from_expert_ptrs";
const PROC_GET_EXPERT_PTR: &str = "ggml_backend_cuda_buffer_get_expert_ptr";
const GGML_BACKEND_BUFFER_USAGE_WEIGHTS: c_int = 1;
const GGML_CUDA_BUFFER_ALIGNMENT: usize = 128;

type CreateExpertBufferFn = unsafe extern "C" fn(
    device: c_int,
    dev_ptrs: *const *mut c_void,
    n_experts: usize,
    virtual_size: usize,
) -> *mut forge_sys::ggml_backend_buffer;
type GetExpertPtrFn =
    unsafe extern "C" fn(buffer: *mut forge_sys::ggml_backend_buffer, index: usize) -> *mut c_void;

#[derive(Clone, Copy)]
pub(crate) struct CudaExpertProcs {
    pub create_expert_buffer: CreateExpertBufferFn,
    pub get_expert_ptr: GetExpertPtrFn,
    pub cuda_ordinal: c_int,
}

/// Descriptor for one external CUDA routed-expert slice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuExpertBufferDescriptor {
    pub resource_id: u64,
    pub resource_generation: u64,
    /// Routed tensor name of the form `blk.<layer>.*_exps.weight`.
    pub tensor_name: String,
    pub layer: u32,
    pub expert: u32,
    pub n_expert: u32,
    pub dtype: DType,
    /// Per-expert matrix shape in ggml order `[ne0, ne1]`.
    pub shape: [usize; 2],
    pub byte_offset: u64,
    pub immutable: bool,
}

impl GpuExpertBufferDescriptor {
    /// Construct an immutable routed-expert slice descriptor at offset 0.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        resource_id: u64,
        resource_generation: u64,
        tensor_name: impl Into<String>,
        layer: u32,
        expert: u32,
        n_expert: u32,
        dtype: DType,
        shape: [usize; 2],
    ) -> Self {
        Self {
            resource_id,
            resource_generation,
            tensor_name: tensor_name.into(),
            layer,
            expert,
            n_expert,
            dtype,
            shape,
            byte_offset: 0,
            immutable: true,
        }
    }
}

/// Native expert tensor identity shared by all registered slices of a tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExpertTensorSpec {
    pub tensor_name: String,
    pub layer: u32,
    pub n_expert: u32,
    pub dtype: DType,
    pub shape: [usize; 2],
    pub slice_bytes: u64,
}

pub(crate) struct PreparedExpertSlice {
    pub info: GpuBufferInfo,
    pub device_pointer: *mut c_void,
    pub slice_bytes: u64,
    pub tensor_spec: ExpertTensorSpec,
    pub keepalive: crate::gpu::RuntimeStreamingKeepalive,
}

struct ExpertSliceMeta {
    tensor_name: String,
    layer: u32,
    n_expert: u32,
    dtype: DType,
    shape: [usize; 2],
    slice_bytes: u64,
    device_pointer: *mut c_void,
}

struct ExpertResourcePayload {
    _buffer: GpuBuffer,
    _keepalive: crate::gpu::RuntimeStreamingKeepalive,
}

type BoundExpertEntry = (
    NativeStreamingResourceRef,
    *mut c_void,
    NativeStreamingRetention,
);
type BoundExpertTable = BTreeMap<u32, BoundExpertEntry>;

pub(crate) fn map_streaming_error(error: StreamingError) -> GpuError {
    match error {
        StreamingError::InvalidArgument(message) => GpuError::InvalidArgument(message),
        StreamingError::Unsupported(message) => GpuError::Unsupported(message),
        StreamingError::Busy => {
            GpuError::Busy("expert resource is busy or the registry is shutting down".to_string())
        }
        StreamingError::StaleGeneration => {
            GpuError::StaleGeneration("expert resource generation is stale".to_string())
        }
        StreamingError::Duplicate(message) => GpuError::InvalidArgument(message),
        StreamingError::NotFound(message) => GpuError::NotFound(message),
        StreamingError::SizeMismatch(message) => GpuError::SizeMismatch(message),
        StreamingError::UnsupportedLayout(message) => {
            GpuError::Unsupported(format!("unsupported expert layout: {message}"))
        }
        StreamingError::Allocation(message) => GpuError::OutOfMemory(message),
        StreamingError::NotBound(message) => {
            GpuError::InvalidState(format!("expert resource is not bound: {message}"))
        }
        StreamingError::Conflict(message) => GpuError::Busy(message),
        StreamingError::Native { operation, status } => {
            GpuError::Internal(format!("{operation} failed with native status {status}"))
        }
    }
}

fn supported_expert_dtype(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F32
            | DType::F16
            | DType::BF16
            | DType::Q4_0
            | DType::Q4_1
            | DType::Q5_0
            | DType::Q5_1
            | DType::Q8_0
            | DType::Q2_K
            | DType::Q3_K
            | DType::Q4_K
            | DType::Q5_K
            | DType::Q6_K
            | DType::MXFP4
    )
}

fn parse_layer_tensor_name(name: &str, layer: u32) -> bool {
    let Some(rest) = name.strip_prefix("blk.") else {
        return false;
    };
    let Some((layer_text, tail)) = rest.split_once('.') else {
        return false;
    };
    layer_text
        .parse::<u32>()
        .is_ok_and(|parsed| parsed == layer)
        && tail.len() > "_exps.weight".len()
        && tail.ends_with("_exps.weight")
}

fn validate_expert_descriptor(
    descriptor: &GpuExpertBufferDescriptor,
) -> Result<(u64, ExpertTensorSpec), GpuError> {
    if descriptor.resource_id == 0 || descriptor.resource_generation == 0 {
        return Err(GpuError::InvalidArgument(
            "expert resource id and generation must be nonzero".to_string(),
        ));
    }
    if !descriptor.immutable {
        return Err(GpuError::Unsupported(
            "CUDA expert resources are immutable; mutable expert weights are not supported"
                .to_string(),
        ));
    }
    if !parse_layer_tensor_name(&descriptor.tensor_name, descriptor.layer) {
        return Err(GpuError::Unsupported(format!(
            "expert tensor name {:?} is not a routed blk.{}.*_exps.weight tensor",
            descriptor.tensor_name, descriptor.layer
        )));
    }
    if descriptor.n_expert == 0 || descriptor.n_expert > (1 << 20) {
        return Err(GpuError::InvalidArgument(
            "expert count must be in 1..=1048576".to_string(),
        ));
    }
    if descriptor.expert >= descriptor.n_expert {
        return Err(GpuError::InvalidArgument(format!(
            "expert index {} is outside n_expert {}",
            descriptor.expert, descriptor.n_expert
        )));
    }
    if !supported_expert_dtype(descriptor.dtype) {
        return Err(GpuError::Unsupported(format!(
            "CUDA expert dtype {} is not in the validated matrix set",
            descriptor.dtype.name()
        )));
    }
    let [ne0, ne1] = descriptor.shape;
    if ne0 == 0 || ne1 == 0 {
        return Err(GpuError::InvalidArgument(
            "expert matrix extents must be nonzero".to_string(),
        ));
    }
    if descriptor.dtype.is_quantized() && !ne0.is_multiple_of(descriptor.dtype.block_len()) {
        return Err(GpuError::Unsupported(format!(
            "expert dim0 {ne0} is not a multiple of {} block length {}",
            descriptor.dtype.name(),
            descriptor.dtype.block_len()
        )));
    }
    let ne0_i64 = i64::try_from(ne0)
        .map_err(|_| GpuError::InvalidArgument("expert dim0 exceeds i64".to_string()))?;
    let row_bytes =
        unsafe { forge_sys::ggml_row_size(descriptor.dtype.ggml_type(), ne0_i64 as c_longlong) };
    let slice_bytes = row_bytes
        .checked_mul(ne1)
        .ok_or_else(|| GpuError::InvalidArgument("expert slice byte size overflow".to_string()))?;
    let slice_bytes_u64 = u64::try_from(slice_bytes)
        .map_err(|_| GpuError::InvalidArgument("expert slice byte size exceeds u64".to_string()))?;
    Ok((
        slice_bytes_u64,
        ExpertTensorSpec {
            tensor_name: descriptor.tensor_name.clone(),
            layer: descriptor.layer,
            n_expert: descriptor.n_expert,
            dtype: descriptor.dtype,
            shape: [ne0, ne1],
            slice_bytes: slice_bytes_u64,
        },
    ))
}

pub(crate) fn prepare_expert_slice(
    buffer: &GpuBuffer,
    descriptor: &GpuExpertBufferDescriptor,
) -> Result<PreparedExpertSlice, GpuError> {
    let (slice_bytes, tensor_spec) = validate_expert_descriptor(descriptor)?;
    let info = buffer.info()?;
    if info.placement != GpuMemoryPlacement::DeviceLocal {
        return Err(GpuError::Unsupported(format!(
            "expert external resource requires CUDA device-local memory; got {:?}",
            info.placement
        )));
    }
    // Hold the runtime keepalive across native pointer extraction so a
    // concurrent GpuRuntime::shutdown cannot free this allocation first.
    let keepalive = buffer.runtime_streaming_keepalive()?;
    let end = descriptor
        .byte_offset
        .checked_add(slice_bytes)
        .ok_or_else(|| GpuError::InvalidArgument("expert byte range overflow".to_string()))?;
    if end > info.byte_length {
        return Err(GpuError::SizeMismatch(format!(
            "expert descriptor needs bytes [{}..{}) but buffer length is {}",
            descriptor.byte_offset, end, info.byte_length
        )));
    }
    let (base_ptr, native_len, _device_index) = buffer.native_device_pointer()?;
    if end > native_len {
        return Err(GpuError::SizeMismatch(format!(
            "expert native buffer length {native_len} is smaller than required range {end}"
        )));
    }
    let offset = usize::try_from(descriptor.byte_offset).map_err(|_| {
        GpuError::InvalidArgument("expert byte offset exceeds usize range".to_string())
    })?;
    let adjusted = base_ptr.cast::<u8>().wrapping_add(offset).cast::<c_void>();
    if adjusted.is_null() || !(adjusted as usize).is_multiple_of(GGML_CUDA_BUFFER_ALIGNMENT) {
        return Err(GpuError::Misaligned(format!(
            "external CUDA expert pointer offset {offset} must be {GGML_CUDA_BUFFER_ALIGNMENT}-byte aligned"
        )));
    }
    Ok(PreparedExpertSlice {
        info,
        device_pointer: adjusted,
        slice_bytes,
        tensor_spec,
        keepalive,
    })
}

pub(crate) struct ExpertStore {
    pub(crate) registry: NativeStreamingRegistry,
    slices: BTreeMap<(u64, u64), ExpertSliceMeta>,
    specs: BTreeMap<String, ExpertTensorSpec>,
}

impl ExpertStore {
    pub(crate) fn new() -> Self {
        Self {
            registry: NativeStreamingRegistry::new(),
            slices: BTreeMap::new(),
            specs: BTreeMap::new(),
        }
    }

    pub(crate) fn tensor_spec(&self, tensor_name: &str) -> Option<&ExpertTensorSpec> {
        self.specs.get(tensor_name)
    }

    fn build_resource_descriptor(
        descriptor: &GpuExpertBufferDescriptor,
        prepared: &PreparedExpertSlice,
    ) -> NativeStreamingResourceDescriptor {
        let ownership = match prepared.info.ownership {
            GpuMemoryOwnership::Owned => NativeStreamingOwnership::RuntimeOwned,
            GpuMemoryOwnership::ExternalRegistered => NativeStreamingOwnership::Registered,
        };
        NativeStreamingResourceDescriptor {
            kind: StreamingResourceKind::Expert,
            resource_id: descriptor.resource_id,
            resource_generation: descriptor.resource_generation,
            tensor_name: Some(descriptor.tensor_name.clone()),
            expert: Some(descriptor.expert),
            layer: Some(descriptor.layer),
            byte_size: prepared.slice_bytes,
            alignment: prepared
                .info
                .alignment
                .max(GGML_CUDA_BUFFER_ALIGNMENT as u64),
            placement: NativeStreamingPlacement::ExternalDevice,
            ownership,
            immutable: true,
            device: Some(prepared.info.device),
        }
    }

    fn validate_spec_consistency(&self, tensor_spec: &ExpertTensorSpec) -> Result<(), GpuError> {
        if let Some(existing) = self.specs.get(&tensor_spec.tensor_name) {
            if existing != tensor_spec {
                return Err(GpuError::InvalidArgument(format!(
                    "expert tensor {:?} metadata mismatch: existing {:?}, got {:?}",
                    tensor_spec.tensor_name, existing, tensor_spec
                )));
            }
        } else if self
            .slices
            .values()
            .any(|meta| meta.tensor_name == tensor_spec.tensor_name)
        {
            return Err(GpuError::Internal(format!(
                "expert tensor {:?} has registered slices but no tensor spec",
                tensor_spec.tensor_name
            )));
        }
        Ok(())
    }

    fn bound_slice_meta<'a>(
        &'a self,
        spec: &ExpertTensorSpec,
        n_expert: usize,
        observation: &NativeStreamingObservation,
    ) -> Result<(u32, &'a ExpertSliceMeta), GpuError> {
        let Some(expert) = observation.expert else {
            return Err(GpuError::Internal(
                "bound expert resource is missing expert index".to_string(),
            ));
        };
        if expert as usize >= n_expert {
            return Err(GpuError::InvalidState(format!(
                "bound expert {expert} is outside tensor n_expert {n_expert}"
            )));
        }
        let meta = self
            .slices
            .get(&(observation.resource_id, observation.resource_generation))
            .ok_or_else(|| {
                GpuError::Internal(format!(
                    "registered expert metadata missing for resource {}",
                    observation.resource_id
                ))
            })?;
        if meta.tensor_name != spec.tensor_name
            || meta.layer != spec.layer
            || meta.n_expert != spec.n_expert
            || meta.dtype != spec.dtype
            || meta.shape != spec.shape
            || meta.slice_bytes != spec.slice_bytes
        {
            return Err(GpuError::InvalidState(format!(
                "bound expert resource {} metadata does not match tensor spec",
                observation.resource_id
            )));
        }
        Ok((expert, meta))
    }

    fn validate_bound_table_inputs(&self, spec: &ExpertTensorSpec) -> Result<(), GpuError> {
        let n_expert = usize::try_from(spec.n_expert)
            .map_err(|_| GpuError::InvalidArgument("expert count exceeds usize".to_string()))?;
        for observation in self.registry.observations() {
            if observation.kind != StreamingResourceKind::Expert
                || !observation.bound
                || observation.tensor_name.as_deref() != Some(spec.tensor_name.as_str())
            {
                continue;
            }
            let _ = self.bound_slice_meta(spec, n_expert, &observation)?;
        }
        Ok(())
    }

    pub(crate) fn validate_registration(
        &self,
        descriptor: &GpuExpertBufferDescriptor,
        prepared: &PreparedExpertSlice,
    ) -> Result<NativeStreamingResourceDescriptor, GpuError> {
        self.validate_spec_consistency(&prepared.tensor_spec)?;
        let key = (descriptor.resource_id, descriptor.resource_generation);
        if self.slices.contains_key(&key) {
            return Err(GpuError::InvalidArgument(format!(
                "expert resource {} generation {} already has slice metadata",
                descriptor.resource_id, descriptor.resource_generation
            )));
        }
        let resource_descriptor = Self::build_resource_descriptor(descriptor, prepared);
        self.registry
            .validate_registration(&resource_descriptor)
            .map_err(map_streaming_error)?;
        self.validate_bound_table_inputs(&prepared.tensor_spec)?;
        Ok(resource_descriptor)
    }

    pub(crate) fn commit_registration(
        &mut self,
        buffer: GpuBuffer,
        descriptor: &GpuExpertBufferDescriptor,
        prepared: PreparedExpertSlice,
        resource_descriptor: NativeStreamingResourceDescriptor,
        evidence: NativeBindingEvidence,
    ) -> NativeStreamingObservation {
        assert!(
            self.validate_spec_consistency(&prepared.tensor_spec)
                .is_ok(),
            "prevalidated expert registration has inconsistent tensor metadata"
        );
        let key = (descriptor.resource_id, descriptor.resource_generation);
        assert!(
            !self.slices.contains_key(&key),
            "prevalidated expert registration already has slice metadata"
        );
        let spec_was_present = self.specs.contains_key(&prepared.tensor_spec.tensor_name);
        let tensor_name = prepared.tensor_spec.tensor_name.clone();
        let spec_to_insert = if spec_was_present {
            None
        } else {
            Some(prepared.tensor_spec.clone())
        };
        let meta = ExpertSliceMeta {
            tensor_name: tensor_name.clone(),
            layer: descriptor.layer,
            n_expert: descriptor.n_expert,
            dtype: descriptor.dtype,
            shape: descriptor.shape,
            slice_bytes: prepared.slice_bytes,
            device_pointer: prepared.device_pointer,
        };
        let observation = self.registry.register_prevalidated(
            resource_descriptor,
            Box::new(ExpertResourcePayload {
                _buffer: buffer,
                _keepalive: prepared.keepalive,
            }),
            evidence,
        );
        if let Some(spec) = spec_to_insert {
            self.specs.insert(tensor_name, spec);
        }
        self.slices.insert(key, meta);
        observation
    }

    fn rollback_registration(
        &mut self,
        resource_id: u64,
        resource_generation: u64,
        tensor_name: &str,
        spec_was_inserted: bool,
    ) -> Result<(), GpuError> {
        self.registry
            .release(resource_id, resource_generation)
            .map_err(map_streaming_error)?;
        self.slices.remove(&(resource_id, resource_generation));
        if spec_was_inserted {
            self.specs.remove(tensor_name);
        }
        Ok(())
    }

    fn commit_registration_checked(
        &mut self,
        buffer: GpuBuffer,
        descriptor: &GpuExpertBufferDescriptor,
        prepared: PreparedExpertSlice,
        resource_descriptor: NativeStreamingResourceDescriptor,
        evidence: NativeBindingEvidence,
    ) -> Result<NativeStreamingObservation, GpuError> {
        let tensor_name = prepared.tensor_spec.tensor_name.clone();
        let spec_was_present = self.specs.contains_key(&tensor_name);
        let observation =
            self.commit_registration(buffer, descriptor, prepared, resource_descriptor, evidence);
        if let Err(error) = self.bound_table_inputs(&tensor_name) {
            return match self.rollback_registration(
                descriptor.resource_id,
                descriptor.resource_generation,
                &tensor_name,
                !spec_was_present,
            ) {
                Ok(()) => Err(error),
                Err(cleanup_error) => Err(GpuError::Internal(format!(
                    "expert registration post-check failed ({error}); defensive cleanup failed ({cleanup_error})"
                ))),
            };
        }
        Ok(observation)
    }

    pub(crate) fn validate_and_register(
        &mut self,
        buffer: GpuBuffer,
        descriptor: &GpuExpertBufferDescriptor,
        prepared: PreparedExpertSlice,
        evidence: NativeBindingEvidence,
    ) -> Result<NativeStreamingObservation, GpuError> {
        let resource_descriptor = self.validate_registration(descriptor, &prepared)?;
        self.commit_registration_checked(
            buffer,
            descriptor,
            prepared,
            resource_descriptor,
            evidence,
        )
    }

    fn bound_table_inputs(
        &self,
        tensor_name: &str,
    ) -> Result<(ExpertTensorSpec, BoundExpertTable), GpuError> {
        let Some(spec) = self.specs.get(tensor_name).cloned() else {
            return Err(GpuError::NotFound(format!(
                "expert tensor {tensor_name:?} is not registered"
            )));
        };
        let n_expert = usize::try_from(spec.n_expert)
            .map_err(|_| GpuError::InvalidArgument("expert count exceeds usize".to_string()))?;
        let mut bound = BTreeMap::new();
        for observation in self.registry.observations() {
            if observation.kind != StreamingResourceKind::Expert
                || !observation.bound
                || observation.tensor_name.as_deref() != Some(tensor_name)
            {
                continue;
            }
            let (expert, meta) = self.bound_slice_meta(&spec, n_expert, &observation)?;
            let retention = self
                .registry
                .retention(observation.resource_id, observation.resource_generation)
                .map_err(map_streaming_error)?;
            bound.insert(
                expert,
                (
                    NativeStreamingResourceRef::new(
                        observation.resource_id,
                        observation.resource_generation,
                    ),
                    meta.device_pointer,
                    retention,
                ),
            );
        }
        Ok((spec, bound))
    }

    pub(crate) fn prepare_bind_expert_group_replacing(
        &self,
        tensor_name: &str,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<PreparedExpertBindGroup, GpuError> {
        self.registry
            .prepare_bind_expert_group_replacing(
                tensor_name,
                resources,
                expected_binding_generation,
            )
            .map_err(map_streaming_error)
    }

    pub(crate) fn commit_bind_expert_group(
        &self,
        prepared: PreparedExpertBindGroup,
    ) -> Result<StreamingBindOutcome, GpuError> {
        self.registry
            .commit_bind_expert_group(prepared)
            .map_err(map_streaming_error)
    }

    pub(crate) fn bind_expert_group_replacing(
        &self,
        tensor_name: &str,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, GpuError> {
        self.registry
            .bind_expert_group_replacing(tensor_name, resources, expected_binding_generation)
            .map_err(map_streaming_error)
    }

    pub(crate) fn prepare_unbind_group(
        &self,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<PreparedExpertUnbindGroup, GpuError> {
        self.registry
            .prepare_unbind_group(resources, expected_binding_generation)
            .map_err(map_streaming_error)
    }

    pub(crate) fn commit_unbind_group(
        &self,
        prepared: PreparedExpertUnbindGroup,
    ) -> Result<StreamingBindOutcome, GpuError> {
        self.registry
            .commit_unbind_group(prepared)
            .map_err(map_streaming_error)
    }

    pub(crate) fn unbind_group(
        &self,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, GpuError> {
        self.registry
            .unbind_group(resources, expected_binding_generation)
            .map_err(map_streaming_error)
    }

    /// Validate a release request without mutating registry or metadata.
    /// Model-level releases require the resource to be unbound; standalone
    /// sessions may release a still-bound resource.
    pub(crate) fn validate_release(
        &self,
        resource_id: u64,
        resource_generation: u64,
        require_unbound: bool,
    ) -> Result<NativeStreamingObservation, GpuError> {
        let observation = self
            .registry
            .observation(resource_id, resource_generation)
            .map_err(map_streaming_error)?;
        if observation.kind != StreamingResourceKind::Expert {
            return Err(GpuError::Internal(format!(
                "resource {resource_id} is not an expert resource"
            )));
        }
        if require_unbound && observation.bound {
            return Err(GpuError::Busy(
                "expert resource must be unbound before release".to_string(),
            ));
        }
        let Some(meta) = self.slices.get(&(resource_id, resource_generation)) else {
            return Err(GpuError::Internal(format!(
                "registered expert slice metadata missing for resource {resource_id}"
            )));
        };
        let Some(spec) = self.specs.get(&meta.tensor_name) else {
            return Err(GpuError::Internal(format!(
                "registered expert tensor spec missing for {:?}",
                meta.tensor_name
            )));
        };
        if meta.tensor_name != spec.tensor_name {
            return Err(GpuError::Internal(format!(
                "registered expert metadata tensor mismatch for resource {resource_id}"
            )));
        }
        Ok(observation)
    }

    fn remove_release_metadata(&mut self, resource_id: u64, resource_generation: u64) {
        let meta = self
            .slices
            .remove(&(resource_id, resource_generation))
            .expect("prevalidated expert release has slice metadata");
        if !self
            .slices
            .values()
            .any(|candidate| candidate.tensor_name == meta.tensor_name)
        {
            self.specs.remove(&meta.tensor_name);
        }
    }

    pub(crate) fn release(
        &mut self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<NativeStreamingReleaseOutcome, GpuError> {
        self.validate_release(resource_id, resource_generation, false)?;
        let outcome = self
            .registry
            .release(resource_id, resource_generation)
            .map_err(map_streaming_error)?;
        self.remove_release_metadata(resource_id, resource_generation);
        Ok(outcome)
    }

    /// Commit a release already validated before an accompanying native
    /// unregister. Panics on a broken preflight invariant rather than returning
    /// a recoverable failure after native state changed.
    pub(crate) fn release_prevalidated(
        &mut self,
        resource_id: u64,
        resource_generation: u64,
    ) -> NativeStreamingReleaseOutcome {
        self.assert_release_metadata(resource_id, resource_generation);
        let outcome = self
            .registry
            .release_prevalidated(resource_id, resource_generation);
        self.remove_release_metadata(resource_id, resource_generation);
        outcome
    }

    pub(crate) fn release_with_completion(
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
        self.validate_release(resource_id, resource_generation, false)?;
        let (outcome, completion) = self
            .registry
            .release_with_completion(resource_id, resource_generation)
            .map_err(map_streaming_error)?;
        self.remove_release_metadata(resource_id, resource_generation);
        Ok((outcome, completion))
    }

    fn assert_release_metadata(&self, resource_id: u64, resource_generation: u64) {
        let key = (resource_id, resource_generation);
        let meta = self
            .slices
            .get(&key)
            .expect("prevalidated expert release has slice metadata");
        let spec = self
            .specs
            .get(&meta.tensor_name)
            .expect("prevalidated expert release has tensor spec");
        assert_eq!(
            meta.tensor_name, spec.tensor_name,
            "prevalidated expert release metadata tensor mismatch"
        );
    }

    pub(crate) fn release_with_completion_prevalidated(
        &mut self,
        resource_id: u64,
        resource_generation: u64,
    ) -> (
        NativeStreamingReleaseOutcome,
        NativeStreamingReleaseCompletion,
    ) {
        self.assert_release_metadata(resource_id, resource_generation);
        let (outcome, completion) = self
            .registry
            .release_with_completion_prevalidated(resource_id, resource_generation);
        self.remove_release_metadata(resource_id, resource_generation);
        (outcome, completion)
    }

    pub(crate) fn release_completion(
        &self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<NativeStreamingReleaseCompletion, GpuError> {
        self.registry
            .release_completion(resource_id, resource_generation)
            .map_err(map_streaming_error)
    }

    pub(crate) fn released_outcome(
        &self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Option<NativeStreamingReleaseOutcome> {
        self.registry
            .released_outcome(resource_id, resource_generation)
    }

    pub(crate) fn observation(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<NativeStreamingObservation, GpuError> {
        self.registry
            .observation(resource_id, generation)
            .map_err(map_streaming_error)
    }

    pub(crate) fn observations(&self) -> Vec<NativeStreamingObservation> {
        self.registry.observations()
    }

    pub(crate) fn state(&self) -> NativeStreamingState {
        self.registry.state()
    }

    pub(crate) fn acquire_read_lease(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<NativeStreamingLease, GpuError> {
        self.registry
            .acquire_lease(
                resource_id,
                generation,
                NativeStreamingLeaseMode::SharedRead,
            )
            .map_err(map_streaming_error)
    }

    pub(crate) fn acquire_operation_lease(
        &self,
        resources: &[NativeStreamingResourceRef],
    ) -> Result<NativeStreamingOperationLease, GpuError> {
        self.registry
            .begin_operation(resources)
            .map_err(map_streaming_error)
    }

    pub(crate) fn record_consumption(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<(), GpuError> {
        self.registry
            .record_consumption(resource_id, generation, true, false)
            .map_err(map_streaming_error)
    }

    pub(crate) fn sync_consumption_count(
        &self,
        resource_id: u64,
        generation: u64,
        count: u64,
    ) -> Result<(), GpuError> {
        self.registry
            .sync_consumption_count(resource_id, generation, count)
            .map_err(map_streaming_error)
    }

    pub(crate) fn request_shutdown(&mut self) -> u32 {
        let released = self.registry.request_shutdown();
        if self.registry.state().shutdown {
            self.slices.clear();
            self.specs.clear();
        }
        released
    }

    pub(crate) fn bound_refs_for_tensor(
        &self,
        tensor_name: &str,
    ) -> Result<Vec<NativeStreamingResourceRef>, GpuError> {
        let mut refs = Vec::new();
        for observation in self.registry.observations() {
            if observation.kind == StreamingResourceKind::Expert
                && observation.bound
                && observation.tensor_name.as_deref() == Some(tensor_name)
            {
                refs.push(NativeStreamingResourceRef::new(
                    observation.resource_id,
                    observation.resource_generation,
                ));
            }
        }
        Ok(refs)
    }

    pub(crate) fn bound_expert_ids(&self, tensor_name: &str) -> Result<Vec<u32>, GpuError> {
        let mut ids = Vec::new();
        for observation in self.registry.observations() {
            if observation.kind == StreamingResourceKind::Expert
                && observation.bound
                && observation.tensor_name.as_deref() == Some(tensor_name)
            {
                if let Some(expert) = observation.expert {
                    ids.push(expert);
                }
            }
        }
        ids.sort_unstable();
        Ok(ids)
    }
}

fn verify_expert_pointer(
    procs: CudaExpertProcs,
    pointer: *mut c_void,
    slice_bytes: u64,
) -> Result<bool, GpuError> {
    let pointers = [pointer];
    let size = usize::try_from(slice_bytes)
        .map_err(|_| GpuError::InvalidArgument("expert slice size exceeds usize".to_string()))?;
    let probe =
        unsafe { (procs.create_expert_buffer)(procs.cuda_ordinal, pointers.as_ptr(), 1, size) };
    if probe.is_null() {
        return Err(GpuError::Internal(format!(
            "native CUDA backend rejected external expert pointer (ordinal {}, {} bytes)",
            procs.cuda_ordinal, slice_bytes
        )));
    }
    let observed = unsafe { (procs.get_expert_ptr)(probe, 0) };
    unsafe { forge_sys::ggml_backend_buffer_free(probe) };
    Ok(observed == pointer)
}

fn map_native_stream_status(operation: &'static str, status: i32, resource_id: u64) -> GpuError {
    if status == forge_sys::stream::OK {
        return GpuError::Internal("unexpected native OK status".to_string());
    }
    map_streaming_error(crate::streaming::map_stream_status(
        operation,
        status,
        resource_id,
    ))
}

fn resolve_procs_for_mapping(mapping: &GpuGgmlDeviceMapping) -> Result<CudaExpertProcs, GpuError> {
    if !mapping.ggml_backend_name.eq_ignore_ascii_case("CUDA")
        || !mapping.ggml_device_name.starts_with("CUDA")
    {
        return Err(GpuError::Unsupported(format!(
            "mapped device {:?} (backend {:?}) is not a CUDA ggml device",
            mapping.ggml_device_name, mapping.ggml_backend_name
        )));
    }
    let cuda_ordinal = mapping
        .ggml_device_name
        .strip_prefix("CUDA")
        .and_then(|digits| digits.parse::<c_int>().ok())
        .ok_or_else(|| {
            GpuError::Unsupported(format!(
                "cannot derive CUDA ordinal from ggml device name {:?}",
                mapping.ggml_device_name
            ))
        })?;
    let device_handle = unsafe { forge_sys::ggml_backend_dev_get(mapping.ggml_device_index) };
    if device_handle.is_null() {
        return Err(GpuError::Unsupported(
            "mapped ggml device handle is unavailable".to_string(),
        ));
    }
    let reg = unsafe { forge_sys::ggml_backend_dev_backend_reg(device_handle) };
    let create_name = CString::new(PROC_CREATE_EXPERT_BUFFER)
        .map_err(|_| GpuError::Internal("invalid native proc name".to_string()))?;
    let ptr_name = CString::new(PROC_GET_EXPERT_PTR)
        .map_err(|_| GpuError::Internal("invalid native proc name".to_string()))?;
    let create_proc =
        unsafe { forge_sys::ggml_backend_reg_get_proc_address(reg, create_name.as_ptr().cast()) };
    let get_proc =
        unsafe { forge_sys::ggml_backend_reg_get_proc_address(reg, ptr_name.as_ptr().cast()) };
    if create_proc.is_null() || get_proc.is_null() {
        return Err(GpuError::Unsupported(format!(
            "native CUDA backend does not expose R12.3 expert procs ({PROC_CREATE_EXPERT_BUFFER}, {PROC_GET_EXPERT_PTR}); rebuild with native patch 0010"
        )));
    }
    // SAFETY: signatures match patch 0010's exported C functions.
    let create_expert_buffer =
        unsafe { std::mem::transmute::<*mut c_void, CreateExpertBufferFn>(create_proc) };
    let get_expert_ptr = unsafe { std::mem::transmute::<*mut c_void, GetExpertPtrFn>(get_proc) };
    Ok(CudaExpertProcs {
        create_expert_buffer,
        get_expert_ptr,
        cuda_ordinal,
    })
}

pub(crate) fn resolve_cuda_expert_procs(
    runtime: &GpuRuntime,
    device: GpuDeviceId,
) -> Result<CudaExpertProcs, GpuError> {
    let integration = runtime.ggml_integration()?;
    let mapping = integration
        .mappings
        .iter()
        .find_map(|state| match state {
            crate::gpu::backend::GpuGgmlDeviceMappingState::Mapped(mapping)
                if mapping.gpu_device == device =>
            {
                Some(mapping)
            }
            _ => None,
        })
        .ok_or_else(|| {
            GpuError::Unsupported(format!(
                "runtime device {} has no mapped ggml CUDA device",
                device.index()
            ))
        })?;
    if !matches!(
        mapping.ggml_device_type,
        crate::device::DeviceType::Gpu | crate::device::DeviceType::Igpu
    ) {
        return Err(GpuError::Unsupported(
            "mapped ggml device is not a CUDA GPU".to_string(),
        ));
    }
    resolve_procs_for_mapping(mapping)
}

struct CachedExpertTensor {
    binding_generation: u64,
    tensor: Tensor,
}

/// Owned CUDA external-expert streaming session using the shared native
/// streaming resource registry.
pub struct GpuExpertStreaming {
    session: GpuGgmlSession,
    store: ExpertStore,
    procs: CudaExpertProcs,
    cached_tensors: ManuallyDrop<BTreeMap<String, CachedExpertTensor>>,
    retirement: GpuSessionRetirement,
    shutdown_complete: bool,
}

impl std::fmt::Debug for GpuExpertStreaming {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GpuExpertStreaming")
            .field("mapping", self.session.mapping())
            .field("backend_name", &self.session.backend_name())
            .field("registered_slices", &self.store.slices.len())
            .field("state", &self.store.state())
            .finish()
    }
}

impl GpuExpertStreaming {
    /// Open a native ggml CUDA expert streaming session for a mapped device.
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
        let buffer_type = session.backend().default_buffer_type().name();
        if !buffer_type.to_ascii_uppercase().starts_with("CUDA") {
            return Err(GpuError::Unsupported(format!(
                "default ggml buffer type {buffer_type:?} is not a CUDA buffer type"
            )));
        }
        let procs = resolve_procs_for_mapping(session.mapping())?;
        Ok(Self {
            session,
            store: ExpertStore::new(),
            procs,
            cached_tensors: ManuallyDrop::new(BTreeMap::new()),
            retirement: GpuSessionRetirement::new(),
            shutdown_complete: false,
        })
    }

    pub fn mapping(&self) -> &GpuGgmlDeviceMapping {
        self.session.mapping()
    }

    pub fn resource_contract(&self) -> &GpuGgmlResourceContract {
        self.session.resource_contract()
    }

    pub fn backend_name(&self) -> &str {
        self.session.backend_name()
    }

    pub fn session(&self) -> &GpuGgmlSession {
        &self.session
    }

    pub fn cuda_ordinal(&self) -> i32 {
        self.procs.cuda_ordinal
    }

    pub fn synchronize(&self) -> Result<GpuGgmlSynchronization, GpuError> {
        self.session.synchronize()
    }

    fn verify_native_pointer(
        &self,
        pointer: *mut c_void,
        slice_bytes: u64,
    ) -> Result<bool, GpuError> {
        verify_expert_pointer(self.procs, pointer, slice_bytes)
    }

    /// Register one external R12.0 CUDA device allocation/view as a routed
    /// expert slice. Metadata and layout are validated before native state is
    /// changed; a native identity probe confirms the buffer API stores the
    /// exact R12.0 device pointer.
    pub fn register_expert_buffer(
        &mut self,
        buffer: GpuBuffer,
        descriptor: GpuExpertBufferDescriptor,
    ) -> Result<NativeStreamingObservation, GpuError> {
        self.session.ensure_session_open()?;
        if !self.session.shares_runtime(&buffer) {
            return Err(GpuError::InvalidArgument(
                "expert buffer belongs to a different R12.0 GPU runtime".to_string(),
            ));
        }
        let prepared = prepare_expert_slice(&buffer, &descriptor)?;
        if prepared.info.device != self.session.mapping().gpu_device {
            return Err(GpuError::InvalidArgument(format!(
                "expert buffer device {} does not match mapped session device {}",
                prepared.info.device.index(),
                self.session.mapping().gpu_device.index()
            )));
        }
        let (_base, _len, device_index) = buffer.native_device_pointer()?;
        if device_index != self.session.mapping().gpu_device.index() {
            return Err(GpuError::InvalidArgument(format!(
                "expert buffer native device {} does not match mapped device {}",
                device_index,
                self.session.mapping().gpu_device.index()
            )));
        }
        if let Some(existing) = self.store.tensor_spec(&prepared.tensor_spec.tensor_name) {
            if existing != &prepared.tensor_spec {
                return Err(GpuError::InvalidArgument(format!(
                    "expert tensor {:?} metadata mismatch",
                    prepared.tensor_spec.tensor_name
                )));
            }
        }
        let verified = self.verify_native_pointer(prepared.device_pointer, prepared.slice_bytes)?;
        if !verified {
            return Err(GpuError::Internal(
                "native CUDA expert buffer did not retain the exact R12.0 device pointer"
                    .to_string(),
            ));
        }
        let evidence = NativeBindingEvidence {
            direct_pointer_binding_verified: true,
            bound_backend_name: Some(self.session.backend_name().to_string()),
        };
        self.cached_tensors.clear();
        self.store
            .validate_and_register(buffer, &descriptor, prepared, evidence)
    }

    fn build_bound_tensor(
        &self,
        tensor_name: &str,
        spec: &ExpertTensorSpec,
        bound: &BoundExpertTable,
    ) -> Result<Tensor, GpuError> {
        let n_expert = usize::try_from(spec.n_expert)
            .map_err(|_| GpuError::InvalidArgument("expert count exceeds usize".to_string()))?;
        let total_bytes = spec
            .slice_bytes
            .checked_mul(spec.n_expert as u64)
            .ok_or_else(|| GpuError::InvalidArgument("expert tensor byte overflow".to_string()))?;
        let virtual_size = total_bytes
            .checked_add(1 << 20)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| {
                GpuError::InvalidArgument("expert tensor virtual size overflow".to_string())
            })?;
        let mut pointers = vec![std::ptr::null_mut::<c_void>(); n_expert];
        let mut retentions = Vec::with_capacity(bound.len());
        for (expert, (_, pointer, retention)) in bound {
            let index = usize::try_from(*expert)
                .map_err(|_| GpuError::InvalidArgument("expert index exceeds usize".to_string()))?;
            if index >= n_expert {
                return Err(GpuError::InvalidState(format!(
                    "bound expert {expert} is outside n_expert {}",
                    spec.n_expert
                )));
            }
            pointers[index] = *pointer;
            retentions.push(retention.clone());
        }
        let raw = unsafe {
            (self.procs.create_expert_buffer)(
                self.procs.cuda_ordinal,
                pointers.as_ptr(),
                n_expert,
                virtual_size,
            )
        };
        if raw.is_null() {
            return Err(GpuError::Internal(format!(
                "native CUDA backend rejected external expert table for {tensor_name:?}"
            )));
        }
        for (index, expected) in pointers.iter().enumerate() {
            let observed = unsafe { (self.procs.get_expert_ptr)(raw, index) };
            if observed != *expected {
                unsafe { forge_sys::ggml_backend_buffer_free(raw) };
                return Err(GpuError::Internal(format!(
                    "native CUDA expert pointer table mismatch for {tensor_name:?} expert {index}"
                )));
            }
        }
        unsafe {
            forge_sys::ggml_backend_buffer_set_usage(raw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }
        let shape = [spec.shape[0], spec.shape[1], n_expert];
        let tensor = match Tensor::from_external_device_buffer_with_retentions(
            self.session.backend(),
            spec.dtype,
            &shape,
            raw,
            retentions,
        ) {
            Ok(tensor) => tensor,
            Err(error) => return Err(GpuError::Internal(error.to_string())),
        };
        let _ = tensor.set_name(&format!("{tensor_name}#external"));
        Ok(tensor)
    }

    /// Atomically replace the complete bound expert group for `tensor_name`
    /// with `resources`. All references must be registered Expert resources
    /// of this tensor; stale generations or bad members leave the previous
    /// binding state untouched.
    pub fn bind_expert_group(
        &mut self,
        tensor_name: &str,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, GpuError> {
        self.session.ensure_session_open()?;
        let outcome = self.store.bind_expert_group_replacing(
            tensor_name,
            resources,
            expected_binding_generation,
        )?;
        self.cached_tensors.clear();
        Ok(outcome)
    }

    /// Unbind a group of expert resources atomically.
    pub fn unbind_expert_group(
        &mut self,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, GpuError> {
        self.session.ensure_session_open()?;
        let outcome = self
            .store
            .unbind_group(resources, expected_binding_generation)?;
        self.cached_tensors.clear();
        Ok(outcome)
    }

    /// Currently bound expert ids for one routed tensor.
    pub fn bound_expert_ids(&self, tensor_name: &str) -> Result<Vec<u32>, GpuError> {
        self.store.bound_expert_ids(tensor_name)
    }

    /// Acquire a shared-read lease on one registered expert slice.
    pub fn acquire_read_lease(
        &self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<NativeStreamingLease, GpuError> {
        self.session.ensure_session_open()?;
        self.store
            .acquire_read_lease(resource_id, resource_generation)
    }

    /// Acquire an in-flight operation token covering expert resources.
    pub fn acquire_operation_lease(
        &self,
        resources: &[NativeStreamingResourceRef],
    ) -> Result<NativeStreamingOperationLease, GpuError> {
        self.session.ensure_session_open()?;
        self.store.acquire_operation_lease(resources)
    }

    /// Execute a real native CUDA version of ggml `MUL_MAT_ID` for one routed
    /// tensor using the currently bound external expert group.
    ///
    /// `activation` must be contiguous F32 with shape `[K, 1, n_tokens]`
    /// (normalized to `[K]` when `n_tokens == 1`); `ids` is token-major
    /// `[n_tokens][n_expert_used]` with values `< n_expert`. Every selected
    /// expert id must be bound; missing/stale experts fail explicitly before
    /// native execution. Counter increments happen only after kernel success.
    pub fn mul_mat_id_selected(
        &mut self,
        tensor_name: &str,
        activation: &Tensor,
        ids: &[i32],
        n_expert_used: usize,
    ) -> Result<Tensor, GpuError> {
        self.session.ensure_session_open()?;
        let (spec, bound) = self.store.bound_table_inputs(tensor_name)?;
        if !activation.belongs_to_backend(self.session.backend()) {
            return Err(GpuError::InvalidArgument(
                "activation tensor belongs to a different ggml backend than the expert session"
                    .to_string(),
            ));
        }
        if activation.dtype() != DType::F32 || !activation.is_contiguous() {
            return Err(GpuError::Unsupported(
                "MUL_MAT_ID activation must be contiguous F32".to_string(),
            ));
        }
        let activation_shape = activation.shape();
        let n_tokens = match activation_shape {
            [k] if *k == spec.shape[0] => 1usize,
            [k, 1, n_tokens] if *k == spec.shape[0] && *n_tokens > 0 => *n_tokens,
            _ => {
                return Err(GpuError::Unsupported(format!(
                    "MUL_MAT_ID activation shape {:?} is unsupported; expected [{}, 1, n_tokens] (or [{}] for one token)",
                    activation_shape, spec.shape[0], spec.shape[0]
                )))
            }
        };
        if n_expert_used == 0 || n_expert_used > spec.n_expert as usize {
            return Err(GpuError::InvalidArgument(format!(
                "n_expert_used {n_expert_used} is outside 1..={}",
                spec.n_expert
            )));
        }
        let expected_ids = n_expert_used
            .checked_mul(n_tokens)
            .ok_or_else(|| GpuError::InvalidArgument("ids count overflow".to_string()))?;
        if ids.len() != expected_ids {
            return Err(GpuError::InvalidArgument(format!(
                "ids has {} entries but n_expert_used*n_tokens is {expected_ids}",
                ids.len()
            )));
        }
        let mut selected = BTreeMap::new();
        for token in 0..n_tokens {
            let mut token_experts = std::collections::BTreeSet::new();
            for used in 0..n_expert_used {
                let id = ids[token * n_expert_used + used];
                if id < 0 || id as u32 >= spec.n_expert {
                    return Err(GpuError::InvalidArgument(format!(
                        "selected expert id {id} is outside 0..{}",
                        spec.n_expert
                    )));
                }
                if !token_experts.insert(id) {
                    return Err(GpuError::InvalidArgument(format!(
                        "MUL_MAT_ID selected expert {id} appears more than once for token {token}"
                    )));
                }
            }
        }
        for &id in ids {
            let expert = id as u32;
            let Some((reference, _, _)) = bound.get(&expert) else {
                return Err(GpuError::InvalidState(format!(
                    "selected expert {expert} is not bound for tensor {tensor_name:?}"
                )));
            };
            selected.insert(expert, *reference);
        }
        let selected_refs: Vec<NativeStreamingResourceRef> = selected.into_values().collect();
        let operation = self.store.acquire_operation_lease(&selected_refs)?;
        let mut read_leases = Vec::with_capacity(selected_refs.len());
        for reference in &selected_refs {
            match self
                .store
                .acquire_read_lease(reference.resource_id, reference.resource_generation)
            {
                Ok(lease) => read_leases.push(lease),
                Err(error) => {
                    return Err(GpuError::Internal(format!(
                        "failed to acquire read lease for selected expert {}: {error}",
                        reference.resource_id
                    )));
                }
            }
        }
        let binding_generation = self.store.state().binding_generation;
        let needs_build = self
            .cached_tensors
            .get(tensor_name)
            .is_none_or(|cached| cached.binding_generation != binding_generation);
        if needs_build {
            let tensor = self.build_bound_tensor(tensor_name, &spec, &bound)?;
            self.cached_tensors.insert(
                tensor_name.to_string(),
                CachedExpertTensor {
                    binding_generation,
                    tensor,
                },
            );
            // Any other tensor's cached table also belongs to the old binding
            // generation; drop stale entries to avoid retaining stale payloads.
            self.cached_tensors.retain(|name, cached| {
                name == tensor_name || cached.binding_generation == binding_generation
            });
        }
        let weights = &self
            .cached_tensors
            .get(tensor_name)
            .ok_or_else(|| GpuError::Internal("cached expert tensor missing".to_string()))?
            .tensor;
        let ids_tensor = Tensor::from_i32(self.session.backend(), &[n_expert_used, n_tokens], ids)
            .map_err(|error| GpuError::Internal(error.to_string()))?;
        let output = crate::runtime::mul_mat_id(weights, activation, &ids_tensor)
            .map_err(|error| GpuError::Internal(error.to_string()))?;
        for reference in &selected_refs {
            self.store
                .record_consumption(reference.resource_id, reference.resource_generation)?;
        }
        drop(read_leases);
        drop(operation);
        Ok(output)
    }

    /// Asynchronous variant of [`Self::mul_mat_id_selected`]. The returned
    /// handle owns the output tensor, selected-expert operation/read leases and
    /// retained inputs until its completion fence is observed; no global
    /// backend synchronization is performed.
    pub fn mul_mat_id_selected_async(
        &mut self,
        tensor_name: &str,
        activation: &Tensor,
        ids: &[i32],
        n_expert_used: usize,
    ) -> Result<GpuAsyncTensor, GpuError> {
        self.session.ensure_session_open()?;
        let (spec, bound) = self.store.bound_table_inputs(tensor_name)?;
        if !activation.belongs_to_backend(self.session.backend()) {
            return Err(GpuError::InvalidArgument(
                "activation tensor belongs to a different ggml backend than the expert session"
                    .to_string(),
            ));
        }
        if activation.dtype() != DType::F32 || !activation.is_contiguous() {
            return Err(GpuError::Unsupported(
                "MUL_MAT_ID activation must be contiguous F32".to_string(),
            ));
        }
        let activation_shape = activation.shape();
        let n_tokens = match activation_shape {
            [k] if *k == spec.shape[0] => 1usize,
            [k, 1, n_tokens] if *k == spec.shape[0] && *n_tokens > 0 => *n_tokens,
            _ => {
                return Err(GpuError::Unsupported(format!(
                    "MUL_MAT_ID activation shape {:?} is unsupported; expected [{}, 1, n_tokens] (or [{}] for one token)",
                    activation_shape, spec.shape[0], spec.shape[0]
                )))
            }
        };
        if n_expert_used == 0 || n_expert_used > spec.n_expert as usize {
            return Err(GpuError::InvalidArgument(format!(
                "n_expert_used {n_expert_used} is outside 1..={}",
                spec.n_expert
            )));
        }
        let expected_ids = n_expert_used
            .checked_mul(n_tokens)
            .ok_or_else(|| GpuError::InvalidArgument("ids count overflow".to_string()))?;
        if ids.len() != expected_ids {
            return Err(GpuError::InvalidArgument(format!(
                "ids has {} entries but n_expert_used*n_tokens is {expected_ids}",
                ids.len()
            )));
        }
        let mut selected = BTreeMap::new();
        for token in 0..n_tokens {
            let mut token_experts = std::collections::BTreeSet::new();
            for used in 0..n_expert_used {
                let id = ids[token * n_expert_used + used];
                if id < 0 || id as u32 >= spec.n_expert {
                    return Err(GpuError::InvalidArgument(format!(
                        "selected expert id {id} is outside 0..{}",
                        spec.n_expert
                    )));
                }
                if !token_experts.insert(id) {
                    return Err(GpuError::InvalidArgument(format!(
                        "MUL_MAT_ID selected expert {id} appears more than once for token {token}"
                    )));
                }
            }
        }
        for &id in ids {
            let expert = id as u32;
            let Some((reference, _, _)) = bound.get(&expert) else {
                return Err(GpuError::InvalidState(format!(
                    "selected expert {expert} is not bound for tensor {tensor_name:?}"
                )));
            };
            selected.insert(expert, *reference);
        }
        let selected_refs: Vec<NativeStreamingResourceRef> = selected.into_values().collect();
        let operation_lease = self.store.acquire_operation_lease(&selected_refs)?;
        let mut read_leases = Vec::with_capacity(selected_refs.len());
        for reference in &selected_refs {
            match self
                .store
                .acquire_read_lease(reference.resource_id, reference.resource_generation)
            {
                Ok(lease) => read_leases.push(lease),
                Err(error) => {
                    return Err(GpuError::Internal(format!(
                        "failed to acquire read lease for selected expert {}: {error}",
                        reference.resource_id
                    )));
                }
            }
        }
        let binding_generation = self.store.state().binding_generation;
        let needs_build = self
            .cached_tensors
            .get(tensor_name)
            .is_none_or(|cached| cached.binding_generation != binding_generation);
        if needs_build {
            let tensor = self.build_bound_tensor(tensor_name, &spec, &bound)?;
            self.cached_tensors.insert(
                tensor_name.to_string(),
                CachedExpertTensor {
                    binding_generation,
                    tensor,
                },
            );
            self.cached_tensors.retain(|name, cached| {
                name == tensor_name || cached.binding_generation == binding_generation
            });
        }
        let weights = &self
            .cached_tensors
            .get(tensor_name)
            .ok_or_else(|| GpuError::Internal("cached expert tensor missing".to_string()))?
            .tensor;
        let ids_tensor = Tensor::from_i32(self.session.backend(), &[n_expert_used, n_tokens], ids)
            .map_err(|error| GpuError::Internal(error.to_string()))?;
        let output = match crate::runtime::mul_mat_id_async(weights, activation, &ids_tensor) {
            Ok(output) => output,
            Err(error) => return Err(GpuError::Internal(error.to_string())),
        };
        let fence = match record_completion_or_drain(&self.session) {
            Ok(fence) => fence,
            Err(error) => {
                // Kernel work is queued; retain every local owner on an
                // unproven completion instead of freeing it while in flight.
                std::mem::forget(operation_lease);
                std::mem::forget(read_leases);
                std::mem::forget(ids_tensor);
                std::mem::forget(output);
                return Err(error);
            }
        };
        let retained = vec![
            activation.clone_handle(),
            ids_tensor.clone_handle(),
            weights.clone_handle(),
            output.clone_handle(),
        ];
        // Consumption is recorded by the operation lease only when the
        // completion fence proves the kernel finished; there is no fallible
        // accounting step after the fence is established.
        let operation = GpuAsyncOperation::new(fence, vec![operation_lease], read_leases, retained)
            .with_completion_consumption()
            .with_retirement_association(Some(self.retirement.association()));
        Ok(GpuAsyncTensor::new(output, operation))
    }

    /// Release one expert slice. Active registry entry/binding is removed
    /// immediately; payload destruction is deferred while outputs/leases hold it.
    pub fn release_expert_resource(
        &mut self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<NativeStreamingReleaseOutcome, GpuError> {
        self.session.ensure_session_open()?;
        self.cached_tensors.clear();
        self.store.release(resource_id, resource_generation)
    }

    /// Request release and retain an exact-generation completion handle.
    pub fn release_expert_resource_with_completion(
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
            .store
            .released_outcome(resource_id, resource_generation)
            .is_some()
        {
            let completion = self
                .store
                .release_completion(resource_id, resource_generation)?;
            let outcome = self
                .store
                .released_outcome(resource_id, resource_generation)
                .ok_or_else(|| GpuError::Internal("released outcome disappeared".to_string()))?;
            return Ok((outcome, completion));
        }
        self.cached_tensors.clear();
        self.store
            .release_with_completion(resource_id, resource_generation)
    }

    pub fn release_completion(
        &self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<NativeStreamingReleaseCompletion, GpuError> {
        self.session.ensure_session_open()?;
        self.store
            .release_completion(resource_id, resource_generation)
    }

    pub fn resource_observation(
        &self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<NativeStreamingObservation, GpuError> {
        self.store.observation(resource_id, resource_generation)
    }

    pub fn resources(&self) -> Vec<NativeStreamingObservation> {
        self.store.observations()
    }

    pub fn state(&self) -> NativeStreamingState {
        self.store.state()
    }

    /// Bounded safety observation for this expert streaming session.
    pub fn safety_observation(&self) -> GpuStreamingSafetyObservation {
        let mut observation = self.store.registry.safety_observation();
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

    /// Safety observation for one expert resource id/generation.
    pub fn resource_safety(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<GpuResourceSafetyObservation, GpuError> {
        self.store
            .registry
            .resource_safety(resource_id, generation)
            .map_err(map_streaming_error)
    }

    /// Retirement state of handles created by this session and retired
    /// through any owner-thread retirement queue. Fails on a foreign thread.
    pub fn retirement_observation(&self) -> Result<GpuSessionRetirementObservation, GpuError> {
        self.retirement.observation()
    }

    /// Try to shut down the expert session in place without consuming it.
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
                "expert streaming session is already shut down".to_string(),
            ));
        }
        self.retirement.check_shutdown_gate()?;
        if self.safety_observation().health != GpuScopeHealth::Healthy {
            return Err(GpuError::Busy(
                "expert streaming session is quarantined; process restart required".to_string(),
            ));
        }
        self.session.ensure_session_open()?;
        self.session.synchronize()?;
        let _ = self.store.request_shutdown();
        self.cached_tensors.clear();
        self.shutdown_complete = true;
        Ok(self.store.state())
    }

    pub fn shutdown(mut self) -> Result<NativeStreamingState, GpuError> {
        self.try_shutdown()
    }
}

impl Drop for GpuExpertStreaming {
    fn drop(&mut self) {
        if self.shutdown_complete {
            return;
        }
        if self.safety_observation().health != GpuScopeHealth::Healthy {
            return;
        }
        let _ = self.session.synchronize();
        let _ = self.store.request_shutdown();
        self.cached_tensors.clear();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NativeGroupTransactionOutcome {
    bound_count: u64,
    replaced_count: u64,
    removed_count: u64,
    copied_bytes: u64,
}

trait ExpertBindingBackend {
    fn bind(
        &self,
        raw_ctx: *mut forge_sys::llama_context,
        reference: NativeStreamingResourceRef,
    ) -> Result<(), GpuError>;
    fn unbind(
        &self,
        raw_ctx: *mut forge_sys::llama_context,
        reference: NativeStreamingResourceRef,
    ) -> Result<(), GpuError>;

    /// Whether `bind_expert_group` / `unbind_expert_group` are single native
    /// transactions that either fully succeed or leave native state untouched.
    fn supports_atomic_group_transaction(&self) -> bool {
        false
    }

    fn bind_expert_group(
        &self,
        _raw_ctx: *mut forge_sys::llama_context,
        _tensor_name: &str,
        _resources: &[NativeStreamingResourceRef],
    ) -> Result<Option<NativeGroupTransactionOutcome>, GpuError> {
        Err(GpuError::Internal(
            "expert binding backend does not implement native group transactions".to_string(),
        ))
    }

    fn unbind_expert_group(
        &self,
        _raw_ctx: *mut forge_sys::llama_context,
        _tensor_name: &str,
        _resources: &[NativeStreamingResourceRef],
    ) -> Result<Option<NativeGroupTransactionOutcome>, GpuError> {
        Err(GpuError::Internal(
            "expert binding backend does not implement native group transactions".to_string(),
        ))
    }
}

struct NativeModelBindingBackend;

fn native_stream_bind(
    raw_ctx: *mut forge_sys::llama_context,
    reference: NativeStreamingResourceRef,
) -> Result<(), GpuError> {
    let native_ref = forge_sys::llama_stream_resource_ref {
        resource_id: reference.resource_id,
        generation: reference.resource_generation,
        kind: forge_sys::stream::RESOURCE_EXPERT,
        reserved: 0,
    };
    let mut out = forge_sys::llama_stream_bind_result::default();
    let status =
        unsafe { forge_sys::llama_context_stream_bind_resource(raw_ctx, &native_ref, 0, &mut out) };
    if status == forge_sys::stream::OK {
        Ok(())
    } else {
        Err(map_native_stream_status(
            "bind_expert_group",
            status,
            reference.resource_id,
        ))
    }
}

fn native_stream_unbind(
    raw_ctx: *mut forge_sys::llama_context,
    reference: NativeStreamingResourceRef,
) -> Result<(), GpuError> {
    let native_ref = forge_sys::llama_stream_resource_ref {
        resource_id: reference.resource_id,
        generation: reference.resource_generation,
        kind: forge_sys::stream::RESOURCE_EXPERT,
        reserved: 0,
    };
    let mut out = forge_sys::llama_stream_bind_result::default();
    let status = unsafe {
        forge_sys::llama_context_stream_unbind_resource(raw_ctx, &native_ref, 0, &mut out)
    };
    if status == forge_sys::stream::OK {
        Ok(())
    } else {
        Err(map_native_stream_status(
            "unbind_expert_group",
            status,
            reference.resource_id,
        ))
    }
}

fn native_stream_group_refs(
    resources: &[NativeStreamingResourceRef],
) -> Vec<forge_sys::llama_stream_resource_ref> {
    resources
        .iter()
        .map(|reference| forge_sys::llama_stream_resource_ref {
            resource_id: reference.resource_id,
            generation: reference.resource_generation,
            kind: forge_sys::stream::RESOURCE_EXPERT,
            reserved: 0,
        })
        .collect()
}

fn native_group_outcome(
    out: &forge_sys::llama_stream_bind_result,
) -> NativeGroupTransactionOutcome {
    NativeGroupTransactionOutcome {
        bound_count: out.bound_count,
        replaced_count: out.replaced_count,
        removed_count: out.removed_count,
        copied_bytes: out.copied_bytes,
    }
}

fn native_stream_bind_expert_group(
    raw_ctx: *mut forge_sys::llama_context,
    tensor_name: &str,
    resources: &[NativeStreamingResourceRef],
) -> Result<Option<NativeGroupTransactionOutcome>, GpuError> {
    if resources.is_empty() {
        return Err(GpuError::InvalidArgument(
            "expert group transaction requires at least one resource".to_string(),
        ));
    }
    let name = CString::new(tensor_name).map_err(|_| {
        GpuError::InvalidArgument("tensor name contains an interior NUL".to_string())
    })?;
    let native_refs = native_stream_group_refs(resources);
    let mut out = forge_sys::llama_stream_bind_result::default();
    let status = unsafe {
        forge_sys::llama_context_stream_bind_expert_group(
            raw_ctx,
            name.as_ptr(),
            native_refs.as_ptr(),
            native_refs.len(),
            0,
            &mut out,
        )
    };
    if status != forge_sys::stream::OK {
        return Err(map_native_stream_status(
            "bind_expert_group",
            status,
            resources
                .first()
                .map_or(0, |reference| reference.resource_id),
        ));
    }
    Ok(Some(native_group_outcome(&out)))
}

fn native_stream_unbind_expert_group(
    raw_ctx: *mut forge_sys::llama_context,
    tensor_name: &str,
    resources: &[NativeStreamingResourceRef],
) -> Result<Option<NativeGroupTransactionOutcome>, GpuError> {
    if resources.is_empty() {
        return Err(GpuError::InvalidArgument(
            "expert group transaction requires at least one resource".to_string(),
        ));
    }
    let name = CString::new(tensor_name).map_err(|_| {
        GpuError::InvalidArgument("tensor name contains an interior NUL".to_string())
    })?;
    let native_refs = native_stream_group_refs(resources);
    let mut out = forge_sys::llama_stream_bind_result::default();
    let status = unsafe {
        forge_sys::llama_context_stream_unbind_expert_group(
            raw_ctx,
            name.as_ptr(),
            native_refs.as_ptr(),
            native_refs.len(),
            0,
            &mut out,
        )
    };
    if status != forge_sys::stream::OK {
        return Err(map_native_stream_status(
            "unbind_expert_group",
            status,
            resources
                .first()
                .map_or(0, |reference| reference.resource_id),
        ));
    }
    Ok(Some(native_group_outcome(&out)))
}

impl ExpertBindingBackend for NativeModelBindingBackend {
    fn bind(
        &self,
        raw_ctx: *mut forge_sys::llama_context,
        reference: NativeStreamingResourceRef,
    ) -> Result<(), GpuError> {
        native_stream_bind(raw_ctx, reference)
    }

    fn unbind(
        &self,
        raw_ctx: *mut forge_sys::llama_context,
        reference: NativeStreamingResourceRef,
    ) -> Result<(), GpuError> {
        native_stream_unbind(raw_ctx, reference)
    }

    fn supports_atomic_group_transaction(&self) -> bool {
        true
    }

    fn bind_expert_group(
        &self,
        raw_ctx: *mut forge_sys::llama_context,
        tensor_name: &str,
        resources: &[NativeStreamingResourceRef],
    ) -> Result<Option<NativeGroupTransactionOutcome>, GpuError> {
        native_stream_bind_expert_group(raw_ctx, tensor_name, resources)
    }

    fn unbind_expert_group(
        &self,
        raw_ctx: *mut forge_sys::llama_context,
        tensor_name: &str,
        resources: &[NativeStreamingResourceRef],
    ) -> Result<Option<NativeGroupTransactionOutcome>, GpuError> {
        native_stream_unbind_expert_group(raw_ctx, tensor_name, resources)
    }
}

#[derive(Default)]
struct RollbackFailures {
    failures: Vec<String>,
}

impl RollbackFailures {
    fn native(
        &mut self,
        operation: &str,
        reference: NativeStreamingResourceRef,
        result: Result<(), GpuError>,
    ) {
        if let Err(error) = result {
            self.failures.push(format!(
                "{operation} for resource {} generation {}: {error}",
                reference.resource_id, reference.resource_generation
            ));
        }
    }

    fn rust(&mut self, operation: &str, result: Result<(), GpuError>) {
        if let Err(error) = result {
            self.failures.push(format!("{operation}: {error}"));
        }
    }
}

/// Model/context-scoped CUDA expert resource state used by [`Context`] real
/// inference streaming. It reuses the same `ExpertStore` and native CUDA
/// pointer-table contract as the standalone `GpuExpertStreaming` session.
pub(crate) struct ContextGpuExpertStreaming {
    store: ExpertStore,
    runtime_owner: Option<std::sync::Arc<crate::gpu::RuntimeInner>>,
    device: GpuDeviceId,
    procs: CudaExpertProcs,
    backend_name: String,
}

impl ContextGpuExpertStreaming {
    pub(crate) fn new(runtime: &GpuRuntime, device: GpuDeviceId) -> Result<Self, GpuError> {
        if runtime.is_shutdown() {
            return Err(GpuError::Shutdown);
        }
        let _ = runtime.driver_info()?;
        let procs = resolve_cuda_expert_procs(runtime, device)?;
        Ok(Self {
            store: ExpertStore::new(),
            runtime_owner: Some(runtime.owner_inner()),
            device,
            procs,
            backend_name: format!("CUDA{}", procs.cuda_ordinal),
        })
    }

    pub(crate) fn device(&self) -> GpuDeviceId {
        self.device
    }

    fn runtime_handle(&self) -> Result<GpuRuntime, GpuError> {
        let owner = self.runtime_owner.as_ref().ok_or_else(|| {
            GpuError::InvalidState("context GPU expert runtime owner is unavailable".to_string())
        })?;
        Ok(GpuRuntime::from_inner(std::sync::Arc::clone(owner)))
    }

    /// Allocate one R12.0 device-local buffer on this expert session's device.
    pub(crate) fn allocate_device_buffer(&self, byte_len: u64) -> Result<GpuBuffer, GpuError> {
        if byte_len == 0 {
            return Err(GpuError::InvalidArgument(
                "expert device allocation must be non-empty".to_string(),
            ));
        }
        self.runtime_handle()?
            .allocate_device(self.device, byte_len)
    }

    /// Synchronously upload host bytes into a device-local R12.0 buffer that
    /// belongs to this session's runtime/device. The caller remains the owner
    /// of `target`; this helper creates temporary pinned host staging, submits
    /// one targeted H2D transfer on the runtime default stream and waits for
    /// that transfer only (no global device/backend synchronization).
    pub(crate) fn upload_host_bytes(
        &mut self,
        target: &GpuBuffer,
        offset: u64,
        bytes: &[u8],
    ) -> Result<GpuExpertUploadReport, GpuError> {
        if bytes.is_empty() {
            return Err(GpuError::InvalidArgument(
                "expert host upload must be non-empty".to_string(),
            ));
        }
        if target.device() != self.device {
            return Err(GpuError::InvalidArgument(format!(
                "expert upload target device {} does not match expert session device {}",
                target.device().index(),
                self.device.index()
            )));
        }
        let owner = self.runtime_owner.as_ref().ok_or_else(|| {
            GpuError::InvalidState("context GPU expert runtime owner is unavailable".to_string())
        })?;
        if !target.belongs_to_runtime(owner) {
            return Err(GpuError::InvalidArgument(
                "expert upload target belongs to a different R12.0 GPU runtime".to_string(),
            ));
        }
        let info = target.info()?;
        if info.placement != GpuMemoryPlacement::DeviceLocal {
            return Err(GpuError::Unsupported(format!(
                "expert upload target must be device-local; got {:?}",
                info.placement
            )));
        }
        if info.access != GpuMemoryAccess::ReadWrite {
            return Err(GpuError::Unsupported(
                "expert upload target must be a writable device buffer".to_string(),
            ));
        }
        let byte_len = bytes.len() as u64;
        let end = offset
            .checked_add(byte_len)
            .ok_or_else(|| GpuError::InvalidArgument("expert upload range overflow".to_string()))?;
        if end > info.byte_length {
            return Err(GpuError::SizeMismatch(format!(
                "expert upload range [{}..{}) exceeds target length {}",
                offset, end, info.byte_length
            )));
        }
        let runtime = GpuRuntime::from_inner(std::sync::Arc::clone(owner));
        let mut staging = runtime.allocate_host_pinned(self.device, byte_len)?;
        staging.write_host(0, bytes)?;
        let stream = runtime.default_stream(self.device)?;
        let transfer = runtime.submit_transfer(
            &stream,
            GpuTransferRequest::between(&staging, 0, target, offset, byte_len),
        )?;
        let report = transfer.wait()?;
        drop(transfer);
        if !report.completed || report.byte_length != byte_len {
            return Err(GpuError::Internal(
                "expert host upload transfer did not complete with the requested length"
                    .to_string(),
            ));
        }
        staging.release()?;
        Ok(GpuExpertUploadReport {
            contract_version: CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION,
            device: self.device,
            offset,
            byte_length: byte_len,
            host_staging_bytes: byte_len,
            stream_wait_ns: report.wait_ns,
        })
    }

    pub(crate) fn begin_provider_expert_upload(
        &mut self,
        session_device: GpuDeviceId,
        target: &GpuBuffer,
        offset: u64,
        bytes: &[u8],
    ) -> Result<crate::gpu::expert_demand::GpuExpertPendingUpload, GpuError> {
        if bytes.is_empty() {
            return Err(GpuError::InvalidArgument(
                "expert provider upload must be non-empty".to_string(),
            ));
        }
        if target.device() != session_device || target.device() != self.device {
            return Err(GpuError::InvalidArgument(format!(
                "expert provider upload target device {} does not match expert session device {}",
                target.device().index(),
                self.device.index()
            )));
        }
        let owner = self.runtime_owner.as_ref().ok_or_else(|| {
            GpuError::InvalidState("context GPU expert runtime owner is unavailable".to_string())
        })?;
        if !target.belongs_to_runtime(owner) {
            return Err(GpuError::InvalidArgument(
                "expert provider upload target belongs to a different R12.0 GPU runtime"
                    .to_string(),
            ));
        }
        let info = target.info()?;
        if info.placement != GpuMemoryPlacement::DeviceLocal {
            return Err(GpuError::Unsupported(format!(
                "expert provider upload target must be device-local; got {:?}",
                info.placement
            )));
        }
        if info.access != GpuMemoryAccess::ReadWrite {
            return Err(GpuError::Unsupported(
                "expert provider upload target must be a writable device buffer".to_string(),
            ));
        }
        if info.view_count != 0 || !info.release_eligible {
            return Err(GpuError::Busy(
                "expert provider upload target has active views or operations".to_string(),
            ));
        }
        let byte_len = bytes.len() as u64;
        let end = offset.checked_add(byte_len).ok_or_else(|| {
            GpuError::InvalidArgument("expert provider upload range overflow".to_string())
        })?;
        if end > info.byte_length {
            return Err(GpuError::SizeMismatch(format!(
                "expert provider upload range [{}..{}) exceeds target length {}",
                offset, end, info.byte_length
            )));
        }
        let runtime = GpuRuntime::from_inner(std::sync::Arc::clone(owner));
        let mut staging = runtime.allocate_host_pinned(self.device, byte_len)?;
        if let Err(error) = staging.write_host(0, bytes) {
            let _ = staging.release();
            return Err(error);
        }
        let job = match runtime.submit_expert_transfer(&staging, 0, target, offset, byte_len) {
            Ok(job) => job,
            Err(error) => {
                let fatal = matches!(
                    error,
                    GpuError::Cuda(_)
                        | GpuError::DeviceUnavailable(_)
                        | GpuError::DeviceNotInitialized(_)
                        | GpuError::Internal(_)
                ) || crate::process_safety_observation().restart_required;
                if fatal {
                    // Provider submission may have latched/retained ownership;
                    // never run destructors on a potentially referenced source.
                    std::mem::forget(staging);
                } else {
                    let _ = staging.release();
                }
                return Err(error);
            }
        };
        Ok(crate::gpu::expert_demand::GpuExpertPendingUpload {
            source: Some(staging),
            job: Some(job),
            device: self.device,
            offset,
            byte_length: byte_len,
            host_staging_bytes: byte_len,
        })
    }

    pub(crate) fn unbind_expert_buffer(
        &mut self,
        raw_ctx: *mut forge_sys::llama_context,
        resource_id: u64,
        resource_generation: u64,
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, GpuError> {
        let observation = self.store.observation(resource_id, resource_generation)?;
        if !observation.bound {
            return Err(GpuError::InvalidState(format!(
                "expert resource {resource_id} is not bound"
            )));
        }
        let tensor_name = observation.tensor_name.ok_or_else(|| {
            GpuError::InvalidState(format!(
                "bound expert resource {resource_id} is missing its tensor name"
            ))
        })?;
        self.unbind_expert_group(
            raw_ctx,
            &tensor_name,
            &[NativeStreamingResourceRef::new(
                resource_id,
                resource_generation,
            )],
            expected_binding_generation,
        )
    }

    pub(crate) fn register_expert_buffer(
        &mut self,
        raw_ctx: *mut forge_sys::llama_context,
        buffer: GpuBuffer,
        descriptor: GpuExpertBufferDescriptor,
    ) -> Result<NativeStreamingObservation, GpuError> {
        if raw_ctx.is_null() {
            return Err(GpuError::InvalidArgument("null llama context".to_string()));
        }
        if let Some(owner) = &self.runtime_owner {
            if !buffer.belongs_to_runtime(owner) {
                return Err(GpuError::InvalidArgument(
                    "expert buffer belongs to a different R12.0 GPU runtime than earlier resources"
                        .to_string(),
                ));
            }
        }
        let prepared = prepare_expert_slice(&buffer, &descriptor)?;
        if prepared.info.device != self.device {
            return Err(GpuError::InvalidArgument(format!(
                "expert buffer device {} does not match context streaming device {}",
                prepared.info.device.index(),
                self.device.index()
            )));
        }
        let (_base, _len, device_index) = buffer.native_device_pointer()?;
        if device_index != self.device.index() {
            return Err(GpuError::InvalidArgument(format!(
                "expert buffer native device {} does not match context streaming device {}",
                device_index,
                self.device.index()
            )));
        }
        if let Some(existing) = self.store.tensor_spec(&prepared.tensor_spec.tensor_name) {
            if existing != &prepared.tensor_spec {
                return Err(GpuError::InvalidArgument(format!(
                    "expert tensor {:?} metadata mismatch",
                    prepared.tensor_spec.tensor_name
                )));
            }
        }
        // Complete every fallible Rust-side check before any native registration
        // so native and Rust ownership can never diverge on a validation error.
        let resource_descriptor = self.store.validate_registration(&descriptor, &prepared)?;
        if !verify_expert_pointer(self.procs, prepared.device_pointer, prepared.slice_bytes)? {
            return Err(GpuError::Internal(
                "native CUDA expert buffer did not retain the exact R12.0 device pointer"
                    .to_string(),
            ));
        }
        let name = CString::new(descriptor.tensor_name.clone()).map_err(|_| {
            GpuError::InvalidArgument("tensor name contains an interior NUL".to_string())
        })?;
        let native_desc = forge_sys::llama_stream_resource_desc {
            resource_id: descriptor.resource_id,
            generation: descriptor.resource_generation,
            byte_size: prepared.slice_bytes,
            alignment: 64,
            tensor_name: name.as_ptr(),
            data: prepared.device_pointer.cast_const(),
            expert: i32::try_from(descriptor.expert)
                .map_err(|_| GpuError::InvalidArgument("expert index exceeds i32".to_string()))?,
            layer: i32::try_from(descriptor.layer)
                .map_err(|_| GpuError::InvalidArgument("layer index exceeds i32".to_string()))?,
            kind: forge_sys::stream::RESOURCE_EXPERT,
            access: forge_sys::stream::ACCESS_READ,
            reserved: forge_sys::stream::RESOURCE_FLAG_EXTERNAL_DEVICE,
        };
        let owner = buffer.runtime_owner();
        let evidence = NativeBindingEvidence {
            direct_pointer_binding_verified: true,
            bound_backend_name: Some(self.backend_name.clone()),
        };
        let status =
            unsafe { forge_sys::llama_context_stream_register_resource(raw_ctx, &native_desc) };
        if status != forge_sys::stream::OK {
            return Err(map_native_stream_status(
                "register_expert_buffer",
                status,
                descriptor.resource_id,
            ));
        }
        let observation = self.store.commit_registration(
            buffer,
            &descriptor,
            prepared,
            resource_descriptor,
            evidence,
        );
        if self.runtime_owner.is_none() {
            self.runtime_owner = Some(owner);
        }
        Ok(observation)
    }

    fn native_unregister(
        &self,
        raw_ctx: *mut forge_sys::llama_context,
        reference: NativeStreamingResourceRef,
    ) -> Result<(), GpuError> {
        let native_ref = forge_sys::llama_stream_resource_ref {
            resource_id: reference.resource_id,
            generation: reference.resource_generation,
            kind: forge_sys::stream::RESOURCE_EXPERT,
            reserved: 0,
        };
        let mut out = forge_sys::llama_stream_bind_result::default();
        let status = unsafe {
            forge_sys::llama_context_stream_unregister_resource(raw_ctx, &native_ref, 0, &mut out)
        };
        if status == forge_sys::stream::OK {
            Ok(())
        } else {
            Err(map_native_stream_status(
                "release_expert_buffer",
                status,
                reference.resource_id,
            ))
        }
    }

    fn fail_closed_group_commit(&self, operation: &str, error: impl std::fmt::Display) -> GpuError {
        let message = format!(
            "native {operation} committed but Rust registry transaction could not be proven: {error}"
        );
        self.store.registry.mark_binding_inconsistency(&message);
        GpuError::Internal(message)
    }

    fn verify_native_group_outcome(
        &self,
        operation: &str,
        outcome: &StreamingBindOutcome,
        native: Option<NativeGroupTransactionOutcome>,
    ) -> Result<(), GpuError> {
        let Some(native) = native else {
            return Ok(());
        };
        if native.bound_count != outcome.bound_count
            || native.replaced_count != outcome.replaced_count
            || native.removed_count != outcome.removed_count
            || native.copied_bytes != outcome.copied_bytes
        {
            let message = format!(
                "native {operation} outcome mismatch: native bound/replaced/removed/copied = {}/{}/{}/{}, Rust registry = {}/{}/{}/{}",
                native.bound_count,
                native.replaced_count,
                native.removed_count,
                native.copied_bytes,
                outcome.bound_count,
                outcome.replaced_count,
                outcome.removed_count,
                outcome.copied_bytes,
            );
            self.store.registry.mark_binding_inconsistency(&message);
            return Err(GpuError::Internal(message));
        }
        Ok(())
    }

    fn bind_expert_group_with_backend<B: ExpertBindingBackend>(
        &mut self,
        backend: &B,
        raw_ctx: *mut forge_sys::llama_context,
        tensor_name: &str,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, GpuError> {
        if raw_ctx.is_null() {
            return Err(GpuError::InvalidArgument("null llama context".to_string()));
        }
        if backend.supports_atomic_group_transaction() {
            let prepared = self.store.prepare_bind_expert_group_replacing(
                tensor_name,
                resources,
                expected_binding_generation,
            )?;
            let native = match backend.bind_expert_group(raw_ctx, tensor_name, resources) {
                Ok(native) => native,
                Err(error) => {
                    // The native transaction is all-or-nothing and the staged
                    // Rust plan has not been committed; discard both sides.
                    return Err(error);
                }
            };
            let outcome = match self.store.commit_bind_expert_group(prepared) {
                Ok(outcome) => outcome,
                Err(error) => {
                    return Err(self.fail_closed_group_commit("bind_expert_group", error));
                }
            };
            self.verify_native_group_outcome("bind_expert_group", &outcome, native)?;
            return Ok(outcome);
        }
        let previous = self.store.bound_refs_for_tensor(tensor_name)?;
        let outcome = self.store.bind_expert_group_replacing(
            tensor_name,
            resources,
            expected_binding_generation,
        )?;
        let restore_store = |store: &mut ExpertStore| {
            if previous.is_empty() {
                store.unbind_group(resources, 0).map(|_| ())
            } else {
                store
                    .bind_expert_group_replacing(tensor_name, &previous, 0)
                    .map(|_| ())
            }
        };
        // Clear the complete previous native slot group first so experts
        // omitted by a bounded replacement cannot stay attached/counted in
        // tensor->expert_data while Rust considers them unbound.
        let mut unbound_previous = Vec::new();
        for reference in &previous {
            match backend.unbind(raw_ctx, *reference) {
                Ok(()) => unbound_previous.push(*reference),
                Err(error) => {
                    let mut rollback = RollbackFailures::default();
                    for done in unbound_previous.iter().rev() {
                        rollback.native(
                            "restore previously unbound native slot",
                            *done,
                            backend.bind(raw_ctx, *done),
                        );
                    }
                    rollback.rust("restore Rust binding", restore_store(&mut self.store));
                    return self.finish_binding_rollback(rollback, error);
                }
            }
        }
        let mut native_done = Vec::new();
        for reference in resources {
            match backend.bind(raw_ctx, *reference) {
                Ok(()) => native_done.push(*reference),
                Err(error) => {
                    let mut rollback = RollbackFailures::default();
                    for done in native_done.iter().rev() {
                        rollback.native(
                            "rollback new native slot",
                            *done,
                            backend.unbind(raw_ctx, *done),
                        );
                    }
                    for old in previous.iter().rev() {
                        rollback.native(
                            "restore previous native slot",
                            *old,
                            backend.bind(raw_ctx, *old),
                        );
                    }
                    rollback.rust("restore Rust binding", restore_store(&mut self.store));
                    return self.finish_binding_rollback(rollback, error);
                }
            }
        }
        Ok(outcome)
    }

    pub(crate) fn bind_expert_group(
        &mut self,
        raw_ctx: *mut forge_sys::llama_context,
        tensor_name: &str,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, GpuError> {
        self.bind_expert_group_with_backend(
            &NativeModelBindingBackend,
            raw_ctx,
            tensor_name,
            resources,
            expected_binding_generation,
        )
    }

    fn unbind_expert_group_with_backend<B: ExpertBindingBackend>(
        &mut self,
        backend: &B,
        raw_ctx: *mut forge_sys::llama_context,
        tensor_name: &str,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, GpuError> {
        if raw_ctx.is_null() {
            return Err(GpuError::InvalidArgument("null llama context".to_string()));
        }
        if backend.supports_atomic_group_transaction() {
            let prepared = self
                .store
                .prepare_unbind_group(resources, expected_binding_generation)?;
            let native = match backend.unbind_expert_group(raw_ctx, tensor_name, resources) {
                Ok(native) => native,
                Err(error) => {
                    // Native rejected the complete unbind transaction; the
                    // staged Rust plan is discarded without any state change.
                    return Err(error);
                }
            };
            let outcome = match self.store.commit_unbind_group(prepared) {
                Ok(outcome) => outcome,
                Err(error) => {
                    return Err(self.fail_closed_group_commit("unbind_expert_group", error));
                }
            };
            self.verify_native_group_outcome("unbind_expert_group", &outcome, native)?;
            return Ok(outcome);
        }
        // Snapshot the complete pre-call binding for this tensor so rollback
        // after a mid-group native failure restores omitted resources too.
        let previous = self.store.bound_refs_for_tensor(tensor_name)?;
        let outcome = self
            .store
            .unbind_group(resources, expected_binding_generation)?;
        let mut native_done = Vec::new();
        for reference in resources {
            match backend.unbind(raw_ctx, *reference) {
                Ok(()) => native_done.push(*reference),
                Err(error) => {
                    let mut rollback = RollbackFailures::default();
                    for done in native_done.iter().rev() {
                        rollback.native(
                            "restore unbound native slot",
                            *done,
                            backend.bind(raw_ctx, *done),
                        );
                    }
                    rollback.rust(
                        "restore Rust binding",
                        self.store
                            .bind_expert_group_replacing(tensor_name, &previous, 0)
                            .map(|_| ()),
                    );
                    return self.finish_binding_rollback(rollback, error);
                }
            }
        }
        Ok(outcome)
    }

    pub(crate) fn unbind_expert_group(
        &mut self,
        raw_ctx: *mut forge_sys::llama_context,
        tensor_name: &str,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, GpuError> {
        self.unbind_expert_group_with_backend(
            &NativeModelBindingBackend,
            raw_ctx,
            tensor_name,
            resources,
            expected_binding_generation,
        )
    }

    fn finish_binding_rollback(
        &self,
        rollback: RollbackFailures,
        original: GpuError,
    ) -> Result<StreamingBindOutcome, GpuError> {
        if rollback.failures.is_empty() {
            return Err(original);
        }
        let details = rollback.failures.join("; ");
        let message = format!(
            "expert binding mutation failed ({original}); rollback could not restore consistent native/Rust state: {details}"
        );
        self.store.registry.mark_binding_inconsistency(&message);
        Err(GpuError::Internal(message))
    }

    pub(crate) fn restore_bound_expert_group(
        &mut self,
        raw_ctx: *mut forge_sys::llama_context,
        tensor_name: &str,
        previous: &[NativeStreamingResourceRef],
    ) -> Result<(), GpuError> {
        if previous.is_empty() {
            let current = self.store.bound_refs_for_tensor(tensor_name)?;
            if current.is_empty() {
                return Ok(());
            }
            self.unbind_expert_group(raw_ctx, tensor_name, &current, 0)?;
            return Ok(());
        }
        self.bind_expert_group(raw_ctx, tensor_name, previous, 0)?;
        Ok(())
    }

    pub(crate) fn release_expert_buffer(
        &mut self,
        raw_ctx: *mut forge_sys::llama_context,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<NativeStreamingReleaseOutcome, GpuError> {
        if raw_ctx.is_null() {
            return Err(GpuError::InvalidArgument("null llama context".to_string()));
        }
        // Complete every fallible Rust-side check before native unregister so
        // a native mutation is never followed by a recoverable Rust error.
        self.store
            .validate_release(resource_id, resource_generation, true)?;
        // Native model-level consumption counters live on the native stream
        // resource and are removed by native unregister. Synchronize them into
        // the shared registry before unregistering so consumption evidence is
        // preserved even when the caller releases without a prior observation
        // or state query.
        self.sync_from_native(raw_ctx)?;
        let reference = NativeStreamingResourceRef::new(resource_id, resource_generation);
        self.native_unregister(raw_ctx, reference)?;
        Ok(self
            .store
            .release_prevalidated(resource_id, resource_generation))
    }

    pub(crate) fn release_expert_buffer_with_completion(
        &mut self,
        raw_ctx: *mut forge_sys::llama_context,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<
        (
            NativeStreamingReleaseOutcome,
            NativeStreamingReleaseCompletion,
        ),
        GpuError,
    > {
        if raw_ctx.is_null() {
            return Err(GpuError::InvalidArgument("null llama context".to_string()));
        }
        if self
            .store
            .released_outcome(resource_id, resource_generation)
            .is_some()
        {
            let outcome = self
                .store
                .released_outcome(resource_id, resource_generation)
                .ok_or_else(|| GpuError::Internal("released outcome disappeared".to_string()))?;
            let completion = self
                .store
                .release_completion(resource_id, resource_generation)?;
            return Ok((outcome, completion));
        }
        self.store
            .validate_release(resource_id, resource_generation, true)?;
        // See release_expert_buffer: capture native consumption counts before
        // native unregister removes the per-resource native record.
        self.sync_from_native(raw_ctx)?;
        let reference = NativeStreamingResourceRef::new(resource_id, resource_generation);
        self.native_unregister(raw_ctx, reference)?;
        Ok(self
            .store
            .release_with_completion_prevalidated(resource_id, resource_generation))
    }

    pub(crate) fn release_completion(
        &self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<NativeStreamingReleaseCompletion, GpuError> {
        self.store
            .release_completion(resource_id, resource_generation)
    }

    pub(crate) fn sync_from_native(
        &self,
        raw_ctx: *mut forge_sys::llama_context,
    ) -> Result<(), GpuError> {
        if raw_ctx.is_null() {
            return Err(GpuError::InvalidArgument("null llama context".to_string()));
        }
        let count = unsafe {
            forge_sys::llama_context_streaming_resource_count(
                raw_ctx,
                forge_sys::stream::RESOURCE_EXPERT,
            )
        };
        if count < 0 {
            return Err(map_native_stream_status("expert_resource_count", count, 0));
        }
        for index in 0..count as u32 {
            let mut raw = forge_sys::llama_stream_resource_info::default();
            let status = unsafe {
                forge_sys::llama_context_streaming_resource_info(
                    raw_ctx,
                    forge_sys::stream::RESOURCE_EXPERT,
                    index,
                    &mut raw,
                )
            };
            if status != forge_sys::stream::OK {
                return Err(map_native_stream_status("expert_resource_info", status, 0));
            }
            if let Err(error) = self.store.sync_consumption_count(
                raw.resource_id,
                raw.resource_generation,
                raw.consume_count,
            ) {
                // A native entry belonging to another context/state is absent
                // from this store. A same-id different-generation entry is not
                // benign: surface that native/Rust identity divergence.
                if !matches!(error, GpuError::NotFound(_)) {
                    return Err(GpuError::Internal(format!(
                        "native expert resource {} generation {} conflicts with Rust store: {error}",
                        raw.resource_id, raw.resource_generation
                    )));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn cleanup(
        &mut self,
        raw_ctx: *mut forge_sys::llama_context,
    ) -> Result<(), GpuError> {
        if raw_ctx.is_null() {
            return Err(GpuError::InvalidArgument("null llama context".to_string()));
        }
        let observations = self.store.observations();
        let mut first_error = None;
        for observation in observations.iter().rev() {
            if observation.bound {
                let reference = NativeStreamingResourceRef::new(
                    observation.resource_id,
                    observation.resource_generation,
                );
                if let Err(error) = native_stream_unbind(raw_ctx, reference) {
                    if first_error.is_none() {
                        first_error = Some(error);
                    }
                }
            }
        }
        for observation in observations.iter().rev() {
            let reference = NativeStreamingResourceRef::new(
                observation.resource_id,
                observation.resource_generation,
            );
            if let Err(error) = self.native_unregister(raw_ctx, reference) {
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
        }
        if let Some(error) = first_error {
            return Err(error);
        }
        let released = self.store.request_shutdown();
        if released as usize != observations.len() {
            return Err(GpuError::Internal(format!(
                "expert cleanup released {released} of {} live resources",
                observations.len()
            )));
        }
        Ok(())
    }

    pub(crate) fn safety_observation(&self) -> GpuStreamingSafetyObservation {
        self.store.registry.safety_observation()
    }

    pub(crate) fn resource_safety(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<GpuResourceSafetyObservation, GpuError> {
        self.store
            .registry
            .resource_safety(resource_id, generation)
            .map_err(map_streaming_error)
    }

    pub(crate) fn observation(
        &self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<NativeStreamingObservation, GpuError> {
        self.store.observation(resource_id, resource_generation)
    }

    pub(crate) fn resources(&self) -> Vec<NativeStreamingObservation> {
        self.store.observations()
    }

    pub(crate) fn state(&self) -> NativeStreamingState {
        self.store.state()
    }

    pub(crate) fn bound_refs_for_tensor(
        &self,
        tensor_name: &str,
    ) -> Result<Vec<NativeStreamingResourceRef>, GpuError> {
        self.store.bound_refs_for_tensor(tensor_name)
    }

    pub(crate) fn bound_expert_ids(&self, tensor_name: &str) -> Result<Vec<u32>, GpuError> {
        self.store.bound_expert_ids(tensor_name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{GpuBackend, GpuMemoryPlacement};

    const TEST_TENSOR: &str = "blk.0.ffn_gate_exps.weight";

    fn test_runtime() -> (GpuRuntime, GpuDeviceId) {
        let runtime = GpuRuntime::new().expect("runtime");
        let device = runtime
            .devices()
            .expect("devices")
            .into_iter()
            .find(|device| device.backend == GpuBackend::Cpu)
            .expect("CPU device")
            .id;
        (runtime, device)
    }

    fn test_descriptor(
        resource_id: u64,
        resource_generation: u64,
        tensor_name: &str,
        layer: u32,
        expert: u32,
        n_expert: u32,
        shape: [usize; 2],
    ) -> GpuExpertBufferDescriptor {
        GpuExpertBufferDescriptor::new(
            resource_id,
            resource_generation,
            tensor_name,
            layer,
            expert,
            n_expert,
            DType::F32,
            shape,
        )
    }

    fn test_buffer(runtime: &GpuRuntime, device: GpuDeviceId) -> GpuBuffer {
        runtime
            .allocate(
                device,
                GpuMemoryPlacement::HostPageable,
                4096,
                64,
                GpuMemoryAccess::ReadWrite,
            )
            .expect("test buffer")
    }

    fn test_prepared(
        buffer: &GpuBuffer,
        descriptor: &GpuExpertBufferDescriptor,
    ) -> PreparedExpertSlice {
        let (slice_bytes, tensor_spec) =
            validate_expert_descriptor(descriptor).expect("valid test descriptor");
        PreparedExpertSlice {
            info: buffer.info().expect("buffer info"),
            device_pointer: 0x1000usize as *mut c_void,
            slice_bytes,
            tensor_spec,
            keepalive: buffer
                .runtime_streaming_keepalive()
                .expect("streaming keepalive"),
        }
    }

    fn test_evidence() -> NativeBindingEvidence {
        NativeBindingEvidence {
            direct_pointer_binding_verified: true,
            bound_backend_name: Some("test".to_string()),
        }
    }

    fn register_valid(
        store: &mut ExpertStore,
        runtime: &GpuRuntime,
        device: GpuDeviceId,
        descriptor: &GpuExpertBufferDescriptor,
    ) -> Result<NativeStreamingObservation, GpuError> {
        let buffer = test_buffer(runtime, device);
        let prepared = test_prepared(&buffer, descriptor);
        store.validate_and_register(buffer, descriptor, prepared, test_evidence())
    }

    fn seed_bound_registry_resource(
        store: &mut ExpertStore,
        runtime: &GpuRuntime,
        device: GpuDeviceId,
        descriptor: &GpuExpertBufferDescriptor,
    ) {
        let buffer = test_buffer(runtime, device);
        let prepared = test_prepared(&buffer, descriptor);
        let resource_descriptor = ExpertStore::build_resource_descriptor(descriptor, &prepared);
        store
            .registry
            .register(
                resource_descriptor,
                Box::new(ExpertResourcePayload {
                    _buffer: buffer,
                    _keepalive: prepared.keepalive,
                }),
                test_evidence(),
            )
            .expect("seed registry resource");
        store
            .registry
            .bind(descriptor.resource_id, descriptor.resource_generation, 0)
            .expect("seed binding");
    }

    fn test_context_streaming(store: ExpertStore) -> ContextGpuExpertStreaming {
        unsafe extern "C" fn dummy_create(
            _device: c_int,
            _dev_ptrs: *const *mut c_void,
            _n_experts: usize,
            _virtual_size: usize,
        ) -> *mut forge_sys::ggml_backend_buffer {
            std::ptr::null_mut()
        }
        unsafe extern "C" fn dummy_get(
            _buffer: *mut forge_sys::ggml_backend_buffer,
            _index: usize,
        ) -> *mut c_void {
            std::ptr::null_mut()
        }
        ContextGpuExpertStreaming {
            store,
            runtime_owner: None,
            device: GpuDeviceId::new(1),
            procs: CudaExpertProcs {
                create_expert_buffer: dummy_create,
                get_expert_ptr: dummy_get,
                cuda_ordinal: 0,
            },
            backend_name: "CUDA0".to_string(),
        }
    }

    struct FakeBindingBackend {
        fail_bind_call: Option<usize>,
        fail_unbind_call: Option<usize>,
        bind_calls: std::cell::RefCell<Vec<NativeStreamingResourceRef>>,
        unbind_calls: std::cell::RefCell<Vec<NativeStreamingResourceRef>>,
    }

    impl FakeBindingBackend {
        fn new(fail_bind_call: Option<usize>, fail_unbind_call: Option<usize>) -> Self {
            Self {
                fail_bind_call,
                fail_unbind_call,
                bind_calls: std::cell::RefCell::new(Vec::new()),
                unbind_calls: std::cell::RefCell::new(Vec::new()),
            }
        }
    }

    impl ExpertBindingBackend for FakeBindingBackend {
        fn bind(
            &self,
            _raw_ctx: *mut forge_sys::llama_context,
            reference: NativeStreamingResourceRef,
        ) -> Result<(), GpuError> {
            let mut calls = self.bind_calls.borrow_mut();
            calls.push(reference);
            let call = calls.len();
            drop(calls);
            if self.fail_bind_call == Some(call) {
                Err(GpuError::Internal(format!(
                    "injected bind failure at call {call}"
                )))
            } else {
                Ok(())
            }
        }

        fn unbind(
            &self,
            _raw_ctx: *mut forge_sys::llama_context,
            reference: NativeStreamingResourceRef,
        ) -> Result<(), GpuError> {
            let mut calls = self.unbind_calls.borrow_mut();
            calls.push(reference);
            let call = calls.len();
            drop(calls);
            if self.fail_unbind_call == Some(call) {
                Err(GpuError::Internal(format!(
                    "injected unbind failure at call {call}"
                )))
            } else {
                Ok(())
            }
        }
    }

    struct FakeAtomicBindingBackend {
        fail_bind: bool,
        fail_unbind: bool,
        outcome_override: Option<NativeGroupTransactionOutcome>,
        bind_group_calls: std::cell::RefCell<Vec<(String, Vec<NativeStreamingResourceRef>)>>,
        unbind_group_calls: std::cell::RefCell<Vec<(String, Vec<NativeStreamingResourceRef>)>>,
        per_resource_calls: std::cell::RefCell<u32>,
    }

    impl FakeAtomicBindingBackend {
        fn new(fail_bind: bool, fail_unbind: bool) -> Self {
            Self {
                fail_bind,
                fail_unbind,
                outcome_override: None,
                bind_group_calls: std::cell::RefCell::new(Vec::new()),
                unbind_group_calls: std::cell::RefCell::new(Vec::new()),
                per_resource_calls: std::cell::RefCell::new(0),
            }
        }
    }

    impl ExpertBindingBackend for FakeAtomicBindingBackend {
        fn bind(
            &self,
            _raw_ctx: *mut forge_sys::llama_context,
            _reference: NativeStreamingResourceRef,
        ) -> Result<(), GpuError> {
            *self.per_resource_calls.borrow_mut() += 1;
            Ok(())
        }

        fn unbind(
            &self,
            _raw_ctx: *mut forge_sys::llama_context,
            _reference: NativeStreamingResourceRef,
        ) -> Result<(), GpuError> {
            *self.per_resource_calls.borrow_mut() += 1;
            Ok(())
        }

        fn supports_atomic_group_transaction(&self) -> bool {
            true
        }

        fn bind_expert_group(
            &self,
            _raw_ctx: *mut forge_sys::llama_context,
            tensor_name: &str,
            resources: &[NativeStreamingResourceRef],
        ) -> Result<Option<NativeGroupTransactionOutcome>, GpuError> {
            self.bind_group_calls
                .borrow_mut()
                .push((tensor_name.to_string(), resources.to_vec()));
            if self.fail_bind {
                return Err(GpuError::Internal(
                    "injected atomic bind group failure".to_string(),
                ));
            }
            Ok(self.outcome_override)
        }

        fn unbind_expert_group(
            &self,
            _raw_ctx: *mut forge_sys::llama_context,
            tensor_name: &str,
            resources: &[NativeStreamingResourceRef],
        ) -> Result<Option<NativeGroupTransactionOutcome>, GpuError> {
            self.unbind_group_calls
                .borrow_mut()
                .push((tensor_name.to_string(), resources.to_vec()));
            if self.fail_unbind {
                return Err(GpuError::Internal(
                    "injected atomic unbind group failure".to_string(),
                ));
            }
            Ok(self.outcome_override)
        }
    }

    #[test]
    fn context_atomic_group_transaction_uses_single_call_and_preserves_failure_state() {
        let (runtime, device) = test_runtime();
        let mut store = ExpertStore::new();
        let a = test_descriptor(171, 1, TEST_TENSOR, 0, 0, 4, [8, 4]);
        let b = test_descriptor(172, 1, TEST_TENSOR, 0, 1, 4, [8, 4]);
        let c = test_descriptor(173, 1, TEST_TENSOR, 0, 2, 4, [8, 4]);
        for descriptor in [&a, &b, &c] {
            register_valid(&mut store, &runtime, device, descriptor).expect("register resource");
        }
        let ref_a = NativeStreamingResourceRef::new(171, 1);
        let ref_b = NativeStreamingResourceRef::new(172, 1);
        let ref_c = NativeStreamingResourceRef::new(173, 1);
        store
            .bind_expert_group_replacing(TEST_TENSOR, &[ref_a], 0)
            .expect("bind initial group");
        let mut streaming = test_context_streaming(store);

        let failed_bind = FakeAtomicBindingBackend::new(true, false);
        let error = streaming
            .bind_expert_group_with_backend(
                &failed_bind,
                std::ptr::dangling_mut::<forge_sys::llama_context>(),
                TEST_TENSOR,
                &[ref_b, ref_c],
                0,
            )
            .expect_err("atomic bind group failure must surface");
        assert!(
            matches!(error, GpuError::Internal(ref message)
                if message.contains("injected atomic bind group failure")),
            "{error:?}"
        );
        assert_eq!(
            streaming
                .bound_refs_for_tensor(TEST_TENSOR)
                .expect("bound refs"),
            vec![ref_a]
        );
        assert!(streaming.observation(171, 1).unwrap().bound);
        assert!(!streaming.observation(172, 1).unwrap().bound);
        assert!(!streaming.observation(173, 1).unwrap().bound);
        {
            let calls = failed_bind.bind_group_calls.borrow();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].0, TEST_TENSOR);
            assert_eq!(calls[0].1, vec![ref_b, ref_c]);
        }
        assert_eq!(*failed_bind.per_resource_calls.borrow(), 0);
        assert_eq!(
            streaming.safety_observation().health,
            GpuScopeHealth::Healthy
        );

        let bind_backend = FakeAtomicBindingBackend::new(false, false);
        let outcome = streaming
            .bind_expert_group_with_backend(
                &bind_backend,
                std::ptr::dangling_mut::<forge_sys::llama_context>(),
                TEST_TENSOR,
                &[ref_b, ref_c],
                0,
            )
            .expect("single-call group replacement");
        assert_eq!(outcome.bound_count, 2);
        assert_eq!(outcome.replaced_count, 0);
        assert_eq!(outcome.removed_count, 1);
        assert_eq!(
            streaming
                .bound_refs_for_tensor(TEST_TENSOR)
                .expect("bound refs"),
            vec![ref_b, ref_c]
        );
        assert_eq!(bind_backend.bind_group_calls.borrow().len(), 1);
        assert_eq!(*bind_backend.per_resource_calls.borrow(), 0);

        let failed_unbind = FakeAtomicBindingBackend::new(false, true);
        let error = streaming
            .unbind_expert_group_with_backend(
                &failed_unbind,
                std::ptr::dangling_mut::<forge_sys::llama_context>(),
                TEST_TENSOR,
                &[ref_b, ref_c],
                0,
            )
            .expect_err("atomic unbind group failure must surface");
        assert!(
            matches!(error, GpuError::Internal(ref message)
                if message.contains("injected atomic unbind group failure")),
            "{error:?}"
        );
        assert_eq!(
            streaming
                .bound_refs_for_tensor(TEST_TENSOR)
                .expect("bound refs"),
            vec![ref_b, ref_c]
        );
        {
            let calls = failed_unbind.unbind_group_calls.borrow();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].0, TEST_TENSOR);
            assert_eq!(calls[0].1, vec![ref_b, ref_c]);
        }
        assert_eq!(*failed_unbind.per_resource_calls.borrow(), 0);
        assert_eq!(
            streaming.safety_observation().health,
            GpuScopeHealth::Healthy
        );

        let unbind_backend = FakeAtomicBindingBackend::new(false, false);
        let outcome = streaming
            .unbind_expert_group_with_backend(
                &unbind_backend,
                std::ptr::dangling_mut::<forge_sys::llama_context>(),
                TEST_TENSOR,
                &[ref_b, ref_c],
                0,
            )
            .expect("single-call group unbind");
        assert_eq!(outcome.bound_count, 0);
        assert_eq!(outcome.removed_count, 2);
        assert!(streaming
            .bound_refs_for_tensor(TEST_TENSOR)
            .expect("bound refs")
            .is_empty());
        assert_eq!(unbind_backend.unbind_group_calls.borrow().len(), 1);
        assert_eq!(*unbind_backend.per_resource_calls.borrow(), 0);
    }

    #[test]
    fn expert_group_staging_is_side_effect_free_and_stale_commit_fails_closed() {
        let (runtime, device) = test_runtime();
        let mut store = ExpertStore::new();
        let a = test_descriptor(181, 1, TEST_TENSOR, 0, 0, 4, [8, 4]);
        let b = test_descriptor(182, 1, TEST_TENSOR, 0, 1, 4, [8, 4]);
        for descriptor in [&a, &b] {
            register_valid(&mut store, &runtime, device, descriptor).expect("register resource");
        }
        let ref_a = NativeStreamingResourceRef::new(181, 1);
        let ref_b = NativeStreamingResourceRef::new(182, 1);
        store
            .bind_expert_group_replacing(TEST_TENSOR, &[ref_a], 0)
            .expect("bind initial group");
        let generation = store.state().binding_generation;
        let error = store
            .prepare_bind_expert_group_replacing(
                TEST_TENSOR,
                &[ref_b, NativeStreamingResourceRef::new(181, 2)],
                0,
            )
            .expect_err("stale second member must reject complete group");
        assert!(matches!(error, GpuError::StaleGeneration(_)), "{error:?}");
        assert_eq!(store.state().binding_generation, generation);
        assert_eq!(
            store
                .bound_refs_for_tensor(TEST_TENSOR)
                .expect("bound refs"),
            vec![ref_a]
        );
        assert!(!store.observation(182, 1).expect("observation").bound);

        let staged = store
            .prepare_bind_expert_group_replacing(TEST_TENSOR, &[ref_b], 0)
            .expect("stage bind group replacement");
        assert_eq!(
            store
                .bound_refs_for_tensor(TEST_TENSOR)
                .expect("bound refs"),
            vec![ref_a]
        );
        assert_eq!(store.state().binding_generation, generation);
        store
            .bind_expert_group_replacing(TEST_TENSOR, &[ref_a], 0)
            .expect("intervening generation change");
        let changed_generation = store.state().binding_generation;
        let error = store
            .commit_bind_expert_group(staged)
            .expect_err("stale staged commit must fail closed");
        assert!(matches!(error, GpuError::StaleGeneration(_)), "{error:?}");
        assert_eq!(store.state().binding_generation, changed_generation);
        assert_eq!(
            store
                .bound_refs_for_tensor(TEST_TENSOR)
                .expect("bound refs"),
            vec![ref_a]
        );
        assert!(!store.observation(182, 1).expect("observation").bound);

        let staged_unbind = store
            .prepare_unbind_group(&[ref_a], 0)
            .expect("stage unbind group");
        assert_eq!(
            store
                .bound_refs_for_tensor(TEST_TENSOR)
                .expect("bound refs"),
            vec![ref_a]
        );
        let error = store
            .prepare_unbind_group(&[ref_a, ref_b], 0)
            .expect_err("unbound member must reject complete unbind");
        assert!(
            matches!(
                error,
                GpuError::InvalidState(ref message) if message.contains("not bound")
            ),
            "{error:?}"
        );
        let outcome = store
            .commit_unbind_group(staged_unbind)
            .expect("commit staged unbind");
        assert_eq!(outcome.removed_count, 1);
        assert!(store
            .bound_refs_for_tensor(TEST_TENSOR)
            .expect("bound refs")
            .is_empty());
    }

    #[test]
    fn context_group_outcome_mismatch_quarantines_registry_in_child() {
        if std::env::var_os("FORGE_FC_B3_OUTCOME_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test exe");
            let status = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "gpu::expert::tests::context_group_outcome_mismatch_quarantines_registry_in_child",
                    "--nocapture",
                ])
                .env("FORGE_FC_B3_OUTCOME_CHILD", "1")
                .status()
                .expect("spawn child");
            assert!(
                status.success(),
                "child outcome mismatch test failed: {status}"
            );
            return;
        }
        let (runtime, device) = test_runtime();
        let mut store = ExpertStore::new();
        let a = test_descriptor(191, 1, TEST_TENSOR, 0, 0, 4, [8, 4]);
        let b = test_descriptor(192, 1, TEST_TENSOR, 0, 1, 4, [8, 4]);
        for descriptor in [&a, &b] {
            register_valid(&mut store, &runtime, device, descriptor).expect("register resource");
        }
        let ref_a = NativeStreamingResourceRef::new(191, 1);
        let ref_b = NativeStreamingResourceRef::new(192, 1);
        store
            .bind_expert_group_replacing(TEST_TENSOR, &[ref_a], 0)
            .expect("bind initial group");
        let mut streaming = test_context_streaming(store);
        let mut backend = FakeAtomicBindingBackend::new(false, false);
        backend.outcome_override = Some(NativeGroupTransactionOutcome {
            bound_count: 99,
            replaced_count: 0,
            removed_count: 0,
            copied_bytes: 0,
        });
        let error = streaming
            .bind_expert_group_with_backend(
                &backend,
                std::ptr::dangling_mut::<forge_sys::llama_context>(),
                TEST_TENSOR,
                &[ref_b],
                0,
            )
            .expect_err("native/Rust outcome mismatch must fail closed");
        assert!(
            matches!(error, GpuError::Internal(ref message)
                if message.contains("outcome mismatch")),
            "{error:?}"
        );
        assert_eq!(
            streaming.safety_observation().health,
            GpuScopeHealth::Quarantined
        );
        assert!(crate::gpu::safety::process_restart_required());
        assert!(
            streaming.safety_observation().failure.is_some(),
            "quarantine must retain the outcome inconsistency failure record"
        );
    }

    #[test]
    fn expert_store_registration_preserves_generation_and_release_history() {
        let (runtime, device) = test_runtime();
        let mut store = ExpertStore::new();
        let first = test_descriptor(1, 1, TEST_TENSOR, 0, 0, 4, [8, 4]);
        let observation = register_valid(&mut store, &runtime, device, &first)
            .expect("register first expert slice");
        assert_eq!(observation.kind, StreamingResourceKind::Expert);
        assert_eq!(observation.resource_id, 1);
        assert_eq!(observation.resource_generation, 1);
        assert_eq!(store.specs.len(), 1);
        assert_eq!(store.slices.len(), 1);
        assert_eq!(store.registry.state().live_resources, 1);

        // Duplicate live resource_id is rejected before any state mutation.
        let duplicate_live = test_descriptor(1, 1, TEST_TENSOR, 0, 0, 4, [8, 4]);
        let error = register_valid(&mut store, &runtime, device, &duplicate_live)
            .expect_err("duplicate live resource must be rejected");
        assert!(matches!(error, GpuError::InvalidArgument(_)), "{error:?}");
        assert_eq!(store.specs.len(), 1);
        assert_eq!(store.slices.len(), 1);
        assert_eq!(store.registry.state().live_resources, 1);

        // The same resource_id with a different generation is also rejected
        // while the live allocation exists.
        let duplicate_generation = test_descriptor(1, 2, TEST_TENSOR, 0, 0, 4, [8, 4]);
        let error = register_valid(&mut store, &runtime, device, &duplicate_generation)
            .expect_err("duplicate live resource_id must reject a new generation too");
        assert!(matches!(error, GpuError::InvalidArgument(_)), "{error:?}");
        assert_eq!(store.registry.state().live_resources, 1);

        // A second slice may share the same tensor spec.
        let second = test_descriptor(2, 1, TEST_TENSOR, 0, 1, 4, [8, 4]);
        register_valid(&mut store, &runtime, device, &second)
            .expect("register second expert slice");
        assert_eq!(store.specs.len(), 1);
        assert_eq!(store.slices.len(), 2);
        assert_eq!(store.registry.state().live_resources, 2);

        // Mismatched tensor metadata is rejected before mutation.
        let mismatch = test_descriptor(3, 1, TEST_TENSOR, 0, 2, 8, [8, 4]);
        let error = register_valid(&mut store, &runtime, device, &mismatch)
            .expect_err("tensor metadata mismatch must be rejected");
        assert!(matches!(error, GpuError::InvalidArgument(_)), "{error:?}");
        assert_eq!(store.specs.len(), 1);
        assert_eq!(store.slices.len(), 2);
        assert_eq!(store.registry.state().live_resources, 2);

        store.release(1, 1).expect("release first slice");
        assert_eq!(store.specs.len(), 1);
        assert_eq!(store.slices.len(), 1);
        assert_eq!(store.registry.state().live_resources, 1);

        // Released exact generation cannot be reused; a fresh generation can.
        let error = register_valid(&mut store, &runtime, device, &first)
            .expect_err("released exact generation must be rejected");
        assert!(matches!(error, GpuError::InvalidArgument(_)), "{error:?}");
        assert_eq!(store.specs.len(), 1);
        assert_eq!(store.slices.len(), 1);
        assert_eq!(store.registry.state().live_resources, 1);

        let fresh = test_descriptor(1, 2, TEST_TENSOR, 0, 0, 4, [8, 4]);
        let observation = register_valid(&mut store, &runtime, device, &fresh)
            .expect("fresh generation should retry successfully");
        assert_eq!(observation.resource_generation, 2);
        assert_eq!(store.slices.len(), 2);
        assert_eq!(store.registry.state().live_resources, 2);

        store.release(1, 2).expect("release fresh generation");
        store.release(2, 1).expect("release second slice");
        assert!(store.specs.is_empty());
        assert!(store.slices.is_empty());
        assert_eq!(store.registry.state().live_resources, 0);
    }

    #[test]
    fn expert_store_shutdown_rejects_registration_without_mutation() {
        let (runtime, device) = test_runtime();
        let mut store = ExpertStore::new();
        let released = store.request_shutdown();
        assert_eq!(released, 0);
        assert!(store.registry.state().shutdown);
        let descriptor = test_descriptor(10, 1, TEST_TENSOR, 0, 0, 4, [8, 4]);
        let error = register_valid(&mut store, &runtime, device, &descriptor)
            .expect_err("shutdown registry must reject registration");
        assert!(
            matches!(error, GpuError::Internal(ref message) if message.contains("register_resource")),
            "{error:?}"
        );
        assert_eq!(store.registry.state().live_resources, 0);
        assert!(store.slices.is_empty());
        assert!(store.specs.is_empty());
    }

    #[test]
    fn expert_store_preflight_rejects_corrupt_bound_metadata_without_mutation() {
        let (runtime, device) = test_runtime();
        let mut store = ExpertStore::new();
        let seed = test_descriptor(20, 1, TEST_TENSOR, 0, 0, 4, [8, 4]);
        seed_bound_registry_resource(&mut store, &runtime, device, &seed);
        let candidate = test_descriptor(21, 1, TEST_TENSOR, 0, 1, 4, [8, 4]);
        let buffer = test_buffer(&runtime, device);
        let prepared = test_prepared(&buffer, &candidate);
        let error = store
            .validate_registration(&candidate, &prepared)
            .expect_err("preflight must detect missing bound slice metadata");
        assert!(
            matches!(error, GpuError::Internal(ref message) if message.contains("metadata missing")),
            "{error:?}"
        );
        assert_eq!(store.registry.state().live_resources, 1);
        assert!(store.slices.is_empty());
        assert!(store.specs.is_empty());
        assert!(store.registry.observation(21, 1).is_err());
        store
            .registry
            .release(20, 1)
            .expect("release seed resource");
    }

    #[test]
    fn expert_store_defensive_cleanup_removes_new_spec_slice_and_registry_entry() {
        let (runtime, device) = test_runtime();
        let mut store = ExpertStore::new();
        let seed = test_descriptor(30, 1, TEST_TENSOR, 0, 0, 4, [8, 4]);
        seed_bound_registry_resource(&mut store, &runtime, device, &seed);
        assert!(store.specs.is_empty());
        assert!(store.slices.is_empty());

        // Bypass preflight to exercise the defensive post-commit validation
        // path that previously left `specs` behind on cleanup.
        let candidate = test_descriptor(31, 1, TEST_TENSOR, 0, 1, 4, [8, 4]);
        let buffer = test_buffer(&runtime, device);
        let prepared = test_prepared(&buffer, &candidate);
        let resource_descriptor = ExpertStore::build_resource_descriptor(&candidate, &prepared);
        let error = store
            .commit_registration_checked(
                buffer,
                &candidate,
                prepared,
                resource_descriptor,
                test_evidence(),
            )
            .expect_err("defensive post-check must detect corrupt bound metadata");
        assert!(
            matches!(error, GpuError::Internal(ref message) if message.contains("metadata missing")),
            "{error:?}"
        );
        assert!(
            store.specs.is_empty(),
            "newly inserted spec must be rolled back"
        );
        assert!(
            store.slices.is_empty(),
            "newly inserted slice must be rolled back"
        );
        assert!(store.registry.observation(31, 1).is_err());
        assert_eq!(store.registry.state().live_resources, 1);
        assert!(store.registry.observation(30, 1).unwrap().bound);
        store
            .registry
            .release(30, 1)
            .expect("release seed resource");
    }

    #[test]
    fn expert_store_defensive_cleanup_preserves_preexisting_spec() {
        let (runtime, device) = test_runtime();
        let mut store = ExpertStore::new();
        let existing = test_descriptor(40, 1, TEST_TENSOR, 0, 0, 4, [8, 4]);
        register_valid(&mut store, &runtime, device, &existing).expect("register existing slice");
        store
            .bind_expert_group_replacing(TEST_TENSOR, &[NativeStreamingResourceRef::new(40, 1)], 0)
            .expect("bind existing slice");

        let candidate = test_descriptor(41, 1, TEST_TENSOR, 0, 1, 4, [8, 4]);
        let buffer = test_buffer(&runtime, device);
        let prepared = test_prepared(&buffer, &candidate);
        // A consistent bound table is accepted by preflight before corruption.
        let resource_descriptor = store
            .validate_registration(&candidate, &prepared)
            .expect("valid bound metadata passes preflight");
        store.slices.get_mut(&(40, 1)).unwrap().shape = [7, 4];
        let error = store
            .commit_registration_checked(
                buffer,
                &candidate,
                prepared,
                resource_descriptor,
                test_evidence(),
            )
            .expect_err("defensive post-check must detect bound metadata mismatch");
        assert!(matches!(error, GpuError::InvalidState(_)), "{error:?}");
        assert!(
            store.specs.contains_key(TEST_TENSOR),
            "preexisting spec must remain"
        );
        assert!(store.slices.contains_key(&(40, 1)));
        assert!(!store.slices.contains_key(&(41, 1)));
        assert!(store.registry.observation(41, 1).is_err());
        assert_eq!(store.registry.state().live_resources, 1);
    }

    #[test]
    fn expert_store_cleanup_failure_is_explicit_and_retains_metadata() {
        let (runtime, device) = test_runtime();
        let mut store = ExpertStore::new();
        let descriptor = test_descriptor(50, 1, TEST_TENSOR, 0, 0, 4, [8, 4]);
        register_valid(&mut store, &runtime, device, &descriptor).expect("register resource");
        // Force a deterministic registry-release failure while rollback metadata
        // still exists: cleanup must surface the error, not ignore it, and must
        // not drop metadata for a registry entry it could not prove removed.
        store
            .registry
            .release(50, 1)
            .expect("remove registry entry directly");
        let error = store
            .rollback_registration(50, 1, TEST_TENSOR, true)
            .expect_err("rollback release failure must be explicit");
        assert!(matches!(error, GpuError::NotFound(_)), "{error:?}");
        assert!(store.slices.contains_key(&(50, 1)));
        assert!(store.specs.contains_key(TEST_TENSOR));
        assert_eq!(store.registry.state().live_resources, 0);
    }

    #[test]
    fn expert_store_release_preflight_and_prevalidated_commit_clean_metadata() {
        let (runtime, device) = test_runtime();
        let mut store = ExpertStore::new();
        let first = test_descriptor(51, 1, TEST_TENSOR, 0, 0, 4, [8, 4]);
        let second = test_descriptor(52, 1, TEST_TENSOR, 0, 1, 4, [8, 4]);
        register_valid(&mut store, &runtime, device, &first).expect("register first");
        register_valid(&mut store, &runtime, device, &second).expect("register second");

        store
            .validate_release(51, 1, true)
            .expect("unbound release preflight");
        let error = store
            .validate_release(51, 2, true)
            .expect_err("wrong generation preflight must fail");
        assert!(matches!(error, GpuError::StaleGeneration(_)), "{error:?}");
        assert_eq!(store.slices.len(), 2);
        assert_eq!(store.specs.len(), 1);

        store
            .bind_expert_group_replacing(
                TEST_TENSOR,
                &[
                    NativeStreamingResourceRef::new(51, 1),
                    NativeStreamingResourceRef::new(52, 1),
                ],
                0,
            )
            .expect("bind group");
        let error = store
            .validate_release(51, 1, true)
            .expect_err("bound model resource must be rejected before native unregister");
        assert!(matches!(error, GpuError::Busy(_)), "{error:?}");
        assert_eq!(store.registry.state().live_resources, 2);
        assert_eq!(store.slices.len(), 2);

        store
            .unbind_group(
                &[
                    NativeStreamingResourceRef::new(51, 1),
                    NativeStreamingResourceRef::new(52, 1),
                ],
                0,
            )
            .expect("unbind group");
        let outcome = store.release_prevalidated(51, 1);
        assert!(!outcome.was_bound);
        assert!(!outcome.deferred);
        assert!(store.specs.contains_key(TEST_TENSOR));
        assert_eq!(store.slices.len(), 1);
        assert_eq!(store.registry.state().live_resources, 1);

        let (outcome, completion) = store.release_with_completion_prevalidated(52, 1);
        assert!(!outcome.was_bound);
        assert!(completion.is_destroyed());
        assert!(store.specs.is_empty());
        assert!(store.slices.is_empty());
        assert_eq!(store.registry.state().live_resources, 0);
    }

    #[test]
    fn expert_store_shutdown_clears_metadata_and_blocks_new_registration() {
        let (runtime, device) = test_runtime();
        let mut store = ExpertStore::new();
        let first = test_descriptor(53, 1, TEST_TENSOR, 0, 0, 4, [8, 4]);
        let second = test_descriptor(54, 1, TEST_TENSOR, 0, 1, 4, [8, 4]);
        register_valid(&mut store, &runtime, device, &first).expect("register first");
        register_valid(&mut store, &runtime, device, &second).expect("register second");
        assert_eq!(store.slices.len(), 2);
        assert_eq!(store.specs.len(), 1);

        assert_eq!(store.request_shutdown(), 2);
        assert!(store.slices.is_empty());
        assert!(store.specs.is_empty());
        assert!(store.registry.state().shutdown);
        assert_eq!(store.registry.state().live_resources, 0);
        let candidate = test_descriptor(55, 1, TEST_TENSOR, 0, 2, 4, [8, 4]);
        let error = register_valid(&mut store, &runtime, device, &candidate)
            .expect_err("shutdown store must reject registration");
        assert!(
            matches!(error, GpuError::Internal(ref message) if message.contains("register_resource")),
            "{error:?}"
        );
    }

    #[test]
    fn context_bind_rollback_restores_native_and_rust_binding() {
        let (runtime, device) = test_runtime();
        let mut store = ExpertStore::new();
        let a = test_descriptor(101, 1, TEST_TENSOR, 0, 0, 4, [8, 4]);
        let b = test_descriptor(102, 1, TEST_TENSOR, 0, 1, 4, [8, 4]);
        let c = test_descriptor(103, 1, TEST_TENSOR, 0, 2, 4, [8, 4]);
        for descriptor in [&a, &b, &c] {
            register_valid(&mut store, &runtime, device, descriptor).expect("register resource");
        }
        let ref_a = NativeStreamingResourceRef::new(101, 1);
        let ref_b = NativeStreamingResourceRef::new(102, 1);
        let ref_c = NativeStreamingResourceRef::new(103, 1);
        store
            .bind_expert_group_replacing(TEST_TENSOR, &[ref_a], 0)
            .expect("bind initial group");
        let mut streaming = test_context_streaming(store);
        let backend = FakeBindingBackend::new(Some(2), None);
        let error = streaming
            .bind_expert_group_with_backend(
                &backend,
                std::ptr::dangling_mut::<forge_sys::llama_context>(),
                TEST_TENSOR,
                &[ref_b, ref_c],
                0,
            )
            .expect_err("second native bind must fail");
        assert!(
            matches!(error, GpuError::Internal(ref message) if message.contains("injected bind failure at call 2")),
            "{error:?}"
        );
        assert_eq!(
            streaming
                .store
                .bound_refs_for_tensor(TEST_TENSOR)
                .expect("bound refs"),
            vec![ref_a]
        );
        assert!(streaming.store.observation(101, 1).unwrap().bound);
        assert!(!streaming.store.observation(102, 1).unwrap().bound);
        assert!(!streaming.store.observation(103, 1).unwrap().bound);
        assert_eq!(*backend.unbind_calls.borrow(), vec![ref_a, ref_b]);
        assert_eq!(*backend.bind_calls.borrow(), vec![ref_b, ref_c, ref_a]);
        assert_eq!(
            streaming.safety_observation().health,
            GpuScopeHealth::Healthy
        );
    }

    #[test]
    fn context_unbind_rollback_restores_native_and_rust_binding() {
        let (runtime, device) = test_runtime();
        let mut store = ExpertStore::new();
        let a = test_descriptor(111, 1, TEST_TENSOR, 0, 0, 4, [8, 4]);
        let b = test_descriptor(112, 1, TEST_TENSOR, 0, 1, 4, [8, 4]);
        for descriptor in [&a, &b] {
            register_valid(&mut store, &runtime, device, descriptor).expect("register resource");
        }
        let ref_a = NativeStreamingResourceRef::new(111, 1);
        let ref_b = NativeStreamingResourceRef::new(112, 1);
        store
            .bind_expert_group_replacing(TEST_TENSOR, &[ref_a, ref_b], 0)
            .expect("bind initial group");
        let mut streaming = test_context_streaming(store);
        let backend = FakeBindingBackend::new(None, Some(2));
        let error = streaming
            .unbind_expert_group_with_backend(
                &backend,
                std::ptr::dangling_mut::<forge_sys::llama_context>(),
                TEST_TENSOR,
                &[ref_a, ref_b],
                0,
            )
            .expect_err("second native unbind must fail");
        assert!(
            matches!(error, GpuError::Internal(ref message) if message.contains("injected unbind failure at call 2")),
            "{error:?}"
        );
        assert_eq!(
            streaming
                .store
                .bound_refs_for_tensor(TEST_TENSOR)
                .expect("bound refs"),
            vec![ref_a, ref_b]
        );
        assert_eq!(*backend.bind_calls.borrow(), vec![ref_a]);
        assert_eq!(*backend.unbind_calls.borrow(), vec![ref_a, ref_b]);
        assert_eq!(
            streaming.safety_observation().health,
            GpuScopeHealth::Healthy
        );
    }

    #[test]
    fn context_bind_rollback_failure_quarantines_registry_in_child() {
        if std::env::var_os("FORGE_FC_N15_ROLLBACK_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test exe");
            let status = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "gpu::expert::tests::context_bind_rollback_failure_quarantines_registry_in_child",
                    "--nocapture",
                ])
                .env("FORGE_FC_N15_ROLLBACK_CHILD", "1")
                .status()
                .expect("spawn child");
            assert!(
                status.success(),
                "child rollback quarantine test failed: {status}"
            );
            return;
        }
        let (runtime, device) = test_runtime();
        let mut store = ExpertStore::new();
        let a = test_descriptor(121, 1, TEST_TENSOR, 0, 0, 4, [8, 4]);
        let b = test_descriptor(122, 1, TEST_TENSOR, 0, 1, 4, [8, 4]);
        let c = test_descriptor(123, 1, TEST_TENSOR, 0, 2, 4, [8, 4]);
        for descriptor in [&a, &b, &c] {
            register_valid(&mut store, &runtime, device, descriptor).expect("register resource");
        }
        let ref_a = NativeStreamingResourceRef::new(121, 1);
        let ref_b = NativeStreamingResourceRef::new(122, 1);
        let ref_c = NativeStreamingResourceRef::new(123, 1);
        store
            .bind_expert_group_replacing(TEST_TENSOR, &[ref_a], 0)
            .expect("bind initial group");
        let mut streaming = test_context_streaming(store);
        // Fail the second native bind (C), then fail the rollback unbind of B.
        let backend = FakeBindingBackend::new(Some(2), Some(2));
        let error = streaming
            .bind_expert_group_with_backend(
                &backend,
                std::ptr::dangling_mut::<forge_sys::llama_context>(),
                TEST_TENSOR,
                &[ref_b, ref_c],
                0,
            )
            .expect_err("rollback failure must surface");
        assert!(
            matches!(error, GpuError::Internal(ref message)
                if message.contains("rollback could not restore")
                    && message.contains("injected unbind failure at call 2")),
            "{error:?}"
        );
        assert_eq!(
            streaming.safety_observation().health,
            GpuScopeHealth::Quarantined
        );
        assert!(crate::gpu::safety::process_restart_required());
        assert!(
            streaming.safety_observation().failure.is_some(),
            "quarantine must retain the binding inconsistency failure record"
        );
    }
}
