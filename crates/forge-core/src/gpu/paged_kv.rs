//! R12.4 external CUDA paged KV and native attention.
//!
//! `GpuPagedKv` extends the shared `native_streaming` resource substrate to
//! externally managed CUDA K/V blocks. Blocks are split into K and V device
//! allocations in the canonical `[layer][slot_in_block][kv_head][head_dim]`
//! layout. Sequence block tables map logical positions to physical blocks, and
//! native CUDA kernels consume the exact external device pointers directly:
//! `store_layer` writes newly produced K/V values into external pages and
//! `attn_layer` performs paged attention over those pages without reconstructing
//! a contiguous backend-owned cache. Metadata/page-table bytes are uploaded
//! separately and counted; K/V payload copy bytes remain zero.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_void, CString};
use std::mem::ManuallyDrop;
use std::os::raw::c_int;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use forge_staging::gpu_driver as raw;

use crate::batch::SeqId;
use crate::dtype::DType;
use crate::gpu::async_exec::{record_completion_or_drain, GpuAsyncOperation, GpuAsyncTensor};
use crate::gpu::backend::{
    GpuGgmlDeviceMapping, GpuGgmlDeviceMappingState, GpuGgmlResourceContract, GpuGgmlSession,
    GpuGgmlSynchronization,
};
use crate::gpu::cancellation::GpuCancellationOutcome;
use crate::gpu::retirement::{
    GpuRetirementAssociation, GpuSessionRetirement, GpuSessionRetirementObservation,
};
use crate::gpu::safety::{
    self, GpuFailure, GpuFailureCause, GpuFailureSource, GpuOperationObservation,
    GpuOperationSafetyState, GpuRecoveryRequirement, GpuResourceSafetyObservation, GpuScopeHealth,
    GpuStreamingSafetyObservation,
};
use crate::gpu::scratch::{
    GpuScratchLease, GpuScratchPool, DEFAULT_SCRATCH_CACHE_BUFFERS, DEFAULT_SCRATCH_CACHE_BYTES,
};
use crate::gpu::{
    GpuBuffer, GpuDeviceId, GpuError, GpuEventState, GpuMemoryOwnership, GpuMemoryPlacement,
    GpuResourceFence, GpuRuntime, GpuStream, GpuTransfer, GpuTransferDirection, GpuTransferReport,
    GpuTransferRequest, RuntimeStreamingKeepalive,
};
use crate::memory::PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION;
use crate::native_streaming::{
    NativeBindingEvidence, NativeStreamingLease, NativeStreamingLeaseMode,
    NativeStreamingObservation, NativeStreamingOperationLease, NativeStreamingOwnership,
    NativeStreamingPlacement, NativeStreamingRegistry, NativeStreamingReleaseCompletion,
    NativeStreamingReleaseOutcome, NativeStreamingResourceDescriptor, NativeStreamingResourceRef,
    NativeStreamingRetention, NativeStreamingState,
};
use crate::streaming::{StreamingError, StreamingResourceKind};
use crate::tensor::Tensor;

/// Version of the R12.4 CUDA external paged-KV streaming contract.
pub const CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION: u32 = 1;

/// Version of the native paged-KV D2D copy, fork and COW contract.
pub const CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION: u32 = 1;

/// Version of the additive model-level populated paged-KV sequence fork
/// capability. This contract adds atomic sharing of a populated source
/// sequence's block table and cell membership into a destination sequence
/// without changing `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION`.
pub const CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION: u32 = 1;

/// Version of the transactional paged-KV destination-byte contract (D08).
///
/// Direct paged-KV block copies and COW write preparation stage device-local
/// pre-images of every destination K/V range before any destination write.
/// Failures before commit leave destination bytes untouched; failures after
/// writes began restore every possibly-modified range from its pre-image and
/// prove restoration before returning the original error. If quiescence or
/// restoration cannot be proven, the provider latches fail-closed
/// (`GpuOperationSafetyState::FailedRetained` / registry quarantine) and does
/// not claim rollback. Existing public signatures and
/// `CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION = 1` are preserved.
pub const CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION: u32 = 1;

/// Version of the additive paged-KV transactional scratch pool contract (D09).
///
/// Provider-owned pre-image scratch buffers are leased from a bounded
/// per-session pool instead of being freshly allocated for every transaction.
/// Active leases are exclusive, retained through async completion or verified
/// restoration, and never recycled on fail-closed paths. Cached idle buffers
/// are bounded by byte and buffer-count limits and remain counted as runtime
/// owned device memory. Existing D08 byte-transaction guarantees and public
/// copy/COW signatures are unchanged.
pub const CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION: u32 = 1;

/// Version of the additive pressure-aware scratch reclamation contract (D10).
///
/// When a scratch allocation returns typed `OutOfMemory` and idle cached
/// buffers exist for the same device and placement, those idle buffers are
/// dropped outside the pool lock and one bounded allocation retry is attempted.
/// Active, forgotten, quarantined and transaction-retained buffers are never
/// reclaimed; other allocation errors and device-loss/state failures do not
/// trigger reclamation. D08 destination-byte and fail-closed guarantees and
/// D09 scratch-pool/lease contracts are unchanged.
pub const CUDA_PAGED_KV_PRESSURE_RECLAMATION_CONTRACT_VERSION: u32 = 1;

const PROC_STORE: &str = "ggml_backend_cuda_paged_kv_store";
const PROC_ATTN: &str = "ggml_backend_cuda_paged_kv_attn";
const GGML_CUDA_BUFFER_ALIGNMENT: u64 = 128;
const MAX_PAGED_HEAD_DIM: u32 = 256;
const MAX_PAGED_SEQUENCES: u32 = 256;

type PagedKvStoreProc = unsafe extern "C" fn(
    *mut forge_sys::ggml_backend,
    *const forge_sys::ggml_tensor,
    *const forge_sys::ggml_tensor,
    *const forge_sys::ggml_tensor,
    *const forge_sys::ggml_tensor,
    *mut forge_sys::ggml_tensor,
    *const CudaPagedKvDesc,
) -> u64;
type PagedKvAttnProc = unsafe extern "C" fn(
    *mut forge_sys::ggml_backend,
    *const forge_sys::ggml_tensor,
    *const forge_sys::ggml_tensor,
    *const forge_sys::ggml_tensor,
    *mut forge_sys::ggml_tensor,
    *const CudaPagedKvDesc,
) -> u64;

/// Host-side mirror of `struct ggml_cuda_paged_kv_desc` from `ggml-cuda.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct CudaPagedKvDesc {
    pub n_layer: u32,
    pub layer: u32,
    pub block_tokens: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub head_dim_k: u32,
    pub head_dim_v: u32,
    pub type_k: u32,
    pub type_v: u32,
    pub row_bytes_k: u64,
    pub row_bytes_v: u64,
    pub layer_stride_k: u64,
    pub layer_stride_v: u64,
    pub n_blocks: u32,
    pub n_seq: u32,
    pub n_seq_blocks: u32,
    pub n_seq_positions: u32,
    pub block_k_ptrs: *const u64,
    pub block_v_ptrs: *const u64,
    pub seq_block_offsets: *const u32,
    pub seq_block_table: *const u32,
    pub seq_pos_offsets: *const u32,
    pub seq_positions: *const i32,
    pub scale: f32,
    pub max_bias: f32,
    pub logit_softcap: f32,
    pub causal: u32,
    pub reserved: u32,
}

/// Geometry/format of an external paged KV block set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuPagedKvLayout {
    pub n_layer: u32,
    pub n_head: u32,
    pub n_head_kv: u32,
    pub head_dim_k: u32,
    pub head_dim_v: u32,
    pub block_tokens: u32,
    pub dtype_k: DType,
    pub dtype_v: DType,
}

fn dtype_bytes(dtype: DType) -> Option<u64> {
    match dtype {
        DType::F32 => Some(4),
        DType::F16 | DType::BF16 => Some(2),
        _ => None,
    }
}

impl GpuPagedKvLayout {
    /// Validate the layout and return derived row/block byte sizes.
    pub fn validate(&self) -> Result<GpuPagedKvLayoutDerived, GpuError> {
        if self.n_layer == 0 || self.n_head == 0 || self.n_head_kv == 0 {
            return Err(GpuError::InvalidArgument(
                "paged KV n_layer/n_head/n_head_kv must be nonzero".to_string(),
            ));
        }
        if !self.n_head.is_multiple_of(self.n_head_kv) {
            return Err(GpuError::InvalidArgument(format!(
                "paged KV n_head {} must be divisible by n_head_kv {}",
                self.n_head, self.n_head_kv
            )));
        }
        if self.head_dim_k == 0
            || self.head_dim_v == 0
            || self.head_dim_k > MAX_PAGED_HEAD_DIM
            || self.head_dim_v > MAX_PAGED_HEAD_DIM
        {
            return Err(GpuError::Unsupported(format!(
                "paged KV head dims {}x{} must be in 1..={MAX_PAGED_HEAD_DIM}",
                self.head_dim_k, self.head_dim_v
            )));
        }
        if self.block_tokens == 0 {
            return Err(GpuError::InvalidArgument(
                "paged KV block_tokens must be nonzero".to_string(),
            ));
        }
        let elem_k = dtype_bytes(self.dtype_k).ok_or_else(|| {
            GpuError::Unsupported(format!(
                "paged KV K dtype {} is unsupported (F32/F16/BF16 only)",
                self.dtype_k.name()
            ))
        })?;
        let elem_v = dtype_bytes(self.dtype_v).ok_or_else(|| {
            GpuError::Unsupported(format!(
                "paged KV V dtype {} is unsupported (F32/F16/BF16 only)",
                self.dtype_v.name()
            ))
        })?;
        let row_bytes_k = (self.n_head_kv as u64)
            .checked_mul(self.head_dim_k as u64)
            .and_then(|value| value.checked_mul(elem_k))
            .ok_or_else(|| GpuError::InvalidArgument("paged KV K row overflow".to_string()))?;
        let row_bytes_v = (self.n_head_kv as u64)
            .checked_mul(self.head_dim_v as u64)
            .and_then(|value| value.checked_mul(elem_v))
            .ok_or_else(|| GpuError::InvalidArgument("paged KV V row overflow".to_string()))?;
        let layer_stride_k = row_bytes_k
            .checked_mul(self.block_tokens as u64)
            .ok_or_else(|| GpuError::InvalidArgument("paged KV K layer overflow".to_string()))?;
        let layer_stride_v = row_bytes_v
            .checked_mul(self.block_tokens as u64)
            .ok_or_else(|| GpuError::InvalidArgument("paged KV V layer overflow".to_string()))?;
        let block_bytes_k = layer_stride_k
            .checked_mul(self.n_layer as u64)
            .ok_or_else(|| GpuError::InvalidArgument("paged KV K block overflow".to_string()))?;
        let block_bytes_v = layer_stride_v
            .checked_mul(self.n_layer as u64)
            .ok_or_else(|| GpuError::InvalidArgument("paged KV V block overflow".to_string()))?;
        Ok(GpuPagedKvLayoutDerived {
            row_bytes_k,
            row_bytes_v,
            layer_stride_k,
            layer_stride_v,
            block_bytes_k,
            block_bytes_v,
        })
    }
}

/// Derived byte geometry for a validated [`GpuPagedKvLayout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuPagedKvLayoutDerived {
    pub row_bytes_k: u64,
    pub row_bytes_v: u64,
    pub layer_stride_k: u64,
    pub layer_stride_v: u64,
    pub block_bytes_k: u64,
    pub block_bytes_v: u64,
}

/// Descriptor for one externally managed CUDA paged-KV block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuPagedKvBlockDescriptor {
    pub resource_id: u64,
    pub resource_generation: u64,
    pub block_id: u64,
    pub block_generation: u64,
    pub immutable: bool,
    pub k_byte_offset: u64,
    pub v_byte_offset: u64,
}

impl GpuPagedKvBlockDescriptor {
    pub fn new(
        resource_id: u64,
        resource_generation: u64,
        block_id: u64,
        block_generation: u64,
        immutable: bool,
    ) -> Self {
        Self {
            resource_id,
            resource_generation,
            block_id,
            block_generation,
            immutable,
            k_byte_offset: 0,
            v_byte_offset: 0,
        }
    }
}

/// Observation for one registered paged-KV block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuPagedKvBlockObservation {
    pub observation: NativeStreamingObservation,
    pub block_id: u64,
    pub block_generation: u64,
    pub k_bytes: u64,
    pub v_bytes: u64,
    pub sequence_refs: u32,
    pub mapped_logical_blocks: u32,
    pub device_pointer_verified: bool,
}

impl GpuPagedKvBlockObservation {
    /// Block is currently mapped by more than one sequence.
    pub fn shared(&self) -> bool {
        self.sequence_refs > 1
    }

    /// Block is mutable and currently owned by zero or one sequence.
    pub fn mutable_private(&self) -> bool {
        !self.observation.immutable && self.sequence_refs <= 1
    }
}

/// Completion state of a native D2D paged-KV block copy operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuPagedKvCopyState {
    Pending,
    Completed,
    Failed,
}

/// Observation of one native D2D paged-KV block copy submission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuPagedKvCopyObservation {
    pub contract_version: u32,
    pub source_resource_id: u64,
    pub source_resource_generation: u64,
    pub source_block_id: u64,
    pub source_block_generation: u64,
    pub destination_resource_id: u64,
    pub destination_resource_generation: u64,
    pub destination_block_id: u64,
    pub destination_block_generation: u64,
    pub k_bytes: u64,
    pub v_bytes: u64,
    pub total_bytes: u64,
    pub async_d2d: bool,
    pub k_direction: GpuTransferDirection,
    pub v_direction: GpuTransferDirection,
    pub host_staging_bytes: u64,
}

/// Native CUDA D2D copy operation between two registered paged-KV blocks.
///
/// The operation holds a device-local pre-image of the destination K/V ranges
/// until commit completion is proven. On a commit failure whose completion can
/// be proven, it restores from that pre-image before reporting `Failed` via a
/// `GpuOperationSafetyState::FailedRolledBack` safety observation. If
/// quiescence or restoration cannot be proven, it retains leases/pre-images
/// fail-closed and reports `FailedRetained`.
///
/// The handle is non-`Send`; pending work can be handed to an owner-thread
/// [`GpuOwnerRetirementQueue`](crate::GpuOwnerRetirementQueue) so the caller
/// can stop waiting while pre-images, leases and completion fences remain
/// retained until an owner-thread drain proves completion/failure.
pub struct GpuPagedKvCopyOperation {
    observation: GpuPagedKvCopyObservation,
    k_transfer: GpuTransfer,
    v_transfer: GpuTransfer,
    completion_fence: Option<GpuResourceFence>,
    operation_leases: RefCell<Option<Vec<NativeStreamingOperationLease>>>,
    leases: RefCell<Option<Vec<NativeStreamingLease>>>,
    preimages: RefCell<Option<PagedKvPreimages>>,
    state: Cell<GpuPagedKvCopyState>,
    failure: RefCell<Option<GpuFailure>>,
    byte_restored: Cell<bool>,
    retirement: Option<GpuRetirementAssociation>,
}

impl std::fmt::Debug for GpuPagedKvCopyOperation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GpuPagedKvCopyOperation")
            .field("observation", &self.observation)
            .field("state", &self.state.get())
            .field(
                "event_id",
                &self.completion_fence.as_ref().map(|fence| fence.event_id()),
            )
            .finish()
    }
}

impl GpuPagedKvCopyOperation {
    pub fn observation(&self) -> &GpuPagedKvCopyObservation {
        &self.observation
    }

    pub fn completion_fence(&self) -> &GpuResourceFence {
        self.completion_fence
            .as_ref()
            .expect("copy completion fence is retained while handle is live")
    }

    pub fn state(&self) -> GpuPagedKvCopyState {
        self.state.get()
    }

    pub(crate) fn retirement_association(&self) -> Option<&GpuRetirementAssociation> {
        self.retirement.as_ref()
    }

    fn release_retentions(&self) {
        let _ = self.operation_leases.replace(None);
        let _ = self.leases.replace(None);
        let _ = self.preimages.replace(None);
    }

    fn mark_completed(&self) {
        self.state.set(GpuPagedKvCopyState::Completed);
        self.release_retentions();
    }

    fn mark_failed(&self, failure: GpuFailure) {
        if self.state.get() == GpuPagedKvCopyState::Failed {
            return;
        }
        self.state.set(GpuPagedKvCopyState::Failed);
        if self.failure.borrow().is_none() {
            *self.failure.borrow_mut() = Some(failure.clone());
        }
        let operation_leases = self.operation_leases.borrow();
        if let Some(leases) = operation_leases.as_ref() {
            for lease in leases {
                lease.quarantine(failure.clone());
            }
        }
        let retained_operations = operation_leases
            .as_ref()
            .map_or(1, |leases| leases.len().max(1) as u64);
        let mut resources = BTreeSet::new();
        if let Some(leases) = operation_leases.as_ref() {
            for lease in leases {
                for reference in lease.resources() {
                    resources.insert(reference.resource_id);
                }
            }
        }
        let resource_leases = self.leases.borrow();
        if let Some(leases) = resource_leases.as_ref() {
            for lease in leases {
                resources.insert(lease.resource_id());
            }
        }
        drop(resource_leases);
        drop(operation_leases);
        safety::latch_process(&failure, retained_operations, resources.len() as u64);
    }

    fn mark_failed_from_error(&self, error: &GpuError) {
        let code = unsafe { raw::fgpu_last_cuda_result() };
        let failure = safety::failure_from_error(
            error,
            GpuFailureSource::StagingRuntime,
            (code != 0).then_some(code),
        );
        self.mark_failed(failure);
    }

    fn mark_failed_restored(&self, failure: GpuFailure) {
        if self.state.get() == GpuPagedKvCopyState::Failed {
            return;
        }
        self.state.set(GpuPagedKvCopyState::Failed);
        self.byte_restored.set(true);
        if self.failure.borrow().is_none() {
            *self.failure.borrow_mut() = Some(failure);
        }
        self.release_retentions();
    }

    fn handle_commit_failure_with(&self, error: GpuError, failure: GpuFailure) -> GpuError {
        if self.state.get() == GpuPagedKvCopyState::Failed {
            return error;
        }
        let quiescent = wait_d2d_transfer_completed(&self.k_transfer, "copy K").is_ok()
            && wait_d2d_transfer_completed(&self.v_transfer, "copy V").is_ok();
        if quiescent {
            let preimages = self.preimages.borrow_mut().take();
            if let Some(preimages) = preimages {
                let dirty = vec![(true, true); preimages.entries.len()];
                let restore_result = match preimages.runtime.default_stream(preimages.device) {
                    Ok(stream) => restore_paged_kv_preimages(&preimages, &stream, &dirty),
                    Err(restore_error) => Err(restore_error),
                };
                match restore_result {
                    Ok(()) => {
                        self.mark_failed_restored(failure);
                        return error;
                    }
                    Err(restore_error) => {
                        let message = format!(
                            "paged KV copy failed ({error}) and destination-byte restoration could not be guaranteed: {restore_error}"
                        );
                        let quarantine_failure = safety::new_failure(
                            GpuFailureCause::Unknown,
                            GpuFailureSource::StagingRuntime,
                            &message,
                        );
                        self.preimages.replace(Some(preimages));
                        self.mark_failed(quarantine_failure);
                        return GpuError::Internal(message);
                    }
                }
            }
        }
        self.mark_failed(failure);
        error
    }

    fn handle_commit_failure(&self, error: GpuError) -> GpuError {
        let code = unsafe { raw::fgpu_last_cuda_result() };
        let failure = safety::failure_from_error(
            &error,
            GpuFailureSource::StagingRuntime,
            (code != 0).then_some(code),
        );
        self.handle_commit_failure_with(error, failure)
    }

    fn affected_resources(&self) -> u32 {
        let mut resources = BTreeSet::new();
        if let Some(leases) = self.operation_leases.borrow().as_ref() {
            for lease in leases {
                for reference in lease.resources() {
                    resources.insert(reference.resource_id);
                }
            }
        }
        if let Some(leases) = self.leases.borrow().as_ref() {
            for lease in leases {
                resources.insert(lease.resource_id());
            }
        }
        resources.len().min(u32::MAX as usize) as u32
    }

    /// Bounded safety observation for this paged-KV copy operation.
    pub fn safety(&self) -> GpuOperationObservation {
        let operation_leases = self.operation_leases.borrow();
        let resource_leases = self.leases.borrow();
        let operation_count = operation_leases.as_ref().map_or(0, Vec::len);
        let mut read_leases = 0u32;
        let mut write_leases = 0u32;
        if let Some(leases) = resource_leases.as_ref() {
            for lease in leases {
                match lease.mode() {
                    NativeStreamingLeaseMode::SharedRead => read_leases += 1,
                    NativeStreamingLeaseMode::ExclusiveWrite => write_leases += 1,
                }
            }
        }
        let restored = self.byte_restored.get();
        let state = match (self.state.get(), restored) {
            (GpuPagedKvCopyState::Pending, _) => GpuOperationSafetyState::InFlight,
            (GpuPagedKvCopyState::Completed, _) => GpuOperationSafetyState::Completed,
            (GpuPagedKvCopyState::Failed, true) => GpuOperationSafetyState::FailedRolledBack,
            (GpuPagedKvCopyState::Failed, false) => GpuOperationSafetyState::FailedRetained,
        };
        let failed_retained = state == GpuOperationSafetyState::FailedRetained;
        let terminal_clean = matches!(
            state,
            GpuOperationSafetyState::Completed | GpuOperationSafetyState::FailedRolledBack
        );
        drop(resource_leases);
        drop(operation_leases);
        GpuOperationObservation {
            contract_version: safety::GPU_SAFETY_CONTRACT_VERSION,
            state,
            failure: self.failure.borrow().clone(),
            affected_resources: self.affected_resources(),
            retained_operation_leases: operation_count.min(u32::MAX as usize) as u32,
            retained_read_leases: read_leases,
            retained_write_leases: write_leases,
            retained_tensors: 0,
            retained_transfer_operations: if terminal_clean { 0 } else { 2 },
            recovery: if failed_retained {
                GpuRecoveryRequirement::ProcessRestart
            } else {
                GpuRecoveryRequirement::None
            },
        }
    }

    fn failure_error(&self) -> GpuError {
        let message = self
            .failure
            .borrow()
            .as_ref()
            .map(|failure| failure.message.clone())
            .unwrap_or_else(|| "paged KV copy failed".to_string());
        GpuError::DeviceUnavailable(format!("paged KV copy failed: {message}"))
    }

    pub fn query(&mut self) -> Result<GpuPagedKvCopyState, GpuError> {
        if self.state.get() != GpuPagedKvCopyState::Pending {
            return Ok(self.state.get());
        }
        let k_report = match self.k_transfer.query() {
            Ok(report) => report,
            Err(error) => return Err(self.handle_commit_failure(error)),
        };
        let v_report = match self.v_transfer.query() {
            Ok(report) => report,
            Err(error) => return Err(self.handle_commit_failure(error)),
        };
        let fence_state = match self
            .completion_fence
            .as_ref()
            .expect("pending copy retains completion fence")
            .query()
        {
            Ok(state) => state,
            Err(error) => return Err(self.handle_commit_failure(error)),
        };
        match fence_state {
            GpuEventState::Complete => {
                if let (Some(k), Some(v)) = (k_report, v_report) {
                    if k.completed
                        && v.completed
                        && k.direction == GpuTransferDirection::DeviceToDevice
                        && v.direction == GpuTransferDirection::DeviceToDevice
                    {
                        self.mark_completed();
                        return Ok(GpuPagedKvCopyState::Completed);
                    }
                }
                Ok(GpuPagedKvCopyState::Pending)
            }
            GpuEventState::Pending => Ok(GpuPagedKvCopyState::Pending),
            GpuEventState::NeverRecorded => {
                let error = GpuError::InvalidState(
                    "paged KV copy completion event was not recorded".to_string(),
                );
                let failure = safety::new_failure(
                    GpuFailureCause::EventNotRecorded,
                    GpuFailureSource::StagingRuntime,
                    "paged KV copy completion event was not recorded",
                );
                Err(self.handle_commit_failure_with(error, failure))
            }
        }
    }

    /// Block on the copy's own completion fence (targeted wait, not a global
    /// backend/device synchronization).
    pub fn wait(&mut self) -> Result<GpuPagedKvCopyState, GpuError> {
        if self.state.get() != GpuPagedKvCopyState::Pending {
            return Ok(self.state.get());
        }
        let wait_result = self
            .completion_fence
            .as_ref()
            .expect("pending copy retains completion fence")
            .wait();
        if let Err(error) = wait_result {
            return Err(self.handle_commit_failure(error));
        }
        self.query()
    }

    pub fn wait_timeout(&mut self, timeout: Duration) -> Result<GpuPagedKvCopyState, GpuError> {
        if self.state.get() != GpuPagedKvCopyState::Pending {
            return Ok(self.state.get());
        }
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            return Err(GpuError::InvalidArgument(
                "paged KV D2D copy wait timeout is too large".to_string(),
            ));
        };
        loop {
            match self.query() {
                Ok(GpuPagedKvCopyState::Pending) => {}
                other => return other,
            }
            if Instant::now() >= deadline {
                return Err(GpuError::NotReady(
                    "paged KV D2D copy wait timed out".to_string(),
                ));
            }
            std::thread::sleep(Duration::from_micros(50));
        }
    }

    /// Request cancellation with an explicit additive outcome.
    ///
    /// Completion/failure is polled before classification. An in-flight D2D
    /// copy cannot be interrupted and remains pending/retained; a completed
    /// copy reports completion before the request; failed transactional copies
    /// distinguish proven rollback/release from fail-closed retained failure.
    pub fn request_cancel(&mut self) -> Result<GpuCancellationOutcome, GpuError> {
        match self.state.get() {
            GpuPagedKvCopyState::Completed => {
                return Ok(GpuCancellationOutcome::CompletedBeforeCancellation)
            }
            GpuPagedKvCopyState::Failed => {
                return Ok(if self.byte_restored.get() {
                    GpuCancellationOutcome::FailedRolledBack
                } else {
                    GpuCancellationOutcome::FailedRetained
                })
            }
            GpuPagedKvCopyState::Pending => {}
        }
        match self.query() {
            Ok(GpuPagedKvCopyState::Pending) => {
                Ok(GpuCancellationOutcome::CancellationRequestedNotInterruptible)
            }
            Ok(GpuPagedKvCopyState::Completed) => {
                Ok(GpuCancellationOutcome::CompletedBeforeCancellation)
            }
            Ok(GpuPagedKvCopyState::Failed) => Ok(if self.byte_restored.get() {
                GpuCancellationOutcome::FailedRolledBack
            } else {
                GpuCancellationOutcome::FailedRetained
            }),
            Err(error) => {
                if self.state.get() == GpuPagedKvCopyState::Failed {
                    Ok(if self.byte_restored.get() {
                        GpuCancellationOutcome::FailedRolledBack
                    } else {
                        GpuCancellationOutcome::FailedRetained
                    })
                } else {
                    Err(error)
                }
            }
        }
    }

    /// Legacy cancellation result shape for a paged-KV copy operation.
    ///
    /// Pending in-flight D2D copies report `CancellationUnsupported` and are
    /// unchanged; completed copies return `Completed`; failed copies return
    /// their stable failure error.
    pub fn cancel(&mut self) -> Result<GpuPagedKvCopyState, GpuError> {
        match self.state.get() {
            GpuPagedKvCopyState::Completed => return Ok(GpuPagedKvCopyState::Completed),
            GpuPagedKvCopyState::Failed => return Err(self.failure_error()),
            GpuPagedKvCopyState::Pending => {}
        }
        match self.request_cancel()? {
            GpuCancellationOutcome::CancellationRequestedNotInterruptible => {
                Err(GpuError::CancellationUnsupported(
                    "in-flight paged KV D2D copy cancellation is not supported".to_string(),
                ))
            }
            GpuCancellationOutcome::CompletedBeforeCancellation => {
                Ok(GpuPagedKvCopyState::Completed)
            }
            GpuCancellationOutcome::FailedRolledBack | GpuCancellationOutcome::FailedRetained => {
                Err(self.failure_error())
            }
            _ => Err(GpuError::Internal(
                "unexpected paged KV copy cancellation outcome".to_string(),
            )),
        }
    }

    pub fn transfer_reports(&self) -> Result<(GpuTransferReport, GpuTransferReport), GpuError> {
        match self.state.get() {
            GpuPagedKvCopyState::Failed => return Err(self.failure_error()),
            GpuPagedKvCopyState::Completed | GpuPagedKvCopyState::Pending => {}
        }
        let k = match self.k_transfer.query() {
            Ok(report) => report
                .ok_or_else(|| GpuError::NotReady("K D2D copy is still pending".to_string()))?,
            Err(error) => return Err(self.handle_commit_failure(error)),
        };
        let v = match self.v_transfer.query() {
            Ok(report) => report
                .ok_or_else(|| GpuError::NotReady("V D2D copy is still pending".to_string()))?,
            Err(error) => return Err(self.handle_commit_failure(error)),
        };
        Ok((k, v))
    }
}

impl Drop for GpuPagedKvCopyOperation {
    fn drop(&mut self) {
        if self.state.get() == GpuPagedKvCopyState::Pending {
            let _ = self.wait();
            if self.state.get() == GpuPagedKvCopyState::Pending {
                // Drop cannot leave ownership in a silently pending state:
                // completion was not proven, so enter terminal failed
                // retention and latch process quarantine.
                let failure = safety::new_failure(
                    GpuFailureCause::Unknown,
                    GpuFailureSource::StagingRuntime,
                    "paged KV copy dropped before completion could be proven",
                );
                self.mark_failed(failure);
            }
        }
        if self.state.get() == GpuPagedKvCopyState::Completed
            || (self.state.get() == GpuPagedKvCopyState::Failed && self.byte_restored.get())
        {
            self.release_retentions();
            return;
        }
        // Failed fail-closed: never drop the fence, retained leases or
        // pre-image backups.
        if let Some(fence) = self.completion_fence.take() {
            std::mem::forget(fence);
        }
        if let Some(leases) = self.operation_leases.get_mut().take() {
            std::mem::forget(leases);
        }
        if let Some(leases) = self.leases.get_mut().take() {
            std::mem::forget(leases);
        }
        if let Some(preimages) = self.preimages.get_mut().take() {
            std::mem::forget(preimages);
        }
    }
}

/// Destination spare block supplied for one shared source block during COW.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuPagedKvCowDestination {
    pub source_block_id: u64,
    pub destination_resource_id: u64,
    pub destination_resource_generation: u64,
}

impl GpuPagedKvCowDestination {
    pub const fn new(
        source_block_id: u64,
        destination_resource_id: u64,
        destination_resource_generation: u64,
    ) -> Self {
        Self {
            source_block_id,
            destination_resource_id,
            destination_resource_generation,
        }
    }
}

/// Result of a transactional COW write-preparation operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuPagedKvCowReport {
    pub contract_version: u32,
    pub changed: bool,
    pub sequence: GpuPagedKvSequenceObservation,
    pub copied_blocks: Vec<GpuPagedKvCopyObservation>,
    pub bytes_copied: u64,
    pub host_staging_bytes: u64,
}

/// Observation for one sequence block table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuPagedKvSequenceObservation {
    pub sequence: SeqId,
    pub generation: u64,
    pub committed_tokens: u32,
    pub capacity_tokens: u32,
    pub n_blocks: u32,
    pub block_ids: Vec<u64>,
}

/// Aggregate paged-KV session state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuPagedKvState {
    pub contract_version: u32,
    pub layout: GpuPagedKvLayout,
    pub registered_blocks: u32,
    pub mapped_blocks: u32,
    pub active_sequences: u32,
    pub metadata_transfer_bytes: u64,
    pub native_attention_paged: bool,
    pub total_block_reads: u64,
    pub total_token_writes: u64,
    pub last_table_generation: u64,
    pub registry: NativeStreamingState,
}

/// Read-only accounting for the bounded transactional scratch pool (D09).
///
/// All byte fields report actual allocated scratch capacity, including a
/// larger reused buffer leased for a smaller request. `cached_bytes` and
/// `active_capacity_bytes` together are the scratch bytes currently owned by
/// the paged-KV session; `peak_reserved_bytes` is their high-water mark.
/// `pressure_reclaim_events`, `pressure_reclaimed_buffers`,
/// `pressure_reclaimed_bytes` and `allocation_retries` report bounded D10
/// reclaim/retry activity; `allocation_retry_failures` counts retries that
/// still failed. `discard_count` remains the D09 non-pressure release/trim
/// counter and does not include pressure reclamation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct GpuPagedKvScratchObservation {
    pub contract_version: u32,
    pub max_cached_bytes: u64,
    pub max_cached_buffers: u32,
    pub cached_bytes: u64,
    pub cached_buffers: u32,
    pub active_leases: u32,
    pub active_capacity_bytes: u64,
    pub peak_reserved_bytes: u64,
    pub reuse_count: u64,
    pub allocation_requests: u64,
    pub allocation_failures: u64,
    pub allocation_retries: u64,
    pub allocation_retry_failures: u64,
    pub pressure_reclaim_events: u64,
    pub pressure_reclaimed_buffers: u64,
    pub pressure_reclaimed_bytes: u64,
    pub release_count: u64,
    pub discard_count: u64,
}

/// Coherence verdict for the native model-level GPU paged-KV tables versus
/// the Rust `PagedKvStore` mirror.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GpuPagedKvMirrorCoherence {
    /// Native tables, block references, generations, capacities and mirror
    /// retentions agree. `committed_tokens` in the mirror may lag native
    /// decode progress (`mirror <= native`); provider operations reconcile it.
    Coherent,
    /// At least one checked invariant disagrees; provider observations and
    /// mutations fail closed until a fresh coherent session is established.
    Inconsistent,
}

/// Read-only mutation-integrity observation of the native/mirror pairing.
///
/// The provider checks registered-block and active-sequence counts, every
/// mirrored sequence's native generation/block count/capacity/committed-token
/// bound, and every native paged-KV block resource's generation, reference
/// count and bound flag against the Rust mirror. `detail` names the first
/// detected mismatch without exposing native pointers.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct GpuPagedKvMirrorIntegrityObservation {
    pub contract_version: u32,
    pub coherence: GpuPagedKvMirrorCoherence,
    pub native_registered_blocks: u32,
    pub mirrored_registered_blocks: u32,
    pub native_active_sequences: u32,
    pub mirrored_sequences: u32,
    pub checked_sequences: u32,
    pub native_committed_tokens: u64,
    pub mirrored_committed_tokens: u64,
    pub committed_lag_sequences: u32,
    pub native_block_references: u64,
    pub mirrored_block_references: u64,
    pub detail: Option<String>,
}

impl GpuPagedKvMirrorIntegrityObservation {
    /// True only when every native/mirror coherence invariant passed.
    pub fn is_coherent(&self) -> bool {
        self.coherence == GpuPagedKvMirrorCoherence::Coherent
    }
}

/// Result of one native paged store/attention operation submission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuPagedKvOpObservation {
    pub layer: u32,
    pub n_tokens: u32,
    pub metadata_transfer_bytes: u64,
    pub k_payload_copy_bytes: u64,
    pub v_payload_copy_bytes: u64,
    pub synchronized: bool,
}

struct PagedKvBlockPayload {
    _k_buffer: Rc<GpuBuffer>,
    _v_buffer: Rc<GpuBuffer>,
    _keepalive: RuntimeStreamingKeepalive,
}

pub(crate) struct PreparedPagedKvBlock {
    pub k_ptr: u64,
    pub v_ptr: u64,
    pub k_bytes: u64,
    pub v_bytes: u64,
    pub ownership: NativeStreamingOwnership,
    pub device: GpuDeviceId,
    pub native_device_index: u32,
    pub alignment: u64,
    pub keepalive: RuntimeStreamingKeepalive,
}

pub(crate) fn prepare_paged_kv_block(
    k_buffer: &GpuBuffer,
    v_buffer: &GpuBuffer,
    layout: &GpuPagedKvLayout,
    descriptor: &GpuPagedKvBlockDescriptor,
) -> Result<PreparedPagedKvBlock, GpuError> {
    if descriptor.resource_id == 0
        || descriptor.resource_generation == 0
        || descriptor.block_id == 0
        || descriptor.block_generation == 0
    {
        return Err(GpuError::InvalidArgument(
            "paged KV resource id/generation and block id/generation must be nonzero".to_string(),
        ));
    }
    let derived = layout.validate()?;
    if !Arc::ptr_eq(&k_buffer.runtime_owner(), &v_buffer.runtime_owner()) {
        return Err(GpuError::InvalidArgument(
            "paged KV K and V buffers belong to different R12.0 runtimes".to_string(),
        ));
    }
    // Hold the runtime keepalive across native pointer extraction so a
    // concurrent runtime shutdown cannot destroy the allocation first.
    let keepalive = k_buffer.runtime_streaming_keepalive()?;
    let k_info = k_buffer.info()?;
    let v_info = v_buffer.info()?;
    if k_info.placement != GpuMemoryPlacement::DeviceLocal
        || v_info.placement != GpuMemoryPlacement::DeviceLocal
    {
        return Err(GpuError::Unsupported(
            "paged KV blocks require CUDA device-local K and V buffers".to_string(),
        ));
    }
    if k_info.device != v_info.device {
        return Err(GpuError::InvalidArgument(
            "paged KV K and V buffers must be on the same device".to_string(),
        ));
    }
    let k_end = descriptor
        .k_byte_offset
        .checked_add(derived.block_bytes_k)
        .ok_or_else(|| GpuError::InvalidArgument("paged KV K byte range overflow".to_string()))?;
    let v_end = descriptor
        .v_byte_offset
        .checked_add(derived.block_bytes_v)
        .ok_or_else(|| GpuError::InvalidArgument("paged KV V byte range overflow".to_string()))?;
    if k_end > k_info.byte_length {
        return Err(GpuError::SizeMismatch(format!(
            "paged KV K buffer has {} bytes but descriptor needs {}..{}",
            k_info.byte_length, descriptor.k_byte_offset, k_end
        )));
    }
    if v_end > v_info.byte_length {
        return Err(GpuError::SizeMismatch(format!(
            "paged KV V buffer has {} bytes but descriptor needs {}..{}",
            v_info.byte_length, descriptor.v_byte_offset, v_end
        )));
    }
    let (k_base, k_native_len, k_native_device) = k_buffer.native_device_pointer()?;
    let (v_base, v_native_len, v_native_device) = v_buffer.native_device_pointer()?;
    if k_native_len < k_end || v_native_len < v_end {
        return Err(GpuError::SizeMismatch(
            "paged KV native device pointer length is smaller than required block range"
                .to_string(),
        ));
    }
    if k_native_device != v_native_device || k_native_device != k_info.device.index() {
        return Err(GpuError::InvalidArgument(
            "paged KV native device index does not match buffer device".to_string(),
        ));
    }
    let k_ptr = k_base as usize as u64 + descriptor.k_byte_offset;
    let v_ptr = v_base as usize as u64 + descriptor.v_byte_offset;
    if !k_ptr.is_multiple_of(GGML_CUDA_BUFFER_ALIGNMENT)
        || !v_ptr.is_multiple_of(GGML_CUDA_BUFFER_ALIGNMENT)
    {
        return Err(GpuError::Misaligned(format!(
            "paged KV external pointers must be {GGML_CUDA_BUFFER_ALIGNMENT}-byte aligned"
        )));
    }
    let ownership = match k_info.ownership {
        GpuMemoryOwnership::Owned => NativeStreamingOwnership::RuntimeOwned,
        GpuMemoryOwnership::ExternalRegistered => NativeStreamingOwnership::Registered,
    };
    Ok(PreparedPagedKvBlock {
        k_ptr,
        v_ptr,
        k_bytes: derived.block_bytes_k,
        v_bytes: derived.block_bytes_v,
        ownership,
        device: k_info.device,
        native_device_index: k_native_device,
        alignment: k_info
            .alignment
            .max(v_info.alignment)
            .max(GGML_CUDA_BUFFER_ALIGNMENT),
        keepalive,
    })
}

fn shape_matches(got: &[usize], expected: [usize; 3]) -> bool {
    if got.len() > 3 {
        return false;
    }
    for (index, &value) in got.iter().enumerate() {
        if value != expected[index] {
            return false;
        }
    }
    expected[got.len()..].iter().all(|&value| value == 1)
}

pub(crate) fn map_streaming_error(error: StreamingError) -> GpuError {
    match error {
        StreamingError::InvalidArgument(message) => GpuError::InvalidArgument(message),
        StreamingError::Unsupported(message) => GpuError::Unsupported(message),
        StreamingError::Busy => GpuError::Busy("paged KV resource is busy".to_string()),
        StreamingError::StaleGeneration => {
            GpuError::StaleGeneration("paged KV resource generation is stale".to_string())
        }
        StreamingError::Duplicate(message) => GpuError::InvalidArgument(message),
        StreamingError::NotFound(message) => GpuError::NotFound(message),
        StreamingError::SizeMismatch(message) => GpuError::SizeMismatch(message),
        StreamingError::UnsupportedLayout(message) => {
            GpuError::Unsupported(format!("unsupported paged KV layout: {message}"))
        }
        StreamingError::Allocation(message) => GpuError::OutOfMemory(message),
        StreamingError::NotBound(message) => {
            GpuError::InvalidState(format!("paged KV resource is not bound: {message}"))
        }
        StreamingError::Conflict(message) => GpuError::Busy(message),
        StreamingError::Native { operation, status } => {
            GpuError::Internal(format!("{operation} failed with native status {status}"))
        }
    }
}

#[derive(Clone)]
pub(crate) struct PagedKvBlockMeta {
    pub block_id: u64,
    pub block_generation: u64,
    pub resource_id: u64,
    pub resource_generation: u64,
    pub k_ptr: u64,
    pub v_ptr: u64,
    pub k_bytes: u64,
    pub v_bytes: u64,
    pub k_byte_offset: u64,
    pub v_byte_offset: u64,
    pub immutable: bool,
    pub k_buffer: Rc<GpuBuffer>,
    pub v_buffer: Rc<GpuBuffer>,
}

pub(crate) struct PagedKvSequenceState {
    pub generation: u64,
    pub block_ids: Vec<u64>,
    pub committed_tokens: u32,
    _retentions: Vec<NativeStreamingRetention>,
}

pub(crate) struct PagedKvStore {
    pub(crate) registry: NativeStreamingRegistry,
    pub(crate) layout: GpuPagedKvLayout,
    pub(crate) derived: GpuPagedKvLayoutDerived,
    blocks: BTreeMap<u64, PagedKvBlockMeta>,
    by_resource: BTreeMap<(u64, u64), u64>,
    sequences: BTreeMap<SeqId, PagedKvSequenceState>,
    scratch_pool: GpuScratchPool,
    pub(crate) metadata_transfer_bytes: Cell<u64>,
}

impl PagedKvStore {
    pub(crate) fn new(layout: GpuPagedKvLayout, runtime: &GpuRuntime) -> Result<Self, GpuError> {
        let derived = layout.validate()?;
        Ok(Self {
            registry: NativeStreamingRegistry::new(),
            layout,
            derived,
            blocks: BTreeMap::new(),
            by_resource: BTreeMap::new(),
            sequences: BTreeMap::new(),
            scratch_pool: GpuScratchPool::new(
                runtime,
                DEFAULT_SCRATCH_CACHE_BYTES,
                DEFAULT_SCRATCH_CACHE_BUFFERS,
            ),
            metadata_transfer_bytes: Cell::new(0),
        })
    }

    pub(crate) fn scratch_pool_observation(&self) -> GpuPagedKvScratchObservation {
        let snapshot = self.scratch_pool.snapshot();
        GpuPagedKvScratchObservation {
            contract_version: CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION,
            max_cached_bytes: snapshot.max_cached_bytes,
            max_cached_buffers: u32::try_from(snapshot.max_cached_buffers).unwrap_or(u32::MAX),
            cached_bytes: snapshot.cached_bytes,
            cached_buffers: u32::try_from(snapshot.cached_buffers).unwrap_or(u32::MAX),
            active_leases: u32::try_from(snapshot.active_leases).unwrap_or(u32::MAX),
            active_capacity_bytes: snapshot.active_capacity_bytes,
            peak_reserved_bytes: snapshot.peak_reserved_bytes,
            reuse_count: snapshot.reuse_count,
            allocation_requests: snapshot.allocation_requests,
            allocation_failures: snapshot.allocation_failures,
            allocation_retries: snapshot.allocation_retries,
            allocation_retry_failures: snapshot.allocation_retry_failures,
            pressure_reclaim_events: snapshot.pressure_reclaim_events,
            pressure_reclaimed_buffers: snapshot.pressure_reclaimed_buffers,
            pressure_reclaimed_bytes: snapshot.pressure_reclaimed_bytes,
            release_count: snapshot.release_count,
            discard_count: snapshot.discard_count,
        }
    }

    pub(crate) fn set_scratch_cache_limit(&self, max_cached_bytes: u64, max_cached_buffers: usize) {
        self.scratch_pool
            .set_cache_limit(max_cached_bytes, max_cached_buffers);
    }

    pub(crate) fn validate_block_registration(
        &self,
        descriptor: &GpuPagedKvBlockDescriptor,
        prepared: &PreparedPagedKvBlock,
    ) -> Result<NativeStreamingResourceDescriptor, GpuError> {
        if self.blocks.contains_key(&descriptor.block_id) {
            return Err(GpuError::InvalidArgument(format!(
                "paged KV block_id {} is already registered",
                descriptor.block_id
            )));
        }
        if self
            .by_resource
            .contains_key(&(descriptor.resource_id, descriptor.resource_generation))
        {
            return Err(GpuError::InvalidArgument(format!(
                "paged KV resource {} generation {} is already registered",
                descriptor.resource_id, descriptor.resource_generation
            )));
        }
        let resource_descriptor = NativeStreamingResourceDescriptor {
            kind: StreamingResourceKind::PagedKv,
            resource_id: descriptor.resource_id,
            resource_generation: descriptor.resource_generation,
            tensor_name: Some(format!("paged_kv_block:{}", descriptor.block_id)),
            expert: None,
            layer: None,
            byte_size: prepared.k_bytes + prepared.v_bytes,
            alignment: prepared.alignment,
            placement: NativeStreamingPlacement::ExternalDevice,
            ownership: prepared.ownership,
            immutable: descriptor.immutable,
            device: Some(prepared.device),
        };
        self.registry
            .validate_registration(&resource_descriptor)
            .map_err(map_streaming_error)?;
        Ok(resource_descriptor)
    }

    pub(crate) fn commit_block_registration(
        &mut self,
        k_buffer: GpuBuffer,
        v_buffer: GpuBuffer,
        descriptor: &GpuPagedKvBlockDescriptor,
        prepared: PreparedPagedKvBlock,
        resource_descriptor: NativeStreamingResourceDescriptor,
        evidence: NativeBindingEvidence,
    ) -> GpuPagedKvBlockObservation {
        assert!(
            !self.blocks.contains_key(&descriptor.block_id),
            "prevalidated paged KV block_id {} is already registered",
            descriptor.block_id
        );
        assert!(
            !self
                .by_resource
                .contains_key(&(descriptor.resource_id, descriptor.resource_generation)),
            "prevalidated paged KV resource {} generation {} is already registered",
            descriptor.resource_id,
            descriptor.resource_generation
        );
        let k_buffer_shared = Rc::new(k_buffer);
        let v_buffer_shared = Rc::new(v_buffer);
        let observation = self.registry.register_prevalidated(
            resource_descriptor,
            Box::new(PagedKvBlockPayload {
                _k_buffer: Rc::clone(&k_buffer_shared),
                _v_buffer: Rc::clone(&v_buffer_shared),
                _keepalive: prepared.keepalive,
            }),
            evidence,
        );
        let block_observation = GpuPagedKvBlockObservation {
            observation,
            block_id: descriptor.block_id,
            block_generation: descriptor.block_generation,
            k_bytes: prepared.k_bytes,
            v_bytes: prepared.v_bytes,
            sequence_refs: 0,
            mapped_logical_blocks: 0,
            device_pointer_verified: true,
        };
        self.blocks.insert(
            descriptor.block_id,
            PagedKvBlockMeta {
                block_id: descriptor.block_id,
                block_generation: descriptor.block_generation,
                resource_id: descriptor.resource_id,
                resource_generation: descriptor.resource_generation,
                k_ptr: prepared.k_ptr,
                v_ptr: prepared.v_ptr,
                k_bytes: prepared.k_bytes,
                v_bytes: prepared.v_bytes,
                k_byte_offset: descriptor.k_byte_offset,
                v_byte_offset: descriptor.v_byte_offset,
                immutable: descriptor.immutable,
                k_buffer: k_buffer_shared,
                v_buffer: v_buffer_shared,
            },
        );
        self.by_resource.insert(
            (descriptor.resource_id, descriptor.resource_generation),
            descriptor.block_id,
        );
        block_observation
    }

    pub(crate) fn register_block(
        &mut self,
        k_buffer: GpuBuffer,
        v_buffer: GpuBuffer,
        descriptor: &GpuPagedKvBlockDescriptor,
        prepared: PreparedPagedKvBlock,
        evidence: NativeBindingEvidence,
    ) -> Result<NativeStreamingObservation, GpuError> {
        let resource_descriptor = self.validate_block_registration(descriptor, &prepared)?;
        Ok(self
            .commit_block_registration(
                k_buffer,
                v_buffer,
                descriptor,
                prepared,
                resource_descriptor,
                evidence,
            )
            .observation)
    }

    fn sequence_ref_counts(&self) -> BTreeMap<u64, u32> {
        let mut counts = BTreeMap::new();
        for sequence in self.sequences.values() {
            for block_id in &sequence.block_ids {
                *counts.entry(*block_id).or_insert(0) += 1;
            }
        }
        counts
    }

    pub(crate) fn sync_sequence_committed_tokens(
        &mut self,
        sequence: SeqId,
        committed_tokens: u32,
    ) -> Result<(), GpuError> {
        let state = self.sequences.get_mut(&sequence).ok_or_else(|| {
            GpuError::NotFound(format!("paged KV sequence {sequence} is not mapped"))
        })?;
        state.committed_tokens = committed_tokens;
        Ok(())
    }

    pub(crate) fn sequence_state(
        &self,
        sequence: SeqId,
    ) -> Result<&PagedKvSequenceState, GpuError> {
        self.sequences
            .get(&sequence)
            .ok_or_else(|| GpuError::NotFound(format!("paged KV sequence {sequence}")))
    }

    pub(crate) fn validate_sequence_binding(
        &self,
        sequence: SeqId,
        generation: u64,
        expected_generation: u64,
        block_ids: &[u64],
        committed_tokens: u32,
    ) -> Result<Vec<NativeStreamingRetention>, GpuError> {
        if sequence >= MAX_PAGED_SEQUENCES {
            return Err(GpuError::InvalidArgument(format!(
                "paged KV sequence {sequence} is outside 0..{MAX_PAGED_SEQUENCES}"
            )));
        }
        if generation == 0 {
            return Err(GpuError::InvalidArgument(
                "paged KV sequence generation must be nonzero".to_string(),
            ));
        }
        let current = self
            .sequences
            .get(&sequence)
            .map(|state| state.generation)
            .unwrap_or(0);
        if expected_generation != current {
            return Err(GpuError::StaleGeneration(format!(
                "paged KV sequence {sequence} expected generation {expected_generation}, actual {current}"
            )));
        }
        if block_ids.is_empty() {
            return Err(GpuError::InvalidArgument(
                "paged KV sequence mapping must not be empty".to_string(),
            ));
        }
        let capacity = (block_ids.len() as u64)
            .checked_mul(self.layout.block_tokens as u64)
            .ok_or_else(|| {
                GpuError::InvalidArgument("paged KV sequence capacity overflow".to_string())
            })?;
        if capacity > u32::MAX as u64 || committed_tokens as u64 > capacity {
            return Err(GpuError::InvalidArgument(format!(
                "paged KV committed_tokens {committed_tokens} exceed capacity {capacity}"
            )));
        }
        let mut seen = BTreeMap::new();
        let mut retentions = Vec::with_capacity(block_ids.len());
        for block_id in block_ids {
            if seen.insert(*block_id, ()).is_some() {
                return Err(GpuError::InvalidArgument(format!(
                    "paged KV sequence mapping contains duplicate block {block_id}"
                )));
            }
            let meta = self.blocks.get(block_id).ok_or_else(|| {
                GpuError::NotFound(format!("paged KV block {block_id} is not registered"))
            })?;
            let retention = self
                .registry
                .retention(meta.resource_id, meta.resource_generation)
                .map_err(map_streaming_error)?;
            retentions.push(retention);
        }
        Ok(retentions)
    }

    pub(crate) fn commit_sequence_binding(
        &mut self,
        sequence: SeqId,
        generation: u64,
        block_ids: &[u64],
        committed_tokens: u32,
        retentions: Vec<NativeStreamingRetention>,
    ) -> GpuPagedKvSequenceObservation {
        let old = self.sequences.insert(
            sequence,
            PagedKvSequenceState {
                generation,
                block_ids: block_ids.to_vec(),
                committed_tokens,
                _retentions: retentions,
            },
        );
        drop(old);
        let capacity_tokens = (block_ids.len() as u32).saturating_mul(self.layout.block_tokens);
        GpuPagedKvSequenceObservation {
            sequence,
            generation,
            committed_tokens,
            capacity_tokens,
            n_blocks: block_ids.len() as u32,
            block_ids: block_ids.to_vec(),
        }
    }

    pub(crate) fn bind_sequence(
        &mut self,
        sequence: SeqId,
        generation: u64,
        expected_generation: u64,
        block_ids: &[u64],
        committed_tokens: u32,
    ) -> Result<GpuPagedKvSequenceObservation, GpuError> {
        let retentions = self.validate_sequence_binding(
            sequence,
            generation,
            expected_generation,
            block_ids,
            committed_tokens,
        )?;
        Ok(self.commit_sequence_binding(
            sequence,
            generation,
            block_ids,
            committed_tokens,
            retentions,
        ))
    }

    pub(crate) fn validate_unbind_sequence(
        &self,
        sequence: SeqId,
        expected_generation: u64,
    ) -> Result<(), GpuError> {
        match self.sequences.get(&sequence) {
            Some(state) => {
                if state.generation != expected_generation {
                    return Err(GpuError::StaleGeneration(format!(
                        "paged KV sequence {sequence} expected generation {expected_generation}, actual {}",
                        state.generation
                    )));
                }
                Ok(())
            }
            None => {
                if expected_generation == 0 {
                    Ok(())
                } else {
                    Err(GpuError::StaleGeneration(format!(
                        "paged KV sequence {sequence} is absent; expected generation {expected_generation}"
                    )))
                }
            }
        }
    }

    pub(crate) fn unbind_sequence(
        &mut self,
        sequence: SeqId,
        expected_generation: u64,
    ) -> Result<(), GpuError> {
        self.validate_unbind_sequence(sequence, expected_generation)?;
        match self.sequences.remove(&sequence) {
            Some(state) => {
                drop(state);
                Ok(())
            }
            None => Ok(()),
        }
    }

    pub(crate) fn block_by_resource(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<&PagedKvBlockMeta, GpuError> {
        let block_id = self
            .by_resource
            .get(&(resource_id, generation))
            .copied()
            .ok_or_else(|| {
                GpuError::NotFound(format!(
                    "paged KV resource {resource_id} generation {generation}"
                ))
            })?;
        self.blocks
            .get(&block_id)
            .ok_or_else(|| GpuError::Internal("paged KV block metadata missing".to_string()))
    }

    pub(crate) fn block_by_id(&self, block_id: u64) -> Option<&PagedKvBlockMeta> {
        self.blocks.get(&block_id)
    }

    pub(crate) fn observation_for_block(
        &self,
        meta: &PagedKvBlockMeta,
    ) -> Result<GpuPagedKvBlockObservation, GpuError> {
        let observation = self
            .registry
            .observation(meta.resource_id, meta.resource_generation)
            .map_err(map_streaming_error)?;
        let mut sequence_refs = 0u32;
        let mut mapped_logical_blocks = 0u32;
        for sequence in self.sequences.values() {
            for block_id in &sequence.block_ids {
                if *block_id == meta.block_id {
                    sequence_refs = sequence_refs.saturating_add(1);
                    mapped_logical_blocks = mapped_logical_blocks.saturating_add(1);
                }
            }
        }
        Ok(GpuPagedKvBlockObservation {
            observation,
            block_id: meta.block_id,
            block_generation: meta.block_generation,
            k_bytes: meta.k_bytes,
            v_bytes: meta.v_bytes,
            sequence_refs,
            mapped_logical_blocks,
            device_pointer_verified: true,
        })
    }

    pub(crate) fn block_observation(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<GpuPagedKvBlockObservation, GpuError> {
        let meta = self.block_by_resource(resource_id, generation)?;
        self.observation_for_block(meta)
    }

    pub(crate) fn block_observations(&self) -> Result<Vec<GpuPagedKvBlockObservation>, GpuError> {
        let mut result = Vec::with_capacity(self.blocks.len());
        for meta in self.blocks.values() {
            result.push(self.observation_for_block(meta)?);
        }
        Ok(result)
    }

    pub(crate) fn sequence_observation(
        &self,
        sequence: SeqId,
    ) -> Result<GpuPagedKvSequenceObservation, GpuError> {
        let state = self.sequence_state(sequence)?;
        Ok(GpuPagedKvSequenceObservation {
            sequence,
            generation: state.generation,
            committed_tokens: state.committed_tokens,
            capacity_tokens: (state.block_ids.len() as u32)
                .saturating_mul(self.layout.block_tokens),
            n_blocks: state.block_ids.len() as u32,
            block_ids: state.block_ids.clone(),
        })
    }

    pub(crate) fn sequence_observations(&self) -> Vec<GpuPagedKvSequenceObservation> {
        self.sequences
            .iter()
            .map(|(sequence, state)| GpuPagedKvSequenceObservation {
                sequence: *sequence,
                generation: state.generation,
                committed_tokens: state.committed_tokens,
                capacity_tokens: (state.block_ids.len() as u32)
                    .saturating_mul(self.layout.block_tokens),
                n_blocks: state.block_ids.len() as u32,
                block_ids: state.block_ids.clone(),
            })
            .collect()
    }

    pub(crate) fn release_block(
        &mut self,
        resource_id: u64,
        generation: u64,
    ) -> Result<NativeStreamingReleaseOutcome, GpuError> {
        let block_id = self
            .by_resource
            .get(&(resource_id, generation))
            .copied()
            .ok_or_else(|| {
                GpuError::NotFound(format!(
                    "paged KV resource {resource_id} generation {generation}"
                ))
            })?;
        if self
            .sequence_ref_counts()
            .get(&block_id)
            .copied()
            .unwrap_or(0)
            > 0
        {
            return Err(GpuError::Busy(format!(
                "paged KV block {block_id} is referenced by an active sequence mapping; unbind the sequence first"
            )));
        }
        let outcome = self
            .registry
            .release(resource_id, generation)
            .map_err(map_streaming_error)?;
        self.blocks.remove(&block_id);
        self.by_resource.remove(&(resource_id, generation));
        Ok(outcome)
    }

    pub(crate) fn release_block_with_completion(
        &mut self,
        resource_id: u64,
        generation: u64,
    ) -> Result<
        (
            NativeStreamingReleaseOutcome,
            NativeStreamingReleaseCompletion,
        ),
        GpuError,
    > {
        if let Some(outcome) = self.registry.released_outcome(resource_id, generation) {
            let completion = self
                .registry
                .release_completion(resource_id, generation)
                .map_err(map_streaming_error)?;
            return Ok((outcome, completion));
        }
        let block_id = self
            .by_resource
            .get(&(resource_id, generation))
            .copied()
            .ok_or_else(|| {
                GpuError::NotFound(format!(
                    "paged KV resource {resource_id} generation {generation}"
                ))
            })?;
        if self
            .sequence_ref_counts()
            .get(&block_id)
            .copied()
            .unwrap_or(0)
            > 0
        {
            return Err(GpuError::Busy(format!(
                "paged KV block {block_id} is referenced by an active sequence mapping; unbind the sequence first"
            )));
        }
        let (outcome, completion) = self
            .registry
            .release_with_completion(resource_id, generation)
            .map_err(map_streaming_error)?;
        self.blocks.remove(&block_id);
        self.by_resource.remove(&(resource_id, generation));
        Ok((outcome, completion))
    }

    pub(crate) fn release_completion(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<NativeStreamingReleaseCompletion, GpuError> {
        self.registry
            .release_completion(resource_id, generation)
            .map_err(map_streaming_error)
    }

    pub(crate) fn released_outcome(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Option<NativeStreamingReleaseOutcome> {
        self.registry.released_outcome(resource_id, generation)
    }

    pub(crate) fn state(&self) -> NativeStreamingState {
        self.registry.state()
    }

    pub(crate) fn sync_native_io(
        &self,
        block_id: u64,
        read_count: u64,
        write_count: u64,
    ) -> Result<(), GpuError> {
        let meta = self
            .blocks
            .get(&block_id)
            .ok_or_else(|| GpuError::NotFound(format!("paged KV block {block_id}")))?;
        self.registry
            .sync_io_counts(
                meta.resource_id,
                meta.resource_generation,
                read_count,
                write_count,
            )
            .map_err(map_streaming_error)
    }

    pub(crate) fn blocks_count(&self) -> usize {
        self.blocks.len()
    }

    pub(crate) fn sequences_count(&self) -> usize {
        self.sequences.len()
    }

    pub(crate) fn block_ids_sorted(&self) -> Vec<u64> {
        self.blocks.keys().copied().collect()
    }
}

pub(crate) struct PagedKvCowPlan {
    pub sequence: SeqId,
    pub expected_generation: u64,
    pub new_generation: u64,
    pub new_block_ids: Vec<u64>,
    pub committed_tokens: u32,
    pub copies: Vec<(PagedKvBlockMeta, PagedKvBlockMeta)>,
    pub retentions: Vec<NativeStreamingRetention>,
    pub changed: bool,
}

impl PagedKvStore {
    pub(crate) fn validate_copy_blocks(
        &self,
        source_resource_id: u64,
        source_generation: u64,
        destination_resource_id: u64,
        destination_generation: u64,
    ) -> Result<(PagedKvBlockMeta, PagedKvBlockMeta), GpuError> {
        let source = self
            .block_by_resource(source_resource_id, source_generation)?
            .clone();
        let destination = self
            .block_by_resource(destination_resource_id, destination_generation)?
            .clone();
        if source.block_id == destination.block_id
            || (source.resource_id == destination.resource_id
                && source.resource_generation == destination.resource_generation)
        {
            return Err(GpuError::InvalidArgument(
                "paged KV copy source and destination must differ".to_string(),
            ));
        }
        if destination.immutable {
            return Err(GpuError::Unsupported(
                "paged KV copy destination block is immutable".to_string(),
            ));
        }
        let dest_refs = self
            .sequence_ref_counts()
            .get(&destination.block_id)
            .copied()
            .unwrap_or(0);
        if dest_refs > 0 {
            return Err(GpuError::Busy(format!(
                "paged KV copy destination block {} is referenced by an active sequence mapping",
                destination.block_id
            )));
        }
        if !Arc::ptr_eq(
            &source.k_buffer.runtime_owner(),
            &destination.k_buffer.runtime_owner(),
        ) || !Arc::ptr_eq(
            &source.v_buffer.runtime_owner(),
            &destination.v_buffer.runtime_owner(),
        ) {
            return Err(GpuError::InvalidArgument(
                "paged KV copy blocks belong to different R12.0 runtimes".to_string(),
            ));
        }
        if source.k_bytes != destination.k_bytes || source.v_bytes != destination.v_bytes {
            return Err(GpuError::SizeMismatch(
                "paged KV copy block byte sizes differ".to_string(),
            ));
        }
        Ok((source, destination))
    }

    pub(crate) fn prepare_fork_sequence(
        &self,
        source_sequence: SeqId,
        destination_sequence: SeqId,
        destination_generation: u64,
        expected_destination_generation: u64,
    ) -> Result<(Vec<u64>, u32, Vec<NativeStreamingRetention>), GpuError> {
        if source_sequence == destination_sequence {
            return Err(GpuError::InvalidArgument(
                "paged KV fork source and destination sequences must differ".to_string(),
            ));
        }
        let source = self.sequence_state(source_sequence)?;
        let block_ids = source.block_ids.clone();
        let committed_tokens = source.committed_tokens;
        let retentions = self.validate_sequence_binding(
            destination_sequence,
            destination_generation,
            expected_destination_generation,
            &block_ids,
            committed_tokens,
        )?;
        Ok((block_ids, committed_tokens, retentions))
    }

    pub(crate) fn fork_sequence(
        &mut self,
        source_sequence: SeqId,
        destination_sequence: SeqId,
        destination_generation: u64,
        expected_destination_generation: u64,
    ) -> Result<GpuPagedKvSequenceObservation, GpuError> {
        let (block_ids, committed_tokens, retentions) = self.prepare_fork_sequence(
            source_sequence,
            destination_sequence,
            destination_generation,
            expected_destination_generation,
        )?;
        Ok(self.commit_sequence_binding(
            destination_sequence,
            destination_generation,
            &block_ids,
            committed_tokens,
            retentions,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_fork_sequence_from_native(
        &self,
        source_sequence: SeqId,
        source_generation: u64,
        source_n_blocks: u32,
        source_committed_tokens: u32,
        destination_sequence: SeqId,
        destination_generation: u64,
        expected_destination_generation: u64,
    ) -> Result<(Vec<u64>, u32, Vec<NativeStreamingRetention>), GpuError> {
        if source_sequence == destination_sequence {
            return Err(GpuError::InvalidArgument(
                "paged KV fork source and destination sequences must differ".to_string(),
            ));
        }
        let source = self.sequence_state(source_sequence)?;
        if source.generation != source_generation {
            return Err(GpuError::StaleGeneration(format!(
                "paged KV source sequence {source_sequence} native generation {source_generation} does not match mirrored generation {}",
                source.generation
            )));
        }
        if source.block_ids.len() != source_n_blocks as usize {
            return Err(GpuError::InvalidState(format!(
                "paged KV source sequence {source_sequence} native block count {source_n_blocks} does not match mirrored {}",
                source.block_ids.len()
            )));
        }
        let capacity = (source.block_ids.len() as u64)
            .checked_mul(self.layout.block_tokens as u64)
            .ok_or_else(|| {
                GpuError::InvalidArgument("paged KV fork capacity overflow".to_string())
            })?;
        if capacity > u32::MAX as u64 || source_committed_tokens as u64 > capacity {
            return Err(GpuError::InvalidState(format!(
                "paged KV source sequence {source_sequence} native committed_tokens {source_committed_tokens} exceed capacity {capacity}"
            )));
        }
        if source_committed_tokens < source.committed_tokens {
            return Err(GpuError::InvalidState(format!(
                "paged KV source sequence {source_sequence} native committed_tokens {source_committed_tokens} is behind mirrored committed_tokens {}",
                source.committed_tokens
            )));
        }
        let block_ids = source.block_ids.clone();
        let retentions = self.validate_sequence_binding(
            destination_sequence,
            destination_generation,
            expected_destination_generation,
            &block_ids,
            source_committed_tokens,
        )?;
        Ok((block_ids, source_committed_tokens, retentions))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_fork_sequence(
        &mut self,
        source_sequence: SeqId,
        source_committed_tokens: u32,
        destination_sequence: SeqId,
        destination_generation: u64,
        block_ids: &[u64],
        committed_tokens: u32,
        retentions: Vec<NativeStreamingRetention>,
    ) -> GpuPagedKvSequenceObservation {
        if let Some(source) = self.sequences.get_mut(&source_sequence) {
            source.committed_tokens = source_committed_tokens;
        }
        self.commit_sequence_binding(
            destination_sequence,
            destination_generation,
            block_ids,
            committed_tokens,
            retentions,
        )
    }

    pub(crate) fn plan_cow_write(
        &self,
        sequence: SeqId,
        positions: &[i32],
        destinations: &[GpuPagedKvCowDestination],
        expected_sequence_generation: u64,
    ) -> Result<PagedKvCowPlan, GpuError> {
        if positions.is_empty() {
            return Err(GpuError::InvalidArgument(
                "COW paged KV write preparation requires at least one position".to_string(),
            ));
        }
        let state = self.sequence_state(sequence)?;
        if state.generation != expected_sequence_generation {
            return Err(GpuError::StaleGeneration(format!(
                "paged KV sequence {sequence} expected generation {expected_sequence_generation}, actual {}",
                state.generation
            )));
        }
        let block_ids = state.block_ids.clone();
        let committed_tokens = state.committed_tokens;
        let capacity = (block_ids.len() as u32).saturating_mul(self.layout.block_tokens);
        let refs = self.sequence_ref_counts();
        let mut needed: BTreeMap<u64, PagedKvBlockMeta> = BTreeMap::new();
        for &pos in positions {
            if pos < 0 || pos as u32 >= capacity {
                return Err(GpuError::InvalidArgument(format!(
                    "paged KV position {pos} is outside sequence {sequence} capacity {capacity}"
                )));
            }
            let logical = pos as u32 / self.layout.block_tokens;
            let block_id = block_ids[logical as usize];
            let meta = self.block_by_id(block_id).ok_or_else(|| {
                GpuError::Internal("paged KV sequence references missing block".to_string())
            })?;
            if meta.immutable || refs.get(&block_id).copied().unwrap_or(0) > 1 {
                needed.entry(block_id).or_insert_with(|| meta.clone());
            }
        }
        if needed.is_empty() {
            return Ok(PagedKvCowPlan {
                sequence,
                expected_generation: expected_sequence_generation,
                new_generation: state.generation,
                new_block_ids: block_ids,
                committed_tokens,
                copies: Vec::new(),
                retentions: Vec::new(),
                changed: false,
            });
        }
        let mut dest_map = BTreeMap::new();
        for destination in destinations {
            if dest_map
                .insert(destination.source_block_id, *destination)
                .is_some()
            {
                return Err(GpuError::InvalidArgument(format!(
                    "duplicate COW destination for source block {}",
                    destination.source_block_id
                )));
            }
        }
        let mut used_destination_blocks = BTreeSet::new();
        let mut copies = Vec::with_capacity(needed.len());
        let mut new_block_ids = block_ids.clone();
        for (source_block_id, source_meta) in needed {
            let destination = dest_map.get(&source_block_id).ok_or_else(|| {
                GpuError::InvalidArgument(format!(
                    "missing COW destination for shared/immutable source block {source_block_id}"
                ))
            })?;
            let destination_meta = self
                .block_by_resource(
                    destination.destination_resource_id,
                    destination.destination_resource_generation,
                )?
                .clone();
            if destination_meta.block_id == source_block_id {
                return Err(GpuError::InvalidArgument(
                    "COW destination block equals source block".to_string(),
                ));
            }
            if destination_meta.immutable {
                return Err(GpuError::Unsupported(
                    "COW destination block must be mutable".to_string(),
                ));
            }
            if refs.get(&destination_meta.block_id).copied().unwrap_or(0) > 0
                || block_ids.contains(&destination_meta.block_id)
            {
                return Err(GpuError::Busy(format!(
                    "COW destination block {} is already mapped by a sequence",
                    destination_meta.block_id
                )));
            }
            if !used_destination_blocks.insert(destination_meta.block_id) {
                return Err(GpuError::InvalidArgument(
                    "COW destinations use the same destination block more than once".to_string(),
                ));
            }
            if !Arc::ptr_eq(
                &source_meta.k_buffer.runtime_owner(),
                &destination_meta.k_buffer.runtime_owner(),
            ) || !Arc::ptr_eq(
                &source_meta.v_buffer.runtime_owner(),
                &destination_meta.v_buffer.runtime_owner(),
            ) {
                return Err(GpuError::InvalidArgument(
                    "COW source and destination blocks belong to different runtimes".to_string(),
                ));
            }
            for entry in &mut new_block_ids {
                if *entry == source_block_id {
                    *entry = destination_meta.block_id;
                }
            }
            copies.push((source_meta, destination_meta));
        }
        let new_generation = expected_sequence_generation
            .checked_add(1)
            .ok_or_else(|| GpuError::InvalidArgument("sequence generation overflow".to_string()))?;
        let retentions = self.validate_sequence_binding(
            sequence,
            new_generation,
            expected_sequence_generation,
            &new_block_ids,
            committed_tokens,
        )?;
        Ok(PagedKvCowPlan {
            sequence,
            expected_generation: expected_sequence_generation,
            new_generation,
            new_block_ids,
            committed_tokens,
            copies,
            retentions,
            changed: true,
        })
    }

    pub(crate) fn shared_block_observations(
        &self,
    ) -> Result<Vec<GpuPagedKvBlockObservation>, GpuError> {
        let mut result = Vec::new();
        for observation in self.block_observations()? {
            if observation.sequence_refs > 1 {
                result.push(observation);
            }
        }
        Ok(result)
    }
}

struct PagedKvPreimage {
    destination: PagedKvBlockMeta,
    backup_k: GpuScratchLease,
    backup_v: GpuScratchLease,
    staged: bool,
}

struct PagedKvPreimages {
    runtime: GpuRuntime,
    device: GpuDeviceId,
    entries: Vec<PagedKvPreimage>,
}

struct PagedKvSubmittedCopy {
    k_transfer: GpuTransfer,
    v_transfer: GpuTransfer,
    completion_fence: GpuResourceFence,
}

struct PagedKvCommitSubmitFailure {
    error: GpuError,
    commit_transfers_quiescent: bool,
    k_may_have_written: bool,
    v_may_have_written: bool,
}

fn release_byte_transaction_resources(
    operation_leases: &mut Option<Vec<NativeStreamingOperationLease>>,
    leases: &mut Option<Vec<NativeStreamingLease>>,
    preimages: &mut Option<PagedKvPreimages>,
) {
    let _ = operation_leases.take();
    let _ = leases.take();
    let _ = preimages.take();
}

fn fail_closed_byte_transaction(
    operation_leases: &mut Option<Vec<NativeStreamingOperationLease>>,
    leases: &mut Option<Vec<NativeStreamingLease>>,
    preimages: &mut Option<PagedKvPreimages>,
    message: String,
) -> GpuError {
    let failure = safety::new_failure(
        GpuFailureCause::Unknown,
        GpuFailureSource::StagingRuntime,
        &message,
    );
    let mut resources = BTreeSet::new();
    if let Some(operations) = operation_leases.as_ref() {
        for operation in operations {
            operation.quarantine(failure.clone());
            for reference in operation.resources() {
                resources.insert(reference.resource_id);
            }
        }
    }
    if let Some(resource_leases) = leases.as_ref() {
        for lease in resource_leases {
            resources.insert(lease.resource_id());
        }
    }
    safety::latch_process(&failure, 1, resources.len() as u64);
    if let Some(operations) = operation_leases.take() {
        std::mem::forget(operations);
    }
    if let Some(resource_leases) = leases.take() {
        std::mem::forget(resource_leases);
    }
    if let Some(preimages) = preimages.take() {
        std::mem::forget(preimages);
    }
    GpuError::Internal(message)
}

fn abort_submitted_byte_transaction(
    transfers: &[&GpuTransfer],
    operation_leases: &mut Option<Vec<NativeStreamingOperationLease>>,
    leases: &mut Option<Vec<NativeStreamingLease>>,
    preimages: &mut Option<PagedKvPreimages>,
    error: GpuError,
) -> GpuError {
    let mut wait_failure: Option<GpuError> = None;
    for transfer in transfers {
        match transfer.wait() {
            Ok(report) if report.completed => {}
            Ok(_) => {
                wait_failure = Some(GpuError::Internal(
                    "paged KV byte transaction wait returned an incomplete report".to_string(),
                ));
                break;
            }
            Err(wait_error) => {
                wait_failure = Some(wait_error);
                break;
            }
        }
    }
    if let Some(wait_error) = wait_failure {
        let message = format!(
            "paged KV byte transaction failed and completion could not be proven: {wait_error}"
        );
        return fail_closed_byte_transaction(operation_leases, leases, preimages, message);
    }
    release_byte_transaction_resources(operation_leases, leases, preimages);
    error
}

fn verify_async_d2d_submission(transfer: &GpuTransfer, label: &str) -> Result<(), GpuError> {
    if transfer.direction() != GpuTransferDirection::DeviceToDevice
        || !transfer.initial_report().asynchronous
        || transfer.initial_report().pinned_host
    {
        return Err(GpuError::Unsupported(format!(
            "paged KV {label} did not submit an asynchronous CUDA D2D transfer"
        )));
    }
    Ok(())
}

fn wait_d2d_transfer_completed(transfer: &GpuTransfer, label: &str) -> Result<(), GpuError> {
    let report = transfer.wait()?;
    if !report.completed {
        return Err(GpuError::Internal(format!(
            "paged KV {label} did not complete"
        )));
    }
    Ok(())
}

fn stage_paged_kv_preimages(
    scratch_pool: &GpuScratchPool,
    runtime: &GpuRuntime,
    stream: &GpuStream,
    destinations: &[PagedKvBlockMeta],
    operation_leases: &mut Option<Vec<NativeStreamingOperationLease>>,
    leases: &mut Option<Vec<NativeStreamingLease>>,
    preimages: &mut Option<PagedKvPreimages>,
) -> Result<(), GpuError> {
    if destinations.is_empty() {
        return Ok(());
    }
    let owner = runtime.owner_inner();
    let mut device: Option<GpuDeviceId> = None;
    for destination in destinations {
        let k_info = match destination.k_buffer.info() {
            Ok(info) => info,
            Err(error) => {
                release_byte_transaction_resources(operation_leases, leases, preimages);
                return Err(error);
            }
        };
        let v_info = match destination.v_buffer.info() {
            Ok(info) => info,
            Err(error) => {
                release_byte_transaction_resources(operation_leases, leases, preimages);
                return Err(error);
            }
        };
        let validation = if k_info.placement != GpuMemoryPlacement::DeviceLocal
            || v_info.placement != GpuMemoryPlacement::DeviceLocal
            || k_info.device != v_info.device
        {
            Err(GpuError::InvalidArgument(
                "paged KV byte transaction requires device-local K/V blocks on one device"
                    .to_string(),
            ))
        } else if !destination.k_buffer.belongs_to_runtime(&owner)
            || !destination.v_buffer.belongs_to_runtime(&owner)
        {
            Err(GpuError::InvalidArgument(
                "paged KV byte transaction blocks belong to a different R12.0 GPU runtime"
                    .to_string(),
            ))
        } else if device.is_some_and(|expected| expected != k_info.device) {
            Err(GpuError::InvalidArgument(
                "paged KV byte transaction blocks belong to different devices".to_string(),
            ))
        } else {
            Ok(k_info.device)
        };
        match validation {
            Ok(current) => {
                if device.is_none() {
                    device = Some(current);
                }
            }
            Err(error) => {
                release_byte_transaction_resources(operation_leases, leases, preimages);
                return Err(error);
            }
        }
    }
    let device = device.expect("nonempty destinations");
    *preimages = Some(PagedKvPreimages {
        runtime: GpuRuntime::from_inner(owner),
        device,
        entries: Vec::with_capacity(destinations.len()),
    });
    for destination in destinations {
        let backup_k = match scratch_pool.acquire_device(runtime, device, destination.k_bytes) {
            Ok(lease) => lease,
            Err(error) => {
                release_byte_transaction_resources(operation_leases, leases, preimages);
                return Err(error);
            }
        };
        let backup_v = match scratch_pool.acquire_device(runtime, device, destination.v_bytes) {
            Ok(lease) => lease,
            Err(error) => {
                drop(backup_k);
                release_byte_transaction_resources(operation_leases, leases, preimages);
                return Err(error);
            }
        };
        preimages
            .as_mut()
            .expect("preimages initialized")
            .entries
            .push(PagedKvPreimage {
                destination: destination.clone(),
                backup_k,
                backup_v,
                staged: false,
            });
        let k_submission = {
            let preimages_ref = preimages.as_ref().expect("preimages initialized");
            let entry = preimages_ref
                .entries
                .last()
                .expect("preimage entry was inserted");
            runtime.submit_transfer(
                stream,
                GpuTransferRequest::between(
                    &entry.destination.k_buffer,
                    entry.destination.k_byte_offset,
                    entry.backup_k.buffer(),
                    0,
                    entry.destination.k_bytes,
                ),
            )
        };
        let k_transfer = match k_submission {
            Ok(transfer) => transfer,
            Err(error) => {
                let error = abort_submitted_byte_transaction(
                    &[],
                    operation_leases,
                    leases,
                    preimages,
                    error,
                );
                return Err(error);
            }
        };
        if let Err(error) = verify_async_d2d_submission(&k_transfer, "pre-image K copy") {
            let error = abort_submitted_byte_transaction(
                &[&k_transfer],
                operation_leases,
                leases,
                preimages,
                error,
            );
            return Err(error);
        }
        let v_submission = {
            let preimages_ref = preimages.as_ref().expect("preimages initialized");
            let entry = preimages_ref
                .entries
                .last()
                .expect("preimage entry was inserted");
            runtime.submit_transfer(
                stream,
                GpuTransferRequest::between(
                    &entry.destination.v_buffer,
                    entry.destination.v_byte_offset,
                    entry.backup_v.buffer(),
                    0,
                    entry.destination.v_bytes,
                ),
            )
        };
        let v_transfer = match v_submission {
            Ok(transfer) => transfer,
            Err(error) => {
                let error = abort_submitted_byte_transaction(
                    &[&k_transfer],
                    operation_leases,
                    leases,
                    preimages,
                    error,
                );
                return Err(error);
            }
        };
        if let Err(error) = verify_async_d2d_submission(&v_transfer, "pre-image V copy") {
            let error = abort_submitted_byte_transaction(
                &[&k_transfer, &v_transfer],
                operation_leases,
                leases,
                preimages,
                error,
            );
            return Err(error);
        }
        if let Err(error) = wait_d2d_transfer_completed(&k_transfer, "pre-image K copy")
            .and_then(|_| wait_d2d_transfer_completed(&v_transfer, "pre-image V copy"))
        {
            let error = abort_submitted_byte_transaction(
                &[&k_transfer, &v_transfer],
                operation_leases,
                leases,
                preimages,
                error,
            );
            return Err(error);
        }
        preimages
            .as_mut()
            .expect("preimages initialized")
            .entries
            .last_mut()
            .expect("preimage entry was inserted")
            .staged = true;
    }
    Ok(())
}

fn restore_paged_kv_preimages(
    preimages: &PagedKvPreimages,
    stream: &GpuStream,
    dirty: &[(bool, bool)],
) -> Result<(), GpuError> {
    if dirty.len() != preimages.entries.len() {
        return Err(GpuError::Internal(
            "paged KV byte transaction dirty-range count mismatch".to_string(),
        ));
    }
    if preimages.entries.iter().any(|entry| !entry.staged) {
        return Err(GpuError::Internal(
            "paged KV byte transaction pre-image staging was not proven".to_string(),
        ));
    }
    if preimages.entries.iter().any(|entry| {
        entry.backup_k.capacity_bytes() < entry.destination.k_bytes
            || entry.backup_v.capacity_bytes() < entry.destination.v_bytes
    }) {
        return Err(GpuError::Internal(
            "paged KV byte transaction scratch capacity is smaller than its destination range"
                .to_string(),
        ));
    }
    for (entry, (restore_k, restore_v)) in preimages.entries.iter().zip(dirty.iter().copied()) {
        if !restore_k && !restore_v {
            continue;
        }
        let k_transfer = if restore_k {
            let transfer = preimages.runtime.submit_transfer(
                stream,
                GpuTransferRequest::between(
                    entry.backup_k.buffer(),
                    0,
                    &entry.destination.k_buffer,
                    entry.destination.k_byte_offset,
                    entry.destination.k_bytes,
                ),
            )?;
            if let Err(error) = verify_async_d2d_submission(&transfer, "restore K copy") {
                let _ = wait_d2d_transfer_completed(&transfer, "restore K copy");
                return Err(error);
            }
            Some(transfer)
        } else {
            None
        };
        let v_transfer = if restore_v {
            match preimages.runtime.submit_transfer(
                stream,
                GpuTransferRequest::between(
                    entry.backup_v.buffer(),
                    0,
                    &entry.destination.v_buffer,
                    entry.destination.v_byte_offset,
                    entry.destination.v_bytes,
                ),
            ) {
                Ok(transfer) => {
                    if let Err(error) = verify_async_d2d_submission(&transfer, "restore V copy") {
                        if let Some(k_transfer) = &k_transfer {
                            let _ = wait_d2d_transfer_completed(k_transfer, "restore K copy");
                        }
                        let _ = wait_d2d_transfer_completed(&transfer, "restore V copy");
                        return Err(error);
                    }
                    Some(transfer)
                }
                Err(error) => {
                    let combined = if let Some(k_transfer) = &k_transfer {
                        match wait_d2d_transfer_completed(k_transfer, "restore K copy") {
                            Ok(()) => error,
                            Err(wait_error) => GpuError::Internal(format!(
                                "paged KV restore V submission failed ({error}) and K completion could not be proven ({wait_error})"
                            )),
                        }
                    } else {
                        error
                    };
                    return Err(combined);
                }
            }
        } else {
            None
        };
        if let Some(transfer) = &k_transfer {
            wait_d2d_transfer_completed(transfer, "restore K copy")?;
        }
        if let Some(transfer) = &v_transfer {
            wait_d2d_transfer_completed(transfer, "restore V copy")?;
        }
    }
    Ok(())
}

fn rollback_byte_transaction(
    operation_leases: &mut Option<Vec<NativeStreamingOperationLease>>,
    leases: &mut Option<Vec<NativeStreamingLease>>,
    preimages: &mut Option<PagedKvPreimages>,
    stream: &GpuStream,
    dirty: &[(bool, bool)],
    original_error: GpuError,
    context: &str,
) -> GpuError {
    let restore_result = match preimages.as_ref() {
        Some(preimages) => restore_paged_kv_preimages(preimages, stream, dirty),
        None => Ok(()),
    };
    match restore_result {
        Ok(()) => {
            release_byte_transaction_resources(operation_leases, leases, preimages);
            original_error
        }
        Err(restore_error) => {
            let message = format!(
                "paged KV {context} failed ({original_error}) and destination-byte restoration could not be guaranteed: {restore_error}"
            );
            fail_closed_byte_transaction(operation_leases, leases, preimages, message)
        }
    }
}

fn submit_commit_copy_pair(
    runtime: &GpuRuntime,
    stream: &GpuStream,
    source: &PagedKvBlockMeta,
    destination: &PagedKvBlockMeta,
) -> Result<PagedKvSubmittedCopy, PagedKvCommitSubmitFailure> {
    let k_request = GpuTransferRequest::between(
        &source.k_buffer,
        source.k_byte_offset,
        &destination.k_buffer,
        destination.k_byte_offset,
        source.k_bytes,
    );
    let k_transfer = match runtime.submit_transfer(stream, k_request) {
        Ok(transfer) => transfer,
        Err(error) => {
            let quiescent = !safety::process_safety_observation().restart_required;
            return Err(PagedKvCommitSubmitFailure {
                error,
                commit_transfers_quiescent: quiescent,
                k_may_have_written: false,
                v_may_have_written: false,
            });
        }
    };
    if let Err(error) = verify_async_d2d_submission(&k_transfer, "copy K") {
        let quiescent = wait_d2d_transfer_completed(&k_transfer, "copy K").is_ok();
        return Err(PagedKvCommitSubmitFailure {
            error,
            commit_transfers_quiescent: quiescent,
            k_may_have_written: true,
            v_may_have_written: false,
        });
    }
    let v_request = GpuTransferRequest::between(
        &source.v_buffer,
        source.v_byte_offset,
        &destination.v_buffer,
        destination.v_byte_offset,
        source.v_bytes,
    );
    let v_transfer = match runtime.submit_transfer(stream, v_request) {
        Ok(transfer) => transfer,
        Err(error) => {
            let quiescent = wait_d2d_transfer_completed(&k_transfer, "copy K").is_ok();
            return Err(PagedKvCommitSubmitFailure {
                error,
                commit_transfers_quiescent: quiescent,
                k_may_have_written: true,
                v_may_have_written: false,
            });
        }
    };
    if let Err(error) = verify_async_d2d_submission(&v_transfer, "copy V") {
        let k_quiescent = wait_d2d_transfer_completed(&k_transfer, "copy K").is_ok();
        let v_quiescent = wait_d2d_transfer_completed(&v_transfer, "copy V").is_ok();
        return Err(PagedKvCommitSubmitFailure {
            error,
            commit_transfers_quiescent: k_quiescent && v_quiescent,
            k_may_have_written: true,
            v_may_have_written: true,
        });
    }
    let completion_fence = match stream.record_fence() {
        Ok(fence) => fence,
        Err(error) => {
            let k_quiescent = wait_d2d_transfer_completed(&k_transfer, "copy K").is_ok();
            let v_quiescent = wait_d2d_transfer_completed(&v_transfer, "copy V").is_ok();
            return Err(PagedKvCommitSubmitFailure {
                error,
                commit_transfers_quiescent: k_quiescent && v_quiescent,
                k_may_have_written: true,
                v_may_have_written: true,
            });
        }
    };
    Ok(PagedKvSubmittedCopy {
        k_transfer,
        v_transfer,
        completion_fence,
    })
}

pub(crate) fn submit_paged_kv_block_copy(
    store: &PagedKvStore,
    runtime: &GpuRuntime,
    source: &PagedKvBlockMeta,
    destination: &PagedKvBlockMeta,
    stream: &GpuStream,
    retirement: Option<GpuRetirementAssociation>,
) -> Result<GpuPagedKvCopyOperation, GpuError> {
    let source_ref =
        NativeStreamingResourceRef::new(source.resource_id, source.resource_generation);
    let destination_ref =
        NativeStreamingResourceRef::new(destination.resource_id, destination.resource_generation);
    let operation_lease = store
        .registry
        .begin_operation(&[source_ref, destination_ref])
        .map_err(map_streaming_error)?;
    let mut operation_leases = Some(vec![operation_lease]);
    let mut leases = Some(Vec::new());
    let mut preimages = None;
    let read_lease = match store.registry.acquire_lease(
        source.resource_id,
        source.resource_generation,
        NativeStreamingLeaseMode::SharedRead,
    ) {
        Ok(lease) => lease,
        Err(error) => {
            release_byte_transaction_resources(&mut operation_leases, &mut leases, &mut preimages);
            return Err(map_streaming_error(error));
        }
    };
    leases
        .as_mut()
        .expect("leases initialized")
        .push(read_lease);
    let write_lease = match store.registry.acquire_lease(
        destination.resource_id,
        destination.resource_generation,
        NativeStreamingLeaseMode::ExclusiveWrite,
    ) {
        Ok(lease) => lease,
        Err(_) => {
            release_byte_transaction_resources(&mut operation_leases, &mut leases, &mut preimages);
            return Err(GpuError::Busy(
                "paged KV COW destination is immutable or has conflicting leases".to_string(),
            ));
        }
    };
    leases
        .as_mut()
        .expect("leases initialized")
        .push(write_lease);
    let destinations = vec![destination.clone()];
    if let Err(error) = stage_paged_kv_preimages(
        &store.scratch_pool,
        runtime,
        stream,
        &destinations,
        &mut operation_leases,
        &mut leases,
        &mut preimages,
    ) {
        return Err(error);
    }
    let submitted = match submit_commit_copy_pair(runtime, stream, source, destination) {
        Ok(submitted) => submitted,
        Err(failure) => {
            if !failure.commit_transfers_quiescent {
                let message = format!(
                    "paged KV copy submission failed and commit completion could not be proven: {}",
                    failure.error
                );
                return Err(fail_closed_byte_transaction(
                    &mut operation_leases,
                    &mut leases,
                    &mut preimages,
                    message,
                ));
            }
            let dirty = [(failure.k_may_have_written, failure.v_may_have_written)];
            return Err(rollback_byte_transaction(
                &mut operation_leases,
                &mut leases,
                &mut preimages,
                stream,
                &dirty,
                failure.error,
                "copy submission",
            ));
        }
    };
    let observation = GpuPagedKvCopyObservation {
        contract_version: CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION,
        source_resource_id: source.resource_id,
        source_resource_generation: source.resource_generation,
        source_block_id: source.block_id,
        source_block_generation: source.block_generation,
        destination_resource_id: destination.resource_id,
        destination_resource_generation: destination.resource_generation,
        destination_block_id: destination.block_id,
        destination_block_generation: destination.block_generation,
        k_bytes: source.k_bytes,
        v_bytes: source.v_bytes,
        total_bytes: source.k_bytes + source.v_bytes,
        async_d2d: true,
        k_direction: GpuTransferDirection::DeviceToDevice,
        v_direction: GpuTransferDirection::DeviceToDevice,
        host_staging_bytes: 0,
    };
    Ok(GpuPagedKvCopyOperation {
        observation,
        k_transfer: submitted.k_transfer,
        v_transfer: submitted.v_transfer,
        completion_fence: Some(submitted.completion_fence),
        operation_leases: RefCell::new(operation_leases),
        leases: RefCell::new(leases),
        preimages: RefCell::new(preimages),
        state: Cell::new(GpuPagedKvCopyState::Pending),
        failure: RefCell::new(None),
        byte_restored: Cell::new(false),
        retirement,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_cow_write_transaction<F>(
    store: &mut PagedKvStore,
    runtime: &GpuRuntime,
    stream: &GpuStream,
    sequence: SeqId,
    positions: &[i32],
    destinations: &[GpuPagedKvCowDestination],
    expected_sequence_generation: u64,
    native_commit: F,
) -> Result<GpuPagedKvCowReport, GpuError>
where
    F: FnOnce(&[u64], u64, u64) -> Result<(), GpuError>,
{
    let scratch_pool = store.scratch_pool.clone();
    let plan = store.plan_cow_write(
        sequence,
        positions,
        destinations,
        expected_sequence_generation,
    )?;
    if !plan.changed {
        let observation = store.sequence_observation(sequence)?;
        return Ok(GpuPagedKvCowReport {
            contract_version: CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION,
            changed: false,
            sequence: observation,
            copied_blocks: Vec::new(),
            bytes_copied: 0,
            host_staging_bytes: 0,
        });
    }
    let mut refs = BTreeMap::new();
    for (source, destination) in &plan.copies {
        refs.insert(
            source.resource_id,
            NativeStreamingResourceRef::new(source.resource_id, source.resource_generation),
        );
        refs.insert(
            destination.resource_id,
            NativeStreamingResourceRef::new(
                destination.resource_id,
                destination.resource_generation,
            ),
        );
    }
    let refs: Vec<NativeStreamingResourceRef> = refs.into_values().collect();
    let operation_lease = store
        .registry
        .begin_operation(&refs)
        .map_err(map_streaming_error)?;
    let mut operation_leases = Some(vec![operation_lease]);
    let mut leases = Some(Vec::new());
    let mut preimages: Option<PagedKvPreimages> = None;
    for (source, destination) in &plan.copies {
        let read_lease = match store.registry.acquire_lease(
            source.resource_id,
            source.resource_generation,
            NativeStreamingLeaseMode::SharedRead,
        ) {
            Ok(lease) => lease,
            Err(error) => {
                release_byte_transaction_resources(
                    &mut operation_leases,
                    &mut leases,
                    &mut preimages,
                );
                return Err(map_streaming_error(error));
            }
        };
        leases
            .as_mut()
            .expect("leases initialized")
            .push(read_lease);
        let write_lease = match store.registry.acquire_lease(
            destination.resource_id,
            destination.resource_generation,
            NativeStreamingLeaseMode::ExclusiveWrite,
        ) {
            Ok(lease) => lease,
            Err(_) => {
                release_byte_transaction_resources(
                    &mut operation_leases,
                    &mut leases,
                    &mut preimages,
                );
                return Err(GpuError::Busy(
                    "paged KV COW destination is immutable or has conflicting leases".to_string(),
                ));
            }
        };
        leases
            .as_mut()
            .expect("leases initialized")
            .push(write_lease);
    }
    let destination_blocks: Vec<PagedKvBlockMeta> = plan
        .copies
        .iter()
        .map(|(_, destination)| destination.clone())
        .collect();
    if let Err(error) = stage_paged_kv_preimages(
        &scratch_pool,
        runtime,
        stream,
        &destination_blocks,
        &mut operation_leases,
        &mut leases,
        &mut preimages,
    ) {
        return Err(error);
    }
    let mut dirty = vec![(false, false); plan.copies.len()];
    let mut copied_blocks = Vec::with_capacity(plan.copies.len());
    let mut bytes_copied = 0u64;
    for (index, (source, destination)) in plan.copies.iter().enumerate() {
        let submitted = match submit_commit_copy_pair(runtime, stream, source, destination) {
            Ok(submitted) => submitted,
            Err(failure) => {
                dirty[index].0 |= failure.k_may_have_written;
                dirty[index].1 |= failure.v_may_have_written;
                if !failure.commit_transfers_quiescent {
                    let message = format!(
                        "paged KV COW copy submission failed and commit completion could not be proven: {}",
                        failure.error
                    );
                    return Err(fail_closed_byte_transaction(
                        &mut operation_leases,
                        &mut leases,
                        &mut preimages,
                        message,
                    ));
                }
                return Err(rollback_byte_transaction(
                    &mut operation_leases,
                    &mut leases,
                    &mut preimages,
                    stream,
                    &dirty,
                    failure.error,
                    "COW copy submission",
                ));
            }
        };
        if let Err(error) = wait_d2d_transfer_completed(&submitted.k_transfer, "COW copy K")
            .and_then(|_| wait_d2d_transfer_completed(&submitted.v_transfer, "COW copy V"))
        {
            let message = format!(
                "paged KV COW copy completion failed and destination-byte restoration could not be guaranteed: {error}"
            );
            return Err(fail_closed_byte_transaction(
                &mut operation_leases,
                &mut leases,
                &mut preimages,
                message,
            ));
        }
        dirty[index] = (true, true);
        bytes_copied = bytes_copied.saturating_add(source.k_bytes + source.v_bytes);
        copied_blocks.push(GpuPagedKvCopyObservation {
            contract_version: CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION,
            source_resource_id: source.resource_id,
            source_resource_generation: source.resource_generation,
            source_block_id: source.block_id,
            source_block_generation: source.block_generation,
            destination_resource_id: destination.resource_id,
            destination_resource_generation: destination.resource_generation,
            destination_block_id: destination.block_id,
            destination_block_generation: destination.block_generation,
            k_bytes: source.k_bytes,
            v_bytes: source.v_bytes,
            total_bytes: source.k_bytes + source.v_bytes,
            async_d2d: true,
            k_direction: GpuTransferDirection::DeviceToDevice,
            v_direction: GpuTransferDirection::DeviceToDevice,
            host_staging_bytes: 0,
        });
    }
    if let Err(error) = native_commit(
        &plan.new_block_ids,
        plan.new_generation,
        plan.expected_generation,
    ) {
        return Err(rollback_byte_transaction(
            &mut operation_leases,
            &mut leases,
            &mut preimages,
            stream,
            &dirty,
            error,
            "COW metadata commit",
        ));
    }
    let observation = store.commit_sequence_binding(
        plan.sequence,
        plan.new_generation,
        &plan.new_block_ids,
        plan.committed_tokens,
        plan.retentions,
    );
    release_byte_transaction_resources(&mut operation_leases, &mut leases, &mut preimages);
    Ok(GpuPagedKvCowReport {
        contract_version: CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION,
        changed: true,
        sequence: observation,
        copied_blocks,
        bytes_copied,
        host_staging_bytes: 0,
    })
}

#[allow(dead_code)]
pub(crate) struct PagedKvCudaMeta {
    pub desc: CudaPagedKvDesc,
    block_k_ptrs: Vec<u64>,
    block_v_ptrs: Vec<u64>,
    seq_block_offsets: Vec<u32>,
    seq_block_table: Vec<u32>,
    seq_pos_offsets: Vec<u32>,
    seq_positions: Vec<i32>,
}

impl PagedKvStore {
    /// Build the host-side metadata descriptor for standalone store/attention
    /// calls. Active positions are the committed contiguous positions per
    /// sequence; causal filtering happens in the kernel.
    pub(crate) fn build_cuda_meta(
        &self,
        layer: u32,
        causal: bool,
        scale: f32,
        max_bias: f32,
        logit_softcap: f32,
    ) -> Result<PagedKvCudaMeta, GpuError> {
        if layer >= self.layout.n_layer {
            return Err(GpuError::InvalidArgument(format!(
                "paged KV layer {layer} is outside 0..{}",
                self.layout.n_layer
            )));
        }
        if !scale.is_finite() || !logit_softcap.is_finite() || !max_bias.is_finite() {
            return Err(GpuError::InvalidArgument(
                "paged KV attention scale/softcap/max_bias must be finite".to_string(),
            ));
        }
        if max_bias != 0.0 {
            return Err(GpuError::Unsupported(
                "paged KV CUDA attention does not support ALiBi max_bias".to_string(),
            ));
        }
        let block_ids = self.block_ids_sorted();
        if block_ids.is_empty() {
            return Err(GpuError::InvalidState(
                "paged KV has no registered blocks".to_string(),
            ));
        }
        let mut id_to_index = BTreeMap::new();
        let mut block_k_ptrs = Vec::with_capacity(block_ids.len());
        let mut block_v_ptrs = Vec::with_capacity(block_ids.len());
        for (index, block_id) in block_ids.iter().enumerate() {
            let meta = self
                .blocks
                .get(block_id)
                .ok_or_else(|| GpuError::Internal("paged KV block metadata missing".to_string()))?;
            id_to_index.insert(*block_id, index as u32);
            block_k_ptrs.push(meta.k_ptr);
            block_v_ptrs.push(meta.v_ptr);
        }
        let n_seq = self
            .sequences
            .keys()
            .copied()
            .max()
            .map(|value| value + 1)
            .unwrap_or(0)
            .max(1);
        if n_seq > MAX_PAGED_SEQUENCES {
            return Err(GpuError::InvalidArgument(
                "paged KV sequence id exceeds supported range".to_string(),
            ));
        }
        let mut seq_block_offsets = Vec::with_capacity(n_seq as usize + 1);
        let mut seq_block_table = Vec::new();
        let mut seq_pos_offsets = Vec::with_capacity(n_seq as usize + 1);
        let mut seq_positions = Vec::new();
        for seq in 0..n_seq {
            seq_block_offsets.push(seq_block_table.len() as u32);
            seq_pos_offsets.push(seq_positions.len() as u32);
            if let Some(state) = self.sequences.get(&seq) {
                for block_id in &state.block_ids {
                    let index = id_to_index.get(block_id).ok_or_else(|| {
                        GpuError::Internal("paged KV sequence references missing block".to_string())
                    })?;
                    seq_block_table.push(*index);
                }
                let capacity =
                    (state.block_ids.len() as u32).saturating_mul(self.layout.block_tokens);
                if state.committed_tokens > capacity {
                    return Err(GpuError::InvalidState(
                        "paged KV committed tokens exceed sequence capacity".to_string(),
                    ));
                }
                for pos in 0..state.committed_tokens {
                    seq_positions.push(pos as i32);
                }
            }
        }
        seq_block_offsets.push(seq_block_table.len() as u32);
        seq_pos_offsets.push(seq_positions.len() as u32);
        let desc = CudaPagedKvDesc {
            n_layer: self.layout.n_layer,
            layer,
            block_tokens: self.layout.block_tokens,
            n_head: self.layout.n_head,
            n_head_kv: self.layout.n_head_kv,
            head_dim_k: self.layout.head_dim_k,
            head_dim_v: self.layout.head_dim_v,
            type_k: self.layout.dtype_k.ggml_type() as u32,
            type_v: self.layout.dtype_v.ggml_type() as u32,
            row_bytes_k: self.derived.row_bytes_k,
            row_bytes_v: self.derived.row_bytes_v,
            layer_stride_k: self.derived.layer_stride_k,
            layer_stride_v: self.derived.layer_stride_v,
            n_blocks: block_ids.len() as u32,
            n_seq,
            n_seq_blocks: seq_block_table.len() as u32,
            n_seq_positions: seq_positions.len() as u32,
            block_k_ptrs: block_k_ptrs.as_ptr(),
            block_v_ptrs: block_v_ptrs.as_ptr(),
            seq_block_offsets: seq_block_offsets.as_ptr(),
            seq_block_table: seq_block_table.as_ptr(),
            seq_pos_offsets: seq_pos_offsets.as_ptr(),
            seq_positions: seq_positions.as_ptr(),
            scale,
            max_bias,
            logit_softcap,
            causal: u32::from(causal),
            reserved: 0,
        };
        Ok(PagedKvCudaMeta {
            desc,
            block_k_ptrs,
            block_v_ptrs,
            seq_block_offsets,
            seq_block_table,
            seq_pos_offsets,
            seq_positions,
        })
    }
}

pub(crate) struct CudaPagedKvProcs {
    pub store: PagedKvStoreProc,
    pub attn: PagedKvAttnProc,
    pub cuda_ordinal: c_int,
}

fn resolve_procs_for_mapping(mapping: &GpuGgmlDeviceMapping) -> Result<CudaPagedKvProcs, GpuError> {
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
    let store_name = CString::new(PROC_STORE)
        .map_err(|_| GpuError::Internal("invalid native proc name".to_string()))?;
    let attn_name = CString::new(PROC_ATTN)
        .map_err(|_| GpuError::Internal("invalid native proc name".to_string()))?;
    let store_proc =
        unsafe { forge_sys::ggml_backend_reg_get_proc_address(reg, store_name.as_ptr().cast()) };
    let attn_proc =
        unsafe { forge_sys::ggml_backend_reg_get_proc_address(reg, attn_name.as_ptr().cast()) };
    if store_proc.is_null() || attn_proc.is_null() {
        return Err(GpuError::Unsupported(format!(
            "native CUDA backend does not expose R12.4 paged KV procs ({PROC_STORE}, {PROC_ATTN}); rebuild with native patch 0011"
        )));
    }
    // SAFETY: signatures match patch 0011's exported C functions.
    let store = unsafe { std::mem::transmute::<*mut c_void, PagedKvStoreProc>(store_proc) };
    let attn = unsafe { std::mem::transmute::<*mut c_void, PagedKvAttnProc>(attn_proc) };
    Ok(CudaPagedKvProcs {
        store,
        attn,
        cuda_ordinal,
    })
}

pub(crate) fn resolve_cuda_paged_kv_procs(
    runtime: &GpuRuntime,
    device: GpuDeviceId,
) -> Result<CudaPagedKvProcs, GpuError> {
    let integration = runtime.ggml_integration()?;
    let mapping = integration
        .mappings
        .iter()
        .find_map(|state| match state {
            GpuGgmlDeviceMappingState::Mapped(mapping) if mapping.gpu_device == device => {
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

/// Standalone CUDA external paged-KV session using the shared
/// `native_streaming` resource lifecycle.
pub struct GpuPagedKv {
    session: GpuGgmlSession,
    store: PagedKvStore,
    procs: CudaPagedKvProcs,
    pending_tensors: ManuallyDrop<Vec<Tensor>>,
    pending_operations: ManuallyDrop<Vec<NativeStreamingOperationLease>>,
    last_metadata_transfer_bytes: u64,
    retirement: GpuSessionRetirement,
    shutdown_complete: bool,
}

impl std::fmt::Debug for GpuPagedKv {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GpuPagedKv")
            .field("mapping", self.session.mapping())
            .field("backend_name", &self.session.backend_name())
            .field("layout", &self.store.layout)
            .field("registered_blocks", &self.store.blocks.len())
            .field("active_sequences", &self.store.sequences.len())
            .finish()
    }
}

impl GpuPagedKv {
    /// Open a CUDA paged-KV session for a mapped device and validated layout.
    pub fn open(
        runtime: &GpuRuntime,
        device: GpuDeviceId,
        layout: GpuPagedKvLayout,
    ) -> Result<Self, GpuError> {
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
        let store = PagedKvStore::new(layout, runtime)?;
        Ok(Self {
            session,
            store,
            procs,
            pending_tensors: ManuallyDrop::new(Vec::new()),
            pending_operations: ManuallyDrop::new(Vec::new()),
            last_metadata_transfer_bytes: 0,
            retirement: GpuSessionRetirement::new(),
            shutdown_complete: false,
        })
    }

    pub fn layout(&self) -> GpuPagedKvLayout {
        self.store.layout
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

    fn clear_pending_retentions(&mut self) {
        self.pending_tensors.clear();
        self.pending_operations.clear();
    }

    /// Promote completion-time I/O accounting for all synchronized paged-KV
    /// operations exactly once, then let the caller clear the pending owners.
    fn complete_pending_operations(&mut self) {
        for operation in self.pending_operations.iter() {
            operation.record_completed_consumption();
        }
    }

    fn acquire_block_operation(
        &self,
        block_ids: &[u64],
    ) -> Result<Option<NativeStreamingOperationLease>, GpuError> {
        let mut refs = BTreeMap::new();
        for &block_id in block_ids {
            let meta = self
                .store
                .block_by_id(block_id)
                .ok_or_else(|| GpuError::Internal("paged KV block metadata missing".to_string()))?;
            refs.insert(
                block_id,
                NativeStreamingResourceRef::new(meta.resource_id, meta.resource_generation),
            );
        }
        if refs.is_empty() {
            return Ok(None);
        }
        let refs: Vec<NativeStreamingResourceRef> = refs.into_values().collect();
        self.store
            .registry
            .begin_operation(&refs)
            .map(Some)
            .map_err(map_streaming_error)
    }

    /// Synchronize queued native work and release input-tensor/block
    /// retentions and operation leases only after completion is proven.
    pub fn synchronize(&mut self) -> Result<GpuGgmlSynchronization, GpuError> {
        let result = self.session.synchronize()?;
        self.complete_pending_operations();
        self.clear_pending_retentions();
        Ok(result)
    }

    /// Register one externally allocated K/V block pair.
    pub fn register_block(
        &mut self,
        k_buffer: GpuBuffer,
        v_buffer: GpuBuffer,
        descriptor: GpuPagedKvBlockDescriptor,
    ) -> Result<GpuPagedKvBlockObservation, GpuError> {
        self.session.ensure_session_open()?;
        if !self.session.shares_runtime(&k_buffer) || !self.session.shares_runtime(&v_buffer) {
            return Err(GpuError::InvalidArgument(
                "paged KV block buffers belong to a different R12.0 GPU runtime".to_string(),
            ));
        }
        let prepared =
            prepare_paged_kv_block(&k_buffer, &v_buffer, &self.store.layout, &descriptor)?;
        if prepared.device != self.session.mapping().gpu_device
            || prepared.native_device_index != self.session.mapping().gpu_device.index()
        {
            return Err(GpuError::InvalidArgument(format!(
                "paged KV block device {} does not match mapped device {}",
                prepared.device.index(),
                self.session.mapping().gpu_device.index()
            )));
        }
        let evidence = NativeBindingEvidence {
            direct_pointer_binding_verified: true,
            bound_backend_name: Some(self.session.backend_name().to_string()),
        };
        self.store
            .register_block(k_buffer, v_buffer, &descriptor, prepared, evidence)?;
        self.store
            .block_observation(descriptor.resource_id, descriptor.resource_generation)
    }

    /// Atomically bind or replace one sequence's logical-to-physical mapping.
    pub fn bind_sequence(
        &mut self,
        sequence: SeqId,
        generation: u64,
        expected_generation: u64,
        block_ids: &[u64],
        committed_tokens: u32,
    ) -> Result<GpuPagedKvSequenceObservation, GpuError> {
        self.session.ensure_session_open()?;
        self.store.bind_sequence(
            sequence,
            generation,
            expected_generation,
            block_ids,
            committed_tokens,
        )
    }

    /// Remove one sequence mapping.
    pub fn unbind_sequence(
        &mut self,
        sequence: SeqId,
        expected_generation: u64,
    ) -> Result<(), GpuError> {
        self.session.ensure_session_open()?;
        self.store.unbind_sequence(sequence, expected_generation)
    }

    /// Fork one sequence's complete block table and committed token count to
    /// a new/updated destination sequence atomically. Shared blocks remain
    /// registered once; each sequence owns independent metadata and
    /// independent retentions. Failure leaves source and destination unchanged.
    pub fn fork_sequence(
        &mut self,
        source_sequence: SeqId,
        destination_sequence: SeqId,
        destination_generation: u64,
        expected_destination_generation: u64,
    ) -> Result<GpuPagedKvSequenceObservation, GpuError> {
        self.session.ensure_session_open()?;
        self.store.fork_sequence(
            source_sequence,
            destination_sequence,
            destination_generation,
            expected_destination_generation,
        )
    }

    /// Submit a native CUDA D2D copy between two registered paged-KV blocks.
    /// Both K and V use asynchronous `cuMemcpyDtoDAsync` through R12.0 on the
    /// supplied CUDA stream; no host staging occurs. Destination must be
    /// mutable and currently unmapped.
    pub fn copy_block(
        &mut self,
        source_resource_id: u64,
        source_resource_generation: u64,
        destination_resource_id: u64,
        destination_resource_generation: u64,
        stream: &GpuStream,
    ) -> Result<GpuPagedKvCopyOperation, GpuError> {
        self.session.ensure_session_open()?;
        let (source, destination) = self.store.validate_copy_blocks(
            source_resource_id,
            source_resource_generation,
            destination_resource_id,
            destination_resource_generation,
        )?;
        let runtime = self.session.runtime();
        submit_paged_kv_block_copy(
            &self.store,
            &runtime,
            &source,
            &destination,
            stream,
            Some(self.retirement.association()),
        )
    }

    /// Transactional COW-aware write preparation for `positions`: every
    /// touched shared or immutable block is copied via native D2D to a
    /// supplied spare block, the copies are awaited with targeted event waits,
    /// and the sequence block table is atomically republished with a new
    /// generation. Failures preserve the original mapping and never publish a
    /// destination.
    pub fn cow_prepare_write(
        &mut self,
        sequence: SeqId,
        positions: &[i32],
        destinations: &[GpuPagedKvCowDestination],
        expected_sequence_generation: u64,
        stream: &GpuStream,
    ) -> Result<GpuPagedKvCowReport, GpuError> {
        self.session.ensure_session_open()?;
        let runtime = self.session.runtime();
        prepare_cow_write_transaction(
            &mut self.store,
            &runtime,
            stream,
            sequence,
            positions,
            destinations,
            expected_sequence_generation,
            |_, _, _| Ok(()),
        )
    }

    /// Observations of blocks currently shared by more than one sequence.
    pub fn shared_blocks(&self) -> Result<Vec<GpuPagedKvBlockObservation>, GpuError> {
        self.store.shared_block_observations()
    }

    pub fn sequence(&self, sequence: SeqId) -> Result<GpuPagedKvSequenceObservation, GpuError> {
        self.store.sequence_observation(sequence)
    }

    pub fn sequences(&self) -> Vec<GpuPagedKvSequenceObservation> {
        self.store.sequence_observations()
    }

    pub fn block_observation(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<GpuPagedKvBlockObservation, GpuError> {
        self.store.block_observation(resource_id, generation)
    }

    pub fn blocks(&self) -> Result<Vec<GpuPagedKvBlockObservation>, GpuError> {
        self.store.block_observations()
    }

    pub fn acquire_read_lease(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<NativeStreamingLease, GpuError> {
        self.session.ensure_session_open()?;
        self.store
            .registry
            .acquire_lease(
                resource_id,
                generation,
                NativeStreamingLeaseMode::SharedRead,
            )
            .map_err(map_streaming_error)
    }

    pub fn acquire_write_lease(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<NativeStreamingLease, GpuError> {
        self.session.ensure_session_open()?;
        self.store
            .registry
            .acquire_lease(
                resource_id,
                generation,
                NativeStreamingLeaseMode::ExclusiveWrite,
            )
            .map_err(map_streaming_error)
    }

    pub fn acquire_operation_lease(
        &self,
        resources: &[NativeStreamingResourceRef],
    ) -> Result<NativeStreamingOperationLease, GpuError> {
        self.session.ensure_session_open()?;
        self.store
            .registry
            .begin_operation(resources)
            .map_err(map_streaming_error)
    }

    pub fn release_block(
        &mut self,
        resource_id: u64,
        generation: u64,
    ) -> Result<NativeStreamingReleaseOutcome, GpuError> {
        self.session.ensure_session_open()?;
        self.store.release_block(resource_id, generation)
    }

    /// Request block release and retain an exact-generation completion handle.
    pub fn release_block_with_completion(
        &mut self,
        resource_id: u64,
        generation: u64,
    ) -> Result<
        (
            NativeStreamingReleaseOutcome,
            NativeStreamingReleaseCompletion,
        ),
        GpuError,
    > {
        self.session.ensure_session_open()?;
        self.store
            .release_block_with_completion(resource_id, generation)
    }

    /// Obtain the completion handle for an active or released exact block
    /// `(resource_id, resource_generation)`.
    pub fn release_completion(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<NativeStreamingReleaseCompletion, GpuError> {
        self.session.ensure_session_open()?;
        self.store.release_completion(resource_id, generation)
    }

    fn validate_append_blocks(
        &self,
        sequence: SeqId,
        positions: &[i32],
    ) -> Result<Vec<u64>, GpuError> {
        let state = self.store.sequence_state(sequence)?;
        let refs = self.store.sequence_ref_counts();
        let capacity =
            (state.block_ids.len() as u32).saturating_mul(self.store.layout.block_tokens);
        let mut block_ids = Vec::with_capacity(positions.len());
        for &pos in positions {
            if pos < 0 || pos as u32 >= capacity {
                return Err(GpuError::InvalidArgument(format!(
                    "paged KV position {pos} is outside sequence {sequence} capacity {capacity}"
                )));
            }
            let logical = pos as u32 / self.store.layout.block_tokens;
            let block_id = state.block_ids[logical as usize];
            let meta = self.store.block_by_id(block_id).ok_or_else(|| {
                GpuError::Internal("paged KV sequence references missing block".to_string())
            })?;
            if meta.immutable {
                return Err(GpuError::Unsupported(format!(
                    "paged KV block {block_id} is immutable; copy-on-write is required before append"
                )));
            }
            if refs.get(&block_id).copied().unwrap_or(0) > 1 {
                return Err(GpuError::Unsupported(format!(
                    "paged KV block {block_id} is shared by multiple sequences; copy-on-write is required before append"
                )));
            }
            block_ids.push(block_id);
        }
        Ok(block_ids)
    }

    /// Write newly produced K/V values for one layer into the sequence's
    /// external pages. `k` is `[head_dim_k, n_head_kv, n_tokens]` and `v` is
    /// `[head_dim_v, n_head_kv, n_tokens]` on this session's CUDA backend.
    pub fn store_layer(
        &mut self,
        sequence: SeqId,
        layer: u32,
        positions: &[i32],
        k: &Tensor,
        v: &Tensor,
    ) -> Result<GpuPagedKvOpObservation, GpuError> {
        self.session.ensure_session_open()?;
        if layer >= self.store.layout.n_layer {
            return Err(GpuError::InvalidArgument(format!(
                "paged KV layer {layer} is outside 0..{}",
                self.store.layout.n_layer
            )));
        }
        if positions.is_empty() {
            return Err(GpuError::InvalidArgument(
                "paged KV store requires at least one position".to_string(),
            ));
        }
        let n_tokens = positions.len();
        if !k.belongs_to_backend(self.session.backend())
            || !v.belongs_to_backend(self.session.backend())
        {
            return Err(GpuError::InvalidArgument(
                "paged KV K/V tensors belong to a different ggml backend than the session"
                    .to_string(),
            ));
        }
        let k_dtype = k.dtype();
        let v_dtype = v.dtype();
        if dtype_bytes(k_dtype).is_none() || dtype_bytes(v_dtype).is_none() {
            return Err(GpuError::Unsupported(
                "paged KV store K/V tensors must be F32, F16 or BF16".to_string(),
            ));
        }
        if !k.is_contiguous() || !v.is_contiguous() {
            return Err(GpuError::Unsupported(
                "paged KV store K/V tensors must be contiguous".to_string(),
            ));
        }
        let expected_k = [
            self.store.layout.head_dim_k as usize,
            self.store.layout.n_head_kv as usize,
            n_tokens,
        ];
        let expected_v = [
            self.store.layout.head_dim_v as usize,
            self.store.layout.n_head_kv as usize,
            n_tokens,
        ];
        if !shape_matches(k.shape(), expected_k) {
            return Err(GpuError::InvalidArgument(format!(
                "paged KV K tensor shape {:?} does not match expected {:?}",
                k.shape(),
                expected_k
            )));
        }
        if !shape_matches(v.shape(), expected_v) {
            return Err(GpuError::InvalidArgument(format!(
                "paged KV V tensor shape {:?} does not match expected {:?}",
                v.shape(),
                expected_v
            )));
        }
        let block_ids = self.validate_append_blocks(sequence, positions)?;
        let mut io_counts: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
        for &block_id in &block_ids {
            let entry = io_counts.entry(block_id).or_insert((0, 0));
            entry.1 = entry.1.saturating_add(1);
        }
        let operation_lease = self.acquire_block_operation(&block_ids)?;
        if let Some(operation_lease) = &operation_lease {
            for (&block_id, &(reads, writes)) in &io_counts {
                let block = self.store.block_by_id(block_id).ok_or_else(|| {
                    GpuError::Internal("paged KV block metadata missing".to_string())
                })?;
                operation_lease
                    .accumulate_completion_io(
                        block.resource_id,
                        block.resource_generation,
                        reads,
                        writes,
                    )
                    .map_err(map_streaming_error)?;
            }
        }
        let meta = self.store.build_cuda_meta(layer, false, 0.0, 0.0, 0.0)?;
        let seq_ids = vec![sequence as i32; n_tokens];
        let backend = self.session.backend();
        let positions_tensor = Tensor::from_i32(backend, &[n_tokens], positions)
            .map_err(|error| GpuError::Internal(error.to_string()))?;
        let seq_tensor = Tensor::from_i32(backend, &[n_tokens], &seq_ids)
            .map_err(|error| GpuError::Internal(error.to_string()))?;
        let out = Tensor::empty(backend, DType::F32, &[1])
            .map_err(|error| GpuError::Internal(error.to_string()))?;
        let bytes = unsafe {
            (self.procs.store)(
                self.session.backend().raw(),
                k.raw(),
                v.raw(),
                positions_tensor.raw(),
                seq_tensor.raw(),
                out.raw(),
                &meta.desc,
            )
        };
        if bytes == 0 {
            return Err(GpuError::Internal(
                "native CUDA paged KV store rejected the operation".to_string(),
            ));
        }
        self.store.metadata_transfer_bytes.set(
            self.store
                .metadata_transfer_bytes
                .get()
                .saturating_add(bytes),
        );
        self.last_metadata_transfer_bytes = bytes;
        // Retain all inputs and block leases before any post-submission work
        // that may fail; completion remains required before releasing them.
        self.pending_tensors.push(k.clone_handle());
        self.pending_tensors.push(v.clone_handle());
        self.pending_tensors.push(positions_tensor);
        self.pending_tensors.push(seq_tensor);
        self.pending_tensors.push(out);
        if let Some(operation_lease) = operation_lease {
            self.pending_operations.push(operation_lease);
        }
        // Write counters are deferred onto the retained operation lease and
        // promoted exactly once when synchronize() proves completion.
        Ok(GpuPagedKvOpObservation {
            layer,
            n_tokens: n_tokens as u32,
            metadata_transfer_bytes: bytes,
            k_payload_copy_bytes: 0,
            v_payload_copy_bytes: 0,
            synchronized: false,
        })
    }

    /// Execute native CUDA paged attention for one layer over the external
    /// pages. `q` is `[head_dim_k, n_head, n_tokens]` on this session backend;
    /// `positions` and `seq_ids` are per query token. The returned tensor is
    /// `[n_head * head_dim_v, n_tokens]` F32; call [`Self::synchronize`] before
    /// reading it or treating GPU work as complete.
    pub fn attn_layer(
        &mut self,
        layer: u32,
        q: &Tensor,
        positions: &[i32],
        seq_ids: &[i32],
        causal: bool,
        scale: f32,
    ) -> Result<Tensor, GpuError> {
        self.session.ensure_session_open()?;
        if layer >= self.store.layout.n_layer {
            return Err(GpuError::InvalidArgument(format!(
                "paged KV layer {layer} is outside 0..{}",
                self.store.layout.n_layer
            )));
        }
        if positions.is_empty() || positions.len() != seq_ids.len() {
            return Err(GpuError::InvalidArgument(
                "paged KV attention requires matching non-empty positions and seq_ids".to_string(),
            ));
        }
        let n_tokens = positions.len();
        if !q.belongs_to_backend(self.session.backend()) {
            return Err(GpuError::InvalidArgument(
                "paged KV Q tensor belongs to a different ggml backend than the session"
                    .to_string(),
            ));
        }
        if dtype_bytes(q.dtype()).is_none() || !q.is_contiguous() {
            return Err(GpuError::Unsupported(
                "paged KV attention Q tensor must be contiguous F32/F16/BF16".to_string(),
            ));
        }
        let expected_q = [
            self.store.layout.head_dim_k as usize,
            self.store.layout.n_head as usize,
            n_tokens,
        ];
        if !shape_matches(q.shape(), expected_q) {
            return Err(GpuError::InvalidArgument(format!(
                "paged KV Q tensor shape {:?} does not match expected {:?}",
                q.shape(),
                expected_q
            )));
        }
        if !scale.is_finite() {
            return Err(GpuError::InvalidArgument(
                "paged KV attention scale must be finite".to_string(),
            ));
        }
        for (index, &seq) in seq_ids.iter().enumerate() {
            if seq < 0 {
                return Err(GpuError::InvalidArgument(format!(
                    "paged KV attention seq_id at token {index} is negative"
                )));
            }
            let _ = self.store.sequence_state(seq as u32)?;
            if positions[index] < 0 {
                return Err(GpuError::InvalidArgument(format!(
                    "paged KV attention position at token {index} is negative"
                )));
            }
        }
        let mut touched_blocks = BTreeSet::new();
        let mut io_counts: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
        for token in 0..n_tokens {
            let seq = seq_ids[token] as u32;
            let pos = positions[token] as u32;
            let state = self.store.sequence_state(seq)?;
            let active = state.committed_tokens;
            for pk in 0..active {
                if causal && pk > pos {
                    continue;
                }
                let logical = pk / self.store.layout.block_tokens;
                if logical as usize >= state.block_ids.len() {
                    continue;
                }
                let block_id = state.block_ids[logical as usize];
                touched_blocks.insert(block_id);
                let entry = io_counts.entry(block_id).or_insert((0, 0));
                entry.0 = entry.0.saturating_add(self.store.layout.n_head as u64);
            }
        }
        let block_ids: Vec<u64> = touched_blocks.into_iter().collect();
        let operation_lease = self.acquire_block_operation(&block_ids)?;
        if let Some(operation_lease) = &operation_lease {
            for (&block_id, &(reads, writes)) in &io_counts {
                let block = self.store.block_by_id(block_id).ok_or_else(|| {
                    GpuError::Internal("paged KV block metadata missing".to_string())
                })?;
                operation_lease
                    .accumulate_completion_io(
                        block.resource_id,
                        block.resource_generation,
                        reads,
                        writes,
                    )
                    .map_err(map_streaming_error)?;
            }
        }
        let meta = self.store.build_cuda_meta(layer, causal, scale, 0.0, 0.0)?;
        let backend = self.session.backend();
        let positions_tensor = Tensor::from_i32(backend, &[n_tokens], positions)
            .map_err(|error| GpuError::Internal(error.to_string()))?;
        let seq_tensor = Tensor::from_i32(backend, &[n_tokens], seq_ids)
            .map_err(|error| GpuError::Internal(error.to_string()))?;
        let out_shape = [
            (self.store.layout.n_head as usize)
                .checked_mul(self.store.layout.head_dim_v as usize)
                .ok_or_else(|| {
                    GpuError::InvalidArgument("paged KV output shape overflow".to_string())
                })?,
            n_tokens,
        ];
        let out = Tensor::empty(backend, DType::F32, &out_shape)
            .map_err(|error| GpuError::Internal(error.to_string()))?;
        let bytes = unsafe {
            (self.procs.attn)(
                self.session.backend().raw(),
                q.raw(),
                positions_tensor.raw(),
                seq_tensor.raw(),
                out.raw(),
                &meta.desc,
            )
        };
        if bytes == 0 {
            return Err(GpuError::Internal(
                "native CUDA paged KV attention rejected the operation".to_string(),
            ));
        }
        self.store.metadata_transfer_bytes.set(
            self.store
                .metadata_transfer_bytes
                .get()
                .saturating_add(bytes),
        );
        self.last_metadata_transfer_bytes = bytes;
        self.pending_tensors.push(q.clone_handle());
        self.pending_tensors.push(positions_tensor);
        self.pending_tensors.push(seq_tensor);
        self.pending_tensors.push(out.clone_handle());
        if let Some(operation_lease) = operation_lease {
            self.pending_operations.push(operation_lease);
        }
        // Read counters are deferred onto the retained operation lease and
        // promoted exactly once when synchronize() proves completion.
        Ok(out)
    }

    /// Asynchronous variant of [`Self::store_layer`]. The returned operation
    /// owns the completion fence, exclusive write leases on the touched blocks,
    /// operation leases and retained K/V/metadata tensors until completion is
    /// observed; no global backend synchronization is performed.
    pub fn store_layer_async(
        &mut self,
        sequence: SeqId,
        layer: u32,
        positions: &[i32],
        k: &Tensor,
        v: &Tensor,
    ) -> Result<GpuAsyncOperation, GpuError> {
        self.session.ensure_session_open()?;
        if layer >= self.store.layout.n_layer {
            return Err(GpuError::InvalidArgument(format!(
                "paged KV layer {layer} is outside 0..{}",
                self.store.layout.n_layer
            )));
        }
        if positions.is_empty() {
            return Err(GpuError::InvalidArgument(
                "paged KV store requires at least one position".to_string(),
            ));
        }
        let n_tokens = positions.len();
        if !k.belongs_to_backend(self.session.backend())
            || !v.belongs_to_backend(self.session.backend())
        {
            return Err(GpuError::InvalidArgument(
                "paged KV K/V tensors belong to a different ggml backend than the session"
                    .to_string(),
            ));
        }
        if dtype_bytes(k.dtype()).is_none() || dtype_bytes(v.dtype()).is_none() {
            return Err(GpuError::Unsupported(
                "paged KV store K/V tensors must be F32, F16 or BF16".to_string(),
            ));
        }
        if !k.is_contiguous() || !v.is_contiguous() {
            return Err(GpuError::Unsupported(
                "paged KV store K/V tensors must be contiguous".to_string(),
            ));
        }
        let expected_k = [
            self.store.layout.head_dim_k as usize,
            self.store.layout.n_head_kv as usize,
            n_tokens,
        ];
        let expected_v = [
            self.store.layout.head_dim_v as usize,
            self.store.layout.n_head_kv as usize,
            n_tokens,
        ];
        if !shape_matches(k.shape(), expected_k) {
            return Err(GpuError::InvalidArgument(format!(
                "paged KV K tensor shape {:?} does not match expected {:?}",
                k.shape(),
                expected_k
            )));
        }
        if !shape_matches(v.shape(), expected_v) {
            return Err(GpuError::InvalidArgument(format!(
                "paged KV V tensor shape {:?} does not match expected {:?}",
                v.shape(),
                expected_v
            )));
        }
        let block_ids = self.validate_append_blocks(sequence, positions)?;
        let mut touched: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
        let mut io_counts: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
        for &block_id in &block_ids {
            let meta = self
                .store
                .block_by_id(block_id)
                .ok_or_else(|| GpuError::Internal("paged KV block metadata missing".to_string()))?;
            touched.insert(block_id, (meta.resource_id, meta.resource_generation));
            let entry = io_counts.entry(block_id).or_insert((0, 0));
            entry.1 = entry.1.saturating_add(1);
        }
        let refs: Vec<NativeStreamingResourceRef> = touched
            .values()
            .map(|&(resource_id, generation)| {
                NativeStreamingResourceRef::new(resource_id, generation)
            })
            .collect();
        let operation_lease = self
            .store
            .registry
            .begin_operation(&refs)
            .map_err(map_streaming_error)?;
        for (&block_id, &(reads, writes)) in &io_counts {
            let meta = self
                .store
                .block_by_id(block_id)
                .ok_or_else(|| GpuError::Internal("paged KV block metadata missing".to_string()))?;
            operation_lease
                .accumulate_completion_io(meta.resource_id, meta.resource_generation, reads, writes)
                .map_err(map_streaming_error)?;
        }
        let mut write_leases: Vec<NativeStreamingLease> = Vec::with_capacity(refs.len());
        for reference in &refs {
            match self.store.registry.acquire_lease(
                reference.resource_id,
                reference.resource_generation,
                NativeStreamingLeaseMode::ExclusiveWrite,
            ) {
                Ok(lease) => write_leases.push(lease),
                Err(error) => return Err(map_streaming_error(error)),
            }
        }
        let meta = self.store.build_cuda_meta(layer, false, 0.0, 0.0, 0.0)?;
        let seq_ids = vec![sequence as i32; n_tokens];
        let backend = self.session.backend();
        let positions_tensor = Tensor::from_i32(backend, &[n_tokens], positions)
            .map_err(|error| GpuError::Internal(error.to_string()))?;
        let seq_tensor = Tensor::from_i32(backend, &[n_tokens], &seq_ids)
            .map_err(|error| GpuError::Internal(error.to_string()))?;
        let out = Tensor::empty(backend, DType::F32, &[1])
            .map_err(|error| GpuError::Internal(error.to_string()))?;
        let bytes = unsafe {
            (self.procs.store)(
                self.session.backend().raw(),
                k.raw(),
                v.raw(),
                positions_tensor.raw(),
                seq_tensor.raw(),
                out.raw(),
                &meta.desc,
            )
        };
        if bytes == 0 {
            return Err(GpuError::Internal(
                "native CUDA paged KV store rejected the operation".to_string(),
            ));
        }
        let fence = match record_completion_or_drain(&self.session) {
            Ok(fence) => fence,
            Err(error) => {
                // Native store work is queued; retain leases/tensors until
                // process exit because completion could not be fenced.
                std::mem::forget(operation_lease);
                std::mem::forget(write_leases);
                std::mem::forget(positions_tensor);
                std::mem::forget(seq_tensor);
                std::mem::forget(out);
                std::mem::forget(k.clone_handle());
                std::mem::forget(v.clone_handle());
                return Err(error);
            }
        };
        self.store.metadata_transfer_bytes.set(
            self.store
                .metadata_transfer_bytes
                .get()
                .saturating_add(bytes),
        );
        self.last_metadata_transfer_bytes = bytes;
        let retained = vec![
            k.clone_handle(),
            v.clone_handle(),
            positions_tensor.clone_handle(),
            seq_tensor.clone_handle(),
            out.clone_handle(),
        ];
        Ok(
            GpuAsyncOperation::new(fence, vec![operation_lease], write_leases, retained)
                .with_completion_consumption()
                .with_retirement_association(Some(self.retirement.association())),
        )
    }

    /// Asynchronous variant of [`Self::attn_layer`]. The returned tensor handle
    /// owns the completion fence, shared read leases on the active blocks,
    /// operation leases and retained Q/metadata/output tensors until completion
    /// is observed; no global backend synchronization is performed.
    pub fn attn_layer_async(
        &mut self,
        layer: u32,
        q: &Tensor,
        positions: &[i32],
        seq_ids: &[i32],
        causal: bool,
        scale: f32,
    ) -> Result<GpuAsyncTensor, GpuError> {
        self.session.ensure_session_open()?;
        if layer >= self.store.layout.n_layer {
            return Err(GpuError::InvalidArgument(format!(
                "paged KV layer {layer} is outside 0..{}",
                self.store.layout.n_layer
            )));
        }
        if positions.is_empty() || positions.len() != seq_ids.len() {
            return Err(GpuError::InvalidArgument(
                "paged KV attention requires matching non-empty positions and seq_ids".to_string(),
            ));
        }
        let n_tokens = positions.len();
        if !q.belongs_to_backend(self.session.backend()) {
            return Err(GpuError::InvalidArgument(
                "paged KV Q tensor belongs to a different ggml backend than the session"
                    .to_string(),
            ));
        }
        if dtype_bytes(q.dtype()).is_none() || !q.is_contiguous() {
            return Err(GpuError::Unsupported(
                "paged KV attention Q tensor must be contiguous F32/F16/BF16".to_string(),
            ));
        }
        let expected_q = [
            self.store.layout.head_dim_k as usize,
            self.store.layout.n_head as usize,
            n_tokens,
        ];
        if !shape_matches(q.shape(), expected_q) {
            return Err(GpuError::InvalidArgument(format!(
                "paged KV Q tensor shape {:?} does not match expected {:?}",
                q.shape(),
                expected_q
            )));
        }
        if !scale.is_finite() {
            return Err(GpuError::InvalidArgument(
                "paged KV attention scale must be finite".to_string(),
            ));
        }
        for (index, &seq) in seq_ids.iter().enumerate() {
            if seq < 0 {
                return Err(GpuError::InvalidArgument(format!(
                    "paged KV attention seq_id at token {index} is negative"
                )));
            }
            let _ = self.store.sequence_state(seq as u32)?;
            if positions[index] < 0 {
                return Err(GpuError::InvalidArgument(format!(
                    "paged KV attention position at token {index} is negative"
                )));
            }
        }
        // Collect the unique active blocks and completion-time read counts for
        // this attention operation.
        let mut touched: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
        let mut io_counts: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
        for token in 0..n_tokens {
            let seq = seq_ids[token] as u32;
            let pos = positions[token] as u32;
            let state = self.store.sequence_state(seq)?;
            let active = state.committed_tokens;
            for pk in 0..active {
                if causal && pk > pos {
                    continue;
                }
                let logical = pk / self.store.layout.block_tokens;
                if logical as usize >= state.block_ids.len() {
                    continue;
                }
                let block_id = state.block_ids[logical as usize];
                let block = self.store.block_by_id(block_id).ok_or_else(|| {
                    GpuError::Internal("paged KV block metadata missing".to_string())
                })?;
                touched.insert(block_id, (block.resource_id, block.resource_generation));
                let entry = io_counts.entry(block_id).or_insert((0, 0));
                entry.0 = entry.0.saturating_add(self.store.layout.n_head as u64);
            }
        }
        let refs: Vec<NativeStreamingResourceRef> = touched
            .values()
            .map(|&(resource_id, generation)| {
                NativeStreamingResourceRef::new(resource_id, generation)
            })
            .collect();
        let operation_lease = self
            .store
            .registry
            .begin_operation(&refs)
            .map_err(map_streaming_error)?;
        for (&block_id, &(reads, writes)) in &io_counts {
            let (resource_id, resource_generation) = touched
                .get(&block_id)
                .copied()
                .ok_or_else(|| GpuError::Internal("paged KV block metadata missing".to_string()))?;
            operation_lease
                .accumulate_completion_io(resource_id, resource_generation, reads, writes)
                .map_err(map_streaming_error)?;
        }
        let mut read_leases: Vec<NativeStreamingLease> = Vec::with_capacity(refs.len());
        for reference in &refs {
            match self.store.registry.acquire_lease(
                reference.resource_id,
                reference.resource_generation,
                NativeStreamingLeaseMode::SharedRead,
            ) {
                Ok(lease) => read_leases.push(lease),
                Err(error) => return Err(map_streaming_error(error)),
            }
        }
        let meta = self.store.build_cuda_meta(layer, causal, scale, 0.0, 0.0)?;
        let backend = self.session.backend();
        let positions_tensor = Tensor::from_i32(backend, &[n_tokens], positions)
            .map_err(|error| GpuError::Internal(error.to_string()))?;
        let seq_tensor = Tensor::from_i32(backend, &[n_tokens], seq_ids)
            .map_err(|error| GpuError::Internal(error.to_string()))?;
        let out_shape = [
            (self.store.layout.n_head as usize)
                .checked_mul(self.store.layout.head_dim_v as usize)
                .ok_or_else(|| {
                    GpuError::InvalidArgument("paged KV output shape overflow".to_string())
                })?,
            n_tokens,
        ];
        let out = Tensor::empty(backend, DType::F32, &out_shape)
            .map_err(|error| GpuError::Internal(error.to_string()))?;
        let bytes = unsafe {
            (self.procs.attn)(
                self.session.backend().raw(),
                q.raw(),
                positions_tensor.raw(),
                seq_tensor.raw(),
                out.raw(),
                &meta.desc,
            )
        };
        if bytes == 0 {
            return Err(GpuError::Internal(
                "native CUDA paged KV attention rejected the operation".to_string(),
            ));
        }
        let fence = match record_completion_or_drain(&self.session) {
            Ok(fence) => fence,
            Err(error) => {
                // Native attention work is queued; retain leases/tensors until
                // process exit because completion could not be fenced.
                std::mem::forget(operation_lease);
                std::mem::forget(read_leases);
                std::mem::forget(positions_tensor);
                std::mem::forget(seq_tensor);
                std::mem::forget(out);
                std::mem::forget(q.clone_handle());
                return Err(error);
            }
        };
        self.store.metadata_transfer_bytes.set(
            self.store
                .metadata_transfer_bytes
                .get()
                .saturating_add(bytes),
        );
        self.last_metadata_transfer_bytes = bytes;
        let retained = vec![
            q.clone_handle(),
            positions_tensor.clone_handle(),
            seq_tensor.clone_handle(),
            out.clone_handle(),
        ];
        let operation = GpuAsyncOperation::new(fence, vec![operation_lease], read_leases, retained)
            .with_completion_consumption()
            .with_retirement_association(Some(self.retirement.association()));
        Ok(GpuAsyncTensor::new(out, operation))
    }

    pub fn state(&self) -> Result<GpuPagedKvState, GpuError> {
        let registry = self.store.state();
        let mut mapped_blocks = 0u32;
        let mut total_reads = 0u64;
        let mut total_writes = 0u64;
        let block_observations = self.store.block_observations()?;
        for block in &block_observations {
            if block.sequence_refs > 0 {
                mapped_blocks = mapped_blocks.saturating_add(1);
            }
            total_reads = total_reads.saturating_add(block.observation.read_count);
            total_writes = total_writes.saturating_add(block.observation.write_count);
        }
        let last_table_generation = self
            .store
            .sequences
            .values()
            .map(|state| state.generation)
            .max()
            .unwrap_or(0);
        Ok(GpuPagedKvState {
            contract_version: CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION,
            layout: self.store.layout,
            registered_blocks: self.store.blocks.len() as u32,
            mapped_blocks,
            active_sequences: self.store.sequences.len() as u32,
            metadata_transfer_bytes: self.store.metadata_transfer_bytes.get(),
            native_attention_paged: true,
            total_block_reads: total_reads,
            total_token_writes: total_writes,
            last_table_generation,
            registry,
        })
    }

    pub fn last_metadata_transfer_bytes(&self) -> u64 {
        self.last_metadata_transfer_bytes
    }

    /// Read-only observation of this session's bounded transactional scratch
    /// pool (D09). Does not submit native work.
    pub fn scratch_pool_observation(&self) -> GpuPagedKvScratchObservation {
        self.store.scratch_pool_observation()
    }

    /// Bound how many idle device-local scratch bytes/buffers this session may
    /// retain for reuse. Excess cached buffers are released immediately; active
    /// transactions keep their leases until proven completion or rollback.
    pub fn set_scratch_cache_limit(
        &mut self,
        max_cached_bytes: u64,
        max_cached_buffers: u32,
    ) -> Result<(), GpuError> {
        self.session.ensure_session_open()?;
        self.store
            .set_scratch_cache_limit(max_cached_bytes, max_cached_buffers as usize);
        Ok(())
    }

    /// Bounded safety observation for this paged-KV session.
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

    /// Safety observation for one paged-KV resource id/generation.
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

    /// Try to shut down the paged-KV session in place without consuming it.
    ///
    /// Returns `Busy` while associated handles remain pending retirement in an
    /// owner-thread queue, and `DeviceUnavailable` after associated retired
    /// work was retained fail-closed. On those errors the session is left
    /// intact so the owner can drain and retry. On success the session enters
    /// its shut-down state and the final observation is returned.
    pub fn try_shutdown(&mut self) -> Result<GpuPagedKvState, GpuError> {
        self.retirement.ensure_owner_thread()?;
        if self.shutdown_complete {
            return Err(GpuError::InvalidState(
                "paged KV session is already shut down".to_string(),
            ));
        }
        self.retirement.check_shutdown_gate()?;
        if self.safety_observation().health != GpuScopeHealth::Healthy {
            return Err(GpuError::Busy(
                "paged KV session is quarantined; process restart required".to_string(),
            ));
        }
        self.session.ensure_session_open()?;
        self.session.synchronize()?;
        self.complete_pending_operations();
        self.clear_pending_retentions();
        let mut total_reads = 0u64;
        let mut total_writes = 0u64;
        for observation in self.store.registry.observations() {
            total_reads = total_reads.saturating_add(observation.read_count);
            total_writes = total_writes.saturating_add(observation.write_count);
        }
        let _ = self.store.registry.request_shutdown();
        let registry = self.store.state();
        self.shutdown_complete = true;
        Ok(GpuPagedKvState {
            contract_version: CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION,
            layout: self.store.layout,
            registered_blocks: 0,
            mapped_blocks: 0,
            active_sequences: 0,
            metadata_transfer_bytes: self.store.metadata_transfer_bytes.get(),
            native_attention_paged: true,
            total_block_reads: total_reads,
            total_token_writes: total_writes,
            last_table_generation: 0,
            registry,
        })
    }

    pub fn shutdown(mut self) -> Result<GpuPagedKvState, GpuError> {
        self.try_shutdown()
    }
}

impl Drop for GpuPagedKv {
    fn drop(&mut self) {
        if self.shutdown_complete {
            return;
        }
        if self.safety_observation().health != GpuScopeHealth::Healthy {
            return;
        }
        if self.session.synchronize().is_ok() {
            self.complete_pending_operations();
            self.clear_pending_retentions();
            let _ = self.store.registry.request_shutdown();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::retirement::{GpuOwnerRetirementOutcome, GpuOwnerRetirementQueue};
    use crate::gpu::safety::{process_safety_observation, GpuFailureCause};
    use crate::gpu::{GpuBackend, GpuMemoryAccess, GpuTransferEndpoint, GpuTransferRequest};
    use crate::native_streaming::NativeStreamingResourceRef;

    fn build_copy_operation() -> GpuPagedKvCopyOperation {
        let runtime = GpuRuntime::new().expect("runtime");
        let cpu = runtime
            .devices()
            .expect("devices")
            .into_iter()
            .find(|device| device.backend == GpuBackend::Cpu)
            .expect("cpu")
            .id;
        let src_k = runtime
            .allocate(
                cpu,
                GpuMemoryPlacement::HostPageable,
                32,
                64,
                GpuMemoryAccess::ReadWrite,
            )
            .expect("src_k");
        let dst_k = runtime
            .allocate(
                cpu,
                GpuMemoryPlacement::HostPageable,
                32,
                64,
                GpuMemoryAccess::ReadWrite,
            )
            .expect("dst_k");
        let src_v = runtime
            .allocate(
                cpu,
                GpuMemoryPlacement::HostPageable,
                32,
                64,
                GpuMemoryAccess::ReadWrite,
            )
            .expect("src_v");
        let dst_v = runtime
            .allocate(
                cpu,
                GpuMemoryPlacement::HostPageable,
                32,
                64,
                GpuMemoryAccess::ReadWrite,
            )
            .expect("dst_v");
        let stream = runtime.default_stream(cpu).expect("default stream");
        let k_transfer = runtime
            .submit_transfer(
                &stream,
                GpuTransferRequest::new(
                    GpuTransferEndpoint::buffer(&src_k, 0),
                    GpuTransferEndpoint::buffer(&dst_k, 0),
                    16,
                ),
            )
            .expect("k transfer");
        let v_transfer = runtime
            .submit_transfer(
                &stream,
                GpuTransferRequest::new(
                    GpuTransferEndpoint::buffer(&src_v, 0),
                    GpuTransferEndpoint::buffer(&dst_v, 0),
                    16,
                ),
            )
            .expect("v transfer");
        let event = runtime.create_event(cpu).expect("completion event");
        let completion_fence = Some(GpuResourceFence::from_event(event));

        let registry = NativeStreamingRegistry::new();
        let descriptor = NativeStreamingResourceDescriptor {
            kind: StreamingResourceKind::PagedKv,
            resource_id: 601,
            resource_generation: 1,
            tensor_name: Some("paged copy test".to_string()),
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
        let lease = registry
            .begin_operation(&[NativeStreamingResourceRef::new(601, 1)])
            .expect("operation lease");
        let observation = GpuPagedKvCopyObservation {
            contract_version: CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION,
            source_resource_id: 601,
            source_resource_generation: 1,
            source_block_id: 1,
            source_block_generation: 1,
            destination_resource_id: 2,
            destination_resource_generation: 1,
            destination_block_id: 2,
            destination_block_generation: 1,
            k_bytes: 16,
            v_bytes: 16,
            total_bytes: 32,
            async_d2d: true,
            k_direction: GpuTransferDirection::HostToHost,
            v_direction: GpuTransferDirection::HostToHost,
            host_staging_bytes: 0,
        };
        GpuPagedKvCopyOperation {
            observation,
            k_transfer,
            v_transfer,
            completion_fence,
            operation_leases: RefCell::new(Some(vec![lease])),
            leases: RefCell::new(None),
            preimages: RefCell::new(None),
            state: Cell::new(GpuPagedKvCopyState::Pending),
            failure: RefCell::new(None),
            byte_restored: Cell::new(false),
            retirement: None,
        }
    }

    #[test]
    fn paged_copy_cancel_reports_completed_and_rolled_back_failures() {
        let mut completed = build_copy_operation();
        completed.mark_completed();
        assert_eq!(
            completed.request_cancel().unwrap(),
            GpuCancellationOutcome::CompletedBeforeCancellation
        );
        assert_eq!(completed.cancel().unwrap(), GpuPagedKvCopyState::Completed);

        let mut rolled_back = build_copy_operation();
        let failure = safety::new_failure(
            GpuFailureCause::Unknown,
            GpuFailureSource::StagingRuntime,
            "paged copy rolled back in cancel test",
        );
        rolled_back.mark_failed_restored(failure);
        assert_eq!(
            rolled_back.request_cancel().unwrap(),
            GpuCancellationOutcome::FailedRolledBack
        );
        assert!(matches!(
            rolled_back.cancel(),
            Err(GpuError::DeviceUnavailable(_))
        ));
    }

    #[test]
    fn paged_copy_owner_thread_retirement_classifies_completed_and_rolled_back() {
        let completed = build_copy_operation();
        completed.mark_completed();
        let mut queue = GpuOwnerRetirementQueue::new();
        assert_eq!(
            queue.retire_paged_kv_copy(completed).unwrap(),
            GpuOwnerRetirementOutcome::CompletedAndReleased
        );
        let rolled_back = build_copy_operation();
        let failure = safety::new_failure(
            GpuFailureCause::Unknown,
            GpuFailureSource::StagingRuntime,
            "paged copy rolled back in retirement test",
        );
        rolled_back.mark_failed_restored(failure);
        assert_eq!(
            queue.retire_paged_kv_copy(rolled_back).unwrap(),
            GpuOwnerRetirementOutcome::FailedRolledBackAndReleased
        );
        let observation = queue.try_shutdown().unwrap();
        assert_eq!(observation.pending, 0);
        assert_eq!(observation.completed_and_released, 1);
        assert_eq!(observation.failed_rolled_back_and_released, 1);
        assert_eq!(observation.failed_retained, 0);
    }

    #[test]
    fn failed_retained_paged_copy_retirement_fails_closed_in_child() {
        if std::env::var_os("FORGE_RETIREMENT_PAGED_FAILED_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test exe");
            let status = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "gpu::paged_kv::tests::failed_retained_paged_copy_retirement_fails_closed_in_child",
                    "--nocapture",
                ])
                .env("FORGE_RETIREMENT_PAGED_FAILED_CHILD", "1")
                .status()
                .expect("spawn child");
            assert!(
                status.success(),
                "child paged retirement failure test failed: {status}"
            );
            return;
        }
        // `build_copy_operation` has no session retirement association, the
        // same ownership shape as Context-created model-level paged copies.
        let failed = build_copy_operation();
        assert!(failed.retirement_association().is_none());
        let failure = safety::new_failure(
            GpuFailureCause::Unknown,
            GpuFailureSource::StagingRuntime,
            "paged copy failed retained in retirement test",
        );
        failed.mark_failed(failure);
        let mut queue = GpuOwnerRetirementQueue::new();
        assert_eq!(
            queue.retire_paged_kv_copy(failed).unwrap(),
            GpuOwnerRetirementOutcome::FailedRetained
        );
        let observation = queue.observation().unwrap();
        assert_eq!(observation.pending, 0);
        assert_eq!(observation.failed_retained, 1);
        assert!(matches!(
            queue.try_shutdown(),
            Err(GpuError::DeviceUnavailable(_))
        ));
        assert!(process_safety_observation().restart_required);
    }

    #[test]
    fn oversized_paged_copy_wait_timeout_is_rejected_without_mutating_state() {
        let mut operation = build_copy_operation();
        assert!(matches!(
            operation.wait_timeout(Duration::MAX),
            Err(GpuError::InvalidArgument(_))
        ));
        assert_eq!(operation.state(), GpuPagedKvCopyState::Pending);
        // Mark the synthetic pending handle completed for clean test teardown;
        // this test only exercises timeout validation before polling.
        operation.state.set(GpuPagedKvCopyState::Completed);
    }

    #[test]
    fn failed_copy_operation_quarantines_once_and_guards_reports() {
        if std::env::var_os("FORGE_R15_COPY_OP_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test exe");
            let status = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "gpu::paged_kv::tests::failed_copy_operation_quarantines_once_and_guards_reports",
                    "--nocapture",
                ])
                .env("FORGE_R15_COPY_OP_CHILD", "1")
                .status()
                .expect("spawn child");
            assert!(status.success(), "child copy-op test failed: {status}");
            return;
        }
        let mut op = build_copy_operation();
        let pending = op.safety();
        assert_eq!(pending.state, GpuOperationSafetyState::InFlight);
        assert_eq!(pending.retained_transfer_operations, 2);
        assert_eq!(pending.retained_operation_leases, 1);
        let failure = safety::new_failure(
            GpuFailureCause::Unknown,
            GpuFailureSource::StagingRuntime,
            "paged copy failed in test",
        );
        op.mark_failed(failure.clone());
        op.mark_failed(failure.clone());
        assert_eq!(op.state(), GpuPagedKvCopyState::Failed);
        assert_eq!(
            op.request_cancel().unwrap(),
            GpuCancellationOutcome::FailedRetained
        );
        let failed = op.safety();
        assert_eq!(failed.state, GpuOperationSafetyState::FailedRetained);
        assert_eq!(failed.retained_transfer_operations, 2);
        assert_eq!(failed.retained_operation_leases, 1);
        assert_eq!(failed.failure.as_ref(), Some(&failure));
        assert!(process_safety_observation().restart_required);
        assert_eq!(process_safety_observation().counters.failures_observed, 1);
        assert_eq!(failed.affected_resources, 1);

        let _ = op.transfer_reports().expect_err("failed copy reports");
        let _ = op
            .transfer_reports()
            .expect_err("repeated failed copy reports");
        let _ = op.query().expect("failed state is cached");
        assert_eq!(op.state(), GpuPagedKvCopyState::Failed);
        assert_eq!(process_safety_observation().counters.failures_observed, 1);
        // The retained operation lease was quarantined exactly once.
        assert_eq!(failed.retained_operation_leases, 1);
    }

    #[test]
    fn restored_copy_failure_releases_resources_without_quarantine() {
        if std::env::var_os("FORGE_D08_RESTORED_COPY_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test exe");
            let status = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "gpu::paged_kv::tests::restored_copy_failure_releases_resources_without_quarantine",
                    "--nocapture",
                ])
                .env("FORGE_D08_RESTORED_COPY_CHILD", "1")
                .status()
                .expect("spawn child");
            assert!(
                status.success(),
                "child restored copy test failed: {status}"
            );
            return;
        }
        let op = build_copy_operation();
        let failure = safety::new_failure(
            GpuFailureCause::Unknown,
            GpuFailureSource::StagingRuntime,
            "paged copy rolled back in test",
        );
        op.mark_failed_restored(failure.clone());
        assert_eq!(op.state(), GpuPagedKvCopyState::Failed);
        let observation = op.safety();
        assert_eq!(observation.state, GpuOperationSafetyState::FailedRolledBack);
        assert_eq!(observation.recovery, GpuRecoveryRequirement::None);
        assert_eq!(observation.retained_operation_leases, 0);
        assert_eq!(observation.retained_read_leases, 0);
        assert_eq!(observation.retained_write_leases, 0);
        assert_eq!(observation.retained_transfer_operations, 0);
        assert_eq!(observation.failure.as_ref(), Some(&failure));
        assert!(
            !safety::process_safety_observation().restart_required,
            "proven byte restoration must not latch process quarantine"
        );
        let _ = op
            .transfer_reports()
            .expect_err("restored failure still reports failure on transfer_reports");
    }

    #[test]
    fn preimage_restore_rejects_unstaged_scratch_and_release_recycles_leases() {
        let runtime = GpuRuntime::new().expect("runtime");
        let device = runtime
            .devices()
            .expect("devices")
            .into_iter()
            .find(|device| device.backend == crate::gpu::GpuBackend::Cpu)
            .expect("cpu device")
            .id;
        let pool = GpuScratchPool::new(&runtime, 1024, 4);
        let bytes = 16u64;
        let dest_k = Rc::new(
            runtime
                .allocate_host_pageable(device, bytes)
                .expect("destination K"),
        );
        let dest_v = Rc::new(
            runtime
                .allocate_host_pageable(device, bytes)
                .expect("destination V"),
        );
        let backup_k = pool
            .acquire(&runtime, device, GpuMemoryPlacement::HostPageable, bytes)
            .expect("backup K");
        let backup_v = pool
            .acquire(&runtime, device, GpuMemoryPlacement::HostPageable, bytes)
            .expect("backup V");
        let destination = PagedKvBlockMeta {
            block_id: 1,
            block_generation: 1,
            resource_id: 1,
            resource_generation: 1,
            k_ptr: 0,
            v_ptr: 0,
            k_bytes: bytes,
            v_bytes: bytes,
            k_byte_offset: 0,
            v_byte_offset: 0,
            immutable: false,
            k_buffer: dest_k,
            v_buffer: dest_v,
        };
        let preimages = PagedKvPreimages {
            runtime: GpuRuntime::from_inner(runtime.owner_inner()),
            device,
            entries: vec![PagedKvPreimage {
                destination,
                backup_k,
                backup_v,
                staged: false,
            }],
        };
        let stream = runtime.default_stream(device).expect("stream");
        let error = restore_paged_kv_preimages(&preimages, &stream, &[(true, true)])
            .expect_err("unstaged scratch must not be restored");
        assert!(matches!(error, GpuError::Internal(_)), "{error:?}");

        let mut operation_leases = None;
        let mut leases = None;
        let mut preimages = Some(preimages);
        release_byte_transaction_resources(&mut operation_leases, &mut leases, &mut preimages);
        assert!(preimages.is_none());
        let snapshot = pool.snapshot();
        assert_eq!(snapshot.active_leases, 0);
        assert_eq!(snapshot.cached_buffers, 2);
        assert_eq!(snapshot.cached_bytes, 2 * bytes);
    }
}
