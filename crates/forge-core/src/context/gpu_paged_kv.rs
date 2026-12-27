//! Model-level CUDA external paged-KV methods on [`Context`].
//!
//! The native context is opened with `ContextOptions::paged_kv = true` on a
//! fully CUDA-offloaded standard-attention model. This module mirrors the
//! context's native paged block/sequence state into the shared
//! `native_streaming` registry and drives the existing native paged-KV FFI
//! with external-device block descriptors. Native CUDA graph custom ops read
//! and write the external pages directly; no K/V payload copy is performed.

use super::Context;
use crate::batch::SeqId;
use crate::gpu::paged_kv::{
    map_streaming_error, prepare_cow_write_transaction, prepare_paged_kv_block,
    resolve_cuda_paged_kv_procs, submit_paged_kv_block_copy, GpuPagedKvBlockDescriptor,
    GpuPagedKvBlockObservation, GpuPagedKvCopyOperation, GpuPagedKvCowDestination,
    GpuPagedKvCowReport, GpuPagedKvLayout, GpuPagedKvSequenceObservation, GpuPagedKvState,
    PagedKvStore,
};
use crate::gpu::safety::{GpuResourceSafetyObservation, GpuStreamingSafetyObservation};
use crate::gpu::{GpuBuffer, GpuDeviceId, GpuError, GpuRuntime, GpuStream, RuntimeInner};
use crate::native_streaming::{
    NativeBindingEvidence, NativeStreamingReleaseCompletion, NativeStreamingReleaseOutcome,
    NativeStreamingResourceRef,
};
use crate::paged_kv::{PagedKvError, PagedKvFormat, PagedKvLayout};
use crate::streaming::{StreamingError, StreamingResourceKind};
use std::ffi::c_void;
use std::sync::Arc;

pub(crate) struct ContextGpuPagedKv {
    pub(crate) store: PagedKvStore,
    runtime_owner: Option<Arc<RuntimeInner>>,
    device: GpuDeviceId,
    backend_name: String,
}

fn map_paged_status(operation: &'static str, status: i32) -> GpuError {
    use forge_sys::paged_kv_status as s;
    match status {
        s::OK => GpuError::Internal(format!("paged KV {operation} unexpectedly returned OK")),
        s::INVALID_ARGUMENT => {
            GpuError::InvalidArgument(format!("native paged KV {operation} rejected arguments"))
        }
        s::BUSY => GpuError::Busy(format!("native paged KV {operation} is busy")),
        s::UNSUPPORTED => {
            GpuError::Unsupported(format!("native paged KV {operation} is unsupported"))
        }
        s::STALE_GENERATION => {
            GpuError::StaleGeneration(format!("native paged KV {operation} generation is stale"))
        }
        s::MISSING_BLOCK => GpuError::NotFound(format!(
            "native paged KV {operation} block/sequence is missing"
        )),
        s::ALLOCATION_FAILED => {
            GpuError::OutOfMemory(format!("native paged KV {operation} allocation failed"))
        }
        s::INVALID_STATE => {
            GpuError::InvalidState(format!("native paged KV {operation} state is invalid"))
        }
        other => GpuError::Internal(format!(
            "native paged KV {operation} failed with status {other}"
        )),
    }
}

fn map_paged_error(error: PagedKvError) -> GpuError {
    match error {
        PagedKvError::InvalidLayout(message) => GpuError::InvalidArgument(message),
        PagedKvError::InvalidTable(message) => GpuError::InvalidArgument(message),
        PagedKvError::ContextMismatch { .. } | PagedKvError::SequenceMismatch { .. } => {
            GpuError::InvalidArgument(error.to_string())
        }
        PagedKvError::SequenceOutOfRange { .. } => GpuError::InvalidArgument(error.to_string()),
        PagedKvError::StaleGeneration { .. } => GpuError::StaleGeneration(error.to_string()),
        PagedKvError::DuplicateBlock(_) => GpuError::InvalidArgument(error.to_string()),
        PagedKvError::MissingBlock(_) => GpuError::NotFound(error.to_string()),
        PagedKvError::BlockSize { .. } => GpuError::SizeMismatch(error.to_string()),
        PagedKvError::CopyOnWriteRequired(_) => GpuError::Unsupported(error.to_string()),
        PagedKvError::Inflight => GpuError::Busy(error.to_string()),
        PagedKvError::Unsupported(message) => GpuError::Unsupported(message),
        PagedKvError::PositionMismatch(message) => GpuError::InvalidState(message),
        PagedKvError::NativeStateMalformed(message) => GpuError::Internal(message),
        PagedKvError::DestinationNotEmpty(_) => GpuError::InvalidState(error.to_string()),
        PagedKvError::Allocation(message) => GpuError::OutOfMemory(message),
        PagedKvError::Native(message) => GpuError::Internal(message),
        PagedKvError::NativeStatus { operation, status } => map_paged_status(operation, status),
    }
}

impl ContextGpuPagedKv {
    fn new(
        runtime: &GpuRuntime,
        device: GpuDeviceId,
        layout: GpuPagedKvLayout,
    ) -> Result<Self, GpuError> {
        if runtime.is_shutdown() {
            return Err(GpuError::Shutdown);
        }
        let _ = resolve_cuda_paged_kv_procs(runtime, device)?;
        let store = PagedKvStore::new(layout)?;
        let backend_name = format!("CUDA{}", device.index());
        Ok(Self {
            store,
            runtime_owner: Some(runtime.owner_inner()),
            device,
            backend_name,
        })
    }

    fn register_block(
        &mut self,
        raw_ctx: *mut forge_sys::llama_context,
        k_buffer: GpuBuffer,
        v_buffer: GpuBuffer,
        descriptor: GpuPagedKvBlockDescriptor,
    ) -> Result<GpuPagedKvBlockObservation, GpuError> {
        if raw_ctx.is_null() {
            return Err(GpuError::InvalidArgument("null llama context".to_string()));
        }
        if let Some(owner) = &self.runtime_owner {
            if !k_buffer.belongs_to_runtime(owner) || !v_buffer.belongs_to_runtime(owner) {
                return Err(GpuError::InvalidArgument(
                    "paged KV block belongs to a different R12.0 GPU runtime than earlier blocks"
                        .to_string(),
                ));
            }
        }
        let prepared =
            prepare_paged_kv_block(&k_buffer, &v_buffer, &self.store.layout, &descriptor)?;
        if prepared.device != self.device || prepared.native_device_index != self.device.index() {
            return Err(GpuError::InvalidArgument(format!(
                "paged KV block device {} does not match context streaming device {}",
                prepared.device.index(),
                self.device.index()
            )));
        }
        // Preflight every fallible Rust-registry condition before the native
        // mutation. The post-native Rust commit is then infallible, so a
        // failed native registration leaves Rust untouched and never needs a
        // cleanup unregister whose status could be lost.
        let resource_descriptor = self
            .store
            .validate_block_registration(&descriptor, &prepared)?;
        let native = forge_sys::llama_paged_kv_block {
            id: descriptor.block_id,
            generation: descriptor.block_generation,
            k: prepared.k_ptr as usize as *mut c_void,
            v: prepared.v_ptr as usize as *mut c_void,
            k_bytes: usize::try_from(prepared.k_bytes).map_err(|_| {
                GpuError::InvalidArgument("paged KV K bytes exceed usize".to_string())
            })?,
            v_bytes: usize::try_from(prepared.v_bytes).map_err(|_| {
                GpuError::InvalidArgument("paged KV V bytes exceed usize".to_string())
            })?,
            immutable: u32::from(descriptor.immutable),
            reserved: forge_sys::PAGED_KV_BLOCK_FLAG_EXTERNAL_DEVICE,
        };
        let status =
            unsafe { forge_sys::llama_context_paged_kv_register_blocks(raw_ctx, &native, 1) };
        if status != forge_sys::paged_kv_status::OK {
            return Err(map_paged_status("register_blocks", status));
        }
        let owner = k_buffer.runtime_owner();
        let evidence = NativeBindingEvidence {
            direct_pointer_binding_verified: true,
            bound_backend_name: Some(self.backend_name.clone()),
        };
        let observation = self.store.commit_block_registration(
            k_buffer,
            v_buffer,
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

    fn bind_sequence(
        &mut self,
        raw_ctx: *mut forge_sys::llama_context,
        sequence: SeqId,
        generation: u64,
        expected_generation: u64,
        block_ids: &[u64],
        committed_tokens: u32,
    ) -> Result<GpuPagedKvSequenceObservation, GpuError> {
        if raw_ctx.is_null() {
            return Err(GpuError::InvalidArgument("null llama context".to_string()));
        }
        let retentions = self.store.validate_sequence_binding(
            sequence,
            generation,
            expected_generation,
            block_ids,
            committed_tokens,
        )?;
        let seq_id = i32::try_from(sequence)
            .map_err(|_| GpuError::InvalidArgument("paged KV sequence exceeds i32".to_string()))?;
        let status = unsafe {
            forge_sys::llama_context_paged_kv_set_sequence(
                raw_ctx,
                seq_id,
                block_ids.as_ptr(),
                block_ids.len(),
                committed_tokens,
                generation,
                expected_generation,
            )
        };
        if status != forge_sys::paged_kv_status::OK {
            return Err(map_paged_status("set_sequence", status));
        }
        Ok(self.store.commit_sequence_binding(
            sequence,
            generation,
            block_ids,
            committed_tokens,
            retentions,
        ))
    }

    fn unbind_sequence(
        &mut self,
        raw_ctx: *mut forge_sys::llama_context,
        sequence: SeqId,
        expected_generation: u64,
    ) -> Result<(), GpuError> {
        if raw_ctx.is_null() {
            return Err(GpuError::InvalidArgument("null llama context".to_string()));
        }
        self.store
            .validate_unbind_sequence(sequence, expected_generation)?;
        let seq_id = i32::try_from(sequence)
            .map_err(|_| GpuError::InvalidArgument("paged KV sequence exceeds i32".to_string()))?;
        let status = unsafe {
            forge_sys::llama_context_paged_kv_remove_sequence(raw_ctx, seq_id, expected_generation)
        };
        if status != forge_sys::paged_kv_status::OK {
            return Err(map_paged_status("remove_sequence", status));
        }
        self.store.unbind_sequence(sequence, expected_generation)
    }

    fn release_block(
        &mut self,
        raw_ctx: *mut forge_sys::llama_context,
        resource_id: u64,
        generation: u64,
    ) -> Result<NativeStreamingReleaseOutcome, GpuError> {
        if raw_ctx.is_null() {
            return Err(GpuError::InvalidArgument("null llama context".to_string()));
        }
        let observation = self.store.block_observation(resource_id, generation)?;
        if observation.sequence_refs > 0 {
            return Err(GpuError::Busy(format!(
                "paged KV block {} is referenced by an active sequence mapping; unbind the sequence first",
                observation.block_id
            )));
        }
        let meta = self.store.block_by_resource(resource_id, generation)?;
        let block_id = meta.block_id;
        let block_generation = meta.block_generation;
        let status = unsafe {
            forge_sys::llama_context_paged_kv_unregister_block(raw_ctx, block_id, block_generation)
        };
        if status != forge_sys::paged_kv_status::OK {
            return Err(map_paged_status("unregister_block", status));
        }
        self.store.release_block(resource_id, generation)
    }

    fn release_block_with_completion(
        &mut self,
        raw_ctx: *mut forge_sys::llama_context,
        resource_id: u64,
        generation: u64,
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
            .released_outcome(resource_id, generation)
            .is_some()
        {
            return self
                .store
                .release_block_with_completion(resource_id, generation);
        }
        let observation = self.store.block_observation(resource_id, generation)?;
        if observation.sequence_refs > 0 {
            return Err(GpuError::Busy(format!(
                "paged KV block {} is referenced by an active sequence mapping; unbind the sequence first",
                observation.block_id
            )));
        }
        let meta = self.store.block_by_resource(resource_id, generation)?;
        let block_id = meta.block_id;
        let block_generation = meta.block_generation;
        let status = unsafe {
            forge_sys::llama_context_paged_kv_unregister_block(raw_ctx, block_id, block_generation)
        };
        if status != forge_sys::paged_kv_status::OK {
            return Err(map_paged_status("unregister_block", status));
        }
        self.store
            .release_block_with_completion(resource_id, generation)
    }

    fn release_completion(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<NativeStreamingReleaseCompletion, GpuError> {
        self.store.release_completion(resource_id, generation)
    }

    fn runtime_handle(&self) -> Result<GpuRuntime, GpuError> {
        let owner = self.runtime_owner.as_ref().ok_or_else(|| {
            GpuError::InvalidState("paged KV has no registered block runtime".to_string())
        })?;
        Ok(GpuRuntime::from_inner(Arc::clone(owner)))
    }

    fn copy_block(
        &self,
        source_resource_id: u64,
        source_resource_generation: u64,
        destination_resource_id: u64,
        destination_resource_generation: u64,
        stream: &GpuStream,
    ) -> Result<GpuPagedKvCopyOperation, GpuError> {
        let (source, destination) = self.store.validate_copy_blocks(
            source_resource_id,
            source_resource_generation,
            destination_resource_id,
            destination_resource_generation,
        )?;
        let runtime = self.runtime_handle()?;
        submit_paged_kv_block_copy(&self.store, &runtime, &source, &destination, stream)
    }

    fn fork_sequence(
        &mut self,
        raw_ctx: *mut forge_sys::llama_context,
        source_sequence: SeqId,
        destination_sequence: SeqId,
        destination_generation: u64,
        expected_destination_generation: u64,
    ) -> Result<GpuPagedKvSequenceObservation, GpuError> {
        if raw_ctx.is_null() {
            return Err(GpuError::InvalidArgument("null llama context".to_string()));
        }
        let source_id = i32::try_from(source_sequence)
            .map_err(|_| GpuError::InvalidArgument("paged KV sequence exceeds i32".to_string()))?;
        let destination_id = i32::try_from(destination_sequence)
            .map_err(|_| GpuError::InvalidArgument("paged KV sequence exceeds i32".to_string()))?;
        // Decode advances native committed positions without touching the Rust
        // mirror, so read the exact native source facts before prevalidation.
        let mut source_info = forge_sys::llama_paged_kv_sequence_info::default();
        let status = unsafe {
            forge_sys::llama_context_paged_kv_sequence_info(raw_ctx, source_id, &mut source_info)
        };
        if status != forge_sys::paged_kv_status::OK {
            return Err(map_paged_status("fork_source_info", status));
        }
        let (block_ids, committed_tokens, retentions) =
            self.store.prepare_fork_sequence_from_native(
                source_sequence,
                source_info.generation,
                source_info.n_blocks,
                source_info.committed_tokens,
                destination_sequence,
                destination_generation,
                expected_destination_generation,
            )?;
        let status = unsafe {
            forge_sys::llama_context_paged_kv_fork_sequence(
                raw_ctx,
                source_id,
                source_info.generation,
                destination_id,
                destination_generation,
                expected_destination_generation,
            )
        };
        if status != forge_sys::paged_kv_status::OK {
            return Err(map_paged_status("fork_sequence", status));
        }
        Ok(self.store.commit_fork_sequence(
            source_sequence,
            committed_tokens,
            destination_sequence,
            destination_generation,
            &block_ids,
            committed_tokens,
            retentions,
        ))
    }

    fn cow_prepare_write(
        &mut self,
        raw_ctx: *mut forge_sys::llama_context,
        sequence: SeqId,
        positions: &[i32],
        destinations: &[GpuPagedKvCowDestination],
        expected_sequence_generation: u64,
        stream: &GpuStream,
    ) -> Result<GpuPagedKvCowReport, GpuError> {
        if raw_ctx.is_null() {
            return Err(GpuError::InvalidArgument("null llama context".to_string()));
        }
        let runtime = self.runtime_handle()?;
        let seq_id = i32::try_from(sequence)
            .map_err(|_| GpuError::InvalidArgument("paged KV sequence exceeds i32".to_string()))?;
        // Decode advances native committed positions without touching the
        // Rust mirror; query and synchronize the exact committed token count
        // before planning/committing COW.
        let mut raw = forge_sys::llama_paged_kv_sequence_info::default();
        let status =
            unsafe { forge_sys::llama_context_paged_kv_sequence_info(raw_ctx, seq_id, &mut raw) };
        if status != forge_sys::paged_kv_status::OK {
            return Err(map_paged_status("sequence_info", status));
        }
        self.store
            .sync_sequence_committed_tokens(sequence, raw.committed_tokens)?;
        let committed_tokens = raw.committed_tokens;
        prepare_cow_write_transaction(
            &mut self.store,
            &runtime,
            stream,
            sequence,
            positions,
            destinations,
            expected_sequence_generation,
            |new_block_ids, new_generation, old_generation| {
                let status = unsafe {
                    forge_sys::llama_context_paged_kv_set_sequence(
                        raw_ctx,
                        seq_id,
                        new_block_ids.as_ptr(),
                        new_block_ids.len(),
                        committed_tokens,
                        new_generation,
                        old_generation,
                    )
                };
                if status != forge_sys::paged_kv_status::OK {
                    return Err(map_paged_status("cow_set_sequence", status));
                }
                Ok(())
            },
        )
    }

    fn shared_blocks(&self) -> Result<Vec<GpuPagedKvBlockObservation>, GpuError> {
        self.store.shared_block_observations()
    }

    fn sync_from_native(&self, raw_ctx: *mut forge_sys::llama_context) -> Result<(), GpuError> {
        if raw_ctx.is_null() {
            return Err(GpuError::InvalidArgument("null llama context".to_string()));
        }
        let mut raw = forge_sys::llama_paged_kv_state::default();
        let status = unsafe { forge_sys::llama_context_paged_kv_state(raw_ctx, &mut raw) };
        if status != forge_sys::paged_kv_status::OK {
            return Err(map_paged_status("state", status));
        }
        self.store.metadata_transfer_bytes.set(raw.reserved);
        let resources = crate::streaming::streaming_resources_impl(
            raw_ctx,
            Some(StreamingResourceKind::PagedKv),
        )
        .map_err(|error| match error {
            StreamingError::Busy => GpuError::Busy("native streaming resources busy".to_string()),
            StreamingError::Unsupported(message) => GpuError::Unsupported(message),
            other => GpuError::Internal(other.to_string()),
        })?;
        for resource in resources {
            if let Err(error) = self.store.sync_native_io(
                resource.resource_id,
                resource.read_count,
                resource.write_count,
            ) {
                if !matches!(error, GpuError::NotFound(_)) {
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    fn state(&self, raw_ctx: *mut forge_sys::llama_context) -> Result<GpuPagedKvState, GpuError> {
        self.sync_from_native(raw_ctx)?;
        let mut raw = forge_sys::llama_paged_kv_state::default();
        let status = unsafe { forge_sys::llama_context_paged_kv_state(raw_ctx, &mut raw) };
        if status != forge_sys::paged_kv_status::OK {
            return Err(map_paged_status("state", status));
        }
        let block_observations = self.store.block_observations()?;
        let mapped_blocks = block_observations
            .iter()
            .filter(|block| block.sequence_refs > 0)
            .count() as u32;
        Ok(GpuPagedKvState {
            contract_version: crate::gpu::paged_kv::CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION,
            layout: self.store.layout,
            registered_blocks: self.store.blocks_count() as u32,
            mapped_blocks,
            active_sequences: self.store.sequences_count() as u32,
            metadata_transfer_bytes: raw.reserved,
            native_attention_paged: raw.native_attention_paged != 0,
            total_block_reads: raw.total_block_reads,
            total_token_writes: raw.total_token_writes,
            last_table_generation: raw.last_table_generation,
            registry: self.store.state(),
        })
    }

    fn sequence_observation(
        &self,
        raw_ctx: *mut forge_sys::llama_context,
        sequence: SeqId,
    ) -> Result<GpuPagedKvSequenceObservation, GpuError> {
        let seq_id = i32::try_from(sequence)
            .map_err(|_| GpuError::InvalidArgument("paged KV sequence exceeds i32".to_string()))?;
        let mut raw = forge_sys::llama_paged_kv_sequence_info::default();
        let status =
            unsafe { forge_sys::llama_context_paged_kv_sequence_info(raw_ctx, seq_id, &mut raw) };
        if status != forge_sys::paged_kv_status::OK {
            return Err(map_paged_status("sequence_info", status));
        }
        let block_ids = self
            .store
            .sequence_observation(sequence)
            .map(|observation| observation.block_ids)
            .unwrap_or_default();
        Ok(GpuPagedKvSequenceObservation {
            sequence,
            generation: raw.generation,
            committed_tokens: raw.committed_tokens,
            capacity_tokens: raw.capacity_tokens,
            n_blocks: raw.n_blocks,
            block_ids,
        })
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
}

impl Context {
    /// Bounded safety observation for the context-attached GPU paged-KV store.
    /// Read-only and available after quarantine.
    pub fn gpu_paged_kv_safety_observation(
        &self,
    ) -> Result<GpuStreamingSafetyObservation, GpuError> {
        let state = self.gpu_paged_kv.as_deref().ok_or_else(|| {
            GpuError::InvalidState(
                "GPU paged KV streaming is not open for this context".to_string(),
            )
        })?;
        Ok(state.safety_observation())
    }

    /// Safety observation for one context-attached paged-KV resource.
    pub fn gpu_paged_kv_resource_safety(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<GpuResourceSafetyObservation, GpuError> {
        let state = self.gpu_paged_kv.as_deref().ok_or_else(|| {
            GpuError::InvalidState(
                "GPU paged KV streaming is not open for this context".to_string(),
            )
        })?;
        state.resource_safety(resource_id, generation)
    }

    /// Open the R12.4 model-level CUDA paged-KV session for a context opened
    /// with `ContextOptions::paged_kv = true` on a CUDA-offloaded standard
    /// attention model. Configures the native paged-KV geometry and attaches
    /// the shared `native_streaming` resource registry.
    pub fn gpu_paged_kv_open(
        &mut self,
        runtime: &GpuRuntime,
        device: GpuDeviceId,
        layout: GpuPagedKvLayout,
    ) -> Result<(), GpuError> {
        self.ensure_gpu_usable()?;
        if self.gpu_paged_kv.is_some() {
            return Err(GpuError::InvalidState(
                "GPU paged KV streaming is already open for this context".to_string(),
            ));
        }
        if !self.paged_kv_enabled {
            return Err(GpuError::Unsupported(
                "context must be opened with paged_kv = true for GPU paged KV streaming"
                    .to_string(),
            ));
        }
        let gpu_layers = unsafe { forge_sys::llama_model_effective_gpu_layers(self.model_raw) };
        if gpu_layers <= 0 {
            return Err(GpuError::Unsupported(
                "GPU paged KV streaming requires a CUDA-offloaded model".to_string(),
            ));
        }
        let format = PagedKvFormat::from_dtype(layout.dtype_k).ok_or_else(|| {
            GpuError::Unsupported(format!(
                "paged KV K dtype {} is unsupported",
                layout.dtype_k.name()
            ))
        })?;
        if layout.dtype_v != layout.dtype_k {
            return Err(GpuError::Unsupported(
                "model-level CUDA paged KV requires equal K and V formats".to_string(),
            ));
        }
        let paged_layout = PagedKvLayout::new(
            format,
            layout.n_layer,
            layout.n_head_kv,
            layout.head_dim_k,
            layout.head_dim_v,
            layout.block_tokens,
        )
        .map_err(map_paged_error)?;
        let model_heads = super::paged_kv::model_head_count(self).map_err(map_paged_error)?;
        if layout.n_head != model_heads {
            return Err(GpuError::InvalidArgument(format!(
                "paged KV layout n_head {} does not match model head count {model_heads}",
                layout.n_head
            )));
        }
        // Build the Rust-side session before mutating native configure state so
        // a failed session construction leaves the context unconfigured and
        // retryable with another layout.
        let state = ContextGpuPagedKv::new(runtime, device, layout)?;
        let native_state = self
            .paged_kv_configure(&paged_layout)
            .map_err(map_paged_error)?;
        if native_state.n_head != layout.n_head {
            return Err(GpuError::InvalidArgument(format!(
                "native paged KV head count {} does not match layout {}",
                native_state.n_head, layout.n_head
            )));
        }
        self.gpu_paged_kv = Some(Box::new(state));
        Ok(())
    }

    fn gpu_paged_kv_state_mut(&mut self) -> Result<&mut ContextGpuPagedKv, GpuError> {
        self.ensure_gpu_usable()?;
        self.gpu_paged_kv.as_deref_mut().ok_or_else(|| {
            GpuError::InvalidState(
                "GPU paged KV streaming is not open for this context; call gpu_paged_kv_open first"
                    .to_string(),
            )
        })
    }

    fn gpu_paged_kv_state_ref(&self) -> Result<&ContextGpuPagedKv, GpuError> {
        self.gpu_paged_kv.as_deref().ok_or_else(|| {
            GpuError::InvalidState(
                "GPU paged KV streaming is not open for this context; call gpu_paged_kv_open first"
                    .to_string(),
            )
        })
    }

    /// Register one external CUDA K/V block pair on the loaded paged-KV model.
    pub fn gpu_paged_kv_register_block(
        &mut self,
        k_buffer: GpuBuffer,
        v_buffer: GpuBuffer,
        descriptor: GpuPagedKvBlockDescriptor,
    ) -> Result<GpuPagedKvBlockObservation, GpuError> {
        let raw = self.raw;
        let state = self.gpu_paged_kv_state_mut()?;
        state.register_block(raw, k_buffer, v_buffer, descriptor)
    }

    /// Atomically bind or replace one sequence's logical-to-physical mapping.
    pub fn gpu_paged_kv_bind_sequence(
        &mut self,
        sequence: SeqId,
        generation: u64,
        expected_generation: u64,
        block_ids: &[u64],
        committed_tokens: u32,
    ) -> Result<GpuPagedKvSequenceObservation, GpuError> {
        let raw = self.raw;
        let state = self.gpu_paged_kv_state_mut()?;
        state.bind_sequence(
            raw,
            sequence,
            generation,
            expected_generation,
            block_ids,
            committed_tokens,
        )
    }

    /// Remove one sequence mapping after native execution is synchronized.
    pub fn gpu_paged_kv_unbind_sequence(
        &mut self,
        sequence: SeqId,
        expected_generation: u64,
    ) -> Result<(), GpuError> {
        let raw = self.raw;
        let state = self.gpu_paged_kv_state_mut()?;
        state.unbind_sequence(raw, sequence, expected_generation)
    }

    /// Release one unbound model-level external paged-KV block.
    pub fn gpu_paged_kv_release_block(
        &mut self,
        resource_id: u64,
        generation: u64,
    ) -> Result<NativeStreamingReleaseOutcome, GpuError> {
        let raw = self.raw;
        let state = self.gpu_paged_kv_state_mut()?;
        state.release_block(raw, resource_id, generation)
    }

    /// Request release with an exact-generation completion handle.
    pub fn gpu_paged_kv_release_block_with_completion(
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
        let raw = self.raw;
        let state = self.gpu_paged_kv_state_mut()?;
        state.release_block_with_completion(raw, resource_id, generation)
    }

    /// Obtain a model-level paged-KV block release completion handle.
    pub fn gpu_paged_kv_release_completion(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<NativeStreamingReleaseCompletion, GpuError> {
        let state = self.gpu_paged_kv_state_ref()?;
        state.release_completion(resource_id, generation)
    }

    /// Atomically fork a model-level sequence's block table, committed token
    /// count and cell membership to a destination sequence, sharing block
    /// retentions and preserving generations. Populated and empty sources are
    /// supported; a fresh destination (`expected_destination_generation == 0`)
    /// or replacement of an existing destination generation is validated
    /// before native mutation. The provider owns the native transaction, so
    /// callers must not use the legacy placeholder + `Memory::copy_seq`
    /// workaround to build populated forks.
    pub fn gpu_paged_kv_fork_sequence(
        &mut self,
        source_sequence: SeqId,
        destination_sequence: SeqId,
        destination_generation: u64,
        expected_destination_generation: u64,
    ) -> Result<GpuPagedKvSequenceObservation, GpuError> {
        let raw = self.raw;
        let state = self.gpu_paged_kv_state_mut()?;
        state.fork_sequence(
            raw,
            source_sequence,
            destination_sequence,
            destination_generation,
            expected_destination_generation,
        )
    }

    /// Submit a native CUDA D2D copy between two model-level registered
    /// paged-KV blocks (zero host staging).
    pub fn gpu_paged_kv_copy_block(
        &mut self,
        source_resource_id: u64,
        source_resource_generation: u64,
        destination_resource_id: u64,
        destination_resource_generation: u64,
        stream: &GpuStream,
    ) -> Result<GpuPagedKvCopyOperation, GpuError> {
        let state = self.gpu_paged_kv_state_mut()?;
        state.copy_block(
            source_resource_id,
            source_resource_generation,
            destination_resource_id,
            destination_resource_generation,
            stream,
        )
    }

    /// Transactional COW-aware write preparation for model-level paged KV.
    pub fn gpu_paged_kv_cow_prepare_write(
        &mut self,
        sequence: SeqId,
        positions: &[i32],
        destinations: &[GpuPagedKvCowDestination],
        expected_sequence_generation: u64,
        stream: &GpuStream,
    ) -> Result<GpuPagedKvCowReport, GpuError> {
        let raw = self.raw;
        let state = self.gpu_paged_kv_state_mut()?;
        state.cow_prepare_write(
            raw,
            sequence,
            positions,
            destinations,
            expected_sequence_generation,
            stream,
        )
    }

    /// Observations of model-level blocks shared by multiple sequences.
    pub fn gpu_paged_kv_shared_blocks(&self) -> Result<Vec<GpuPagedKvBlockObservation>, GpuError> {
        let state = self.gpu_paged_kv_state_ref()?;
        state.shared_blocks()
    }

    /// Query one block observation, synchronizing native counters first.
    pub fn gpu_paged_kv_resource_observation(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<GpuPagedKvBlockObservation, GpuError> {
        let state = self.gpu_paged_kv_state_ref()?;
        state.sync_from_native(self.raw)?;
        state.store.block_observation(resource_id, generation)
    }

    /// Query all block observations, synchronizing native counters first.
    pub fn gpu_paged_kv_resources(&self) -> Result<Vec<GpuPagedKvBlockObservation>, GpuError> {
        let state = self.gpu_paged_kv_state_ref()?;
        state.sync_from_native(self.raw)?;
        state.store.block_observations()
    }

    /// Query one sequence's native/Rust mapping facts.
    pub fn gpu_paged_kv_sequence(
        &self,
        sequence: SeqId,
    ) -> Result<GpuPagedKvSequenceObservation, GpuError> {
        let state = self.gpu_paged_kv_state_ref()?;
        state.sequence_observation(self.raw, sequence)
    }

    /// Query all sequences currently mirrored in the session store.
    pub fn gpu_paged_kv_sequences(&self) -> Result<Vec<GpuPagedKvSequenceObservation>, GpuError> {
        let state = self.gpu_paged_kv_state_ref()?;
        let sequences = state.store.sequence_observations();
        let mut result = Vec::with_capacity(sequences.len());
        for sequence in sequences {
            result.push(state.sequence_observation(self.raw, sequence.sequence)?);
        }
        Ok(result)
    }

    /// Aggregate paged-KV session state and observations.
    pub fn gpu_paged_kv_state(&self) -> Result<GpuPagedKvState, GpuError> {
        let state = self.gpu_paged_kv_state_ref()?;
        state.state(self.raw)
    }

    /// Acquire a shared-read lease on one registered paged-KV block.
    pub fn gpu_paged_kv_acquire_read_lease(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<crate::native_streaming::NativeStreamingLease, GpuError> {
        self.ensure_gpu_usable()?;
        let state = self.gpu_paged_kv_state_ref()?;
        state
            .store
            .registry
            .acquire_lease(
                resource_id,
                generation,
                crate::native_streaming::NativeStreamingLeaseMode::SharedRead,
            )
            .map_err(|error| match error {
                StreamingError::NotFound(message) => GpuError::NotFound(message),
                StreamingError::StaleGeneration => {
                    GpuError::StaleGeneration("paged KV resource generation is stale".to_string())
                }
                StreamingError::Unsupported(message) => GpuError::Unsupported(message),
                other => GpuError::Internal(other.to_string()),
            })
    }

    /// Acquire an exclusive-write lease on one registered mutable block.
    pub fn gpu_paged_kv_acquire_write_lease(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<crate::native_streaming::NativeStreamingLease, GpuError> {
        self.ensure_gpu_usable()?;
        let state = self.gpu_paged_kv_state_ref()?;
        state
            .store
            .registry
            .acquire_lease(
                resource_id,
                generation,
                crate::native_streaming::NativeStreamingLeaseMode::ExclusiveWrite,
            )
            .map_err(|error| match error {
                StreamingError::NotFound(message) => GpuError::NotFound(message),
                StreamingError::StaleGeneration => {
                    GpuError::StaleGeneration("paged KV resource generation is stale".to_string())
                }
                StreamingError::Unsupported(message) => GpuError::Unsupported(message),
                StreamingError::Conflict(message) => GpuError::Busy(message),
                other => GpuError::Internal(other.to_string()),
            })
    }

    /// Acquire an in-flight operation token covering paged-KV resources.
    pub fn gpu_paged_kv_acquire_operation_lease(
        &self,
        resources: &[NativeStreamingResourceRef],
    ) -> Result<crate::native_streaming::NativeStreamingOperationLease, GpuError> {
        self.ensure_gpu_usable()?;
        let state = self.gpu_paged_kv_state_ref()?;
        state
            .store
            .registry
            .begin_operation(resources)
            .map_err(|error| match error {
                StreamingError::NotFound(message) => GpuError::NotFound(message),
                StreamingError::StaleGeneration => {
                    GpuError::StaleGeneration("paged KV resource generation is stale".to_string())
                }
                other => GpuError::Internal(other.to_string()),
            })
    }
}
