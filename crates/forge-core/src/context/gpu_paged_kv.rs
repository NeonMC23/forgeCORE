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
    GpuPagedKvCowReport, GpuPagedKvLayout, GpuPagedKvMirrorCoherence,
    GpuPagedKvMirrorIntegrityObservation, GpuPagedKvScratchObservation,
    GpuPagedKvSequenceObservation, GpuPagedKvState, PagedKvStore,
};
use crate::gpu::safety::{GpuResourceSafetyObservation, GpuStreamingSafetyObservation};
use crate::gpu::{GpuBuffer, GpuDeviceId, GpuError, GpuRuntime, GpuStream, RuntimeInner};
use crate::memory::PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION;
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

fn map_paged_status(operation: &str, status: i32) -> GpuError {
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

fn record_mirror_issue(observation: &mut GpuPagedKvMirrorIntegrityObservation, detail: String) {
    if observation.detail.is_none() {
        observation.detail = Some(detail);
    }
    observation.coherence = GpuPagedKvMirrorCoherence::Inconsistent;
}

fn record_mirror_count_mismatches(observation: &mut GpuPagedKvMirrorIntegrityObservation) {
    let native_registered_blocks = observation.native_registered_blocks;
    let mirrored_registered_blocks = observation.mirrored_registered_blocks;
    if native_registered_blocks != mirrored_registered_blocks {
        record_mirror_issue(
            observation,
            format!(
                "native registered blocks {} != mirrored {}",
                native_registered_blocks, mirrored_registered_blocks
            ),
        );
    }
    let native_active_sequences = observation.native_active_sequences;
    let mirrored_sequences = observation.mirrored_sequences;
    if native_active_sequences != mirrored_sequences {
        record_mirror_issue(
            observation,
            format!(
                "native active sequences {} != mirrored {}",
                native_active_sequences, mirrored_sequences
            ),
        );
    }
}

fn map_native_streaming_error(error: StreamingError) -> GpuError {
    match error {
        StreamingError::Busy => GpuError::Busy("native streaming resources busy".to_string()),
        StreamingError::Unsupported(message) => GpuError::Unsupported(message),
        other => GpuError::Internal(other.to_string()),
    }
}

impl ContextGpuPagedKv {
    fn query_native_state(
        raw_ctx: *mut forge_sys::llama_context,
    ) -> Result<forge_sys::llama_paged_kv_state, GpuError> {
        if raw_ctx.is_null() {
            return Err(GpuError::InvalidArgument("null llama context".to_string()));
        }
        let mut raw = forge_sys::llama_paged_kv_state::default();
        // SAFETY: raw_ctx is live; out is writable.
        let status = unsafe { forge_sys::llama_context_paged_kv_state(raw_ctx, &mut raw) };
        if status != forge_sys::paged_kv_status::OK {
            return Err(map_paged_status("state", status));
        }
        Ok(raw)
    }

    fn native_sequence_info(
        raw_ctx: *mut forge_sys::llama_context,
        sequence: SeqId,
    ) -> Result<(forge_sys::llama_paged_kv_sequence_info, i32), GpuError> {
        if raw_ctx.is_null() {
            return Err(GpuError::InvalidArgument("null llama context".to_string()));
        }
        let seq_id = i32::try_from(sequence)
            .map_err(|_| GpuError::InvalidArgument("paged KV sequence exceeds i32".to_string()))?;
        let mut raw = forge_sys::llama_paged_kv_sequence_info::default();
        // SAFETY: raw_ctx is live; out is writable; native validates seq_id.
        let status =
            unsafe { forge_sys::llama_context_paged_kv_sequence_info(raw_ctx, seq_id, &mut raw) };
        Ok((raw, status))
    }

    fn validate_native_counts(
        &self,
        raw_ctx: *mut forge_sys::llama_context,
        operation: &str,
    ) -> Result<forge_sys::llama_paged_kv_state, GpuError> {
        let raw = Self::query_native_state(raw_ctx)?;
        let mirrored_blocks = self.store.blocks_count() as u32;
        let mirrored_sequences = self.store.sequences_count() as u32;
        if raw.registered_blocks != mirrored_blocks {
            return Err(GpuError::InvalidState(format!(
                "paged KV mirror integrity violation during {operation}: native registered blocks {} != mirrored {}",
                raw.registered_blocks, mirrored_blocks
            )));
        }
        if raw.active_sequences != mirrored_sequences {
            return Err(GpuError::InvalidState(format!(
                "paged KV mirror integrity violation during {operation}: native active sequences {} != mirrored {}",
                raw.active_sequences, mirrored_sequences
            )));
        }
        Ok(raw)
    }

    fn validate_sequence_info_coherence(
        &self,
        sequence: SeqId,
        mirror: &GpuPagedKvSequenceObservation,
        raw: &forge_sys::llama_paged_kv_sequence_info,
        operation: &str,
    ) -> Result<(), GpuError> {
        if raw.generation != mirror.generation {
            return Err(GpuError::InvalidState(format!(
                "paged KV mirror integrity violation during {operation}: sequence {sequence} native generation {} != mirrored {}",
                raw.generation, mirror.generation
            )));
        }
        if raw.n_blocks != mirror.n_blocks {
            return Err(GpuError::InvalidState(format!(
                "paged KV mirror integrity violation during {operation}: sequence {sequence} native block count {} != mirrored {}",
                raw.n_blocks, mirror.n_blocks
            )));
        }
        let expected_capacity = (mirror.block_ids.len() as u64)
            .checked_mul(self.store.layout.block_tokens as u64)
            .unwrap_or(u64::MAX);
        if raw.capacity_tokens as u64 != expected_capacity {
            return Err(GpuError::InvalidState(format!(
                "paged KV mirror integrity violation during {operation}: sequence {sequence} native capacity {} != mirrored {}",
                raw.capacity_tokens, expected_capacity
            )));
        }
        if raw.committed_tokens as u64 > expected_capacity {
            return Err(GpuError::InvalidState(format!(
                "paged KV mirror integrity violation during {operation}: sequence {sequence} native committed tokens {} exceed capacity {}",
                raw.committed_tokens, expected_capacity
            )));
        }
        if mirror.committed_tokens > raw.committed_tokens {
            return Err(GpuError::InvalidState(format!(
                "paged KV mirror integrity violation during {operation}: sequence {sequence} mirrored committed tokens {} exceed native {}",
                mirror.committed_tokens, raw.committed_tokens
            )));
        }
        Ok(())
    }

    fn validate_sequence_mirror(
        &self,
        raw_ctx: *mut forge_sys::llama_context,
        sequence: SeqId,
        operation: &str,
    ) -> Result<
        (
            GpuPagedKvSequenceObservation,
            forge_sys::llama_paged_kv_sequence_info,
        ),
        GpuError,
    > {
        let mirror = self.store.sequence_observation(sequence).ok();
        let (raw, status) = Self::native_sequence_info(raw_ctx, sequence)?;
        match (status, mirror) {
            (forge_sys::paged_kv_status::OK, Some(mirror)) => {
                self.validate_sequence_info_coherence(sequence, &mirror, &raw, operation)?;
                Ok((mirror, raw))
            }
            (forge_sys::paged_kv_status::OK, None) => Err(GpuError::InvalidState(format!(
                "paged KV mirror integrity violation during {operation}: native sequence {sequence} is not mirrored"
            ))),
            (forge_sys::paged_kv_status::MISSING_BLOCK, Some(_)) => {
                Err(GpuError::InvalidState(format!(
                    "paged KV mirror integrity violation during {operation}: mirrored sequence {sequence} is missing natively"
                )))
            }
            (forge_sys::paged_kv_status::MISSING_BLOCK, None) => Err(GpuError::NotFound(
                format!("paged KV sequence {sequence} is not mapped"),
            )),
            (other, _) => Err(map_paged_status(operation, other)),
        }
    }

    fn mirror_integrity(
        &self,
        raw_ctx: *mut forge_sys::llama_context,
    ) -> Result<GpuPagedKvMirrorIntegrityObservation, GpuError> {
        let raw = Self::query_native_state(raw_ctx)?;
        let mut observation = GpuPagedKvMirrorIntegrityObservation {
            contract_version: PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION,
            coherence: GpuPagedKvMirrorCoherence::Coherent,
            native_registered_blocks: raw.registered_blocks,
            mirrored_registered_blocks: self.store.blocks_count() as u32,
            native_active_sequences: raw.active_sequences,
            mirrored_sequences: self.store.sequences_count() as u32,
            checked_sequences: 0,
            native_committed_tokens: 0,
            mirrored_committed_tokens: 0,
            committed_lag_sequences: 0,
            native_block_references: 0,
            mirrored_block_references: 0,
            detail: None,
        };
        record_mirror_count_mismatches(&mut observation);
        let mirror_blocks = self.store.block_observations()?;
        let resources = crate::streaming::streaming_resources_impl(
            raw_ctx,
            Some(StreamingResourceKind::PagedKv),
        )
        .map_err(map_native_streaming_error)?;
        for block in &mirror_blocks {
            observation.mirrored_block_references = observation
                .mirrored_block_references
                .saturating_add(block.sequence_refs as u64);
        }
        if resources.len() != mirror_blocks.len() {
            record_mirror_issue(
                &mut observation,
                format!(
                    "native paged-KV resource count {} != mirrored block count {}",
                    resources.len(),
                    mirror_blocks.len()
                ),
            );
        }
        for resource in &resources {
            observation.native_block_references = observation
                .native_block_references
                .saturating_add(resource.ref_count as u64);
            let Some(block) = mirror_blocks
                .iter()
                .find(|block| block.block_id == resource.resource_id)
            else {
                record_mirror_issue(
                    &mut observation,
                    format!(
                        "native paged-KV block {} generation {} is not mirrored",
                        resource.resource_id, resource.resource_generation
                    ),
                );
                continue;
            };
            if resource.resource_generation != block.block_generation {
                record_mirror_issue(
                    &mut observation,
                    format!(
                        "paged-KV block {} native generation {} != mirrored {}",
                        resource.resource_id, resource.resource_generation, block.block_generation
                    ),
                );
            }
            if resource.ref_count != block.sequence_refs {
                record_mirror_issue(
                    &mut observation,
                    format!(
                        "paged-KV block {} native sequence refs {} != mirrored {}",
                        resource.resource_id, resource.ref_count, block.sequence_refs
                    ),
                );
            }
            if resource.bound != (block.sequence_refs > 0) {
                record_mirror_issue(
                    &mut observation,
                    format!(
                        "paged-KV block {} native bound={} disagrees with mirrored sequence refs {}",
                        resource.resource_id, resource.bound, block.sequence_refs
                    ),
                );
            }
            if resource.immutable != block.observation.immutable {
                record_mirror_issue(
                    &mut observation,
                    format!(
                        "paged-KV block {} native immutable={} != mirrored {}",
                        resource.resource_id, resource.immutable, block.observation.immutable
                    ),
                );
            }
            if resource.byte_size != block.k_bytes.saturating_add(block.v_bytes) {
                record_mirror_issue(
                    &mut observation,
                    format!(
                        "paged-KV block {} native byte size {} != mirrored {}",
                        resource.resource_id,
                        resource.byte_size,
                        block.k_bytes.saturating_add(block.v_bytes)
                    ),
                );
            }
        }
        let block_tokens = self.store.layout.block_tokens as u64;
        for mirror in self.store.sequence_observations() {
            let (raw_seq, status) = Self::native_sequence_info(raw_ctx, mirror.sequence)?;
            if status != forge_sys::paged_kv_status::OK {
                record_mirror_issue(
                    &mut observation,
                    format!(
                        "mirrored sequence {} is unavailable natively (status {status})",
                        mirror.sequence
                    ),
                );
                continue;
            }
            observation.checked_sequences = observation.checked_sequences.saturating_add(1);
            if raw_seq.generation != mirror.generation {
                record_mirror_issue(
                    &mut observation,
                    format!(
                        "sequence {} native generation {} != mirrored {}",
                        mirror.sequence, raw_seq.generation, mirror.generation
                    ),
                );
            }
            if raw_seq.n_blocks != mirror.n_blocks {
                record_mirror_issue(
                    &mut observation,
                    format!(
                        "sequence {} native block count {} != mirrored {}",
                        mirror.sequence, raw_seq.n_blocks, mirror.n_blocks
                    ),
                );
            }
            let expected_capacity = (mirror.block_ids.len() as u64)
                .checked_mul(block_tokens)
                .unwrap_or(u64::MAX);
            if raw_seq.capacity_tokens as u64 != expected_capacity {
                record_mirror_issue(
                    &mut observation,
                    format!(
                        "sequence {} native capacity {} != mirrored {}",
                        mirror.sequence, raw_seq.capacity_tokens, expected_capacity
                    ),
                );
            }
            if raw_seq.committed_tokens as u64 > expected_capacity {
                record_mirror_issue(
                    &mut observation,
                    format!(
                        "sequence {} native committed tokens {} exceed capacity {}",
                        mirror.sequence, raw_seq.committed_tokens, expected_capacity
                    ),
                );
            }
            if mirror.committed_tokens > raw_seq.committed_tokens {
                record_mirror_issue(
                    &mut observation,
                    format!(
                        "sequence {} mirrored committed tokens {} exceed native {}",
                        mirror.sequence, mirror.committed_tokens, raw_seq.committed_tokens
                    ),
                );
            } else if mirror.committed_tokens < raw_seq.committed_tokens {
                observation.committed_lag_sequences =
                    observation.committed_lag_sequences.saturating_add(1);
            }
            observation.native_committed_tokens = observation
                .native_committed_tokens
                .saturating_add(raw_seq.committed_tokens as u64);
            observation.mirrored_committed_tokens = observation
                .mirrored_committed_tokens
                .saturating_add(mirror.committed_tokens as u64);
        }
        Ok(observation)
    }

    fn ensure_mirror_coherent(
        &self,
        raw_ctx: *mut forge_sys::llama_context,
        operation: &str,
    ) -> Result<GpuPagedKvMirrorIntegrityObservation, GpuError> {
        let observation = self.mirror_integrity(raw_ctx)?;
        if !observation.is_coherent() {
            return Err(GpuError::InvalidState(format!(
                "paged KV mirror integrity violation during {operation}: {}",
                observation
                    .detail
                    .as_deref()
                    .unwrap_or("native and mirrored state disagree")
            )));
        }
        Ok(observation)
    }

    fn sync_mirror_committed_tokens(
        &mut self,
        raw_ctx: *mut forge_sys::llama_context,
    ) -> Result<GpuPagedKvMirrorIntegrityObservation, GpuError> {
        let _ = self.ensure_mirror_coherent(raw_ctx, "sync_mirror")?;
        let sequences = self.store.sequence_observations();
        let mut updates = Vec::with_capacity(sequences.len());
        for mirror in &sequences {
            let (_, raw) =
                self.validate_sequence_mirror(raw_ctx, mirror.sequence, "sync_mirror")?;
            if raw.committed_tokens != mirror.committed_tokens {
                updates.push((mirror.sequence, raw.committed_tokens));
            }
        }
        for (sequence, committed_tokens) in updates {
            self.store
                .sync_sequence_committed_tokens(sequence, committed_tokens)?;
        }
        self.mirror_integrity(raw_ctx)
    }

    fn new(
        runtime: &GpuRuntime,
        device: GpuDeviceId,
        layout: GpuPagedKvLayout,
    ) -> Result<Self, GpuError> {
        if runtime.is_shutdown() {
            return Err(GpuError::Shutdown);
        }
        let _ = resolve_cuda_paged_kv_procs(runtime, device)?;
        let store = PagedKvStore::new(layout, runtime)?;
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
        let _ = self.ensure_mirror_coherent(raw_ctx, "register_block")?;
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
        let _ = self.ensure_mirror_coherent(raw_ctx, "bind_sequence")?;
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
        let _ = self.ensure_mirror_coherent(raw_ctx, "unbind_sequence")?;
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
        let _ = self.ensure_mirror_coherent(raw_ctx, "release_block")?;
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
        let _ = self.ensure_mirror_coherent(raw_ctx, "release_block_with_completion")?;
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
        raw_ctx: *mut forge_sys::llama_context,
        source_resource_id: u64,
        source_resource_generation: u64,
        destination_resource_id: u64,
        destination_resource_generation: u64,
        stream: &GpuStream,
    ) -> Result<GpuPagedKvCopyOperation, GpuError> {
        let _ = self.ensure_mirror_coherent(raw_ctx, "copy_block")?;
        let (source, destination) = self.store.validate_copy_blocks(
            source_resource_id,
            source_resource_generation,
            destination_resource_id,
            destination_resource_generation,
        )?;
        let runtime = self.runtime_handle()?;
        submit_paged_kv_block_copy(&self.store, &runtime, &source, &destination, stream, None)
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
        let _ = self.ensure_mirror_coherent(raw_ctx, "fork_sequence")?;
        let source_id = i32::try_from(source_sequence)
            .map_err(|_| GpuError::InvalidArgument("paged KV sequence exceeds i32".to_string()))?;
        let destination_id = i32::try_from(destination_sequence)
            .map_err(|_| GpuError::InvalidArgument("paged KV sequence exceeds i32".to_string()))?;
        // Decode advances native committed positions without touching the Rust
        // mirror, so read and validate the exact native source facts before
        // prevalidation.
        let (_mirror, source_info) =
            self.validate_sequence_mirror(raw_ctx, source_sequence, "fork_sequence")?;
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
        let _ = self.ensure_mirror_coherent(raw_ctx, "cow_prepare_write")?;
        let runtime = self.runtime_handle()?;
        let seq_id = i32::try_from(sequence)
            .map_err(|_| GpuError::InvalidArgument("paged KV sequence exceeds i32".to_string()))?;
        // Decode advances native committed positions without touching the
        // Rust mirror; validate coherence and synchronize the exact committed
        // token count before planning/committing COW.
        let (_mirror, raw) =
            self.validate_sequence_mirror(raw_ctx, sequence, "cow_prepare_write")?;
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

    fn shared_blocks(
        &self,
        raw_ctx: *mut forge_sys::llama_context,
    ) -> Result<Vec<GpuPagedKvBlockObservation>, GpuError> {
        let _ = self.ensure_mirror_coherent(raw_ctx, "shared_blocks")?;
        self.store.shared_block_observations()
    }

    fn sync_from_native(&self, raw_ctx: *mut forge_sys::llama_context) -> Result<(), GpuError> {
        if raw_ctx.is_null() {
            return Err(GpuError::InvalidArgument("null llama context".to_string()));
        }
        let _ = self.ensure_mirror_coherent(raw_ctx, "observe_state")?;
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
            registered_blocks: raw.registered_blocks,
            mapped_blocks,
            active_sequences: raw.active_sequences,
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
        let _ = self.validate_native_counts(raw_ctx, "sequence_observation")?;
        let (mirror, raw) =
            self.validate_sequence_mirror(raw_ctx, sequence, "sequence_observation")?;
        debug_assert_eq!(mirror.block_ids.len() as u32, raw.n_blocks);
        Ok(GpuPagedKvSequenceObservation {
            sequence,
            generation: raw.generation,
            committed_tokens: raw.committed_tokens,
            capacity_tokens: raw.capacity_tokens,
            n_blocks: raw.n_blocks,
            block_ids: mirror.block_ids,
        })
    }

    fn sequence_observations(
        &self,
        raw_ctx: *mut forge_sys::llama_context,
    ) -> Result<Vec<GpuPagedKvSequenceObservation>, GpuError> {
        let _ = self.validate_native_counts(raw_ctx, "sequence_observations")?;
        let mut result = Vec::with_capacity(self.store.sequences_count());
        for mirror in self.store.sequence_observations() {
            let (_, raw) =
                self.validate_sequence_mirror(raw_ctx, mirror.sequence, "sequence_observations")?;
            result.push(GpuPagedKvSequenceObservation {
                sequence: mirror.sequence,
                generation: raw.generation,
                committed_tokens: raw.committed_tokens,
                capacity_tokens: raw.capacity_tokens,
                n_blocks: raw.n_blocks,
                block_ids: mirror.block_ids,
            });
        }
        Ok(result)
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
        if self.paged_kv_has_host_blocks() {
            return Err(GpuError::InvalidState(
                "cannot open a model-level GPU paged-KV session while legacy host paged-KV blocks are registered on this context".to_string(),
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
        if native_state.registered_blocks != 0 || native_state.active_sequences != 0 {
            return Err(GpuError::InvalidState(format!(
                "cannot open a model-level GPU paged-KV mirror over existing native paged-KV state ({} blocks, {} sequences); use a fresh context",
                native_state.registered_blocks, native_state.active_sequences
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
    ///
    /// The returned `GpuPagedKvCopyOperation` is caller-owned and intentionally
    /// unassociated with a streaming-session retirement tracker. It retains
    /// its own completion fence, registry operation/read/write leases,
    /// pre-images and backing views; Context teardown only drops the Context's
    /// own store references. Retire/drain it through an owner-thread
    /// `GpuOwnerRetirementQueue` (or wait explicitly) before releasing the
    /// caller-owned base buffers.
    pub fn gpu_paged_kv_copy_block(
        &mut self,
        source_resource_id: u64,
        source_resource_generation: u64,
        destination_resource_id: u64,
        destination_resource_generation: u64,
        stream: &GpuStream,
    ) -> Result<GpuPagedKvCopyOperation, GpuError> {
        let raw = self.raw;
        let state = self.gpu_paged_kv_state_mut()?;
        state.copy_block(
            raw,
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
        state.shared_blocks(self.raw)
    }

    /// Read-only native/mirror mutation-integrity observation for the active
    /// model-level GPU paged-KV session. Returns a structured incoherent
    /// observation when any invariant disagrees; provider mutations fail
    /// closed with [`GpuError::InvalidState`] until coherence is restored.
    pub fn gpu_paged_kv_mirror_integrity(
        &self,
    ) -> Result<GpuPagedKvMirrorIntegrityObservation, GpuError> {
        let state = self.gpu_paged_kv_state_ref()?;
        state.mirror_integrity(self.raw)
    }

    /// Read-only observation of the active session's bounded transactional
    /// scratch pool (D09). Does not submit native work.
    pub fn gpu_paged_kv_scratch_pool_observation(
        &self,
    ) -> Result<GpuPagedKvScratchObservation, GpuError> {
        let state = self.gpu_paged_kv_state_ref()?;
        Ok(state.store.scratch_pool_observation())
    }

    /// Bound how many idle device-local scratch bytes/buffers the active
    /// session may retain for reuse. Excess cached buffers are released
    /// immediately; active transactions keep their leases until proven
    /// completion or rollback.
    pub fn set_gpu_paged_kv_scratch_cache_limit(
        &mut self,
        max_cached_bytes: u64,
        max_cached_buffers: u32,
    ) -> Result<(), GpuError> {
        let state = self.gpu_paged_kv_state_mut()?;
        state
            .store
            .set_scratch_cache_limit(max_cached_bytes, max_cached_buffers as usize);
        Ok(())
    }

    /// Synchronize mirror `committed_tokens` from native sequence facts after
    /// provider-owned decode progress, refusing any native/mirror incoherence.
    pub fn gpu_paged_kv_sync_mirror(
        &mut self,
    ) -> Result<GpuPagedKvMirrorIntegrityObservation, GpuError> {
        let raw = self.raw;
        let state = self.gpu_paged_kv_state_mut()?;
        state.sync_mirror_committed_tokens(raw)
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
        state.sequence_observations(self.raw)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_observation() -> GpuPagedKvMirrorIntegrityObservation {
        GpuPagedKvMirrorIntegrityObservation {
            contract_version: PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION,
            coherence: GpuPagedKvMirrorCoherence::Coherent,
            native_registered_blocks: 0,
            mirrored_registered_blocks: 0,
            native_active_sequences: 0,
            mirrored_sequences: 0,
            checked_sequences: 0,
            native_committed_tokens: 0,
            mirrored_committed_tokens: 0,
            committed_lag_sequences: 0,
            native_block_references: 0,
            mirrored_block_references: 0,
            detail: None,
        }
    }

    #[test]
    fn paged_status_accepts_non_static_operation_labels() {
        let operation = ["dynamic", "operation"].join("_");
        let error = map_paged_status(operation.as_str(), forge_sys::paged_kv_status::BUSY);
        assert!(matches!(error, GpuError::Busy(_)), "{error:?}");
        assert!(error.to_string().contains(&operation), "{error}");
    }

    #[test]
    fn mirror_count_mismatches_record_registered_block_detail() {
        let mut observation = empty_observation();
        observation.native_registered_blocks = 3;
        observation.mirrored_registered_blocks = 2;
        record_mirror_count_mismatches(&mut observation);
        assert_eq!(
            observation.coherence,
            GpuPagedKvMirrorCoherence::Inconsistent
        );
        assert_eq!(
            observation.detail.as_deref(),
            Some("native registered blocks 3 != mirrored 2")
        );
    }

    #[test]
    fn mirror_count_mismatches_record_active_sequence_detail() {
        let mut observation = empty_observation();
        observation.native_active_sequences = 4;
        observation.mirrored_sequences = 1;
        record_mirror_count_mismatches(&mut observation);
        assert_eq!(
            observation.coherence,
            GpuPagedKvMirrorCoherence::Inconsistent
        );
        assert_eq!(
            observation.detail.as_deref(),
            Some("native active sequences 4 != mirrored 1")
        );
    }

    #[test]
    fn mirror_count_matches_leave_observation_coherent() {
        let mut observation = empty_observation();
        observation.native_registered_blocks = 2;
        observation.mirrored_registered_blocks = 2;
        observation.native_active_sequences = 1;
        observation.mirrored_sequences = 1;
        record_mirror_count_mismatches(&mut observation);
        assert_eq!(observation.coherence, GpuPagedKvMirrorCoherence::Coherent);
        assert!(observation.detail.is_none());
    }
}
