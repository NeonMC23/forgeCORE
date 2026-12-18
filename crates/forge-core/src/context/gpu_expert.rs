//! Model-level CUDA external expert streaming methods on [`Context`].
//!
//! These methods attach external CUDA expert resources to the loaded GPU
//! model's routed-expert tensors (`tensor->expert_data`) and use the same
//! shared `native_streaming` lifecycle as the standalone `GpuExpertStreaming`
//! API. Native ggml CUDA `MUL_MAT_ID` consumes the bound external device
//! pointers directly through patch 0010.

use super::Context;
use crate::gpu::expert::{ContextGpuExpertStreaming, GpuExpertBufferDescriptor};
use crate::gpu::safety::{GpuResourceSafetyObservation, GpuStreamingSafetyObservation};
use crate::gpu::GpuBuffer;
use crate::gpu::{GpuDeviceId, GpuError, GpuRuntime};
use crate::native_streaming::NativeStreamingResourceRef;
use crate::native_streaming::{
    NativeStreamingObservation, NativeStreamingReleaseCompletion, NativeStreamingReleaseOutcome,
    NativeStreamingState,
};
use crate::streaming::StreamingBindOutcome;

impl Context {
    /// Bounded safety observation for the context-attached GPU expert store.
    /// Read-only and available after quarantine.
    pub fn gpu_expert_safety_observation(&self) -> Result<GpuStreamingSafetyObservation, GpuError> {
        let state = self.gpu_expert_streaming.as_deref().ok_or_else(|| {
            GpuError::InvalidState("GPU expert streaming is not open".to_string())
        })?;
        Ok(state.safety_observation())
    }

    /// Safety observation for one context-attached expert resource.
    pub fn gpu_expert_resource_safety(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<GpuResourceSafetyObservation, GpuError> {
        let state = self.gpu_expert_streaming.as_deref().ok_or_else(|| {
            GpuError::InvalidState("GPU expert streaming is not open".to_string())
        })?;
        state.resource_safety(resource_id, generation)
    }

    /// Enable R12.3 model-level CUDA external expert streaming for this GPU
    /// model context. The loaded model must have GPU-offloaded layers and the
    /// runtime must expose a mapped CUDA ggml backend with patch 0010 procs.
    pub fn gpu_expert_streaming_open(
        &mut self,
        runtime: &GpuRuntime,
        device: GpuDeviceId,
    ) -> Result<(), GpuError> {
        self.ensure_gpu_usable()?;
        if self.gpu_expert_streaming.is_some() {
            return Err(GpuError::InvalidState(
                "GPU expert streaming is already open for this context".to_string(),
            ));
        }
        // SAFETY: self.model_raw is live for the context lifetime; pure getter.
        let gpu_layers = unsafe { forge_sys::llama_model_effective_gpu_layers(self.model_raw) };
        if gpu_layers <= 0 {
            return Err(GpuError::Unsupported(
                "CUDA expert streaming requires a GPU-offloaded model (effective GPU layers > 0)"
                    .to_string(),
            ));
        }
        let state = ContextGpuExpertStreaming::new(runtime, device)?;
        self.gpu_expert_streaming = Some(Box::new(state));
        Ok(())
    }

    fn gpu_expert_state_mut(&mut self) -> Result<&mut ContextGpuExpertStreaming, GpuError> {
        self.ensure_gpu_usable()?;
        self.gpu_expert_streaming.as_deref_mut().ok_or_else(|| {
            GpuError::InvalidState(
                "GPU expert streaming is not open for this context; call gpu_expert_streaming_open first"
                    .to_string(),
            )
        })
    }

    /// Register one externally managed CUDA routed-expert slice on the loaded
    /// model tensor. The slice pointer is attached to the model's
    /// `expert_data` table on bind and consumed directly by native CUDA
    /// `MUL_MAT_ID`; no host or backend copy is made.
    pub fn gpu_expert_register_buffer(
        &mut self,
        buffer: GpuBuffer,
        descriptor: GpuExpertBufferDescriptor,
    ) -> Result<NativeStreamingObservation, GpuError> {
        let raw = self.raw;
        let state = self.gpu_expert_state_mut()?;
        state.register_expert_buffer(raw, buffer, descriptor)
    }

    /// Atomically replace the complete bound expert group of `tensor_name`
    /// with the listed registered Expert resources. The native model slot
    /// table is updated before return; failures roll back native and Rust
    /// binding state.
    pub fn gpu_expert_bind_group(
        &mut self,
        tensor_name: &str,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, GpuError> {
        let raw = self.raw;
        let state = self.gpu_expert_state_mut()?;
        state.bind_expert_group(raw, tensor_name, resources, expected_binding_generation)
    }

    /// Unbind a group of model-level expert resources atomically.
    pub fn gpu_expert_unbind_group(
        &mut self,
        tensor_name: &str,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, GpuError> {
        let raw = self.raw;
        let state = self.gpu_expert_state_mut()?;
        state.unbind_expert_group(raw, tensor_name, resources, expected_binding_generation)
    }

    /// Release an unbound model-level expert resource. Returns the shared
    /// deferred-release outcome; the GPU payload is dropped when its final
    /// registry retention drops.
    pub fn gpu_expert_release_buffer(
        &mut self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<NativeStreamingReleaseOutcome, GpuError> {
        let raw = self.raw;
        let state = self.gpu_expert_state_mut()?;
        state.release_expert_buffer(raw, resource_id, resource_generation)
    }

    /// Release an unbound model-level expert resource and retain an
    /// exact-generation completion handle.
    pub fn gpu_expert_release_buffer_with_completion(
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
        let raw = self.raw;
        let state = self.gpu_expert_state_mut()?;
        state.release_expert_buffer_with_completion(raw, resource_id, resource_generation)
    }

    pub fn gpu_expert_release_completion(
        &self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<NativeStreamingReleaseCompletion, GpuError> {
        let state = self.gpu_expert_streaming.as_deref().ok_or_else(|| {
            GpuError::InvalidState("GPU expert streaming is not open".to_string())
        })?;
        state.release_completion(resource_id, resource_generation)
    }

    pub fn gpu_expert_resource_observation(
        &self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<NativeStreamingObservation, GpuError> {
        let raw = self.raw;
        let state = self.gpu_expert_streaming.as_deref().ok_or_else(|| {
            GpuError::InvalidState("GPU expert streaming is not open".to_string())
        })?;
        state.sync_from_native(raw)?;
        state.observation(resource_id, resource_generation)
    }

    pub fn gpu_expert_resources(&self) -> Result<Vec<NativeStreamingObservation>, GpuError> {
        let raw = self.raw;
        let state = self.gpu_expert_streaming.as_deref().ok_or_else(|| {
            GpuError::InvalidState("GPU expert streaming is not open".to_string())
        })?;
        state.sync_from_native(raw)?;
        Ok(state.resources())
    }

    pub fn gpu_expert_state(&self) -> Result<NativeStreamingState, GpuError> {
        let raw = self.raw;
        let state = self.gpu_expert_streaming.as_deref().ok_or_else(|| {
            GpuError::InvalidState("GPU expert streaming is not open".to_string())
        })?;
        state.sync_from_native(raw)?;
        Ok(state.state())
    }

    pub fn gpu_expert_bound_ids(&self, tensor_name: &str) -> Result<Vec<u32>, GpuError> {
        self.gpu_expert_streaming
            .as_deref()
            .ok_or_else(|| GpuError::InvalidState("GPU expert streaming is not open".to_string()))?
            .bound_expert_ids(tensor_name)
    }
}
