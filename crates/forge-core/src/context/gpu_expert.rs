//! Model-level CUDA external expert streaming methods on [`Context`].
//!
//! These methods attach external CUDA expert resources to the loaded GPU
//! model's routed-expert tensors (`tensor->expert_data`) and use the same
//! shared `native_streaming` lifecycle as the standalone
//! `GpuExpertStreaming` API. Native ggml CUDA `MUL_MAT_ID` consumes the bound
//! external device pointers directly through patch 0010.
//!
//! The additive demand handler methods extend this store with callback-scoped
//! CUDA expert preparation during active decode. They reuse the native
//! scheduler expert-observer boundary and never expose a quiescent-boundary
//! binding as callback-scoped dynamic behavior.

use super::Context;
use crate::gpu::expert::{ContextGpuExpertStreaming, GpuExpertBufferDescriptor};
use crate::gpu::expert_demand::{
    gpu_expert_demand_trampoline, gpu_expert_release_trampoline, GpuExpertDemandHandler,
    GpuExpertObserverState,
};
use crate::gpu::safety::{GpuResourceSafetyObservation, GpuStreamingSafetyObservation};
use crate::gpu::GpuBuffer;
use crate::gpu::{GpuDeviceId, GpuError, GpuRuntime};
use crate::native_streaming::NativeStreamingResourceRef;
use crate::native_streaming::{
    NativeStreamingObservation, NativeStreamingReleaseCompletion, NativeStreamingReleaseOutcome,
    NativeStreamingState,
};
use crate::streaming::StreamingBindOutcome;
use std::cell::RefMut;
use std::os::raw::c_void;
use std::rc::Rc;

fn map_gpu_expert_observer_status(operation: &'static str, rc: i32) -> GpuError {
    use forge_sys::expert as native;
    match rc {
        native::ERR_BUSY => GpuError::Busy(
            "GPU expert demand handler cannot be changed while execution or active windows exist"
                .to_string(),
        ),
        native::ERR_INVALID_ARGUMENT => {
            GpuError::InvalidArgument(format!("{operation}: invalid expert observer request"))
        }
        other => GpuError::Internal(format!("{operation} failed with native status {other}")),
    }
}

impl Context {
    fn gpu_expert_store(
        &self,
    ) -> Result<&Rc<std::cell::RefCell<ContextGpuExpertStreaming>>, GpuError> {
        self.gpu_expert_streaming.as_ref().ok_or_else(|| {
            GpuError::InvalidState(
                "GPU expert streaming is not open for this context; call gpu_expert_streaming_open first"
                    .to_string(),
            )
        })
    }

    fn gpu_expert_store_mut(&self) -> Result<RefMut<'_, ContextGpuExpertStreaming>, GpuError> {
        self.ensure_gpu_usable()?;
        let cell = self.gpu_expert_store()?;
        cell.try_borrow_mut().map_err(|_| {
            GpuError::Busy(
                "GPU expert store is already borrowed by a callback or active operation"
                    .to_string(),
            )
        })
    }

    /// Bounded safety observation for the context-attached GPU expert store.
    /// Read-only and available after quarantine.
    pub fn gpu_expert_safety_observation(&self) -> Result<GpuStreamingSafetyObservation, GpuError> {
        let cell = self.gpu_expert_store()?;
        let state = cell
            .try_borrow()
            .map_err(|_| GpuError::Busy("GPU expert store is currently borrowed".to_string()))?;
        Ok(state.safety_observation())
    }

    /// Safety observation for one context-attached expert resource.
    pub fn gpu_expert_resource_safety(
        &self,
        resource_id: u64,
        generation: u64,
    ) -> Result<GpuResourceSafetyObservation, GpuError> {
        let cell = self.gpu_expert_store()?;
        let state = cell
            .try_borrow()
            .map_err(|_| GpuError::Busy("GPU expert store is currently borrowed".to_string()))?;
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
        self.model
            .acquire_gpu_expert_streaming_owner(self.context_id)?;
        let state = match ContextGpuExpertStreaming::new(runtime, device) {
            Ok(state) => state,
            Err(error) => {
                self.model
                    .release_gpu_expert_streaming_owner(self.context_id);
                return Err(error);
            }
        };
        self.gpu_expert_streaming = Some(Rc::new(std::cell::RefCell::new(state)));
        Ok(())
    }

    /// Install a callback-scoped CUDA demand handler for this GPU model
    /// context. Requires [`Self::gpu_expert_streaming_open`] first; mutually
    /// exclusive with the classic and R11.8 CPU streaming expert observers.
    ///
    /// The handler runs synchronously on the decode thread after actual top-k
    /// selection and before routed CUDA `MUL_MAT_ID`, and after the routed
    /// output (or cancellation). All callback resource mutations require this
    /// context to be the sole active and sole in-flight context; reentrant
    /// handler invocation and returning window id `0` or an already-active
    /// window id are rejected and roll back window resources.
    pub fn set_gpu_expert_demand_handler(
        &mut self,
        handler: Box<dyn GpuExpertDemandHandler>,
    ) -> Result<(), GpuError> {
        self.ensure_gpu_usable()?;
        if self.expert_observer.is_some() || self.streaming_observer.is_some() {
            return Err(GpuError::InvalidState(
                "another expert demand handler is already installed; clear it first".to_string(),
            ));
        }
        let store = self.gpu_expert_store()?.clone();
        // SAFETY: model_raw is live for the context lifetime; pure getter.
        let gpu_layers = unsafe { forge_sys::llama_model_effective_gpu_layers(self.model_raw) };
        if gpu_layers <= 0 {
            return Err(GpuError::Unsupported(
                "GPU expert demand streaming requires a GPU-offloaded model (effective GPU layers > 0)"
                    .to_string(),
            ));
        }
        if let Some(state) = &self.gpu_expert_observer {
            let observer = forge_sys::llama_expert_demand_observer {
                on_demand: Some(gpu_expert_demand_trampoline),
                on_release: Some(gpu_expert_release_trampoline),
                user_data: (&**state as *const GpuExpertObserverState)
                    .cast_mut()
                    .cast::<c_void>(),
                reserved: 0,
            };
            let rc =
                unsafe { forge_sys::llama_context_set_expert_demand_observer(self.raw, &observer) };
            if rc != forge_sys::expert::OK {
                return Err(map_gpu_expert_observer_status(
                    "set_gpu_expert_demand_handler",
                    rc,
                ));
            }
            state.replace_handler(handler);
            return Ok(());
        }
        let state = Box::new(GpuExpertObserverState::new(self.raw, store, handler));
        let observer = forge_sys::llama_expert_demand_observer {
            on_demand: Some(gpu_expert_demand_trampoline),
            on_release: Some(gpu_expert_release_trampoline),
            user_data: (&*state as *const GpuExpertObserverState)
                .cast_mut()
                .cast::<c_void>(),
            reserved: 0,
        };
        let rc =
            unsafe { forge_sys::llama_context_set_expert_demand_observer(self.raw, &observer) };
        if rc != forge_sys::expert::OK {
            return Err(map_gpu_expert_observer_status(
                "set_gpu_expert_demand_handler",
                rc,
            ));
        }
        self.gpu_expert_observer = Some(state);
        Ok(())
    }

    /// Remove the callback-scoped CUDA demand handler safely while idle
    /// (busy/active-window refuses with `Busy`).
    pub fn clear_gpu_expert_demand_handler(&mut self) -> Result<(), GpuError> {
        if self.gpu_expert_observer.is_none() {
            return Ok(());
        }
        let rc = unsafe {
            forge_sys::llama_context_set_expert_demand_observer(self.raw, std::ptr::null())
        };
        if rc != forge_sys::expert::OK {
            return Err(map_gpu_expert_observer_status(
                "clear_gpu_expert_demand_handler",
                rc,
            ));
        }
        self.gpu_expert_observer = None;
        Ok(())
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
        let mut state = self.gpu_expert_store_mut()?;
        state.register_expert_buffer(raw, buffer, descriptor)
    }

    /// Atomically replace the complete bound expert group of `tensor_name`
    /// with the listed registered Expert resources.
    ///
    /// Native model slot/table/binding state is updated by one native group
    /// transaction (`llama_context_stream_bind_expert_group`) and Rust binding
    /// state is committed only after native success. Validation or native
    /// failure leaves both native and Rust binding state unchanged; a failed
    /// post-native Rust commit or native/Rust outcome mismatch fails closed by
    /// quarantining the expert registry.
    pub fn gpu_expert_bind_group(
        &mut self,
        tensor_name: &str,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, GpuError> {
        let raw = self.raw;
        let mut state = self.gpu_expert_store_mut()?;
        state.bind_expert_group(raw, tensor_name, resources, expected_binding_generation)
    }

    /// Atomically unbind an exact group of model-level expert resources.
    ///
    /// Native removal is one native group transaction
    /// (`llama_context_stream_unbind_expert_group`); all listed resources must
    /// be the exact currently bound group members for `tensor_name`. Failure
    /// leaves native and Rust bindings unchanged.
    pub fn gpu_expert_unbind_group(
        &mut self,
        tensor_name: &str,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, GpuError> {
        let raw = self.raw;
        let mut state = self.gpu_expert_store_mut()?;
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
        let mut state = self.gpu_expert_store_mut()?;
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
        let mut state = self.gpu_expert_store_mut()?;
        state.release_expert_buffer_with_completion(raw, resource_id, resource_generation)
    }

    pub fn gpu_expert_release_completion(
        &self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<NativeStreamingReleaseCompletion, GpuError> {
        let cell = self.gpu_expert_store()?;
        let state = cell
            .try_borrow()
            .map_err(|_| GpuError::Busy("GPU expert store is currently borrowed".to_string()))?;
        state.release_completion(resource_id, resource_generation)
    }

    pub fn gpu_expert_resource_observation(
        &self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<NativeStreamingObservation, GpuError> {
        let raw = self.raw;
        let cell = self.gpu_expert_store()?;
        let state = cell
            .try_borrow()
            .map_err(|_| GpuError::Busy("GPU expert store is currently borrowed".to_string()))?;
        state.sync_from_native(raw)?;
        state.observation(resource_id, resource_generation)
    }

    pub fn gpu_expert_resources(&self) -> Result<Vec<NativeStreamingObservation>, GpuError> {
        let raw = self.raw;
        let cell = self.gpu_expert_store()?;
        let state = cell
            .try_borrow()
            .map_err(|_| GpuError::Busy("GPU expert store is currently borrowed".to_string()))?;
        state.sync_from_native(raw)?;
        Ok(state.resources())
    }

    pub fn gpu_expert_state(&self) -> Result<NativeStreamingState, GpuError> {
        let raw = self.raw;
        let cell = self.gpu_expert_store()?;
        let state = cell
            .try_borrow()
            .map_err(|_| GpuError::Busy("GPU expert store is currently borrowed".to_string()))?;
        state.sync_from_native(raw)?;
        Ok(state.state())
    }

    pub fn gpu_expert_bound_ids(&self, tensor_name: &str) -> Result<Vec<u32>, GpuError> {
        let cell = self.gpu_expert_store()?;
        let state = cell
            .try_borrow()
            .map_err(|_| GpuError::Busy("GPU expert store is currently borrowed".to_string()))?;
        state.bound_expert_ids(tensor_name)
    }
}
