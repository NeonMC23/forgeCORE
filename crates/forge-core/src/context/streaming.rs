//! Unified streaming execution resource API and callback-scoped expert handler.

use super::Context;
use crate::streaming::{
    bind_resource_impl, register_resource_impl, streaming_resource_bytes_impl,
    streaming_resources_impl, streaming_state_impl, unbind_resource_impl, unregister_resource_impl,
    StreamingBindOutcome, StreamingError, StreamingExecutionState, StreamingExpertHandler,
    StreamingHostBuffer, StreamingObserverState, StreamingResourceKind,
    StreamingResourceObservation,
};
use std::cell::RefCell;
use std::os::raw::c_void;
use std::rc::Rc;

/// The R11.8 unified weight-streaming mutation API owns CPU host buffers in
/// the model store. GPU-offloaded model resources are model-scoped native
/// streaming resources owned by `ContextGpuExpertStreaming`; allowing these
/// CPU mutations would bypass that store's bindings/generations and release
/// history.
fn ensure_cpu_weight_streaming_mutation(gpu_capable: bool) -> Result<(), StreamingError> {
    if gpu_capable {
        Err(StreamingError::Unsupported(
            "CPU host weight streaming mutations are unavailable for GPU-offloaded models; use the gpu_expert_* streaming lifecycle APIs"
                .to_string(),
        ))
    } else {
        Ok(())
    }
}

impl Context {
    /// Register an externally managed read-only weight buffer and return its
    /// native observation. The buffer is moved into the shared model store,
    /// remains at a stable 64-byte-aligned address, and is consumed directly
    /// by native CPU kernels after binding (no hidden copy).
    pub fn streaming_register_resource(
        &mut self,
        kind: StreamingResourceKind,
        resource_id: u64,
        generation: u64,
        tensor_name: &str,
        expert: Option<u32>,
        buffer: StreamingHostBuffer,
    ) -> Result<StreamingResourceObservation, StreamingError> {
        ensure_cpu_weight_streaming_mutation(self.model.gpu_capable)?;
        register_resource_impl(
            self.raw,
            &self.model,
            kind,
            resource_id,
            generation,
            tensor_name,
            expert,
            buffer,
        )
    }

    /// Convenience wrapper: register one dense weight tensor host buffer.
    pub fn streaming_register_dense_buffer(
        &mut self,
        resource_id: u64,
        generation: u64,
        tensor_name: &str,
        buffer: StreamingHostBuffer,
    ) -> Result<StreamingResourceObservation, StreamingError> {
        self.streaming_register_resource(
            StreamingResourceKind::Dense,
            resource_id,
            generation,
            tensor_name,
            None,
            buffer,
        )
    }

    /// Convenience wrapper: register one routed expert slice host buffer.
    pub fn streaming_register_expert_buffer(
        &mut self,
        resource_id: u64,
        generation: u64,
        tensor_name: &str,
        expert: u32,
        buffer: StreamingHostBuffer,
    ) -> Result<StreamingResourceObservation, StreamingError> {
        self.streaming_register_resource(
            StreamingResourceKind::Expert,
            resource_id,
            generation,
            tensor_name,
            Some(expert),
            buffer,
        )
    }

    /// Bind a registered weight resource with model-binding generation
    /// validation (`expected_binding_generation == 0` accepts current).
    ///
    /// Dense binding requires a quiescent context/model. Expert binding is
    /// also allowed from the demand callback of the sole in-flight context
    /// (use [`StreamingExecution`](crate::StreamingExecution) inside the
    /// handler instead of borrowing the context).
    pub fn streaming_bind_resource(
        &mut self,
        kind: StreamingResourceKind,
        resource_id: u64,
        resource_generation: u64,
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, StreamingError> {
        ensure_cpu_weight_streaming_mutation(self.model.gpu_capable)?;
        bind_resource_impl(
            self.raw,
            kind,
            resource_id,
            resource_generation,
            expected_binding_generation,
        )
    }

    /// Bind one registered expert resource by id/generation.
    pub fn streaming_bind_expert_resource(
        &mut self,
        resource_id: u64,
        resource_generation: u64,
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, StreamingError> {
        self.streaming_bind_resource(
            StreamingResourceKind::Expert,
            resource_id,
            resource_generation,
            expected_binding_generation,
        )
    }

    /// Bind one registered dense tensor resource by id/generation.
    pub fn streaming_bind_dense_buffer(
        &mut self,
        resource_id: u64,
        resource_generation: u64,
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, StreamingError> {
        self.streaming_bind_resource(
            StreamingResourceKind::Dense,
            resource_id,
            resource_generation,
            expected_binding_generation,
        )
    }

    /// Unbind a currently bound streaming weight resource.
    pub fn streaming_unbind_resource(
        &mut self,
        kind: StreamingResourceKind,
        resource_id: u64,
        resource_generation: u64,
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, StreamingError> {
        ensure_cpu_weight_streaming_mutation(self.model.gpu_capable)?;
        unbind_resource_impl(
            self.raw,
            kind,
            resource_id,
            resource_generation,
            expected_binding_generation,
        )
    }

    /// Unregister an unbound streaming weight resource. The owned host buffer
    /// is dropped only after native accepts the unregister operation.
    pub fn streaming_unregister_resource(
        &mut self,
        kind: StreamingResourceKind,
        resource_id: u64,
        resource_generation: u64,
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, StreamingError> {
        ensure_cpu_weight_streaming_mutation(self.model.gpu_capable)?;
        unregister_resource_impl(
            self.raw,
            &self.model,
            kind,
            resource_id,
            resource_generation,
            expected_binding_generation,
        )
    }

    /// Enumerate unified native streaming resource observations (`None` = all
    /// kinds: expert, dense, paged KV blocks).
    pub fn streaming_resources(
        &self,
        kind: Option<StreamingResourceKind>,
    ) -> Result<Vec<StreamingResourceObservation>, StreamingError> {
        streaming_resources_impl(self.raw, kind)
    }

    /// Query unified execution state, gate/quiescence state, native resource
    /// counts, and consumption/copy totals.
    pub fn streaming_state(&self) -> Result<StreamingExecutionState, StreamingError> {
        streaming_state_impl(self.raw)
    }

    /// Query native model-storage fallback and external binding coverage
    /// counters for routed experts.
    pub fn expert_fallback_observation(
        &self,
    ) -> Result<crate::streaming::ExpertFallbackObservation, StreamingError> {
        crate::streaming::expert_fallback_observation_impl(self.raw)
    }

    /// Copy out bytes currently owned by a safely registered resource (for
    /// inspection or COW preparation). This is a diagnostic copy out of the
    /// safe store, not a native execution copy.
    pub fn streaming_resource_bytes(&self, resource_id: u64) -> Result<Vec<u8>, StreamingError> {
        streaming_resource_bytes_impl(&self.model, resource_id)
    }

    /// Install a dynamic streaming expert handler. The handler receives a
    /// callback-scoped [`StreamingExecution`](crate::StreamingExecution) to
    /// register/bind/unbind external expert buffers without borrowing `Context`.
    pub fn set_streaming_expert_demand_handler(
        &mut self,
        handler: Box<dyn StreamingExpertHandler>,
    ) -> Result<(), StreamingError> {
        if self.expert_observer.is_some() {
            return Err(StreamingError::Conflict(
                "a classic ExpertDemandHandler is already installed; only one native expert observer may be active"
                    .to_string(),
            ));
        }
        if self.gpu_expert_observer.is_some() {
            return Err(StreamingError::Conflict(
                "a GPU expert demand handler is already installed; only one native expert observer may be active"
                    .to_string(),
            ));
        }
        // SAFETY: self.model_raw is live for the context lifetime; pure getter.
        let gpu_layers = unsafe { forge_sys::llama_model_effective_gpu_layers(self.model_raw) };
        if gpu_layers > 0 {
            return Err(StreamingError::Unsupported(
                "streaming expert execution currently supports CPU model placement only"
                    .to_string(),
            ));
        }
        if let Some(state) = &self.streaming_observer {
            if self
                .lifetime_state()
                .map(|lifetime| lifetime.inflight)
                .unwrap_or(false)
            {
                return Err(StreamingError::Busy);
            }
            state.replace_handler(handler);
            return Ok(());
        }
        let state = Box::new(StreamingObserverState {
            ctx: self.raw,
            model: Rc::clone(&self.model),
            handler: RefCell::new(handler),
            window_resources: RefCell::new(std::collections::BTreeMap::new()),
        });
        let observer = forge_sys::llama_expert_demand_observer {
            on_demand: Some(crate::streaming::streaming_expert_demand_trampoline),
            on_release: Some(crate::streaming::streaming_expert_release_trampoline),
            user_data: (&*state as *const StreamingObserverState)
                .cast_mut()
                .cast::<c_void>(),
            reserved: 0,
        };
        // SAFETY: self.raw is live; observer points to state retained below
        // before any decode can run.
        let rc =
            unsafe { forge_sys::llama_context_set_expert_demand_observer(self.raw, &observer) };
        if rc != forge_sys::expert::OK {
            return Err(if rc == forge_sys::expert::ERR_BUSY {
                StreamingError::Busy
            } else {
                StreamingError::Native {
                    operation: "set_streaming_expert_handler",
                    status: rc,
                }
            });
        }
        self.streaming_observer = Some(state);
        Ok(())
    }

    /// Remove the dynamic streaming expert handler and cancel/clean its
    /// native observer state safely while idle.
    pub fn clear_streaming_expert_demand_handler(&mut self) -> Result<(), StreamingError> {
        if self.streaming_observer.is_none() {
            return Ok(());
        }
        // SAFETY: self.raw is live; null clears native observer callbacks.
        let rc = unsafe {
            forge_sys::llama_context_set_expert_demand_observer(self.raw, std::ptr::null())
        };
        if rc != forge_sys::expert::OK {
            return Err(if rc == forge_sys::expert::ERR_BUSY {
                StreamingError::Busy
            } else {
                StreamingError::Native {
                    operation: "clear_streaming_expert_handler",
                    status: rc,
                }
            });
        }
        self.streaming_observer = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_weight_streaming_mutations_are_rejected_for_gpu_models() {
        assert!(ensure_cpu_weight_streaming_mutation(false).is_ok());
        let error = ensure_cpu_weight_streaming_mutation(true)
            .expect_err("GPU-offloaded model must reject CPU weight-streaming mutations");
        assert!(matches!(error, StreamingError::Unsupported(_)), "{error:?}");
        assert!(error.to_string().contains("gpu_expert_"));
    }
}
