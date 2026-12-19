//! Expert-boundary integration for a [`Context`](super::Context).

use super::Context;
use crate::error::{Error, Result};
use crate::expert::{
    expert_demand_trampoline, expert_release_trampoline, map_expert_status, parse_bind_outcome,
    parse_binding_info, parse_lifecycle_state, ExpertBindOutcome, ExpertBindingInfo,
    ExpertBoundaryEvent, ExpertBoundarySummary, ExpertDemandHandler, ExpertLifecycleState,
    ExpertObserverState, ExpertSlice, ExpertSliceId,
};
use std::ffi::CString;
use std::os::raw::c_void;

impl Context {
    /// Install or replace the upper-layer pre-layer expert demand handler.
    ///
    /// CPU model execution only: this revision's static host-slab placement
    /// and boundary contract reject device-offloaded models explicitly.
    pub fn set_expert_demand_handler(
        &mut self,
        handler: Box<dyn ExpertDemandHandler>,
    ) -> Result<()> {
        if self.streaming_observer.is_some() {
            return Err(Error::context(
                "a streaming expert handler is already installed; clear it first",
            ));
        }
        if self.gpu_expert_observer.is_some() {
            return Err(Error::context(
                "a GPU expert demand handler is already installed; clear it first",
            ));
        }
        // SAFETY: model_raw is live for the context lifetime; pure getter.
        let gpu_layers = unsafe { forge_sys::llama_model_effective_gpu_layers(self.model_raw) };
        if gpu_layers > 0 {
            return Err(Error::unsupported(
                "expert demand boundary currently requires CPU model execution",
            ));
        }
        if let Some(state) = &self.expert_observer {
            state.replace_handler(handler);
            return Ok(());
        }
        let state = Box::new(ExpertObserverState::new(handler));
        let observer = forge_sys::llama_expert_demand_observer {
            on_demand: Some(expert_demand_trampoline),
            on_release: Some(expert_release_trampoline),
            user_data: (&*state as *const ExpertObserverState)
                .cast_mut()
                .cast::<c_void>(),
            reserved: 0,
        };
        // SAFETY: self.raw is live; observer and user_data stay valid because
        // the state Box is retained in the Context before any decode runs.
        let rc =
            unsafe { forge_sys::llama_context_set_expert_demand_observer(self.raw, &observer) };
        if rc != forge_sys::expert::OK {
            return Err(map_expert_status("set expert demand observer", rc));
        }
        self.expert_observer = Some(state);
        Ok(())
    }

    /// Remove the expert demand handler, if any.
    pub fn clear_expert_demand_handler(&mut self) -> Result<()> {
        if self.expert_observer.is_none() {
            return Ok(());
        }
        // SAFETY: self.raw is live; NULL clears the observer. Native cancels
        // active windows (if any) through the still-alive Rust state first.
        let rc = unsafe {
            forge_sys::llama_context_set_expert_demand_observer(self.raw, std::ptr::null())
        };
        if rc != forge_sys::expert::OK {
            return Err(map_expert_status("clear expert demand observer", rc));
        }
        self.expert_observer = None;
        Ok(())
    }

    /// Retained Rust-side boundary events (empty when no handler is installed).
    pub fn expert_boundary_events(&self) -> Vec<ExpertBoundaryEvent> {
        self.expert_observer
            .as_ref()
            .map(|state| state.events())
            .unwrap_or_default()
    }

    /// Take retained Rust-side boundary events.
    pub fn take_expert_boundary_events(&self) -> Vec<ExpertBoundaryEvent> {
        self.expert_observer
            .as_ref()
            .map(|state| state.take_events())
            .unwrap_or_default()
    }

    /// Clear retained Rust-side boundary events.
    pub fn clear_expert_boundary_events(&self) {
        if let Some(state) = &self.expert_observer {
            state.clear_events();
        }
    }

    /// Summary of Rust-side boundary events, if a handler is installed.
    pub fn expert_boundary_summary(&self) -> Option<ExpertBoundarySummary> {
        self.expert_observer.as_ref().map(|state| state.summary())
    }

    /// Native context-level expert lifecycle counters and state.
    pub fn expert_lifecycle_state(&self) -> Result<ExpertLifecycleState> {
        let mut raw = forge_sys::llama_context_expert_lifecycle_state::default();
        // SAFETY: self.raw is live; raw is writable.
        let rc = unsafe { forge_sys::llama_context_expert_lifecycle_state(self.raw, &mut raw) };
        if rc != forge_sys::expert::OK {
            return Err(map_expert_status("expert lifecycle state", rc));
        }
        Ok(parse_lifecycle_state(&raw))
    }

    /// Atomically validate and bind routed expert slices into model-owned
    /// aligned host slabs. Requires CPU model execution and a quiescent model
    /// (or an active demand callback for this context).
    pub fn bind_expert_slices(
        &self,
        expected_generation: u64,
        slices: &[ExpertSlice<'_>],
    ) -> Result<ExpertBindOutcome> {
        if slices.is_empty() {
            return Err(Error::invalid(
                "bind_expert_slices requires at least one slice",
            ));
        }
        let mut names = Vec::with_capacity(slices.len());
        for slice in slices {
            names.push(
                CString::new(slice.tensor_name)
                    .map_err(|_| Error::invalid("expert tensor name contains an interior NUL"))?,
            );
        }
        let mut raw_bindings = Vec::with_capacity(slices.len());
        for (slice, name) in slices.iter().zip(names.iter()) {
            let expert = i32::try_from(slice.expert)
                .map_err(|_| Error::invalid("expert index exceeds i32::MAX"))?;
            raw_bindings.push(forge_sys::llama_expert_slice_binding {
                tensor_name: name.as_ptr(),
                expert,
                reserved: 0,
                data: slice.data.as_ptr().cast::<c_void>(),
                size: slice.data.len(),
            });
        }
        let mut raw_out = forge_sys::llama_expert_bind_result::default();
        // SAFETY: raw pointers reference live CStrings/slices for this call;
        // native validates every slice before changing state and copies bytes.
        let rc = unsafe {
            forge_sys::llama_context_bind_expert_slices(
                self.raw,
                raw_bindings.as_ptr(),
                raw_bindings.len(),
                expected_generation,
                &mut raw_out,
            )
        };
        if rc != forge_sys::expert::OK {
            return Err(map_expert_status("bind expert slices", rc));
        }
        Ok(parse_bind_outcome(&raw_out))
    }

    /// Atomically unbind selected expert slices.
    pub fn unbind_expert_slices(
        &self,
        expected_generation: u64,
        refs: &[ExpertSliceId],
    ) -> Result<ExpertBindOutcome> {
        if refs.is_empty() {
            return Err(Error::invalid(
                "unbind_expert_slices requires at least one slice",
            ));
        }
        let mut names = Vec::with_capacity(refs.len());
        for reference in refs {
            names.push(
                CString::new(reference.tensor_name.as_str())
                    .map_err(|_| Error::invalid("expert tensor name contains an interior NUL"))?,
            );
        }
        let mut raw_refs = Vec::with_capacity(refs.len());
        for (reference, name) in refs.iter().zip(names.iter()) {
            let expert = i32::try_from(reference.expert)
                .map_err(|_| Error::invalid("expert index exceeds i32::MAX"))?;
            raw_refs.push(forge_sys::llama_expert_slice_ref {
                tensor_name: name.as_ptr(),
                expert,
                reserved: 0,
            });
        }
        let mut raw_out = forge_sys::llama_expert_bind_result::default();
        // SAFETY: raw pointers reference live CStrings for this call; native
        // validates all refs before removing any binding.
        let rc = unsafe {
            forge_sys::llama_context_unbind_expert_slices(
                self.raw,
                raw_refs.as_ptr(),
                raw_refs.len(),
                expected_generation,
                &mut raw_out,
            )
        };
        if rc != forge_sys::expert::OK {
            return Err(map_expert_status("unbind expert slices", rc));
        }
        Ok(parse_bind_outcome(&raw_out))
    }

    /// Atomically unbind all expert slices.
    pub fn unbind_all_experts(&self, expected_generation: u64) -> Result<ExpertBindOutcome> {
        let mut raw_out = forge_sys::llama_expert_bind_result::default();
        // SAFETY: self.raw is live; native requires quiescence and validates
        // the expected generation before changing any state.
        let rc = unsafe {
            forge_sys::llama_context_unbind_all_experts(self.raw, expected_generation, &mut raw_out)
        };
        if rc != forge_sys::expert::OK {
            return Err(map_expert_status("unbind all experts", rc));
        }
        Ok(parse_bind_outcome(&raw_out))
    }

    /// Current bound expert slices with effective placement and observed
    /// consumption counters.
    pub fn expert_bindings(&self) -> Result<Vec<ExpertBindingInfo>> {
        // SAFETY: model_out is live for this context; pure count query.
        let count = unsafe { forge_sys::llama_model_expert_binding_count(self.model_raw) };
        if count < 0 {
            return Err(map_expert_status("expert binding count", count));
        }
        let mut bindings = Vec::with_capacity(count as usize);
        for index in 0..count {
            let mut raw = forge_sys::llama_expert_binding_info::default();
            // SAFETY: index in range and raw writable.
            let rc = unsafe {
                forge_sys::llama_model_expert_binding_info(self.model_raw, index, &mut raw)
            };
            if rc != forge_sys::expert::OK {
                return Err(map_expert_status("expert binding info", rc));
            }
            bindings.push(parse_binding_info(&raw));
        }
        Ok(bindings)
    }
}
