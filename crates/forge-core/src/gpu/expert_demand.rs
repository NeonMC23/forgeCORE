//! Callback-scoped CUDA external-expert demand contract (additive).
//!
//! This module extends the R12.3 model-level CUDA external-expert store with a
//! synchronous decode-thread demand callback. It reuses the native expert
//! observer boundary (`ffn_moe_topk-<layer>` before routed `MUL_MAT_ID`,
//! `ffn_moe_out-<layer>` release) and the existing shared native streaming
//! registry. No native patch is required for callback-scoped registration /
//! binding: the native scheduler callback path synchronizes the backend before
//! the callback, and the native expert mutation gate already permits expert
//! mutations inside the callback for the sole active/in-flight context.
//!
//! Upload in this first version is an explicit synchronous H2D helper using
//! temporary pinned host staging and a targeted transfer wait; native execution
//! still consumes the external device pointer directly (`copied_bytes = 0`).

use crate::expert::{ExpertDemandRequest, ExpertReleaseRequest, ExpertWindowOutcome};
use crate::gpu::expert::{
    ContextGpuExpertStreaming, GpuExpertBufferDescriptor, GpuExpertUploadReport,
};
use crate::gpu::{GpuBuffer, GpuDeviceId, GpuError};
use crate::native_streaming::{
    NativeStreamingObservation, NativeStreamingReleaseCompletion, NativeStreamingReleaseOutcome,
    NativeStreamingResourceRef, NativeStreamingState,
};
use crate::streaming::StreamingBindOutcome;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::os::raw::{c_int, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::rc::Rc;

/// Observer contract for callback-scoped CUDA external-expert demand.
///
/// The handler runs synchronously on the decode thread after actual routed
/// top-k selection and before routed `MUL_MAT_ID`, and after the routed output
/// (or cancellation). The callback-scoped handle cannot escape the callback.
pub trait GpuExpertDemandHandler {
    fn on_expert_demand(
        &mut self,
        execution: &mut GpuExpertDemandExecution<'_>,
        request: &ExpertDemandRequest,
    ) -> Result<u64, String>;

    fn on_expert_release(
        &mut self,
        execution: &mut GpuExpertDemandExecution<'_>,
        request: &ExpertReleaseRequest,
    ) -> Result<(), String>;
}

/// Completion report for one provider-owned asynchronous demand upload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuExpertDemandTransferReport {
    pub contract_version: u32,
    pub job_id: crate::gpu::expert_transfer::GpuExpertTransferJobId,
    pub device: GpuDeviceId,
    pub offset: u64,
    pub byte_length: u64,
    pub host_staging_bytes: u64,
    pub wait_ns: u64,
    pub duration_ns: u64,
    pub source_retained: bool,
    pub destination_retained: bool,
    pub retentions_released: bool,
}

/// Pending provider-owned H2D upload for one expert slice.
///
/// The pinned source buffer and provider job are retained until completion is
/// proven. Dropping the handle while pending waits (provider job drop waits);
/// a failed-retained provider job keeps ownership fail-closed.
pub struct GpuExpertPendingUpload {
    pub(crate) source: Option<GpuBuffer>,
    pub(crate) job: Option<crate::gpu::expert_transfer::GpuExpertTransferJob>,
    pub(crate) device: GpuDeviceId,
    pub(crate) offset: u64,
    pub(crate) byte_length: u64,
    pub(crate) host_staging_bytes: u64,
}

impl GpuExpertPendingUpload {
    pub fn device(&self) -> GpuDeviceId {
        self.device
    }

    pub fn offset(&self) -> u64 {
        self.offset
    }

    pub fn byte_length(&self) -> u64 {
        self.byte_length
    }

    pub fn snapshot(&self) -> Option<&crate::gpu::expert_transfer::GpuExpertTransferSnapshot> {
        self.job.as_ref().map(|job| job.snapshot())
    }

    pub fn query(
        &mut self,
    ) -> Result<crate::gpu::expert_transfer::GpuExpertTransferState, GpuError> {
        self.job
            .as_mut()
            .ok_or_else(|| GpuError::InvalidState("pending expert upload has no job".to_string()))?
            .query()
    }

    /// Wait for exact provider completion proof, then release the temporary
    /// pinned source. A failed-retained job returns its terminal error and
    /// remains fail-closed in the provider runtime.
    pub fn wait(mut self) -> Result<GpuExpertDemandTransferReport, GpuError> {
        let snapshot_before = self
            .job
            .as_ref()
            .ok_or_else(|| GpuError::InvalidState("pending expert upload has no job".to_string()))?
            .snapshot()
            .clone();
        let mut job = self.job.take().ok_or_else(|| {
            GpuError::InvalidState("pending expert upload has no job".to_string())
        })?;
        let state = job.wait()?;
        let snapshot = job.snapshot().clone();
        if state != crate::gpu::expert_transfer::GpuExpertTransferState::Completed
            || snapshot.state != crate::gpu::expert_transfer::GpuExpertTransferState::Completed
            || snapshot.contract_version != snapshot_before.contract_version
            || snapshot.job_id != snapshot_before.job_id
            || snapshot.device != self.device
            || snapshot.byte_length != self.byte_length
            || snapshot.destination_offset != self.offset
            || snapshot.completed_bytes != self.byte_length
            || snapshot.failed_bytes != 0
            || snapshot.unknown_bytes != 0
            || snapshot.inflight_bytes != 0
            || snapshot.source_retained
            || snapshot.destination_retained
            || !snapshot.retentions_released
        {
            return Err(GpuError::Internal(format!(
                "provider expert upload completion invariants failed for job {}",
                snapshot.job_id.job_id
            )));
        }
        if let Some(mut source) = self.source.take() {
            source.release()?;
        }
        Ok(GpuExpertDemandTransferReport {
            contract_version: snapshot.contract_version,
            job_id: snapshot.job_id,
            device: self.device,
            offset: self.offset,
            byte_length: self.byte_length,
            host_staging_bytes: self.host_staging_bytes,
            wait_ns: snapshot.wait_ns,
            duration_ns: snapshot.duration_ns,
            source_retained: snapshot.source_retained,
            destination_retained: snapshot.destination_retained,
            retentions_released: snapshot.retentions_released,
        })
    }
}

/// Callback-scoped handle for CUDA expert device resources.
///
/// It borrows the context's model-level GPU expert store only for the callback
/// lifetime. Registration/binding/release mutations use the same native
/// expert callback gate as the R12.3 model-level API and are accepted only
/// while the sole active context is in flight.
pub struct GpuExpertDemandExecution<'a> {
    raw_ctx: *mut forge_sys::llama_context,
    store: &'a mut ContextGpuExpertStreaming,
    created: Vec<(u64, u64)>,
    binding_snapshots: BTreeMap<String, Vec<NativeStreamingResourceRef>>,
    _scope: PhantomData<&'a mut ()>,
}

impl<'a> GpuExpertDemandExecution<'a> {
    fn new(
        raw_ctx: *mut forge_sys::llama_context,
        store: &'a mut ContextGpuExpertStreaming,
    ) -> Self {
        Self {
            raw_ctx,
            store,
            created: Vec::new(),
            binding_snapshots: BTreeMap::new(),
            _scope: PhantomData,
        }
    }

    fn take_created(&mut self) -> Vec<(u64, u64)> {
        std::mem::take(&mut self.created)
    }

    fn take_binding_snapshots(&mut self) -> BTreeMap<String, Vec<NativeStreamingResourceRef>> {
        std::mem::take(&mut self.binding_snapshots)
    }

    fn capture_binding(
        &self,
        tensor_name: &str,
    ) -> Result<Option<Vec<NativeStreamingResourceRef>>, GpuError> {
        if self.binding_snapshots.contains_key(tensor_name) {
            Ok(None)
        } else {
            self.store.bound_refs_for_tensor(tensor_name).map(Some)
        }
    }

    fn commit_binding_snapshot(
        &mut self,
        tensor_name: &str,
        previous: Option<Vec<NativeStreamingResourceRef>>,
    ) {
        if let Some(previous) = previous {
            self.binding_snapshots
                .insert(tensor_name.to_string(), previous);
        }
    }

    fn cleanup_created(&mut self) -> Result<(), GpuError> {
        let mut errors = Vec::new();
        let snapshots = std::mem::take(&mut self.binding_snapshots);
        for (tensor_name, previous) in snapshots.into_iter().rev() {
            if let Err(error) =
                self.store
                    .restore_bound_expert_group(self.raw_ctx, &tensor_name, &previous)
            {
                errors.push(format!(
                    "restore tensor {tensor_name:?} binding group: {error}"
                ));
            }
        }
        let created = self.take_created();
        for (resource_id, generation) in created.into_iter().rev() {
            let observation = match self.store.observation(resource_id, generation) {
                Ok(observation) => Some(observation),
                Err(GpuError::NotFound(_) | GpuError::StaleGeneration(_)) => None,
                Err(error) => {
                    errors.push(format!(
                        "observe created resource {resource_id} generation {generation}: {error}"
                    ));
                    None
                }
            };
            if let Some(observation) = observation {
                if observation.bound {
                    if let Err(error) =
                        self.store
                            .unbind_expert_buffer(self.raw_ctx, resource_id, generation, 0)
                    {
                        errors.push(format!(
                            "unbind created resource {resource_id} generation {generation}: {error}"
                        ));
                    }
                }
            }
            if let Err(error) =
                self.store
                    .release_expert_buffer(self.raw_ctx, resource_id, generation)
            {
                errors.push(format!(
                    "release created resource {resource_id} generation {generation}: {error}"
                ));
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(GpuError::Internal(format!(
                "expert cleanup failed ({} issue(s)): {}",
                errors.len(),
                errors.join("; ")
            )))
        }
    }

    pub fn device(&self) -> GpuDeviceId {
        self.store.device()
    }

    /// Allocate a writable device-local R12.0 buffer on the session's device.
    /// The caller owns the returned handle and keeps budget/lifetime policy;
    /// move a read-only view into [`register_expert_buffer`](Self::register_expert_buffer).
    pub fn allocate_device_buffer(&mut self, byte_len: u64) -> Result<GpuBuffer, GpuError> {
        self.store.allocate_device_buffer(byte_len)
    }

    /// Synchronously upload host bytes into an existing writable device-local
    /// R12.0 buffer at `offset`. This is a callback-scoped H2D operation:
    /// temporary pinned host staging is allocated, one transfer is submitted on
    /// the runtime default stream and only that transfer is waited for (no
    /// global device or backend synchronization). Native execution accounting
    /// remains `copied_bytes = 0`; the returned report accounts for explicit
    /// upload bytes and pinned staging bytes separately.
    pub fn upload_host_bytes(
        &mut self,
        target: &GpuBuffer,
        offset: u64,
        bytes: &[u8],
    ) -> Result<GpuExpertUploadReport, GpuError> {
        self.store.upload_host_bytes(target, offset, bytes)
    }

    /// Submit one provider-owned asynchronous H2D expert-transfer job
    /// (`GPU_EXPERT_TRANSFER_CONTRACT_VERSION = 1`) from a temporary pinned
    /// source into a caller-owned device-local target buffer. The returned
    /// pending handle owns the pinned source and provider job; callers must
    /// observe completion proof via [`GpuExpertPendingUpload::wait`] before
    /// registering/binding the target bytes as valid experts. In-flight
    /// cancellation is unsupported by the provider contract and fails closed.
    pub fn submit_provider_expert_upload(
        &mut self,
        target: &GpuBuffer,
        offset: u64,
        bytes: &[u8],
    ) -> Result<GpuExpertPendingUpload, GpuError> {
        self.store
            .begin_provider_expert_upload(self.device(), target, offset, bytes)
    }

    /// Synchronous convenience wrapper around the asynchronous provider job:
    /// submit, wait for exact completion proof, and return the transfer report.
    pub fn upload_host_bytes_provider_job(
        &mut self,
        target: &GpuBuffer,
        offset: u64,
        bytes: &[u8],
    ) -> Result<GpuExpertDemandTransferReport, GpuError> {
        self.submit_provider_expert_upload(target, offset, bytes)?
            .wait()
    }

    /// Register one externally managed CUDA routed-expert slice. The buffer
    /// must be a read-only (or read-write) view over device-local memory on the
    /// session device; validation mirrors R12.3. Resources created here are
    /// tracked for automatic window cleanup on demand failure or release.
    pub fn register_expert_buffer(
        &mut self,
        buffer: GpuBuffer,
        descriptor: GpuExpertBufferDescriptor,
    ) -> Result<NativeStreamingObservation, GpuError> {
        let resource_id = descriptor.resource_id;
        let generation = descriptor.resource_generation;
        let observation = self
            .store
            .register_expert_buffer(self.raw_ctx, buffer, descriptor)?;
        self.created.push((resource_id, generation));
        Ok(observation)
    }

    /// Atomically bind/replace the complete expert group for a tensor.
    pub fn bind_expert_group(
        &mut self,
        tensor_name: &str,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, GpuError> {
        let previous = self.capture_binding(tensor_name)?;
        let outcome = self.store.bind_expert_group(
            self.raw_ctx,
            tensor_name,
            resources,
            expected_binding_generation,
        )?;
        self.commit_binding_snapshot(tensor_name, previous);
        Ok(outcome)
    }

    /// Atomically unbind a group of expert resources for a tensor.
    pub fn unbind_expert_group(
        &mut self,
        tensor_name: &str,
        resources: &[NativeStreamingResourceRef],
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, GpuError> {
        let previous = self.capture_binding(tensor_name)?;
        let outcome = self.store.unbind_expert_group(
            self.raw_ctx,
            tensor_name,
            resources,
            expected_binding_generation,
        )?;
        self.commit_binding_snapshot(tensor_name, previous);
        Ok(outcome)
    }

    /// Unbind one expert resource (looks up its tensor identity).
    pub fn unbind_expert_buffer(
        &mut self,
        resource_id: u64,
        resource_generation: u64,
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, GpuError> {
        let tensor_name = self
            .store
            .observation(resource_id, resource_generation)
            .ok()
            .and_then(|observation| observation.tensor_name);
        let previous = match tensor_name.as_deref() {
            Some(tensor_name) => self.capture_binding(tensor_name)?,
            None => None,
        };
        let outcome = self.store.unbind_expert_buffer(
            self.raw_ctx,
            resource_id,
            resource_generation,
            expected_binding_generation,
        )?;
        if let Some(tensor_name) = tensor_name.as_deref() {
            self.commit_binding_snapshot(tensor_name, previous);
        }
        Ok(outcome)
    }

    /// Release one unbound expert resource. Removes it from automatic window
    /// cleanup on success.
    pub fn release_expert_buffer(
        &mut self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<NativeStreamingReleaseOutcome, GpuError> {
        let outcome =
            self.store
                .release_expert_buffer(self.raw_ctx, resource_id, resource_generation)?;
        self.created
            .retain(|&(id, generation)| id != resource_id || generation != resource_generation);
        Ok(outcome)
    }

    /// Release one unbound expert resource and retain an exact-generation
    /// deferred-release completion handle.
    pub fn release_expert_buffer_with_completion(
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
        let result = self.store.release_expert_buffer_with_completion(
            self.raw_ctx,
            resource_id,
            resource_generation,
        )?;
        self.created
            .retain(|&(id, generation)| id != resource_id || generation != resource_generation);
        Ok(result)
    }

    /// Read-only observation for one resource after synchronizing native
    /// consumption counters into shared observations.
    pub fn resource_observation(
        &self,
        resource_id: u64,
        resource_generation: u64,
    ) -> Result<NativeStreamingObservation, GpuError> {
        self.store.sync_from_native(self.raw_ctx)?;
        self.store.observation(resource_id, resource_generation)
    }

    /// Read-only observations for all live resources in the context store.
    pub fn resources(&self) -> Result<Vec<NativeStreamingObservation>, GpuError> {
        self.store.sync_from_native(self.raw_ctx)?;
        Ok(self.store.resources())
    }

    /// Aggregate registry state after synchronizing native counters.
    pub fn state(&self) -> Result<NativeStreamingState, GpuError> {
        self.store.sync_from_native(self.raw_ctx)?;
        Ok(self.store.state())
    }

    /// Native model-storage fallback and binding coverage observation for
    /// routed experts. Counters include the effects of compute completed before
    /// this call (including inside the release callback).
    pub fn fallback_observation(
        &self,
    ) -> Result<crate::streaming::ExpertFallbackObservation, GpuError> {
        crate::streaming::expert_fallback_observation_impl(self.raw_ctx)
            .map_err(crate::gpu::expert::map_streaming_error)
    }

    /// Bound expert ids for one routed tensor.
    pub fn bound_expert_ids(&self, tensor_name: &str) -> Result<Vec<u32>, GpuError> {
        self.store.bound_expert_ids(tensor_name)
    }
}

pub(crate) struct GpuExpertObserverState {
    pub(crate) ctx: *mut forge_sys::llama_context,
    pub(crate) store: Rc<RefCell<ContextGpuExpertStreaming>>,
    pub(crate) handler: RefCell<Box<dyn GpuExpertDemandHandler>>,
    pub(crate) window_resources: RefCell<BTreeMap<u64, Vec<(u64, u64)>>>,
    pub(crate) window_bindings:
        RefCell<BTreeMap<u64, BTreeMap<String, Vec<NativeStreamingResourceRef>>>>,
    pub(crate) last_error: RefCell<Option<String>>,
}

impl GpuExpertObserverState {
    pub(crate) fn new(
        ctx: *mut forge_sys::llama_context,
        store: Rc<RefCell<ContextGpuExpertStreaming>>,
        handler: Box<dyn GpuExpertDemandHandler>,
    ) -> Self {
        Self {
            ctx,
            store,
            handler: RefCell::new(handler),
            window_resources: RefCell::new(BTreeMap::new()),
            window_bindings: RefCell::new(BTreeMap::new()),
            last_error: RefCell::new(None),
        }
    }

    pub(crate) fn replace_handler(&self, handler: Box<dyn GpuExpertDemandHandler>) {
        *self.handler.borrow_mut() = handler;
    }

    pub(crate) fn take_last_error(&self) -> Option<String> {
        self.last_error.borrow_mut().take()
    }

    fn record_error(&self, message: String) {
        *self.last_error.borrow_mut() = Some(message);
    }
}

unsafe fn copy_expert_ids(pointer: *const c_int, count: c_int) -> Result<Vec<u32>, String> {
    if count < 0 {
        return Err("negative expert id count".to_string());
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    if pointer.is_null() {
        return Err("null expert id array".to_string());
    }
    let values = unsafe { std::slice::from_raw_parts(pointer, count as usize) };
    let mut ids = Vec::with_capacity(values.len());
    for &value in values {
        if value < 0 {
            return Err(format!("negative expert id {value}"));
        }
        ids.push(value as u32);
    }
    Ok(ids)
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(text) = payload.downcast_ref::<String>() {
        text.clone()
    } else if let Some(text) = payload.downcast_ref::<&str>() {
        (*text).to_string()
    } else if let Some(text) = payload.downcast_ref::<std::io::Error>() {
        text.to_string()
    } else {
        "GPU expert demand handler panicked".to_string()
    }
}

pub(crate) unsafe extern "C" fn gpu_expert_demand_trampoline(
    user_data: *mut c_void,
    layer: c_int,
    selected_experts: *const c_int,
    n_selected: c_int,
    n_expert_used: c_int,
    unique_experts: *const c_int,
    n_unique: c_int,
    n_tokens: c_int,
    execution_generation: u64,
    out_window_id: *mut u64,
) -> c_int {
    use forge_sys::expert as native;
    if !out_window_id.is_null() {
        unsafe { *out_window_id = 0 };
    }
    if user_data.is_null() || out_window_id.is_null() || layer < 0 {
        return native::ERR_INVALID_ARGUMENT;
    }
    let selected = match unsafe { copy_expert_ids(selected_experts, n_selected) } {
        Ok(ids) => ids,
        Err(_) => return native::ERR_INVALID_ARGUMENT,
    };
    let unique = match unsafe { copy_expert_ids(unique_experts, n_unique) } {
        Ok(ids) => ids,
        Err(_) => return native::ERR_INVALID_ARGUMENT,
    };
    if n_expert_used < 0 || n_tokens < 0 {
        return native::ERR_INVALID_ARGUMENT;
    }
    let request = ExpertDemandRequest {
        execution_generation,
        layer: layer as u32,
        selected_experts: selected,
        unique_experts: unique,
        n_expert_used: n_expert_used as u32,
        n_tokens: n_tokens as u32,
    };
    let state = unsafe { &*(user_data as *const GpuExpertObserverState) };
    let mut store = match state.store.try_borrow_mut() {
        Ok(store) => store,
        Err(_) => {
            state.record_error("GPU expert demand store is already borrowed".to_string());
            return native::ERR_CALLBACK;
        }
    };
    let mut session = GpuExpertDemandExecution::new(state.ctx, &mut store);
    let result = match state.handler.try_borrow_mut() {
        Ok(mut handler) => catch_unwind(AssertUnwindSafe(|| {
            handler.on_expert_demand(&mut session, &request)
        })),
        Err(_) => Err(Box::new("GPU expert demand handler re-entered".to_string())
            as Box<dyn std::any::Any + Send>),
    };
    match result {
        Ok(Ok(window_id)) => {
            if window_id == 0 {
                let cleanup = session.cleanup_created();
                drop(session);
                let mut message = "GPU expert demand handler returned window id 0".to_string();
                if let Err(error) = cleanup {
                    message = format!("{message}; cleanup failed: {error}");
                }
                state.record_error(message);
                return native::ERR_CALLBACK;
            }
            if state.window_resources.borrow().contains_key(&window_id) {
                let cleanup = session.cleanup_created();
                drop(session);
                let mut message =
                    format!("GPU expert demand handler reused active window id {window_id}");
                if let Err(error) = cleanup {
                    message = format!("{message}; cleanup failed: {error}");
                }
                state.record_error(message);
                return native::ERR_CALLBACK;
            }
            let created = session.take_created();
            let snapshots = session.take_binding_snapshots();
            drop(session);
            state
                .window_resources
                .borrow_mut()
                .insert(window_id, created);
            state
                .window_bindings
                .borrow_mut()
                .insert(window_id, snapshots);
            unsafe { *out_window_id = window_id };
            0
        }
        Ok(Err(message)) => {
            let cleanup = session.cleanup_created();
            drop(session);
            let message = match cleanup {
                Ok(()) => message,
                Err(error) => format!("{message}; cleanup failed: {error}"),
            };
            state.record_error(message);
            native::ERR_CALLBACK
        }
        Err(payload) => {
            let cleanup = session.cleanup_created();
            drop(session);
            let mut message = panic_message(payload);
            if let Err(error) = cleanup {
                message = format!("{message}; cleanup failed: {error}");
            }
            state.record_error(message);
            native::ERR_CALLBACK
        }
    }
}

pub(crate) unsafe extern "C" fn gpu_expert_release_trampoline(
    user_data: *mut c_void,
    layer: c_int,
    window_id: u64,
    outcome: u32,
    execution_generation: u64,
) -> c_int {
    use forge_sys::expert as native;
    if user_data.is_null() || layer < 0 {
        return native::ERR_INVALID_ARGUMENT;
    }
    let outcome = match outcome {
        native::WINDOW_COMPLETED => ExpertWindowOutcome::Completed,
        native::WINDOW_CANCELLED => ExpertWindowOutcome::Cancelled,
        _ => return native::ERR_CALLBACK,
    };
    let request = ExpertReleaseRequest {
        execution_generation,
        layer: layer as u32,
        window_id,
        outcome,
    };
    let state = unsafe { &*(user_data as *const GpuExpertObserverState) };
    let mut store = match state.store.try_borrow_mut() {
        Ok(store) => store,
        Err(_) => {
            // Keep window ownership metadata intact so a later cleanup can
            // still retire it rather than silently dropping the tracking.
            state.record_error("GPU expert demand store is already borrowed".to_string());
            return native::ERR_CALLBACK;
        }
    };
    let window_resources = state
        .window_resources
        .borrow_mut()
        .remove(&window_id)
        .unwrap_or_default();
    let window_bindings = state
        .window_bindings
        .borrow_mut()
        .remove(&window_id)
        .unwrap_or_default();
    let mut session = GpuExpertDemandExecution::new(state.ctx, &mut store);
    session.created.extend(window_resources);
    session.binding_snapshots.extend(window_bindings);
    let result = match state.handler.try_borrow_mut() {
        Ok(mut handler) => catch_unwind(AssertUnwindSafe(|| {
            handler.on_expert_release(&mut session, &request)
        })),
        Err(_) => Err(Box::new("GPU expert demand handler re-entered".to_string())
            as Box<dyn std::any::Any + Send>),
    };
    // Always restore pre-window tensor bindings and retire resources created
    // during the window (including release callback errors/panics) and
    // anything newly created during release.
    let cleanup = session.cleanup_created();
    drop(session);
    match result {
        Ok(Ok(())) => match cleanup {
            Ok(()) => 0,
            Err(error) => {
                state.record_error(format!("GPU expert release cleanup failed: {error}"));
                native::ERR_CALLBACK
            }
        },
        Ok(Err(message)) => {
            let message = match cleanup {
                Ok(()) => message,
                Err(error) => format!("{message}; cleanup failed: {error}"),
            };
            state.record_error(message);
            native::ERR_CALLBACK
        }
        Err(payload) => {
            let mut message = panic_message(payload);
            if let Err(error) = cleanup {
                message = format!("{message}; cleanup failed: {error}");
            }
            state.record_error(message);
            native::ERR_CALLBACK
        }
    }
}
