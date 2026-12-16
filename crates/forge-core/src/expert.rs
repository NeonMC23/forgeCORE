//! Expert-granular MoE inspection, static host-slab binding and pre-layer
//! actual-routing demand boundary.
//!
//! Native routing is observed at the layer boundary after the router's top-k
//! node has completed and before the routed expert weight nodes consume
//! `MUL_MAT_ID`. The callback receives the actual selected expert ids; it does
//! not predict or estimate them. Static binding installs validated expert
//! slices into model-owned aligned host slabs and rejects mismatched
//! shape/type/size/busy/stale-generation requests without partial changes.

use crate::error::Error;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};

/// Native expert-boundary contract version.
pub const EXPERT_CONTRACT_VERSION: u32 = 1;
/// Maximum retained Rust-side boundary events per context.
pub const MAX_EXPERT_BOUNDARY_EVENTS: usize = 8192;

/// Classification of one model tensor from the native MoE placement query.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExpertTensorKind {
    Other,
    Routed,
    Shared,
}

impl ExpertTensorKind {
    fn from_native(value: i32) -> Self {
        match value {
            forge_sys::expert::TENSOR_ROUTED => Self::Routed,
            forge_sys::expert::TENSOR_SHARED => Self::Shared,
            _ => Self::Other,
        }
    }
}

/// Read-only MoE metadata summary for a loaded model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelExpertInfo {
    pub is_moe: bool,
    pub n_expert: u32,
    pub n_expert_used: u32,
    pub n_layer: u32,
    pub routed_tensor_count: u32,
    pub shared_tensor_count: u32,
    pub binding_generation: u64,
    pub observer_contract_version: u32,
}

/// One routed or shared expert tensor and its native layout facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertTensorInfo {
    pub name: String,
    pub layer: Option<u32>,
    pub kind: ExpertTensorKind,
    pub tensor_type: i32,
    pub n_expert: u32,
    pub ne: [u64; 4],
    pub nb: [u64; 4],
    /// Bytes in one expert slice for routed tensors; total tensor bytes for
    /// shared tensors.
    pub slice_bytes: u64,
    pub tensor_bytes: u64,
    pub host_buffer: bool,
    pub repacked: bool,
    pub contiguous: bool,
    /// True only when native validation accepts host-slab binding for this
    /// tensor (routed + host + original layout + CPU model execution).
    pub bindable: bool,
}

/// Effective placement of one expert slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExpertPlacement {
    ModelStorage,
    HostBoundSlab,
}

impl ExpertPlacement {
    fn from_native(value: u32) -> Self {
        match value {
            forge_sys::expert::PLACEMENT_HOST_BOUND_SLAB => Self::HostBoundSlab,
            _ => Self::ModelStorage,
        }
    }
}

/// One expert slice to copy into a model-owned host slab.
#[derive(Debug, Clone, Copy)]
pub struct ExpertSlice<'a> {
    pub tensor_name: &'a str,
    pub expert: u32,
    pub data: &'a [u8],
}

/// Identity of one bound expert slice for explicit release.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertSliceId {
    pub tensor_name: String,
    pub expert: u32,
}

/// Result of one atomic bind/unbind operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertBindOutcome {
    pub binding_generation: u64,
    pub copied_bytes: u64,
    pub released_bytes: u64,
    pub bound_count: u32,
    pub replaced_count: u32,
    pub removed_count: u32,
}

/// Observably bound expert slice and its observed consumption count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertBindingInfo {
    pub tensor_name: String,
    pub layer: u32,
    pub expert: u32,
    pub bytes: u64,
    pub binding_generation: u64,
    /// Number of times a CPU MUL_MAT_ID kernel selected this bound slice.
    pub consume_count: u64,
    pub bound: bool,
    pub effective_placement: ExpertPlacement,
}

/// Actual pre-layer routed-expert demand passed to a handler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertDemandRequest {
    pub execution_generation: u64,
    pub layer: u32,
    /// Raw selected ids, token-major `[n_tokens][n_expert_used]`.
    pub selected_experts: Vec<u32>,
    /// Sorted, deduplicated selected ids for this layer.
    pub unique_experts: Vec<u32>,
    pub n_expert_used: u32,
    pub n_tokens: u32,
}

/// Release outcome for one active demand window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExpertWindowOutcome {
    Completed,
    Cancelled,
}

impl ExpertWindowOutcome {
    fn from_native(value: u32) -> Option<Self> {
        match value {
            forge_sys::expert::WINDOW_COMPLETED => Some(Self::Completed),
            forge_sys::expert::WINDOW_CANCELLED => Some(Self::Cancelled),
            _ => None,
        }
    }
}

/// Release notification for one active demand window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertReleaseRequest {
    pub execution_generation: u64,
    pub layer: u32,
    pub window_id: u64,
    pub outcome: ExpertWindowOutcome,
}

/// Upper layer callback contract for the native pre-layer demand boundary.
///
/// `on_expert_demand` is called after the layer's actual top-k node completed
/// and before MoE expert weights are consumed. Returning `Ok(window_id)` lets
/// compute proceed; returning `Err` aborts the decode cleanly. `on_expert_release`
/// is invoked after the layer's routed output completes, or with `Cancelled`
/// when an aborted execution or context teardown cancels an active window.
pub trait ExpertDemandHandler {
    fn on_expert_demand(
        &mut self,
        request: &ExpertDemandRequest,
    ) -> std::result::Result<u64, String>;
    fn on_expert_release(
        &mut self,
        request: &ExpertReleaseRequest,
    ) -> std::result::Result<(), String>;
}

/// Boundary event kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExpertBoundaryEventKind {
    Demand,
    Release,
}

/// Bounded Rust-side observation of one native boundary event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertBoundaryEvent {
    pub sequence: u64,
    pub execution_generation: u64,
    pub layer: u32,
    pub kind: ExpertBoundaryEventKind,
    pub selected_experts: Vec<u32>,
    pub unique_experts: Vec<u32>,
    pub n_tokens: u32,
    pub window_id: Option<u64>,
    pub outcome: Option<ExpertWindowOutcome>,
    pub success: bool,
    pub error: Option<String>,
}

/// Summary of Rust-side boundary events.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExpertBoundarySummary {
    pub events_seen: u64,
    pub demand_events: u64,
    pub release_events: u64,
    pub failed_events: u64,
    pub dropped_events: u64,
    pub retained_events: usize,
    pub max_events: usize,
}

/// Native context-level expert lifecycle counters.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExpertLifecycleState {
    pub observer_installed: bool,
    pub active_windows: u32,
    pub context_id: u64,
    pub execution_generation: u64,
    pub demand_windows: u64,
    pub completed_windows: u64,
    pub failed_windows: u64,
    pub cancelled_windows: u64,
    pub aborted_executions: u64,
    pub last_layer: Option<u32>,
    pub last_status: i32,
    pub last_window_id: u64,
}

pub(crate) fn map_expert_status(operation: &str, rc: i32) -> Error {
    use forge_sys::expert as native;
    let detail = match rc {
        native::ERR_INVALID_ARGUMENT => "invalid argument",
        native::ERR_NOT_MOE => "model has no routed experts",
        native::ERR_UNKNOWN_TENSOR => "unknown tensor",
        native::ERR_NOT_ROUTED => "tensor is not a routed expert weight tensor",
        native::ERR_EXPERT_RANGE => "expert index is outside the tensor expert range",
        native::ERR_SIZE_MISMATCH => "expert slice byte size does not match native layout",
        native::ERR_UNSUPPORTED_LAYOUT => "tensor layout is not a supported host expert layout",
        native::ERR_BUSY => "model/context is busy (active execution or stale context state)",
        native::ERR_ALLOCATION => "native host slab allocation failed",
        native::ERR_DUPLICATE => "duplicate expert slice in request",
        native::ERR_NOT_BOUND => "expert slice is not bound",
        native::ERR_CALLBACK => "expert boundary callback failed",
        native::ERR_ABORTED => "expert demand boundary aborted execution",
        native::ERR_STALE_GENERATION => "stale expert binding generation",
        native::ERR_UNSUPPORTED_BACKEND => {
            "expert host-slab binding is unsupported on this model placement"
        }
        _ => "unknown native expert error",
    };
    let kind = match rc {
        native::ERR_UNSUPPORTED_LAYOUT | native::ERR_UNSUPPORTED_BACKEND | native::ERR_NOT_MOE => {
            Error::unsupported
        }
        native::ERR_INVALID_ARGUMENT
        | native::ERR_UNKNOWN_TENSOR
        | native::ERR_NOT_ROUTED
        | native::ERR_EXPERT_RANGE
        | native::ERR_SIZE_MISMATCH
        | native::ERR_DUPLICATE
        | native::ERR_NOT_BOUND => Error::invalid,
        native::ERR_BUSY | native::ERR_STALE_GENERATION => Error::context,
        _ => Error::backend,
    };
    kind(format!("expert {operation} failed ({rc}): {detail}"))
}

struct EventBuffer {
    next_sequence: u64,
    events_seen: u64,
    demand_events: u64,
    release_events: u64,
    failed_events: u64,
    dropped_events: u64,
    events: VecDeque<ExpertBoundaryEvent>,
}

struct PendingHandlerCall {
    sequence: u64,
    execution_generation: u64,
    layer: u32,
    selected_experts: Vec<u32>,
    unique_experts: Vec<u32>,
    n_tokens: u32,
}

pub(crate) struct ExpertObserverState {
    handler: RefCell<Box<dyn ExpertDemandHandler>>,
    buffer: RefCell<EventBuffer>,
    last_error: RefCell<Option<String>>,
}

impl ExpertObserverState {
    pub(crate) fn new(handler: Box<dyn ExpertDemandHandler>) -> Self {
        Self {
            handler: RefCell::new(handler),
            buffer: RefCell::new(EventBuffer {
                next_sequence: 0,
                events_seen: 0,
                demand_events: 0,
                release_events: 0,
                failed_events: 0,
                dropped_events: 0,
                events: VecDeque::new(),
            }),
            last_error: RefCell::new(None),
        }
    }

    pub(crate) fn replace_handler(&self, handler: Box<dyn ExpertDemandHandler>) {
        *self.handler.borrow_mut() = handler;
    }

    pub(crate) fn take_last_error(&self) -> Option<String> {
        self.last_error.borrow_mut().take()
    }

    fn record_error(&self, message: &str) {
        *self.last_error.borrow_mut() = Some(message.to_owned());
    }

    fn push_event(&self, event: ExpertBoundaryEvent) {
        let mut buffer = self.buffer.borrow_mut();
        match event.kind {
            ExpertBoundaryEventKind::Demand => {
                buffer.demand_events = buffer.demand_events.saturating_add(1);
            }
            ExpertBoundaryEventKind::Release => {
                buffer.release_events = buffer.release_events.saturating_add(1);
            }
        }
        if !event.success {
            buffer.failed_events = buffer.failed_events.saturating_add(1);
        }
        buffer.events_seen = buffer.events_seen.saturating_add(1);
        if buffer.events.len() >= MAX_EXPERT_BOUNDARY_EVENTS {
            buffer.events.pop_front();
            buffer.dropped_events = buffer.dropped_events.saturating_add(1);
        }
        buffer.events.push_back(event);
    }

    pub(crate) fn events(&self) -> Vec<ExpertBoundaryEvent> {
        self.buffer.borrow().events.iter().cloned().collect()
    }

    pub(crate) fn take_events(&self) -> Vec<ExpertBoundaryEvent> {
        self.buffer.borrow_mut().events.drain(..).collect()
    }

    pub(crate) fn clear_events(&self) {
        let mut buffer = self.buffer.borrow_mut();
        buffer.events.clear();
        buffer.dropped_events = 0;
    }

    pub(crate) fn summary(&self) -> ExpertBoundarySummary {
        let buffer = self.buffer.borrow();
        ExpertBoundarySummary {
            events_seen: buffer.events_seen,
            demand_events: buffer.demand_events,
            release_events: buffer.release_events,
            failed_events: buffer.failed_events,
            dropped_events: buffer.dropped_events,
            retained_events: buffer.events.len(),
            max_events: MAX_EXPERT_BOUNDARY_EVENTS,
        }
    }
}

unsafe fn copy_ids(pointer: *const c_int, count: c_int) -> std::result::Result<Vec<u32>, String> {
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

fn next_event_sequence(state: &ExpertObserverState) -> u64 {
    let mut buffer = state.buffer.borrow_mut();
    let sequence = buffer.next_sequence;
    buffer.next_sequence = sequence.saturating_add(1);
    sequence
}

unsafe fn record_demand_failure(
    state: &ExpertObserverState,
    call: PendingHandlerCall,
    message: String,
) -> c_int {
    state.record_error(&message);
    state.push_event(ExpertBoundaryEvent {
        sequence: call.sequence,
        execution_generation: call.execution_generation,
        layer: call.layer,
        kind: ExpertBoundaryEventKind::Demand,
        selected_experts: call.selected_experts,
        unique_experts: call.unique_experts,
        n_tokens: call.n_tokens,
        window_id: None,
        outcome: None,
        success: false,
        error: Some(message),
    });
    forge_sys::expert::ERR_CALLBACK
}

pub(crate) unsafe extern "C" fn expert_demand_trampoline(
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
    let state = unsafe { &*(user_data as *const ExpertObserverState) };
    let sequence = next_event_sequence(state);
    let selected = match unsafe { copy_ids(selected_experts, n_selected) } {
        Ok(ids) => ids,
        Err(message) => {
            let call = PendingHandlerCall {
                sequence,
                execution_generation,
                layer: layer as u32,
                selected_experts: Vec::new(),
                unique_experts: Vec::new(),
                n_tokens: 0,
            };
            return unsafe { record_demand_failure(state, call, message) };
        }
    };
    let unique = match unsafe { copy_ids(unique_experts, n_unique) } {
        Ok(ids) => ids,
        Err(message) => {
            let call = PendingHandlerCall {
                sequence,
                execution_generation,
                layer: layer as u32,
                selected_experts: selected,
                unique_experts: Vec::new(),
                n_tokens: n_tokens.max(0) as u32,
            };
            return unsafe { record_demand_failure(state, call, message) };
        }
    };
    if n_expert_used < 0 || n_tokens < 0 {
        let call = PendingHandlerCall {
            sequence,
            execution_generation,
            layer: layer as u32,
            selected_experts: selected,
            unique_experts: unique,
            n_tokens: 0,
        };
        return unsafe {
            record_demand_failure(state, call, "negative token/expert count".to_string())
        };
    }
    let request = ExpertDemandRequest {
        execution_generation,
        layer: layer as u32,
        selected_experts: selected,
        unique_experts: unique,
        n_expert_used: n_expert_used as u32,
        n_tokens: n_tokens as u32,
    };
    let result = match state.handler.try_borrow_mut() {
        Ok(mut handler) => catch_unwind(AssertUnwindSafe(|| handler.on_expert_demand(&request))),
        Err(_) => Err(Box::new("expert demand handler re-entered".to_string())
            as Box<dyn std::any::Any + Send>),
    };
    match result {
        Ok(Ok(window_id)) => {
            unsafe { *out_window_id = window_id };
            state.push_event(ExpertBoundaryEvent {
                sequence,
                execution_generation,
                layer: request.layer,
                kind: ExpertBoundaryEventKind::Demand,
                selected_experts: request.selected_experts,
                unique_experts: request.unique_experts,
                n_tokens: request.n_tokens,
                window_id: Some(window_id),
                outcome: None,
                success: true,
                error: None,
            });
            0
        }
        Ok(Err(message)) => {
            let call = PendingHandlerCall {
                sequence,
                execution_generation,
                layer: request.layer,
                selected_experts: request.selected_experts,
                unique_experts: request.unique_experts,
                n_tokens: request.n_tokens,
            };
            unsafe {
                record_demand_failure(
                    state,
                    call,
                    format!("expert demand handler failed: {message}"),
                )
            }
        }
        Err(payload) => {
            let message = if let Some(text) = payload.downcast_ref::<String>() {
                text.clone()
            } else if let Some(text) = payload.downcast_ref::<&str>() {
                (*text).to_string()
            } else if let Some(text) = payload.downcast_ref::<std::io::Error>() {
                text.to_string()
            } else {
                "handler panicked".to_string()
            };
            let call = PendingHandlerCall {
                sequence,
                execution_generation,
                layer: request.layer,
                selected_experts: request.selected_experts,
                unique_experts: request.unique_experts,
                n_tokens: request.n_tokens,
            };
            unsafe {
                record_demand_failure(
                    state,
                    call,
                    format!("expert demand handler panicked: {message}"),
                )
            }
        }
    }
}

pub(crate) unsafe extern "C" fn expert_release_trampoline(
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
    let state = unsafe { &*(user_data as *const ExpertObserverState) };
    let sequence = next_event_sequence(state);
    let Some(parsed_outcome) = ExpertWindowOutcome::from_native(outcome) else {
        let message = format!("unknown expert window outcome {outcome}");
        state.record_error(&message);
        state.push_event(ExpertBoundaryEvent {
            sequence,
            execution_generation,
            layer: layer as u32,
            kind: ExpertBoundaryEventKind::Release,
            selected_experts: Vec::new(),
            unique_experts: Vec::new(),
            n_tokens: 0,
            window_id: Some(window_id),
            outcome: None,
            success: false,
            error: Some(message),
        });
        return native::ERR_CALLBACK;
    };
    let request = ExpertReleaseRequest {
        execution_generation,
        layer: layer as u32,
        window_id,
        outcome: parsed_outcome,
    };
    let result = match state.handler.try_borrow_mut() {
        Ok(mut handler) => catch_unwind(AssertUnwindSafe(|| handler.on_expert_release(&request))),
        Err(_) => Err(Box::new("expert release handler re-entered".to_string())
            as Box<dyn std::any::Any + Send>),
    };
    match result {
        Ok(Ok(())) => {
            state.push_event(ExpertBoundaryEvent {
                sequence,
                execution_generation,
                layer: request.layer,
                kind: ExpertBoundaryEventKind::Release,
                selected_experts: Vec::new(),
                unique_experts: Vec::new(),
                n_tokens: 0,
                window_id: Some(window_id),
                outcome: Some(parsed_outcome),
                success: true,
                error: None,
            });
            0
        }
        Ok(Err(message)) => {
            let message = format!("expert release handler failed: {message}");
            state.record_error(&message);
            state.push_event(ExpertBoundaryEvent {
                sequence,
                execution_generation,
                layer: request.layer,
                kind: ExpertBoundaryEventKind::Release,
                selected_experts: Vec::new(),
                unique_experts: Vec::new(),
                n_tokens: 0,
                window_id: Some(window_id),
                outcome: Some(parsed_outcome),
                success: false,
                error: Some(message),
            });
            native::ERR_CALLBACK
        }
        Err(payload) => {
            let message = if let Some(text) = payload.downcast_ref::<String>() {
                text.clone()
            } else if let Some(text) = payload.downcast_ref::<&str>() {
                (*text).to_string()
            } else {
                "handler panicked".to_string()
            };
            let message = format!("expert release handler panicked: {message}");
            state.record_error(&message);
            state.push_event(ExpertBoundaryEvent {
                sequence,
                execution_generation,
                layer: request.layer,
                kind: ExpertBoundaryEventKind::Release,
                selected_experts: Vec::new(),
                unique_experts: Vec::new(),
                n_tokens: 0,
                window_id: Some(window_id),
                outcome: Some(parsed_outcome),
                success: false,
                error: Some(message),
            });
            native::ERR_CALLBACK
        }
    }
}

pub(crate) fn fixed_c_string(bytes: &[c_char]) -> String {
    // SAFETY: native bridge always NUL-terminates its fixed arrays; CStr
    // stops at the first NUL within the array.
    unsafe { CStr::from_ptr(bytes.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

pub(crate) fn parse_model_expert_info(raw: &forge_sys::llama_model_expert_info) -> ModelExpertInfo {
    ModelExpertInfo {
        is_moe: raw.is_moe != 0,
        n_expert: u32::try_from(raw.n_expert).unwrap_or(0),
        n_expert_used: u32::try_from(raw.n_expert_used).unwrap_or(0),
        n_layer: u32::try_from(raw.n_layer).unwrap_or(0),
        routed_tensor_count: u32::try_from(raw.routed_tensor_count).unwrap_or(0),
        shared_tensor_count: u32::try_from(raw.shared_tensor_count).unwrap_or(0),
        binding_generation: raw.binding_generation,
        observer_contract_version: raw.observer_contract_version,
    }
}

pub(crate) fn parse_tensor_expert_desc(
    raw: &forge_sys::llama_model_tensor_expert_desc,
) -> ExpertTensorInfo {
    ExpertTensorInfo {
        name: fixed_c_string(&raw.name),
        layer: u32::try_from(raw.layer).ok(),
        kind: ExpertTensorKind::from_native(raw.kind),
        tensor_type: raw.tensor_type,
        n_expert: u32::try_from(raw.n_expert).unwrap_or(0),
        ne: [
            raw.ne[0].max(0) as u64,
            raw.ne[1].max(0) as u64,
            raw.ne[2].max(0) as u64,
            raw.ne[3].max(0) as u64,
        ],
        nb: raw.nb,
        slice_bytes: raw.slice_bytes,
        tensor_bytes: raw.tensor_bytes,
        host_buffer: raw.host_buffer != 0,
        repacked: raw.repacked != 0,
        contiguous: raw.contiguous != 0,
        bindable: raw.bindable != 0,
    }
}

pub(crate) fn parse_binding_info(raw: &forge_sys::llama_expert_binding_info) -> ExpertBindingInfo {
    ExpertBindingInfo {
        tensor_name: fixed_c_string(&raw.tensor_name),
        layer: u32::try_from(raw.layer).unwrap_or(0),
        expert: u32::try_from(raw.expert).unwrap_or(0),
        bytes: raw.bytes,
        binding_generation: raw.binding_generation,
        consume_count: raw.consume_count,
        bound: raw.bound != 0,
        effective_placement: ExpertPlacement::from_native(raw.effective_placement),
    }
}

pub(crate) fn parse_bind_outcome(raw: &forge_sys::llama_expert_bind_result) -> ExpertBindOutcome {
    ExpertBindOutcome {
        binding_generation: raw.binding_generation,
        copied_bytes: raw.copied_bytes,
        released_bytes: raw.released_bytes,
        bound_count: raw.bound_count,
        replaced_count: raw.replaced_count,
        removed_count: raw.removed_count,
    }
}

pub(crate) fn parse_lifecycle_state(
    raw: &forge_sys::llama_context_expert_lifecycle_state,
) -> ExpertLifecycleState {
    ExpertLifecycleState {
        observer_installed: raw.observer_installed != 0,
        active_windows: raw.active_windows,
        context_id: raw.context_id,
        execution_generation: raw.execution_generation,
        demand_windows: raw.demand_windows,
        completed_windows: raw.completed_windows,
        failed_windows: raw.failed_windows,
        cancelled_windows: raw.cancelled_windows,
        aborted_executions: raw.aborted_executions,
        last_layer: u32::try_from(raw.last_layer).ok(),
        last_status: raw.last_status,
        last_window_id: raw.last_window_id,
    }
}
