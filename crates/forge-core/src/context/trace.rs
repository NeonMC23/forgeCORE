//! Opt-in scheduler trace and read-only expert-routing observation state.

use super::Context;
use crate::error::{Error, Result};
use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::CStr;
use std::os::raw::{c_char, c_void};

/// Opt-in scheduler eval tracing. Enabling this makes the pinned scheduler
/// compute observed nodes in groups and synchronize after each group; it is
/// diagnostic instrumentation, not a residency hook.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextTraceOptions {
    pub max_events: usize,
}

impl Default for ContextTraceOptions {
    fn default() -> Self {
        Self { max_events: 4096 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TracePhase {
    /// Scheduler asks whether this node should be observed.
    Requested,
    /// The observed node group has been computed and the backend synchronized.
    CompletedSynchronized,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceCompletion {
    NotCompleted,
    BackendSynchronized,
}

/// One bounded graph-trace event. Names/op/dependencies are copied; no native
/// pointers are retained.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceEvent {
    pub execution_id: u64,
    pub sequence: u64,
    /// Transient native tensor identity for this graph; not durable beyond the
    /// trace.
    pub node_id: u64,
    pub node_name: Option<String>,
    pub op_name: Option<String>,
    pub bytes: u64,
    pub dependencies: Vec<String>,
    /// Transient native identities of source tensors.
    pub dependency_ids: Vec<u64>,
    pub phase: TracePhase,
    pub completion: TraceCompletion,
}

/// Opt-in, read-only expert-routing observation.
///
/// The pinned native graph names the selected-expert tensor
/// `ffn_moe_topk-<layer>` and completes it on CPU before dependent MoE
/// operations run. ForgeCore can copy that tensor's host-visible data in the
/// existing scheduler callback without changing native execution.
///
/// Only the first token row is copied. That is the complete selection for a
/// single-token decode; for prompt batches it is explicitly partial and is
/// labeled using the observed `ffn_moe_weights` shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertRoutingOptions {
    /// Maximum retained observations. Must be in `1..=65536`.
    pub max_observations: usize,
    /// Total routed experts in the model (for validation/reporting).
    pub expert_count: u32,
    /// Routed experts selected per token (top-k).
    pub expert_used_count: u32,
}

impl ExpertRoutingOptions {
    pub fn validate(self) -> Result<()> {
        if self.max_observations == 0 || self.max_observations > 65_536 {
            return Err(Error::invalid(
                "expert routing max_observations must be in 1..=65536",
            ));
        }
        if self.expert_count == 0 || self.expert_count > 65_536 {
            return Err(Error::invalid(
                "expert routing expert_count must be in 1..=65536",
            ));
        }
        if self.expert_used_count == 0 || self.expert_used_count > self.expert_count {
            return Err(Error::invalid(
                "expert routing expert_used_count must be in 1..=expert_count",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertRoutingObservation {
    pub execution_id: u64,
    pub sequence: u64,
    /// Transformer layer parsed from the native node name, when available.
    pub layer: Option<i32>,
    pub node_name: String,
    pub expert_count: u32,
    pub expert_used_count: u32,
    /// Native tensor byte span, which may include view stride for batched
    /// prompts. The copied values always come from the first token row.
    pub topk_bytes: u64,
    /// First-token selected expert ids copied from the native tensor.
    pub selected_experts: Vec<u32>,
    /// Number of copied ids outside `0..expert_count`.
    pub invalid_indices: u32,
    /// Token row copied. Always 0 in the current prototype.
    pub token_index: u32,
    /// Total tokens in the graph, inferred from `ffn_moe_weights` when present.
    pub tokens_in_graph: Option<u32>,
    /// True only when the graph had one token, so the copied row is the whole
    /// selection. Prompt/prefill observations are partial.
    pub complete_for_token: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExpertRoutingSummary {
    pub executions: u64,
    pub observations: u64,
    pub dropped_observations: u64,
    pub max_observations: usize,
    pub retained_observations: usize,
    pub complete_decode_observations: u64,
    pub partial_observations: u64,
    pub invalid_indices: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TraceSummary {
    pub executions: u64,
    pub requested_events: u64,
    pub completed_events: u64,
    pub dropped_events: u64,
    pub max_events: usize,
    pub retained_events: usize,
}

struct TraceBuffer {
    max_events: usize,
    execution_id: u64,
    sequence: u64,
    requested_events: u64,
    completed_events: u64,
    dropped_events: u64,
    events: VecDeque<TraceEvent>,
}

struct RoutingBuffer {
    options: ExpertRoutingOptions,
    execution_id: u64,
    sequence: u64,
    dropped_observations: u64,
    observations: VecDeque<ExpertRoutingObservation>,
    /// Tokens per `(execution_id, layer)`, inferred from `ffn_moe_weights`.
    layer_tokens: BTreeMap<(u64, i32), u32>,
}

pub(super) struct TraceState {
    buffer: RefCell<TraceBuffer>,
    trace_enabled: bool,
    routing: Option<RefCell<RoutingBuffer>>,
}

impl TraceState {
    pub(super) fn new(
        max_events: usize,
        trace_enabled: bool,
        routing: Option<ExpertRoutingOptions>,
    ) -> Self {
        let routing = routing.map(|options| {
            RefCell::new(RoutingBuffer {
                options,
                execution_id: 0,
                sequence: 0,
                dropped_observations: 0,
                observations: VecDeque::new(),
                layer_tokens: BTreeMap::new(),
            })
        });
        Self {
            buffer: RefCell::new(TraceBuffer {
                max_events: max_events.max(1),
                execution_id: 0,
                sequence: 0,
                requested_events: 0,
                completed_events: 0,
                dropped_events: 0,
                events: VecDeque::new(),
            }),
            trace_enabled,
            routing,
        }
    }

    pub(super) fn begin_execution(&self) {
        self.buffer.borrow_mut().execution_id += 1;
        if let Some(routing) = &self.routing {
            routing.borrow_mut().execution_id += 1;
        }
    }

    fn record(&self, tensor: *mut forge_sys::ggml_tensor, ask: bool) {
        if tensor.is_null() {
            return;
        }
        // SAFETY: the scheduler owns the tensor for the duration of the
        // callback; names and sizes are copied immediately.
        let node_name = unsafe { name_of(forge_sys::ggml_get_name(tensor)) };
        let bytes = unsafe { forge_sys::ggml_nbytes(tensor) as u64 };
        if self.trace_enabled {
            self.record_trace(tensor, ask, node_name.clone(), bytes);
        }
        if !ask {
            if let Some(routing) = &self.routing {
                routing.borrow_mut().record(tensor, node_name, bytes);
            }
        }
    }

    fn record_trace(
        &self,
        tensor: *mut forge_sys::ggml_tensor,
        ask: bool,
        node_name: Option<String>,
        bytes: u64,
    ) {
        let op_name = unsafe { name_of(forge_sys::llama_tensor_op_name(tensor)) };
        let node_id = tensor as usize as u64;
        let mut dependencies = Vec::new();
        let mut dependency_ids = Vec::new();
        // SAFETY: read-only node metadata during the scheduler callback.
        let source_count = unsafe { forge_sys::llama_tensor_src_count(tensor) };
        for index in 0..source_count {
            if let Some(name) = unsafe { name_of(forge_sys::llama_tensor_src_name(tensor, index)) }
            {
                dependencies.push(name);
            }
            let id = unsafe { forge_sys::llama_tensor_src_id(tensor, index) };
            if id != 0 {
                dependency_ids.push(id);
            }
        }
        let mut buffer = self.buffer.borrow_mut();
        let phase = if ask {
            buffer.requested_events += 1;
            TracePhase::Requested
        } else {
            buffer.completed_events += 1;
            TracePhase::CompletedSynchronized
        };
        let event = TraceEvent {
            execution_id: buffer.execution_id,
            sequence: buffer.sequence,
            node_id,
            node_name,
            op_name,
            bytes,
            dependencies,
            dependency_ids,
            phase,
            completion: if ask {
                TraceCompletion::NotCompleted
            } else {
                TraceCompletion::BackendSynchronized
            },
        };
        buffer.sequence += 1;
        if buffer.events.len() >= buffer.max_events {
            buffer.events.pop_front();
            buffer.dropped_events += 1;
        }
        buffer.events.push_back(event);
    }

    fn events(&self) -> Vec<TraceEvent> {
        self.buffer.borrow().events.iter().cloned().collect()
    }

    fn take_events(&self) -> Vec<TraceEvent> {
        let mut buffer = self.buffer.borrow_mut();
        buffer.events.drain(..).collect()
    }

    fn clear(&self) {
        let mut buffer = self.buffer.borrow_mut();
        buffer.events.clear();
        buffer.dropped_events = 0;
    }

    fn summary(&self) -> TraceSummary {
        let buffer = self.buffer.borrow();
        TraceSummary {
            executions: buffer.execution_id,
            requested_events: buffer.requested_events,
            completed_events: buffer.completed_events,
            dropped_events: buffer.dropped_events,
            max_events: buffer.max_events,
            retained_events: buffer.events.len(),
        }
    }

    fn routing_observations(&self) -> Vec<ExpertRoutingObservation> {
        self.routing
            .as_ref()
            .map(|routing| routing.borrow().observations.iter().cloned().collect())
            .unwrap_or_default()
    }

    fn take_routing_observations(&self) -> Vec<ExpertRoutingObservation> {
        self.routing
            .as_ref()
            .map(|routing| routing.borrow_mut().observations.drain(..).collect())
            .unwrap_or_default()
    }

    fn clear_routing_observations(&self) {
        if let Some(routing) = &self.routing {
            let mut routing = routing.borrow_mut();
            routing.observations.clear();
            routing.dropped_observations = 0;
            routing.layer_tokens.clear();
        }
    }

    fn routing_summary(&self) -> Option<ExpertRoutingSummary> {
        let routing = self.routing.as_ref()?.borrow();
        let mut summary = ExpertRoutingSummary {
            executions: routing.execution_id,
            observations: (routing.observations.len() as u64)
                .saturating_add(routing.dropped_observations),
            dropped_observations: routing.dropped_observations,
            max_observations: routing.options.max_observations,
            retained_observations: routing.observations.len(),
            ..ExpertRoutingSummary::default()
        };
        for observation in &routing.observations {
            summary.invalid_indices = summary
                .invalid_indices
                .saturating_add(u64::from(observation.invalid_indices));
            if observation.complete_for_token {
                summary.complete_decode_observations += 1;
            } else {
                summary.partial_observations += 1;
            }
        }
        Some(summary)
    }
}

impl RoutingBuffer {
    fn record(
        &mut self,
        tensor: *mut forge_sys::ggml_tensor,
        node_name: Option<String>,
        bytes: u64,
    ) {
        let Some(node_name) = node_name else {
            return;
        };
        let layer = layer_from_node_name(&node_name);
        if node_name.starts_with("ffn_moe_weights") {
            let row = u64::from(self.options.expert_used_count).saturating_mul(4);
            if row > 0 && bytes.is_multiple_of(row) {
                let tokens = u32::try_from(bytes / row).unwrap_or(u32::MAX);
                if let Some(layer) = layer {
                    // Only the current execution's token counts are needed;
                    // observations from older executions are already complete.
                    self.layer_tokens
                        .retain(|(execution, _), _| *execution == self.execution_id);
                    self.layer_tokens.insert((self.execution_id, layer), tokens);
                    for observation in self.observations.iter_mut() {
                        if observation.execution_id == self.execution_id
                            && observation.layer == Some(layer)
                        {
                            observation.tokens_in_graph = Some(tokens);
                            observation.complete_for_token = tokens == 1;
                        }
                    }
                }
            }
            return;
        }
        if !node_name.starts_with("ffn_moe_topk") {
            return;
        }
        let needed = usize::try_from(self.options.expert_used_count)
            .ok()
            .and_then(|count| count.checked_mul(4))
            .unwrap_or(0);
        if needed == 0 || bytes < needed as u64 {
            return;
        }
        let mut raw = vec![0u8; needed];
        // SAFETY: the callback runs after this CPU node completed. The tensor
        // is CPU-resident because routing observation is rejected for GPU
        // model execution at context open. The copy is bounded by top-k width.
        unsafe {
            forge_sys::ggml_backend_tensor_get(
                tensor,
                raw.as_mut_ptr().cast::<c_void>(),
                0,
                needed,
            );
        }
        let mut selected_experts = Vec::with_capacity(self.options.expert_used_count as usize);
        let mut invalid_indices = 0u32;
        for chunk in raw.as_chunks::<4>().0 {
            let value = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if value < 0 || value as u32 >= self.options.expert_count {
                invalid_indices += 1;
            }
            selected_experts.push(value as u32);
        }
        let tokens_in_graph =
            layer.and_then(|layer| self.layer_tokens.get(&(self.execution_id, layer)).copied());
        let observation = ExpertRoutingObservation {
            execution_id: self.execution_id,
            sequence: self.sequence,
            layer,
            node_name,
            expert_count: self.options.expert_count,
            expert_used_count: self.options.expert_used_count,
            topk_bytes: bytes,
            selected_experts,
            invalid_indices,
            token_index: 0,
            tokens_in_graph,
            complete_for_token: tokens_in_graph == Some(1),
        };
        self.sequence += 1;
        if self.observations.len() >= self.options.max_observations {
            self.observations.pop_front();
            self.dropped_observations += 1;
        }
        self.observations.push_back(observation);
    }
}

fn layer_from_node_name(name: &str) -> Option<i32> {
    name.rsplit_once('-')?.1.parse::<i32>().ok()
}

pub(super) unsafe extern "C" fn trace_callback(
    tensor: *mut forge_sys::ggml_tensor,
    ask: bool,
    user_data: *mut c_void,
) -> bool {
    if !user_data.is_null() {
        // SAFETY: user_data points at the Box<TraceState> owned by the
        // context for the duration of the callback. No unwind crosses FFI.
        let state = unsafe { &*(user_data as *const TraceState) };
        state.record(tensor, ask);
    }
    // Returning true at both phases keeps execution going and asks the
    // scheduler to observe every node.
    true
}

unsafe fn name_of(pointer: *const c_char) -> Option<String> {
    if pointer.is_null() {
        return None;
    }
    // SAFETY: native name pointers are NUL-terminated and valid during the
    // callback; copy immediately.
    let value = unsafe { CStr::from_ptr(pointer) }.to_str().ok()?;
    (!value.is_empty()).then(|| value.to_owned())
}

impl Context {
    /// Bounded graph trace summary, or `None` when tracing was not enabled.
    pub fn trace_summary(&self) -> Option<TraceSummary> {
        self.trace
            .as_ref()
            .filter(|trace| trace.trace_enabled)
            .map(|trace| trace.summary())
    }

    /// Copy retained trace events. Empty when tracing was not enabled.
    pub fn trace_events(&self) -> Vec<TraceEvent> {
        self.trace
            .as_ref()
            .map(|trace| trace.events())
            .unwrap_or_default()
    }

    /// Drain retained trace events.
    pub fn take_trace_events(&self) -> Vec<TraceEvent> {
        self.trace
            .as_ref()
            .map(|trace| trace.take_events())
            .unwrap_or_default()
    }

    /// Clear retained events and reset the dropped-event counter.
    pub fn clear_trace(&self) {
        if let Some(trace) = &self.trace {
            trace.clear();
        }
    }

    /// Copy retained expert-routing observations. Empty when routing
    /// observation was not enabled.
    pub fn routing_observations(&self) -> Vec<ExpertRoutingObservation> {
        self.trace
            .as_ref()
            .map(|trace| trace.routing_observations())
            .unwrap_or_default()
    }

    /// Drain retained expert-routing observations.
    pub fn take_routing_observations(&self) -> Vec<ExpertRoutingObservation> {
        self.trace
            .as_ref()
            .map(|trace| trace.take_routing_observations())
            .unwrap_or_default()
    }

    /// Clear routing observations and their dropped counter.
    pub fn clear_routing_observations(&self) {
        if let Some(trace) = &self.trace {
            trace.clear_routing_observations();
        }
    }

    /// Bounded summary of the routing observation buffer.
    pub fn routing_summary(&self) -> Option<ExpertRoutingSummary> {
        self.trace
            .as_ref()
            .and_then(|trace| trace.routing_summary())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routing_layer_names_parse_without_guessing() {
        assert_eq!(layer_from_node_name("ffn_moe_topk-12"), Some(12));
        assert_eq!(layer_from_node_name("ffn_moe_topk"), None);
        assert_eq!(layer_from_node_name("ffn_moe_weights-3"), Some(3));
        assert_eq!(layer_from_node_name("ffn_moe_topk-bad"), None);
    }
}
