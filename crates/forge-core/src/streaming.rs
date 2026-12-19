//! Unified native streaming execution resources (R11.8 contract version 1).
//!
//! CPU native execution consumes three externally managed resource categories:
//!
//! * **Expert slices** — externally registered routed-expert weight buffers
//!   consumed directly by native `MUL_MAT_ID` kernels;
//! * **Dense weights** — externally registered rank-2 model weight buffers
//!   consumed directly by native `MUL_MAT` kernels (no hidden weight copy);
//! * **Paged KV blocks** — R11.7 external K/V host blocks consumed directly by
//!   native paged attention through per-sequence block tables.
//!
//! All weight resources are registered with stable 64-byte-aligned host
//! buffers inside the shared model handle and bound through a native execution
//! gate. Bindings are read-only, generation-validated, and can only change at a
//! quiescent boundary (or, for expert resources, inside the sole in-flight
//! context's demand callback between synchronized graph nodes). Paged-KV
//! blocks keep the R11.7 lifecycle and are exposed through the same unified
//! resource/state observation surface. GPU/device storage, asynchronous
//! completion tokens and hidden copies are not implemented or claimed.

use crate::error::Error;
use crate::expert::{ExpertDemandRequest, ExpertReleaseRequest, ExpertWindowOutcome};
use crate::model::ModelInner;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::CString;
use std::fmt;
use std::marker::PhantomData;
use std::os::raw::{c_int, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::rc::Rc;

/// Unified native streaming-execution contract version.
pub const STREAMING_CONTRACT_VERSION: u32 = 1;

/// Resource category participating in native execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamingResourceKind {
    Expert,
    Dense,
    PagedKv,
}

impl StreamingResourceKind {
    pub(crate) const fn native(self) -> u32 {
        match self {
            Self::Expert => forge_sys::stream::RESOURCE_EXPERT,
            Self::Dense => forge_sys::stream::RESOURCE_DENSE,
            Self::PagedKv => forge_sys::stream::RESOURCE_PAGED_KV,
        }
    }

    pub(crate) fn from_native(value: u32) -> Option<Self> {
        match value {
            forge_sys::stream::RESOURCE_EXPERT => Some(Self::Expert),
            forge_sys::stream::RESOURCE_DENSE => Some(Self::Dense),
            forge_sys::stream::RESOURCE_PAGED_KV => Some(Self::PagedKv),
            _ => None,
        }
    }
}

/// Effective native placement reported for one resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamingPlacement {
    ModelStorage,
    ExternalHost,
    /// CUDA/external device-local resource consumed directly by a GPU backend
    /// (R12.3 model-level external expert streaming).
    ExternalDevice,
}

impl StreamingPlacement {
    pub(crate) fn from_native(value: u32) -> Self {
        match value {
            forge_sys::stream::PLACEMENT_EXTERNAL_HOST => Self::ExternalHost,
            forge_sys::stream::PLACEMENT_EXTERNAL_DEVICE => Self::ExternalDevice,
            _ => Self::ModelStorage,
        }
    }
}

/// Typed errors for the unified streaming resource contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamingError {
    InvalidArgument(String),
    Unsupported(String),
    Busy,
    StaleGeneration,
    Duplicate(String),
    NotFound(String),
    SizeMismatch(String),
    UnsupportedLayout(String),
    Allocation(String),
    NotBound(String),
    Conflict(String),
    Native {
        operation: &'static str,
        status: i32,
    },
}

impl fmt::Display for StreamingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(message) => write!(formatter, "streaming invalid argument: {message}"),
            Self::Unsupported(message) => write!(formatter, "streaming unsupported: {message}"),
            Self::Busy => formatter.write_str(
                "streaming resource mutation requires a quiescent execution boundary (or callback-scoped sole context for experts)",
            ),
            Self::StaleGeneration => formatter.write_str("streaming resource binding generation is stale"),
            Self::Duplicate(message) => write!(formatter, "duplicate streaming resource: {message}"),
            Self::NotFound(message) => write!(formatter, "streaming resource not found: {message}"),
            Self::SizeMismatch(message) => write!(formatter, "streaming resource size mismatch: {message}"),
            Self::UnsupportedLayout(message) => {
                write!(formatter, "unsupported streaming resource layout: {message}")
            }
            Self::Allocation(message) => write!(formatter, "streaming allocation failed: {message}"),
            Self::NotBound(message) => write!(formatter, "streaming resource is not bound: {message}"),
            Self::Conflict(message) => write!(formatter, "streaming resource conflict: {message}"),
            Self::Native { operation, status } => {
                write!(formatter, "native streaming {operation} failed with status {status}")
            }
        }
    }
}

impl std::error::Error for StreamingError {}

impl From<StreamingError> for Error {
    fn from(error: StreamingError) -> Self {
        match error {
            StreamingError::InvalidArgument(_)
            | StreamingError::Duplicate(_)
            | StreamingError::NotFound(_)
            | StreamingError::SizeMismatch(_)
            | StreamingError::NotBound(_) => Error::invalid(error.to_string()),
            StreamingError::Unsupported(_) | StreamingError::UnsupportedLayout(_) => {
                Error::unsupported(error.to_string())
            }
            StreamingError::Busy
            | StreamingError::StaleGeneration
            | StreamingError::Conflict(_)
            | StreamingError::Allocation(_) => Error::context(error.to_string()),
            StreamingError::Native { .. } => Error::backend(error.to_string()),
        }
    }
}

/// 64-byte-aligned owned host buffer for externally registered weight bytes.
///
/// `from_bytes` performs one explicit caller-requested allocation/copy. After
/// registration the buffer is moved into the shared model store without any
/// further copy; native kernels read the stable allocation directly. The
/// allocation address remains stable for the registered lifetime.
pub struct StreamingHostBuffer {
    words: Vec<u64>,
    offset: usize,
    len: usize,
}

impl fmt::Debug for StreamingHostBuffer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StreamingHostBuffer")
            .field("len", &self.len)
            .field("alignment", &Self::ALIGNMENT)
            .finish()
    }
}

impl Clone for StreamingHostBuffer {
    fn clone(&self) -> Self {
        // Recompute `offset` for the new allocation's base address rather than
        // copying the old offset, so clones remain 64-byte aligned.
        let mut copy = Self::zeroed(self.len).expect("cloning a nonempty streaming buffer");
        copy.as_mut_slice().copy_from_slice(self.as_slice());
        copy
    }
}

impl PartialEq for StreamingHostBuffer {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for StreamingHostBuffer {}

impl StreamingHostBuffer {
    pub const ALIGNMENT: usize = 64;

    /// Allocate a zero-filled 64-byte-aligned buffer of `len` bytes.
    pub fn zeroed(len: usize) -> Result<Self, StreamingError> {
        if len == 0 {
            return Err(StreamingError::InvalidArgument(
                "streaming host buffer length must be nonzero".to_string(),
            ));
        }
        let total = len
            .checked_add(Self::ALIGNMENT - 1)
            .ok_or_else(|| StreamingError::Allocation("buffer size overflow".to_string()))?;
        let words_len = total
            .checked_add(7)
            .ok_or_else(|| StreamingError::Allocation("buffer size overflow".to_string()))?
            / 8;
        let words = vec![0u64; words_len];
        let base = words.as_ptr() as usize;
        let misalign = base % Self::ALIGNMENT;
        let offset = if misalign == 0 {
            0
        } else {
            Self::ALIGNMENT - misalign
        };
        if offset + len > words.len() * 8 {
            return Err(StreamingError::Allocation(
                "aligned buffer offset exceeds allocation".to_string(),
            ));
        }
        Ok(Self { words, offset, len })
    }

    /// Explicitly allocate and copy `bytes` into a new aligned host buffer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, StreamingError> {
        let mut buffer = Self::zeroed(bytes.len())?;
        buffer.as_mut_slice().copy_from_slice(bytes);
        Ok(buffer)
    }

    /// Immutable byte view of the stable aligned allocation.
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: the allocation contains at least offset + len initialized
        // bytes and remains live for this borrow; u8 has no invalid values.
        unsafe {
            std::slice::from_raw_parts(
                (self.words.as_ptr() as *const u8).add(self.offset),
                self.len,
            )
        }
    }

    /// Mutable byte view (valid before registration or while owned by caller).
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: same as `as_slice` with an exclusive borrow.
        unsafe {
            std::slice::from_raw_parts_mut(
                (self.words.as_mut_ptr() as *mut u8).add(self.offset),
                self.len,
            )
        }
    }

    /// Byte length.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the buffer is empty.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Native alignment requirement satisfied by this buffer.
    pub const fn alignment(&self) -> usize {
        Self::ALIGNMENT
    }
}

/// One native streaming resource observation (weight or paged-KV block).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamingResourceObservation {
    pub kind: StreamingResourceKind,
    pub resource_id: u64,
    pub resource_generation: u64,
    pub binding_generation: u64,
    pub tensor_name: String,
    pub expert: Option<u32>,
    pub layer: Option<u32>,
    pub byte_size: u64,
    /// Number of native operations that consumed this resource (MUL_MAT_ID,
    /// MUL_MAT, or paged key-cell/head reads).
    pub consume_count: u64,
    pub read_count: u64,
    pub write_count: u64,
    /// Native copy/repack bytes attributed to this resource (always zero for
    /// direct external host buffer consumption).
    pub copied_bytes: u64,
    pub bound: bool,
    pub immutable: bool,
    pub placement: StreamingPlacement,
    pub ref_count: u32,
}

/// Outcome of one generation-validated bind/unbind/unregister operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamingBindOutcome {
    pub binding_generation: u64,
    pub bound_count: u64,
    pub replaced_count: u64,
    pub removed_count: u64,
    pub copied_bytes: u64,
    pub released_bytes: u64,
}

/// Unified context execution/resource state and native consumption totals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamingExecutionState {
    pub contract_version: u32,
    pub context_id: u64,
    pub execution_generation: u64,
    pub model_binding_generation: u64,
    pub inflight: bool,
    pub synchronized: bool,
    pub active_windows: u32,
    pub registered_expert_resources: u32,
    pub bound_expert_resources: u32,
    pub registered_dense_resources: u32,
    pub bound_dense_resources: u32,
    pub paged_registered_blocks: u32,
    pub paged_active_sequences: u32,
    pub total_expert_consumptions: u64,
    pub total_dense_consumptions: u64,
    pub paged_block_reads: u64,
    pub paged_token_writes: u64,
    pub last_table_generation: u64,
    pub total_copy_bytes: u64,
}

/// Native model-storage fallback observation contract version.
pub const EXPERT_FALLBACK_CONTRACT_VERSION: u32 = 1;

/// Per-routed-tensor native fallback/coverage observation.
///
/// `fallback_consumptions` counts actual selected `(tensor, expert)` slots
/// executed from model-owned storage while not externally bound.
/// `fallback_bytes` is `fallback_consumptions * slice_bytes`.
/// `bound_experts`/`total_experts` report current external binding coverage for
/// the tensor; fallback counters persist across bind/unbind cycles for the
/// lifetime of the loaded model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertFallbackTensorObservation {
    pub tensor_name: String,
    pub layer: u32,
    pub slice_bytes: u64,
    pub bound_experts: u64,
    pub total_experts: u64,
    pub fallback_consumptions: u64,
    pub fallback_bytes: u64,
}

/// Native model-level routed-expert fallback/coverage observation.
///
/// Counters increment only on the CPU/CUDA `MUL_MAT_ID` model-storage fallback
/// branch when an actually selected slot is not externally bound. External
/// consumption is reported separately via per-resource `consume_count`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertFallbackObservation {
    pub contract_version: u32,
    pub total_routed_tensors: u64,
    pub tracked_tensors: u64,
    pub bound_experts: u64,
    pub total_experts: u64,
    pub fallback_consumptions: u64,
    pub fallback_bytes: u64,
    pub tensors: Vec<ExpertFallbackTensorObservation>,
}

/// Observer contract for dynamic callback-scoped expert streaming.
///
/// `on_expert_demand` runs after actual top-k completion and before MoE
/// `MUL_MAT_ID`. The supplied [`StreamingExecution`] handle allows registering
/// external expert buffers and binding/unbinding them for the active window
/// without borrowing the owning [`Context`](crate::Context). `on_expert_release`
/// runs after routed output completion (or cancellation) and may unbind/unregister
/// resources before returning.
pub trait StreamingExpertHandler {
    fn on_expert_demand(
        &mut self,
        execution: &mut StreamingExecution<'_>,
        request: &ExpertDemandRequest,
    ) -> Result<u64, String>;

    fn on_expert_release(
        &mut self,
        execution: &mut StreamingExecution<'_>,
        request: &ExpertReleaseRequest,
    ) -> Result<(), String>;
}

pub(crate) struct StoredStreamBuffer {
    pub(crate) buffer: StreamingHostBuffer,
}

/// Shared model-owned storage for safe externally registered host buffers.
#[derive(Default)]
pub(crate) struct ModelStreamingStore {
    pub(crate) buffers: BTreeMap<u64, StoredStreamBuffer>,
}

/// Callback-scoped native execution handle supplied to expert handlers.
///
/// The handle is valid only for the synchronous `on_expert_demand` /
/// `on_expert_release` call; it cannot escape the callback lifetime. Its
/// methods perform the same validation and busy/generation checks as the
/// corresponding `Context` methods.
pub struct StreamingExecution<'a> {
    raw: *mut forge_sys::llama_context,
    model: Rc<ModelInner>,
    created: Vec<(u64, u64)>,
    _scope: PhantomData<&'a mut ()>,
}

impl<'a> StreamingExecution<'a> {
    fn new(raw: *mut forge_sys::llama_context, model: Rc<ModelInner>) -> Self {
        Self {
            raw,
            model,
            created: Vec::new(),
            _scope: PhantomData,
        }
    }

    fn take_created(&mut self) -> Vec<(u64, u64)> {
        std::mem::take(&mut self.created)
    }

    /// Release resources registered within one callback session, newest first.
    /// Used for automatic rollback on demand failure/panic and for guaranteed
    /// cleanup at release completion.
    fn cleanup_resources(&mut self, resources: &[(u64, u64)]) {
        for &(resource_id, generation) in resources.iter().rev() {
            let _ = unbind_resource_impl(
                self.raw,
                StreamingResourceKind::Expert,
                resource_id,
                generation,
                0,
            );
            let _ = unregister_resource_impl(
                self.raw,
                &self.model,
                StreamingResourceKind::Expert,
                resource_id,
                generation,
                0,
            );
        }
    }

    fn rollback(&mut self) {
        let created = self.take_created();
        self.cleanup_resources(&created);
    }

    /// Register an external routed-expert slice buffer during the callback.
    pub fn register_expert_buffer(
        &mut self,
        resource_id: u64,
        generation: u64,
        tensor_name: &str,
        expert: u32,
        buffer: StreamingHostBuffer,
    ) -> Result<StreamingResourceObservation, StreamingError> {
        let observation = register_resource_impl(
            self.raw,
            &self.model,
            StreamingResourceKind::Expert,
            resource_id,
            generation,
            tensor_name,
            Some(expert),
            buffer,
        )?;
        self.created.push((resource_id, generation));
        Ok(observation)
    }

    /// Bind a registered expert resource (generation-validated).
    pub fn bind_expert_resource(
        &mut self,
        resource_id: u64,
        resource_generation: u64,
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, StreamingError> {
        bind_resource_impl(
            self.raw,
            StreamingResourceKind::Expert,
            resource_id,
            resource_generation,
            expected_binding_generation,
        )
    }

    /// Unbind any bound streaming weight resource by kind/id/generation.
    pub fn unbind_resource(
        &mut self,
        kind: StreamingResourceKind,
        resource_id: u64,
        resource_generation: u64,
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, StreamingError> {
        unbind_resource_impl(
            self.raw,
            kind,
            resource_id,
            resource_generation,
            expected_binding_generation,
        )
    }

    /// Unregister an unbound external streaming weight resource.
    pub fn unregister_resource(
        &mut self,
        kind: StreamingResourceKind,
        resource_id: u64,
        resource_generation: u64,
        expected_binding_generation: u64,
    ) -> Result<StreamingBindOutcome, StreamingError> {
        unregister_resource_impl(
            self.raw,
            &self.model,
            kind,
            resource_id,
            resource_generation,
            expected_binding_generation,
        )
    }

    /// Query current native model-storage fallback and binding coverage counters.
    pub fn fallback_observation(&self) -> Result<ExpertFallbackObservation, StreamingError> {
        expert_fallback_observation_impl(self.raw)
    }

    /// Query current unified streaming execution state (including observations).
    pub fn state(&self) -> Result<StreamingExecutionState, StreamingError> {
        streaming_state_impl(self.raw)
    }

    /// Enumerate native resource observations visible to this context.
    pub fn resources(
        &self,
        kind: Option<StreamingResourceKind>,
    ) -> Result<Vec<StreamingResourceObservation>, StreamingError> {
        streaming_resources_impl(self.raw, kind)
    }
}

pub(crate) struct StreamingObserverState {
    pub(crate) ctx: *mut forge_sys::llama_context,
    pub(crate) model: Rc<ModelInner>,
    pub(crate) handler: RefCell<Box<dyn StreamingExpertHandler>>,
    /// Resources registered during each successful demand window, retained so
    /// release completion/failure/panic can guarantee cleanup even if the
    /// caller handler does not unregister them itself.
    pub(crate) window_resources: RefCell<BTreeMap<u64, Vec<(u64, u64)>>>,
}

impl StreamingObserverState {
    pub(crate) fn replace_handler(&self, handler: Box<dyn StreamingExpertHandler>) {
        *self.handler.borrow_mut() = handler;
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
    // SAFETY: native callback supplies `count` readable ids.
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
        "handler panicked".to_string()
    }
}

pub(crate) unsafe extern "C" fn streaming_expert_demand_trampoline(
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
        // SAFETY: native provides a writable out pointer.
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
    // SAFETY: user_data points to the live Box retained by the Context.
    let state = unsafe { &*(user_data as *const StreamingObserverState) };
    let mut session = StreamingExecution::new(state.ctx, Rc::clone(&state.model));
    let result = match state.handler.try_borrow_mut() {
        Ok(mut handler) => catch_unwind(AssertUnwindSafe(|| {
            handler.on_expert_demand(&mut session, &request)
        })),
        Err(_) => Err(Box::new("streaming expert handler re-entered".to_string())
            as Box<dyn std::any::Any + Send>),
    };
    match result {
        Ok(Ok(window_id)) => {
            if state.window_resources.borrow().contains_key(&window_id) {
                session.rollback();
                return native::ERR_CALLBACK;
            }
            let created = session.take_created();
            state
                .window_resources
                .borrow_mut()
                .insert(window_id, created);
            // SAFETY: out pointer checked above.
            unsafe { *out_window_id = window_id };
            0
        }
        Ok(Err(_)) => {
            // A failed demand callback must not leak partially installed
            // bindings/resources into the next decode or context generation.
            session.rollback();
            native::ERR_CALLBACK
        }
        Err(payload) => {
            session.rollback();
            let _ = panic_message(payload);
            native::ERR_CALLBACK
        }
    }
}

pub(crate) unsafe extern "C" fn streaming_expert_release_trampoline(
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
    // SAFETY: user_data points to the live Box retained by the Context.
    let state = unsafe { &*(user_data as *const StreamingObserverState) };
    let window_resources = state
        .window_resources
        .borrow_mut()
        .remove(&window_id)
        .unwrap_or_default();
    let mut session = StreamingExecution::new(state.ctx, Rc::clone(&state.model));
    let result = match state.handler.try_borrow_mut() {
        Ok(mut handler) => catch_unwind(AssertUnwindSafe(|| {
            handler.on_expert_release(&mut session, &request)
        })),
        Err(_) => Err(Box::new("streaming expert handler re-entered".to_string())
            as Box<dyn std::any::Any + Send>),
    };
    // Release completion always retires resources registered for this window,
    // including when the handler fails or panics before cleaning them up.
    session.cleanup_resources(&window_resources);
    let leftover = session.take_created();
    session.cleanup_resources(&leftover);
    match result {
        Ok(Ok(())) => 0,
        Ok(Err(_)) => native::ERR_CALLBACK,
        Err(payload) => {
            let _ = panic_message(payload);
            native::ERR_CALLBACK
        }
    }
}

pub(crate) fn map_stream_status(
    operation: &'static str,
    status: i32,
    resource_id: u64,
) -> StreamingError {
    match status {
        forge_sys::stream::INVALID_ARGUMENT => {
            StreamingError::InvalidArgument(format!("{operation}: resource {resource_id}"))
        }
        forge_sys::stream::UNSUPPORTED => StreamingError::Unsupported(operation.to_string()),
        forge_sys::stream::BUSY => StreamingError::Busy,
        forge_sys::stream::STALE_GENERATION => StreamingError::StaleGeneration,
        forge_sys::stream::DUPLICATE => {
            StreamingError::Duplicate(format!("{operation}: resource_id {resource_id}"))
        }
        forge_sys::stream::NOT_FOUND => {
            StreamingError::NotFound(format!("{operation}: resource_id {resource_id}"))
        }
        forge_sys::stream::SIZE_MISMATCH => {
            StreamingError::SizeMismatch(format!("{operation}: resource_id {resource_id}"))
        }
        forge_sys::stream::UNSUPPORTED_LAYOUT => {
            StreamingError::UnsupportedLayout(format!("{operation}: resource_id {resource_id}"))
        }
        forge_sys::stream::ALLOCATION_FAILED => {
            StreamingError::Allocation(format!("{operation}: resource_id {resource_id}"))
        }
        forge_sys::stream::NOT_BOUND => {
            StreamingError::NotBound(format!("{operation}: resource_id {resource_id}"))
        }
        forge_sys::stream::CONFLICT => {
            StreamingError::Conflict(format!("{operation}: resource_id {resource_id}"))
        }
        other => StreamingError::Native {
            operation,
            status: other,
        },
    }
}

fn parse_resource_info(
    raw: &forge_sys::llama_stream_resource_info,
) -> Result<StreamingResourceObservation, StreamingError> {
    let kind = StreamingResourceKind::from_native(raw.kind).ok_or_else(|| {
        StreamingError::Unsupported(format!(
            "native returned unknown resource kind {}",
            raw.kind
        ))
    })?;
    let name = raw
        .tensor_name
        .iter()
        .position(|&c| c == 0)
        .map(|len| &raw.tensor_name[..len])
        .unwrap_or(&raw.tensor_name);
    let tensor_name = String::from_utf8_lossy(
        // SAFETY: c_char i8 on target; slice bytes only used for UTF-8 lossy.
        unsafe { std::slice::from_raw_parts(name.as_ptr().cast::<u8>(), name.len()) },
    )
    .into_owned();
    Ok(StreamingResourceObservation {
        kind,
        resource_id: raw.resource_id,
        resource_generation: raw.resource_generation,
        binding_generation: raw.binding_generation,
        tensor_name,
        expert: u32::try_from(raw.expert).ok(),
        layer: u32::try_from(raw.layer).ok(),
        byte_size: raw.byte_size,
        consume_count: raw.consume_count,
        read_count: raw.read_count,
        write_count: raw.write_count,
        copied_bytes: raw.copied_bytes,
        bound: raw.bound != 0,
        immutable: raw.immutable != 0,
        placement: StreamingPlacement::from_native(raw.placement),
        ref_count: raw.ref_count,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn register_resource_impl(
    raw_ctx: *mut forge_sys::llama_context,
    model: &Rc<ModelInner>,
    kind: StreamingResourceKind,
    resource_id: u64,
    generation: u64,
    tensor_name: &str,
    expert: Option<u32>,
    buffer: StreamingHostBuffer,
) -> Result<StreamingResourceObservation, StreamingError> {
    if raw_ctx.is_null() {
        return Err(StreamingError::InvalidArgument("null context".to_string()));
    }
    if !matches!(
        kind,
        StreamingResourceKind::Expert | StreamingResourceKind::Dense
    ) {
        return Err(StreamingError::Unsupported(
            "only expert and dense weight resources register through this API".to_string(),
        ));
    }
    match (kind, expert) {
        (StreamingResourceKind::Expert, Some(value)) => {
            i32::try_from(value).map_err(|_| {
                StreamingError::InvalidArgument("expert id exceeds i32::MAX".to_string())
            })?;
        }
        (StreamingResourceKind::Expert, None) => {
            return Err(StreamingError::InvalidArgument(
                "expert resource requires an expert index".to_string(),
            ));
        }
        (StreamingResourceKind::Dense, Some(_)) => {
            return Err(StreamingError::InvalidArgument(
                "dense resource must not carry an expert index".to_string(),
            ));
        }
        _ => {}
    }
    if resource_id == 0 || generation == 0 {
        return Err(StreamingError::InvalidArgument(
            "resource id and generation must be nonzero".to_string(),
        ));
    }
    let name = CString::new(tensor_name).map_err(|_| {
        StreamingError::InvalidArgument("tensor name contains an interior NUL".to_string())
    })?;
    if model.streaming.borrow().buffers.contains_key(&resource_id) {
        return Err(StreamingError::Duplicate(format!(
            "resource_id {resource_id}"
        )));
    }
    let descriptor = forge_sys::llama_stream_resource_desc {
        resource_id,
        generation,
        byte_size: buffer.len() as u64,
        alignment: buffer.alignment() as u64,
        tensor_name: name.as_ptr(),
        data: buffer.as_slice().as_ptr().cast::<c_void>(),
        expert: expert.map_or(-1, |value| value as i32),
        layer: -1,
        kind: kind.native(),
        access: forge_sys::stream::ACCESS_READ,
        reserved: 0,
    };
    // SAFETY: raw_ctx is live; descriptor points to live CString/buffer for
    // this call; native stores the stable aligned buffer pointer without copy.
    let status = unsafe { forge_sys::llama_context_stream_register_resource(raw_ctx, &descriptor) };
    if status != forge_sys::stream::OK {
        return Err(map_stream_status("register_resource", status, resource_id));
    }
    let observation =
        streaming_resources_impl(raw_ctx, Some(kind))
            .ok()
            .and_then(|mut resources| {
                let index = resources.iter().position(|item| {
                    item.resource_id == resource_id && item.resource_generation == generation
                })?;
                Some(resources.remove(index))
            });
    let Some(observation) = observation else {
        // Should not happen: native registration succeeded, but roll back to
        // avoid an untracked resource if observation lookup failed.
        let reference = forge_sys::llama_stream_resource_ref {
            resource_id,
            generation,
            kind: kind.native(),
            reserved: 0,
        };
        let mut out = forge_sys::llama_stream_bind_result::default();
        // SAFETY: raw context live; rollback best effort.
        let _ = unsafe {
            forge_sys::llama_context_stream_unregister_resource(raw_ctx, &reference, 0, &mut out)
        };
        return Err(StreamingError::Native {
            operation: "resource_observation",
            status: forge_sys::stream::NOT_FOUND,
        });
    };
    model
        .streaming
        .borrow_mut()
        .buffers
        .insert(resource_id, StoredStreamBuffer { buffer });
    Ok(observation)
}

pub(crate) fn unregister_resource_impl(
    raw_ctx: *mut forge_sys::llama_context,
    model: &Rc<ModelInner>,
    kind: StreamingResourceKind,
    resource_id: u64,
    resource_generation: u64,
    expected_binding_generation: u64,
) -> Result<StreamingBindOutcome, StreamingError> {
    if raw_ctx.is_null() {
        return Err(StreamingError::InvalidArgument("null context".to_string()));
    }
    if !matches!(
        kind,
        StreamingResourceKind::Expert | StreamingResourceKind::Dense
    ) {
        return Err(StreamingError::Unsupported(
            "weight unregister supports expert/dense resources; paged KV uses paged_kv_unregister_block"
                .to_string(),
        ));
    }
    let reference = forge_sys::llama_stream_resource_ref {
        resource_id,
        generation: resource_generation,
        kind: kind.native(),
        reserved: 0,
    };
    let mut out = forge_sys::llama_stream_bind_result::default();
    // SAFETY: raw context live; reference/out are valid for the call.
    let status = unsafe {
        forge_sys::llama_context_stream_unregister_resource(
            raw_ctx,
            &reference,
            expected_binding_generation,
            &mut out,
        )
    };
    if status != forge_sys::stream::OK {
        return Err(map_stream_status(
            "unregister_resource",
            status,
            resource_id,
        ));
    }
    model.streaming.borrow_mut().buffers.remove(&resource_id);
    Ok(parse_bind_result(&out))
}

pub(crate) fn bind_resource_impl(
    raw_ctx: *mut forge_sys::llama_context,
    kind: StreamingResourceKind,
    resource_id: u64,
    resource_generation: u64,
    expected_binding_generation: u64,
) -> Result<StreamingBindOutcome, StreamingError> {
    if raw_ctx.is_null() {
        return Err(StreamingError::InvalidArgument("null context".to_string()));
    }
    if !matches!(
        kind,
        StreamingResourceKind::Expert | StreamingResourceKind::Dense
    ) {
        return Err(StreamingError::Unsupported(
            "bind_resource supports expert/dense resources; paged KV uses paged_kv_set_sequence"
                .to_string(),
        ));
    }
    let reference = forge_sys::llama_stream_resource_ref {
        resource_id,
        generation: resource_generation,
        kind: kind.native(),
        reserved: 0,
    };
    let mut out = forge_sys::llama_stream_bind_result::default();
    // SAFETY: raw context live; reference/out valid for the call.
    let status = unsafe {
        forge_sys::llama_context_stream_bind_resource(
            raw_ctx,
            &reference,
            expected_binding_generation,
            &mut out,
        )
    };
    if status != forge_sys::stream::OK {
        return Err(map_stream_status("bind_resource", status, resource_id));
    }
    Ok(parse_bind_result(&out))
}

pub(crate) fn unbind_resource_impl(
    raw_ctx: *mut forge_sys::llama_context,
    kind: StreamingResourceKind,
    resource_id: u64,
    resource_generation: u64,
    expected_binding_generation: u64,
) -> Result<StreamingBindOutcome, StreamingError> {
    if raw_ctx.is_null() {
        return Err(StreamingError::InvalidArgument("null context".to_string()));
    }
    if !matches!(
        kind,
        StreamingResourceKind::Expert | StreamingResourceKind::Dense
    ) {
        return Err(StreamingError::Unsupported(
            "unbind_resource supports expert/dense resources".to_string(),
        ));
    }
    let reference = forge_sys::llama_stream_resource_ref {
        resource_id,
        generation: resource_generation,
        kind: kind.native(),
        reserved: 0,
    };
    let mut out = forge_sys::llama_stream_bind_result::default();
    // SAFETY: raw context live; reference/out valid for the call.
    let status = unsafe {
        forge_sys::llama_context_stream_unbind_resource(
            raw_ctx,
            &reference,
            expected_binding_generation,
            &mut out,
        )
    };
    if status != forge_sys::stream::OK {
        return Err(map_stream_status("unbind_resource", status, resource_id));
    }
    Ok(parse_bind_result(&out))
}

fn parse_bind_result(raw: &forge_sys::llama_stream_bind_result) -> StreamingBindOutcome {
    StreamingBindOutcome {
        binding_generation: raw.binding_generation,
        bound_count: raw.bound_count,
        replaced_count: raw.replaced_count,
        removed_count: raw.removed_count,
        copied_bytes: raw.copied_bytes,
        released_bytes: raw.released_bytes,
    }
}

pub(crate) fn streaming_resources_impl(
    raw_ctx: *mut forge_sys::llama_context,
    kind: Option<StreamingResourceKind>,
) -> Result<Vec<StreamingResourceObservation>, StreamingError> {
    if raw_ctx.is_null() {
        return Err(StreamingError::InvalidArgument("null context".to_string()));
    }
    let kind_native = kind.map_or(forge_sys::stream::RESOURCE_NONE, |value| value.native());
    // SAFETY: raw context live; pure count query.
    let count = unsafe { forge_sys::llama_context_streaming_resource_count(raw_ctx, kind_native) };
    if count < 0 {
        return Err(map_stream_status("streaming_resource_count", count, 0));
    }
    let mut resources = Vec::with_capacity(count as usize);
    for index in 0..count as u32 {
        let mut raw = forge_sys::llama_stream_resource_info::default();
        // SAFETY: raw context live; out writable.
        let status = unsafe {
            forge_sys::llama_context_streaming_resource_info(raw_ctx, kind_native, index, &mut raw)
        };
        if status != forge_sys::stream::OK {
            return Err(map_stream_status("streaming_resource_info", status, 0));
        }
        resources.push(parse_resource_info(&raw)?);
    }
    Ok(resources)
}

pub(crate) fn expert_fallback_observation_impl(
    raw_ctx: *mut forge_sys::llama_context,
) -> Result<ExpertFallbackObservation, StreamingError> {
    if raw_ctx.is_null() {
        return Err(StreamingError::InvalidArgument(
            "null context for expert fallback observation".to_string(),
        ));
    }
    let mut raw = forge_sys::llama_expert_fallback_state::default();
    // SAFETY: raw context is live for the call; out is valid writable memory.
    let status = unsafe { forge_sys::llama_context_expert_fallback_state(raw_ctx, &mut raw) };
    if status != forge_sys::stream::OK {
        return Err(map_stream_status("expert_fallback_state", status, 0));
    }
    if raw.contract_version != EXPERT_FALLBACK_CONTRACT_VERSION {
        return Err(StreamingError::Unsupported(format!(
            "native expert fallback contract version {} is unsupported (expected {})",
            raw.contract_version, EXPERT_FALLBACK_CONTRACT_VERSION
        )));
    }
    // SAFETY: raw context is live; pure count query.
    let count = unsafe { forge_sys::llama_context_expert_fallback_tensor_count(raw_ctx) };
    if count < 0 {
        return Err(map_stream_status("expert_fallback_tensor_count", count, 0));
    }
    let mut tensors = Vec::with_capacity(count as usize);
    for index in 0..count {
        let mut info = forge_sys::llama_expert_fallback_tensor_info::default();
        // SAFETY: raw context live; index in range; info writable.
        let status = unsafe {
            forge_sys::llama_context_expert_fallback_tensor_info(raw_ctx, index, &mut info)
        };
        if status != forge_sys::stream::OK {
            return Err(map_stream_status("expert_fallback_tensor_info", status, 0));
        }
        let layer = u32::try_from(info.layer).map_err(|_| {
            StreamingError::Unsupported(format!(
                "native expert fallback tensor has invalid layer {}",
                info.layer
            ))
        })?;
        let raw_name = info
            .tensor_name
            .iter()
            .position(|&c| c == 0)
            .map(|len| &info.tensor_name[..len])
            .unwrap_or(&info.tensor_name);
        // SAFETY: c_char bytes sliced only for lossy UTF-8 conversion.
        let tensor_name = String::from_utf8_lossy(unsafe {
            std::slice::from_raw_parts(raw_name.as_ptr().cast::<u8>(), raw_name.len())
        })
        .into_owned();
        tensors.push(ExpertFallbackTensorObservation {
            tensor_name,
            layer,
            slice_bytes: info.slice_bytes,
            bound_experts: info.bound_experts,
            total_experts: info.total_experts,
            fallback_consumptions: info.fallback_consumptions,
            fallback_bytes: info.fallback_bytes,
        });
    }
    Ok(ExpertFallbackObservation {
        contract_version: raw.contract_version,
        total_routed_tensors: raw.total_routed_tensors,
        tracked_tensors: raw.tracked_tensors,
        bound_experts: raw.bound_experts,
        total_experts: raw.total_experts,
        fallback_consumptions: raw.fallback_consumptions,
        fallback_bytes: raw.fallback_bytes,
        tensors,
    })
}

pub(crate) fn streaming_state_impl(
    raw_ctx: *mut forge_sys::llama_context,
) -> Result<StreamingExecutionState, StreamingError> {
    if raw_ctx.is_null() {
        return Err(StreamingError::InvalidArgument("null context".to_string()));
    }
    let mut raw = forge_sys::llama_streaming_state::default();
    // SAFETY: raw context live; out writable.
    let status = unsafe { forge_sys::llama_context_streaming_state(raw_ctx, &mut raw) };
    if status != forge_sys::stream::OK {
        return Err(map_stream_status("streaming_state", status, 0));
    }
    Ok(StreamingExecutionState {
        contract_version: raw.contract_version,
        context_id: raw.context_id,
        execution_generation: raw.execution_generation,
        model_binding_generation: raw.model_binding_generation,
        inflight: raw.inflight != 0,
        synchronized: raw.synchronized != 0,
        active_windows: raw.active_windows,
        registered_expert_resources: raw.registered_expert_resources,
        bound_expert_resources: raw.bound_expert_resources,
        registered_dense_resources: raw.registered_dense_resources,
        bound_dense_resources: raw.bound_dense_resources,
        paged_registered_blocks: raw.paged_registered_blocks,
        paged_active_sequences: raw.paged_active_sequences,
        total_expert_consumptions: raw.total_expert_consumptions,
        total_dense_consumptions: raw.total_dense_consumptions,
        paged_block_reads: raw.paged_block_reads,
        paged_token_writes: raw.paged_token_writes,
        last_table_generation: raw.last_table_generation,
        total_copy_bytes: raw.total_copy_bytes,
    })
}

pub(crate) fn streaming_resource_bytes_impl(
    model: &Rc<ModelInner>,
    resource_id: u64,
) -> Result<Vec<u8>, StreamingError> {
    let store = model.streaming.borrow();
    let Some(stored) = store.buffers.get(&resource_id) else {
        return Err(StreamingError::NotFound(format!(
            "resource_id {resource_id}"
        )));
    };
    Ok(stored.buffer.as_slice().to_vec())
}
