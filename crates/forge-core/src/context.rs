//! Safe execution contexts over `llama_context`.
//!
//! A [`Context`] owns one native context plus a share of its [`Model`],
//! so the model always outlives every context built from it. Build a
//! [`Batch`], [`decode`](Context::decode) it, read
//! [`Logits`] (or [`Embeddings`] from an embeddings context).
//!
//! [`ContextOptions`] is `#[non_exhaustive]` and exposes the low-level
//! context/batch controls: sizing (`n_ctx`, `n_batch`, `n_ubatch`,
//! `n_seq_max`, output caps), threading, KV cache dtypes,
//! embeddings/pooling/attention selection, and the advisory
//! `offload_kqv`/`op_offload` flags. Sequence surgery lives on the
//! borrowed [`Memory`] handle and byte-oriented
//! snapshots on the `export/import_state` methods. Every
//! numeric sanitize upstream performs (context padding, batch
//! clamping, pooling/attention resolution) is queried back after `open`
//! and reported honestly — [`Context`] never trusts the request.
//!
//! [`decode`](Context::decode) refuses up front what upstream cannot
//! take safely: empty batches, batches larger than the effective
//! `n_batch` (upstream aborts), batches larger than the effective
//! `n_ubatch` under non-causal attention (upstream aborts), and
//! sequence ids outside the effective `n_seq_max` (unless unified KV
//! defers sequence validation to upstream — except on DeepSeek-V4,
//! whose memory keeps per-sequence streams even when unified, so the
//! `n_seq_max` bound holds there too). Token ranges,
//! position consecutiveness, and KV capacity stay upstream's domain and
//! map to [`Error::decode`] — nothing is hidden or retried.
//!
//! Like all ForgeCore handles, `Context` is `!Send + !Sync` and frees
//! its native context on drop.

use crate::batch::{Batch, SeqId};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::expert::ExpertObserverState;
use crate::gpu::safety::{
    self, GpuContextSafetyObservation, GpuFailure, GpuFailureCause, GpuFailureCounters,
    GpuFailureSource, GpuRecoveryRequirement, GpuScopeHealth,
};
use crate::gpu::{GpuDeviceId, GpuError, GpuEvent, GpuResourceFence, GpuRuntime};
use crate::memory::{
    Memory, MemoryMutationIntegrityObservation, MemoryMutationPolicy, SeqState, State,
    PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION,
};
use crate::model::{Model, ModelInner, TensorMappingInfo};
use crate::residency::ContextLifetimeState;
use crate::streaming::StreamingObserverState;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_void};
use std::rc::Rc;
use std::time::Instant;

mod dispatch;
mod expert;
mod gpu_expert;
mod gpu_paged_kv;
mod paged_kv;
mod staging;
mod streaming;
mod trace;

pub use dispatch::{
    NodeDispatchBackend, NodeDispatchEvent, NodeDispatchOptions, NodeDispatchSource,
    NodeDispatchSummary, NodeSamplingStrategy, MAX_NODE_DISPATCH_CACHE, MAX_NODE_DISPATCH_EVENTS,
    MAX_NODE_DISPATCH_SAMPLE_PAGES,
};
pub use staging::{GraphPhase, StagedLayerInfo, StagedTensorInfo, StagingLifecycleState};
pub use trace::{
    ContextTraceOptions, ExpertRoutingObservation, ExpertRoutingOptions, ExpertRoutingSummary,
    TraceCompletion, TraceEvent, TracePhase, TraceSummary,
};

use dispatch::DispatchState;
use trace::{trace_callback, TraceState};

/// Pooled-embedding mode (upstream `llama_pooling_type`).
///
/// `Unspecified` (the default) resolves to the model default, or
/// `None` when the model has none. Pooling only produces output on
/// embeddings contexts; on other contexts it is accepted and ignored.
/// `Rank` attaches a classifier head whose per-sequence rows hold
/// [`Model::n_cls_out`](crate::model::Model::n_cls_out) floats instead
/// of [`Model::n_embd_out`](crate::model::Model::n_embd_out).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PoolingType {
    /// Resolve from the model (or `None`). The default.
    #[default]
    Unspecified,
    /// No pooling: per-token outputs only.
    None,
    /// Mean-pool token rows per sequence.
    Mean,
    /// First-token (CLS) row per sequence.
    Cls,
    /// Last-token row per sequence.
    Last,
    /// Classifier-head ranks per sequence.
    Rank,
}

impl PoolingType {
    fn as_native(self) -> c_int {
        match self {
            Self::Unspecified => forge_sys::pooling_type::UNSPECIFIED,
            Self::None => forge_sys::pooling_type::NONE,
            Self::Mean => forge_sys::pooling_type::MEAN,
            Self::Cls => forge_sys::pooling_type::CLS,
            Self::Last => forge_sys::pooling_type::LAST,
            Self::Rank => forge_sys::pooling_type::RANK,
        }
    }

    /// Map a resolved upstream value back. Unknown values (only
    /// reachable via a corrupt model default) behave like `None`:
    /// upstream's output switch matches no arm and extracts nothing.
    fn from_native(value: c_int) -> Self {
        match value {
            forge_sys::pooling_type::MEAN => Self::Mean,
            forge_sys::pooling_type::CLS => Self::Cls,
            forge_sys::pooling_type::LAST => Self::Last,
            forge_sys::pooling_type::RANK => Self::Rank,
            _ => Self::None,
        }
    }
}

/// Attention masking (upstream `llama_attention_type`).
///
/// `Unspecified` (the default) resolves to the model default (causal
/// unless the model says otherwise). `NonCausal` additionally requires
/// every decoded batch to fit in one micro-batch (`n_tokens <=
/// n_ubatch`); upstream aborts otherwise, so [`decode`](Context::decode)
/// enforces it up front.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AttentionType {
    /// Resolve from the model. The default.
    #[default]
    Unspecified,
    /// Causal (autoregressive) masking.
    Causal,
    /// Non-causal (bidirectional) masking.
    NonCausal,
}

impl AttentionType {
    fn as_native(self) -> c_int {
        match self {
            Self::Unspecified => forge_sys::attention_type::UNSPECIFIED,
            Self::Causal => forge_sys::attention_type::CAUSAL,
            Self::NonCausal => forge_sys::attention_type::NON_CAUSAL,
        }
    }
}

/// Flash-attention selection (upstream `llama_flash_attn_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FlashAttnType {
    /// Upstream default: enabled except where unsupported.
    #[default]
    Auto,
    /// Never use flash attention.
    Disabled,
    /// Always use flash attention (required for tensor-split models
    /// and quantized V caches; upstream fails context creation
    /// otherwise).
    Enabled,
}

impl FlashAttnType {
    fn as_native(self) -> c_int {
        match self {
            Self::Auto => forge_sys::flash_attn_type::AUTO,
            Self::Disabled => forge_sys::flash_attn_type::DISABLED,
            Self::Enabled => forge_sys::flash_attn_type::ENABLED,
        }
    }
}

/// Context creation options. `#[non_exhaustive]` so future phases can
/// add fields without breaking callers.
///
/// Every field defaults to the pre-P4 behavior: causal decoder
/// context, upstream batch sizing and thread lockstep. Requested
/// values are sanitized by upstream at init (context padding, batch
/// clamping, pooling/attention resolution); the effective values are
/// queried back and exposed on [`Context`].
///
/// Deliberately absent (kept at upstream defaults): RoPE/YaRN tuning,
/// recurrent rollback snapshots, MTP context type, SWA sizing and
/// full-cache selection, performance counters (P7), callbacks, and
/// backend sampler chains. See the P4/P5 engineering reports for the
/// per-field rationale.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct ContextOptions {
    /// Context (KV) length. `0` selects the model's training length;
    /// any other value is used verbatim, then padded up to a multiple
    /// of 256 and rounded to a multiple of `n_seq_max` by upstream.
    pub n_ctx: u32,
    /// Worker thread count for generation. Must be at least 1. The
    /// default favors determinism over throughput; RAMforge will set
    /// production counts.
    pub n_threads: u32,
    /// Logical maximum batch size for [`decode`](Context::decode).
    /// Must be at least 1 (upstream aborts while opening a context
    /// with `n_batch == 0`). Under causal attention upstream clamps
    /// this to the context length.
    pub n_batch: u32,
    /// Physical micro-batch size; larger batches are split internally.
    /// `0` selects `n_batch` (upstream rule). Under non-causal
    /// attention every batch must fit in one micro-batch.
    pub n_ubatch: u32,
    /// Maximum distinct sequences per batch (`0` behaves as 1;
    /// upstream refuses values above 256 with a creation failure).
    /// The context length is rounded to a multiple of this value.
    pub n_seq_max: u32,
    /// Worker thread count for batch processing. `0` (the default)
    /// follows `n_threads`, preserving the historical lockstep; any
    /// other value must be at least 1 and is used verbatim.
    pub n_threads_batch: u32,
    /// Graph-sizing hint: maximum outputs per micro-batch (`0`, the
    /// default, selects `n_batch`). Exceeding it only costs a
    /// re-reserve, never an error.
    pub n_outputs_max: u32,
    /// Graph-sizing hint: maximum outputs per sequence (`0` selects
    /// `n_outputs_max`).
    pub n_outputs_max_per_seq: u32,
    /// Advisory: allow the KQV ops (including KV cache buffers) to use
    /// GPU placement when a GPU is available. Upstream default `true`;
    /// a no-op on CPU-only systems (there is nothing to place) and
    /// never a refusal: this flag permits GPU use, it does not request
    /// GPU execution, so the P3 no-silent-fallback rule does not apply.
    pub offload_kqv: bool,
    /// Advisory: allow the scheduler to move host-weight ops onto a
    /// capable device. Same no-op-on-CPU semantics as `offload_kqv`.
    pub op_offload: bool,
    /// Use one unified KV buffer across input sequences instead of a
    /// per-sequence split. Required for coupled batches (one token
    /// shared across sequences); without it upstream fails such
    /// batches with a native error. Also lifts sequence-id validation
    /// to the native 256-sequence bound (enforced by upstream, since
    /// the constant lives in an internal header ForgeCore does not
    /// duplicate) and reports the full context length per sequence.
    pub kv_unified: bool,
    /// Extract embeddings alongside logits (see [`Embeddings`]).
    /// Embedding-*input* batches decode on any context; this flag only
    /// controls embedding *output* extraction.
    pub embeddings: bool,
    /// Pooled-embedding mode for embedding outputs.
    pub pooling: PoolingType,
    /// Attention masking.
    pub attention: AttentionType,
    /// Flash-attention selection.
    pub flash_attn: FlashAttnType,
    /// Data type for the K cache. Upstream default `F16`.
    /// Combinations upstream cannot build fail context creation
    /// (MLA/DeepSeek-V4 models require K and V to match; a quantized V
    /// cache requires flash attention; quantized block sizes must
    /// divide the head dimensions). Recurrent (Mamba/RWKV)
    /// architectures force `F32` regardless of these fields (verified
    /// in the native memory factory). There is no native getter for
    /// the effective types; the applied width shows up in
    /// [`Context::state_size`].
    pub type_k: DType,
    /// Data type for the V cache. See [`ContextOptions::type_k`].
    pub type_v: DType,
    /// Opt-in bounded graph eval tracing. `None` preserves the original
    /// execution path with no callback installed.
    pub trace: Option<ContextTraceOptions>,
    /// Opt-in read-only expert-routing observation. CPU model execution only;
    /// see [`ExpertRoutingOptions`].
    pub routing: Option<ExpertRoutingOptions>,
    /// Opt-in R11.7 native external paged-KV execution mode.
    ///
    /// When true the native context creates a metadata-only KV cache and
    /// requires externally supplied paged host blocks plus per-sequence block
    /// tables before decode. The default false preserves the ordinary
    /// contiguous native KV cache and all R11.6 copy-bridge APIs.
    pub paged_kv: bool,
    /// Native device cache budget in bytes for routed experts kept in host
    /// memory (`0` disables the cache). Native allocates this cache on the
    /// device(s) that own the host-resident MoE layers and reports it in the
    /// context memory breakdown as context bytes. Useful only with a MoE
    /// model whose routed expert tensors remain host-resident.
    pub moe_cache_size: usize,
    /// Share (`0.0..=1.0`) of MoE cache misses computed on the CPU instead of
    /// uploaded to the device. `0.0` uploads every miss. Requires
    /// `moe_cache_size > 0`.
    pub moe_cache_cpu_share: f32,
}

impl Default for ContextOptions {
    fn default() -> Self {
        Self {
            n_ctx: 0,
            n_threads: 1,
            // Upstream defaults, mirrored so default options keep
            // passing upstream exactly what plain opens always have.
            n_batch: 2048,
            n_ubatch: 512,
            n_seq_max: 1,
            n_threads_batch: 0,
            n_outputs_max: 0,
            n_outputs_max_per_seq: 1,
            offload_kqv: true,
            op_offload: true,
            kv_unified: false,
            embeddings: false,
            pooling: PoolingType::Unspecified,
            attention: AttentionType::Unspecified,
            flash_attn: FlashAttnType::Auto,
            type_k: DType::F16,
            type_v: DType::F16,
            trace: None,
            routing: None,
            paged_kv: false,
            moe_cache_size: 0,
            moe_cache_cpu_share: 0.0,
        }
    }
}

/// Owned logits for one decoded output position.
///
/// An **owned copy**: `values` holds exactly `n_vocab` `f32`s copied
/// out of the native buffer, so later decodes cannot invalidate it.
#[derive(Debug, Clone)]
pub struct Logits {
    values: Vec<f32>,
    n_vocab: usize,
}

impl Logits {
    /// Logit values, one per vocabulary id.
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Vocabulary dimension (always equals `values().len()`).
    pub fn n_vocab(&self) -> usize {
        self.n_vocab
    }
}

/// Owned embedding row for one decoded output.
///
/// An **owned copy** like [`Logits`]: per-token rows hold `n_embd_out`
/// floats; pooled per-sequence rows hold `n_embd_out` floats, or
/// `n_cls_out` floats under [`PoolingType::Rank`].
#[derive(Debug, Clone)]
pub struct Embeddings {
    values: Vec<f32>,
    width: usize,
}

impl Embeddings {
    /// Embedding values for the requested token or sequence.
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Row width (always equals `values().len()`).
    pub fn width(&self) -> usize {
        self.width
    }
}

/// Version of the additive provider operation observation contract used by
/// [`Context::decode_observed`] and [`Context::synchronize_observed`].
pub const CONTEXT_OPERATION_OBSERVATION_CONTRACT_VERSION: u32 = 1;

/// Source of a measured context-operation timing field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ContextTimingSource {
    /// Measured with forgeCORE's wrapper clock around the provider/native call.
    /// This is not a CUDA event or kernel-level timer.
    ForgeCoreWrapperClock,
}

/// Provider-observed timing for one [`Context::decode_observed`] call.
///
/// `decode_total_ns` spans the complete wrapper call: batch validation,
/// preflight/safety checks, optional trace/observer setup, the native
/// `llama_decode` call, error mapping and any quarantine bookkeeping.
/// `native_decode_call_ns` is measured around the native call when it was
/// actually invoked and is `None` when validation rejected the request before
/// the native call. Fields the provider cannot isolate in this operation are
/// explicitly `None`, never inferred or fabricated as zero:
/// - `batch_build_ns`: batches are built separately with [`crate::BatchBuilder`];
/// - `logits_copy_ns`: logits are copied by [`Context::logits`], not decode;
/// - `native_synchronize_ns`: [`Context::decode`] does not synchronize; call
///   [`Context::synchronize_observed`] for a separately observed sync.
///
/// Consequently, for every returned measurement,
/// `native_decode_call_ns.unwrap_or(0) <= decode_total_ns`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecodeTiming {
    pub contract_version: u32,
    /// Complete wrapper wall time for this decode call.
    pub decode_total_ns: u64,
    /// Native `llama_decode` call interval when the native call was invoked.
    pub native_decode_call_ns: Option<u64>,
    /// Always `None` here: decode does not invoke the native synchronize API.
    pub native_synchronize_ns: Option<u64>,
    /// Always `None` here: logits are copied by [`Context::logits`].
    pub logits_copy_ns: Option<u64>,
    /// Always `None` here: input batches are pre-built by [`crate::BatchBuilder`].
    pub batch_build_ns: Option<u64>,
    /// Measurement source for the populated fields.
    pub source: ContextTimingSource,
}

/// Timing and immediate post-operation safety state for one
/// [`Context::decode_observed`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecodeObservation {
    pub contract_version: u32,
    pub timing: DecodeTiming,
    /// Safety snapshot captured immediately after the call returns, including
    /// any quarantine/failure caused by this decode.
    pub safety: GpuContextSafetyObservation,
    /// True when the decode succeeded; mirrors the `Ok`/`Err` result.
    pub succeeded: bool,
}

/// Error returned by [`Context::decode_observed`] together with the structured
/// observation captured at the same operation boundary. Consumers can decide
/// quarantine/recovery from `observation.safety` without a second native call.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecodeFailure {
    pub error: Error,
    pub observation: DecodeObservation,
}

impl std::fmt::Display for DecodeFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.error, formatter)
    }
}

impl std::error::Error for DecodeFailure {}

/// Observed result of [`Context::synchronize_observed`].
///
/// `synchronize_performed` is false when the context was already quarantined
/// and the wrapper skipped the native void synchronize call. On a healthy
/// context `native_synchronize_call_ns` is `Some`, `synchronize_total_ns`
/// covers the complete wrapper call, and `safety` is captured immediately
/// afterward. Native `llama_synchronize` returns no status; any failure is
/// surfaced through the safety observation rather than being fabricated.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SynchronizeObservation {
    pub contract_version: u32,
    pub synchronize_performed: bool,
    pub synchronize_total_ns: u64,
    pub native_synchronize_call_ns: Option<u64>,
    pub source: ContextTimingSource,
    pub safety: GpuContextSafetyObservation,
}

#[derive(Default)]
struct DecodeTimingAccumulator {
    native_call_ns: Option<u64>,
}

fn elapsed_wrapper_ns(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// One buffer-type entry from the native context memory breakdown.
///
/// `model_bytes`, `context_bytes`, and `compute_bytes` are disjoint within the
/// entry. Entries may share a device; do not sum across buffer types without
/// understanding that the native breakdown is grouped by buffer type, not a
/// unique physical allocation ledger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferMemory {
    pub buffer_type: String,
    pub device_name: String,
    pub model_bytes: u64,
    pub context_bytes: u64,
    pub compute_bytes: u64,
}

impl BufferMemory {
    pub fn total_bytes(&self) -> u64 {
        self.model_bytes
            .saturating_add(self.context_bytes)
            .saturating_add(self.compute_bytes)
    }
}

struct ContextSafety {
    failure: Option<GpuFailure>,
    failures: u64,
    operations_retained: u64,
    resources_quarantined: u64,
}

/// Architectures routed to the DSV4 memory class in the pinned native
/// factory. `deepseek41` is a target-added architecture that inherits
/// `llama_model_deepseek4::create_memory` and the same strict per-sequence
/// `n_seq_max` asserts, so it shares the detection branch with `deepseek4`.
fn uses_dsv4_memory_class(architecture: &str) -> bool {
    matches!(architecture, "deepseek4" | "deepseek41")
}

/// Effective unified-KV mode after the native context constructor resolves
/// target model-class requirements. `hy_v4_flash` forces a unified cache when
/// the request leaves it split and `n_seq_max > 1`; every other architecture
/// keeps the requested value.
fn resolved_kv_unified(requested: bool, architecture: &str, n_seq_max: u32) -> bool {
    requested || (architecture == "hy_v4_flash" && n_seq_max > 1)
}

/// An owned libllama execution context bound to one [`Model`].
pub struct Context {
    raw: *mut forge_sys::llama_context,
    context_id: u64,
    safety: RefCell<ContextSafety>,
    // Shared model handle: keeps the native model alive while any
    // context exists. Never read, only kept alive (Drop order frees
    // the context first, then releases this share).
    #[allow(dead_code)]
    model: Rc<ModelInner>,
    // Effective values, queried back from upstream at `open` (never
    // trusted from the request).
    n_ctx: u32,
    n_ctx_seq: u32,
    n_batch: u32,
    n_ubatch: u32,
    n_seq_max: u32,
    n_vocab: u32,
    n_threads: u32,
    n_threads_batch: u32,
    causal_attn: bool,
    pooling: PoolingType,
    kv_unified: bool,
    // DeepSeek-V4/V4.1 memory detection (read once at `open` from the
    // `general.architecture` metadata): the DSV4 memory class forces
    // per-sequence inner streams even when unified and asserts `seq <
    // n_seq_max` on every sequence op, so the unified relaxation of
    // sequence-id validation never applies to it.
    dsv4_memory: bool,
    architecture: String,
    kv_type_k: DType,
    kv_type_v: DType,
    flash_attn: FlashAttnType,
    n_embd_out: u32,
    n_cls_out: u32,
    // Native parallel-sequence limit (unified seq-id bound) and
    // whether position shifts are legal on this model (refused on
    // multi-position MROPE/IMROPE models, where upstream aborts).
    max_parallel_seqs: u32,
    shift_allowed: bool,
    trace: Option<Box<TraceState>>,
    model_instance_id: u64,
    model_raw: *const forge_sys::llama_model,
    model_mappings: BTreeMap<String, TensorMappingInfo>,
    dispatch: Option<Box<DispatchState>>,
    expert_observer: Option<Box<ExpertObserverState>>,
    streaming_observer: Option<Box<StreamingObserverState>>,
    gpu_expert_observer: Option<Box<crate::gpu::expert_demand::GpuExpertObserverState>>,
    paged_kv_enabled: bool,
    paged_kv_state: Option<Box<paged_kv::PagedKvExecution>>,
    gpu_expert_streaming: Option<Rc<RefCell<crate::gpu::expert::ContextGpuExpertStreaming>>>,
    gpu_paged_kv: Option<Box<gpu_paged_kv::ContextGpuPagedKv>>,
    memory_mutation_rejections: Rc<Cell<u64>>,
    cuda_event_runtime_epoch: Cell<Option<u64>>,
}

impl Context {
    /// Retain all Rust-side native observer/store state and the model share
    /// until process exit. Used only when teardown cannot prove the native
    /// context is quiescent or a native observer/resource cleanup call failed;
    /// dropping these states would leave dangling callback/resource pointers in
    /// native objects.
    fn leak_unsafe_teardown_state(&mut self) {
        if let Some(state) = self.trace.take() {
            std::mem::forget(state);
        }
        if let Some(state) = self.dispatch.take() {
            std::mem::forget(state);
        }
        if let Some(state) = self.expert_observer.take() {
            std::mem::forget(state);
        }
        if let Some(state) = self.streaming_observer.take() {
            std::mem::forget(state);
        }
        if let Some(state) = self.gpu_expert_observer.take() {
            std::mem::forget(state);
        }
        if let Some(state) = self.gpu_expert_streaming.take() {
            std::mem::forget(state);
        }
        if let Some(state) = self.gpu_paged_kv.take() {
            std::mem::forget(state);
        }
        if let Some(state) = self.paged_kv_state.take() {
            // Native paged-KV registration stores raw pointers into these
            // aligned host block allocations; retain them with the leaked
            // native context until process exit.
            std::mem::forget(state);
        }
        let model_share = Rc::clone(&self.model);
        std::mem::forget(model_share);
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        if self.is_destroy_quarantined() {
            // Never synchronize, clean up observers/stores, or free the
            // native context while GPU completion is uncertain. Leak the
            // native observer allocations, attached GPU stores and one model
            // share until process exit so field destructors cannot free
            // anything referenced by the leaked native context.
            self.leak_unsafe_teardown_state();
            return;
        }
        // A successful decode leaves the native execution lease held until an
        // explicit synchronize (usually via logits/embeddings). Complete it
        // while every Rust observer/handler/store is still alive so teardown
        // cleanup cannot race in-flight native work, and so native observer
        // clear / resource unregister calls see a quiescent context. This can
        // cancel active callback windows through their still-live handlers.
        // SAFETY: raw is a live context, not quarantined, and exclusively
        // borrowed by Drop.
        unsafe { forge_sys::llama_synchronize(self.raw) };
        if self.is_destroy_quarantined() {
            // Teardown synchronization can invoke expert release callbacks;
            // if that latched a quarantine (for example an incomplete binding
            // rollback), retain every native/Rust owner instead of mutating or
            // freeing resources referenced by the uncertain native state.
            self.leak_unsafe_teardown_state();
            return;
        }
        let mut native_clear_failed = false;
        if self.expert_observer.is_some()
            || self.streaming_observer.is_some()
            || self.gpu_expert_observer.is_some()
        {
            // SAFETY: raw is live and quiescent; callback state is still alive.
            let rc = unsafe {
                forge_sys::llama_context_set_expert_demand_observer(self.raw, std::ptr::null())
            };
            if rc != forge_sys::expert::OK {
                native_clear_failed = true;
            }
        }
        if native_clear_failed {
            self.leak_unsafe_teardown_state();
            return;
        }
        // Drop the CUDA demand observer state (handler and store Rc clone)
        // only after native clear succeeded.
        self.gpu_expert_observer = None;
        if self.dispatch.is_some() {
            // SAFETY: raw is live and quiescent; dispatch state is still alive.
            let rc = unsafe {
                forge_sys::llama_context_set_node_dispatch_observer(
                    self.raw,
                    None,
                    std::ptr::null_mut(),
                )
            };
            if rc != 0 {
                self.leak_unsafe_teardown_state();
                return;
            }
        }
        if let Some(state) = &self.gpu_expert_streaming {
            let cleanup_ok = match state.try_borrow_mut() {
                Ok(mut state) => state.cleanup(self.raw).is_ok(),
                Err(_) => false,
            };
            if !cleanup_ok {
                // Never release backing payloads when native unbind/unregister
                // could not be proven; retain the context/model/store state.
                self.leak_unsafe_teardown_state();
                return;
            }
        }
        self.gpu_expert_streaming = None;
        self.model
            .release_gpu_expert_streaming_owner(self.context_id);
        if self.gpu_paged_kv.is_some() {
            // SAFETY: raw is live until llama_free below and already
            // synchronized above; native paged-KV work is quiescent.
            unsafe { forge_sys::llama_synchronize(self.raw) };
            self.gpu_paged_kv = None;
        }
        // SAFETY: raw came from a successful init, is freed exactly once;
        // the shared model outlives us via the Rc below (Drop runs before
        // fields are released).
        unsafe { forge_sys::llama_free(self.raw) };
    }
}

impl Context {
    fn uses_gpu(&self) -> bool {
        self.model.gpu_capable || self.gpu_expert_streaming.is_some() || self.gpu_paged_kv.is_some()
    }

    fn attached_gpu_quarantined(&self) -> bool {
        if let Some(state) = self.gpu_paged_kv.as_deref() {
            if state.safety_observation().health != GpuScopeHealth::Healthy {
                return true;
            }
        }
        if let Some(cell) = &self.gpu_expert_streaming {
            match cell.try_borrow() {
                Ok(state) => {
                    if state.safety_observation().health != GpuScopeHealth::Healthy {
                        return true;
                    }
                }
                Err(_) => return true,
            }
        }
        false
    }

    fn is_destroy_quarantined(&self) -> bool {
        if self.safety.borrow().failure.is_some() {
            return true;
        }
        if !self.uses_gpu() {
            return false;
        }
        self.model.is_quarantined()
            || safety::process_restart_required()
            || self.attached_gpu_quarantined()
    }

    fn ensure_usable(&self) -> Result<()> {
        if self.safety.borrow().failure.is_some() {
            return Err(Error::context(
                "context is quarantined after a native execution failure; restart the process",
            ));
        }
        if self.uses_gpu()
            && (self.model.is_quarantined()
                || safety::process_restart_required()
                || self.attached_gpu_quarantined())
        {
            return Err(Error::context(
                "context/model GPU safety state is quarantined; restart the process",
            ));
        }
        Ok(())
    }

    pub(crate) fn ensure_gpu_usable(&self) -> std::result::Result<(), GpuError> {
        self.ensure_usable().map_err(|error| {
            GpuError::DeviceUnavailable(format!("context is quarantined: {error}"))
        })
    }

    fn context_cuda_device_ordinals(
        &self,
    ) -> std::result::Result<std::collections::BTreeSet<u32>, GpuError> {
        let entries = self.memory_breakdown().map_err(|error| {
            GpuError::DeviceUnavailable(format!("context memory breakdown unavailable: {error}"))
        })?;
        let mut ordinals = std::collections::BTreeSet::new();
        for entry in entries {
            let name = entry.device_name.trim();
            if name.len() < 5 || !name[..4].eq_ignore_ascii_case("CUDA") {
                continue;
            }
            let digits: String = name[4..]
                .chars()
                .take_while(|character| character.is_ascii_digit())
                .collect();
            if digits.is_empty() {
                continue;
            }
            if let Ok(ordinal) = digits.parse::<u32>() {
                ordinals.insert(ordinal);
            }
        }
        Ok(ordinals)
    }

    /// Validate R12.0 event runtime/device ownership before invoking native
    /// ggml CUDA event interop so mismatched handles fail closed with a typed
    /// error and never quarantine an otherwise healthy context.
    fn validate_context_cuda_device(
        &self,
        runtime_epoch: u64,
        device_info: &crate::gpu::GpuDeviceInfo,
    ) -> std::result::Result<(), GpuError> {
        // A CUDA-enabled native build can expose a CUDA scheduler compute
        // entry in memory_breakdown even for a CPU-loaded model/context. The
        // explicit context capability gate keeps CPU contexts on the documented
        // Unsupported path instead of treating them as CUDA contexts.
        if !self.uses_gpu() {
            return Err(GpuError::Unsupported(
                "context is not a CUDA-backed GPU context; R13 event interop is unsupported"
                    .to_string(),
            ));
        }
        let ordinals = self.context_cuda_device_ordinals()?;
        if ordinals.is_empty() {
            return Err(GpuError::Unsupported(
                "context has no CUDA backend exposing R13 event interop (patch 0012)".to_string(),
            ));
        }
        if ordinals.len() > 1 {
            return Err(GpuError::Unsupported(format!(
                "context spans multiple CUDA devices {ordinals:?}; only single-CUDA-device event interop is supported"
            )));
        }
        let expected = *ordinals.iter().next().expect("one CUDA ordinal");
        if device_info.backend != crate::gpu::GpuBackend::Cuda {
            return Err(GpuError::InvalidArgument(format!(
                "cuda event device {} is not a CUDA device",
                device_info.id.index()
            )));
        }
        if device_info.ordinal != expected {
            return Err(GpuError::InvalidArgument(format!(
                "cuda event device ordinal {} does not match context CUDA device ordinal {expected}",
                device_info.ordinal
            )));
        }
        if let Some(bound) = self.cuda_event_runtime_epoch.get() {
            if bound != runtime_epoch {
                return Err(GpuError::InvalidArgument(
                    "cuda event belongs to a different R12.0 GPU runtime than this context"
                        .to_string(),
                ));
            }
        } else {
            self.cuda_event_runtime_epoch.set(Some(runtime_epoch));
        }
        Ok(())
    }

    fn mark_quarantined(&self, failure: GpuFailure) {
        {
            let mut safety = self.safety.borrow_mut();
            if safety.failure.is_none() {
                safety.failure = Some(failure.clone());
                safety.failures = safety.failures.saturating_add(1);
            }
        }
        self.model.mark_context_quarantined(&failure);
        safety::latch_process(&failure, 0, 0);
    }

    /// Bounded operation-safety observation for this context. Read-only and
    /// available after quarantine.
    pub fn safety_observation(&self) -> GpuContextSafetyObservation {
        let own = self.safety.borrow();
        let model_failure = self.model.safety.borrow().failure.clone();
        let process = safety::process_safety_observation();
        let paged = self
            .gpu_paged_kv
            .as_deref()
            .map(|state| state.safety_observation());
        let expert = self
            .gpu_expert_streaming
            .as_ref()
            .and_then(|cell| cell.try_borrow().ok())
            .map(|state| state.safety_observation());
        let gpu_scopes = paged
            .as_ref()
            .map_or(0, |obs| u32::from(obs.health != GpuScopeHealth::Healthy))
            + expert
                .as_ref()
                .map_or(0, |obs| u32::from(obs.health != GpuScopeHealth::Healthy));
        let gpu_affected = self.uses_gpu()
            && (model_failure.is_some() || process.restart_required || gpu_scopes > 0);
        let quarantined = own.failure.is_some() || gpu_affected;
        let failure = own
            .failure
            .clone()
            .or(model_failure)
            .or_else(|| {
                process
                    .restart_required
                    .then(|| paged.as_ref().and_then(|o| o.failure.clone()))
                    .flatten()
            })
            .or_else(|| {
                process
                    .restart_required
                    .then_some(process.failure)
                    .flatten()
            })
            .or_else(|| paged.as_ref().and_then(|o| o.failure.clone()))
            .or_else(|| expert.as_ref().and_then(|o| o.failure.clone()));
        GpuContextSafetyObservation {
            contract_version: safety::GPU_SAFETY_CONTRACT_VERSION,
            context_id: self.context_id,
            health: if quarantined {
                GpuScopeHealth::Quarantined
            } else {
                GpuScopeHealth::Healthy
            },
            recovery: if quarantined {
                GpuRecoveryRequirement::ProcessRestart
            } else {
                GpuRecoveryRequirement::None
            },
            fault_epoch: failure
                .as_ref()
                .map(|failure| failure.fault_epoch)
                .unwrap_or(0),
            failure,
            quarantined_gpu_scopes: gpu_scopes,
            can_decode: !quarantined,
            can_destroy_cleanly: !quarantined,
            counters: GpuFailureCounters {
                failures_observed: own.failures,
                operations_retained: own.operations_retained,
                resources_quarantined: own.resources_quarantined,
            },
        }
    }

    /// Create a context for `model` with explicit [`ContextOptions`].
    ///
    /// Returns [`Error`] for invalid options (`n_threads == 0`,
    /// `n_batch == 0`, unrepresentable thread counts) or when upstream
    /// refuses the configuration (exhausted memory, `n_seq_max > 256`,
    /// tensor-split without flash attention, ...).
    pub fn open(model: &Model, options: &ContextOptions) -> Result<Self> {
        if options.n_threads == 0 {
            return Err(Error::invalid("context n_threads must be at least 1"));
        }
        if options.n_batch == 0 {
            // Not a native failure: upstream aborts inside the
            // constructor (assert on the output sizing), so this must
            // never reach the native call.
            return Err(Error::invalid("context n_batch must be at least 1"));
        }
        if !options.moe_cache_cpu_share.is_finite()
            || !(0.0..=1.0).contains(&options.moe_cache_cpu_share)
        {
            return Err(Error::invalid(
                "context moe_cache_cpu_share must be finite and in 0.0..=1.0",
            ));
        }
        if options.moe_cache_size == 0 && options.moe_cache_cpu_share != 0.0 {
            return Err(Error::invalid(
                "context moe_cache_cpu_share requires moe_cache_size > 0",
            ));
        }
        let model_safety = model.safety_observation();
        if model_safety.health != GpuScopeHealth::Healthy {
            return Err(Error::context(
                "model is quarantined after a GPU safety failure; restart the process",
            ));
        }
        let gpu_capable = model.effective_gpu_layers()? > 0;
        if gpu_capable && safety::process_restart_required() {
            return Err(Error::context(
                "process GPU safety state is quarantined; restart the process before opening a GPU context",
            ));
        }
        let model_instance_id = model.lifetime_state()?.instance_id;
        let n_threads = c_int::try_from(options.n_threads)
            .map_err(|_| Error::invalid("context n_threads too large"))?;
        let threads_batch = if options.n_threads_batch == 0 {
            options.n_threads
        } else {
            options.n_threads_batch
        };
        let n_threads_batch = c_int::try_from(threads_batch)
            .map_err(|_| Error::invalid("context n_threads_batch too large"))?;
        if let Some(routing) = options.routing {
            routing.validate()?;
            if model.effective_gpu_layers()? > 0 {
                return Err(Error::invalid(
                    "expert routing observation currently requires CPU model execution",
                ));
            }
        }
        let trace_enabled = options.trace.is_some();
        let max_events = options.trace.map(|trace| trace.max_events).unwrap_or(1);
        let trace_state = (trace_enabled || options.routing.is_some())
            .then(|| Box::new(TraceState::new(max_events, trace_enabled, options.routing)));
        let trace_ptr = trace_state
            .as_deref()
            .map_or(std::ptr::null_mut(), |state| {
                (state as *const TraceState).cast_mut().cast::<c_void>()
            });
        // SAFETY: default params are valid by construction; the model is
        // live; NULL return (init failure) is checked. The context keeps
        // a share of the model so it cannot outlive it.
        unsafe {
            let mut params = forge_sys::llama_context_default_params();
            params.n_ctx = options.n_ctx;
            params.n_batch = options.n_batch;
            params.n_ubatch = options.n_ubatch;
            params.n_seq_max = options.n_seq_max;
            params.n_outputs_max = options.n_outputs_max;
            params.n_outputs_max_per_seq = options.n_outputs_max_per_seq;
            params.n_threads = n_threads;
            params.n_threads_batch = n_threads_batch;
            params.pooling_type = options.pooling.as_native();
            params.attention_type = options.attention.as_native();
            params.flash_attn_type = options.flash_attn.as_native();
            params.embeddings = options.embeddings;
            params.offload_kqv = options.offload_kqv;
            params.op_offload = options.op_offload;
            params.kv_unified = options.kv_unified;
            params.paged_kv = options.paged_kv;
            params.moe_cache_size = options.moe_cache_size;
            params.moe_cache_cpu_share = options.moe_cache_cpu_share;
            params.type_k = options.type_k.ggml_type();
            params.type_v = options.type_v.ggml_type();
            params.cb_eval = trace_state.as_ref().map(|_| {
                trace_callback
                    as unsafe extern "C" fn(*mut forge_sys::ggml_tensor, bool, *mut c_void) -> bool
            });
            params.cb_eval_user_data = trace_ptr;
            let raw = forge_sys::llama_init_from_model(model.raw(), params);
            if raw.is_null() {
                return Err(Error::context("context creation failed"));
            }
            // Query the effective values back: upstream pads, clamps,
            // and resolves the request, and decode-time validation
            // must use the actuals.
            let n_ctx = forge_sys::llama_n_ctx(raw);
            let n_ctx_seq = forge_sys::llama_n_ctx_seq(raw);
            let n_batch = forge_sys::llama_n_batch(raw);
            let n_ubatch = forge_sys::llama_n_ubatch(raw);
            let n_seq_max = forge_sys::llama_n_seq_max(raw);
            let pooling = PoolingType::from_native(forge_sys::llama_pooling_type(raw));
            let max_parallel_seqs = u32::try_from(forge_sys::llama_max_parallel_sequences())
                .map_err(|_| Error::context("native parallel-sequence limit too large"))?;
            // Multi-position (MROPE/IMROPE) models carry 4 positions per
            // embedding and upstream aborts position shifts there, so
            // `Memory` refuses them up front. The rope family is a pure
            // function of the model weights; anything unrecognized is
            // treated as multi-position only when it matches exactly.
            let rope = forge_sys::llama_model_rope_type(model.raw());
            let shift_allowed =
                rope != forge_sys::rope_type::MROPE && rope != forge_sys::rope_type::IMROPE;
            // DeepSeek-V4/V4.1 detection: target routes both
            // `"deepseek4"` and `"deepseek41"` to the DSV4 memory class
            // in the native factory (with ForgeCore never setting
            // `ctx_type`, the non-MTP branch applies to both), and both
            // keep strict per-sequence `n_seq_max` bounds even when
            // unified. A loaded model always carries a recognized
            // architecture string (the loader throws otherwise), so only
            // exact matches enable the strict bound; anything else keeps
            // the relaxed unified behavior bit-for-bit.
            let architecture = {
                let mut buf = [0u8; 64];
                let len = forge_sys::llama_model_meta_val_str(
                    model.raw(),
                    c"general.architecture".as_ptr(),
                    buf.as_mut_ptr() as *mut c_char,
                    buf.len(),
                );
                let n = usize::try_from(len).unwrap_or(0).min(buf.len());
                String::from_utf8_lossy(&buf[..n]).into_owned()
            };
            let dsv4_memory = uses_dsv4_memory_class(&architecture);
            // Cache the effective unified mode native resolves, not
            // just the request: target forces unified KV for hy_v4_flash
            // when requested split with `n_seq_max > 1`.
            let kv_unified = resolved_kv_unified(options.kv_unified, &architecture, n_seq_max);
            let n_vocab = model.vocab_size()?;
            let n_embd_out = model.n_embd_out()?;
            let n_cls_out = model.n_cls_out();
            // Upstream exposes no getter for the resolved causal flag,
            // so resolve it from what is known: explicit options are
            // exact; `Unspecified` follows the model default, which is
            // causal for decoder models and non-causal for encoders.
            // (A decoder GGUF explicitly marked non-causal would be
            // misclassified under `Unspecified` — the same exposure as
            // the upstream CLI, which validates nothing.)
            let causal_attn = match options.attention {
                AttentionType::Causal => true,
                AttentionType::NonCausal => false,
                AttentionType::Unspecified => !model.has_encoder(),
            };
            let mut native_lifetime = forge_sys::llama_context_lifetime_state::default();
            let lifetime_rc = forge_sys::llama_context_lifetime_state(raw, &mut native_lifetime);
            if lifetime_rc != 0 || native_lifetime.context_id == 0 {
                forge_sys::llama_free(raw);
                return Err(Error::context(
                    "native context did not provide a nonzero lifetime identity",
                ));
            }
            Ok(Self {
                raw,
                context_id: native_lifetime.context_id,
                safety: RefCell::new(ContextSafety {
                    failure: None,
                    failures: 0,
                    operations_retained: 0,
                    resources_quarantined: 0,
                }),
                model: Rc::clone(model.inner()),
                n_ctx,
                n_ctx_seq,
                n_batch,
                n_ubatch,
                n_seq_max,
                n_vocab,
                n_threads: options.n_threads,
                n_threads_batch: threads_batch,
                causal_attn,
                pooling,
                kv_unified,
                dsv4_memory,
                architecture,
                kv_type_k: options.type_k,
                kv_type_v: options.type_v,
                flash_attn: options.flash_attn,
                n_embd_out,
                n_cls_out,
                max_parallel_seqs,
                shift_allowed,
                trace: trace_state,
                model_instance_id,
                model_raw: model.raw(),
                model_mappings: model
                    .tensor_mappings()?
                    .into_iter()
                    .map(|mapping| (mapping.name.clone(), mapping))
                    .collect(),
                dispatch: None,
                expert_observer: None,
                streaming_observer: None,
                gpu_expert_observer: None,
                paged_kv_enabled: options.paged_kv,
                paged_kv_state: None,
                gpu_expert_streaming: None,
                gpu_paged_kv: None,
                memory_mutation_rejections: Rc::new(Cell::new(0)),
                cuda_event_runtime_epoch: Cell::new(None),
            })
        }
    }

    /// Effective context length (upstream pads the request up to a
    /// multiple of 256 and rounds to a multiple of `n_seq_max`, so
    /// this generally exceeds the requested value).
    pub fn n_ctx(&self) -> u32 {
        self.n_ctx
    }

    /// Effective per-sequence context length (`n_ctx / n_seq_max`,
    /// padded by upstream).
    pub fn n_ctx_seq(&self) -> u32 {
        self.n_ctx_seq
    }

    /// Native model/context/compute byte breakdown grouped by backend buffer
    /// type. The values are a point-in-time native snapshot after the context
    /// exists; they are not a process-wide GPU memory measurement.
    pub fn memory_breakdown(&self) -> Result<Vec<BufferMemory>> {
        self.ensure_usable()?;
        // SAFETY: self.raw is a live context for this borrow.
        let count = unsafe { forge_sys::llama_context_memory_breakdown_count(self.raw) };
        if count < 0 {
            return Err(Error::context("native memory breakdown count failed"));
        }
        let mut entries = Vec::with_capacity(count as usize);
        for index in 0..count {
            let mut raw = forge_sys::llama_buffer_memory_info::default();
            // SAFETY: index is in range and raw is writable.
            let rc = unsafe {
                forge_sys::llama_context_memory_breakdown_entry(self.raw, index, &mut raw)
            };
            if rc != 0 {
                return Err(Error::context(format!(
                    "native memory breakdown entry {index} failed"
                )));
            }
            // SAFETY: the native bridge NUL-terminates both fixed arrays.
            let buffer_type = unsafe { CStr::from_ptr(raw.buffer_type.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            // SAFETY: same as above.
            let device_name = unsafe { CStr::from_ptr(raw.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            entries.push(BufferMemory {
                buffer_type,
                device_name,
                model_bytes: u64::try_from(raw.model_bytes).unwrap_or(u64::MAX),
                context_bytes: u64::try_from(raw.context_bytes).unwrap_or(u64::MAX),
                compute_bytes: u64::try_from(raw.compute_bytes).unwrap_or(u64::MAX),
            });
        }
        Ok(entries)
    }

    /// Effective logical batch limit enforced by [`decode`](Context::decode).
    pub fn n_batch(&self) -> u32 {
        self.n_batch
    }

    /// Effective micro-batch size (also the per-decode token limit
    /// under non-causal attention).
    pub fn n_ubatch(&self) -> u32 {
        self.n_ubatch
    }

    /// Effective maximum distinct sequences per batch.
    pub fn n_seq_max(&self) -> u32 {
        self.n_seq_max
    }

    /// Vocabulary dimension used for [`Logits`].
    pub fn n_vocab(&self) -> u32 {
        self.n_vocab
    }

    /// Worker thread count for generation.
    pub fn n_threads(&self) -> u32 {
        self.n_threads
    }

    /// Worker thread count for batch processing.
    pub fn n_threads_batch(&self) -> u32 {
        self.n_threads_batch
    }

    /// Effective causal-attention state (see [`AttentionType`]).
    pub fn causal_attn(&self) -> bool {
        self.causal_attn
    }

    /// Resolved pooling type (see [`PoolingType`]).
    pub fn pooling(&self) -> PoolingType {
        self.pooling
    }

    /// Change the worker thread counts mid-life. Both must be at least
    /// 1 (upstream consumes them verbatim at compute time, so 0 has no
    /// defined meaning). Takes effect on subsequent decodes.
    pub fn set_n_threads(&mut self, n_threads: u32, n_threads_batch: u32) -> Result<()> {
        if n_threads == 0 || n_threads_batch == 0 {
            return Err(Error::invalid("context thread counts must be at least 1"));
        }
        let gen = c_int::try_from(n_threads)
            .map_err(|_| Error::invalid("context n_threads too large"))?;
        let batch = c_int::try_from(n_threads_batch)
            .map_err(|_| Error::invalid("context n_threads_batch too large"))?;
        self.ensure_usable()?;
        // SAFETY: raw is a live context; the setter is infallible and
        // only updates validated fields.
        unsafe { forge_sys::llama_set_n_threads(self.raw, gen, batch) };
        self.n_threads = n_threads;
        self.n_threads_batch = n_threads_batch;
        Ok(())
    }

    /// Switch causal attention mid-life (upstream also exposes this
    /// for mixed flows such as image tokens decoded non-causally).
    /// Takes effect on subsequent decodes; retained KV is not cleared.
    /// Prefer [`AttentionType`] at construction when the choice is
    /// known up front.
    pub fn set_causal_attn(&mut self, causal: bool) {
        if self.ensure_usable().is_err() {
            return;
        }
        // SAFETY: raw is a live context; the setter is infallible.
        unsafe { forge_sys::llama_set_causal_attn(self.raw, causal) };
        self.causal_attn = causal;
    }

    /// Wait for in-flight work to complete. A near-no-op on CPU
    /// execution; required before reading device-side state directly
    /// on GPU execution. Safe to call any time.
    pub fn synchronize(&mut self) {
        let _ = self.synchronize_inner(false);
    }

    /// Wait for in-flight work and return wrapper timing plus an immediate
    /// post-call safety observation. Additive observation counterpart of
    /// [`Context::synchronize`]: the same quarantine gate applies, the same
    /// native call is made only on a healthy context, and no failure is
    /// fabricated for the void native API.
    pub fn synchronize_observed(&mut self) -> SynchronizeObservation {
        let started = Instant::now();
        let (synchronize_performed, native_synchronize_call_ns) = self.synchronize_inner(true);
        let synchronize_total_ns = elapsed_wrapper_ns(started);
        let safety = self.safety_observation();
        SynchronizeObservation {
            contract_version: CONTEXT_OPERATION_OBSERVATION_CONTRACT_VERSION,
            synchronize_performed,
            synchronize_total_ns,
            native_synchronize_call_ns,
            source: ContextTimingSource::ForgeCoreWrapperClock,
            safety,
        }
    }

    fn synchronize_inner(&mut self, measure: bool) -> (bool, Option<u64>) {
        if self.is_destroy_quarantined() {
            // A void API cannot report failure; after quarantine native
            // synchronization could abort the process. Safety observation is
            // the authoritative status.
            return (false, None);
        }
        let started = measure.then(Instant::now);
        // SAFETY: raw is a live context; safe on an idle context.
        unsafe { forge_sys::llama_synchronize(self.raw) };
        (true, started.map(elapsed_wrapper_ns))
    }

    fn map_cuda_event_status(operation: &str, code: i32) -> std::result::Result<(), GpuError> {
        match code {
            0 => Ok(()),
            -1 => Err(GpuError::InvalidArgument(format!(
                "{operation}: invalid context or event handle"
            ))),
            -2 => Err(GpuError::Unsupported(format!(
                "{operation}: context has no single CUDA backend exposing R13 event interop (patch 0012)"
            ))),
            -3 => Err(GpuError::Unsupported(format!(
                "{operation}: context spans multiple CUDA backends; only single-CUDA-backend contexts are supported"
            ))),
            -4 => Err(GpuError::Cuda(format!(
                "{operation}: native CUDA event operation failed"
            ))),
            other => Err(GpuError::Internal(format!(
                "{operation}: unexpected native status {other}"
            ))),
        }
    }

    /// Record an R12.0 GPU event on this context's native ggml CUDA compute
    /// stream, capturing completion of previously queued decode work without a
    /// global `llama_synchronize`. Requires a context whose backend set has
    /// exactly one CUDA backend (native patch 0012); CPU/multi-backend
    /// contexts return `GpuError::Unsupported`. The event must have been
    /// created on the same CUDA device/primary context as the model backend.
    pub fn cuda_record_event(&self, event: &GpuEvent) -> std::result::Result<(), GpuError> {
        self.ensure_gpu_usable()?;
        event.ensure_active()?;
        let runtime = GpuRuntime::from_inner(event.runtime_owner());
        let device_info = runtime.device_info(event.device())?;
        self.validate_context_cuda_device(event.runtime_epoch(), &device_info)?;
        let handle = event.native_handle()?;
        // SAFETY: raw is a live context; validated handle is a valid CUevent
        // from this context's runtime/device incarnation.
        let code = unsafe { forge_sys::llama_context_cuda_record_event(self.raw, handle) };
        if let Err(error) = Self::map_cuda_event_status("cuda_record_event", code) {
            if self.uses_gpu() && matches!(code, -4) {
                let failure = safety::new_failure(
                    GpuFailureCause::NativeStatus { status: code },
                    GpuFailureSource::ContextGraph,
                    &error.to_string(),
                );
                self.mark_quarantined(failure);
            }
            return Err(error);
        }
        event.mark_recorded_externally()
    }

    /// Make this context's native ggml CUDA compute stream wait for an R12.0
    /// GPU event (for example a transfer completion event) before subsequent
    /// native compute, without a global synchronization.
    pub fn cuda_wait_for_event(&self, event: &GpuEvent) -> std::result::Result<(), GpuError> {
        self.ensure_gpu_usable()?;
        event.ensure_active()?;
        let runtime = GpuRuntime::from_inner(event.runtime_owner());
        let device_info = runtime.device_info(event.device())?;
        self.validate_context_cuda_device(event.runtime_epoch(), &device_info)?;
        let handle = event.native_handle()?;
        // SAFETY: raw is a live context; validated handle is a valid CUevent
        // from this context's runtime/device incarnation.
        let code = unsafe { forge_sys::llama_context_cuda_stream_wait_event(self.raw, handle) };
        if let Err(error) = Self::map_cuda_event_status("cuda_wait_for_event", code) {
            if self.uses_gpu() && matches!(code, -4) {
                let failure = safety::new_failure(
                    GpuFailureCause::NativeStatus { status: code },
                    GpuFailureSource::ContextGraph,
                    &error.to_string(),
                );
                self.mark_quarantined(failure);
            }
            return Err(error);
        }
        Ok(())
    }

    /// Create an R12.0 event on `device` and record it on this context's native
    /// CUDA compute stream after all currently queued native work. The returned
    /// fence supports targeted `query`/`wait`/`wait_timeout` and can order an
    /// R12.0 stream after the native work via `wait_on_stream`.
    pub fn cuda_record_completion_fence(
        &self,
        runtime: &GpuRuntime,
        device: GpuDeviceId,
    ) -> std::result::Result<GpuResourceFence, GpuError> {
        self.ensure_gpu_usable()?;
        let device_info = runtime.device_info(device)?;
        self.validate_context_cuda_device(runtime.runtime_epoch(), &device_info)?;
        let event = runtime.create_event(device)?;
        self.cuda_record_event(&event)?;
        Ok(GpuResourceFence::from_event(event))
    }

    /// Make this context's native CUDA compute stream wait for a completion
    /// fence (for example one recorded after an R12.0 H2D transfer).
    pub fn cuda_wait_for_fence(
        &self,
        fence: &GpuResourceFence,
    ) -> std::result::Result<(), GpuError> {
        self.cuda_wait_for_event(fence.event())
    }

    /// Native context identity and execution state.
    ///
    /// `synchronized` means no asynchronous graph work remains at this
    /// instant. It does not mean a model weight will not be reused by a
    /// later token or graph.
    pub fn lifetime_state(&self) -> Result<ContextLifetimeState> {
        let mut raw = forge_sys::llama_context_lifetime_state::default();
        // SAFETY: raw is a live context; out points to writable storage.
        let rc = unsafe { forge_sys::llama_context_lifetime_state(self.raw, &mut raw) };
        if rc != 0 {
            return Err(Error::context("native context lifetime query failed"));
        }
        if raw.context_id == 0 {
            return Err(Error::context("native context returned a zero id"));
        }
        Ok(ContextLifetimeState {
            context_id: raw.context_id,
            execution_generation: raw.execution_generation,
            inflight: raw.inflight != 0,
            synchronized: raw.synchronized != 0,
        })
    }

    /// Decode one [`Batch`], advancing this context's KV state.
    ///
    /// ForgeCore refuses up front what upstream cannot take safely: an
    /// empty batch, a batch larger than the effective `n_batch`, a
    /// batch larger than the effective `n_ubatch` under non-causal
    /// attention (both are upstream aborts, verified by probe), and
    /// sequence ids outside the effective `n_seq_max` (unless the
    /// effective unified mode — including target `hy_v4_flash`'s forced
    /// unified cache — defers sequence validation to upstream, whose
    /// 256-sequence bound fails safely; DeepSeek-V4/V4.1 unified memory
    /// still asserts `n_seq_max`, so the bound holds there too). Token ranges,
    /// position consecutiveness, and KV capacity stay upstream's
    /// domain: violations come back as error codes and map to
    /// [`Error::decode`] with the code's meaning — nothing is hidden
    /// or retried.
    pub fn decode(&mut self, batch: &Batch) -> Result<()> {
        self.decode_inner(batch, None)
    }

    /// Decode one [`Batch`] and return structured timing and immediate
    /// post-operation safety state atomically. This is the observed
    /// counterpart of [`Context::decode`] and preserves exactly the same
    /// validation, native call, quarantine behavior and error mapping.
    ///
    /// On failure, the original [`Error`] is returned inside [`DecodeFailure`]
    /// together with [`DecodeObservation`], so consumers do not need a second
    /// safety query to decide whether the context/process is quarantined.
    /// Timing fields that cannot be isolated are explicit `None` (see
    /// [`DecodeTiming`]). `decode` itself remains the zero-extra-timing path.
    pub fn decode_observed(
        &mut self,
        batch: &Batch,
    ) -> std::result::Result<DecodeObservation, DecodeFailure> {
        let started = Instant::now();
        let mut accumulator = DecodeTimingAccumulator::default();
        let result = self.decode_inner(batch, Some(&mut accumulator));
        let decode_total_ns = elapsed_wrapper_ns(started);
        let timing = DecodeTiming {
            contract_version: CONTEXT_OPERATION_OBSERVATION_CONTRACT_VERSION,
            decode_total_ns,
            native_decode_call_ns: accumulator.native_call_ns,
            native_synchronize_ns: None,
            logits_copy_ns: None,
            batch_build_ns: None,
            source: ContextTimingSource::ForgeCoreWrapperClock,
        };
        let safety = self.safety_observation();
        let succeeded = result.is_ok();
        let observation = DecodeObservation {
            contract_version: CONTEXT_OPERATION_OBSERVATION_CONTRACT_VERSION,
            timing,
            safety,
            succeeded,
        };
        match result {
            Ok(()) => Ok(observation),
            Err(error) => Err(DecodeFailure { error, observation }),
        }
    }

    fn decode_inner(
        &mut self,
        batch: &Batch,
        timing: Option<&mut DecodeTimingAccumulator>,
    ) -> Result<()> {
        if batch.n_tokens() == 0 {
            return Err(Error::invalid("decode: batch is empty"));
        }
        if batch.n_tokens() > self.n_batch as usize {
            return Err(Error::invalid(format!(
                "decode: batch of {} tokens exceeds context n_batch {}",
                batch.n_tokens(),
                self.n_batch
            )));
        }
        if !self.causal_attn && batch.n_tokens() > self.n_ubatch as usize {
            return Err(Error::invalid(format!(
                "decode: batch of {} tokens exceeds context n_ubatch {} \
                 (non-causal attention requires n_ubatch >= n_tokens)",
                batch.n_tokens(),
                self.n_ubatch
            )));
        }
        // Under effective unified KV, upstream validates sequence ids
        // against its internal 256-sequence bound (a safe native error,
        // not an abort), so there is nothing to pre-check — except on
        // DeepSeek-V4/V4.1, whose unified memory asserts `n_seq_max`
        // instead (verified SIGABRT for deepseek4; source-identical for
        // target deepseek41); otherwise the effective n_seq_max applies.
        if !self.kv_unified || self.dsv4_memory {
            if let Some(bad) = batch.all_seq_ids().find(|seq| *seq >= self.n_seq_max) {
                return Err(Error::invalid(format!(
                    "decode: seq id {bad} out of range (context n_seq_max {})",
                    self.n_seq_max
                )));
            }
        }
        self.ensure_usable()?;
        if let Some(trace) = &self.trace {
            trace.begin_execution();
        }
        if let Some(dispatch) = &self.dispatch {
            dispatch.begin_execution();
        }
        if let Some(observer) = &self.expert_observer {
            let _ = observer.take_last_error();
        }
        if let Some(observer) = &self.gpu_expert_observer {
            let _ = observer.take_last_error();
        }
        // SAFETY: raw is a live context; the batch view borrows only
        // arrays the `&Batch` owns, which outlive this call; the model
        // is alive via our Rc. Upstream takes the batch by const
        // reference (`llama_context::decode(const llama_batch &)`) and
        // retains no pointers after the call returns.
        let native_started = timing.is_some().then(Instant::now);
        let code = unsafe { forge_sys::llama_decode(self.raw, batch.as_sys()) };
        if let (Some(started), Some(accumulator)) = (native_started, timing) {
            accumulator.native_call_ns = Some(elapsed_wrapper_ns(started));
        }
        let callback_abort = code == 2 && self.gpu_expert_observer.is_some();
        if code != 0 && self.uses_gpu() && code != -1 && code != 1 && !callback_abort {
            let failure = safety::new_failure(
                GpuFailureCause::NativeStatus { status: code },
                GpuFailureSource::ContextGraph,
                &format!("llama_decode returned native status {code}"),
            );
            self.mark_quarantined(failure);
        }
        match code {
            0 => Ok(()),
            1 => Err(Error::decode(
                "no KV slot for batch (try a smaller batch or larger context)",
            )),
            2 => {
                if let Some(observer) = &self.expert_observer {
                    if let Some(message) = observer.take_last_error() {
                        return Err(Error::decode(format!(
                            "execution aborted at expert demand boundary: {message}"
                        )));
                    }
                }
                if let Some(observer) = &self.gpu_expert_observer {
                    if let Some(message) = observer.take_last_error() {
                        return Err(Error::decode(format!(
                            "execution aborted at GPU expert demand boundary: {message}"
                        )));
                    }
                }
                Err(Error::decode("execution aborted"))
            }
            -1 => Err(Error::decode("backend rejected the batch as invalid")),
            other => Err(Error::decode(format!(
                "fatal backend failure (code {other})"
            ))),
        }
    }

    /// Copy the logits for one token of the most recently decoded batch.
    ///
    /// `token_index` is the position within that batch (not a token id):
    /// it must be below the batch length and that position must have had
    /// its logits flag set, otherwise upstream returns NULL. Takes `&mut
    /// self` to match upstream (which synchronizes internal state);
    /// returns an owned [`Logits`] copy of `n_vocab` floats, or
    /// [`Error::logits`] when the index has no logits.
    pub fn logits(&mut self, token_index: u32) -> Result<Logits> {
        let index = c_int::try_from(token_index)
            .map_err(|_| Error::invalid("logits token index too large"))?;
        self.ensure_usable()?;
        // SAFETY: raw is a live context; NULL (no such output) is
        // checked; on success upstream guarantees a row of exactly
        // n_vocab floats, which is copied before returning.
        unsafe {
            let ptr = forge_sys::llama_get_logits_ith(self.raw, index);
            if ptr.is_null() {
                return Err(Error::logits(format!(
                    "no logits for batch index {token_index}"
                )));
            }
            let values = std::slice::from_raw_parts(ptr, self.n_vocab as usize).to_vec();
            Ok(Logits {
                values,
                n_vocab: self.n_vocab as usize,
            })
        }
    }

    /// Copy the embedding row for one token of the most recently
    /// decoded batch. Requires an embeddings context
    /// ([`ContextOptions::embeddings`]) and a flagged output position,
    /// like [`logits`](Context::logits); returns an owned
    /// [`Embeddings`] row of `n_embd_out` floats, or
    /// [`Error::embeddings`] when the index has no embedding row.
    pub fn embeddings(&mut self, token_index: u32) -> Result<Embeddings> {
        let index = c_int::try_from(token_index)
            .map_err(|_| Error::invalid("embeddings token index too large"))?;
        self.ensure_usable()?;
        // SAFETY: raw is a live context; NULL (no such output) is
        // checked; on success upstream guarantees a row of exactly
        // n_embd_out floats, which is copied before returning.
        unsafe {
            let ptr = forge_sys::llama_get_embeddings_ith(self.raw, index);
            if ptr.is_null() {
                return Err(Error::embeddings(format!(
                    "no embedding row for batch index {token_index}"
                )));
            }
            let values = std::slice::from_raw_parts(ptr, self.n_embd_out as usize).to_vec();
            Ok(Embeddings {
                values,
                width: self.n_embd_out as usize,
            })
        }
    }

    /// Copy the pooled embedding row for one sequence of the most
    /// recently decoded batch. Requires an embeddings context with
    /// pooling enabled ([`PoolingType::None`] has no per-sequence rows)
    /// and a sequence that participated in the batch. Rows hold
    /// `n_embd_out` floats, or `n_cls_out` floats under
    /// [`PoolingType::Rank`].
    pub fn embeddings_seq(&mut self, seq: SeqId) -> Result<Embeddings> {
        let id =
            c_int::try_from(seq).map_err(|_| Error::invalid(format!("seq id {seq} too large")))?;
        let width = if self.pooling == PoolingType::Rank {
            self.n_cls_out
        } else {
            self.n_embd_out
        };
        self.ensure_usable()?;
        // SAFETY: raw is a live context; NULL (no pooling, or sequence
        // absent) is checked; on success upstream guarantees a row of
        // exactly `width` floats for this pooling mode, which is copied
        // before returning.
        unsafe {
            let ptr = forge_sys::llama_get_embeddings_seq(self.raw, id);
            if ptr.is_null() {
                return Err(Error::embeddings(format!(
                    "no pooled embedding row for sequence {seq}"
                )));
            }
            let values = std::slice::from_raw_parts(ptr, width as usize).to_vec();
            Ok(Embeddings {
                values,
                width: width as usize,
            })
        }
    }

    /// Read-only mutation-integrity policy for this context. When a
    /// model-level GPU paged-KV session is active, generic
    /// [`Memory`] mutations fail closed (and `clear` performs no native
    /// mutation) because provider-owned sequence/block state and its Rust
    /// mirror must remain coherent; use the `gpu_paged_kv_*` APIs instead.
    pub fn memory_mutation_integrity(&self) -> MemoryMutationIntegrityObservation {
        let policy = if self.gpu_paged_kv.is_some() {
            MemoryMutationPolicy::ProviderOwnedPagedKv
        } else {
            MemoryMutationPolicy::Native
        };
        let provider_owned = policy == MemoryMutationPolicy::ProviderOwnedPagedKv;
        MemoryMutationIntegrityObservation {
            contract_version: PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION,
            context_id: self.context_id,
            policy,
            direct_mutations_allowed: !provider_owned,
            provider_owned_mutations_required: provider_owned,
            paged_kv_session_active: provider_owned,
            rejected_generic_mutation_attempts: self.memory_mutation_rejections.get(),
        }
    }

    /// Refuse generic state serialization/import while a model-level GPU
    /// paged-KV session is active: native paged external KV does not support
    /// state serialization/import, and a generic import would bypass the
    /// provider mirror. Returns a typed state error before any native call.
    fn ensure_state_io_allowed(&self, operation: &str) -> Result<()> {
        if self.gpu_paged_kv.is_some() {
            return Err(Error::state(format!(
                "{operation} refused: native state serialization/import is unsupported and blocked while a model-level GPU paged-KV session is active; use the gpu_paged_kv_* lifecycle APIs"
            )));
        }
        Ok(())
    }

    /// Borrow this context's native memory (KV cache) object for
    /// sequence operations. Returns [`None`] when the model
    /// architecture has no memory object (BERT-family encoders):
    /// sequence surgery is meaningless there, while state snapshots
    /// still work (they carry just the architecture tag).
    ///
    /// Read-only queries remain available while a model-level GPU paged-KV
    /// session is active, but all mutation methods on the returned handle
    /// fail closed; see [`Context::memory_mutation_integrity`].
    pub fn memory(&mut self) -> Option<Memory<'_>> {
        if self.ensure_usable().is_err() {
            return None;
        }
        // SAFETY: raw is a live context; the borrowed handle cannot
        // outlive this `&mut` borrow, and NULL (memory-less model) maps
        // to `None` rather than a dangling handle.
        let raw = unsafe { forge_sys::llama_get_memory(self.raw) };
        if raw.is_null() {
            None
        } else {
            let mutation_policy = if self.gpu_paged_kv.is_some() {
                MemoryMutationPolicy::ProviderOwnedPagedKv
            } else {
                MemoryMutationPolicy::Native
            };
            Some(Memory::borrow(
                raw,
                self.n_seq_max,
                self.max_parallel_seqs,
                self.kv_unified,
                self.dsv4_memory,
                self.shift_allowed,
                self.context_id,
                mutation_policy,
                Rc::clone(&self.memory_mutation_rejections),
            ))
        }
    }

    /// Exact size in bytes of the current whole-context serialized
    /// state (what [`Context::export_state`] would emit).
    ///
    /// This is a *serialization* size — model-arch tag plus live KV
    /// cells — not allocated, resident, or device memory, which the
    /// pinned C API does not report (the breakdown helper is C++-only).
    /// RAMforge must not mistake it for residency.
    pub fn state_size(&mut self) -> Result<u64> {
        self.ensure_usable()?;
        self.ensure_state_io_allowed("state_size")?;
        // SAFETY: raw is a live context; the native query catches its
        // own failures internally and reports 0, which is never a
        // valid state size (even an empty cache serializes headers).
        let size = unsafe { forge_sys::llama_state_get_size(self.raw) };
        if size == 0 {
            return Err(Error::state("native state size query failed"));
        }
        Ok(size as u64)
    }

    /// Export the whole-context state into caller-owned bytes. The
    /// size query and the copy happen under one `&mut` borrow, so no
    /// decode or sequence op can change the state between them.
    pub fn export_state(&mut self) -> Result<State> {
        self.ensure_usable()?;
        self.ensure_state_io_allowed("export_state")?;
        let size = usize::try_from(self.state_size()?)
            .map_err(|_| Error::state("native state size exceeds addressable memory"))?;
        let mut bytes = vec![0u8; size];
        // SAFETY: raw is a live context; the buffer is caller-owned
        // with exactly `size` initialized bytes; native writes at most
        // `size` (overrun throws internally and is reported as 0, never
        // overflows) and returns the count written.
        let written =
            unsafe { forge_sys::llama_state_get_data(self.raw, bytes.as_mut_ptr(), size) };
        if written == 0 || written > size {
            return Err(Error::state("native state export failed"));
        }
        bytes.truncate(written);
        Ok(State::from_exported(bytes))
    }

    /// Replace the whole-context state from a snapshot previously
    /// produced by [`Context::export_state`] (possibly on another
    /// context over the same model). Corrupt, truncated, or
    /// architecturally mismatched bytes are rejected with
    /// [`Error::state`]; trailing garbage after a valid prefix is also
    /// rejected (exact consumption). On failure the cache is left
    /// empty (native clears before reporting the error).
    pub fn import_state(&mut self, state: &State) -> Result<()> {
        self.ensure_usable()?;
        self.ensure_state_io_allowed("import_state")?;
        let bytes = state.as_bytes();
        // SAFETY: raw is a live context; the slice is borrowed for the
        // call; native reads at most `len` (overrun throws internally,
        // reported as 0) and returns the count consumed.
        let read =
            unsafe { forge_sys::llama_state_set_data(self.raw, bytes.as_ptr(), bytes.len()) };
        if read == 0 || read != bytes.len() {
            return Err(Error::state(
                "native state import rejected the bytes \
                 (corrupt, truncated, mismatched, or trailing garbage)",
            ));
        }
        Ok(())
    }

    /// Exact size in bytes of one sequence's serialized state (what
    /// [`Context::export_seq_state`] would emit for `seq`). Same
    /// serialization-not-residency semantics as [`Context::state_size`].
    pub fn seq_state_size(&mut self, seq: SeqId) -> Result<u64> {
        let id = self.check_state_seq(seq, "seq_state_size")?;
        self.ensure_usable()?;
        self.ensure_state_io_allowed("seq_state_size")?;
        // SAFETY: as in `state_size`; the id satisfies the general
        // bound, which collapses to `n_seq_max` on DeepSeek-V4 (its
        // export asserts that bound via the inner position query).
        let size = unsafe { forge_sys::llama_state_seq_get_size(self.raw, id) };
        if size == 0 {
            return Err(Error::state(format!(
                "native sequence state size query failed for seq {seq}"
            )));
        }
        Ok(size as u64)
    }

    /// Export one sequence's state into caller-owned bytes. The
    /// snapshot restores onto any `seq < n_seq_max` via
    /// [`Context::import_seq_state`], even on another context over the
    /// same model.
    pub fn export_seq_state(&mut self, seq: SeqId) -> Result<SeqState> {
        self.ensure_usable()?;
        self.ensure_state_io_allowed("export_seq_state")?;
        let id = self.check_state_seq(seq, "export_seq_state")?;
        let size = usize::try_from(self.seq_state_size(seq)?)
            .map_err(|_| Error::state("native sequence state size exceeds addressable memory"))?;
        let mut bytes = vec![0u8; size];
        // SAFETY: as in `export_state`.
        let written =
            unsafe { forge_sys::llama_state_seq_get_data(self.raw, bytes.as_mut_ptr(), size, id) };
        if written == 0 || written > size {
            return Err(Error::state(format!(
                "native sequence state export failed for seq {seq}"
            )));
        }
        bytes.truncate(written);
        Ok(SeqState::from_exported(bytes))
    }

    /// Restore a snapshot produced by [`Context::export_seq_state`]
    /// onto `seq`, replacing that sequence's previous cells. Requires
    /// `seq < n_seq_max` even on unified caches (the DSV4 and
    /// recurrent implementations assert that bound). Same strict
    /// byte-consumption rule as [`Context::import_state`].
    pub fn import_seq_state(&mut self, seq: SeqId, state: &SeqState) -> Result<()> {
        self.ensure_usable()?;
        self.ensure_state_io_allowed("import_seq_state")?;
        // Tight bound (not the general unified one): restore asserts
        // `n_seq_max` on DSV4/recurrent implementations.
        if seq >= self.n_seq_max {
            return Err(Error::invalid(format!(
                "import_seq_state: seq id {seq} out of range (limit {})",
                self.n_seq_max
            )));
        }
        let id = c_int::try_from(seq)
            .map_err(|_| Error::invalid(format!("import_seq_state: seq id {seq} too large")))?;
        let bytes = state.as_bytes();
        // SAFETY: as in `import_state`; the id satisfies the tightest
        // bound any implementation asserts.
        let read = unsafe {
            forge_sys::llama_state_seq_set_data(self.raw, bytes.as_ptr(), bytes.len(), id)
        };
        if read == 0 || read != bytes.len() {
            return Err(Error::state(format!(
                "native sequence state import rejected the bytes for seq {seq}"
            )));
        }
        Ok(())
    }

    /// Validate a sequence id for state *export*-side calls (general
    /// bound: `n_seq_max`, or the native parallel-sequence limit when
    /// effectively unified — except on DeepSeek-V4/V4.1, whose unified
    /// export asserts `n_seq_max`). Restore-side calls use the tighter
    /// `n_seq_max` inline; see [`Context::import_seq_state`].
    fn check_state_seq(&self, seq: SeqId, op: &str) -> Result<c_int> {
        let bound = if self.kv_unified && !self.dsv4_memory {
            self.max_parallel_seqs
        } else {
            self.n_seq_max
        };
        if seq >= bound {
            return Err(Error::invalid(format!(
                "{op}: seq id {seq} out of range (limit {bound})"
            )));
        }
        c_int::try_from(seq).map_err(|_| Error::invalid(format!("{op}: seq id {seq} too large")))
    }
}

impl std::fmt::Debug for Context {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Context")
            .field("n_ctx", &self.n_ctx)
            .field("n_vocab", &self.n_vocab)
            .field("n_batch", &self.n_batch)
            .field("n_seq_max", &self.n_seq_max)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_options_default_is_model_ctx_single_thread() {
        let options = ContextOptions::default();
        assert_eq!(options.n_ctx, 0);
        assert_eq!(options.n_threads, 1);
        assert!(options.routing.is_none());
    }

    #[test]
    fn expert_routing_options_validate_bounds() {
        let valid = ExpertRoutingOptions {
            max_observations: 16,
            expert_count: 64,
            expert_used_count: 6,
        };
        assert!(valid.validate().is_ok());
        assert!(ExpertRoutingOptions {
            max_observations: 0,
            ..valid
        }
        .validate()
        .is_err());
        assert!(ExpertRoutingOptions {
            expert_count: 0,
            ..valid
        }
        .validate()
        .is_err());
        assert!(ExpertRoutingOptions {
            expert_used_count: 65,
            ..valid
        }
        .validate()
        .is_err());
    }

    #[test]
    fn context_options_default_matches_native() {
        let options = ContextOptions::default();
        assert_eq!(options.n_ctx, 0);
        assert_eq!(options.n_threads, 1);
        assert_eq!(options.n_batch, 2048);
        assert_eq!(options.n_ubatch, 512);
        assert_eq!(options.n_seq_max, 1);
        assert_eq!(options.n_threads_batch, 0);
        assert_eq!(options.n_outputs_max, 0);
        assert_eq!(options.n_outputs_max_per_seq, 1);
        assert!(options.offload_kqv);
        assert!(options.op_offload);
        assert!(!options.kv_unified);
        assert!(!options.embeddings);
        assert_eq!(options.pooling, PoolingType::Unspecified);
        assert_eq!(options.attention, AttentionType::Unspecified);
        assert_eq!(options.flash_attn, FlashAttnType::Auto);
        assert_eq!(options.type_k, DType::F16);
        assert_eq!(options.type_v, DType::F16);
        assert!(!options.paged_kv);
    }

    #[test]
    fn pooling_type_maps_to_native() {
        assert_eq!(PoolingType::Unspecified.as_native(), -1);
        assert_eq!(PoolingType::None.as_native(), 0);
        assert_eq!(PoolingType::Mean.as_native(), 1);
        assert_eq!(PoolingType::Cls.as_native(), 2);
        assert_eq!(PoolingType::Last.as_native(), 3);
        assert_eq!(PoolingType::Rank.as_native(), 4);
        assert_eq!(PoolingType::from_native(1), PoolingType::Mean);
        assert_eq!(PoolingType::from_native(4), PoolingType::Rank);
        assert_eq!(PoolingType::from_native(0), PoolingType::None);
        assert_eq!(PoolingType::from_native(99), PoolingType::None);
    }

    #[test]
    fn attention_type_maps_to_native() {
        assert_eq!(AttentionType::Unspecified.as_native(), -1);
        assert_eq!(AttentionType::Causal.as_native(), 0);
        assert_eq!(AttentionType::NonCausal.as_native(), 1);
    }

    #[test]
    fn flash_attn_type_maps_to_native() {
        assert_eq!(FlashAttnType::Auto.as_native(), -1);
        assert_eq!(FlashAttnType::Disabled.as_native(), 0);
        assert_eq!(FlashAttnType::Enabled.as_native(), 1);
    }

    #[test]
    fn dsv4_memory_class_covers_target_deepseek_variants() {
        assert!(uses_dsv4_memory_class("deepseek4"));
        assert!(uses_dsv4_memory_class("deepseek41"));
        for architecture in [
            "llama",
            "qwen2",
            "qwen2moe",
            "hy_v4_flash",
            "deepseek",
            "deepseek4-flash",
            "deepseek41x",
        ] {
            assert!(
                !uses_dsv4_memory_class(architecture),
                "unexpected DSV4 match for {architecture}"
            );
        }
    }

    #[test]
    fn resolved_kv_unified_tracks_native_hy4_forcing() {
        assert!(resolved_kv_unified(true, "llama", 1));
        assert!(resolved_kv_unified(true, "llama", 4));
        assert!(!resolved_kv_unified(false, "llama", 4));
        assert!(!resolved_kv_unified(false, "deepseek4", 4));
        assert!(!resolved_kv_unified(false, "deepseek41", 4));
        assert!(!resolved_kv_unified(false, "hy_v4_flash", 1));
        assert!(resolved_kv_unified(false, "hy_v4_flash", 2));
        assert!(resolved_kv_unified(false, "hy_v4_flash", 256));
        assert!(resolved_kv_unified(true, "hy_v4_flash", 1));
    }

    #[test]
    fn quarantined_context_refuses_paged_kv_and_dispatch_mutators() {
        if std::env::var_os("FORGE_R15_H1_CHILD").is_none() {
            let exe = std::env::current_exe().expect("test exe");
            let status = std::process::Command::new(exe)
                .args([
                    "--exact",
                    "context::tests::quarantined_context_refuses_paged_kv_and_dispatch_mutators",
                    "--nocapture",
                ])
                .env("FORGE_R15_H1_CHILD", "1")
                .status()
                .expect("spawn child");
            assert!(status.success(), "child H1 test failed: {status}");
            return;
        }
        use crate::gpu::safety::{GpuFailureCause, GpuFailureSource};
        use crate::{
            NodeDispatchOptions, PagedKvBlockId, PagedKvError, PagedKvFormat, PagedKvLayout,
        };
        use std::collections::BTreeMap;

        let fixture = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/gguf/tiny-llama.gguf");
        let model = Model::load(&fixture).expect("tiny CPU model");
        let options = ContextOptions {
            n_ctx: 64,
            n_threads: 1,
            n_batch: 16,
            n_ubatch: 16,
            n_seq_max: 1,
            paged_kv: true,
            type_k: DType::F32,
            type_v: DType::F32,
            ..Default::default()
        };
        let mut context = Context::open(&model, &options).expect("paged CPU context");
        let n_head = model.n_head().expect("n_head");
        let head_dim = model.n_embd().expect("n_embd") / n_head;
        let layout = PagedKvLayout::new(
            PagedKvFormat::F32,
            model.n_layer().expect("n_layer"),
            model.n_head_kv().expect("n_head_kv"),
            head_dim,
            head_dim,
            2,
        )
        .expect("layout");
        // Populate a paged-KV state so the quarantined Drop path also proves
        // it retains host block allocations with the leaked native context.
        context.paged_kv_state = Some(Box::new(super::paged_kv::PagedKvExecution {
            layout,
            blocks: BTreeMap::new(),
        }));
        *context.safety.borrow_mut() = ContextSafety {
            failure: Some(crate::gpu::safety::new_failure(
                GpuFailureCause::Unknown,
                GpuFailureSource::ContextGraph,
                "child context quarantine",
            )),
            failures: 1,
            operations_retained: 0,
            resources_quarantined: 0,
        };
        assert!(context.safety_observation().health == GpuScopeHealth::Quarantined);

        let assert_quarantined = |result: std::result::Result<(), PagedKvError>| match result {
            Err(PagedKvError::Native(message)) => {
                assert!(message.contains("quarantined"), "message: {message}");
            }
            other => panic!("expected quarantined PagedKvError, got {other:?}"),
        };
        assert_quarantined(context.paged_kv_configure(&layout).map(|_| ()));
        assert_quarantined(context.paged_kv_register_blocks(Vec::new()));
        assert_quarantined(context.paged_kv_unregister_block(PagedKvBlockId::new(1), 1));
        assert_quarantined(context.paged_kv_set_sequence(0, 1, 0, &[], 0).map(|_| ()));
        assert_quarantined(context.paged_kv_remove_sequence(0, 1));

        let error = context
            .set_dispatch_observer(Some(NodeDispatchOptions::default()))
            .expect_err("quarantined context must refuse dispatch observer mutation");
        assert!(error.to_string().contains("quarantined"), "{error}");
        assert!(!context.dispatch_observer_active());
        // Drop intentionally leaks the quarantined context (and now its
        // paged_kv_state host blocks) in this child process.
    }

    #[test]
    fn moe_cache_options_validate_share_and_size() {
        let fixture = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/gguf/tiny-llama.gguf");
        let model = Model::load(&fixture).expect("tiny CPU model");
        let mut options = ContextOptions {
            n_ctx: 64,
            n_threads: 1,
            moe_cache_size: 1024,
            moe_cache_cpu_share: 1.5,
            ..Default::default()
        };
        let error = Context::open(&model, &options).expect_err("share > 1 must reject");
        assert!(error.to_string().contains("moe_cache_cpu_share"), "{error}");
        options.moe_cache_cpu_share = -0.1;
        assert!(Context::open(&model, &options).is_err());
        options.moe_cache_size = 0;
        options.moe_cache_cpu_share = 0.5;
        let error = Context::open(&model, &options).expect_err("share without size must reject");
        assert!(error.to_string().contains("moe_cache_size"), "{error}");
        assert_eq!(ContextOptions::default().moe_cache_size, 0);
        assert_eq!(ContextOptions::default().moe_cache_cpu_share, 0.0);
    }

    #[test]
    fn observed_decode_and_synchronize_expose_atomic_safety_and_explicit_unavailable_phases() {
        let fixture = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/gguf/tiny-llama.gguf");
        let model = Model::load(&fixture).expect("tiny CPU model");
        let options = ContextOptions {
            n_ctx: 64,
            n_threads: 1,
            n_batch: 16,
            n_ubatch: 16,
            n_seq_max: 1,
            type_k: DType::F32,
            type_v: DType::F32,
            ..Default::default()
        };
        let mut context = Context::open(&model, &options).expect("CPU context");
        let mut builder = crate::BatchBuilder::new(32);
        builder.push(1, 0, true).expect("batch push");
        let batch = builder.build().expect("batch build");
        let observation = context.decode_observed(&batch).expect("observed decode");
        assert!(observation.succeeded);
        assert_eq!(
            observation.contract_version,
            CONTEXT_OPERATION_OBSERVATION_CONTRACT_VERSION
        );
        assert_eq!(
            observation.timing.contract_version,
            CONTEXT_OPERATION_OBSERVATION_CONTRACT_VERSION
        );
        assert!(
            observation.timing.decode_total_ns
                >= observation.timing.native_decode_call_ns.unwrap_or(0)
        );
        assert!(observation.timing.native_decode_call_ns.is_some());
        assert!(observation.timing.native_synchronize_ns.is_none());
        assert!(observation.timing.logits_copy_ns.is_none());
        assert!(observation.timing.batch_build_ns.is_none());
        assert_eq!(
            observation.timing.source,
            ContextTimingSource::ForgeCoreWrapperClock
        );
        assert_eq!(observation.safety.health, GpuScopeHealth::Healthy);

        let synchronize = context.synchronize_observed();
        assert!(synchronize.synchronize_performed);
        assert!(
            synchronize.synchronize_total_ns >= synchronize.native_synchronize_call_ns.unwrap_or(0)
        );
        assert!(synchronize.native_synchronize_call_ns.is_some());
        assert_eq!(
            synchronize.source,
            ContextTimingSource::ForgeCoreWrapperClock
        );
        assert_eq!(synchronize.safety.health, GpuScopeHealth::Healthy);

        // Preflight-rejected decode returns a structured failure with the
        // original error prefix, no native call timing, and an observation
        // captured at the same boundary.
        let mut oversized = crate::BatchBuilder::new(32);
        for token in 0..17u32 {
            oversized
                .push(1, token, token == 16)
                .expect("oversized batch push");
        }
        let oversized = oversized.build().expect("oversized batch build");
        let failure = context
            .decode_observed(&oversized)
            .expect_err("batch above n_batch must fail before native decode");
        assert!(!failure.observation.succeeded);
        assert!(failure.error.to_string().starts_with("invalid: "));
        assert!(failure.observation.timing.native_decode_call_ns.is_none());
        assert!(
            failure.observation.timing.decode_total_ns
                >= failure
                    .observation
                    .timing
                    .native_decode_call_ns
                    .unwrap_or(0)
        );
        assert_eq!(failure.observation.safety.health, GpuScopeHealth::Healthy);
        assert_eq!(
            failure.observation.safety.contract_version,
            crate::gpu::safety::GPU_SAFETY_CONTRACT_VERSION
        );
        assert_eq!(failure.to_string(), failure.error.to_string());
    }
}
