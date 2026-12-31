//! ForgeCore: thin Rust abstraction over llama.cpp/ggml.
//!
//! ForgeCore is the middle of `RAMforge → ForgeCore → llama.cpp/ggml →
//! hardware`. It owns no compute of its own: [`Backend`] opens ggml
//! backends, [`Tensor`] owns ggml tensors, [`runtime`] executes ggml
//! graphs, [`Model`] loads `.gguf` models through libllama,
//! [`Tokenizer`] encodes text through the model's vocabulary, and
//! [`Context`] runs the minimal CPU inference path (`Model` → `Context`
//! → [`Batch`] → `decode` → [`Logits`]), and [`SamplerChain`] samples
//! token ids from logits. The only `unsafe` in the crate
//! sits at the documented FFI boundary inside each module; no raw C
//! pointers appear in any public API.
//!
//! The pre-pivot scalar kernels survive frozen under [`mod@reference`] as
//! validation oracles — they cross-check ggml numerics in tests and are
//! never on an execution path.
//!
//! # Stability and compatibility
//!
//! `forge-core` is the primary safe consumption surface for RAMforge. The
//! stable core covers model/context/batch/tokenizer/sampler/device/tensor
//! primitives, buffers as facts/allocations, and the versioned residency
//! contract; observation, CUDA staging, research helpers and the CPU
//! host-slab expert boundary are advanced surfaces with explicit limits.
//! See [`docs/API_COMPATIBILITY.md`](https://github.com/NeonMC23/forgeCORE/blob/main/docs/API_COMPATIBILITY.md)
//! and `docs/EXPERT_BOUNDARY.md` in the repository for the full policy,
//! MSRV (`1.88`), error-domain prefixes and release rules. Raw FFI lives only
//! in the internal `forge-sys` crate, never in this public API.

pub mod backend;
pub mod batch;
pub mod buffer;
pub mod context;
pub mod device;
pub mod dtype;
pub mod error;
pub mod expert;
pub mod gguf;
pub mod gpu;
pub mod graph;
pub mod memory;
pub mod model;
pub mod native_streaming;
pub mod paged_kv;
pub mod quant;
pub mod reference;
pub mod residency;
pub mod residency_experiment;
pub mod runtime;
pub mod sampler;
pub mod streaming;
pub mod tensor;
pub mod tokenizer;

pub use backend::Backend;
pub use batch::{Batch, BatchBuilder, SeqId, TokenId};
pub use buffer::{Buffer, BufferType};
pub use context::{
    AttentionType, BufferMemory, Context, ContextOptions, ContextTimingSource, ContextTraceOptions,
    DecodeFailure, DecodeObservation, DecodeTiming, Embeddings, ExpertRoutingObservation,
    ExpertRoutingOptions, ExpertRoutingSummary, FlashAttnType, GraphPhase, Logits,
    NodeDispatchBackend, NodeDispatchEvent, NodeDispatchOptions, NodeDispatchSource,
    NodeDispatchSummary, NodeSamplingStrategy, PoolingType, StagedLayerInfo, StagedTensorInfo,
    StagingLifecycleState, SynchronizeObservation, TraceCompletion, TraceEvent, TracePhase,
    TraceSummary, CONTEXT_OPERATION_OBSERVATION_CONTRACT_VERSION, MAX_NODE_DISPATCH_CACHE,
    MAX_NODE_DISPATCH_EVENTS, MAX_NODE_DISPATCH_SAMPLE_PAGES,
};
pub use device::{
    enumerate_devices, max_devices, registered_backends, supports_gpu_offload, supports_mlock,
    supports_mmap, BackendRegistration, DeviceCaps, DeviceInfo, DeviceProps, DeviceType, OpSpec,
};
pub use dtype::DType;
pub use error::{Error, Result};
pub use expert::{
    ExpertBindOutcome, ExpertBindingInfo, ExpertBoundaryEvent, ExpertBoundaryEventKind,
    ExpertBoundarySummary, ExpertDemandHandler, ExpertDemandRequest, ExpertLifecycleState,
    ExpertPlacement, ExpertReleaseRequest, ExpertSlice, ExpertSliceId, ExpertTensorInfo,
    ExpertTensorKind, ExpertWindowOutcome, ModelExpertInfo, EXPERT_CONTRACT_VERSION,
    MAX_EXPERT_BOUNDARY_EVENTS,
};
pub use forge_staging as staging;
pub use gguf::{
    inspect as inspect_gguf, inspect_bytes as inspect_gguf_bytes,
    inspect_path as inspect_gguf_path, GgufInspection, GgufValueType, MetadataValue,
    TensorDescriptor,
};
pub use gpu::async_exec::{
    GpuAsyncOperation, GpuAsyncState, GpuAsyncTensor, GPU_ASYNC_EXECUTION_CONTRACT_VERSION,
};
pub use gpu::backend::{
    GpuGgmlBackendCaps, GpuGgmlContextModel, GpuGgmlDeviceMapping, GpuGgmlDeviceMappingState,
    GpuGgmlIdentityMatch, GpuGgmlIntegration, GpuGgmlIntegrationStatus, GpuGgmlResourceContract,
    GpuGgmlSession, GpuGgmlSynchronization,
};
pub use gpu::cancellation::{
    GpuCancellableSubmission, GpuCancellationOutcome, GpuCancellationRequest,
    GPU_CANCELLATION_CONTRACT_VERSION,
};
pub use gpu::expert::{
    GpuExpertBufferDescriptor, GpuExpertStreaming, GpuExpertUploadReport,
    CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION, CUDA_EXPERT_STREAMING_CONTRACT_VERSION,
    NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION,
};
pub use gpu::expert_demand::{
    GpuExpertDemandExecution, GpuExpertDemandHandler, GpuExpertDemandTransferReport,
    GpuExpertPendingUpload,
};
pub use gpu::expert_transfer::{
    GpuExpertTransferCapabilities, GpuExpertTransferJob, GpuExpertTransferJobId,
    GpuExpertTransferLifetimeObservation, GpuExpertTransferPhaseObservation,
    GpuExpertTransferSnapshot, GpuExpertTransferState, GpuExpertTransferStats,
    GPU_EXPERT_TRANSFER_CONTRACT_VERSION, GPU_EXPERT_TRANSFER_OBSERVATION_CONTRACT_VERSION,
    MAX_EXPERT_TRANSFER_HISTORY,
};
pub use gpu::paged_kv::{
    GpuPagedKv, GpuPagedKvBlockDescriptor, GpuPagedKvBlockObservation, GpuPagedKvCopyObservation,
    GpuPagedKvCopyOperation, GpuPagedKvCopyState, GpuPagedKvCowDestination, GpuPagedKvCowReport,
    GpuPagedKvLayout, GpuPagedKvLayoutDerived, GpuPagedKvMirrorCoherence,
    GpuPagedKvMirrorIntegrityObservation, GpuPagedKvOpObservation, GpuPagedKvScratchObservation,
    GpuPagedKvSequenceObservation, GpuPagedKvState,
    CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION, CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION,
    CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION,
    CUDA_PAGED_KV_PRESSURE_RECLAMATION_CONTRACT_VERSION,
    CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION, CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION,
};
pub use gpu::retirement::{
    GpuOwnerRetirementObservation, GpuOwnerRetirementOutcome, GpuOwnerRetirementQueue,
    GpuSessionRetirementObservation, GPU_OWNER_RETIREMENT_CONTRACT_VERSION,
    GPU_SESSION_RETIREMENT_CONTRACT_VERSION,
};
pub use gpu::safety::{
    process_safety_observation, GpuContextSafetyObservation, GpuDeviceSafetyObservation,
    GpuFailure, GpuFailureCause, GpuFailureCounters, GpuFailureSource,
    GpuGgmlSessionSafetyObservation, GpuModelSafetyObservation, GpuOperationObservation,
    GpuOperationSafetyState, GpuProcessSafetyObservation, GpuRecoveryRequirement,
    GpuResourceSafetyObservation, GpuRuntimeSafetyObservation, GpuScopeHealth,
    GpuStreamingSafetyObservation, GPU_FAILURE_MESSAGE_MAX_BYTES, GPU_SAFETY_CONTRACT_VERSION,
};
pub use gpu::streaming::{GpuDenseBufferDescriptor, GpuDenseStreaming};
pub use gpu::{
    GpuBackend, GpuBindingInfo, GpuBindingState, GpuBuffer, GpuBufferInfo, GpuCapability,
    GpuDeviceCapabilities, GpuDeviceId, GpuDeviceInfo, GpuDeviceKind, GpuDeviceState,
    GpuDriverInfo, GpuError, GpuEvent, GpuEventInfo, GpuEventState, GpuExternalHostBuffer,
    GpuHostStageReport, GpuLeaseMode, GpuMemoryAccess, GpuMemoryInfo, GpuMemoryOwnership,
    GpuMemoryPlacement, GpuObservation, GpuResourceFence, GpuResourceId, GpuResourceKind,
    GpuResourceLease, GpuRuntime, GpuRuntimeStats, GpuStream, GpuStreamInfo, GpuStreamKind,
    GpuStreamState, GpuStreamingBinding, GpuSyncReport, GpuTransfer, GpuTransferAccounting,
    GpuTransferDirection, GpuTransferEndpoint, GpuTransferReport, GpuTransferRequest,
    DEFAULT_GPU_BUFFER_ALIGNMENT, GPU_RUNTIME_CONTRACT_VERSION,
};
pub use graph::{Graph, NodeInfo, Plan, DEFAULT_GRAPH_CAPACITY};
pub use memory::{
    Memory, MemoryMutationIntegrityObservation, MemoryMutationPolicy, SeqState, State,
    PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION,
};
pub use model::{
    GpuLayers, LayerStagingPlan, Model, ModelLoadMode, ModelOptions, PageReleaseResult, PageSample,
    PageSampleStatus, SplitMode, TensorMappingInfo, TensorStorageInfo,
};
pub use native_streaming::{
    NativeStreamingLease, NativeStreamingLeaseMode, NativeStreamingObservation,
    NativeStreamingOperationLease, NativeStreamingOwnership, NativeStreamingPlacement,
    NativeStreamingReleaseCompletion, NativeStreamingReleaseObservation,
    NativeStreamingReleaseOutcome, NativeStreamingReleaseState, NativeStreamingResourceDescriptor,
    NativeStreamingResourceRef, NativeStreamingState,
    NATIVE_STREAMING_RELEASE_COMPLETION_CONTRACT_VERSION,
    NATIVE_STREAMING_RESOURCE_CONTRACT_VERSION,
};
pub use paged_kv::{
    PagedKvBlockId, PagedKvBlockMapping, PagedKvBlockMut, PagedKvBlockRef, PagedKvBlockTable,
    PagedKvCapabilities, PagedKvCompletion, PagedKvError, PagedKvExecutionBlock,
    PagedKvExecutionState, PagedKvFormat, PagedKvHostBytes, PagedKvLayout,
    PagedKvNativeObservation, PagedKvSequenceInfo, PagedKvTransferReport,
    PAGED_KV_CONTRACT_VERSION,
};
pub use quant::{block_spec, row_bytes, tensor_bytes, BlockSpec, QuantFormat};
pub use residency::{
    ContextLifetimeState, ModelLifetimeState, ResidencyError, RESIDENCY_CONTRACT_VERSION,
};
pub use residency_experiment::{
    run_file_residency_experiment, ResidencyCounts, ResidencyExperimentConfig,
    ResidencyExperimentCycle, ResidencyExperimentError, ResidencyExperimentReport,
    TransitionOutcome, MAX_EXPERIMENT_CYCLES, MAX_EXPERIMENT_PAGES,
};
pub use runtime::{
    add, concat, div, get_rows, matmul, mul, mul_mat_id, norm, rms_norm, rope, scale, silu,
    soft_max, soft_max_ext, sqr, sqrt, sub, RopeMode, RopeParams,
};
pub use sampler::{SampleConfig, SamplerChain};
pub use streaming::{
    ExpertFallbackObservation, ExpertFallbackTensorObservation, StreamingBindOutcome,
    StreamingError, StreamingExecution, StreamingExecutionState, StreamingExpertHandler,
    StreamingHostBuffer, StreamingPlacement, StreamingResourceKind, StreamingResourceObservation,
    EXPERT_FALLBACK_CONTRACT_VERSION, STREAMING_CONTRACT_VERSION,
};
pub use tensor::{Tensor, MAX_DIMS};
pub use tokenizer::{DecodeOptions, EncodeOptions, SpecialTokens, TokenAttr, Tokenizer, VocabType};
