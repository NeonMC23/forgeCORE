//! Downstream public-API contract test (FC-2).
//!
//! Exercises the stable consumption surface RAMforge relies on and checks
//! workspace manifest/version/MSRV consistency. Uses only committed
//! deterministic fixtures.

mod support;

use forge_core::model::set_log_quiet;
use forge_core::{
    Backend, BatchBuilder, Buffer, Context, ContextOptions, DType, Error, ExpertBindOutcome,
    ExpertBindingInfo, ExpertBoundaryEvent, ExpertBoundaryEventKind, ExpertDemandHandler,
    ExpertDemandRequest, ExpertFallbackObservation, ExpertFallbackTensorObservation,
    ExpertLifecycleState, ExpertPlacement, ExpertReleaseRequest, ExpertSlice, ExpertSliceId,
    ExpertTensorInfo, ExpertTensorKind, ExpertWindowOutcome, GpuExpertUploadReport,
    GpuPagedKvMirrorCoherence, MemoryMutationPolicy, Model, ModelExpertInfo, PagedKvBlockId,
    PagedKvBlockTable, PagedKvCapabilities, PagedKvFormat, PagedKvLayout, ResidencyError, Result,
    StreamingBindOutcome, StreamingError, StreamingExecutionState, StreamingHostBuffer,
    StreamingPlacement, StreamingResourceKind, StreamingResourceObservation,
    CONTEXT_OPERATION_OBSERVATION_CONTRACT_VERSION, CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION,
    CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION, CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION,
    CUDA_PAGED_KV_PRESSURE_RECLAMATION_CONTRACT_VERSION,
    CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION, EXPERT_CONTRACT_VERSION,
    EXPERT_FALLBACK_CONTRACT_VERSION, GPU_EXPERT_TRANSFER_OBSERVATION_CONTRACT_VERSION,
    MAX_NODE_DISPATCH_EVENTS, NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION,
    PAGED_KV_CONTRACT_VERSION, PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION,
    RESIDENCY_CONTRACT_VERSION, STREAMING_CONTRACT_VERSION,
};
use std::path::PathBuf;

struct NoopHandler;

impl ExpertDemandHandler for NoopHandler {
    fn on_expert_demand(
        &mut self,
        _request: &ExpertDemandRequest,
    ) -> std::result::Result<u64, String> {
        Ok(7)
    }

    fn on_expert_release(
        &mut self,
        _request: &ExpertReleaseRequest,
    ) -> std::result::Result<(), String> {
        Ok(())
    }
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

#[test]
fn workspace_versions_msrv_and_metadata_are_consistent() {
    let root = workspace_root();
    let workspace = std::fs::read_to_string(root.join("Cargo.toml")).expect("workspace manifest");
    for key in [
        "version = \"0.1.0\"",
        "edition = \"2021\"",
        "license = \"MIT\"",
        "rust-version = \"1.88\"",
        "repository = \"https://github.com/NeonMC23/forgeCORE\"",
    ] {
        assert!(
            workspace.contains(key),
            "workspace manifest missing `{key}`"
        );
    }
    for member in ["forge-core", "forge-staging", "forge-sys"] {
        let manifest = std::fs::read_to_string(root.join("crates").join(member).join("Cargo.toml"))
            .unwrap_or_else(|error| panic!("read {member} manifest: {error}"));
        for inheritance in [
            "version.workspace = true",
            "edition.workspace = true",
            "license.workspace = true",
            "rust-version.workspace = true",
            "repository.workspace = true",
        ] {
            assert!(
                manifest.contains(inheritance),
                "{member} manifest missing `{inheritance}`"
            );
        }
        assert!(
            manifest.contains("description = "),
            "{member} manifest missing description"
        );
    }
}

#[test]
fn error_domains_and_contract_versions_are_stable() {
    let cases: [(Error, &str); 15] = [
        (Error::backend("x"), "backend error: "),
        (Error::unsupported("x"), "unsupported: "),
        (Error::invalid("x"), "invalid: "),
        (Error::model("x"), "model error: "),
        (Error::context("x"), "context error: "),
        (Error::staging("x"), "staging error: "),
        (Error::batch("x"), "batch error: "),
        (Error::decode("x"), "decode error: "),
        (Error::logits("x"), "logits error: "),
        (Error::tokenizer("x"), "tokenizer error: "),
        (Error::sample("x"), "sample error: "),
        (Error::embeddings("x"), "embeddings error: "),
        (Error::memory("x"), "memory error: "),
        (Error::state("x"), "state error: "),
        (Error::gguf("x"), "gguf error: "),
    ];
    for (error, prefix) in cases {
        assert!(
            error.to_string().starts_with(prefix),
            "error {error:?} lost prefix {prefix:?}"
        );
    }
    assert_eq!(ResidencyError::from_native_errno(16), ResidencyError::Busy);
    let converted: Error = ResidencyError::Invalid("bad".to_string()).into();
    assert!(converted.to_string().starts_with("model error: "));
    assert_eq!(RESIDENCY_CONTRACT_VERSION, 1);
    assert_eq!(EXPERT_CONTRACT_VERSION, 1);
    assert_eq!(CONTEXT_OPERATION_OBSERVATION_CONTRACT_VERSION, 1);
    assert_eq!(GPU_EXPERT_TRANSFER_OBSERVATION_CONTRACT_VERSION, 1);
    assert_eq!(CUDA_PAGED_KV_POPULATED_FORK_CONTRACT_VERSION, 1);
    assert_eq!(PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION, 1);
    assert_eq!(NATIVE_EXPERT_GROUP_ATOMICITY_CONTRACT_VERSION, 1);
    assert_eq!(CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION, 1);
    assert_eq!(CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION, 1);
    assert_eq!(CUDA_PAGED_KV_PRESSURE_RECLAMATION_CONTRACT_VERSION, 1);
    assert_ne!(
        MemoryMutationPolicy::Native,
        MemoryMutationPolicy::ProviderOwnedPagedKv
    );
    assert_ne!(
        GpuPagedKvMirrorCoherence::Coherent,
        GpuPagedKvMirrorCoherence::Inconsistent
    );
    assert_eq!(Model::residency_contract_version(), 1);
    assert_eq!(MAX_NODE_DISPATCH_EVENTS, 65_536);
}

#[test]
fn model_context_batch_and_buffer_contracts_work_from_root_exports() {
    set_log_quiet(true);
    let path = support::fixture_path("FORGE_TEST_MODEL", support::TINY_LLAMA);
    let model: Model = Model::load(&path).expect("fixture model");
    assert!(model.vocab_size().unwrap() >= 32);
    assert_eq!(model.n_embd().unwrap(), 8);
    assert_eq!(model.n_layer().unwrap(), 1);
    let instance = model.instance_id();
    assert_ne!(instance, 0);
    let lifetime = model.lifetime_state().expect("model lifetime");
    assert_eq!(lifetime.instance_id, instance);
    let expert_info: ModelExpertInfo = model.expert_info().expect("expert info");
    assert!(!expert_info.is_moe);
    assert!(model.expert_tensors().unwrap().is_empty());

    let options = ContextOptions::default();
    let mut context = Context::open(&model, &options).expect("context");
    let mutation_policy = context.memory_mutation_integrity();
    assert_eq!(
        mutation_policy.contract_version,
        PAGED_KV_MUTATION_INTEGRITY_CONTRACT_VERSION
    );
    assert_eq!(mutation_policy.policy, MemoryMutationPolicy::Native);
    assert!(mutation_policy.direct_mutations_allowed);
    assert!(!mutation_policy.paged_kv_session_active);
    assert_eq!(mutation_policy.rejected_generic_mutation_attempts, 0);
    assert!(context.memory().is_some());
    let mut batch = BatchBuilder::new(model.vocab_size().unwrap());
    batch.push(1, 0, true).expect("push token");
    let batch = batch.build().expect("batch");
    context.decode(&batch).expect("decode");
    let logits = context.logits(0).expect("logits");
    assert_eq!(logits.n_vocab(), model.vocab_size().unwrap() as usize);
    assert!(logits.values().iter().all(|value| value.is_finite()));
    context.synchronize();
    let context_lifetime = context.lifetime_state().expect("context lifetime");
    assert!(context_lifetime.synchronized);
    let lifecycle: ExpertLifecycleState = context.expert_lifecycle_state().expect("lifecycle");
    assert!(!lifecycle.observer_installed);
    assert_eq!(lifecycle.active_windows, 0);
    let bindings: Vec<ExpertBindingInfo> = context.expert_bindings().expect("bindings");
    assert!(bindings.is_empty());
    let lifecycle_events: Vec<ExpertBoundaryEvent> = context.expert_boundary_events();
    assert!(lifecycle_events.is_empty());

    let backend = Backend::open_cpu().expect("cpu backend");
    let buffer_type = backend.default_buffer_type();
    assert!(buffer_type.is_host());
    assert!(buffer_type.alignment() > 0);
    assert!(!buffer_type.name().is_empty());
    let buffer: Buffer = buffer_type.alloc_buffer(256).expect("buffer");
    assert!(buffer.is_host());
    assert_eq!(buffer.size(), 256);
    assert!(buffer.alignment() > 0);
}

#[test]
fn expert_boundary_public_surface_is_constructible() {
    let tensor: ExpertTensorInfo = ExpertTensorInfo {
        name: "blk.1.ffn_gate_exps.weight".to_string(),
        layer: Some(1),
        kind: ExpertTensorKind::Routed,
        tensor_type: DType::F32.ggml_type(),
        n_expert: 2,
        ne: [8, 16, 2, 1],
        nb: [4, 32, 512, 1024],
        slice_bytes: 512,
        tensor_bytes: 1024,
        host_buffer: true,
        repacked: false,
        contiguous: true,
        bindable: true,
    };
    assert_eq!(tensor.kind, ExpertTensorKind::Routed);
    let slice = ExpertSlice {
        tensor_name: &tensor.name,
        expert: 0,
        data: &[0u8; 512],
    };
    assert_eq!(slice.expert, 0);
    let id = ExpertSliceId {
        tensor_name: tensor.name.clone(),
        expert: 0,
    };
    assert_eq!(id.expert, 0);
    let outcome = ExpertBindOutcome {
        binding_generation: 1,
        copied_bytes: 512,
        released_bytes: 0,
        bound_count: 1,
        replaced_count: 0,
        removed_count: 0,
    };
    assert_eq!(outcome.bound_count, 1);
    let placement = ExpertPlacement::HostBoundSlab;
    assert_ne!(placement, ExpertPlacement::ModelStorage);
    let event = ExpertBoundaryEvent {
        sequence: 0,
        execution_generation: 1,
        layer: 1,
        kind: ExpertBoundaryEventKind::Demand,
        selected_experts: vec![0, 1],
        unique_experts: vec![0, 1],
        n_tokens: 1,
        window_id: Some(7),
        outcome: None,
        success: true,
        error: None,
    };
    assert!(event.success);
    let release = ExpertReleaseRequest {
        execution_generation: 1,
        layer: 1,
        window_id: 7,
        outcome: ExpertWindowOutcome::Completed,
    };
    let mut handler: Box<dyn ExpertDemandHandler> = Box::new(NoopHandler);
    assert_eq!(
        handler
            .on_expert_demand(&ExpertDemandRequest {
                execution_generation: 1,
                layer: 1,
                selected_experts: vec![0],
                unique_experts: vec![0],
                n_expert_used: 1,
                n_tokens: 1,
            })
            .unwrap(),
        7
    );
    handler.on_expert_release(&release).unwrap();
    let _: Result<()> = Ok(());
}

#[test]
fn paged_kv_public_surface_is_truthful_and_validating() {
    assert_eq!(PAGED_KV_CONTRACT_VERSION, 1);
    let capabilities = PagedKvCapabilities::current();
    assert_eq!(capabilities.contract_version, 1);
    assert!(capabilities.native_attention_external_blocks);
    assert!(capabilities.explicit_host_copy_boundary);
    assert!(capabilities.host_block_storage);
    assert!(!capabilities.device_block_storage);
    assert!(capabilities.supports_format(PagedKvFormat::F32));
    assert!(capabilities.supports_format(PagedKvFormat::F16));
    assert!(capabilities.supports_format(PagedKvFormat::BF16));

    let layout = PagedKvLayout::new(PagedKvFormat::F16, 2, 4, 8, 8, 4).unwrap();
    assert_eq!(layout.row_bytes_k(), 4 * 8 * 2);
    assert_eq!(layout.block_bytes_v(), 2 * 4 * layout.row_bytes_v());
    assert!(PagedKvLayout::new(PagedKvFormat::F16, 0, 4, 8, 8, 4).is_err());

    let blocks = [PagedKvBlockId::new(10), PagedKvBlockId::new(11)];
    let table = PagedKvBlockTable::new(7, 0, 3, 4, 5, &blocks).unwrap();
    assert_eq!(table.token_count(), 5);
    assert_eq!(table.mappings().len(), 2);
    assert_eq!(table.token_slot(4), Some((PagedKvBlockId::new(11), 0)));
    assert_eq!(table.token_slot(5), None);
    assert!(PagedKvBlockTable::new(7, 0, 3, 4, 5, &[PagedKvBlockId::new(10)]).is_err());
}

#[test]
fn streaming_execution_public_surface_is_versioned_and_validating() {
    assert_eq!(STREAMING_CONTRACT_VERSION, 1);
    assert_eq!(EXPERT_FALLBACK_CONTRACT_VERSION, 1);
    assert_eq!(CUDA_EXPERT_DEMAND_STREAMING_CONTRACT_VERSION, 1);
    // SAFETY: pure native contract-version getter with no arguments.
    let native_version = unsafe { forge_sys::llama_streaming_contract_version() };
    assert_eq!(native_version, STREAMING_CONTRACT_VERSION);
    let fallback_tensor = ExpertFallbackTensorObservation {
        tensor_name: "blk.0.ffn_gate_exps.weight".to_string(),
        layer: 0,
        slice_bytes: 16,
        bound_experts: 1,
        total_experts: 2,
        fallback_consumptions: 3,
        fallback_bytes: 48,
    };
    let fallback = ExpertFallbackObservation {
        contract_version: EXPERT_FALLBACK_CONTRACT_VERSION,
        total_routed_tensors: 1,
        tracked_tensors: 1,
        bound_experts: 1,
        total_experts: 2,
        fallback_consumptions: 3,
        fallback_bytes: 48,
        tensors: vec![fallback_tensor],
    };
    assert_eq!(fallback.tensors[0].fallback_bytes, 48);
    let _: Option<GpuExpertUploadReport> = None;
    let buffer = StreamingHostBuffer::from_bytes(b"stream-bytes").expect("aligned buffer");
    assert_eq!(buffer.alignment(), 64);
    assert_eq!(buffer.len(), 12);
    assert!((buffer.as_slice().as_ptr() as usize).is_multiple_of(64));
    assert_eq!(buffer.clone(), buffer);
    assert!(StreamingHostBuffer::zeroed(0).is_err());

    let outcome = StreamingBindOutcome {
        binding_generation: 2,
        bound_count: 1,
        replaced_count: 0,
        removed_count: 0,
        copied_bytes: 0,
        released_bytes: 0,
    };
    assert_eq!(outcome.binding_generation, 2);
    let observation = StreamingResourceObservation {
        kind: StreamingResourceKind::Dense,
        resource_id: 1,
        resource_generation: 1,
        binding_generation: 2,
        tensor_name: "output.weight".to_string(),
        expert: None,
        layer: None,
        byte_size: 12,
        consume_count: 1,
        read_count: 1,
        write_count: 0,
        copied_bytes: 0,
        bound: true,
        immutable: true,
        placement: StreamingPlacement::ExternalHost,
        ref_count: 1,
    };
    assert_eq!(observation.placement, StreamingPlacement::ExternalHost);
    assert_ne!(
        StreamingResourceKind::Expert,
        StreamingResourceKind::PagedKv
    );
    let state = StreamingExecutionState {
        contract_version: 1,
        context_id: 1,
        execution_generation: 1,
        model_binding_generation: 2,
        inflight: false,
        synchronized: true,
        active_windows: 0,
        registered_expert_resources: 0,
        bound_expert_resources: 0,
        registered_dense_resources: 1,
        bound_dense_resources: 1,
        paged_registered_blocks: 0,
        paged_active_sequences: 0,
        total_expert_consumptions: 0,
        total_dense_consumptions: 1,
        paged_block_reads: 0,
        paged_token_writes: 0,
        last_table_generation: 0,
        total_copy_bytes: 0,
    };
    assert_eq!(state.total_copy_bytes, 0);
    for (error, prefix) in [
        (
            StreamingError::InvalidArgument("x".to_string()),
            "invalid: ",
        ),
        (
            StreamingError::Unsupported("x".to_string()),
            "unsupported: ",
        ),
        (StreamingError::Busy, "context error: "),
        (StreamingError::StaleGeneration, "context error: "),
        (
            StreamingError::Native {
                operation: "x",
                status: -1,
            },
            "backend error: ",
        ),
    ] {
        let converted: Error = error.into();
        assert!(converted.to_string().starts_with(prefix));
    }
}
