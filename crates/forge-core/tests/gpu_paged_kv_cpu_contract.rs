//! CPU-safe contract checks for R12.4 CUDA external paged-KV.

mod support;

use forge_core::model::set_log_quiet;
use forge_core::{
    Context, ContextOptions, DType, GpuBackend, GpuDeviceKind, GpuError, GpuOperationSafetyState,
    GpuPagedKv, GpuPagedKvCopyState, GpuPagedKvCowDestination, GpuPagedKvLayout, GpuRuntime, Model,
    CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION, CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION,
    CUDA_PAGED_KV_PRESSURE_RECLAMATION_CONTRACT_VERSION,
    CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION, CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION,
    GPU_SESSION_RETIREMENT_CONTRACT_VERSION,
};

fn valid_layout() -> GpuPagedKvLayout {
    GpuPagedKvLayout {
        n_layer: 2,
        n_head: 12,
        n_head_kv: 2,
        head_dim_k: 128,
        head_dim_v: 128,
        block_tokens: 3,
        dtype_k: DType::F32,
        dtype_v: DType::F32,
    }
}

#[test]
fn gpu_paged_kv_ownership_contract_is_versioned_and_additive() {
    assert_eq!(CUDA_PAGED_KV_OWNERSHIP_CONTRACT_VERSION, 1);
    assert_eq!(CUDA_PAGED_KV_BYTE_TRANSACTION_CONTRACT_VERSION, 1);
    assert_eq!(CUDA_PAGED_KV_SCRATCH_POOL_CONTRACT_VERSION, 1);
    assert_eq!(CUDA_PAGED_KV_PRESSURE_RECLAMATION_CONTRACT_VERSION, 1);
    assert_eq!(GPU_SESSION_RETIREMENT_CONTRACT_VERSION, 1);
    assert_ne!(
        GpuOperationSafetyState::FailedRetained,
        GpuOperationSafetyState::FailedRolledBack
    );
    let destination = GpuPagedKvCowDestination::new(10, 1003, 1);
    assert_eq!(destination.source_block_id, 10);
    assert_eq!(destination.destination_resource_id, 1003);
    assert_eq!(destination.destination_resource_generation, 1);
    assert_ne!(GpuPagedKvCopyState::Pending, GpuPagedKvCopyState::Completed);
    assert_ne!(GpuPagedKvCopyState::Completed, GpuPagedKvCopyState::Failed);
}

#[test]
fn gpu_paged_kv_layout_derives_sizes_and_rejects_invalid_geometry() {
    assert_eq!(CUDA_PAGED_KV_STREAMING_CONTRACT_VERSION, 1);
    let derived = valid_layout().validate().expect("valid layout");
    assert_eq!(derived.row_bytes_k, 2 * 128 * 4);
    assert_eq!(derived.row_bytes_v, 2 * 128 * 4);
    assert_eq!(derived.layer_stride_k, 3 * 1024);
    assert_eq!(derived.block_bytes_k, 2 * 3 * 1024);
    assert_eq!(derived.block_bytes_v, 2 * 3 * 1024);

    let mut layout = valid_layout();
    layout.n_layer = 0;
    assert!(matches!(
        layout.validate(),
        Err(GpuError::InvalidArgument(_))
    ));
    let mut layout = valid_layout();
    layout.n_head = 0;
    assert!(matches!(
        layout.validate(),
        Err(GpuError::InvalidArgument(_))
    ));
    let mut layout = valid_layout();
    layout.n_head_kv = 0;
    assert!(matches!(
        layout.validate(),
        Err(GpuError::InvalidArgument(_))
    ));
    let mut layout = valid_layout();
    layout.n_head = 10;
    layout.n_head_kv = 3;
    assert!(matches!(
        layout.validate(),
        Err(GpuError::InvalidArgument(_))
    ));
    let mut layout = valid_layout();
    layout.head_dim_k = 0;
    assert!(matches!(layout.validate(), Err(GpuError::Unsupported(_))));
    let mut layout = valid_layout();
    layout.head_dim_v = 257;
    assert!(matches!(layout.validate(), Err(GpuError::Unsupported(_))));
    let mut layout = valid_layout();
    layout.block_tokens = 0;
    assert!(matches!(
        layout.validate(),
        Err(GpuError::InvalidArgument(_))
    ));
    let mut layout = valid_layout();
    layout.dtype_k = DType::Q4_0;
    assert!(matches!(layout.validate(), Err(GpuError::Unsupported(_))));
    let mut layout = valid_layout();
    layout.dtype_v = DType::Q8_0;
    assert!(matches!(layout.validate(), Err(GpuError::Unsupported(_))));
    let mut layout = valid_layout();
    layout.dtype_k = DType::F16;
    layout.dtype_v = DType::BF16;
    let derived = layout.validate().expect("mixed F16/BF16 layout");
    assert_eq!(derived.row_bytes_k, 2 * 128 * 2);
    assert_eq!(derived.row_bytes_v, 2 * 128 * 2);
}

#[test]
fn gpu_paged_kv_refuses_cpu_devices_and_unprepared_contexts() {
    set_log_quiet(true);
    let runtime = GpuRuntime::new().expect("GPU runtime");
    let cpu = runtime
        .devices()
        .expect("devices")
        .into_iter()
        .find(|device| device.backend == GpuBackend::Cpu && device.kind == GpuDeviceKind::Cpu)
        .expect("CPU device");
    let layout = valid_layout();
    let error = GpuPagedKv::open(&runtime, cpu.id, layout)
        .expect_err("CPU device must never satisfy CUDA paged KV streaming");
    assert!(matches!(error, GpuError::Unsupported(_)), "{error:?}");

    let path = support::fixture_path("FORGE_TEST_MODEL", support::TINY_LLAMA);
    let model = Model::load(&path).expect("load tiny CPU model");
    let mut opts = ContextOptions::default();
    opts.n_ctx = 64;
    opts.n_threads = 1;
    opts.n_batch = 16;
    opts.n_ubatch = 16;
    opts.n_seq_max = 1;
    opts.type_k = DType::F32;
    opts.type_v = DType::F32;
    opts.paged_kv = false;
    let mut context = Context::open(&model, &opts).expect("unpaged CPU context");
    let error = context
        .gpu_paged_kv_open(&runtime, cpu.id, layout)
        .expect_err("unpaged context must be rejected");
    assert!(matches!(error, GpuError::Unsupported(_)), "{error:?}");
    assert!(matches!(
        context.gpu_paged_kv_state(),
        Err(GpuError::InvalidState(_))
    ));
    assert!(matches!(
        context.gpu_paged_kv_sequences(),
        Err(GpuError::InvalidState(_))
    ));
    assert!(matches!(
        context.gpu_paged_kv_bind_sequence(0, 1, 0, &[100], 0),
        Err(GpuError::InvalidState(_))
    ));

    let mut paged_opts = opts.clone();
    paged_opts.paged_kv = true;
    let mut cpu_paged = Context::open(&model, &paged_opts).expect("CPU paged context");
    assert!(cpu_paged.paged_kv_enabled());
    let error = cpu_paged
        .gpu_paged_kv_open(&runtime, cpu.id, layout)
        .expect_err("CPU paged context must not accept CUDA paged KV");
    assert!(matches!(error, GpuError::Unsupported(_)), "{error:?}");
}
